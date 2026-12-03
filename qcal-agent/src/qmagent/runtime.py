"""Bounded state machine. Only this controller can commit parameter changes."""

from __future__ import annotations

import copy
import math
import json
from collections import Counter

from .contracts import (CALIBRATION_STAGES, REQUIRED_IQ_PASSES, ContractError, DEFAULT_STATE, IQ_THRESHOLDS, IQ_ACCEPTANCE_PROFILE, XEB_THRESHOLDS,
                        SCAN_KEYS, SCAN_LIMITS, STATE_LIMITS, TOOLS, parse_decision,
                        validate_observation, validate_scan)
from .analysis_tools import iq_gate


def _close(a: float, b: float, tolerance: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tolerance


def stage_passed(observation: dict, candidate: dict) -> bool:
    """Quality AND consistency with the state to be committed, not just a good fit."""
    if not observation.get("quality", {}).get("reliable", False):
        return False
    tool, fit = observation["tool"], observation["fit_result"]
    previous = observation["current_parameters"]
    if tool == "sq.s21":
        return _close(candidate["readout_frequency_hz"], fit["frequency_hz"], 1e5)
    if tool == "sq.s21_power2d":
        return (_close(candidate["readout_power_dbm"], fit["readout_power_dbm"], .75)
                and _close(candidate["readout_frequency_hz"], fit["readout_frequency_hz"], 2e5))
    if tool == "sq.s21_zpa2d":
        return (_close(candidate["z_bias"], fit["sweet_spot_zpa"], .01)
                and _close(candidate["readout_frequency_hz"], fit["readout_frequency_hz"], 2e5))
    if tool == "sq.spectroscopy":
        return _close(candidate["drive_frequency_hz"], fit["frequency_hz"], 1e5)
    if tool == "sq.piamp":
        pi = fit["pi_amplitude"]
        return (observation.get("round_in_experiment", 0) >= 2
                and _close(candidate["pi_amplitude"], pi, 0.03 * pi)
                and _close(candidate["pi_over_2_amplitude"], pi / 2, 0.03 * pi)
                and _close(previous["pi_amplitude"], pi, 0.03 * pi)
                and _close(previous["pi_over_2_amplitude"], pi / 2, 0.03 * pi))
    if tool == "sq.ramsey_df":
        correction = fit["frequency_correction_hz"]
        return (abs(correction) < 5e4
                and _close(candidate["drive_frequency_hz"], previous["drive_frequency_hz"] + correction, 5e4)
                and _close(candidate["t2_star_us"], fit["t2_star_us"], 0.1 * fit["t2_star_us"]))
    if tool == "sq.t1":
        required_delay = 5 * fit["t1_us"]
        delay = candidate["relaxation_delay_us"]
        return (_close(candidate["t1_us"], fit["t1_us"], 0.1 * fit["t1_us"])
                and (delay >= required_delay or math.isclose(delay, required_delay,
                                                            rel_tol=1e-14, abs_tol=0.0)))
    if tool == "sq.t2_echo":
        return _close(candidate["t2_echo_us"], fit["t2_echo_us"], 0.1 * fit["t2_echo_us"])
    if tool == "sq.xeb":
        return bool(fit.get("passed") and fit["per_cycle_fidelity"] >= XEB_THRESHOLDS["per_cycle_fidelity"])
    return False  # IQ is always checked independently from raw held-out shots.


def invalidate(completed: set, old: dict, new: dict) -> set:
    affected = {"readout_frequency_hz": 2, "readout_power_dbm": 2, "z_bias": 2,
                "drive_frequency_hz": 5, "pi_amplitude": 4,
                "pi_over_2_amplitude": 4, "t2_star_us": 5, "t1_us": 6,
                "t2_echo_us": 7, "readout_amplitude": 9, "relaxation_delay_us": 9}
    first = len(TOOLS)
    for key in new:
        if new[key] != old[key]:
            start = affected[key]
            if key == "drive_frequency_hz" and abs(new[key] - old[key]) >= 5e5:
                start = 3
            first = min(first, start)
    return {index for index in completed if index < first}


def stage_guidance(observation: dict | None) -> dict:
    """Expose measured update targets and verification requirements to the planner.

    This is guidance, not an alternative acceptance gate: stage_passed remains
    authoritative and every repaired proposal is checked against it again.
    """
    if observation is None or observation["tool"] == "sq.iqraw":
        return {}
    tool, fit = observation["tool"], observation["fit_result"]
    if not observation.get("quality", {}).get("reliable"):
        checks = observation.get("quality", {}).get("checks", {})
        frequencies = observation.get("sweep", {}).get("frequency_values_hz", [])
        if tool == "sq.s21_zpa2d" and checks.get("ridge_contrast") is False and len(frequencies) >= 2:
            step = (frequencies[-1] - frequencies[0]) / (len(frequencies) - 1)
            return {
                "stage": tool,
                "resolution_check": {"ridge_span_hz": fit.get("ridge_span_hz"),
                                     "frequency_step_hz": step, "required_ridge_span_hz": 3 * step},
                "requirement": "Ridge contrast requires ridge_span_hz >= 3*frequency_step_hz. Increase frequency_points or narrow frequency_span_hz while keeping the resonance ridge inside the scan. Widening frequency span at fixed points worsens resolution; more zpa_points alone does not fix this. Repeat or escalate; do not apply unreliable fit targets.",
            }
        return {"stage": tool, "requirement": "Repeat with adequate coverage, or escalate; unreliable fit cannot complete a stage."}
    targets, verification = {}, "Applying the measured targets in this proposal satisfies this stage; no separate verification measurement is required. Preserve unrelated parameters."
    if tool == "sq.s21":
        targets = {"readout_frequency_hz": fit["frequency_hz"]}
    elif tool == "sq.s21_power2d":
        targets = {"readout_power_dbm": fit["readout_power_dbm"], "readout_frequency_hz": fit["readout_frequency_hz"]}
        verification = "Use readout_frequency_hz at the chosen power, NOT low_power_frequency_hz. Frequency tolerance 200000 Hz; power tolerance 0.75 dB."
    elif tool == "sq.s21_zpa2d":
        targets = {"z_bias": fit["sweet_spot_zpa"], "readout_frequency_hz": fit["readout_frequency_hz"]}
    elif tool == "sq.spectroscopy":
        targets = {"drive_frequency_hz": fit["frequency_hz"]}
    elif tool == "sq.piamp":
        pi = fit["pi_amplitude"]
        targets = {"pi_amplitude": pi, "pi_over_2_amplitude": pi / 2}
        verification = "Must measure at least twice and verify both previous pulse amplitudes are within 3% of fitted pi amplitude; otherwise apply targets and repeat Rabi before advancing."
    elif tool == "sq.ramsey_df":
        targets = {"drive_frequency_hz": observation["current_parameters"]["drive_frequency_hz"] + fit["frequency_correction_hz"], "t2_star_us": fit["t2_star_us"]}
        verification = "Residual abs(frequency_correction_hz) must be strictly below 50000 Hz; otherwise apply correction and repeat Ramsey, do not advance."
    elif tool == "sq.t1":
        targets = {"t1_us": fit["t1_us"], "relaxation_delay_us": 5 * fit["t1_us"]}
        verification = "Relaxation delay must be at least 5*T1; T1 update must match the fit within 10%."
    elif tool == "sq.t2_echo":
        targets = {"t2_echo_us": fit["t2_echo_us"]}
    elif tool == "sq.xeb":
        verification = "Fit must report passed=true and per_cycle_fidelity>=0.985; otherwise repeat with justified sampling or escalate, never fabricate gate retuning."
    return {"stage": tool, "measured_update_targets": targets, "verification": verification,
            "target_updates_satisfy_stage_gate": stage_passed(observation, observation["current_parameters"] | targets),
            "round_in_experiment": observation.get("round_in_experiment", 0)}


class AgentRunner:
    def __init__(self, backend, policy, max_steps: int = 30, max_tool_calls: int = 8, on_event=None):
        if not 1 <= max_steps <= 1000 or not 1 <= max_tool_calls <= 100:
            raise ValueError("Budgets outside allowed range")
        self.backend, self.policy = backend, policy
        self.max_steps, self.max_tool_calls = max_steps, max_tool_calls
        self.on_event = on_event
        self.state = dict(DEFAULT_STATE)
        self.completed: set[int] = set()
        self.counts: Counter = Counter()
        self.observation = None
        self.history, self.events = [], []
        self.passes = 0
        self.latest_gate = None
        self.pending = None
        self.status, self.reason = "active", ""
        self.decision_index = 0

    def context(self) -> dict:
        return copy.deepcopy({
                "schema_version": "runtime-1.0", "state": self.state, "observation": self.observation,
                "backend": {"name": getattr(self.backend, "backend_name", "unbound"),
                            "synthetic": bool(getattr(self.backend, "synthetic", True))},
                "recent_history": self.history[-8:], "completed_history": self.history,
                "completed_stages": [TOOLS[i] for i in sorted(self.completed)],
                "consecutive_iq_passes": self.passes, "required_iq_passes": REQUIRED_IQ_PASSES,
                "available_tools": list(TOOLS), "iq_thresholds": IQ_THRESHOLDS,
                "iq_acceptance_profile": IQ_ACCEPTANCE_PROFILE,
                "xeb_thresholds": XEB_THRESHOLDS,
                "parameter_bounds": STATE_LIMITS, "scan_bounds": SCAN_LIMITS,
                "tool_scan_keys": {tool: sorted(keys) for tool, keys in SCAN_KEYS.items()},
                "stage_guidance": stage_guidance(self.observation),
                "budget": {"remaining_experiments": self.max_steps - sum(self.counts.values()),
                           "max_calls_per_tool": self.max_tool_calls, "tool_counts": dict(self.counts)},
            })

    def emit(self, event):
        self.events.append(copy.deepcopy(event))
        if self.on_event:
            self.on_event(copy.deepcopy(event))

    def result(self) -> dict:
        return copy.deepcopy({"status": self.status, "reason": self.reason,
            "experiment_count": sum(self.counts.values()), "tool_counts": dict(self.counts),
            "final_state": self.state, "completed_stages": [TOOLS[i] for i in sorted(self.completed)],
            "consecutive_iq_passes": self.passes, "final_iq_gate": self.latest_gate, "events": self.events})

    def finish(self, status, reason):
        self.status, self.reason, self.pending = status, reason, None
        self.emit({"event": "terminal", "status": status, "reason": reason, "state": self.state})

    def retry_planning(self) -> None:
        """Re-arm only failed planning; preserve measurements and all budgets."""
        if self.status not in {"policy_error", "invalid_action"}:
            raise ContractError("Only policy_error or invalid_action can retry planning")
        previous_status, previous_reason = self.status, self.reason
        self.status, self.reason, self.pending = "active", "", None
        self.emit({"event": "planning_retry", "previous_status": previous_status,
                   "previous_reason": previous_reason, "experiment_count": sum(self.counts.values())})

    def _candidate(self, action):
        tool = action["next_tool"]
        candidate = self.state | action["parameter_action"]["updates"]
        completed = invalidate(self.completed, self.state, candidate)
        if tool == "FINISH":
            if not (self.passes >= REQUIRED_IQ_PASSES and self.completed == set(range(len(CALIBRATION_STAGES))) and self.observation
                    and self.observation["tool"] == "sq.iqraw"):
                raise ContractError("Premature FINISH: independent IQ gate/prerequisites not satisfied")
        elif tool != "ESCALATE_HARDWARE_REVIEW":
            validate_scan(tool, candidate, action["parameter_action"]["scan"])
            if self.observation and self.observation["tool"] != "sq.iqraw" and stage_passed(self.observation, candidate):
                completed.add(TOOLS.index(self.observation["tool"]))
            if not set(range(TOOLS.index(tool))) <= completed:
                raise ContractError(f"Prerequisite stages not calibrated for {tool}")
        return candidate, completed

    def plan(self) -> dict | None:
        """Validate and cache one proposal. Never measure or commit state here."""
        if self.status != "active":
            return None
        if self.pending is not None:
            return copy.deepcopy(self.pending)
        feedback = []
        for attempt in range(3):
            context = self.context()
            if feedback:
                context["validation_feedback"] = copy.deepcopy(feedback)
            try:
                raw = self.policy.decide(context)
            except ContractError as exc:
                # The model client marks format/transient transport failures
                # repairable. Programming and authentication errors stop below.
                generation = getattr(self.policy, "last_generation", None)
                if generation is not None:
                    self.emit({"event": "generation", "index": self.decision_index,
                               "attempt": attempt + 1, "metrics": generation, "valid_decision": False})
                feedback.append({"attempt": attempt + 1, "error": str(exc), "rejected_decision": None})
                self.emit({"event": "rejected_decision", "index": self.decision_index,
                           "attempt": attempt + 1, "error": str(exc), "raw_decision": None})
                if attempt == 2:
                    self.finish("policy_error", f"Model planning failed after 3 attempts: {exc}. Progress preserved; use /retry after resolving the API issue.")
                    return None
                continue
            except Exception as exc:
                self.emit({"event": "policy_error", "error": str(exc),
                           "generation": getattr(self.policy, "last_generation", None)})
                self.finish("policy_error", str(exc))
                return None
            generation = getattr(self.policy, "last_generation", None)
            if generation is not None:
                self.emit({"event": "generation", "index": self.decision_index, "attempt": attempt + 1, "metrics": generation})
            try:
                action = parse_decision(raw)
                self._candidate(action)
                break
            except (ContractError, KeyError, TypeError, ValueError) as exc:
                rejected = {"attempt": attempt + 1, "error": str(exc), "rejected_decision": str(raw)[:16384]}
                feedback.append(rejected)
                self.emit({"event": "rejected_decision", "index": self.decision_index,
                           "attempt": attempt + 1, "error": str(exc), "raw_decision": str(raw)[:16384]})
                if attempt == 2:
                    self.finish("invalid_action", f"Policy/schema error after 3 proposals: {exc}")
                    return None
        tool = action["next_tool"]
        label = getattr(self.policy, "last_label", None)
        if label is not None and self.history and self.observation is not None:
            self.history[-1]["model_label"] = copy.deepcopy(label)
        if tool in TOOLS and (sum(self.counts.values()) >= self.max_steps or self.counts[tool] >= self.max_tool_calls):
            self.finish("budget_exhausted", f"Experiment budget exhausted before {tool}")
            return None
        self.pending = copy.deepcopy(action)
        self.emit({"event": "decision", "index": self.decision_index, "decision": action})
        self.decision_index += 1
        return copy.deepcopy(action)

    def step(self) -> dict:
        action = self.plan()
        if action is None:
            return self.result()
        # Revalidate after preview/resume. The persisted proposal is not trusted.
        try:
            action = parse_decision(action)
            candidate, completed = self._candidate(action)
        except (ContractError, KeyError, TypeError, ValueError) as exc:
            self.finish("invalid_action", str(exc))
            return self.result()
        self.pending = None
        tool = action["next_tool"]
        if tool == "ESCALATE_HARDWARE_REVIEW":
            self.finish("escalated", action["reason"] or "Policy requested review; no hardware action taken")
        elif tool == "FINISH":
            self.finish("accepted", f"One independent IQ batch passed {IQ_ACCEPTANCE_PROFILE} working criteria; prerequisite stages completed")
        elif sum(self.counts.values()) >= self.max_steps or self.counts[tool] >= self.max_tool_calls:
            self.finish("budget_exhausted", f"Experiment budget exhausted before {tool}")
        else:
            before, event_count = self.snapshot(), len(self.events)
            try:
                self._measure(tool, candidate, completed, action["parameter_action"]["scan"])
            except KeyboardInterrupt:
                attempted = self.counts[tool] > before["counts"].get(tool, 0)
                self.restore(before)
                if attempted:
                    self.counts[tool] += 1
                self.pending = None
                del self.events[event_count:]
                kind = "simulation rolled back" if getattr(self.backend, "synthetic", True) else "software state not committed; hardware placed in safe state"
                self.emit({"event": "rollback", "tool": tool, "error": f"Interrupted; {kind}",
                           "restored_state": self.state})
                raise
        return self.result()

    def _measure(self, tool, candidate, completed, scan):
        snapshot = dict(self.state)
        backend_checkpoint = self.backend.checkpoint()
        self.counts[tool] += 1  # Failed/cancelled executions also consume budget.
        try:
            obs = self.backend.measure(tool, copy.deepcopy(candidate), copy.deepcopy(scan))
            validate_observation(obs, tool, candidate)
            obs["round_in_experiment"] = self.counts[tool]
            json.dumps(obs, allow_nan=False)
            gate = iq_gate(obs["measurement"]) if tool == "sq.iqraw" else None
            if gate is not None:
                obs["fit_result"] = copy.deepcopy(gate.get("metrics", {}))
                obs["quality"] = {"reliable": gate["passed"], "metric": "held_out_iq_assignment"}
        except (Exception, KeyboardInterrupt) as exc:
            self.backend.restore(backend_checkpoint)
            self.emit({"event": "rollback", "tool": tool, "error": str(exc) or "Interrupted",
                       "restored_state": snapshot})
            if isinstance(exc, KeyboardInterrupt):
                raise
            self.finish("tool_error", str(exc))
            return
        changed = candidate != self.state
        self.state, self.completed, self.observation = candidate, completed, obs
        if changed or tool != "sq.iqraw":
            self.passes, self.latest_gate = 0, None
        if gate is not None:
            self.latest_gate = gate
            obs["acceptance"] = copy.deepcopy(gate)
            self.passes = self.passes + 1 if gate["passed"] else 0
        elif not obs["quality"]["reliable"]:
            self.completed = {index for index in self.completed if index < TOOLS.index(tool)}
        self.history.append({"step": sum(self.counts.values()), "tool": tool, "state": dict(self.state),
                             "fit_result": obs["fit_result"], "quality": obs["quality"], "acceptance": gate})
        self.emit({"event": "experiment", "step": sum(self.counts.values()), "tool": tool,
                   "state_before": snapshot, "state_after": dict(self.state), "observation": obs,
                   "consecutive_iq_passes": self.passes})

    def diagnostic(self, tool: str, scan=None) -> dict:
        """Measure one registered experiment at current parameters without calibrating state."""
        if self.status != "active" or tool not in TOOLS:
            raise ContractError("Diagnostic measurement requires an active session and registered tool")
        if sum(self.counts.values()) >= self.max_steps or self.counts[tool] >= self.max_tool_calls:
            raise ContractError(f"Experiment budget exhausted before diagnostic {tool}")
        scan = {} if scan is None else copy.deepcopy(scan)
        validate_scan(tool, self.state, scan)
        backend_checkpoint = self.backend.checkpoint()
        snapshot = dict(self.state)
        self.counts[tool] += 1
        try:
            obs = self.backend.measure(tool, copy.deepcopy(self.state), scan)
            validate_observation(obs, tool, self.state)
            obs["round_in_experiment"] = self.counts[tool]
            gate = iq_gate(obs["measurement"]) if tool == "sq.iqraw" else None
            if gate is not None:
                obs["fit_result"] = copy.deepcopy(gate.get("metrics", {}))
                obs["quality"] = {"reliable": gate["passed"], "metric": "held_out_iq_assignment"}
                obs["acceptance"] = copy.deepcopy(gate)
            json.dumps(obs, allow_nan=False)
        except (Exception, KeyboardInterrupt) as exc:
            self.backend.restore(backend_checkpoint)
            self.emit({"event": "rollback", "tool": tool, "diagnostic": True,
                       "error": str(exc) or "Interrupted", "restored_state": snapshot})
            raise
        item = {"step": sum(self.counts.values()), "tool": tool, "state": dict(self.state),
                "fit_result": obs["fit_result"], "quality": obs["quality"],
                "acceptance": gate, "diagnostic": True}
        self.history.append(item)
        event = {"event": "experiment", "step": item["step"], "tool": tool,
                 "diagnostic": True, "evidence_role": "baseline_current_parameters",
                 "state_before": snapshot, "state_after": dict(self.state), "observation": obs,
                 "consecutive_iq_passes": self.passes}
        self.emit(event)
        return copy.deepcopy(event)

    def snapshot(self) -> dict:
        """Private simulator recovery data; never send this to a policy."""
        return copy.deepcopy({"version": 3, "state": self.state, "completed": sorted(self.completed),
            "counts": dict(self.counts), "observation": self.observation, "history": self.history,
            "passes": self.passes, "latest_gate": self.latest_gate, "pending": self.pending,
            "status": self.status, "reason": self.reason, "decision_index": self.decision_index,
            "backend_checkpoint": self.backend.checkpoint()})

    def restore(self, snapshot: dict) -> None:
        """Restore only a versioned, finite snapshot from the local session journal."""
        from .contracts import bounded
        data = copy.deepcopy(snapshot)
        json.dumps(data, allow_nan=False)
        if data.get("version") == 1:
            data["state"].setdefault("z_bias", DEFAULT_STATE["z_bias"])
            data["state"].setdefault("readout_power_dbm", DEFAULT_STATE["readout_power_dbm"])
            # v1: S21, spectroscopy, piamp, Ramsey, T1, echo.
            old_to_new = {0: 0, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7}
            data["completed"] = [old_to_new[index] for index in data["completed"] if index in old_to_new]
            data["version"] = 3
        if data.get("version") == 2:
            # v2: S21, ZPA2D, spectroscopy, piamp, Ramsey, T1, echo, XEB.
            data["state"].setdefault("readout_power_dbm", DEFAULT_STATE["readout_power_dbm"])
            old_to_new = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8}
            data["completed"] = [old_to_new[index] for index in data["completed"] if index in old_to_new]
            data["version"] = 3
        if data.get("version") != 3 or set(data["state"]) != set(DEFAULT_STATE):
            raise ValueError("Unsupported checkpoint schema")
        bounded(data["state"], STATE_LIMITS)
        if (not set(data["completed"]) <= set(range(len(CALIBRATION_STAGES)))
                or not set(data["counts"]) <= set(TOOLS)
                or any(type(n) is not int or not 0 <= n <= self.max_tool_calls for n in data["counts"].values())
                or sum(data["counts"].values()) > self.max_steps
                or type(data["passes"]) is not int or not 0 <= data["passes"] <= self.max_steps
                or data["status"] not in {"active", "accepted", "escalated", "budget_exhausted",
                                         "invalid_action", "policy_error", "tool_error"}):
            raise ValueError("Invalid checkpoint counters/status")
        if data["pending"] is not None:
            parse_decision(data["pending"])
        self.backend.restore(data["backend_checkpoint"])
        for name in ("state", "observation", "history", "passes", "latest_gate", "pending", "status", "reason", "decision_index"):
            setattr(self, name, data[name])
        self.completed, self.counts = set(data["completed"]), Counter(data["counts"])

    def run(self) -> dict:
        while self.status == "active":
            self.step()
        return self.result()
