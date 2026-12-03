"""Deterministic calibration baseline used by simulation, tests, and dataset tools.

This is deliberately not the production language-model policy.  It reads the
same public context as a model so that the controller can be tested without a
GPU or network service.
"""

from .contracts import CALIBRATION_STAGES, TOOLS, decision
from .runtime import invalidate, stage_passed


class ReferencePolicy:
    """Observable-only reference policy for validating the calibration loop."""

    def decide(self, context: dict) -> dict:
        observation = context["observation"]
        if observation is None:
            return decision("sq.s21", reason="Start resonator search from public initial frequency")

        tool = observation["tool"]
        state = context["state"]

        if tool == "sq.iqraw":
            if context["consecutive_iq_passes"] >= context["required_iq_passes"]:
                return decision("FINISH", reason="Independent IQ gate passed twice without parameter changes")
            if observation["acceptance"]["passed"]:
                return decision(tool, reason="Acquire fresh shots to confirm IQ acceptance")
            return self._next_iq_candidate(context)

        if (tool == "sq.xeb" and observation["quality"]["reliable"]
                and not observation["fit_result"].get("passed", False)):
            return decision(
                "ESCALATE_HARDWARE_REVIEW",
                reason="XEB-style cycle fidelity is below threshold; no hidden gate retuning is available",
            )

        if not observation["quality"]["reliable"]:
            return self._retry_unreliable(observation)

        updates = self._updates_from_fit(tool, state, observation["fit_result"])
        candidate = state | updates
        completed = invalidate(
            {TOOLS.index(name) for name in context["completed_stages"]},
            state,
            candidate,
        )
        if stage_passed(observation, candidate):
            completed.add(TOOLS.index(tool))
        next_index = next(
            (index for index in range(len(CALIBRATION_STAGES)) if index not in completed),
            len(CALIBRATION_STAGES),
        )
        return decision(
            TOOLS[next_index],
            updates,
            reason="Apply measured fit; verify or advance to earliest incomplete stage",
        )

    @staticmethod
    def _next_iq_candidate(context: dict) -> dict:
        tried = {
            round(item["state"]["readout_amplitude"], 3)
            for item in context["recent_history"]
            if item["tool"] == "sq.iqraw"
        }
        for amplitude in (0.4, 0.5, 0.6, 0.7):
            if amplitude not in tried:
                return decision(
                    "sq.iqraw",
                    {"readout_amplitude": amplitude},
                    reason="IQ failed: try next bounded readout amplitude",
                )
        return decision(
            "ESCALATE_HARDWARE_REVIEW",
            reason="Readout candidate search exhausted; review synthetic failure",
        )

    @staticmethod
    def _retry_unreliable(observation: dict) -> dict:
        if observation["quality"].get("ambiguous_peaks"):
            return decision(
                "ESCALATE_HARDWARE_REVIEW",
                reason="Multiple comparable transitions: do not select an unsupported peak",
            )

        tool = observation["tool"]
        scan = dict(observation["scan"])
        if tool in ("sq.s21", "sq.spectroscopy"):
            default = 40e6 if tool == "sq.s21" else 100e6
            scan["frequency_span_hz"] = min(
                300e6,
                scan.get("frequency_span_hz", default) * 1.5,
            )
        elif tool == "sq.s21_power2d":
            scan["power_points"] = min(81, max(31, scan.get("power_points", 31) + 20))
            scan["frequency_points"] = min(501, max(241, scan.get("frequency_points", 241) + 80))
        elif tool == "sq.s21_zpa2d":
            scan["zpa_points"] = min(101, max(41, scan.get("zpa_points", 41) + 20))
            scan["frequency_points"] = min(501, max(241, scan.get("frequency_points", 241) + 80))
        elif tool == "sq.piamp":
            scan["amplitude_max"] = min(1.0, scan.get("amplitude_max", 0.8) * 1.2)
        elif tool in ("sq.t1", "sq.t2_echo"):
            scan["delay_max_us"] = min(200.0, scan.get("delay_max_us", 120.0) * 1.4)
        elif tool == "sq.xeb":
            scan["circuits_per_depth"] = min(512, scan.get("circuits_per_depth", 64) * 2)
        return decision(tool, scan=scan, reason="Fit/coverage unreliable: bounded repeat, no parameter write")

    @staticmethod
    def _updates_from_fit(tool: str, state: dict, fit: dict) -> dict:
        if tool == "sq.s21":
            return {"readout_frequency_hz": fit["frequency_hz"]}
        if tool == "sq.spectroscopy":
            return {"drive_frequency_hz": fit["frequency_hz"]}
        if tool == "sq.s21_power2d":
            return {
                "readout_power_dbm": fit["readout_power_dbm"],
                "readout_frequency_hz": fit["readout_frequency_hz"],
            }
        if tool == "sq.s21_zpa2d":
            return {
                "z_bias": fit["sweet_spot_zpa"],
                "readout_frequency_hz": fit["readout_frequency_hz"],
            }
        if tool == "sq.piamp":
            return {
                "pi_amplitude": fit["pi_amplitude"],
                "pi_over_2_amplitude": fit["pi_amplitude"] / 2,
            }
        if tool == "sq.ramsey_df":
            return {
                "drive_frequency_hz": state["drive_frequency_hz"] + fit["frequency_correction_hz"],
                "t2_star_us": fit["t2_star_us"],
            }
        if tool == "sq.t1":
            return {
                "t1_us": fit["t1_us"],
                "relaxation_delay_us": 5 * fit["t1_us"],
            }
        if tool == "sq.t2_echo":
            return {"t2_echo_us": fit["t2_echo_us"]}
        return {}


def model_context(context: dict) -> dict:
    """Return the exact public context made available to model policies."""
    from .public_context import public_context

    return public_context(context)
