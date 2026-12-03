"""Reduce an experiment observation to values safe for model inference."""

from __future__ import annotations

import copy

from .contracts import CALIBRATION_STAGES, REQUIRED_IQ_PASSES, TOOLS
from .storage import digest


def public_context(context: dict) -> dict:
    """Keep fitted values and counters; never send raw arrays or simulator truth."""
    view = copy.deepcopy(context)
    budget = view.get("budget")
    if budget is not None:
        remaining = budget["remaining_experiments"]
        counts = budget["tool_counts"]
        maximum = budget["max_calls_per_tool"]
        view["execution_constraints"] = {
            "experiments_available": remaining > 0,
            "retry_exhausted_tools": [tool for tool in TOOLS if counts.get(tool, 0) >= maximum],
            "source": "public budget counters; does not select the next action",
        }
        observation = view.get("observation") or {}
        view["execution_constraints"]["finish_permitted"] = (
            view.get("consecutive_iq_passes", 0) >= REQUIRED_IQ_PASSES
            and set(view.get("completed_stages", [])) == set(CALIBRATION_STAGES)
            and observation.get("tool") == "sq.iqraw")
        if observation.get("tool") == "sq.piamp":
            view["execution_constraints"]["piamp_confirmation_acquired"] = (
                observation.get("round_in_experiment", 0) >= 2)
        if observation.get("tool") == "sq.ramsey_df" and observation.get("quality", {}).get("reliable"):
            correction = observation["fit_result"]["frequency_correction_hz"]
            view["execution_constraints"]["ramsey_frequency_within_tolerance"] = abs(correction) < 50_000
    obs = view.get("observation")
    if obs:
        measurement = obs.pop("measurement", {})
        sweep = obs.pop("sweep", {})
        if "raw_reference" not in obs:
            obs["raw_reference"] = obs.pop("raw_artifact", {"sha256": digest({"measurement": measurement, "sweep": sweep})})

            def shape(value):
                if not isinstance(value, list):
                    return None
                return [len(value)] + (shape(value[0]) or []) if value else [0]

            obs["raw_reference"]["array_shapes"] = {key: shape(value) for key, value in measurement.items()
                                                    if isinstance(value, list)}
            obs["raw_reference"]["array_lengths"] = {key: len(value) for key, value in measurement.items()
                                                     if isinstance(value, list)}
        obs["raw_reference"]["availability"] = "controller audit artifact; not model input"
        if sweep:
            obs["sweep_summary"] = {key: value for key, value in sweep.items()
                                    if key not in {"values", "frequency_values_hz", "zpa_values"}}
            values = sweep.get("values", [])
            if values:
                obs["sweep_summary"].update(start=values[0], stop=values[-1], count=len(values))
            for key in ("frequency_values_hz", "zpa_values"):
                values = sweep.get(key, [])
                if values:
                    obs["sweep_summary"][key.removesuffix("_values_hz").removesuffix("_values") + "_axis"] = {
                        "start": values[0], "stop": values[-1], "count": len(values)}
    return view
