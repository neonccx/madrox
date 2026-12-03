"""Common evidence layers for all ten cloud experiments; never an expert label."""

import copy

import numpy as np

from .cloud_working import add_working_decision, provisional_update_status


def add_judgment(tool, result, records, arrays, *, acquisition_valid=True, state=None):
    response = result.get("response_detected", bool(result.get("candidates")))
    fit_reliable = bool(response and result.get("quality", {}).get("reliable", False))
    result.setdefault("quality", {})["reliable"] = fit_reliable
    result.setdefault("analysis_version", "lqcloud-analysis-2")
    result["hardware_validated"] = False
    result["judgment"] = {
        "acquisition": {"status": "passed" if acquisition_valid else "invalid",
                        "meaning": "仅验证传入分析器的数据结构，不代表硬件物理验证"},
        "response": {"status": "candidate" if response else "not_detected",
                     "ambiguous": bool(result.get("ambiguous", False))},
        "parameter_fit": {"reliable": fit_reliable, "scope": "本次响应的数值估计，不是最终校准验收"},
        "calibration": {"verified": False, "reason": "需人工/独立重复与物理约定验证，不自动生成成功标签"},
    }
    judgment = result["judgment"]
    if tool.startswith("sq.s21"):
        judgment["frequency"] = {"reliable": bool(result.get("frequency_reliable", False)),
                                 "candidate_only": bool(response and not result.get("frequency_reliable"))}
        judgment["linewidth"] = {"reliable": bool(result.get("linewidth_reliable", False))}
        judgment["readout_optimization"] = {"verified": False,
            "reason": "谐振响应不等于最佳读出；需0/1态分离度、噪声与独立判别验证"}
    if tool == "sq.ramsey_df":
        verified=bool(result.get('frequency_refinement',{}).get('validated'))
        judgment["drive_frequency_update"] = {"allowed": verified,
            "reason": "已测量驱动及程序相位频率对照" if verified else "尚未验证频率修正符号"}
        judgment["coherence_time"] = {"reliable": bool(fit_reliable and result["quality"].get("coherence_decay_covered")
                                                       and result["quality"].get("coherence_uncertainty_acceptable"))}
    if tool == "sq.xeb":
        judgment["gate_fidelity"] = {"verified": False, "reason": "相关估计含SPAM，序列相位和周期需验证"}
    if tool == "sq.iqraw":
        judgment["iq_discrimination"] = {"batch_gate_passed": bool(result.get("acceptance", {}).get("passed")),
                                         "independent_repeats_verified": False}
    if acquisition_valid and records:
        # Keep small, plot-equivalent evidence for every experiment, even if a
        # classifier or numerical fit failed. Do not pass full shot arrays.
        selected = np.linspace(0, len(records) - 1, min(24, len(records))).astype(int)
        result["measured_response_excerpt"] = [
            {"role": records[i]["role"], "coordinates": records[i]["coordinates"],
             "mean_i": float(arrays[i][:, 0, 0].mean()),
             "mean_q": float(arrays[i][:, 0, 1].mean()), "shots": len(arrays[i])}
            for i in selected]
    result["decision_guidance"] = (
        "可使用working_decision中的暂用参数继续；也可保留现有参数开展下一诊断，不强制因精度不足重测。"
        "暂用不等于最终校准；明显歧义、范围限制和物理约定仍须遵守。下一动作须符合预算与任务上限。")
    add_working_decision(tool, result, state or {})
    return result


def decision_analysis(analysis: dict) -> dict:
    """Return semantic evidence; full curves remain in the experiment archive."""
    from .input_summary import compact_analysis
    return compact_analysis(analysis)


def validate_model_updates(tool: str, analysis: dict, updates: dict) -> dict:
    if not updates:
        return {}
    try:
        _validate_strict_model_updates(tool, analysis, updates)
    except ValueError:
        return provisional_update_status(analysis, updates)
    status = "provisional" if analysis.get("reference_is_provisional") else "numerically_supported"
    return {name: {"status": status, "independently_verified": False} for name in updates}


def _validate_strict_model_updates(tool: str, analysis: dict, updates: dict) -> None:
    """Model-only write guard. Human review remains explicit expert authority."""
    if not updates:
        return
    allowed = {"sq.s21": {"readout_frequency_hz"},
               "sq.spectroscopy": {"drive_frequency_hz"}, "sq.piamp": {"pi_amplitude"},
               "sq.ramsey_df": {"t2_star_us"}, "sq.t1": {"t1_us"}, "sq.t2_echo": {"t2_echo_us"}}
    if tool=='sq.piamp' and analysis.get('calibration_target')=='pi_over_2_amplitude':
        allowed[tool]={'pi_over_2_amplitude'}
    if set(updates) - allowed.get(tool, set()):
        raise ValueError("该实验尚不能据此写入这些参数；候选/未验证更新需人工复核")
    judgment = analysis.get("judgment", {})
    layer = ("frequency" if tool == "sq.s21" else "coherence_time" if tool == "sq.ramsey_df" else "parameter_fit")
    if not judgment.get(layer, {}).get("reliable"):
        raise ValueError("模型不能将未确认候选写成已接受参数；请局部确认或升级人工")
    fit = analysis.get("fit_result", {})
    for name, value in updates.items():
        fit_name = "frequency_hz" if tool == "sq.spectroscopy" else name
        estimate = fit.get(fit_name)
        if not isinstance(estimate, (int, float)) or not np.isfinite(estimate):
            raise ValueError("未找到对应的可信参数估计")
        if tool == "sq.s21":
            error = analysis.get("empirical_fit", {}).get("frequency_standard_error_hz", 0)
        elif tool == "sq.spectroscopy":
            error = analysis.get("quality", {}).get("standard_errors", {}).get("frequency_hz", 0)
        elif tool == "sq.ramsey_df":
            error = fit.get("t2_star_standard_error_us", 0)
        else:
            error = fit.get("standard_error", 0)
        tolerance = max(5 * float(error), abs(float(estimate)) * 1e-6, 1e-9)
        if abs(value - estimate) > tolerance:
            raise ValueError("模型参数与本次可信拟合不一致；需人工复核")


def model_update_key_violations(tool: str, updates: dict) -> str | None:
    """Per-tool write permission for local model decisions.

    Evidence quality, fit agreement and measured-option matching are the
    model's own responsibility here; hard numeric limits, stage write rules
    and route order remain enforced by LocalLabAgent.validate. The map covers
    every local tool so a legitimate update is never blocked for a missing
    entry (sq.s21_zpa2d writes the readout window pair)."""
    allowed = {"sq.s21": {"readout_frequency_hz"},
               "sq.s21_df": {"readout_frequency_hz"},
               "sq.s21_zpa2d": {"z_bias", "readout_frequency_hz"},
               "sq.s21_power2d": {"readout_amplitude", "readout_frequency_hz"},
               "sq.spectroscopy": {"drive_frequency_hz"},
               "sq.piamp": {"pi_amplitude", "pi_over_2_amplitude"},
               "sq.ramsey_df": {"drive_frequency_hz", "t2_star_us"},
               "sq.t1": {"t1_us"}, "sq.t2_echo": {"t2_echo_us"}, "sq.iqraw": set()}
    illegal = sorted(set(updates) - allowed.get(tool, set()))
    if illegal:
        return "该实验不能写入这些参数（写权限不合法）：" + ",".join(illegal)
    return None
