"""Replayable cloud analysis; numerical estimates never become human labels."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit, least_squares

from .analysis_tools import analyze, iq_gate, r2
from .cloud_judgment import add_judgment
from .cloud_resonance import analyze_resonance
from .full_route import CLOUD_TOOLS as TOOLS
from .readout_refinement import analyze_readout_refinement


def analyze_cloud(tool: str, records: list[dict], arrays: list[np.ndarray], state: dict) -> dict:
    """Validate acquisition separately from response, fit and calibration layers."""
    if tool not in TOOLS:
        raise ValueError("未知真机实验")
    arrays = [np.asarray(array, dtype=float) for array in arrays]
    valid = bool(records and len(records) == len(arrays) and all(
        array.ndim == 3 and array.shape[0] >= 2 and array.shape[1] >= 1
        and array.shape[2] == 2 and np.isfinite(array).all() for array in arrays)
        and all(record.get("role") in {"signal", "reference_0", "reference_1"}
                and isinstance(record.get("coordinates"), dict) for record in records))
    if not valid:
        result = {"fit_result": {}, "quality": {"reliable": False, "reason": "IQ数据缺失、非有限或结构无效"}}
        return add_judgment(tool, result, records, arrays, acquisition_valid=False, state=state)
    try:
        result = _analyze_cloud(tool, records, arrays, state)
        if tool == 'sq.spectroscopy':
            from .spectroscopy_evidence import add_spectral_evidence
            result = add_spectral_evidence(result, records, arrays)
    except (ValueError, RuntimeError, FloatingPointError, KeyError) as error:
        result = {"fit_result": {}, "quality": {"reliable": False, "reason": str(error)},
                  "analysis_error_type": type(error).__name__}
    return add_judgment(tool, result, records, arrays, state=state)


def _analyze_cloud(tool: str, records: list[dict], arrays: list[np.ndarray], state: dict) -> dict:
    """Analyze already saved integrated IQ arrays, without QPU access."""
    if tool=='sq.ramsey_df' and all('ramsey_probe_group' in r['coordinates'] for r in records):
        import copy
        from .ramsey_frequency import infer_convention
        if {r['coordinates']['ramsey_probe_group'] for r in records}!={0,1,2}:
            raise ValueError('Exactly three Ramsey contrast groups required')
        groups=[];probes=[]
        for group in (0,1,2):
            selected=[i for i,r in enumerate(records) if r['coordinates']['ramsey_probe_group']==group]
            if not selected:raise ValueError('Missing Ramsey contrast group')
            sub=copy.deepcopy([records[i] for i in selected])
            offset=sub[0]['coordinates']['drive_probe_offset_hz']
            program=sub[0]['coordinates']['probe_programmed_detuning_mhz']
            if any(r['coordinates']['drive_probe_offset_hz']!=offset or
                   r['coordinates']['probe_programmed_detuning_mhz']!=program for r in sub):
                raise ValueError('Inconsistent Ramsey group coordinates')
            if any(sum(r['role']==role for r in sub)!=1 for role in ['reference_0','reference_1']):
                raise ValueError('Each Ramsey contrast needs one fresh reference pair')
            for record in sub:record['coordinates'].pop('ramsey_probe_group')
            substate=state|dict(drive_frequency_hz=state['drive_frequency_hz']+offset)
            a=analyze_cloud(tool,sub,[arrays[i] for i in selected],substate)
            groups.append(a);fit=a.get('fit_result',{})
            probes.append(dict(drive_hz=substate['drive_frequency_hz'],program_mhz=program,
                rotation_mhz=fit['observed_rotation_mhz'],error_mhz=fit['rotation_standard_error_mhz'],
                r2=a['quality'].get('fit_r2',0)))
        result=copy.deepcopy(groups[0]);result['ramsey_probe_fits']=probes
        result['ramsey_probe_curves']=[dict(probe_group=i,quadratures=g.get('quadratures',{})) for i,g in enumerate(groups)]
        try:
            convention=infer_convention(probes)
            result['fit_result'].update(drive_frequency_hz=convention['drive_frequency_hz'],
                frequency_correction_hz=convention['drive_frequency_hz']-state['drive_frequency_hz'],
                frequency_standard_error_hz=convention['frequency_standard_error_hz'])
            result['frequency_refinement']=convention
            result['quality']['reason']='驱动/程序相位方向由本轮三个实测对照约束；相干时间覆盖另行判断'
        except ValueError as exc:
            result['frequency_refinement']=dict(validated=False,reason=str(exc))
        return result
    refs = {record["role"]: iq[:, 0, :] for record, iq in zip(records, arrays) if record["role"].startswith("reference")}
    signals = [(record["coordinates"], iq) for record, iq in zip(records, arrays) if record["role"] == "signal"]
    result = {"analysis_version": "local-multiresonance-analysis-3", "hardware_validated": False,
              "fit_result": {}, "quality": {"reliable": False},
              "note": "数值分析供人工复核；名义制备包含SPAM误差。"}
    if tool == 'sq.s21_df':
        return result | analyze_readout_refinement(records, arrays)
    if tool == 'sq.spectroscopy' and signals:
        # Bootstrap from complex response even when the coarse pi seed cannot
        # create usable references. Never call raw receiver amplitude population.
        raw = analyze_resonance([c['frequency_hz'] for c, _ in signals], [a for _, a in signals])
        for fit_section in [raw.get('fit_result', {})] + [
                candidate.get('local_analysis', {}).get('fit_result', {}) for candidate in raw.get('candidates', [])]:
            if 'readout_frequency_hz' in fit_section:
                fit_section['drive_frequency_hz'] = fit_section.pop('readout_frequency_hz')
        result['raw_response_analysis'] = raw
        result['candidates'] = [dict(candidate, drive_frequency_hz=candidate['frequency_hz'])
                                for candidate in raw.get('candidates', [])]
        result['response_detected'] = raw.get('response_detected', bool(result['candidates']))
        result['ambiguous'] = raw.get('ambiguous', False)
        result['sampling_step_hz'] = raw.get('sampling_step_hz', 0)
    if tool == "sq.s21":
        if not signals:
            result["quality"]["reason"] = "缺少频率响应采点"
            return result
        return result | analyze_resonance([coords["frequency_hz"] for coords, _ in signals],
                                          [iq for _, iq in signals],
                                          seed_frequency_hz=state.get('readout_frequency_hz'))
    if tool in {"sq.s21_power2d", "sq.s21_zpa2d"}:
        row_key = "readout_amplitude" if tool == "sq.s21_power2d" else "z_bias"
        result["row_candidates"] = []
        for row in sorted({coords[row_key] for coords, _ in signals}):
            selected = [(coords, iq) for coords, iq in signals if coords[row_key] == row]
            response = analyze_resonance([coords["frequency_hz"] for coords, _ in selected],
                                         [iq for _, iq in selected],
                                         seed_frequency_hz=state.get('readout_frequency_hz'))
            result["row_candidates"].append({row_key: row, "candidates": response["candidates"],
                "response_groups": response.get('response_groups', []),
                "frequency_reliable": response["frequency_reliable"],
                "linewidth_reliable": response["linewidth_reliable"],
                "sampling_step_hz": response.get("sampling_step_hz", 0),
                "ambiguous": response["ambiguous"]})
        result["response_detected"] = any(row["candidates"] for row in result["row_candidates"])
        result["grid"] = [{**coords, "mean_i": float(iq[:, 0, 0].mean()),
                           "mean_q": float(iq[:, 0, 1].mean())} for coords, iq in signals]
        result["quality"]["reason"] = "逐行提取候选响应；不自动认定最优幅度或磁通甜点"
        if tool=='sq.s21_zpa2d':
            from .bias_response import summarize_bias_response
            result['bias_response_summary']=summarize_bias_response(result['row_candidates'],result['grid'])
        return result
    if not {"reference_0", "reference_1"} <= set(refs):
        result["quality"]["reason"] = "缺少本次0/1制备参考；保留原始响应，不能计算可信名义人口"
        return result
    if refs:
        groups = [refs["reference_0"], refs["reference_1"]]
        points = np.concatenate(groups)
        labels = [0] * len(groups[0]) + [1] * len(groups[1])
        gate = iq_gate({"i": points[:, 0].tolist(), "q": points[:, 1].tolist(), "prepared_state": labels})
        result["reference_iq"] = gate
        metrics = gate.get("metrics", {})
        usable_reference = bool("classifier" in gate and metrics.get("assignment_fidelity", 0) >= .7
                                and min(metrics.get("f0", 0), metrics.get("f1", 0)) >= .65)
        result["reference_usable_for_work"] = usable_reference
        result["reference_is_provisional"] = bool(usable_reference and not gate.get("passed"))
        if tool == "sq.iqraw":
            result.update(fit_result=gate.get("metrics", {}), quality={"reliable": gate["passed"]}, acceptance=gate)
            result["response_detected"] = bool(gate.get("passed"))
            return result
        raw_gate_response = None
        if not usable_reference:
            if tool in {'sq.piamp', 'sq.ramsey_df'}:
                from .raw_gate_response import mean_iq_response
                raw_gate_response = mean_iq_response(refs, signals)
            if raw_gate_response is None:
                result["quality"]["reason"] = "制备参考不可区分，无法计算后续人口曲线；均值响应亦无可靠参考轴"
                return result
            population, mean_errors, evidence = raw_gate_response
            result['gate_response'] = evidence
            result['reference_is_provisional'] = True
            result['response_detected'] = bool(np.ptp(population) >= max(.05, 5*float(mean_errors.max())))
            result['note'] = '用统计可分的平均IQ投影拟合门幅度/旋转，不是人口或最终读出通过；保留SPAM及参考轴不确定性'
        else:
            classifier = gate["classifier"]
            axis, threshold = np.asarray(classifier["axis"]), classifier["threshold"]
            population = np.array([np.mean(iq[:, 0, :] @ axis >= threshold) for _, iq in signals])
        if len(population) and raw_gate_response is None:
            shot_error = max(float(np.sqrt(p * (1-p) / len(iq))) for p, (_, iq) in zip(population, signals))
            result["response_detected"] = bool(np.ptp(population) >= max(.05, 5 * shot_error))
            result["population_summary"] = {"minimum": float(population.min()), "maximum": float(population.max()),
                                            "max_binomial_standard_error": shot_error,
                                            "note": "误差未计入参考分类器及SPAM系统偏差"}
    if tool == "sq.spectroscopy":
        frequency = [coords["frequency_hz"] for coords, _ in signals]
        means = np.array([iq[:, 0, :].mean(axis=0) for _, iq in signals])
        observation = {"tool": tool, "current_parameters": state,
                       "sweep": {"values": frequency},
                       "measurement": {"i": population.tolist() if refs else means[:, 0].tolist(),
                                       "q": np.zeros(len(means)).tolist() if refs else means[:, 1].tolist()}}
        result["curve"] = observation
        if result.get("response_detected"):
            # A spectral feature is a candidate, not automatically an accepted
            # transition. The existing fit quality remains a separate layer.
            index = int(np.argmax(population))
            result["candidates"] = [{"drive_frequency_hz": float(frequency[index]),
                "edge_hit": index in {0, len(frequency)-1}, "source": "maximum_nominal_population"}]
        if len(frequency) < 11:
            result["quality"]["reason"] = "能谱拟合至少需11点；已有响应保留为候选"
            return result
        analyzed = analyze(observation)
        result.update({key: analyzed[key] for key in ("fit_result", "quality", "analysis_tool")})
        result["ambiguous"] = bool(result["quality"].get("ambiguous_peaks"))
        if result["fit_result"]:
            fit = result["fit_result"]
            step = float(np.median(np.diff(frequency)))
            error = result["quality"].get("standard_errors", {}).get("frequency_hz", np.inf)
            result["quality"]["reliable"] = bool(result["quality"].get("reliable")
                and fit.get("linewidth_hz", 0) >= 2 * step and error <= step)
        return result
    if tool == "sq.xeb":
        depths, estimates, errors = [], [], []
        for depth in sorted({coords["depth"] for coords, _ in signals}):
            selected = [i for i, (coords, _) in enumerate(signals) if coords["depth"] == depth]
            ideal = np.array([signals[i][0]["ideal_p1"] for i in selected])
            measured = population[selected]
            weights = 2 * ideal - 1
            denominator = float(np.sum(weights**2))
            if denominator < 1e-8:
                raise ValueError("该深度理想输出均接近均匀，无法估计XEB")
            estimate = float(np.sum(weights * (2 * measured - 1)) / denominator)
            residual = weights * (2 * measured - 1) - estimate * weights**2
            empirical = float(np.std(residual, ddof=1) * np.sqrt(len(selected)) / denominator)
            shot_variance = sum(float(w*w*4*p*(1-p)/signals[i][1].shape[0]) for w, p, i in zip(weights, measured, selected)) / denominator**2
            depths.append(depth)
            estimates.append(estimate)
            errors.append(max(empirical, float(np.sqrt(shot_variance)), 1e-6))
        observation = {"tool": tool, "sweep": {"values": depths},
                       "measurement": {"i": estimates, "q": errors}}
        analyzed = analyze(observation)
        result.update({key: analyzed[key] for key in ("fit_result", "quality", "analysis_tool")})
        result["curve"] = observation
        result["note"] = "实际随机π/2序列与理想单比特模拟的相关估计；含SPAM，门相位和周期定义需设备验证，非CZ/RB保真度。"
        return result
    axis_key = "amplitude" if tool == "sq.piamp" else "delay_us"
    x = np.array([coords[axis_key] for coords, _ in signals])
    if tool == "sq.ramsey_df":
        delays = np.unique(x)
        if len(delays) < 5 or not np.allclose(np.diff(delays), np.diff(delays).mean(), rtol=1e-5):
            raise ValueError("Ramsey需要至少5个均匀延迟点")
        phase_order = np.array([0, np.pi/2, np.pi, 3*np.pi/2])
        p = []
        for delay in delays:
            selected = [i for i, (coords, _) in enumerate(signals) if coords["delay_us"] == delay]
            selected.sort(key=lambda i: signals[i][0]["phase_rad"])
            if len(selected) != 4 or not np.allclose([signals[i][0]["phase_rad"] for i in selected], phase_order):
                raise ValueError("每个Ramsey延迟必须含完整、不重复的四相位")
            p.append(population[selected])
        p = np.array(p)
        coherence = (p[:, 0] - p[:, 2] + 1j * (p[:, 1] - p[:, 3])) / 2
        result["quadratures"] = {"delay_us": delays.tolist(), "i": coherence.real.tolist(), "q": coherence.imag.tolist()}
        step = float(np.diff(delays).mean())
        nyquist = 0.5 / step
        guess = float(np.fft.fftfreq(len(delays), step)[np.argmax(abs(np.fft.fft(coherence)))])

        def residual(values):
            prediction = values[0] * np.exp(-delays / values[1]) * np.exp(1j * (2 * np.pi * values[2] * delays + values[3]))
            difference = prediction - coherence
            return np.r_[difference.real, difference.imag]

        amplitude_limit = max(1., 2*float(np.max(abs(coherence)))) if result.get('gate_response') else 1.
        fitted = least_squares(residual, [min(.4, amplitude_limit*.5), 15, guess, 0],
                               bounds=([0, 0.1, -nyquist, -2*np.pi], [amplitude_limit, 1000, nyquist, 2*np.pi]))
        score = 1 - float(np.sum(fitted.fun**2)) / max(float(np.sum(abs(coherence-coherence.mean())**2)), 1e-15)
        result["fit_result"] = {"t2_star_us": float(fitted.x[1]), "observed_rotation_mhz": float(fitted.x[2]),
                                "programmed_detuning_mhz": signals[0][0]["programmed_detuning_mhz"]}
        covariance = np.linalg.pinv(fitted.jac.T @ fitted.jac) * float(np.sum(fitted.fun**2)) / max(1, 2 * len(delays) - 4)
        uncertainty = np.sqrt(np.maximum(0, np.diag(covariance)))
        identifiable = bool(np.linalg.matrix_rank(fitted.jac) == 4 and np.isfinite(uncertainty).all())
        result["fit_result"]["t2_star_standard_error_us"] = float(uncertainty[1])
        result["fit_result"]["rotation_standard_error_mhz"] = float(uncertainty[2])
        result["quality"] = {"reliable": bool(fitted.success and score >= 0.9 and abs(fitted.x[2]) < 0.8 * nyquist),
                             "fit_r2": score,
                             "reason": "频率修正符号须由已知失谐对照验证，不自动写回驱动频率"}
        # A clean oscillation can determine rotation without covering the full
        # coherence decay. Keep that distinction explicit.
        result["quality"]["coherence_decay_covered"] = bool(delays.max() >= 2 * fitted.x[1])
        result["quality"]["coherence_uncertainty_acceptable"] = bool(identifiable and uncertainty[1] <= .25 * fitted.x[1])
        coord=signals[0][0]
        if coord.get('ramsey_convention_evidence'):
            from .ramsey_frequency import apply_convention
            apply_convention(result,state['drive_frequency_hz'],result['fit_result']['programmed_detuning_mhz'],
                dict(drive_slope_sign=coord['ramsey_drive_slope_sign'],
                     program_slope_sign=coord['ramsey_program_slope_sign'],evidence=coord['ramsey_convention_evidence']))
        return result
    response_key = 'mean_iq_projection' if result.get('gate_response') else 'nominal_excited_probability'
    result["curve"] = {axis_key: x.tolist(), response_key: population.tolist()}
    if len(x) < 5 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        result["quality"]["reason"] = "幅度/衰减拟合需要至少5个严格递增的采点"
        return result
    try:
        if tool == "sq.piamp":
            def model(a, offset, contrast, pi):
                return offset - contrast * np.cos(np.pi * a / pi)
            initial = [0.5, 0.4, state["pi_amplitude"]]
            bounds = ([-0.2, 0, 0.001], [1.2, 1, 3.2])
            if result.get('gate_response'):
                span = max(float(np.ptp(population)), .05)
                initial = [float((population.max()+population.min())/2), span/2, state['pi_amplitude']]
                bounds = ([float(population.min()-span), 0, .001], [float(population.max()+span), 2*span, 3.2])
            key = "pi_amplitude"
        else:
            def model(t, offset, contrast, tau):
                return offset + contrast * np.exp(-t / tau)
            contrast = float(population[0] - population[-1])
            initial = [float(population[-1]), max(.01, contrast) if tool == "sq.t1" else contrast, 30]
            bounds = ([-0.2, 0 if tool == "sq.t1" else -1.2, 0.1], [1.2, 1.2, 1000])
            key = "t1_us" if tool == "sq.t1" else "t2_echo_us"
        fitted, covariance = curve_fit(model, x, population, p0=initial, bounds=bounds, maxfev=10000)
        if not np.isfinite(covariance).all():
            raise ValueError("拟合协方差不确定，不能可靠接受参数")
        score = r2(population, model(x, *fitted))
        result["fit_result"] = {key: float(fitted[2]), "standard_error": float(np.sqrt(max(0, covariance[2, 2])))}
        coverage = float(x.max() / fitted[2])
        minimum_coverage = 1.25 if tool == "sq.piamp" else 2.0
        standard_error = result["fit_result"]["standard_error"]
        result["quality"] = {"reliable": bool(score >= 0.9 and coverage >= minimum_coverage
                                               and np.isfinite(standard_error) and standard_error <= (.15 if tool == "sq.piamp" else .25) * fitted[2]
                                               and result.get("response_detected")), "fit_r2": score,
                             "scan_coverage_ratio": coverage, "required_coverage_ratio": minimum_coverage,
                             "reason": "mean_iq_gate_response_fit_not_population" if result.get('gate_response') else "population_curve_fit_requires_human_review"}
        if tool=='sq.piamp':
            result['quality']['reliable'] = bool(result['quality']['reliable'] and standard_error <= .15*fitted[2]
                and .00101 < fitted[2] < 3.19999)
            result['quality']['includes_turnover'] = bool(x.min() < fitted[2] < x.max()/1.25)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        result["quality"]["reason"] = f"拟合失败：{type(error).__name__}"
    return result
