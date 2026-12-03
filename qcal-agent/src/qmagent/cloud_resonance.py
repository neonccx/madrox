"""Peak/dip candidates in measured readout response, separate from acceptance.

This is an empirical Lorentzian power-response model, not a calibrated complex
S-parameter model. Phase is preserved as evidence, not forced into a notch fit.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit, least_squares
from scipy.signal import argrelmin, find_peaks


def _inject_seed_dip(candidates, frequency, amplitude, noise, seed_frequency_hz):
    """Guarantee a dip candidate near the configured readout seed.

    A giant line artifact (standing wave, a neighbour's cavity) can dominate
    the global prominence ranking so the qubit's own asymmetric-baseline dip
    near its seed never becomes a candidate; the model then never scans it.
    Inject the strongest local minimum within ±5 MHz of the seed, honestly
    scored against the lower of its two local baselines."""
    if seed_frequency_hz is None or not frequency[0] <= seed_frequency_hz <= frequency[-1]:
        return False
    if any(c['kind'] == 'dip' and abs(c['frequency_hz'] - seed_frequency_hz) <= 5e6
           for c in candidates):
        return False
    window = np.abs(frequency - seed_frequency_hz) <= 5e6
    minima = [int(i) for i in argrelmin(amplitude, order=2)[0] if window[i]]
    if not minima:
        return False
    index = min(minima, key=lambda i: amplitude[i])
    side = [i for i in range(len(frequency)) if window[i]]
    left = [i for i in side if i < index][-5:]
    right = [i for i in side if i > index][:5]
    if left and right:
        baseline = min(np.median(amplitude[left]), np.median(amplitude[right]))
    else:
        baseline = float(np.median(amplitude[side]))
    candidates.append({"frequency_hz": float(frequency[index]), "index": index,
                       "kind": "dip", "prominence": float(baseline - amplitude[index]),
                       "prominence_snr": float((baseline - amplitude[index]) / noise),
                       "edge_hit": bool(index < 2 or index >= len(frequency) - 2),
                       "seed_proximity": True})
    return True


def analyze_resonance(frequencies, iq_arrays, *, averaged=False, seed_frequency_hz=None) -> dict:
    frequency = np.asarray(frequencies, dtype=float)
    order = np.argsort(frequency)
    frequency = frequency[order]
    arrays = [iq_arrays[i] for i in order]
    means = np.array([values[:, 0, :].mean(axis=0) for values in arrays])
    amplitude = np.linalg.norm(means, axis=1)
    shot_error = np.array([np.linalg.norm(values[:, 0, :].std(axis=0, ddof=1))
                           / np.sqrt(len(values)) if len(values) > 1 else (0. if averaged else np.inf) for values in arrays])
    result = {"candidates": [], "fit_result": {}, "quality": {"reliable": False},
              "frequency_reliable": False, "linewidth_reliable": False,
              "ambiguous": False, "response_summary": {}}
    if averaged:
        result['measurement_semantics'] = 'averaged IQ only; shot uncertainty unavailable; noise estimated from trace roughness'
    # Bounded plot-equivalent evidence; retain selected extrema and neighbors below.
    selected = set(np.linspace(0, len(frequency) - 1, min(32, len(frequency))).astype(int))
    if len(frequency) < 5 or np.any(np.diff(frequency) <= 0):
        result["quality"]["reason"] = "至少需要5个不同频率点"
    else:
        step = float(np.median(np.diff(frequency)))
        roughness = float(1.4826 * np.median(abs(np.diff(amplitude) - np.median(np.diff(amplitude)))) / np.sqrt(2))
        noise = max(float(np.median(shot_error)), roughness, float(np.max(amplitude)) * 1e-8, 1e-12)
        threshold = 5 * noise
        candidates = []
        for kind, sign in (("peak", 1), ("dip", -1)):
            indices, properties = find_peaks(sign * amplitude, prominence=threshold)
            for index, prominence in zip(indices, properties["prominences"]):
                candidates.append({"frequency_hz": float(frequency[index]), "index": int(index),
                                   "kind": kind, "prominence": float(prominence),
                                   "prominence_snr": float(prominence / noise),
                                   "edge_hit": bool(index < 2 or index >= len(frequency) - 2)})
        candidates.sort(key=lambda item: item["prominence"], reverse=True)
        # Do not silently accept a response whose strongest excursion is at a boundary.
        edge_index = int(np.argmax(abs(amplitude - np.median(amplitude))))
        if edge_index in (0, len(frequency) - 1) and abs(amplitude[edge_index] - np.median(amplitude)) > threshold:
            candidates.insert(0, {"frequency_hz": float(frequency[edge_index]), "index": edge_index,
                                  "kind": "peak" if amplitude[edge_index] > np.median(amplitude) else "dip",
                                  "prominence": float(abs(amplitude[edge_index] - np.median(amplitude))),
                                  "prominence_snr": float(abs(amplitude[edge_index] - np.median(amplitude)) / noise),
                                  "edge_hit": True})
        if _inject_seed_dip(candidates, frequency, amplitude, noise, seed_frequency_hz):
            result['seed_candidate_injected'] = True
        for index, candidate in enumerate(candidates):
            candidate['candidate_id'] = f'resonance_{index+1:03d}'
            candidate['kind_label'] = '谷' if candidate['kind']=='dip' else '峰'
            candidate['target_assignment'] = 'unconfirmed'
            left, right = 0, len(frequency)-1
            neighbors = sorted(c['index'] for c in candidates if c['index'] != candidate['index'])
            below = [i for i in neighbors if i < candidate['index']]
            above = [i for i in neighbors if i > candidate['index']]
            if below:
                left = (below[-1]+candidate['index'])//2
            if above:
                right = (above[0]+candidate['index'])//2
            local = dict(fit_result={}, quality=dict(reliable=False), frequency_reliable=False, linewidth_reliable=False)
            if not candidate['edge_hit'] and right-left >= 6:
                _fit_power_response(local, frequency[left:right+1], amplitude[left:right+1], candidate, step)
            candidate['local_analysis'] = local
            candidate['fit_window_hz'] = [float(frequency[left]), float(frequency[right])]
            # A peak and an adjacent dip can be two sides of one asymmetric
            # complex response. Fit IQ with a free complex residue, rather than
            # assigning a symmetric Lorentzian independently to each extremum.
            same_kind = sorted(c['index'] for c in candidates
                               if c['kind'] == candidate['kind'] and c['index'] != candidate['index'])
            lo = max([0]+[(i+candidate['index'])//2 for i in same_kind if i<candidate['index']])
            hi = min([len(frequency)-1]+[(i+candidate['index'])//2 for i in same_kind if i>candidate['index']])
            candidate['complex_response_fit'] = fit_complex_response(frequency[lo:hi+1], means[lo:hi+1],
                                                                     candidate['frequency_hz'])
        groups = []
        for candidate in candidates:
            fit = candidate['complex_response_fit']
            if not fit.get('reliable'):
                continue
            match = next((g for g in groups if abs(g['frequency_hz']-fit['frequency_hz'])
                          <= max(step, min(g['linewidth_hz'],fit['linewidth_hz'])/4)), None)
            if match is None:
                match = dict(response_group_id=f'response_{len(groups)+1:03d}',
                             frequency_hz=fit['frequency_hz'], linewidth_hz=fit['linewidth_hz'],
                             candidate_ids=[], target_assignment='unconfirmed')
                groups.append(match)
            match['candidate_ids'].append(candidate['candidate_id'])
            candidate['response_group_id'] = match['response_group_id']
        result['response_groups'] = groups
        result.update(candidates=candidates, sampling_step_hz=step,
                      amplitude_noise_estimate=noise)
        if candidates:
            best = candidates[0]
            result["ambiguous"] = len(candidates) > 1
            result['target_assignment'] = 'requires_human_mapping' if len(candidates) > 1 else 'single_candidate_unconfirmed'
            for candidate in candidates:
                selected.update(range(max(0, candidate["index"] - 2), min(len(frequency), candidate["index"] + 3)))
            result["quality"]["reason"] = "发现候选响应；频率、线宽和最佳读出分别判断"
            if not best["edge_hit"] and not result["ambiguous"]:
                _fit_power_response(result, frequency, amplitude, best, step)
        else:
            result["quality"]["reason"] = "未发现超过背景起伏和采样噪声的明显峰谷"
    indices = sorted(selected)
    result["response_summary"] = {
        "frequency_hz": frequency[indices].tolist(), "amplitude": amplitude[indices].tolist(),
        "phase_rad": np.arctan2(means[indices, 1], means[indices, 0]).tolist(),
        "original_points": len(frequency), "units": "receiver_units; phase_rad",
        "selection": "uniform subset plus candidate neighborhoods; not full raw data",
    }
    return result


def fit_complex_response(frequency, means, initial_frequency):
    """Empirical complex pole + linear background + cable phase; no qubit mapping.

    Covariance is local and omits model/background/systematic uncertainty.
    Multiple fitted extrema may describe the same response, not separate modes.
    """
    if len(frequency) < 15:
        return dict(reliable=False, reason='At least 15 points for complex fit')
    span = float(np.ptp(frequency)); origin = float((frequency[0]+frequency[-1])/2)
    x = (frequency-origin)/span
    z = means[:,0]+1j*means[:,1]
    scale = float(np.median(abs(z)))
    if scale <= 0:
        return dict(reliable=False, reason='Zero response')
    z = z/scale
    count=max(5,len(x)//8)
    edges=np.r_[0:count,len(x)-count:len(x)]
    slope,phase=np.polyfit(x[edges],np.unwrap(np.angle(z))[edges],1)
    def model(p):
        return (p[0]+1j*p[1]+(p[2]+1j*p[3])*x+
                (p[4]+1j*p[5])/(1+2j*(x-p[6])/np.exp(p[7])))*np.exp(1j*p[8]*x)
    def residual(p):
        r=model(p)-z
        return np.r_[r.real,r.imag]
    try:
        fits=[]
        center=float(np.clip((initial_frequency-origin)/span,-.49,.49))
        for width in (.03,.1,.3):
            p=[np.cos(phase),np.sin(phase),0,0,-.5,0,center,np.log(width),slope]
            fit=least_squares(residual,p,bounds=([-5]*6+[-.5,np.log(.0001),slope-15],
                                               [5]*6+[.5,np.log(2),slope+15]),max_nfev=2000)
            if fit.success:
                fits.append(fit)
        if not fits:
            raise ValueError('No converged fit')
        fit=min(fits,key=lambda v:float(v.fun@v.fun))
        variance=float(fit.fun@fit.fun)/max(1,2*len(x)-9)
        covariance=np.linalg.pinv(fit.jac.T@fit.jac)*variance
        score=1-float(fit.fun@fit.fun)/max(float(np.sum(abs(z-z.mean())**2)),1e-24)
        center=origin+span*fit.x[6];width=span*np.exp(fit.x[7])
        error=float(np.sqrt(max(0,covariance[6,6]))*span)
        step=float(np.max(np.diff(frequency)))
        checks=dict(fit_r2=score>=.95,sampling=width>=4*step,
                    coverage=min(center-frequency[0],frequency[-1]-center)>=width,
                    frequency_uncertainty=error<=min(step,width/10),
                    not_at_bound=not bool(np.any(fit.active_mask)),
                    identifiable=bool(np.linalg.matrix_rank(fit.jac)==9))
        return dict(reliable=bool(all(checks.values())),model='complex pole + linear complex background + cable phase',
            frequency_hz=float(center),linewidth_hz=float(width),frequency_standard_error_hz=error,
            fit_r2=score,checks={k:bool(v) for k,v in checks.items()},
            uncertainty_method='local least-squares covariance; systematic/model errors excluded',
            target_assignment='unconfirmed')
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return dict(reliable=False,reason=str(exc))


def _fit_power_response(result, frequency, amplitude, candidate, step):
    span = float(np.ptp(frequency))
    origin = float(frequency[0])
    x = (frequency - origin) / span
    y = amplitude**2
    y /= max(float(np.max(y)), 1e-24)
    sign = 1 if candidate["kind"] == "peak" else -1
    center = (candidate["frequency_hz"] - origin) / span

    def model(x, baseline, slope, height, center, width):
        return baseline + slope * (x - .5) + height / (1 + ((x - center) / width)**2)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            fit, covariance = curve_fit(
                model, x, y, p0=[float(np.median(y)), 0, sign * float(np.ptp(y)), center, .03],
                bounds=([-2, -4, 0 if sign > 0 else -4, 0, step / span / 20],
                        [2, 4, 4 if sign > 0 else 0, 1, 1]), maxfev=20000)
        if not np.isfinite(covariance).all():
            raise ValueError("拟合协方差无效")
        residual = float(np.sum((y - model(x, *fit))**2))
        score = 1 - residual / max(float(np.sum((y - y.mean())**2)), 1e-24)
        width = float(2 * fit[4] * span)
        frequency_error = float(np.sqrt(max(0, covariance[3, 3])) * span)
        width_error = float(2 * np.sqrt(max(0, covariance[4, 4])) * span)
        fit_frequency = float(origin + fit[3] * span)
        margin = min(fit_frequency - frequency[0], frequency[-1] - fit_frequency)
        resolved = width / step
        frequency_ok = bool(score >= .9 and resolved >= 2 and margin >= width
                            and frequency_error <= min(step, width / 10)
                            and abs(fit_frequency - candidate["frequency_hz"]) <= 2 * step)
        linewidth_ok = bool(frequency_ok and resolved >= 5 and width_error <= width / 4)
        result.update(frequency_reliable=frequency_ok, linewidth_reliable=linewidth_ok,
                      empirical_fit={"model": "Lorentzian power response with linear background",
                                     "frequency_hz": fit_frequency, "frequency_standard_error_hz": frequency_error,
                                     "fwhm_hz": width, "fwhm_standard_error_hz": width_error,
                                     "points_per_fwhm": resolved, "fit_r2": score})
        result["quality"].update(reliable=frequency_ok, fit_r2=score)
        if frequency_ok:
            result["fit_result"]["readout_frequency_hz"] = fit_frequency
        if linewidth_ok:
            result["fit_result"]["response_fwhm_hz"] = width
    except (ValueError, RuntimeError, OptimizeWarning, FloatingPointError):
        result["quality"]["reason"] = "候选可见，但经验响应拟合不能确认频率和线宽"
