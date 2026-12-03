"""Paired nominal-state readout selection, not a pure readout-fidelity claim."""
import numpy as np
from .analysis_tools import iq_gate


def fit_local_separation(curve, selected):
    """Concave quadratic vertex within measured neighbours, never extrapolate."""
    rows=curve[max(0,selected-2):min(len(curve),selected+3)]
    if len(rows)<5:
        return None
    origin=curve[selected]['frequency_hz']
    scale=(rows[-1]['frequency_hz']-rows[0]['frequency_hz'])/2
    if scale<=0:
        return None
    x=np.array([(r['frequency_hz']-origin)/scale for r in rows])
    y=np.array([r['normalized_distance'] for r in rows])
    if not np.isfinite(y).all() or np.ptp(y)<=1e-12:
        return None
    a,b,c=np.polyfit(x,y,2)
    score=1-float(np.sum((np.polyval([a,b,c],x)-y)**2)/np.sum((y-y.mean())**2))
    if a>=-1e-12 or score<.7:
        return None
    vertex=-b/(2*a)
    if not x[0]<vertex<x[-1]:
        return None
    return {'frequency_hz':float(origin+scale*vertex),'model':'local_quadratic_normalized_distance',
            'fit_r2':score,'origin_hz':origin,'scale_hz':scale,
            'coefficients':[float(a),float(b),float(c)],
            'interval_hz':[rows[0]['frequency_hz'],rows[-1]['frequency_hz']]}


def analyze_readout_refinement(records, arrays):
    pairs = {}
    for record, iq in zip(records, arrays):
        coordinate = record['coordinates']
        frequency = coordinate['frequency_hz']
        state = coordinate['prepared_state']
        if state not in (0, 1) or state in pairs.setdefault(frequency, {}):
            raise ValueError('双态扫描出现非法或重复制备态')
        pairs[frequency][state] = iq[:, 0, :]
    curve, missing = [], []
    for frequency, groups in sorted(pairs.items()):
        if set(groups) != {0, 1}:
            missing.append(frequency)
            continue
        a, b = groups[0], groups[1]
        points = np.concatenate([a, b])
        gate = iq_gate({'i': points[:, 0].tolist(), 'q': points[:, 1].tolist(),
                        'prepared_state': [0]*len(a) + [1]*len(b)})
        noise = float(np.sqrt((np.var(a, axis=0, ddof=1).sum() + np.var(b, axis=0, ddof=1).sum()) / 2))
        distance = float(np.linalg.norm(b.mean(axis=0) - a.mean(axis=0)))
        metrics = gate.get('metrics', {})
        accuracy = float(metrics.get('assignment_fidelity', .5))
        count = len(a[1::2]) + len(b[1::2])
        curve.append({'frequency_hz': frequency, 'center_distance': distance,
                      'pooled_rms_noise': noise, 'normalized_distance': distance / max(noise, 1e-15),
                      'heldout_accuracy': accuracy, 'f0': metrics.get('f0', .5), 'f1': metrics.get('f1', .5),
                      'accuracy_standard_error': float(np.sqrt(accuracy*(1-accuracy)/max(count, 1))),
                      'shots_0': len(a), 'shots_1': len(b),
                      'mean_0': a.mean(axis=0).tolist(), 'mean_1': b.mean(axis=0).tolist()})
    result = {'fit_result': {}, 'quality': {'reliable': False}, 'hardware_validated': False,
              'paired_coverage': {'complete': bool(curve) and not missing, 'missing_frequencies_hz': missing},
              'discrimination_curve': curve, 'response_detected': False,
              'note': '名义制备含SPAM；按偶数shots拟合、奇数shots留出。扫描选频存在选择偏差，须新批IQ独立复测。'}
    if len(curve) < 5 or missing:
        result['quality']['reason'] = '至少5个完整双态频率点；不补造缺失态'
        return result
    # A frequency needs neighbouring support; do not maximize an isolated spike.
    scores = np.array([row['heldout_accuracy'] for row in curve])
    stable = np.convolve(scores, np.ones(3)/3, mode='valid')
    center = int(np.argmax(stable)) + 1
    neighbours = range(max(1, center-1), min(len(curve)-1, center+2))
    selected = max(neighbours, key=lambda i: (scores[i], -abs(i-center)))
    best = curve[selected]
    detected = bool(best['heldout_accuracy'] >= .65 and stable.max() >= .6)
    result['response_detected'] = detected
    if detected:
        fitted=fit_local_separation(curve,selected)
        result['frequency_optimization_fit']=fitted or {'model':'measured_candidate_fallback',
            'reason':'没有凹形且顶点位于实测邻域内的可信二次拟合'}
        result['fit_result'] = {'readout_frequency_hz': fitted['frequency_hz'] if fitted else best['frequency_hz']}
        result['frequency_reliable'] = True
        result['quality'] = {'reliable': True, 'reason': '双态实测暂用候选，独立IQ验证尚未完成'}
    return result
