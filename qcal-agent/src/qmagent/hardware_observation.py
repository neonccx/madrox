"""Analyze receiver payloads using the same physical analysis as cloud sessions."""
import numpy as np
from .analysis_tools import analyze
from .cloud_analysis import analyze_cloud


def analyze_hardware_observation(observation):
    if 'cloud_points' not in observation:
        if observation['tool'] == 'sq.s21_df':
            raise ValueError('sq.s21_df需要cloud_points：每频率两种prepared_state的逐shot IQ')
        return analyze(observation)
    points = observation['cloud_points']
    if not isinstance(points, list) or not points:
        raise ValueError('cloud_points必须是非空列表')
    records, arrays = [], []
    for index, point in enumerate(points):
        records.append({'index': index, 'coordinates': point['coordinates'],
                        'role': point.get('role', 'signal')})
        arrays.append(np.asarray(point['iq'], dtype=float))
    target=observation.get('acquisition',{}).get('calibration_target')
    state=dict(observation.get('current_parameters', {}))
    if target=='pi_over_2_amplitude':state['pi_amplitude']=state['pi_over_2_amplitude']
    result = analyze_cloud(observation['tool'], records, arrays, state)
    if target=='pi_over_2_amplitude':
        # The shared cosine fit is y=b-c*cos(pi*a/Ahalf) for two half pulses.
        # Rename every update option too; never silently overwrite PiGate.amp.
        fit=result.get('fit_result',{})
        if 'pi_amplitude' in fit:fit[target]=fit.pop('pi_amplitude')
        for option in result.get('working_decision',{}).get('options',[]):
            for key in ('parameters','tolerance'):
                if 'pi_amplitude' in option[key]:option[key][target]=option[key].pop('pi_amplitude')
        result['note']='两次同相PiHalf脉冲的幅度扫描；拟合目标是每个π/2脉冲幅度，含SPAM，不是独立门保真度'
        result['calibration_target']=target
    result['acquisition_coverage'] = observation.get('acquisition_coverage', {
        'complete': None, 'saved_points': len(points),
        'note': '未提供计划清单，不能仅由接收点数推断完整性'})
    if observation['tool']=='sq.iqraw':
        from .initial_iq import initial_optimization_evidence
        result['initial_optimization']=initial_optimization_evidence(result,result['acquisition_coverage'].get('complete') is True)
    return result
