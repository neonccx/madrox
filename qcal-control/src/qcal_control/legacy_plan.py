"""Explicit plans for local lqcs; units are Hz/us externally, GHz/ns at sequencer."""
import copy
import math
import numpy as np
from qcal_control.scan_contract import CLOUD_SCAN_KEYS


def build(tool, q, scan, zpa_limits=None):
    if tool not in CLOUD_SCAN_KEYS or set(scan)-CLOUD_SCAN_KEYS[tool]:
        raise ValueError('Unknown tool or scan keys')
    if tool in {'sq.xeb', 'sq.s21_power2d'}:
        raise ValueError('Optional XEB/power2d has no validated local mapping')
    def count(key, default):
        n = scan.get(key, default)
        if type(n) is not int or not 5 <= n <= 501:
            raise ValueError(f'{key}: 5..501 integer required')
        return n
    def number(key, default):
        n = scan.get(key, default)
        if isinstance(n, bool) or not isinstance(n, (float, int)) or not math.isfinite(n):
            raise ValueError(f'{key}: finite number required')
        return float(n)
    def point(coords, ops=(), role='signal', patches=None, spec=False):
        return dict(coordinates=coords, operations=list(ops), role=role, patches=patches or {}, spectroscopy=spec)
    refs = [point({}, role='reference_0'), point({}, [('PiGate',0,None,0)], role='reference_1')]
    if tool == 'sq.iqraw':
        return refs
    points = []
    if tool.startswith('sq.s21') or tool == 'sq.spectroscopy':
        drive = tool == 'sq.spectroscopy'
        center = number('frequency_center_hz', q['f10' if drive else 'fread']*1e9)
        span = number('frequency_span_hz', 20e6)
        maximum_span=1e9 if drive else 300e6
        if not 0 < span <= maximum_span or not span/2 < center < 20e9:
            raise ValueError('Frequency scan out of supported range')
        default_frequency_points=21 if tool=='sq.s21_zpa2d' else 101
        frequencies = np.linspace(center-span/2,center+span/2,count('frequency_points',default_frequency_points))
        rows=[None]
        if tool == 'sq.s21_zpa2d':
            if zpa_limits is None:
                raise ValueError('Explicit lab-confirmed read-window ZPA limits are required')
            bias=number('zpa_center',q['ReadIn']['zpa']);width=number('zpa_span',.01)
            rows=np.linspace(bias-width/2,bias+width/2,count('zpa_points',10))
            if width<=0 or rows[0]<zpa_limits[0] or rows[-1]>zpa_limits[1]:
                raise ValueError('Read-window ZPA exceeds confirmed limits')
        for row in rows:
            for pair,f in enumerate(frequencies):
                patches={'f10' if drive else 'fread':float(f/1e9)}
                patches['fc' if drive else 'fc_read']=float(f/1e9-(q['f10']-q['fc'] if drive else q['fread']-q['fc_read']))
                if drive and 'f21' in q:
                    # The sequencer computes DRAG from f21-f10. Moving the
                    # carrier must preserve this nominal envelope parameter;
                    # it does not measure or calibrate the physical f21.
                    patches['f21']=float(f/1e9+(q['f21']-q['f10']))
                coords={'frequency_hz':float(f)}
                if row is not None:
                    patches['ReadIn.zpa']=float(row);coords['z_bias']=float(row)
                if tool == 'sq.s21_df':
                    for prepared in (0,1):
                        points.append(point(coords|dict(pair_id=pair,prepared_state=prepared),
                            [('PiGate',0,None,0)] if prepared else [],patches=patches))
                else:
                    points.append(point(coords,patches=patches,spec=drive))
        return (refs if drive else [])+points
    if tool == 'sq.piamp':
        low=number('amplitude_min',0);high=number('amplitude_max',min(q['PiGate']['amp']*2.2,3))
        if not 0<=low<high<=3.2:
            raise ValueError('Amplitude outside supported range; lab limits must also be checked')
        return refs+[point(dict(amplitude=float(a)),[('PiGate',0,float(a),0)])
                     for a in np.linspace(low,high,count('amplitude_points',61))]
    maximum=number('delay_max_us',12 if tool=='sq.ramsey_df' else 80)
    if not 0<maximum<=90:
        raise ValueError('Delay must be in (0,90] us')
    detuning=number('programmed_detuning_mhz',.3)
    for d in np.linspace(0,maximum,count('delay_points',81)):
        coords=dict(delay_us=float(d))
        if tool=='sq.t1':
            ops=[('PiGate',0,None,0),(None,float(d*1000),None,0)]
        elif tool=='sq.t2_echo':
            ops=[('PiHalf',0,None,0),('PiGate',float(d*500),None,np.pi/2),('PiHalf',float(d*500),None,0)]
        else:
            for phase in (0.,np.pi/2,np.pi,3*np.pi/2):
                points.append(point(coords|dict(phase_rad=phase,programmed_detuning_mhz=detuning),
                    [('PiHalf',0,None,0),('PiHalf',float(d*1000),None,float(phase+2*np.pi*detuning*d))]))
            continue
        points.append(point(coords,ops))
    return refs+points


def pulsed_spectroscopy_plan(plan):
    """Use exactly the PiGate preparation envelope at each scanned drive frequency."""
    if plan['tool']!='sq.spectroscopy':
        raise ValueError('Pulsed spectrum variant requires spectroscopy')
    plan=copy.deepcopy(plan)
    for point in plan['points']:
        if point['role']=='signal':
            point['spectroscopy']=False
            point['operations']=[('PiGate',0,None,0)]
    plan['excitation_variant']='Gaussian PiGate-envelope pulsed frequency scan; not continuous-wave spectroscopy'
    return plan


def pi_half_plan(plan):
    """Two same-phase PiHalf pulses: the first maximum is a single pi/2 amplitude."""
    if plan['tool']!='sq.piamp':raise ValueError('Amplitude plan required')
    result=copy.deepcopy(plan)
    for point in result['points']:
        if point['role']=='signal':
            amp=point['coordinates']['amplitude']
            point['operations']=[('PiHalf',0,amp,0),('PiHalf',0,amp,0)]
    result['calibration_target']='pi_over_2_amplitude'
    result['excitation_variant']='Two consecutive same-phase PiHalf pulses; scan each pulse amplitude'
    return result


def ramsey_phase_probe_plan(plan,*,drive_offset_hz=-250000.,phase_detuning_mhz=.3,delay_max_us=1.):
    """Three signed contrasts preserving the explicit grid and fresh references."""
    if plan['tool']!='sq.ramsey_df':raise ValueError('Ramsey plan required')
    plan=copy.deepcopy(plan)
    q=next(q for q in plan['registry_snapshot'] if q['__name__']==plan['qubit'])
    if not (.1<=phase_detuning_mhz<=2 and .1<=delay_max_us<=1 and 1e5<=abs(drive_offset_hz)<=2e6):
        raise ValueError('Ramsey probe controls outside supported range')
    scan=dict(plan['scan']);count=scan.get('delay_points',13)
    if type(count) is not int or not 5<=count<=33:
        raise ValueError('Ramsey probe delay_points must be an integer in 5..33')
    scan.update(delay_max_us=min(delay_max_us,scan.get('delay_max_us',delay_max_us)),delay_points=count,
                                      programmed_detuning_mhz=phase_detuning_mhz)
    points=[]
    for group,offset,program in [(0,0.,phase_detuning_mhz),(1,0.,-phase_detuning_mhz),(2,drive_offset_hz,-phase_detuning_mhz)]:
        part=build('sq.ramsey_df',q,scan|dict(programmed_detuning_mhz=program))
        for point in part:
            point['coordinates'].update(ramsey_probe_group=group,drive_probe_offset_hz=offset,
                                        probe_programmed_detuning_mhz=program)
            point['patches'].update(f10=q['f10']+offset/1e9,fc=q['fc']+offset/1e9)
            if 'f21' in q:point['patches']['f21']=q['f21']+offset/1e9
        points.extend(part)
    plan.update(points=points,expected_points=len(points),scan=scan,
        excitation_variant=f'Three four-phase Ramsey contrasts: phase-ramp +/-{phase_detuning_mhz:g} MHz and drive {drive_offset_hz/1e6:g} MHz')
    return plan


def attach_ramsey_convention(plan,convention,evidence):
    plan=copy.deepcopy(plan)
    for point in plan['points']:
        if point['role']=='signal':
            point['coordinates'].update(ramsey_drive_slope_sign=convention['drive_slope_sign'],
                ramsey_program_slope_sign=convention['program_slope_sign'],ramsey_convention_evidence=evidence)
    return plan


def compile_point(point, original_reg, qubit, wiring=None):
    import sequencer
    from qcal_control.lab import common
    from sequencer.sequence import Sequence, sq_operation
    reg=sequencer.Registry([copy.deepcopy(d) for d in original_reg])
    q=reg[qubit]
    for key,value in point['patches'].items():
        if '.' in key:
            parent,child=key.split('.');q[parent][child]=value
        else:
            q[key]=value
    seq=Sequence();end=0.
    if point['spectroscopy']:
        from qcal_control.lab.spectroscopy import calculate_spec_amp
        amp=calculate_spec_amp(1000.,q['PiGate']['length'],q['PiGate']['amp'])
        end=sq_operation.xy_flat_top_drive(seq,q,start=0.,amp=amp,length=1000.,w=2.)
        sq_operation.z_gate(seq,q,0.,q['PiGate']['zpa'],end)
    else:
        for name,delay,amp,phase in point['operations']:
            end+=delay
            if name:
                end=sq_operation.xy_gate(seq,q,start=end,phase=phase,amp=amp,gate_name=name)
    if point.get('z_pulse'):
        pulse=point['z_pulse']
        sq_operation.z_gate(seq,q,pulse['start_ns'],pulse['amplitude'],pulse['length_ns'])
        end=max(end,pulse['start_ns']+pulse['length_ns'])
    common.add_readout_sequence(seq,reg,[qubit],end)
    common.align_shared_hardware(reg,qubit,wiring if wiring is not None else common.load_wiring())
    return seq,reg
