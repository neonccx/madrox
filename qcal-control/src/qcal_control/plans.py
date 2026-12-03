"""Bounded experimental plans; all angles rad and times ns. No hardware imports."""
from copy import deepcopy
import itertools
import math
import json
from .gates import CZPulse, finite, lower_operations
from .cz_waveforms import NATIVE_CZ_REVISION

EXPERIMENTS = (
    'phase.verify', 'pair.iqraw', 'pair.swap', 'pair.zz',
    'pair.cz_coarse', 'pair.cz_phase', 'pair.cz_local_phase', 'pair.cz_echo',
)
from .cz_plans import EXPERIMENTS as CZ_EXPERIMENTS, matched_phase_reference, PHASE_REFERENCE_PROTOCOL, PHASE_ZERO_PROTOCOL, _interleave_zero_phase_points, _legacy_zero_phase_points, PHASE_ZERO_POINT_ORDER, LOCAL_ZERO_POINT_ORDER
EXPERIMENTS += CZ_EXPERIMENTS
from .cz_prerequisite_plans import EXPERIMENTS as CORE_PREREQUISITE_EXPERIMENTS
from .cz_pi21 import EXPERIMENTS as PI21_EXPERIMENTS
from .cz_phase_verify import EXPERIMENTS as PHASE_EXPERIMENTS
from .cz_pi01 import EXPERIMENTS as PI01_EXPERIMENTS
PREREQUISITE_EXPERIMENTS=CORE_PREREQUISITE_EXPERIMENTS+PI21_EXPERIMENTS
EXPERIMENTS += PREREQUISITE_EXPERIMENTS
EXPERIMENTS += PHASE_EXPERIMENTS
EXPERIMENTS += PI01_EXPERIMENTS
from .coherence import EXPERIMENTS as COHERENCE_EXPERIMENTS
EXPERIMENTS += COHERENCE_EXPERIMENTS
from .cz_irb import EXPERIMENT as IRB_EXPERIMENT
EXPERIMENTS += (IRB_EXPERIMENT,)
MAX_POINTS = 512
MAX_SHOTS = 1000


def _axis(scan, name, default=None):
    values = scan.get(name, default)
    if not isinstance(values, (list, tuple)) or not values or len(values) > MAX_POINTS:
        raise ValueError(name + ' requires a nonempty bounded list')
    return [finite(x, name) for x in values]


def _xy(q, gate='PiHalf', phase=0.):
    return dict(op='xy', qubit=q, gate=gate, phase_rad=phase)


def build(experiment, qubits, scan, devices, shots=256, cz=None):
    if experiment == IRB_EXPERIMENT:
        from .cz_irb import build as build_irb
        return build_irb(experiment, qubits, scan, devices, shots, cz)
    if isinstance(scan,dict) and 'point_budget' in scan and experiment!='pair.cz_validate':
        raise ValueError('point_budget is supported only for pair.cz_validate')
    if experiment in COHERENCE_EXPERIMENTS:
        from .coherence import build as build_coherence
        return build_coherence(experiment,qubits,scan,devices,shots,cz)
    if experiment in PI01_EXPERIMENTS:
        from .cz_pi01 import build as build_pi01
        return build_pi01(experiment,qubits,scan,devices,shots,cz)
    if experiment in PI21_EXPERIMENTS:
        from .cz_pi21 import build as build_pi21
        return build_pi21(experiment,qubits,scan,devices,shots,cz)
    if experiment in PHASE_EXPERIMENTS:
        from .cz_phase_verify import build as build_phase
        return build_phase(experiment,qubits,scan,devices,shots,cz)
    if experiment in CORE_PREREQUISITE_EXPERIMENTS:
        from .cz_prerequisite_plans import build as build_prerequisite
        return build_prerequisite(experiment,qubits,scan,devices,shots,cz)
    if experiment in CZ_EXPERIMENTS:
        from .cz_plans import build as build_cz
        return build_cz(experiment,qubits,scan,devices,shots,cz)
    if experiment not in EXPERIMENTS:
        raise ValueError('unknown experiment: ' + str(experiment))
    qs = tuple(qubits)
    count = 1 if experiment == 'phase.verify' else 2
    if len(qs) != count or len(set(qs)) != count or any(q not in devices for q in qs):
        raise ValueError('experiment requires distinct known targets')
    if type(shots) is not int or not 256 <= shots <= MAX_SHOTS:
        raise ValueError('shots must be an integer in [256, 1000]')
    if not isinstance(scan, dict):
        raise ValueError('scan must be a mapping')
    matched = matched_phase_reference(scan) if experiment in ('pair.cz_phase','pair.cz_local_phase') else False
    zero_reference = matched and scan['phase_reference_protocol'] == PHASE_ZERO_PROTOCOL
    local_preparation = scan.get('local_preparation_protocol')
    if 'local_preparation_protocol' in scan and (
            experiment != 'pair.cz_local_phase' or not zero_reference or
            local_preparation != 'matched_control_ground_wait_v1'):
        raise ValueError('local_preparation_protocol requires zero-referenced local phase and matched_control_ground_wait_v1')
    pulse = None
    if experiment in ('pair.swap','pair.cz_coarse','pair.cz_phase','pair.cz_local_phase','pair.cz_echo'):
        pulse = CZPulse.from_dict(cz or {})
        if set(pulse.qubits) != set(qs):
            raise ValueError('CZ profile targets do not match plan targets')
    points = []

    def add(ops, **coordinates):
        if len(points) >= MAX_POINTS:
            raise ValueError('plan exceeds point budget of ' + str(MAX_POINTS))
        compiled = lower_operations(ops, {q: devices[q] for q in qs})
        if compiled['duration_ns'] > 80000:
            raise ValueError('circuit exceeds 80000 ns sequence budget')
        points.append(dict(index=len(points), coordinates=coordinates, operations=deepcopy(ops)))

    for bits in itertools.product((0,1), repeat=count):
        add([_xy(q,'PiGate') for q,b in zip(qs,bits) if b],
            role='reference',prepared_bits=''.join(map(str,bits)))
    if experiment == 'phase.verify':
        for angle in _axis(scan,'angles_rad'):
            for beta in (0.,math.pi/2):
                add([_xy(qs[0]),dict(op='vz',qubit=qs[0],angle_rad=angle),_xy(qs[0],phase=beta)],
                    role='signal',angle_rad=angle,analysis_phase_rad=beta)
    elif experiment == 'pair.iqraw':
        pass
    elif experiment in ('pair.swap','pair.cz_coarse'):
        for amp,t in itertools.product(_axis(scan,'amplitudes',[pulse.amplitude]),_axis(scan,'durations_ns')):
            d=pulse.to_dict();d.update(amplitude=amp,duration_ns=t,phase_compensation_verified=False)
            CZPulse.from_dict(d)
            bits='10' if experiment=='pair.swap' else '11'
            add([_xy(q,'PiGate') for q,b in zip(qs,bits) if b=='1']+[dict(op='cz',pulse=d)],
                role='signal',amplitude=amp,duration_ns=t,prepared_bits=bits)
    elif experiment == 'pair.cz_phase' and matched:
        for control,beta,enabled in itertools.product((0,1),_axis(scan,'phases_rad'),(False,True)):
            preparation = [_xy(qs[0],'PiGate')] if control else [dict(op='wait',
                duration_ns=lower_operations([_xy(qs[0],'PiGate')],devices)['duration_ns'])]
            ops=preparation+[_xy(qs[1])]
            if enabled:
                d=pulse.to_dict();d['phase_compensation_verified']=False
                ops.append(dict(op='cz',pulse=d))
            else:
                ops.append(dict(op='wait',duration_ns=pulse.duration_ns))
            ops.append(_xy(qs[1],phase=beta))
            add(ops,role='signal',control_state=control,cz_enabled=enabled,
                analysis_phase_rad=beta,delay_ns=None,target=qs[1])
        if zero_reference:
            for control,beta in itertools.product((0,1),_axis(scan,'phases_rad')):
                preparation=[_xy(qs[0],'PiGate')] if control else [dict(op='wait',
                    duration_ns=lower_operations([_xy(qs[0],'PiGate')],devices)['duration_ns'])]
                add(preparation+[_xy(qs[1]),dict(op='wait',duration_ns=0.),_xy(qs[1],phase=beta)],
                    role='phase_zero_reference',control_state=control,cz_enabled=False,
                    analysis_phase_rad=beta,delay_ns=None,target=qs[1])
    elif experiment in ('pair.zz','pair.cz_phase'):
        delays=_axis(scan,'delays_ns') if experiment=='pair.zz' else [None]
        for control,t,beta in itertools.product((0,1),delays,_axis(scan,'phases_rad')):
            ops=[_xy(qs[0],'PiGate')] if control else []
            ops.append(_xy(qs[1]))
            if t is not None:
                if t < 0:raise ValueError('delay must be nonnegative')
                ops.append(dict(op='wait',duration_ns=t))
            else:
                d=pulse.to_dict();d['phase_compensation_verified']=False
                ops.append(dict(op='cz',pulse=d))
            ops.append(_xy(qs[1],phase=beta))
            add(ops,role='signal',control_state=control,analysis_phase_rad=beta,delay_ns=t,target=qs[1])
    elif experiment == 'pair.cz_local_phase':
        for target,enabled,beta in itertools.product(qs,(False,True),_axis(scan,'phases_rad')):
            ops=[]
            if local_preparation:
                other=next(q for q in qs if q!=target)
                ops.append(dict(op='wait',duration_ns=lower_operations([_xy(other,'PiGate')],devices)['duration_ns']))
            ops.append(_xy(target))
            if enabled:
                d=pulse.to_dict();d['phase_compensation_verified']=False
                ops.append(dict(op='cz',pulse=d))
            else:ops.append(dict(op='wait',duration_ns=0. if zero_reference else pulse.duration_ns))
            ops.append(_xy(target,phase=beta))
            add(ops,role='signal',target=target,cz_enabled=enabled,analysis_phase_rad=beta)
    elif experiment == 'pair.cz_echo':
        cycles=_axis(scan,'cycles')
        for m,beta in itertools.product(cycles,_axis(scan,'phases_rad')):
            if m != int(m) or not 1 <= m <= 16:raise ValueError('cycles must be integers in [1,16]')
            ops=[_xy(qs[1],phase=math.pi/2)]
            for _ in range(int(m)):
                for _ in range(2):
                    ops.append(dict(op='cz',pulse=pulse.to_dict()))
                    ops.extend(_xy(q,'PiGate') for q in qs)
            ops.append(_xy(qs[1],phase=beta))
            add(ops,role='signal',cycles=int(m),analysis_phase_rad=beta,target=qs[1])
    if zero_reference:_interleave_zero_phase_points(points,scan,qs,local=experiment=='pair.cz_local_phase')
    return dict(schema_version=1,experiment=experiment,qubits=list(qs),shots=shots,
                scan=deepcopy(scan),cz=pulse.to_dict() if pulse else None,
                expected_points=len(points),total_shots=len(points)*shots,points=points,
                units=dict(phase='rad',time='ns',amplitude='platform amplitude'),
                gate_verified=False,compiler_revision=NATIVE_CZ_REVISION,
                **({'phase_reference_protocol': scan['phase_reference_protocol']} if matched else {}),
                **({'phase_point_order': LOCAL_ZERO_POINT_ORDER if experiment=='pair.cz_local_phase' else PHASE_ZERO_POINT_ORDER} if zero_reference else {}))


def validate(plan,devices):
    if 'point_budget' in plan.get('scan',{}) and plan['experiment']!='pair.cz_validate':
        raise ValueError('point_budget is supported only for pair.cz_validate')
    if plan['experiment']=='circuit.run':
        from .circuits import build_native_plan
        rebuilt=build_native_plan(plan['scan']['circuit'],devices,plan.get('cz_profile_for_rebuild'))
        if json.dumps(plan.get('cz'),sort_keys=True,allow_nan=False)!=json.dumps(rebuilt['cz'],sort_keys=True,allow_nan=False):
            raise ValueError('prepared CZ pulse was modified')
    else:
        rebuilt=build(plan['experiment'],plan['qubits'],plan['scan'],devices,plan['shots'],plan.get('cz'))
    # Pre-versioned v2 was issued in exactly two known orders. Rebuild each
    # exact canonical candidate; never accept arbitrary point permutations.
    if plan.get('scan', {}).get('phase_reference_protocol') == PHASE_ZERO_PROTOCOL and 'phase_point_order' not in plan:
        rebuilt.pop('phase_point_order', None)
        if json.dumps(plan.get('points'),sort_keys=True,allow_nan=False) != json.dumps(rebuilt['points'],sort_keys=True,allow_nan=False):
            legacy=deepcopy(rebuilt)
            _legacy_zero_phase_points(legacy['points'],legacy['scan'],legacy['qubits'],local=plan['experiment']=='pair.cz_local_phase')
            if json.dumps(plan.get('points'),sort_keys=True,allow_nan=False) == json.dumps(legacy['points'],sort_keys=True,allow_nan=False):
                rebuilt=legacy
    keys=['points','expected_points','total_shots','units','compiler_revision']
    if plan['experiment']==IRB_EXPERIMENT:keys+=['protocol','clifford_group_size','readout_levels']
    if plan['experiment'] in COHERENCE_EXPERIMENTS:keys+=['coherence_timing','protocol']
    if 'point_budget' in plan.get('scan',{}) or 'phase_point_budget' in plan:
        keys+=['phase_point_budget']
    if plan['experiment'] in PI01_EXPERIMENTS:keys+=['pi01_pulse_shape']
    if 'phase_point_order' in plan:keys += ['phase_point_order']
    if 'phase_reference_protocol' in plan.get('scan', {}) or 'phase_reference_protocol' in plan:
        keys += ['phase_reference_protocol']
    if plan['experiment'] in PREREQUISITE_EXPERIMENTS+PHASE_EXPERIMENTS+PI01_EXPERIMENTS:
        keys+=['cz','coupler','protocol']
    for key in keys:
        if json.dumps(plan.get(key),sort_keys=True,allow_nan=False)!=json.dumps(rebuilt.get(key),sort_keys=True,allow_nan=False):
            raise ValueError('prepared plan was modified: '+key)
    return rebuilt
