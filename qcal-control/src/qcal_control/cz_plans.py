"""Bounded diabatic CZ experiments, Xu thesis pp.50-56; no hardware imports."""
from copy import deepcopy
import itertools
import math
import numpy as np
from .gates import CZPulse, bounded, finite, lower_operations, rxy
from .cz_waveforms import NATIVE_CZ_REVISION

EXPERIMENTS = ('pair.cz_diabatic_map', 'pair.cz_tomography', 'pair.cz_leakage',
               'pair.cz_validate', 'pair.cz_xeb', 'pair.qutrit_iq')
MAX_POINTS = 512
PHASE_REFERENCE_PROTOCOL = 'matched_gate_off_v1'
PHASE_ZERO_PROTOCOL = 'matched_gate_zero_off_v2'
PHASE_ZERO_POINT_ORDER = 'angle_control_on_off_zero_v1'
LOCAL_ZERO_POINT_ORDER = 'angle_zero_on_v1'


def matched_phase_reference(scan):
    """An explicit scan version keeps old saved plans exactly rebuildable."""
    if 'phase_reference_protocol' not in scan:
        return False
    if scan['phase_reference_protocol'] not in (PHASE_REFERENCE_PROTOCOL, PHASE_ZERO_PROTOCOL):
        raise ValueError('phase_reference_protocol must be ' + PHASE_REFERENCE_PROTOCOL + ' or ' + PHASE_ZERO_PROTOCOL)
    return True

def _interleave_zero_phase_points(points, scan, qubits, *, local=False):
    """Keep IQ references first; make each v2 analysis angle a drift-local block."""
    phases={float(value):i for i,value in enumerate(scan['phases_rad'])}
    targets={q:i for i,q in enumerate(qubits)}
    def key(point):
        c=point['coordinates']
        if local:kind=1 if c['cz_enabled'] else 0
        else:kind=2 if c['role']=='phase_zero_reference' else 0 if c['cz_enabled'] else 1
        return targets[c['target']],phases[float(c['analysis_phase_rad'])],c.get('control_state',0),kind
    points[4:]=sorted(points[4:],key=key)
    for index,point in enumerate(points):point['index']=index


def _legacy_zero_phase_points(points, scan, qubits, *, local=False):
    """The one original v2 order, before the interleaved transition was issued."""
    phases={float(value):i for i,value in enumerate(scan['phases_rad'])}
    targets={q:i for i,q in enumerate(qubits)}
    def key(point):
        c=point['coordinates'];target=targets[c['target']];phase=phases[float(c['analysis_phase_rad'])]
        if local:return target,int(c['cz_enabled']),phase
        return int(c['role']=='phase_zero_reference'),target,c['control_state'],phase,int(c['cz_enabled'])
    points[4:]=sorted(points[4:],key=key)
    for index,point in enumerate(points):point['index']=index


AXES = (0., math.pi, math.pi/2, -math.pi/2)


def _list(scan, key, default=None):
    values = scan.get(key, default)
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_POINTS:
        raise ValueError(key+' requires a nonempty bounded list')
    return [finite(v, key) for v in values]


def _integer(value, key, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f'{key} must be an integer in [{lo},{hi}]')
    return value


def _xy(q, gate='PiHalf', phase=0.):
    return dict(op='xy', qubit=q, gate=gate, phase_rad=phase)


def _prepare(qs, bits):
    ops=[]
    for q, b in zip(qs, bits):
        if b in '12': ops.append(_xy(q, 'PiGate'))
        if b == '2': ops.append(_xy(q, 'PiGate21'))
    return ops


def build(experiment, qubits, scan, devices, shots=256, cz=None):
    if experiment not in EXPERIMENTS: raise ValueError('unknown CZ experiment')
    qs=tuple(qubits)
    if len(qs)!=2 or len(set(qs))!=2 or not set(qs)<=devices.keys():
        raise ValueError('two distinct known qubits required')
    _integer(shots, 'shots', 256, 1000)
    if not isinstance(scan, dict): raise ValueError('scan must be a mapping')
    map_keys={'amplitudes','gate_z_amplitudes','gate_z_qubit','low_qubit','durations_ns','repetitions'}
    allowed = {'pair.cz_diabatic_map': map_keys,
               'pair.cz_tomography': map_keys|{'target'},
               'pair.cz_leakage': {'repetitions','prepared_bits'},
               'pair.qutrit_iq': set(),
               'pair.cz_validate': {'phases_rad','phase_reference_protocol','point_budget'},
               'pair.cz_xeb': {'depths','circuits_per_depth','seed','readout_levels'}}[experiment]
    if set(scan)-allowed: raise ValueError('unknown scan fields: '+', '.join(sorted(set(scan)-allowed)))
    matched = matched_phase_reference(scan) if experiment == 'pair.cz_validate' else False
    zero_reference = matched and scan['phase_reference_protocol'] == PHASE_ZERO_PROTOCOL
    point_budget = MAX_POINTS
    if 'point_budget' in scan:
        if type(scan['point_budget']) is not int or scan['point_budget'] not in (512,1024):
            raise ValueError('point_budget must be an integer equal to 512 or 1024')
        if not zero_reference:
            raise ValueError('point_budget requires '+PHASE_ZERO_PROTOCOL)
        point_budget = scan['point_budget']
    pulse = None if experiment=='pair.qutrit_iq' else CZPulse.from_dict(cz or {})
    if pulse and set(pulse.qubits)!=set(qs): raise ValueError('CZ profile targets differ')
    if experiment in ('pair.cz_validate','pair.cz_xeb') and not pulse.phase_compensation_verified:
        raise ValueError('local phase compensation must be characterized before independent validation')
    levels=3 if experiment in ('pair.qutrit_iq','pair.cz_leakage') else 2
    if experiment=='pair.cz_xeb': levels=_integer(scan.get('readout_levels',2),'readout_levels',2,3)
    if levels==3 and any('PiGate21' not in devices[q] for q in qs):
        raise ValueError('qutrit reference requires independently calibrated PiGate21 on both qubits')
    points=[]

    def add(ops, **coords):
        if len(points)>=point_budget: raise ValueError(f'CZ plan exceeds {point_budget} point budget')
        ir=lower_operations(ops,{q:devices[q] for q in qs})
        if ir['duration_ns']>80000: raise ValueError('CZ sequence exceeds 80000 ns budget')
        points.append(dict(index=len(points),coordinates=coords,operations=deepcopy(ops)))

    for digits in itertools.product(range(levels),repeat=2):
        bits=''.join(map(str,digits));add(_prepare(qs,bits),role='reference',prepared_bits=bits)
    if experiment in ('pair.cz_diabatic_map','pair.cz_tomography'):
        target=scan.get('target',qs[0]);gate_q=scan.get('gate_z_qubit');low=scan.get('low_qubit')
        if target not in qs or gate_q not in qs or low not in qs:
            raise ValueError('target, gate_z_qubit and low_qubit must name explicit pair members')
        if gate_q not in pulse.qubit_z: raise ValueError('gate-Z scan requires independent qubit_z limits')
        reps=_list(scan,'repetitions',[1])
        if any(m!=int(m) or not 1<=m<=31 or int(m)%2!=1 for m in reps):
            raise ValueError('diabatic fine scan repetitions must be odd integers 1..31')
        for amp,z,t,m in itertools.product(_list(scan,'amplitudes'),_list(scan,'gate_z_amplitudes'),
                                          _list(scan,'durations_ns',[pulse.duration_ns]),reps):
            p=pulse.to_dict();p.update(amplitude=amp,duration_ns=t,phase_compensation_verified=False)
            p['qubit_z'][gate_q]['amplitude']=bounded(z,p['qubit_z'][gate_q]['limits'],'qubit gate Z')
            p=CZPulse.from_dict(p).to_dict()
            coords=dict(amplitude=amp,gate_z_amplitude=z,gate_z_qubit=gate_q,low_qubit=low,
                        duration_ns=t,repetitions=int(m))
            if experiment=='pair.cz_diabatic_map':
                add(_prepare(qs,'11')+[dict(op='cz',pulse=p)]*int(m),role='signal',prepared_bits='11',**coords)
            else:
                for enabled,beta in itertools.product((False,True),AXES):
                    ops=[_xy(q,phase=math.pi/2) for q in qs]
                    ops += [dict(op='cz',pulse=p)]*int(m) if enabled else [dict(op='wait',duration_ns=t*m)]
                    add(ops+[_xy(target,phase=beta)],role='signal',target=target,cz_enabled=enabled,
                        analysis_phase_rad=beta,**coords)
    elif experiment=='pair.cz_leakage':
        reps=_list(scan,'repetitions',[0,1,3,5])
        if any(m!=int(m) or not 0<=m<=64 for m in reps): raise ValueError('repetitions must be integers 0..64')
        states=scan.get('prepared_bits',['00','01','10','11'])
        if not isinstance(states,list) or not states or len(states)>4 or len(set(states))!=len(states) or any(b not in ('00','01','10','11') for b in states):
            raise ValueError('prepared_bits must be distinct computational states')
        for bits,m in itertools.product(states,reps):
            add(_prepare(qs,bits)+[dict(op='cz',pulse=pulse.to_dict())]*int(m),role='signal',
                prepared_bits=bits,repetitions=int(m))
    elif experiment=='pair.cz_validate':
        phases=_list(scan,'phases_rad')
        combinations = ((q,c,e,b) for q,c,b,e in itertools.product(qs,(0,1),phases,(False,True))) if matched else itertools.product(qs,(0,1),(False,True),phases)
        for target,control,enabled,beta in combinations:
            other=next(q for q in qs if q!=target)
            preparation = [_xy(other,'PiGate')] if control else []
            if matched and not control:
                preparation = [dict(op='wait',duration_ns=lower_operations([_xy(other,'PiGate')],devices)['duration_ns'])]
            ops=preparation+[_xy(target)]
            ops += [dict(op='cz',pulse=pulse.to_dict())] if enabled else [dict(op='wait',duration_ns=pulse.duration_ns)]
            add(ops+[_xy(target,phase=beta)],role='signal',target=target,control_state=control,
                cz_enabled=enabled,analysis_phase_rad=beta)
        if zero_reference:
            for target,control,beta in itertools.product(qs,(0,1),phases):
                other=next(q for q in qs if q!=target)
                preparation=[_xy(other,'PiGate')] if control else [dict(op='wait',
                    duration_ns=lower_operations([_xy(other,'PiGate')],devices)['duration_ns'])]
                add(preparation+[_xy(target),dict(op='wait',duration_ns=0.),_xy(target,phase=beta)],
                    role='phase_zero_reference',target=target,control_state=control,
                    cz_enabled=False,analysis_phase_rad=beta)
    elif experiment=='pair.cz_xeb':
        depths=_list(scan,'depths');circuits=_integer(scan.get('circuits_per_depth',16),'circuits_per_depth',4,64)
        seed=_integer(scan.get('seed',0),'seed',0,2**32-1)
        if any(d!=int(d) or not 1<=d<=128 for d in depths) or len(set(depths))!=len(depths):
            raise ValueError('depths must be distinct integers 1..128')
        rng=np.random.default_rng(seed)
        for depth,circuit in itertools.product(depths,range(circuits)):
            ops=[];psi=np.array([1,0,0,0],complex);last=[None,None]
            for _ in range(int(depth)):
                for i,q in enumerate(qs):
                    choices=[k for k in range(8) if k!=last[i]];k=int(rng.choice(choices));last[i]=k
                    beta=k*math.pi/4;ops.append(_xy(q,phase=beta));u=rxy(math.pi/2,beta)
                    psi=(np.kron(u,np.eye(2)) if i==0 else np.kron(np.eye(2),u))@psi
                ops.append(dict(op='cz',pulse=pulse.to_dict()));psi[3]*=-1
            add(ops,role='signal',circuit_depth=int(depth),circuit_id=circuit,seed=seed,
                ideal_probabilities={format(i,'02b'):float(abs(v)**2) for i,v in enumerate(psi)})
    if zero_reference:_interleave_zero_phase_points(points,scan,qs)
    return dict(schema_version=1,experiment=experiment,qubits=list(qs),shots=shots,scan=deepcopy(scan),
                cz=pulse.to_dict() if pulse else None,points=points,expected_points=len(points),
                total_shots=len(points)*shots,readout_levels=levels,
                units=dict(phase='rad',time='ns',amplitude='platform amplitude'),gate_verified=False,
                protocol='diabatic-cz-xu-pp50-56-v1',compiler_revision=NATIVE_CZ_REVISION,
                **({'phase_reference_protocol': scan['phase_reference_protocol']} if matched else {}),
                **({'phase_point_order': PHASE_ZERO_POINT_ORDER} if zero_reference else {}),
                **({'phase_point_budget': point_budget} if 'point_budget' in scan else {}))
