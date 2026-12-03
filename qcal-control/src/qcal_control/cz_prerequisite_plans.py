"""Bounded physical prerequisite probes, independent of calibrated CZ gates.

Times denote complete pulse support. Positive timing offset delays the coupler.
The probe carrier is an independent f21; preparation remains at native f10.
"""
from copy import deepcopy
import itertools
import math
from .gates import bounded, finite

REVISION = 'cz-probe-support-v2'
EXPERIMENTS = ('pair.f12_spectroscopy', 'pair.coupler_exchange', 'pair.coupler_timing')
COMMON_KEYS = {'target', 'edge_ns', 'guard_ns', 'limits'}
SCAN_KEYS = {
    EXPERIMENTS[0]: COMMON_KEYS | {'frequencies_hz', 'z_amplitudes', 'probe_amplitude', 'probe_length_ns', 'window_ns'},
    EXPERIMENTS[1]: COMMON_KEYS | {'coupler', 'amplitudes', 'durations_ns'},
    EXPERIMENTS[2]: COMMON_KEYS | {'coupler', 'amplitude', 'window_ns', 'qubit_z_amplitude', 'offsets_ns', 'source_run'},
}
LIMIT_KEYS = {'frequency_hz', 'z_amplitude', 'probe_amplitude', 'probe_length_ns',
              'window_ns', 'coupler_amplitude', 'offset_ns', 'guard_ns', 'edge_ns', 'time_grid_ns'}


def _axis(scan, name):
    values = scan.get(name)
    if not isinstance(values, (list, tuple)) or not values or len(values) > 512:
        raise ValueError(name + ': nonempty bounded axis required')
    values = [finite(v, name) for v in values]
    if len(set(values)) != len(values): raise ValueError(name + ': duplicate axis values')
    return values


def _value(value, key, limits, time=False):
    value = bounded(value, limits.get(key), key)
    if time and not math.isclose(value/limits['time_grid_ns'], round(value/limits['time_grid_ns']), abs_tol=1e-8):
        raise ValueError(key + ': value must lie on time grid')
    return value


def _xy(q): return dict(op='xy', qubit=q, gate='PiGate', phase_rad=0.)


def build(experiment, qubits, scan, devices, shots=256, cz=None):
    if experiment not in EXPERIMENTS: raise ValueError('unknown prerequisite experiment')
    if cz is not None: raise ValueError('prerequisite probe cannot contain a CZ gate')
    qs = tuple(qubits)
    if len(qs) != 2 or len(set(qs)) != 2 or not set(qs) <= devices.keys():
        raise ValueError('two distinct known endpoints required')
    if type(shots) is not int or not 256 <= shots <= 1000: raise ValueError('shots must be in [256,1000]')
    if not isinstance(scan, dict) or set(scan) != SCAN_KEYS[experiment]:
        raise ValueError('scan fields must be exactly ' + ', '.join(sorted(SCAN_KEYS[experiment])))
    target = scan['target']; limits = scan['limits']
    if target not in qs: raise ValueError('target must be an endpoint')
    if not isinstance(limits, dict) or set(limits) != LIMIT_KEYS:
        raise ValueError('explicit prerequisite limits required')
    for key in LIMIT_KEYS-{'time_grid_ns'}:
        bounds = limits[key]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2: raise ValueError('invalid limits: ' + key)
        bounded(bounds[0], bounds, key)
    if finite(limits['time_grid_ns']) <= 0: raise ValueError('positive time grid required')
    edge = _value(scan['edge_ns'], 'edge_ns', limits, True)
    guard = _value(scan['guard_ns'], 'guard_ns', limits, True)
    if edge <= 0 or guard < 100: raise ValueError('positive Gaussian edge and at least 100 ns preparation guard required')
    points = []

    def add(ops, **coords):
        from .gates import lower_operations
        if len(points) >= 512: raise ValueError('plan exceeds 512 point budget')
        if lower_operations(ops, {q: devices[q] for q in qs})['duration_ns'] > 80000:
            raise ValueError('sequence exceeds 80000 ns budget')
        points.append(dict(index=len(points), coordinates=coords, operations=deepcopy(ops)))

    for bits in ('00','01','10','11'):
        add([_xy(q) for q,b in zip(qs,bits) if b == '1'], role='reference', prepared_bits=bits)
    # The two prepared states have identical block start and readout time.
    prep_length = 3*finite(devices[target]['PiGate']['length'], 'preparation length')
    common = dict(target=target, edge_ns=edge, guard_ns=guard, limits=deepcopy(limits))
    if experiment == EXPERIMENTS[0]:
        frequencies = [_value(v,'frequency_hz',limits) for v in _axis(scan,'frequencies_hz')]
        zs = [_value(v,'z_amplitude',limits) for v in _axis(scan,'z_amplitudes')]
        if min(frequencies) <= 0: raise ValueError('positive probe frequencies required')
        amp = _value(scan['probe_amplitude'],'probe_amplitude',limits)
        length = _value(scan['probe_length_ns'],'probe_length_ns',limits,True)
        window = _value(scan['window_ns'],'window_ns',limits,True)
        if length <= 0 or window <= 3*length+6*edge: raise ValueError('Z window must enclose complete XY support and Gaussian edges')
        for z,f,prepared,enabled in itertools.product(zs,frequencies,(1,0),(True,False)):
            prep = [_xy(target)] if prepared else [dict(op='wait',duration_ns=prep_length)]
            op = dict(op='spectroscopy_probe', **common, frequency_hz=f, z_amplitude=z,
                      probe_amplitude=amp if enabled else 0., probe_length_ns=length, window_ns=window)
            add(prep+[op],role='signal',target=target,z_amplitude=z,frequency_hz=f,
                prepared_state=prepared,probe_enabled=enabled)
    else:
        coupler=scan['coupler']
        if not isinstance(coupler,str) or not coupler or coupler in qs: raise ValueError('explicit physical coupler required')
        if experiment == EXPERIMENTS[1]:
            amps=[_value(v,'coupler_amplitude',limits) for v in _axis(scan,'amplitudes')]
            windows=[_value(v,'window_ns',limits,True) for v in _axis(scan,'durations_ns')]
            offsets=[0.]; z=0.
        else:
            if not isinstance(scan['source_run'],str) or not scan['source_run'].strip():
                raise ValueError('timing requires exchange source_run evidence')
            amps=[_value(scan['amplitude'],'coupler_amplitude',limits)]
            windows=[_value(scan['window_ns'],'window_ns',limits,True)]
            offsets=[_value(v,'offset_ns',limits,True) for v in _axis(scan,'offsets_ns')]
            z=_value(scan['qubit_z_amplitude'],'z_amplitude',limits)
            if z == 0 or min(offsets) >= 0 or max(offsets) <= 0:
                raise ValueError('timing requires nonzero qubit detuning and offsets on both sides')
        if min(windows) <= 6*edge: raise ValueError('total support must exceed six edge widths')
        pad=max(0.,-min(offsets)); tail=max(0.,max(offsets))
        controls=((True,False),(False,False)) if experiment==EXPERIMENTS[1] else ((True,True),(True,False),(False,True))
        for amp,window,offset,(c_on,q_on) in itertools.product(amps,windows,offsets,controls):
            op=dict(op='coupler_probe',**common,coupler=coupler,amplitude=amp if c_on else 0.,
                    window_ns=window,qubit_z_amplitude=z if q_on else 0.,offset_ns=offset,
                    pad_ns=pad,tail_ns=tail)
            bits=''.join('1' if q==target else '0' for q in qs)
            add([_xy(target),op],role='signal',target=target,prepared_bits=bits,prepared_state=1,
                amplitude=amp,duration_ns=window,qubit_z_amplitude=z,offset_ns=offset,
                coupler_enabled=c_on,qubit_z_enabled=q_on)
    return dict(schema_version=1,experiment=experiment,qubits=list(qs),scan=deepcopy(scan),shots=shots,
                cz=None,coupler=scan.get('coupler'),points=points,expected_points=len(points),
                total_shots=len(points)*shots,units=dict(phase='rad',time='ns',amplitude='platform amplitude',frequency='Hz'),
                compiler_revision=REVISION,protocol='cz-prerequisites-v1',gate_verified=False)


def lower_probe(op, devices, start_ns):
    """Only validated, bounded diagnostic pulse blocks; no arbitrary scheduling."""
    q=op['target'];limits=op['limits']
    if q not in devices: raise ValueError('unknown probe target')
    guard=_value(op['guard_ns'],'guard_ns',limits,True)
    edge=_value(op['edge_ns'],'edge_ns',limits,True)
    window=_value(op['window_ns'],'window_ns',limits,True)
    if guard<100 or edge<=0 or window<=6*edge: raise ValueError('invalid probe support/guard')
    origin=start_ns+guard;events=[]
    def z_event(device,amp,slot):
        # SDK Flattop support = [native start−2w, native start+length+4w].
        events.append(dict(op='z',device=device,amplitude=amp,start_ns=slot+2*edge,
                           length_ns=window-6*edge,edge_ns=edge))
    if op['op']=='spectroscopy_probe':
        f=_value(op['frequency_hz'],'frequency_hz',limits)
        amp=_value(op['probe_amplitude'],'probe_amplitude',limits)
        length=_value(op['probe_length_ns'],'probe_length_ns',limits,True)
        z=_value(op['z_amplitude'],'z_amplitude',limits)
        if f<=0 or length<=0 or window<=3*length+6*edge: raise ValueError('complete XY support does not fit inside Z window')
        z_event(q,z,origin)
        events.append(dict(op='probe_xy',qubit=q,transition='12',frequency_hz=f,
                           amplitude=amp,length_ns=length,start_ns=origin+(window-length)/2,phase_rad=0.))
        duration=guard+window
    elif op['op']=='coupler_probe':
        amp=_value(op['amplitude'],'coupler_amplitude',limits)
        z=_value(op['qubit_z_amplitude'],'z_amplitude',limits)
        offset=_value(op['offset_ns'],'offset_ns',limits,True)
        pad=finite(op['pad_ns']);tail=finite(op['tail_ns'])
        if pad<max(0,-offset) or tail<max(0,offset): raise ValueError('negative or truncated pulse support')
        if not isinstance(op['coupler'],str) or not op['coupler'] or op['coupler'] in devices: raise ValueError('invalid coupler')
        z_event(q,z,origin+pad);z_event(op['coupler'],amp,origin+pad+offset)
        duration=guard+pad+window+tail
    else: raise ValueError('unknown physical prerequisite block')
    return events,duration


def authorize(plan, interface):
    if not interface.get('allow_prerequisite_acquisition',False):
        raise ValueError('physical prerequisite acquisition is disabled')
    if plan.get('compiler_revision') != REVISION: raise ValueError('prerequisite compiler revision changed')
    profile=interface.get('prerequisite_profiles',{}).get(plan.get('prerequisite_profile_name'))
    if not profile or not profile.get('enabled'): raise ValueError('enabled prerequisite profile required')
    if set(profile.get('qubits',[]))!=set(plan['qubits']) or plan['experiment'] not in profile.get('experiments',[]):
        raise ValueError('prerequisite profile targets or experiment differ')
    coupler=plan.get('coupler') or plan.get('context_coupler')
    if coupler and profile.get('coupler')!=coupler: raise ValueError('prerequisite coupler differs')
    if profile.get('limits')!=plan['scan'].get('limits'): raise ValueError('prepared prerequisite bounds differ from configured bounds')


def load_profiles(root, interface):
    from pathlib import Path
    from .storage import read_json
    path=Path(root)/'configs/cz-prerequisite-profiles.json'
    interface['prerequisite_profiles']=read_json(path)['profiles'] if path.is_file() else {}
    return interface
