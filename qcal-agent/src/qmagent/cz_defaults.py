"""Pure, versioned CZ defaults for newly prepared rounds; no hardware access."""
from copy import deepcopy
import math

DESIGN_REVISION='single-map-15x15-v1'
MAP_EXPERIMENT='pair.cz_diabatic_map'


def _bounds(value,name):
    if (not isinstance(value,(list,tuple)) or len(value)!=2 or
        any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in value)
        or value[0]>=value[1]):
        raise ValueError(name+' requires two finite increasing explicit bounds')
    return [float(v) for v in value]


def default_scans(pulse,low_qubit,gate_z_qubit,*,coarse=False,seed,map_bounds=None):
    """One 15×15 map from explicit limits, retaining both endpoint Gate-Z values.

    Optional pair-specific map bounds are intersected with the prepared pulse's
    physical limits. Otherwise the full declared range is used, without claiming
    it is a measured local neighbourhood. Durations use a uniform native-grid
    step; any leftover grid positions are split around the selected axis.
    """
    if type(seed) is not int:raise ValueError('IRB seed must be an explicit integer')
    if set(pulse['qubits'])!={low_qubit,gate_z_qubit}:
        raise ValueError('explicit distinct low and Gate-Z endpoints required')
    if set(pulse.get('qubit_z',{}))!=set(pulse['qubits']):
        raise ValueError('fixed physical Gate-Z settings required for both endpoints')
    requested=map_bounds or {}
    if set(requested)-{'amplitude_limits','duration_limits_ns'}:
        raise ValueError('map bounds only accept amplitude_limits and duration_limits_ns')
    limits={}
    for key in ('amplitude_limits','duration_limits_ns'):
        safe=_bounds(pulse[key],key);bound=_bounds(requested.get(key,safe),'map '+key)
        limits[key]=[max(safe[0],bound[0]),min(safe[1],bound[1])]
        if limits[key][0]>=limits[key][1]:raise ValueError('map bounds do not overlap declared '+key)
    alo,ahi=limits['amplitude_limits']
    amplitudes=[alo+(ahi-alo)*index/14 for index in range(15)]
    amplitudes[0]=alo;amplitudes[-1]=ahi
    if len(set(amplitudes))!=15:raise ValueError('amplitude bounds cannot represent 15 unique values')
    grid=pulse['time_grid_ns']
    if isinstance(grid,bool) or not isinstance(grid,(int,float)) or not math.isfinite(grid) or grid<=0:
        raise ValueError('positive finite native time grid required')
    dlo,dhi=limits['duration_limits_ns'];first=math.ceil(dlo/grid-1e-10);last=math.floor(dhi/grid+1e-10)
    step=(last-first)//14
    if step<1:raise ValueError('duration bounds contain fewer than 15 unique native grid positions')
    first+=(last-first-14*step)//2
    durations=[(first+index*step)*grid for index in range(15)]
    if any(t<dlo-1e-9 or t>dhi+1e-9 for t in durations):raise ValueError('native duration grid exceeds declared bounds')
    phases=[2*math.pi*index/(8 if coarse else 4) for index in range(8 if coarse else 4)]
    phase=dict(phases_rad=phases,phase_reference_protocol='matched_gate_zero_off_v2')
    return {MAP_EXPERIMENT:dict(amplitudes=amplitudes,durations_ns=durations,
        gate_z_qubit=gate_z_qubit,low_qubit=low_qubit,
        gate_z_amplitudes=[pulse['qubit_z'][gate_z_qubit]['amplitude']],repetitions=[1]),
        'pair.cz_phase':deepcopy(phase),
        'pair.cz_local_phase':deepcopy(phase)|dict(local_preparation_protocol='matched_control_ground_wait_v1'),
        'pair.cz_validate':deepcopy(phase),
        'pair.cz_irb':dict(lengths=[0,1,2,4,8,16],sequences=12 if coarse else 32,seed=seed)}


def scan_policy(pulse,scans,*,map_bounds=None):
    """Freeze new-round execution choices separately from physical acceptance."""
    scan=deepcopy(scans[MAP_EXPERIMENT])
    return dict(revision=DESIGN_REVISION,maximum_map_acquisitions=1,
        exact_map_scan=scan,initial_pulse=deepcopy(pulse),signal_points=225,expected_map_points=229,
        fixed_endpoint_gate_z={q:z['amplitude'] for q,z in pulse['qubit_z'].items()},
        bounds_source='explicit_pair_map_bounds_clamped_to_pulse_limits' if map_bounds else 'full_declared_pulse_limits',
        requested_map_bounds=deepcopy(map_bounds),declared_physical_bounds={
            key:deepcopy(pulse[key]) for key in ('amplitude_limits','duration_limits_ns','time_grid_ns')},
        selected_map_spans=dict(amplitude=[scan['amplitudes'][0],scan['amplitudes'][-1]],
                                duration_ns=[scan['durations_ns'][0],scan['durations_ns'][-1]]),
        declared_scans=deepcopy(scans),
        scope='New-round acquisition design only; explicit pulse limits remain provisional physical bounds, not measured gate acceptance')
