"""Logical phase frames and bounded physical gate IR (rad, ns, platform amplitude)."""
from dataclasses import dataclass, asdict
import math
import numpy as np

# Native XY length L is a calibration parameter: its Gaussian envelope has
# finite support [anchor-L, anchor+2L], rather than [anchor, anchor+L].
# This common slot gap also protects different channels' registered delays;
# the native backend checks the actual delay spread against this budget.
SLOT_GUARD_NS = 24.


def required_slot_guard(devices,qubits,coupler=None):
    """Conservative idle padding, not a change to calibrated channel delays."""
    delays=[finite(devices[q].get('timing',{}).get(ch,0.),q+' timing.'+ch)
            for q in qubits for ch in ('xy','z')]
    if coupler:delays.append(finite(devices[coupler].get('timing',{}).get('z',0.),coupler+' timing.z'))
    guard=max(SLOT_GUARD_NS,8.*math.ceil((16.+max(delays)-min(delays)+1e-7)/8.))
    if guard>128.:raise ValueError('registered timing span needs more than the bounded 128 ns software guard')
    return guard


def finite(value, name="value"):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
        raise ValueError(name+" must be a finite number")
    return float(value)


def bounded(value, limits, name):
    value=finite(value,name)
    if not isinstance(limits,(list,tuple)) or len(limits)!=2:
        raise ValueError(name+" requires explicit limits")
    lo,hi=(finite(x,name+" limit") for x in limits)
    if lo>hi or not lo<=value<=hi:raise ValueError(name+" outside limits")
    return value


def rz(angle):
    return np.diag(np.exp(-.5j*finite(angle)*np.array([1.,-1.])))


def rxy(theta,phase):
    theta=finite(theta);phase=finite(phase)
    return np.cos(theta/2)*np.eye(2)-1j*np.sin(theta/2)*np.array([[0,np.exp(-1j*phase)],[np.exp(1j*phase),0]])


class PhaseFrame:
    def __init__(self,qubits):
        if not qubits or len(set(qubits))!=len(qubits):raise ValueError("distinct qubits required")
        self._phase=dict.fromkeys(qubits,0.)

    def _check(self,q):
        if q not in self._phase:raise ValueError("unknown qubit: "+q)

    def virtual_z(self,qubit,alpha_rad):
        self._check(qubit); self._phase[qubit]-=finite(alpha_rad,"angle_rad")

    def drive_phase(self,qubit,logical_phase_rad):
        self._check(qubit);return finite(logical_phase_rad,"phase_rad")+self._phase[qubit]

    def snapshot(self):return dict(self._phase)

    def reset(self):self._phase=dict.fromkeys(self._phase,0.)


@dataclass(frozen=True)
class CZPulse:
    qubits: tuple
    coupler: str
    amplitude: float
    duration_ns: float
    amplitude_limits: tuple
    duration_limits_ns: tuple
    time_grid_ns: float
    edge_ns: float
    qubit_z: dict
    local_phase_rad: dict
    phase_compensation_verified: bool
    waveform: dict | None = None

    @classmethod
    def from_dict(cls,d):
        for key in ("amplitude_limits","duration_limits_ns","time_grid_ns"):
            if key not in d:raise ValueError("CZ requires explicit physical limits: "+key)
        qs=tuple(d.get("qubits",()))
        if len(qs)!=2 or len(set(qs))!=2 or not all(isinstance(x,str) and x for x in qs):raise ValueError("CZ requires two distinct qubits")
        c=d.get("coupler")
        if not isinstance(c,str) or not c or c in qs:raise ValueError("invalid coupler")
        amp=bounded(d["amplitude"],d["amplitude_limits"],"coupler amplitude")
        t=bounded(d["duration_ns"],d["duration_limits_ns"],"duration_ns")
        grid=finite(d["time_grid_ns"],"time_grid_ns")
        if t<=0 or grid<=0 or not math.isclose(t/grid,round(t/grid),abs_tol=1e-8):raise ValueError("duration must be positive and on time grid")
        edge=finite(d.get("edge_ns",0),"edge_ns")
        if not 0<=edge<=t/2:raise ValueError("invalid edge_ns")
        z=dict(d.get("qubit_z",{}));ph=dict(d.get("local_phase_rad",{}))
        if set(z)-set(qs) or set(ph)-set(qs):raise ValueError("unexpected qubit in CZ profile")
        for q,v in z.items():bounded(v["amplitude"],v.get("limits"),q+" gate Z amplitude")
        if edge and (not d.get('waveform') or z) and t<=6*edge:
            raise ValueError('total support must exceed six Gaussian edge widths')
        for q,v in ph.items():finite(v,q+" local phase")
        verified=d.get("phase_compensation_verified",False)
        if type(verified) is not bool:raise ValueError("phase_compensation_verified must be bool")
        if verified and set(ph)!=set(qs):raise ValueError("both local phases required")
        waveform=d.get('waveform')
        if waveform is not None:
            from .cz_waveforms import ripple_spec
            ripple_spec(d)
            waveform=dict(waveform)
        return cls(qs,c,amp,t,tuple(d["amplitude_limits"]),tuple(d["duration_limits_ns"]),grid,edge,z,ph,verified,waveform)

    def to_dict(self):
        result=asdict(self)
        if self.waveform is None:result.pop('waveform')
        return result


def lower_operations(operations,devices):
    """A new frame per circuit. CZ here is a physical candidate, not a fidelity claim."""
    guards=[finite(d.get('operation_guard_ns',SLOT_GUARD_NS),'operation_guard_ns') for d in devices.values()]
    if any(not 24.<=g<=128. or not math.isclose(g/8.,round(g/8.),abs_tol=1e-9) for g in guards):
        raise ValueError('operation_guard_ns must be an 8 ns grid value within [24,128]')
    guard=max(guards,default=SLOT_GUARD_NS)
    frame=PhaseFrame(tuple(devices));events=[];end=0.
    for operation_index,op in enumerate(operations):
        kind=op.get("op")
        event_count=len(events)
        if kind != 'vz' and end > 0:
            end += guard
        if kind=="vz":frame.virtual_z(op["qubit"],op["angle_rad"])
        elif kind=="wait":
            t=finite(op["duration_ns"],"wait")
            if t<0:raise ValueError("wait must be nonnegative")
            end+=t
        elif kind=="xy":
            q=op["qubit"];gate=op.get("gate","PiHalf")
            if q not in devices or gate not in ("PiGate","PiHalf","PiGate21","PiHalf21"):raise ValueError("unknown XY gate/qubit")
            t=finite(devices[q][gate]["length"],"gate length")
            if t<=0:raise ValueError("gate length must be positive")
            delta=0.
            if gate=='PiHalf':
                value=devices[q][gate].get('virtual_z_correction_rad',0.)
                if isinstance(value,(complex,np.complexfloating)):
                    raise ValueError('PiHalf.virtual_z_correction_rad must be a finite real number')
                delta=finite(value,'PiHalf.virtual_z_correction_rad')
                if abs(delta)>math.pi:raise ValueError('PiHalf.virtual_z_correction_rad must satisfy abs(delta)<=pi')
                # Candidate model only: Uphi=Rz(delta/2) Rx_phi(pi/2) Rz(delta/2).
                # Logical VZ(-delta/2) on either side preserves the ideal gate
                # modulo the reported output frame; it adds no physical slots.
                if delta:frame.virtual_z(q,-delta/2)
            event=dict(op="xy",qubit=q,gate=gate,start_ns=end+t,phase_rad=frame.drive_phase(q,op.get("phase_rad",0.)))
            if 'amp' in op or 'amplitude_limits' in op:
                if gate not in ('PiGate','PiHalf') or 'amp' not in op:
                    raise ValueError('amplitude override requires a native 01 gate and amp')
                limits=op.get('amplitude_limits')
                amplitude=bounded(op['amp'],limits,'XY amplitude')
                lo,hi=(finite(v,'amplitude limit') for v in limits)
                if not 0<=lo<=hi<=3.2:raise ValueError('XY amplitude limits must be within [0,3.2]')
                event.update(amp=amplitude,amplitude_limits=[lo,hi])
            if delta:
                event.update(primitive_z_correction_rad=delta,
                    primitive_z_correction_model='candidate_symmetric_rz_half_sandwich_v1')
            events.append(event)
            if delta:frame.virtual_z(q,-delta/2)
            end+=3*t
        elif kind in ('spectroscopy_probe','coupler_probe'):
            from .cz_prerequisite_plans import lower_probe
            probe_events,duration=lower_probe(op,devices,end)
            events.extend(probe_events);end+=duration
        elif kind=="cz":
            pulse=CZPulse.from_dict(op["pulse"])
            if any(q not in devices for q in pulse.qubits):raise ValueError("CZ target missing")
            events.append(dict(op="cz",start_ns=end,pulse=pulse.to_dict()));end+=pulse.duration_ns
            if pulse.phase_compensation_verified:
                for q,theta in pulse.local_phase_rad.items():frame.virtual_z(q,-theta)
        else:raise ValueError("unsupported operation: "+str(kind))
        for event in events[event_count:]:event['operation_index']=operation_index
    return dict(events=events,duration_ns=end,slot_guard_ns=guard,
        xy_support_convention='length=L; envelope=[anchor-L,anchor+2L]; slot=3L',
        final_frame_rad=frame.snapshot(),phase_convention="Rxy(phi+frame); VZ(alpha): frame-=alpha; rad")
