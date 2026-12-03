"""Digital circuits lowered to calibrated Pi/PiHalf, virtual Z and verified CZ."""
from copy import deepcopy
import itertools
import math
import re
import numpy as np
from .gates import finite, rz, rxy, CZPulse, lower_operations
from .cz_waveforms import NATIVE_CZ_REVISION

SINGLE={'I','X','Y','Z','H','S','SDG','T','TDG','RX','RY','RZ','VZ'}
DOUBLE={'CZ','CX','CNOT','SWAP'}


def gate_catalog():
    return dict(single_qubit=sorted(SINGLE),two_qubit=sorted(DOUBLE),
                parameterized=['RX','RY','RZ','VZ'],angle_unit='rad',
                native_primitives=['PiGate','PiHalf','PhaseFrame','calibrated CZ profile'],
                arbitrary_rotation='fixed pi/2 pulses and virtual Z; no uncalibrated amplitude scaling',
                cz_requires=['enabled profile','gate_verified=true','phase_compensation_verified=true'])


def validate_circuit(request):
    if not isinstance(request,dict) or set(request)-{'qubits','gates','shots','bases','profile','state'}:raise ValueError('Unknown circuit fields')
    qs=request.get('qubits');gates=request.get('gates')
    if not isinstance(qs,list) or not 1<=len(qs)<=6 or len(set(qs))!=len(qs) or any(not isinstance(q,str) or not re.fullmatch(r'q\d{1,3}(?:_\d{1,3})?',q) for q in qs):raise ValueError('Circuit requires 1..6 distinct qubits')
    if not isinstance(gates,list) or len(gates)>256:raise ValueError('Circuit gate list required (max 256)')
    for gate in gates:
        if not isinstance(gate,dict) or set(gate)-{'gate','qubits','angle_rad'}:raise ValueError('Invalid gate fields')
        name=gate.get('gate');targets=gate.get('qubits')
        count=1 if name in SINGLE else (2 if name in DOUBLE else 0)
        if not count or not isinstance(targets,list) or len(targets)!=count or len(set(targets))!=count or not set(targets)<=set(qs):raise ValueError('Unknown gate or invalid targets')
        if name in {'RX','RY','RZ','VZ'}:finite(gate.get('angle_rad'),'angle_rad')
        elif 'angle_rad' in gate:raise ValueError('Angle not accepted by '+name)
    shots=request.get('shots',1000)
    if type(shots) is not int or not 256<=shots<=1000:raise ValueError('Circuit shots must be 256..1000')
    bases=request.get('bases',['Z'*len(qs)])
    if not isinstance(bases,list) or not 1<=len(bases)<=81 or any(not isinstance(b,str) or len(b)!=len(qs) or set(b)-set('XYZ') for b in bases):raise ValueError('Invalid measurement bases')
    return dict(deepcopy(request),shots=shots,bases=bases)


def state_circuit(qubits,state,*,theta=None,phi=None):
    qs=list(qubits);gates=[]
    def add(g,*targets,**kw):gates.append(dict(gate=g,qubits=list(targets),**kw))
    key=str(state).strip().replace('|','').replace('>','').replace('⟩','').lower()
    if key in {'bell','ghz'}:
        if len(qs)<2 or (key=='bell' and len(qs)!=2):raise ValueError('Bell requires two qubits; GHZ requires at least two')
        add('H',qs[0])
        for target in qs[1:]:add('CX',qs[0],target)
    elif key in {'+','-','+i','-i'}:
        if len(qs)!=1:raise ValueError('Superposition label requires one qubit')
        add('H',qs[0])
        if key=='-':add('Z',qs[0])
        if key=='+i':add('S',qs[0])
        if key=='-i':add('SDG',qs[0])
    elif key=='bloch':
        if len(qs)!=1:raise ValueError('Bloch preparation requires one qubit')
        add('RY',qs[0],angle_rad=finite(theta,'theta'));add('RZ',qs[0],angle_rad=finite(phi,'phi'))
    elif len(key)==len(qs) and set(key)<=set('01'):
        for q,b in zip(qs,key):
            if b=='1':add('X',q)
    else:raise ValueError('Unknown state label')
    bases=[''.join(b) for b in itertools.product('XYZ',repeat=len(qs))] if len(qs)<=3 else ['Z'*len(qs)]
    return validate_circuit(dict(qubits=qs,gates=gates,bases=bases,state=key))


def expand_gates(gates,qubits,cz_profile=None,*,ideal=False):
    validate_circuit(dict(qubits=list(qubits),gates=gates));ops=[]
    def xy(q,phase,gate='PiHalf'):ops.append(dict(op='xy',qubit=q,gate=gate,phase_rad=phase))
    def vz(q,angle):ops.append(dict(op='vz',qubit=q,angle_rad=angle))
    def apply(name,qs,angle=None):
        q=qs[0]
        if name=='I':return
        if name=='X':xy(q,0,'PiGate')
        elif name=='Y':xy(q,math.pi/2,'PiGate')
        elif name in {'Z','S','SDG','T','TDG','RZ','VZ'}:
            vz(q,{'Z':math.pi,'S':math.pi/2,'SDG':-math.pi/2,'T':math.pi/4,'TDG':-math.pi/4}.get(name,angle))
        elif name=='H':vz(q,math.pi);xy(q,math.pi/2)
        elif name=='RX':xy(q,-math.pi/2);vz(q,angle);xy(q,math.pi/2)
        elif name=='RY':xy(q,0);vz(q,angle);xy(q,math.pi)
        elif name in {'CX','CNOT'}:apply('H',[qs[1]]);apply('CZ',qs);apply('H',[qs[1]])
        elif name=='SWAP':apply('CX',qs);apply('CX',qs[::-1]);apply('CX',qs)
        elif name=='CZ':
            if ideal:ops.append(dict(op='ideal_cz',qubits=list(qs)))
            else:
                if not cz_profile or not cz_profile.get('enabled') or not cz_profile.get('gate_verified'):raise ValueError('CZ requires an enabled, independently verified calibrated profile')
                pulse=CZPulse.from_dict(cz_profile['pulse'])
                if set(pulse.qubits)!=set(qs) or not pulse.phase_compensation_verified:raise ValueError('CZ profile targets/local phase compensation not verified')
                ops.append(dict(op='cz',pulse=pulse.to_dict()))
    for gate in gates:apply(gate['gate'],gate['qubits'],gate.get('angle_rad'))
    return ops


def simulate_operations(operations,qubits,initial=0):
    n=len(qubits);psi=np.zeros(2**n,dtype=complex);psi[initial]=1
    for op in operations:
        if op['op'] in {'vz','xy'}:
            q=qubits.index(op['qubit'])
            u=rz(op['angle_rad']) if op['op']=='vz' else rxy(math.pi if op['gate']=='PiGate' else math.pi/2,op['phase_rad'])
            all_u=np.array([[1.]])
            for i in range(n):all_u=np.kron(all_u,u if i==q else np.eye(2))
            psi=all_u@psi
        elif op['op'] in {'ideal_cz','cz'}:
            targets=op.get('qubits',op.get('pulse',{}).get('qubits'));a,b=[qubits.index(q) for q in targets]
            for i in range(2**n):
                if (i>>(n-1-a))&1 and (i>>(n-1-b))&1:psi[i]*=-1
        else:raise ValueError('Unsupported ideal operation')
    return psi


def ideal_result(request):
    request=validate_circuit(request);qs=request['qubits']
    psi=simulate_operations(expand_gates(request['gates'],qs,ideal=True),qs)
    return dict(synthetic=True,ideal=True,qubit_order=qs,statevector=[[float(v.real),float(v.imag)] for v in psi],
                probabilities={format(i,'0'+str(len(qs))+'b'):float(abs(v)**2) for i,v in enumerate(psi)},
                fidelity_measured=False)


def build_native_plan(request,devices,cz_profile=None):
    request=validate_circuit(request);qs=request['qubits']
    if len(qs)>3:raise ValueError('Native circuit currently supports at most 3 qubits (reference/tomography budget)')
    operations=expand_gates(request['gates'],qs,cz_profile);points=[]
    def add(ops,**coordinates):
        lowered=lower_operations(ops,{q:devices[q] for q in qs})
        if lowered['duration_ns']>80000:raise ValueError('Circuit exceeds native sequence duration budget')
        points.append(dict(index=len(points),coordinates=coordinates,operations=ops))
    for bits in itertools.product((0,1),repeat=len(qs)):
        add([dict(op='xy',qubit=q,gate='PiGate',phase_rad=0.) for q,b in zip(qs,bits) if b],role='reference',prepared_bits=''.join(map(str,bits)))
    for basis in request['bases']:
        rotate=[]
        for q,b in zip(qs,basis):
            if b in {'X','Y'}:rotate.append(dict(op='xy',qubit=q,gate='PiHalf',phase_rad=-math.pi/2 if b=='X' else 0.))
        add(deepcopy(operations)+rotate,role='signal',measurement_basis=basis)
    cz=next((o['pulse'] for o in operations if o['op']=='cz'),None)
    return dict(schema_version=1,compiler_revision=NATIVE_CZ_REVISION,experiment='circuit.run',qubits=qs,shots=request['shots'],scan={'circuit':request},
                cz=cz,points=points,expected_points=len(points),total_shots=len(points)*request['shots'],
                units=dict(phase='rad',time='ns',amplitude='platform amplitude'),gate_verified=False,
                cz_profile_for_rebuild=cz_profile)

def nominal_tomography(qubits,rows,ideal):
    """Linear Pauli reconstruction, explicitly uncorrected for SPAM and not certified."""
    n=len(qubits);by_basis={r['measurement_basis']:r['joint']['probabilities'] for r in rows if 'measurement_basis' in r and 'joint' in r}
    required={''.join(p) for p in itertools.product('XYZ',repeat=n)}
    if not required<=set(by_basis):
        return dict(complete=False,measurement_bases=sorted(by_basis),target_state_verified=False,
                    note='Computational-basis populations alone do not verify phase coherence')
    matrices={'I':np.eye(2),'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1,-1])}
    rho=np.zeros((2**n,2**n),complex);expectations={}
    for axes in itertools.product('IXYZ',repeat=n):
        pauli=''.join(axes);basis=''.join('Z' if a=='I' else a for a in axes)
        probabilities=by_basis[basis]
        expectation=sum(value*(-1)**sum(int(bit) for bit,a in zip(bits,axes) if a!='I') for bits,value in probabilities.items())
        u=np.array([[1.]])
        for a in axes:u=np.kron(u,matrices[a])
        rho+=expectation*u/(2**n);expectations[pauli]=float(expectation)
    target=np.array([complex(*v) for v in ideal['statevector']])
    return dict(complete=True,pauli_expectations=expectations,density_matrix=[[[float(v.real),float(v.imag)] for v in row] for row in rho],
                target_overlap_uncorrected=float(np.vdot(target,rho@target).real),
                minimum_eigenvalue=float(np.linalg.eigvalsh(rho).min()),readout_correction_applied=False,
                target_state_verified=False,gate_fidelity_measured=False,
                note='Linear tomography includes preparation/readout error; finite-shot nonphysical estimates are retained, not clipped or certified')
