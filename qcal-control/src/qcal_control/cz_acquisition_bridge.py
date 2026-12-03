"""CZ client side of a broker-owned, exclusive/interleaved acquisition.

The injected ``submit_point(request)`` port must return only after the broker
has submitted once and saved the original two-qubit RunStore point. This
module never connects to hardware, imports Ray, clears native guards, or
retries a request. It does not implement synchronous mixed SQ/CZ compilation.
"""
from copy import copy,deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import plans
from .storage import HardwareLock, RunStore, now, read_json, write_json


SCHEMA='cz-broker-point-v1'
MODE='exclusive_interleaved'
EXPERIMENTS=frozenset({'pair.iqraw','pair.cz_diabatic_map','pair.cz_phase',
    'pair.cz_local_phase','pair.cz_validate','pair.cz_irb'})
NATIVE_OPTIONS={'correctZ':False,'correctX':False}


def _pulse_authority(pulse):
    """Immutable physical permissions, excluding candidate values/compensation."""
    from .gates import CZPulse
    pulse=CZPulse.from_dict(pulse).to_dict();waveform=pulse.get('waveform') or {}
    return dict(qubits=pulse['qubits'],coupler=pulse['coupler'],
        amplitude_limits=pulse['amplitude_limits'],duration_limits_ns=pulse['duration_limits_ns'],
        time_grid_ns=pulse['time_grid_ns'],edge_ns=pulse['edge_ns'],
        qubit_z_limits={q:row['limits'] for q,row in pulse['qubit_z'].items()},
        waveform_kind=waveform.get('kind'),gaussian_fwhm_ns=waveform.get('gaussian_fwhm_ns'))


class CZPointHandler:
    """Allowlisted file-queue handler constructed by the actual root owner.

    Constructor freezes root permissions and original physical profile bounds.
    Each request binds a registered round's current candidate; neither the
    unbound per-run interface.json nor later widened global profiles grant new
    permissions. No SDK connection occurs until a validated request is served.
    """
    def __init__(self,project_root,allowed_couplers,allowed_qubits,*,root_lease,backend=None):
        self.root=Path(project_root).resolve();self.root_lease=root_lease;self.backend=backend
        self.allowed_couplers=frozenset(allowed_couplers);self.allowed_qubits=frozenset(allowed_qubits)
        if (not self.allowed_couplers or not self.allowed_qubits or
                any(not isinstance(v,str) or not v for v in self.allowed_couplers|self.allowed_qubits)):
            raise ValueError('explicit nonempty CZ coupler/qubit scope required')
        self.interface=deepcopy(read_json(self.root/'configs/lq-interface.json'))
        if not self.allowed_qubits<=set(self.interface.get('enabled_qubits',[])):
            raise ValueError('CZ scope exceeds root enabled targets')
        profiles=read_json(self.root/'configs/cz-profiles.json')['profiles']
        self.authorities={c:[] for c in self.allowed_couplers}
        for profile in profiles.values():
            pulse=profile.get('pulse',{})
            if not profile.get('enabled') or pulse.get('coupler') not in self.allowed_couplers:continue
            if not set(pulse.get('qubits',[]))<=self.allowed_qubits:continue
            authority=_pulse_authority(pulse)
            self.authorities[pulse['coupler']].append(authority)
        if any(not values for values in self.authorities.values()):
            raise ValueError('each CZ scope coupler needs original enabled physical authority')

    def execution_interface(self,request):
        from . import cz_workflow as workflow
        from .gates import CZPulse
        store,_,plan,snapshot=_source(self.root,request['run'])
        if canonical_sha256(request)!=canonical_sha256(point_request(self.root,store.path,request['index'])):
            raise ValueError('request differs from source before scope authorization')
        if not set(request['qubits'])<=self.allowed_qubits:
            raise ValueError('CZ request qubits exceed batch scope')
        # Native Agent rounds carry their registry next to stages, not a path
        # supplied by the IPC caller. Legacy external workflows are not routed.
        candidates=[parent/'workflow.json' for parent in store.path.parents
            if parent.parent==self.root/'data/gate-calibrations' and (parent/'workflow.json').is_file()]
        if len(candidates)!=1:raise ValueError('CZ broker run needs one registered round workflow')
        spec=workflow.load_workflow(self.root,candidates[0])
        if str(store.path) not in spec['runs']:raise ValueError('CZ run is not registered in its workflow')
        coupler=spec['coupler']
        if (coupler not in self.allowed_couplers or plan.get('workflow_coupler')!=coupler
                or request['coupler'] not in (None,coupler) or plan['qubits']!=spec['qubits']):
            raise ValueError('CZ workflow pair/coupler exceeds batch scope')
        if request['coupler'] is None and plan['experiment']!='pair.iqraw':
            raise ValueError('only initial joint IQ may omit the physical coupler')
        if (plan.get('workflow_id')!=spec['workflow_id'] or
                plan.get('workflow_context_id')!=workflow.fingerprint(spec['context'])):
            raise ValueError('CZ run workflow identity/context differs')
        pulse=CZPulse.from_dict(spec['pulse']).to_dict()
        authority=_pulse_authority(pulse)
        if not any(canonical_sha256(authority)==canonical_sha256(a) for a in self.authorities[coupler]):
            raise ValueError('workflow pulse bounds exceed frozen physical authority')
        if plan.get('cz'):
            if CZPulse.from_dict(plan['cz']).to_dict()!=pulse:
                raise ValueError('prepared CZ pulse differs from current registered candidate')
            if workflow._compensation_status(self.root,spec)=='stale':
                raise ValueError('CZ compensation evidence is stale')
            if any(not workflow._prerequisite_valid(self.root,spec['prerequisites'].get(k,{}),
                workflow.fingerprint(spec['context'])) for k in workflow.PREREQUISITES):
                raise ValueError('CZ prerequisite evidence missing, changed or stale')
        workflow._check_operating_point(spec['context'],snapshot['devices'],spec['qubits'])
        if plan.get('working_point_patch'):
            patch=plan['working_point_patch']
            workflow._load_working_point_patch(self.root,patch['path'],spec['qubits'],patch,coupler=coupler)
            workflow._check_working_point_preflight(snapshot['devices'],spec['qubits'],snapshot['wiring'],request['coupler'])
        current=read_json(self.root/'configs/lq-interface.json')
        if current.get('sample_path')!=self.interface.get('sample_path'):
            raise ValueError('root sample changed after broker scope was frozen')
        interface=deepcopy(self.interface)
        interface['enabled_qubits']=sorted(self.allowed_qubits&set(current.get('enabled_qubits',[])))
        interface['enabled_experiments']=sorted(set(interface.get('enabled_experiments',[]))&set(current.get('enabled_experiments',[])))
        for key in ('acquisition_enabled','allow_cz_acquisition'):
            interface[key]=bool(interface.get(key) and current.get(key))
        if not set(spec['qubits'])<=set(interface['enabled_qubits']) or plan['experiment'] not in interface['enabled_experiments']:
            raise ValueError('current root permission does not allow this CZ request')
        interface['cz_profiles']={}
        if plan.get('profile_name'):
            interface['cz_profiles'][plan['profile_name']]=dict(enabled=True,pulse=pulse,gate_verified=False)
        return interface

    def __call__(self,request):
        interface=self.execution_interface(request)
        if self.backend is None:
            from .backend_lqcs import LQCSBackend
            backend=LQCSBackend(self.root,interface)
        else:
            backend=copy(self.backend);backend.interface=interface
        return execute_broker_point(request,backend,self.root,root_lease=self.root_lease)


def canonical_sha256(value):
    payload=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _inside(path,parent,label):
    path=Path(path).resolve();parent=Path(parent).resolve()
    if path==parent or not path.is_relative_to(parent):
        raise ValueError(label+' must stay inside '+str(parent))
    return path


def _source(root,directory):
    root=Path(root).resolve()
    directory=_inside(directory,root/'data/gate-calibrations','gate-calibrations run')
    for name in ('run.json','plan.json','snapshot.json'):
        _inside(directory/name,directory,'run source')
    store=RunStore(directory);state=store.read()
    if set(state.get('checksums',{}))!={'plan.json','snapshot.json'}:
        raise ValueError('prepared plan/snapshot checksums required')
    for row in state.get('records',[]):
        _inside(directory/row['raw'],directory/'acquisitions','raw point')
    state=store.verify()
    plan=read_json(directory/'plan.json');snapshot=read_json(directory/'snapshot.json')
    plans.validate(plan,snapshot['devices'])
    if plan['experiment'] not in EXPERIMENTS:
        raise ValueError('only declared CZ core experiments support this bridge')
    if 'analog_calibration' in plan:
        raise ValueError('delegated analog calibration verification is not implemented')
    return store,state,plan,snapshot


def point_request(root,directory,index):
    """Build a JSON-only source-bound request; never reserve or submit a point."""
    store,state,plan,_=_source(root,directory)
    if type(index) is not int or index<0 or index>=len(plan['points']) or index!=state['completed_points']:
        raise ValueError('point index must be the next unsaved integer index')
    if state.get('inflight') or state['status'] not in {'prepared','acquiring'}:
        raise ValueError('pending/inflight or uncertain point cannot be dispatched')
    if (store.path/'acquisitions'/f'{index:04d}.native-task.json').exists():
        raise ValueError('existing native receipt prevents point replay')
    return dict(schema_version=SCHEMA,run=str(store.path),index=index,
        checksums=deepcopy(state['checksums']),point_sha256=canonical_sha256(plan['points'][index]),
        qubits=list(plan['qubits']),coupler=plan.get('coupler') or plan.get('context_coupler') or
            (plan.get('cz') or {}).get('coupler'),shots=plan['shots'],
        native_options=dict(NATIVE_OPTIONS),execution_mode=MODE)


def verify_saved_point(root,request,receipt):
    """Verify the saved point, not an IPC success assertion or a native ID alone."""
    if not isinstance(request,dict) or request.get('schema_version')!=SCHEMA:
        raise ValueError('invalid CZ point request')
    store,state,plan,_=_source(root,request['run'])
    index=request['index']
    if type(index) is not int or not 0<=index<len(plan['points']):
        raise ValueError('invalid point index in saved receipt')
    expected=dict(schema_version=SCHEMA,run=str(store.path),index=index,
        checksums=state['checksums'],point_sha256=canonical_sha256(plan['points'][index]),
        qubits=list(plan['qubits']),coupler=plan.get('coupler') or plan.get('context_coupler') or
            (plan.get('cz') or {}).get('coupler'),shots=plan['shots'],
        native_options=NATIVE_OPTIONS,execution_mode=MODE)
    if canonical_sha256(request)!=canonical_sha256(expected):
        raise ValueError('saved request no longer matches prepared source')
    if (not isinstance(receipt,dict) or receipt.get('status')!='saved'
            or receipt.get('run')!=str(store.path) or type(receipt.get('index')) is not int
            or receipt['index']!=index or receipt.get('execution_mode')!=MODE):
        raise ValueError('broker saved receipt does not match point/run/mode')
    task=receipt.get('task_id')
    if not isinstance(task,str) or not task.strip():raise ValueError('native task receipt required')
    if state['completed_points']!=index+1 or len(state['records'])!=index+1 or state.get('inflight'):
        raise ValueError('broker has not saved exactly the requested point')
    record=state['records'][index]
    if record.get('index')!=index:raise ValueError('saved record index differs')
    raw_path=_inside(store.path/record['raw'],store.path/'acquisitions','saved raw')
    expected_raw=store.path/'acquisitions'/f'{index:04d}.npz'
    if raw_path!=expected_raw:raise ValueError('saved raw filename differs from point index')
    side_path=raw_path.with_suffix('.json')
    native_path=raw_path.with_suffix('.native-task.json')
    _inside(side_path,store.path/'acquisitions','point sidecar')
    _inside(native_path,store.path/'acquisitions','native task receipt')
    side=read_json(side_path);native=read_json(native_path)
    if (side.get('index')!=index or side.get('raw')!=raw_path.name
            or side.get('sha256')!=record['sha256'] or receipt.get('raw_sha256')!=record['sha256']
            or side.get('analysis')!=record.get('analysis')):
        raise ValueError('saved sidecar/hash does not match the RunStore record')
    if (native.get('run')!=str(store.path) or native.get('index')!=index
            or native.get('task_id')!=task or native.get('checksums')!=state['checksums']
            or record.get('analysis',{}).get('native_task_id')!=task):
        raise ValueError('native task receipt/source binding differs')
    if record.get('analysis',{}).get('accepted_shape') is not True:
        raise ValueError('saved joint IQ did not pass native shape checks')
    with np.load(raw_path,allow_pickle=False) as arrays:
        if set(arrays.files)!=set(plan['qubits']):raise ValueError('saved IQ qubit membership differs')
        shape=None
        for q in plan['qubits']:
            value=arrays[q]
            if (value.ndim!=3 or value.shape[0]!=plan['shots'] or value.shape[1]<1 or value.shape[2]!=2
                    or value.dtype.kind not in 'fiu' or not np.isfinite(value).all()
                    or shape is not None and value.shape!=shape):
                raise ValueError('saved joint IQ shape/shots/finite alignment differs')
            shape=value.shape
    return record


def _claim(store):
    path=store.path/'broker-client-intent.json'
    body=dict(schema_version=SCHEMA,run=str(store.path),claimed_at=now(),
        execution_mode=MODE,native_retry_permitted=False)
    with path.open('xb') as handle:
        handle.write((json.dumps(body,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))
        handle.flush();os.fsync(handle.fileno())


def execute(directory,backend,project_root,*,submit_point,analyze=None,progress=print):
    """Delegate a fresh plan to a broker that durably saves each native point.

    ``submit_point`` must not return a raw-only result or clear a native guard
    before RunStore persistence. This function deliberately has no automatic
    reconnect/resume/retry; a lost response requires explicit broker review.
    """
    store,state,plan,_=_source(project_root,directory)
    if (state['status']!='prepared' or state.get('inflight') or state['completed_points']
            or state['records'] or (store.path/'broker-client-intent.json').exists()
            or any((store.path/'acquisitions').glob('*.native-task.json'))):
        raise ValueError('CZ broker execution requires a freshly prepared, unclaimed run without receipts')
    if not callable(submit_point):raise ValueError('a configured broker submit_point port is required')
    backend.authorize(plan)
    lease=store.path/'broker-client';lease.mkdir(exist_ok=True)
    with HardwareLock(lease):
        # This is a local client lease, never the root or server's RunStore lock.
        _claim(store)
        try:
            for index in range(len(plan['points'])):
                if (store.path/'STOP_REQUESTED').exists() or (Path(project_root)/'STOP_REQUESTED').exists():
                    current=store.read()
                    if current.get('inflight'):raise ValueError('cannot stop while broker point is inflight')
                    store.update(status='stopped',reason='STOP_REQUESTED before next delegated point')
                    return store.read()
                request=point_request(project_root,store.path,index)
                write_json(store.path/'broker-requests'/f'{index:04d}.json',request)
                receipt=submit_point(deepcopy(request))
                verify_saved_point(project_root,request,receipt)
                write_json(store.path/'broker-receipts'/f'{index:04d}.json',receipt)
                progress(f"{plan['experiment']} {index+1}/{len(plan['points'])} saved via broker: {store.path}")
            if analyze is None:
                from .runner import analyze_run
                analyze=analyze_run
            analyze(store.path)
            store.update(status='completed',completed_at=now(),calibration_status='needs_review')
            return store.read()
        except BaseException as exc:
            try:
                write_json(store.path/'broker-client-failure.json',dict(at=now(),error_type=type(exc).__name__,
                    error=str(exc),hardware_resubmitted=False,automatic_resume_permitted=False))
            except OSError as diagnostic:exc.add_note('Broker client failure receipt could not be saved: '+str(diagnostic))
            # Native state/guards remain exclusively owned by the broker.
            raise


def execute_broker_point(request,backend,project_root,*,root_lease):
    """Broker-thread handler: one native submission and one durably saved point.

    The caller supplies its existing root lease object, never via IPC. Guard
    release happens after raw, sidecar, native receipt and RunStore validation.
    Returned-but-unsaved data, lost task references and persistence failures
    preserve the global guard; this function never repeats a native request.
    """
    from .interlocks import require_idle
    from .runner import _native_analysis

    root=Path(project_root).resolve()
    handle=getattr(root_lease,'handle',None)
    if handle is None or handle.closed or Path(handle.name).resolve()!=root/'.lock':
        raise ValueError('the broker must supply its open root hardware lease')
    if not isinstance(request,dict) or request.get('schema_version')!=SCHEMA:
        raise ValueError('invalid canonical CZ point request')
    store,_,_,_=_source(root,request['run'])
    with HardwareLock(store.path):
        expected=point_request(root,store.path,request['index'])
        if canonical_sha256(request)!=canonical_sha256(expected):
            raise ValueError('canonical CZ request differs from source plan/snapshot')
        _,_,plan,snapshot=_source(root,store.path)
        backend.authorize(plan)
        require_idle(root,scan_legacy=True)
        if (store.path/'STOP_REQUESTED').exists() or (root/'STOP_REQUESTED').exists():
            raise ValueError('STOP_REQUESTED before delegated native submission')
        backend.connect()
        index=request['index'];point=plan['points'][index]
        seq,reg,preview=backend.compile_point(point,snapshot['devices'],snapshot['wiring'],
            plan['qubits'],request['coupler'])
        write_json(store.path/'broker-native-previews'/f'{index:04d}.json',dict(
            request_sha256=canonical_sha256(request),compiled=preview,hardware_submitted=False))
        # Recheck mutable files after potentially expensive compilation.
        if canonical_sha256(point_request(root,store.path,index))!=canonical_sha256(request):
            raise ValueError('source changed during broker compilation')
        import ray
        from lqcs.dataking.run_experiment import run_sequences_remote
        guard=root/'runtime/hardware_inflight.json'
        task_id=None;invoked=False;returned=False;saved=False
        try:
            store.reserve_point(index)
            write_json(guard,dict(run=str(store.path),index=index,task_id=None,
                state='submission_pending',created_at=now(),source='cz-broker',
                execution_mode=MODE,request_sha256=canonical_sha256(request)))
            invoked=True
            task=run_sequences_remote.options(max_retries=0,retry_exceptions=False).remote(
                [seq],reg=reg,stats=plan['shots'],**NATIVE_OPTIONS)
            task_id=task.hex()
            store.append_task_receipt(index,task_id)
            store.start_task(index,task_id)
            write_json(guard,dict(run=str(store.path),index=index,task_id=task_id,
                state='submitted',created_at=now(),source='cz-broker',
                execution_mode=MODE,request_sha256=canonical_sha256(request)))
            result=ray.get(task,timeout=float(backend.interface.get('point_timeout_s',120)))
            returned=True
            if not isinstance(result,(list,tuple)) or len(result)!=1 or not isinstance(result[0],dict):
                raise ValueError('native CZ result must contain one sequence mapping')
            raw={q:np.asarray(value) for q,value in result[0].items()}
            try:
                analysis=_native_analysis(raw,plan,snapshot['devices'],task_id)
            except Exception as exc:
                store.commit_point(index,raw,dict(analysis_error=str(exc),native_task_id=task_id,accepted_shape=False))
                saved=True
                raise ValueError('raw joint IQ saved but shape/analysis validation failed') from exc
            store.commit_point(index,raw,analysis);saved=True
            receipt=dict(status='saved',run=str(store.path),index=index,task_id=task_id,
                raw_sha256=store.read()['records'][index]['sha256'],execution_mode=MODE)
            verify_saved_point(root,request,receipt)
            write_json(store.path/'broker-native-receipts'/f'{index:04d}.json',dict(
                request=request,receipt=receipt,saved_at=now(),hardware_resubmitted=False))
            guard.unlink()
            return receipt
        except BaseException as exc:
            terminal=isinstance(exc,ray.exceptions.RayTaskError)
            persisted=True
            if terminal:
                returned=True
                try:store.update(terminal_task=store.read().get('inflight'),inflight=None)
                except OSError as diagnostic:
                    persisted=False;exc.add_note('Terminal task state could not be saved: '+str(diagnostic))
            try:
                write_json(store.path/'broker-native-failure.json',dict(error_type=type(exc).__name__,
                    error=str(exc),index=index,task_id=task_id,native_invoked=invoked,native_returned=returned,
                    raw_saved=saved,terminal_native_task=terminal,hardware_resubmitted=False))
            except OSError as diagnostic:
                persisted=False;exc.add_note('Native failure receipt could not be saved: '+str(diagnostic))
            try:store.fail(str(exc),uncertain=bool(invoked and not terminal))
            except OSError as diagnostic:
                persisted=False;exc.add_note('Native failure state could not be saved: '+str(diagnostic))
            if persisted and (terminal or not invoked):guard.unlink(missing_ok=True)
            raise
