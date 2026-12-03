"""Independent SQ controllers share one evidence-bound synchronous executor.

Compatible route points are compiled into ONE sequence and ONE hardware task.
Neither the root hardware lease nor native Hardware Manager lock is bypassed.
"""
from concurrent.futures import Future
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np

from . import lab_pipeline as p
from .storage import SessionLock,read_json
from qcal_control.interlocks import HardwareTask, require_idle
from qcal_control.parallel_sq import compile_parallel_points, ParallelCompatibilityError


@dataclass(eq=False)
class PointRequest:
    entry: dict
    run: Path
    index: int
    shots: int
    future: Future


def rejection_category(reason):
    text=str(reason).lower()
    for fragment,category in [('spectral','spectral_coverage'),('amplitude','amplitude'),
            ('if center','if_coverage'),('fixed-lo channel','if_coverage'),
            ('carrier','shared_carrier'),('snapshot','reference_configuration'),
            ('channel','physical_channel'),('adc','physical_channel')]:
        if fragment in text:return category
    return 'compile_compatibility'


def frequency_plan_compiler(plan,evidence_root,native=compile_parallel_points,hardware_context_provider=None):
    """Use a qualified plan; incompatible singletons keep their legacy context."""
    pinned=deepcopy(plan)
    def compile_group(entries,wiring):
        try:
            live=hardware_context_provider() if hardware_context_provider is not None else None
            return native(entries,wiring,frequency_plan=pinned,for_execution=True,evidence_root=evidence_root,live_context=live)
        except ParallelCompatibilityError as exc:
            if len(entries)!=1:raise
            sequence,registry,diagnostic=native(entries,wiring)
            diagnostic=dict(diagnostic,frequency_plan_fallback=dict(
                category=rejection_category(exc),reason=str(exc),
                execution='legacy singleton; fixed frequency plan not applied'))
            return sequence,registry,diagnostic
    return compile_group


def compatible_group(pending, wiring, compiler=compile_parallel_points, *, max_width=33):
    """Fair bounded packing: full cohort first, then at most N greedy trials.

    Never enumerate subsets of 33 controllers. One point per qubit belongs in a
    frame; later lookahead points remain pending for subsequent frames.
    """
    if not pending or type(max_width) is not int or not 1<=max_width<=33:
        raise ValueError('Pending points and a 1..33 parallel width required')
    first=pending[0];rejected=[];candidates=[];seen=set()
    def family(m):return (m.entry.get('tool'),m.entry.get('stage_id'),bool(m.entry.get('reference_pair')),m.entry.get('carrier_mode'))
    first_family=family(first)
    for member in pending:
        q=member.entry['qubit']
        if q in seen or member.shots!=first.shots or family(member)!=first_family:continue
        candidates.append(member);seen.add(q)
        if len(candidates)==max_width:break
    def compile_group(group):
        seq,reg,diag=compiler([r.entry for r in group],wiring)
        return seq,reg,dict(diag,dispatch=dict(pending_width=len(pending),
            selected_width=len(group),rejected_groups=list(rejected)))
    try:return candidates,compile_group(candidates)
    except ParallelCompatibilityError as exc:
        rejected.append(dict(qubits=[r.entry['qubit'] for r in candidates],
            category=rejection_category(exc),reason=str(exc)))
        if len(candidates)==1:raise
    group=[first];compiled=compile_group(group)
    for member in candidates[1:]:
        try:new=compile_group(group+[member])
        except ParallelCompatibilityError as exc:
            rejected.append(dict(qubits=[r.entry['qubit'] for r in group+[member]],
                category=rejection_category(exc),reason=str(exc)))
        else:group.append(member);compiled=new
    seq,reg,diag=compiled
    diag['dispatch']['rejected_groups']=rejected
    return group,(seq,reg,diag)


def save_member(member, iq, transaction, task_id):
    """Demultiplex measured IQ into the same per-qubit point contract as serial SQ."""
    p.persist_point(member.run, member.index, member.entry['point'], iq)
    metadata_path = member.run/f'{member.index:05d}.point.json'
    metadata = p.read(metadata_path)
    metadata.update(parallel_qubit=member.entry['qubit'], parallel_transaction=str(transaction),
                    native_task_id=task_id)
    p.save(metadata_path, metadata)
    p.save(member.run/'inflight.json', dict(index=member.index, object_ref=task_id,
        status='saved', parallel_transaction=str(transaction)))


def _sync_saved_file(path):
    # lab_pipeline.save/persist_point use atomic rename but do not fsync.
    # Use a write-capable handle for Windows FlushFileBuffers/_commit.
    with Path(path).open('r+b') as handle:
        handle.flush()
        os.fsync(handle.fileno())


def _verify_and_sync_group(group, arrays, transaction, task_id):
    """Read back the complete group BEFORE confirming strict guard release."""
    request=p.read(transaction/'request.json')
    inflight=p.read(transaction/'inflight.json')
    result=p.read(transaction/'result.json')
    if (result.get('native_task_id')!=task_id or result.get('all_members_raw_saved') is not True
            or result.get('parallel_width')!=len(group) or inflight.get('status')!='saved'
            or inflight.get('object_ref')!=task_id or len(result.get('members',[]))!=len(group)):
        raise ValueError('Incomplete or mismatched saved native group receipt')
    expected=[dict(qubit=r.entry['qubit'],run=str(r.run),index=r.index,
        point_sha256=p.sha256_json(r.entry['point'])) for r in group]
    if request.get('members')!=expected or request.get('shots')!=group[0].shots:
        raise ValueError('Group source request differs from saved members')
    paths=[transaction/'request.json',transaction/'inflight.json',transaction/'result.json']
    for member,saved,base in zip(group,result['members'],expected):
        if any(saved.get(key)!=value for key,value in base.items()):
            raise ValueError('Saved group member identity differs')
        raw=member.run/f'{member.index:05d}.npz'
        meta_path=member.run/f'{member.index:05d}.point.json'
        marker_path=member.run/'inflight.json'
        metadata=p.read(meta_path);marker=p.read(marker_path)
        if (metadata.get('index')!=member.index or metadata.get('raw_file')!=raw.name
                or metadata.get('native_task_id')!=task_id or metadata.get('parallel_qubit')!=member.entry['qubit']
                or metadata.get('parallel_transaction')!=str(transaction)
                or metadata.get('shots')!=member.shots or metadata.get('role')!=member.entry['point']['role']
                or metadata.get('coordinates')!=member.entry['point']['coordinates']
                or marker.get('index')!=member.index or marker.get('object_ref')!=task_id
                or marker.get('status')!='saved' or marker.get('parallel_transaction')!=str(transaction)):
            raise ValueError('Saved member raw sidecar or marker differs from native group')
        digest=hashlib.sha256(raw.read_bytes()).hexdigest()
        if digest!=metadata.get('raw_file_sha256') or digest!=saved.get('raw_sha256'):
            raise ValueError('Saved group raw checksum differs')
        with np.load(raw,allow_pickle=False) as archive:
            iq=archive['iq']
            if (set(archive.files)!={'iq'} or iq.ndim!=3 or iq.shape[0]!=member.shots
                    or iq.shape[1]<1 or iq.shape[2]!=2 or not np.isfinite(iq).all()
                    or not np.array_equal(iq,arrays[member.entry['qubit']])):
                raise ValueError('Saved group IQ differs from returned native data')
        paths.extend([raw,meta_path,marker_path])
    if inflight.get('members')!=result['members']:
        raise ValueError('Saved transaction marker members differ')
    for path in paths:
        _sync_saved_file(path)


class Pipeline:
    def __init__(self, broker):
        self.broker = broker

    def __getattr__(self, name):
        return getattr(p, name)

    def acquire_plan(self, directory, plan_path, shots=1000, timeout=90):
        return self.broker.acquire_plan(Path(directory), Path(plan_path), shots, timeout)

    def require_no_uncertain_tasks(self, directory):
        self.broker.assert_healthy()
        for marker in Path(directory).glob('acquisitions/*/inflight.json'):
            status = p.read(marker).get('status', '')
            if status.startswith(('submitted', 'submission_pending')):
                raise ValueError('Unresolved member task; do not replay '+str(marker))


class ParallelAcquisition:
    def __init__(self, root, batch, *, compiler=compile_parallel_points, coalesce_seconds=.05,hardware_context_provider=None,
                 interleaved_factory=None, max_parallel_width=33, before_submit=None):
        if type(max_parallel_width) is not int or not 1<=max_parallel_width<=33:
            raise ValueError('max_parallel_width must be 1..33')
        self.max_parallel_width=max_parallel_width
        self.before_submit=before_submit
        self.root, self.batch = Path(root), Path(batch)
        self.compiler, self.coalesce_seconds = compiler, coalesce_seconds
        self.frequency_plan_path=self.batch/'xy-frequency-plan.json'
        self.frequency_plan_sha256=None
        self._frequency_plan=None
        self.hardware_context_provider=hardware_context_provider
        self.interleaved_factory=interleaved_factory
        if self.frequency_plan_path.exists():
            from qcal_control.xy_frequency_plan import validate_frequency_plan
            plan=read_json(self.frequency_plan_path)
            live=hardware_context_provider() if hardware_context_provider is not None else None
            validate_frequency_plan(plan,for_execution=True,evidence_root=self.batch,live_context=live)
            self.frequency_plan_sha256=hashlib.sha256(self.frequency_plan_path.read_bytes()).hexdigest()
            self._frequency_plan=deepcopy(plan)
            self.compiler=frequency_plan_compiler(plan,self.batch,compiler,hardware_context_provider)
        self.requests = queue.Queue()
        self.fatal_event, self.closing, self.ready = threading.Event(), threading.Event(), threading.Event()
        self.thread = None
        self.error = None
        self.wiring = None
        self.guard = threading.RLock()
        self.stats = dict(native_submission_intents=0, native_tasks=0, returned_tasks=0,
            saved_member_points=0, parallel_width_counts={str(i): 0 for i in range(1, self.max_parallel_width+1)},
            max_parallel_width=0, native_wall_seconds=0., incompatible_group_splits=0,
            interleaved_cz_points=0,interleaved_cz_wall_seconds=0.,synchronous_sq_cz_tasks=0,
            candidate_rejection_counts={},pending_dispatch_width_counts={str(i):0 for i in range(1,self.max_parallel_width+1)})
        transactions = list((self.batch/'transactions').glob('*'))
        if transactions:
            manifest_path, receipt_path = self.batch/'batch.json', self.batch/'parallel-pilot.json'
            next_index = max(int(path.name) for path in transactions)+1
            if (manifest_path.exists() and receipt_path.exists()
                    and p.read(manifest_path).get('status')=='pilot_waiting_model'
                    and p.read(receipt_path).get('completed')):
                previous = p.read(self.batch/'parallel-hardware-status.json')
                if previous['native_tasks']!=previous['returned_tasks'] or previous.get('fatal'):
                    raise ValueError('Incomplete pilot hardware tasks cannot be resumed')
                self.stats = {key:previous.get(key,deepcopy(value)) for key,value in self.stats.items()}
                if self.stats['native_submission_intents']!=next_index:
                    raise ValueError('Pilot transaction counters do not match saved evidence')
            else:
                # A previously started campaign re-entering its own batch adopts
                # the saved broker snapshot and continues after the last saved
                # transaction. Only the hardware ledger must be clean (every
                # task returned, nothing pending); a software-level fatal flag
                # from an earlier stop does not dirty the ledger.
                saved = p.read(manifest_path).get('broker',{}) if manifest_path.exists() else {}
                if (not saved or saved.get('native_tasks')!=saved.get('returned_tasks')
                        or saved.get('pending_requests')):
                    raise ValueError('Only an explicitly verified pilot may continue existing transactions')
                for key,value in saved.items():
                    if key in self.stats:self.stats[key]=value
                self.stats['native_submission_intents']=next_index

    def pipeline(self):
        return Pipeline(self)

    def snapshot(self):
        import copy
        with self.guard:
            return dict(copy.deepcopy(self.stats), pending_requests=self.requests.qsize(),
                        fatal=self.fatal_event.is_set(), error=str(self.error) if self.error else None)

    def assert_healthy(self):
        if self.fatal_event.is_set():
            raise RuntimeError('Parallel hardware executor failed; no resubmission') from self.error
        if self.closing.is_set():
            raise RuntimeError('Parallel hardware executor is closing')

    def __enter__(self):
        self.thread = threading.Thread(target=self._serve, name='SQ-synchronous-acquisition', daemon=True)
        self.thread.start()
        if not self.ready.wait(30):
            self.close()
            raise RuntimeError('Hardware executor did not acquire its lease')
        self.assert_healthy()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closing.set()
        if self.thread:
            self.thread.join()  # Never abandon an in-flight native task.

    def submit(self, member, wiring):
        with self.guard:
            self.assert_healthy()
            if self.wiring is None:
                self.wiring = wiring
            elif self.wiring != wiring:
                raise ValueError('All workers must use one frozen wiring snapshot')
            self.requests.put(member)
        return member.future.result()

    def _serve(self):
        pending = []
        try:
            with SessionLock(self.root) as root_lease, ExitStack() as cleanup:
                require_idle(self.root, scan_legacy=True)
                service=handler=None
                if self.interleaved_factory is not None:
                    service,handler=self.interleaved_factory(root_lease)
                    cleanup.callback(service.close)
                self.ready.set()
                while not self.closing.is_set() or pending or not self.requests.empty():
                    if (self.batch/'STOP_REQUESTED').exists():
                        raise InterruptedError('Campaign stop requested at a saved-point boundary')
                    if service is not None and not self.closing.is_set():
                        started=time.monotonic()
                        if service.serve_one(handler):
                            with self.guard:
                                self.stats['interleaved_cz_points']+=1
                                self.stats['interleaved_cz_wall_seconds']+=time.monotonic()-started
                            p.save(self.batch/'parallel-hardware-status.json',self.snapshot())
                    if not pending:
                        try:
                            pending.append(self.requests.get(timeout=.1))
                        except queue.Empty:
                            continue
                    deadline = time.monotonic()+self.coalesce_seconds
                    while len(pending) < self.max_parallel_width:
                        try:
                            pending.append(self.requests.get(timeout=max(.001, deadline-time.monotonic())))
                        except queue.Empty:
                            break
                        if time.monotonic() >= deadline:
                            break
                    try:
                        group, compiled = compatible_group(pending, self.wiring, self.compiler, max_width=self.max_parallel_width)
                    except (ValueError, TypeError) as exc:
                        # Compilation failed BEFORE submission: only this point is rejected.
                        first = pending.pop(0)
                        first.future.set_exception(exc)
                        continue
                    if len(group) < len(pending):
                        with self.guard:
                            self.stats['incompatible_group_splits'] += 1
                    dispatch=compiled[2]['dispatch']
                    with self.guard:
                        counts=self.stats['pending_dispatch_width_counts'];key=str(len(pending))
                        counts[key]=counts.get(key,0)+1
                        for rejection in dispatch['rejected_groups']:
                            counts=self.stats['candidate_rejection_counts'];category=rejection['category']
                            counts[category]=counts.get(category,0)+1
                    self._execute_admitted(group, compiled)
                    pending = [r for r in pending if r not in group]
        except BaseException as exc:
            with self.guard:
                self.error = exc
                self.fatal_event.set()
            self.ready.set()
            for item in pending:
                if not item.future.done():
                    item.future.set_exception(exc)
            # submit() and failure publication use the same mutex, so no request
            # can arrive after fatal is set and be left waiting forever.
            while not self.requests.empty():
                item = self.requests.get_nowait()
                if not item.future.done():
                    item.future.set_exception(exc)
            p.save(self.batch/'parallel-hardware-failure.json', dict(at=p.now(),
                error_type=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc(),
                hardware_resubmitted=False))

    def _verify_submission(self, group, compiled):
        """Revalidate inside HardwareTask immediately before native submission."""
        if self.frequency_plan_sha256 is not None:
            current=hashlib.sha256(self.frequency_plan_path.read_bytes()).hexdigest()
            if current!=self.frequency_plan_sha256:
                raise RuntimeError('Frequency plan changed after qualification; no hardware submission')
        previous=compiled[2].get('frequency_plan')
        if previous is None:
            return
        from qcal_control.xy_frequency_plan import validate_frequency_plan, check_execution_scope
        from qcal_control.parallel_sq import _patched_device
        live=self.hardware_context_provider() if self.hardware_context_provider is not None else None
        current=validate_frequency_plan(self._frequency_plan,for_execution=True,
            evidence_root=self.batch,live_context=live)
        if (current.get('hardware_context_sha256')!=previous.get('hardware_context_sha256')
                or current.get('sha256')!=previous.get('sha256')):
            raise RuntimeError('Hardware context or qualification changed before submission')
        check_execution_scope([r.entry for r in group],self.wiring,current,_patched_device)

    def _execute_admitted(self,group,compiled):
        from .native_admission import PreSubmissionRefusal
        try:self._execute_group(group,compiled)
        except PreSubmissionRefusal as exc:
            if (self.root/'runtime/hardware_inflight.json').exists():
                raise RuntimeError('A pre-submission refusal retained an unresolved guard') from exc
            tx=self.batch/'transactions'/f"{self.stats['native_submission_intents']-1:06d}"
            p.save(tx/'known-plan-refusal.json',dict(reason=str(exc),native_submitted=False,
                hardware_replayed=False,members=[m.entry['qubit'] for m in group]))
            if len(group)==1:
                group[0].future.set_exception(exc)
                return
            # Only split a rejected, never submitted frame; never resample a
            # returned/unknown/save-failed hardware task.
            middle=len(group)//2
            with self.guard:self.stats['incompatible_group_splits']+=1
            for subset in (group[:middle],group[middle:]):
                fresh=self.compiler([m.entry for m in subset],self.wiring)
                self._execute_admitted(subset,fresh)

    def _execute_group(self, group, compiled):
        if all(m.entry.get('reference_pair') for m in group):
            from .reference_acquisition import execute_reference_pairs
            return execute_reference_pairs(self,group,compiled)
        import ray
        from lqcs.dataking.run_experiment import run_sequences_remote
        seq, registry, diagnostic = compiled
        with self.guard:
            ordinal = self.stats['native_submission_intents']
            self.stats['native_submission_intents'] += 1
        transaction = self.batch/'transactions'/f'{ordinal:06d}'
        transaction.mkdir(parents=True, exist_ok=False)
        members = [dict(qubit=r.entry['qubit'], run=str(r.run), index=r.index,
                        point_sha256=p.sha256_json(r.entry['point'])) for r in group]
        p.save(transaction/'request.json', dict(members=members, shots=group[0].shots,
            compiled_diagnostics=diagnostic, submitted_at=p.now(), synthetic=False,
            contract='one native sequence, synchronous multi-route readout'))
        started = time.monotonic()
        with HardwareTask(self.root, transaction, 0, require_durable_save=True) as flight:
            try:
                self._verify_submission(group,compiled)
                if self.before_submit is not None:self.before_submit(self,group,compiled,transaction)
            except BaseException:
                # No remote() call has happened: this is a known rejection,
                # unlike a lost response from an attempted submission.
                flight.cancel_before_submission()
                raise
            task = run_sequences_remote.options(max_retries=0, retry_exceptions=False).remote(
                [seq], reg=registry, stats=group[0].shots)
            task_id = task.hex()
            with self.guard:
                self.stats['native_tasks'] += 1
            p.save(transaction/'inflight.json', dict(index=0, object_ref=task_id, status='submitted'))
            flight.submitted(task_id)
            for member in group:
                p.save(member.run/'inflight.json', dict(index=member.index, object_ref=task_id,
                    status='submitted; never auto-retry', parallel_transaction=str(transaction)))
            result = ray.get(task, timeout=120)
            flight.returned()
            arrays = {}
            for member in group:
                qubit = member.entry['qubit']
                iq = np.asarray(result[0][qubit], dtype=float)
                if (iq.ndim != 3 or iq.shape[0] != member.shots or iq.shape[1] < 1 or iq.shape[2] != 2
                        or not np.isfinite(iq).all()):
                    raise ValueError('Malformed native IQ for '+qubit)
                arrays[qubit] = iq
            for member in group:
                save_member(member, arrays[member.entry['qubit']], transaction, task_id)
            for saved in members:
                metadata=p.read(Path(saved['run'])/f"{saved['index']:05d}.point.json")
                saved['raw_sha256']=metadata['raw_file_sha256']
            p.save(transaction/'inflight.json', dict(index=0, object_ref=task_id,
                status='saved', members=members, returned_at=p.now()))
            p.save(transaction/'result.json', dict(native_task_id=task_id, members=members,
                parallel_width=len(group), native_wall_seconds=time.monotonic()-started,
                all_members_raw_saved=True, returned_at=p.now(), physical_quality_verified=False))
            _verify_and_sync_group(group, arrays, transaction, task_id)
            flight.durably_saved(transaction/'result.json')
        with self.guard:
            self.stats['returned_tasks'] += 1
            self.stats['saved_member_points'] += len(group)
            counts=self.stats['parallel_width_counts'];key=str(len(group))
            counts[key]=counts.get(key,0)+1
            self.stats['max_parallel_width'] = max(self.stats['max_parallel_width'], len(group))
            self.stats['native_wall_seconds'] += time.monotonic()-started
        p.save(self.batch/'parallel-hardware-status.json', self.snapshot())
        for member in group:
            member.future.set_result(arrays[member.entry['qubit']])

    def acquire_plan(self, directory, plan_path, shots=1000, timeout=90):
        self.assert_healthy()
        plan = p.read(plan_path)
        if not 256 <= shots <= 1000:
            raise ValueError('Parallel campaign shots must be 256..1000')
        if plan.get('extension_version'):
            raise ValueError('This campaign executes the twelve core SQ stages only')
        with SessionLock(directory):
            self.pipeline().require_no_uncertain_tasks(directory)
            state = p.state(directory)
            if plan.get('route_sha256') != p.sha256_json(state['route']):
                raise ValueError('Session changed since plan preparation')
            if any(a['status']=='pending_review' for a in state['attempts']):
                raise ValueError('Review pending acquisition before continuing')
            stage_id=(plan.get('stage_id', 'final_iq') if plan.get('auxiliary_final_iq')
                      else p.RouteState.from_dict(state['route']).stage_for(plan['tool']).stage_id)
            run = directory/'acquisitions'/p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
            run.mkdir(parents=True)
            p.save(run/'request.json', plan)
            observation = dict(tool=plan['tool'], synthetic=False,
                metadata=dict(device_id='N36C10', qubit_id=plan['qubit'], session_id=state['identity'][2]),
                current_parameters=plan['current_parameters'], sweep=plan['scan'],
                acquisition=dict(shots=shots, backend='lqcs', iq_window=-1,
                    excitation_variant=plan.get('excitation_variant', 'native default sequence'),
                    calibration_target=plan.get('calibration_target'), stage_id=plan.get('stage_id')),
                provenance=dict(source='real_quantum_hardware', sample_path=plan['sample_path'],
                    plan_sha256=p.sha256_json(plan), parallel_campaign=str(self.batch),
                    execution='compatible route points share one synchronous native task; conflicting carriers serialize',
                    pulse_conventions='native sequencer; controls aligned to preserve route-local delays'),
                parameter_application=plan['parameter_application'], cloud_points=[],
                acquisition_coverage=dict(complete=False, expected_points=len(plan['points']), saved_points=0))
            if plan.get('runtime_execution_config'):
                observation['provenance']['runtime_execution_config']=plan['runtime_execution_config']
                observation['provenance']['execution_budget']=plan.get('execution_budget')
            p.save(run/'observation_header.json', observation)
            p.save(run/'progress.json',dict(updated_at=p.now(),**observation['acquisition_coverage']))
            try:
                profile=getattr(self,'compiler_profile',dict(mode='legacy_dynamic'))
                observation['provenance']['compiler_profile']=profile
                p.save(run/'observation_header.json',observation)
                index=0
                from .reference_requests import make_request
                while index<len(plan['points']):
                    if (self.batch/'STOP_REQUESTED').exists() or (run/'STOP_REQUESTED').exists():
                        raise InterruptedError('Stop requested at a saved-point boundary')
                    member,count=make_request(plan,run,index,shots,profile,stage_id)
                    iq=self.submit(member,plan['wiring'])
                    for frame in range(count):
                        point=plan['points'][index+frame]
                        observation['cloud_points'].append(dict(role=point['role'],coordinates=point['coordinates'],
                            iq=iq[:,frame:frame+1,:].tolist() if count==2 else iq[:,-1:,:].tolist()))
                    index+=count
                    observation['acquisition_coverage']['saved_points']=index
                    p.save(run/'progress.json',dict(updated_at=p.now(),**observation['acquisition_coverage']))
                from .reference_context import reference_context
                observation['provenance']['reference_context']=reference_context(run,plan)
                observation['acquisition_coverage']['complete'] = True
                p.save(run/'observation.json', observation)
                p.save(run/'progress.json', dict(updated_at=p.now(), **observation['acquisition_coverage']))
                return (p.ingest_auxiliary(directory, observation, run)
                        if plan.get('auxiliary_final_iq') else p.ingest(directory, observation))
            except BaseException as exc:
                p.save(run/'observation.json', observation)
                p.save(run/'failure.json', dict(time=p.now(), error=repr(exc), traceback=traceback.format_exc(),
                    auto_retry=False, executor_fatal=self.fatal_event.is_set()))
                if observation['cloud_points']:
                    if plan.get('auxiliary_final_iq'):
                        p.ingest_auxiliary(directory, observation, run)
                    else:
                        p.ingest(directory, observation)
                raise
