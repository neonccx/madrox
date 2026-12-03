"""Prospective whole-plan cohorts; never split a cohort after its first frame."""
from dataclasses import dataclass, replace
from collections.abc import Mapping
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
import queue
import math
import time
import traceback

from . import lab_pipeline as p
from .storage import SessionLock
from .reference_requests import make_request
from .batch.run_sq_parallel_aba_probe import FixedProbeAcquisition, boundary
from qcal_control.parallel_sq import ParallelCompatibilityError
from qcal_control.parallel_sq import resource_signature
from .native_admission import PreSubmissionRefusal
from .parallel_acquisition import _sync_saved_file


def plan_offsets(plan, profile):
    offsets=[];index=0
    while index<len(plan['points']):
        offsets.append(index)
        pair=plan['points'][index:index+2]
        atomic=(profile.get('mode')=='stable_reference_pair_v1' and len(pair)==2
            and [v['role'] for v in pair]==['reference_0','reference_1']
            and pair[0]['patches']==pair[1]['patches'])
        index+=2 if atomic else 1
    return offsets


def verify_plan_group(group, plans, compiler, wiring, profile, check_stop=None):
    offsets=plan_offsets(plans[group[0].entry['qubit']],profile)
    for member in group:
        if plan_offsets(plans[member.entry['qubit']],profile)!=offsets:
            raise ParallelCompatibilityError('Whole-plan frame grids differ')
    for index in offsets:
        if check_stop is not None and check_stop():
            raise InterruptedError('Stop during offline whole-plan compatibility; no submission')
        entries=[make_request(plans[m.entry['qubit']],m.run,index,m.shots,profile,
            m.entry.get('stage_id'))[0].entry for m in group]
        compiler(entries,wiring)  # Pure sequence construction, no SDK/native/model calls.
    return offsets


def wave_ready(targets, pending_qubits, active_qubits, finished_qubits):
    return set(targets)<=set(pending_qubits)|set(active_qubits)|set(finished_qubits)


def screen_plan_group(group, plans, wiring, profile):
    """Reject incompatible RF grids without constructing any waveform envelope.

    This is only a cheap packing screen. The selected complete group still has
    every original frame compiled, then every actual native command admitted.
    """
    if not group or len({m.entry['qubit'] for m in group})!=len(group):return False
    offsets=plan_offsets(plans[group[0].entry['qubit']],profile)
    if any(plan_offsets(plans[m.entry['qubit']],profile)!=offsets for m in group):return False
    for index in offsets:
        drives={};adc_frequencies={}
        for member in group:
            entry=make_request(plans[member.entry['qubit']],member.run,index,member.shots,
                profile,member.entry.get('stage_id'))[0].entry
            if entry.get('reference_pair'):entry=dict(entry,point=entry['reference_pair'][1])
            signature=resource_signature(entry,wiring)
            for c in signature['carriers']:
                if c['field']=='fc' and c['active_waveform']:
                    drives.setdefault(c['source'],[]).append(c['frequency_ghz'])
                elif c['field']=='fc_read':
                    lo=profile.get('readout_los',{}).get(c['source'],c['carrier_ghz'])
                    if abs(c['frequency_ghz']-lo)>=.4:return False
                    previous=adc_frequencies.setdefault(signature['adc'],[])
                    if any(abs(c['frequency_ghz']-f)<=1e-9 for f in previous):return False
                    previous.append(c['frequency_ghz'])
        if any(max(tones)-min(tones)>=.8 for tones in drives.values()):return False
    return True


@dataclass
class PlanCohort:
    identity: str
    members: list
    offsets: list
    plan_sha256: dict
    cursor: int=0

    @property
    def complete(self):
        return self.cursor==len(self.offsets)

    @property
    def qubits(self):
        return {m.entry['qubit'] for m in self.members}

    @property
    def runs(self):
        return {str(m.run) for m in self.members}

    def take(self, pending):
        if self.complete:return None
        wanted={m.entry['qubit']:str(m.run) for m in self.members}
        selected={}
        for m in pending:
            q=m.entry['qubit']
            if q not in wanted:continue
            if str(m.run)!=wanted[q] or q in selected or m.index!=self.offsets[self.cursor]:
                raise ValueError('Cohort participant/run/index changed; no split or replay')
            selected[q]=m
        if set(selected)!=set(wanted):return None
        return [selected[m.entry['qubit']] for m in self.members]

    def advance(self):
        if self.complete:raise ValueError('Completed cohort cannot be dispatched again')
        self.cursor+=1

    def document(self):
        return dict(identity=self.identity,qubits=sorted(self.qubits),runs=sorted(self.runs),
            expected_native_frames=len(self.offsets),saved_native_frames=self.cursor,
            complete=self.complete,plan_sha256=self.plan_sha256,
            participants_frozen_until_plan_end=True)


class FixedPlanCohortAcquisition(FixedProbeAcquisition):
    def __init__(self,*args,targets,deadline,cohort_preflight=None,route_assignments=None,
                 new_cohort_wait_seconds=None,idle_cohort_wait_seconds=None,**kwargs):
        super().__init__(*args,**kwargs)
        for value in (new_cohort_wait_seconds,idle_cohort_wait_seconds):
            if (value is not None and
                    (isinstance(value,bool) or not isinstance(value,(int,float))
                     or not math.isfinite(value) or value<=0)):
                raise ValueError('Prospective cohort wait must be a finite positive number')
        self.new_cohort_wait_seconds=new_cohort_wait_seconds
        # Adaptive collection window: while other cohorts keep the hardware
        # busy, a longer window lets late same-stage agents join one cohort
        # (fewer frames, no hardware idle). With no active cohort the shorter
        # idle window starts acquisition promptly. Cohort membership is still
        # frozen for the whole plan, so reference context is unchanged.
        self.idle_cohort_wait_seconds=idle_cohort_wait_seconds
        self.scheduler=dict(phase='starting',queued_qubits=[],waiting_for_qubits=[])
        self.targets=frozenset(targets)
        self.route_assignments=None
        if route_assignments is not None:
            if (not isinstance(route_assignments,Mapping) or not route_assignments
                    or any(not isinstance(owner,str) or not owner.strip()
                           or not isinstance(qubits,(list,tuple)) or not qubits
                           or any(not isinstance(q,str) or not q for q in qubits)
                           for owner,qubits in route_assignments.items())):
                raise ValueError('Route assignments require named, nonempty ordered target lists')
            flattened=[q for qubits in route_assignments.values() for q in qubits]
            if len(flattened)!=len(set(flattened)) or set(flattened)!=self.targets:
                raise ValueError('Route assignments must partition every target exactly once')
            self.route_assignments={owner:tuple(qubits) for owner,qubits in route_assignments.items()}
        self.deadline=p.datetime.fromisoformat(deadline) if deadline is not None else None
        self.finished_agents=set()
        self.cohorts=[]
        self.plans={}
        self.cohort_serial=0
        self.cohort_preflight=cohort_preflight
        self.known_plan_refusals=[]
        self.failure=None

    def cancel(self,cause):
        """Wake queued controllers at a saved boundary; never abandon a task."""
        with self.guard:
            if self.error is None:self.error=cause
            self.fatal_event.set()

    def agent_done(self,qubit):
        with self.guard:
            if self.route_assignments is not None and qubit not in self.finished_agents:
                route=next((qubits for qubits in self.route_assignments.values() if qubit in qubits),None)
                if route is None or next((q for q in route if q not in self.finished_agents),None)!=qubit:
                    raise ValueError('Only the current route head can finish; parked targets remain pending')
            self.finished_agents.add(qubit)
            if self.error is None and any(not c.complete and qubit in c.qubits for c in self.cohorts):
                self.error=RuntimeError('Agent ended during a frozen cohort: '+qubit)
                self.fatal_event.set()

    def _wave_ready(self,pending_qubits,active_qubits):
        with self.guard:
            if self.route_assignments is None:
                return wave_ready(self.targets,pending_qubits,active_qubits,self.finished_agents)
            heads={next((q for q in qubits if q not in self.finished_agents),None)
                   for qubits in self.route_assignments.values()}
            heads.discard(None)
            available=set(pending_qubits)|set(active_qubits)
            if not available<=heads:
                raise ValueError('Pending/active targets must be the current head of each route')
            # A completed route needs no waiter. Parked later targets are never
            # declared finished, and stale finished-only requests cannot spin.
            return bool(heads) and heads<=available

    def snapshot(self):
        result=super().snapshot()
        with self.guard:
            finished_controllers=(len(self.finished_agents) if self.route_assignments is None else
                sum(set(qubits)<=self.finished_agents for qubits in self.route_assignments.values()))
            result.update(fixed_plan_cohorts=len(self.cohorts),
                completed_plan_cohorts=sum(c.complete for c in self.cohorts),
                finished_controller_count=finished_controllers,
                finished_target_count=len(self.finished_agents),
                no_post_reference_splitting=True,failure=deepcopy(self.failure))
            result['scheduler']=deepcopy(self.scheduler)
        return result

    def publish_scheduler(self,phase,**details):
        with self.guard:self.scheduler.update(phase=phase,**details)
        p.save(self.batch/'parallel-hardware-status.json',self.snapshot())

    def _prepare_cohort_dispatch(self,cohort,group):
        """Extension point for verifying an exactly restored saved-prefix cohort."""
        return None

    def _dispatch_cohort(self,cohort,group,pending,active):
        """Commit one frozen frame; fresh executors may override dispatch only."""
        self._prepare_cohort_dispatch(cohort,group)
        for m in group:
            if p.sha256_json(p.read(m.run/'request.json'))!=cohort.plan_sha256[str(m.run/'request.json')]:
                raise RuntimeError('Frozen plan changed; no hardware submission')
        compiled=self.compiler([m.entry for m in group],self.wiring)
        deferred=[replace(m,future=Future()) for m in group]
        with self.guard:self.scheduler.update(phase='acquiring',
            queued_qubits=sorted(cohort.qubits),waiting_for_qubits=[],
            cohort=cohort.identity,cohort_saved_frames=cohort.cursor,
            cohort_expected_frames=len(cohort.offsets))
        self._execute_group(deferred,compiled)
        if any(not m.future.done() for m in deferred):
            raise RuntimeError('Saved frame did not resolve every cohort member')
        results=[m.future.result() for m in deferred]
        with self.guard:cohort.advance()
        receipt=self.batch/'fixed-plan-cohorts.json'
        p.save(receipt,[c.document() for c in self.cohorts])
        _sync_saved_file(receipt)
        for member,result in zip(group,results):
            member.future.set_result(result)
        return group

    def stop_requested(self):
        if self.deadline is not None and p.datetime.now(p.TZ)>=self.deadline and not (self.batch/'STOP_REQUESTED').exists():
            p.save(self.batch/'STOP_REQUESTED',dict(reason='Two-hour campaign reserved save-boundary cutoff',at=p.now()))
        return (self.batch/'STOP_REQUESTED').exists() or (self.root/'STOP_REQUESTED').exists()

    def _family(self,m):
        plan=self.plans[str(m.run)]
        return (m.entry.get('tool'),m.entry.get('stage_id'),m.shots,
            tuple(plan_offsets(plan,self.compiler_profile)),
            tuple(point['role'] for point in plan['points']))

    def _form(self,unassigned):
        first=unassigned[0]
        for member in unassigned:
            key=str(member.run)
            if key not in self.plans:self.plans[key]=p.read(member.run/'request.json')
        family=self._family(first)
        candidates=[];seen=set()
        for member in unassigned:
            if member.entry['qubit'] not in seen and self._family(member)==family:
                candidates.append(member);seen.add(member.entry['qubit'])
        def verify(group):
            plans={m.entry['qubit']:self.plans[str(m.run)] for m in group}
            return verify_plan_group(group,plans,self.compiler,self.wiring,self.compiler_profile,
                check_stop=self.stop_requested)
        candidate_plans={m.entry['qubit']:self.plans[str(m.run)] for m in candidates}
        if screen_plan_group(candidates,candidate_plans,self.wiring,self.compiler_profile):
            group=candidates
        else:
            group=[first]
            for member in candidates[1:]:
                if screen_plan_group(group+[member],candidate_plans,self.wiring,self.compiler_profile):
                    group.append(member)
        while True:
            try:
                offsets=verify(group)
                if self.cohort_preflight is not None:
                    self.cohort_preflight(group,
                        {m.entry['qubit']:self.plans[str(m.run)] for m in group},offsets)
                break
            except (ParallelCompatibilityError,PreSubmissionRefusal) as exc:
                if isinstance(exc,PreSubmissionRefusal):
                    self.known_plan_refusals.append(dict(qubits=[m.entry['qubit'] for m in group],
                        runs=[str(m.run) for m in group],reason=str(exc),at=p.now(),
                        hardware_submitted=False,any_cohort_reference_submitted=False))
                    p.save(self.batch/'known-cohort-preflight-refusals.json',self.known_plan_refusals)
                if len(group)==1:raise
                # All this work is prospective, before any reference/task.
                # Static channel conflicts missed by the RF screen narrow the
                # candidate only here; committed cohorts never split later.
                group=group[:max(1,len(group)//2)]
        for member in group:
            if member.index!=offsets[0]:
                raise ValueError('New cohort requires a new plan at its first original point')
        cohort=PlanCohort(f'cohort-{self.cohort_serial:04d}',group,offsets,
            {str(m.run/'request.json'):p.sha256_json(self.plans[str(m.run)]) for m in group})
        self.cohort_serial+=1
        with self.guard:self.cohorts.append(cohort)
        p.save(self.batch/'fixed-plan-cohorts.json',[c.document() for c in self.cohorts])
        return cohort

    def _serve(self):
        pending=[];round_robin=0
        unassigned_since=None;last_wait_state=None
        executing_cohort=None;intent_before=None;native_before=None
        try:
            with SessionLock(self.root):
                p.save(self.batch/'broker-start-boundary.json',boundary(self.batch))
                self.ready.set()
                while not self.closing.is_set() or pending or not self.requests.empty():
                    if self.fatal_event.is_set():raise self.error or RuntimeError('Cohort executor failed')
                    if self.stop_requested():raise InterruptedError('Campaign stop at saved-frame boundary')
                    while True:
                        try:pending.append(self.requests.get_nowait())
                        except queue.Empty:break
                    active=[c for c in self.cohorts if not c.complete]
                    assigned={run for c in active for run in c.runs}
                    unassigned=[m for m in pending if str(m.run) not in assigned]
                    active_q={q for c in active for q in c.qubits}
                    if unassigned_since is None and unassigned:unassigned_since=time.monotonic()
                    if not unassigned:unassigned_since=None
                    queued={m.entry['qubit'] for m in pending}
                    all_ready=self._wave_ready(queued,active_q) if unassigned else False
                    window=self.new_cohort_wait_seconds
                    if not active and self.idle_cohort_wait_seconds is not None:
                        window=self.idle_cohort_wait_seconds if window is None else min(window,self.idle_cohort_wait_seconds)
                    waited=(window is not None and unassigned_since is not None
                        and time.monotonic()-unassigned_since>=window)
                    if unassigned and (all_ready or waited):
                        # DAC rail safety: cap members per formed cohort so
                        # compiled bias waveforms stay within declared rails
                        # (30-wide ZPA2D clips DAC_LQ 4137; lesson from 1118).
                        capped = unassigned[:self.max_parallel_width] if len(unassigned) > self.max_parallel_width else unassigned
                        self.publish_scheduler('preflighting_cohort',queued_qubits=sorted(queued),waiting_for_qubits=[])
                        try:self._form(capped)
                        except (ValueError,TypeError) as exc:
                            first=unassigned[0];pending.remove(first)
                            if not first.future.done():first.future.set_exception(exc)
                        unassigned_since=None
                        continue  # Form every compatible prospective cohort before dispatching it.
                    wait_state=(tuple(sorted(queued)),tuple(sorted(self.targets-queued-active_q-self.finished_agents)))
                    if unassigned and wait_state!=last_wait_state:
                        self.publish_scheduler('waiting_for_agents',queued_qubits=list(wait_state[0]),
                            waiting_for_qubits=list(wait_state[1]))
                        last_wait_state=wait_state
                    dispatched=False
                    if active:
                        for offset in range(len(active)):
                            cohort=active[(round_robin+offset)%len(active)]
                            group=cohort.take(pending)
                            if group is None:continue
                            executing_cohort=cohort
                            intent_before=self.stats['native_submission_intents']
                            native_before=self.stats['native_tasks']
                            consumed=self._dispatch_cohort(cohort,group,pending,active)
                            executing_cohort=None;intent_before=None;native_before=None
                            pending=[m for m in pending if m not in consumed]
                            round_robin=(round_robin+offset+1)%len(active)
                            dispatched=True
                            break
                    if not dispatched:
                        try:pending.append(self.requests.get(timeout=.05))
                        except queue.Empty:pass
        except BaseException as exc:
            failure_traceback=traceback.format_exc()
            with self.guard:
                # Cleanup callbacks must never replace the first causal error.
                if self.error is None:self.error=exc
                cause=self.error;self.fatal_event.set()
                failure=dict(at=p.now(),error_type=type(cause).__name__,reason=str(cause),
                    traceback=failure_traceback,
                    failed_cohort=executing_cohort.document() if executing_cohort else None,
                    failed_frame_index=(executing_cohort.offsets[executing_cohort.cursor]
                        if executing_cohort and not executing_cohort.complete else None),
                    native_tasks=self.stats['native_tasks'],returned_tasks=self.stats['returned_tasks'],
                    saved_member_points=self.stats['saved_member_points'],
                    transaction=None,native_task_id=None,native_return_saved=False,
                    hardware_submission_started=(native_before is not None
                        and self.stats['native_tasks']>native_before),
                    submitted_without_saved_result=self.stats['native_tasks']-self.stats['returned_tasks'],
                    hardware_resubmitted=False,cohort_split_after_submission=False,
                    automatic_resume_allowed=False)
                self.failure=failure
            try:
                if intent_before is not None and self.stats['native_submission_intents']>intent_before:
                    tx=self.batch/'transactions'/f'{intent_before:06d}'
                    failure['transaction']=str(tx)
                    failure['native_return_saved']=(tx/'native-return.cloudpickle').exists()
                    marker=tx/'inflight.json'
                    if marker.exists():
                        failure['native_task_id']=p.read(marker).get('object_ref')
            except Exception as evidence_error:
                failure['evidence_read_error']=str(evidence_error)
            try:
                # Publish the actual failure/counters before releasing any waiter.
                # Never alter submitted markers or retry an uncertain task.
                for path,document in [
                    (self.batch/'parallel-hardware-failure.json',failure),
                    (self.batch/'parallel-hardware-status.json',self.snapshot())]:
                    p.save(path,document);_sync_saved_file(path)
            except Exception as save_error:
                failure['failure_persistence_error']=str(save_error)
            finally:
                self.ready.set()
                for m in pending:
                    if not m.future.done():m.future.set_exception(cause)
                while True:
                    try:m=self.requests.get_nowait()
                    except queue.Empty:break
                    if not m.future.done():m.future.set_exception(cause)
