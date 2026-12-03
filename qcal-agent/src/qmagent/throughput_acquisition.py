"""Fresh-campaign dispatch: bounded lookahead and safe late coalescing.

Logical cohorts remain intact. Only explicitly reference-free spectroscopy of
the resonator may share physical frames across cohorts; reference-bearing and
prepared-state plans keep their original measurement context throughout.
"""
from . import lab_pipeline as p
from concurrent.futures import ThreadPoolExecutor
from .fixed_plan_cohorts import FixedPlanCohortAcquisition
from .native_chunks import CompiledFrame, common_registry_chunk, execute_chunk
from .parallel_acquisition import _sync_saved_file
from .reference_requests import make_request
from .native_admission import PreSubmissionRefusal
from qcal_control.parallel_sq import ParallelCompatibilityError


REFERENCE_FREE_TOOLS=frozenset({'sq.s21','sq.s21_zpa2d','sq.s21_power2d'})


def reference_free_plans(plans):
    return bool(plans) and all(plan['tool'] in REFERENCE_FREE_TOOLS
        and all(point['role']=='signal' for point in plan['points']) for plan in plans.values())


class ThroughputAcquisition(FixedPlanCohortAcquisition):
    def __init__(self,*args,chunk_size=16,**kwargs):
        if type(chunk_size) is not int or not 1<=chunk_size<=64:
            raise ValueError('Native chunk size must be an integer in 1..64')
        super().__init__(*args,**kwargs)
        self.chunk_size=chunk_size
        self.prefetched={}
        from .lean_point_store import save_member_once
        self.point_writer=save_member_once
        self.point_io_pool=ThreadPoolExecutor(max_workers=min(len(self.targets),9),thread_name_prefix='qubit-point-io')
        self.stats.update(native_sequences=0,returned_sequences=0,chunk_size_counts={},
                          width_counts_unit='native_sequences',execution_mode='throughput_v2')

    def close(self):
        try:super().close()
        finally:self.point_io_pool.shutdown(wait=True)

    def submit(self,member,wiring):
        with self.guard:
            self.assert_healthy()
            if self.wiring is not None and self.wiring!=wiring:
                raise ValueError('All workers must use one frozen wiring snapshot')
            key=(str(member.run),member.index)
            if key in self.prefetched:
                expected,shots,result=self.prefetched[key]
                if expected!=p.sha256_json(member.entry) or shots!=member.shots:
                    raise ValueError('Prefetched original request identity changed; no replay')
                del self.prefetched[key]
                return result
        return super().submit(member,wiring)

    def _reference_free(self,cohort):
        return reference_free_plans({str(m.run):self.plans[str(m.run)] for m in cohort.members})

    def _check_plans(self,cohorts):
        for cohort in cohorts:
            for member in cohort.members:
                path=member.run/'request.json'
                if p.sha256_json(p.read(path))!=cohort.plan_sha256[str(path)]:
                    raise RuntimeError('Frozen plan changed; no hardware submission')

    def _frame(self,cohorts,step):
        if self.stop_requested():
            raise InterruptedError('STOP before next native chunk')
        members=[]
        for cohort in cohorts:
            index=cohort.offsets[cohort.cursor+step]
            for m in cohort.members:
                member,_=make_request(self.plans[str(m.run)],m.run,index,m.shots,
                                     self.compiler_profile,m.entry.get('stage_id'))
                members.append(member)
        return CompiledFrame(members,self.compiler([m.entry for m in members],self.wiring))

    def _dispatch_cohort(self,cohort,group,pending,active):
        selected=[cohort]; consumed=list(group)
        self._check_plans(selected)
        self._prepare_cohort_dispatch(cohort,group)
        if self._reference_free(cohort):
            for candidate in active:
                if candidate is cohort or not self._reference_free(candidate):continue
                ready=candidate.take(pending)
                if ready is None or len(consumed)+len(ready)>self.max_parallel_width:continue
                if any(m.shots!=group[0].shots for m in ready):continue
                self._check_plans([candidate])
                try:self._frame(selected+[candidate],0)
                except ParallelCompatibilityError:continue
                selected.append(candidate);consumed.extend(ready)
        frames=[]
        for step in range(min(self.chunk_size,min(len(c.offsets)-c.cursor for c in selected))):
            try:frame=self._frame(selected,step)
            except ParallelCompatibilityError:
                if not frames:raise
                break
            if frames and len(common_registry_chunk([frames[0],frame],limit=2))!=2:break
            frames.append(frame)
        with self.guard:
            self.scheduler.update(phase='acquiring',queued_qubits=[m.entry['qubit'] for m in consumed],
                waiting_for_qubits=[],cohort=cohort.identity,cohort_saved_frames=cohort.cursor,
                cohort_expected_frames=len(cohort.offsets),native_chunk_sequences=len(frames),
                coalesced_cohorts=[c.identity for c in selected])
        try:outputs=execute_chunk(self,frames)
        except PreSubmissionRefusal as exc:
            if len(selected)==1:raise
            # This exception is emitted only by offline admission, before
            # remote(). Do not catch native/transport/storage failures here.
            self.known_plan_refusals.append(dict(qubits=[m.entry['qubit'] for m in consumed],
                reason=str(exc),at=p.now(),hardware_submitted=False,coalesced_frame=True))
            p.save(self.batch/'known-cohort-preflight-refusals.json',self.known_plan_refusals)
            return self._dispatch_cohort(cohort,group,pending,[cohort])
        # Verify the complete return contract before committing any cursor.
        expected={(str(m.run),m.index) for frame in frames for m in frame.members}
        if set(outputs)!=expected:raise RuntimeError('Saved chunk output identities differ')
        with self.guard:
            for c in selected:
                for _ in frames:c.advance()
        receipt=self.batch/'fixed-plan-cohorts.json'
        p.save(receipt,[c.document() for c in self.cohorts]);_sync_saved_file(receipt)
        current={(str(m.run),m.index) for m in consumed}
        # The ledger is durable before publishing lookahead data or waking agents.
        with self.guard:
            for frame in frames:
                for m in frame.members:
                    key=(str(m.run),m.index)
                    if key not in current:
                        self.prefetched[key]=(p.sha256_json(m.entry),m.shots,outputs[key])
        for m in consumed:m.future.set_result(outputs[str(m.run),m.index])
        return consumed
