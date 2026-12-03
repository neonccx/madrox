"""Exact saved-prefix continuation with bounded waiting for new model plans."""
from pathlib import Path
from . import lab_pipeline as p
from .fixed_plan_cohorts import FixedPlanCohortAcquisition,PlanCohort,plan_offsets
from .known_prefix_resume import verified_prefix
from .reference_requests import make_request


def restore_cohort(document,profile):
    cursor=document['saved_native_frames'];expected=document['expected_native_frames']
    if (document.get('complete') is not False or type(cursor) is not int
            or not 0<cursor<expected):raise ValueError('An exact incomplete saved cohort is required')
    order=document['member_order']
    if (len(order)!=len(set(order)) or set(order)!=set(document['qubits'])
            or len(document['runs'])!=len(order)):
        raise ValueError('Restored member ordering/coverage differs')
    plans={};by_qubit={};offsets=None
    for value in document['runs']:
        run=Path(value);plan=p.read(run/'request.json');q=plan['qubit']
        if p.sha256_json(plan)!=document['plan_sha256'].get(str(run/'request.json')):
            raise ValueError('Frozen cohort plan changed')
        current=plan_offsets(plan,profile)
        if (current!=list(range(len(plan['points']))) or len(current)!=expected
                or offsets is not None and current!=offsets):
            raise ValueError('Saved-prefix continuation requires identical unpaired frame grids')
        if q in by_qubit:raise ValueError('Duplicate saved target')
        records=verified_prefix(run,plan,document['shots'][q])
        if len(records)!=cursor:raise ValueError('Raw prefix differs from saved cohort cursor')
        plans[str(run)]=plan;by_qubit[q]=(run,plan);offsets=current
    if set(by_qubit)!=set(order):raise ValueError('Saved plans differ from cohort targets')
    members=[]
    for q in order:
        run,plan=by_qubit[q]
        member,count=make_request(plan,run,0,document['shots'][q],profile,'bias_map')
        if count!=1:raise ValueError('Atomic references require a different continuation')
        members.append(member)
    return PlanCohort(document['identity'],members,offsets,document['plan_sha256'],cursor=cursor),plans


def verify_readiness(batch):
    from .batch.run_sq_parallel_aba_probe import sha
    batch=Path(batch);ready=p.read(batch/'resume-readiness.json')
    if (ready.get('passed') is not True or ready.get('session_budget_reset') is not False
            or ready.get('hardware_replayed') is not False
            or ready.get('all_source_tasks_returned') is not True):
        raise ValueError('Saved-prefix readiness is invalid')
    source=Path(ready['source_batch']);job=p.read(source/'job.json')
    if job.get('status')!='stopped_preserve_no_retry' or not job.get('finished_at'):
        raise ValueError('Prior owner has not closed')
    for path,expected in p.read(batch/'session-state-before.json').items():
        if sha(path)!=expected:raise ValueError('Session changed before continuation')
    for path,expected in p.read(batch/'saved-observation-sources.json').items():
        if sha(path)!=expected:raise ValueError('Historical observation changed')
    restore_cohort(p.read(batch/'frozen-cohort-resume.json'),p.read(batch/'compiler-profile.json'))


class SavedPrefixAcquisition(FixedPlanCohortAcquisition):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        profile=p.read(self.batch/'compiler-profile.json')
        document=p.read(self.batch/'frozen-cohort-resume.json')
        cohort,plans=restore_cohort(document,profile)
        self.cohorts=[cohort];self.plans=plans;self.cohort_serial=2
        self.restored_identity=cohort.identity;self.restored_preflight_done=False
        self.restored_runs=set(plans)

    def submit(self,member,wiring):
        if str(member.run) in self.restored_runs:
            plan=self.plans[str(member.run)]
            if p.sha256_json(member.entry['point'])!=p.sha256_json(plan['points'][member.index]):
                raise ValueError('Continuation point differs from the frozen plan')
            expected,count=make_request(plan,member.run,member.index,member.shots,self.compiler_profile,'bias_map')
            if count!=1:raise ValueError('Restored point unexpectedly became atomic')
            member.entry=expected.entry
        return super().submit(member,wiring)

    def _prepare_cohort_dispatch(self,cohort,group):
        if cohort.identity!=self.restored_identity or self.restored_preflight_done:return
        self.publish_scheduler('preflighting_cohort',queued_qubits=sorted(cohort.qubits),waiting_for_qubits=[])
        if self.cohort_preflight is None:raise ValueError('Restored cohort requires full current SDK preflight')
        self.cohort_preflight(group,{m.entry['qubit']:self.plans[str(m.run)] for m in group},cohort.offsets[cohort.cursor:])
        self.restored_preflight_done=True
        p.save(self.batch/'restored-cohort-preflight.json',dict(passed=True,
            first_missing_frame=cohort.offsets[cohort.cursor],qubits=sorted(cohort.qubits),
            hardware_replayed=False,participants_preserved=True))
