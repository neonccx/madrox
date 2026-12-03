"""Opt-in continuation after an exact failed task's owner has ended.

Original submitted markers remain unchanged and cannot be replayed. A fresh
cohort, full SDK admission and the original session budgets govern new work.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
from uuid import uuid4

from . import lab_pipeline as p
from .parallel_acquisition import Pipeline
from .fixed_plan_cohorts import FixedPlanCohortAcquisition
from .batch.run_sq_parallel_aba_probe import shared_bytes, boundary, sha


def task_job_id(object_ref):
    import ray
    return ray.ObjectRef(bytes.fromhex(object_ref)).task_id().job_id().hex()


def resolved_marker(marker, job, locks):
    marker=Path(marker).resolve();raw=shared_bytes(marker);info=json.loads(raw)
    if (not str(info.get('status','')).startswith(('submitted','submission_pending'))
            or job.get('JobID')!=task_job_id(info['object_ref'])
            or job.get('IsDead') is not True or job.get('EndTime',0)<=0
            or locks.get('_run_lock') is not False):
        raise ValueError('Exact task owner must have ended and Hardware Manager must be idle')
    return dict(marker=str(marker),marker_sha256=hashlib.sha256(raw).hexdigest(),
        object_ref=info['object_ref'],ray_job=job,hardware_manager_locks=locks,
        disposition='abandoned_without_IQ; never replay this task or change its marker',
        source_task_resubmitted=False)


def verify_marker(marker, info, record):
    expected=resolved_marker(marker,record['ray_job'],record['hardware_manager_locks'])
    if (str(Path(marker).resolve())!=record['marker']
            or expected['marker_sha256']!=record['marker_sha256']
            or info.get('object_ref')!=record['object_ref']
            or expected['object_ref']!=record['object_ref']):
        raise ValueError('Ended-owner resolution does not match exact unchanged marker')
    return True


class TerminalResumePipeline(Pipeline):
    def require_no_uncertain_tasks(self,directory):
        self.broker.assert_healthy()
        for marker in Path(directory).glob('acquisitions/*/inflight.json'):
            info=json.loads(shared_bytes(marker))
            if not str(info.get('status','')).startswith(('submitted','submission_pending')):continue
            record=self.broker.resolved_markers.get(str(marker.resolve()))
            if record is None:raise ValueError('Unresolved member task; never replay '+str(marker))
            verify_marker(marker,info,record)


def observe_ended_job(object_ref):
    import ray
    from ray._private.state import jobs
    job_id=task_job_id(object_ref)
    found=[v for v in jobs() if v.get('JobID')==job_id]
    if len(found)!=1:raise ValueError('Exact prior job state unavailable')
    locks=ray.get(ray.get_actor('Hardware Manager',namespace='main').get_lock_status.remote(),timeout=10)
    if found[0].get('IsDead') is not True or found[0].get('EndTime',0)<=0 or locks.get('_run_lock') is not False:
        raise ValueError('Prior owner not ended or current Hardware Manager busy')
    return found[0],locks


class TerminalResumeAcquisition(FixedPlanCohortAcquisition):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        receipt=p.read(self.batch/'terminal-failure-resolution.json')
        self.resolved_markers=receipt['markers']
        job,locks=observe_ended_job(receipt['object_ref'])
        if job!=receipt['ray_job']:raise ValueError('Prior owner identity changed')
        for marker,record in self.resolved_markers.items():
            verify_marker(marker,json.loads(shared_bytes(marker)),record)

    def pipeline(self):return TerminalResumePipeline(self)


def verify_resume_readiness(batch):
    batch=Path(batch);ready=p.read(batch/'resume-readiness.json')
    if (ready.get('passed') is not True or ready.get('session_budget_reset') is not False
            or ready.get('source_task_resubmitted') is not False
            or ready.get('new_hardware_requires_whole_cohort_current_SDK') is not True):
        raise ValueError('Terminal-failure resume readiness invalid')
    resolution=p.read(batch/'terminal-failure-resolution.json')
    for marker,record in resolution['markers'].items():
        verify_marker(marker,json.loads(shared_bytes(marker)),record)
    tx=Path(resolution['transaction'])
    verify_marker(tx/'inflight.json',json.loads(shared_bytes(tx/'inflight.json')),resolution['transaction_marker'])
    for path,value in p.read(batch/'session-state-before.json').items():
        if sha(path)!=value:raise ValueError('Saved session changed before continuation')
    for path,value in p.read(batch/'saved-observation-sources.json').items():
        if sha(path)!=value:raise ValueError('Saved observation/analysis changed')


def prepare(source,report):
    """Prepare once; never submit hardware/model work in preparation."""
    from .batch import run_sq33_full_workflow as base
    from .storage import SessionLock
    from .native_program import read_native_state
    from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest
    import common
    import ray.cloudpickle as cloudpickle
    source=Path(source).resolve();report=Path(report).resolve();root=base.ROOT
    intent=report/'continuation-preparation-intent.json'
    with intent.open('x',encoding='utf-8') as stream:
        json.dump(dict(at=p.now(),instruction='修复好了吗，修复好了重新采集',source=str(source),
            same_sessions=True,budget_reset=False,source_task_replay=False),stream,ensure_ascii=False)
    main=p.read(base.MAIN);old=p.read(source/'batch.json');oldjob=p.read(source/'job.json')
    if oldjob['status']!='blocked' or old['broker']['native_tasks']!=312 or old['broker']['returned_tasks']!=311:
        raise ValueError('Source differs from audited blocked boundary')
    prior=main['sq33_full_workflow_campaign']
    if Path(prior['batch']).resolve()!=source or sha(prior['audit'])!=prior['audit_sha256']:
        raise ValueError('Closed audit identity/checksum differs')
    for pid in [oldjob['pid'],53240]:
        result=subprocess.run(['powershell','-NoProfile','-Command',
            f'Get-CimInstance Win32_Process -Filter "ProcessId={int(pid)}" | Select-Object -ExpandProperty CommandLine'],
            capture_output=True,text=True,check=True)
        if result.stdout.strip():raise ValueError('Prior PID exists; inspect reuse before continuation')
    authorization=p.read(source/'authorization.json')
    if base.check_authorization(authorization) is not None:raise ValueError('This intent preserves the uncapped round only')
    if common.system_config.get_ray_init_kwargs().get('address')!='auto':raise ValueError('Existing Ray only')
    common.connect()
    transaction=source/'transactions/000311';info=json.loads(shared_bytes(transaction/'inflight.json'))
    job,locks=observe_ended_job(info['object_ref'])
    records={}
    for entry in old['qubits']:
        session=Path(entry['session'])
        for marker in session.glob('acquisitions/*/inflight.json'):
            value=json.loads(shared_bytes(marker))
            if str(value.get('status','')).startswith(('submitted','submission_pending')):
                if value.get('object_ref')!=info['object_ref']:raise ValueError('Additional unknown task; no continuation')
                records[str(marker.resolve())]=resolved_marker(marker,job,locks)
    if len(records)!=5:raise ValueError('Expected exact five failed participants')
    batch=root/'data'/('batch-N36C10-sq33-full-workflow-resume-'+p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f'))
    with SessionLock(root/'runtime/parallel-agent-worker'),SessionLock(root):
        preparation_boundary=boundary(batch)
        batch.mkdir(exist_ok=False)
        manifest=base.resume_manifest(old,str(batch),str(uuid4()))
        manifest.update(terminal_failure_resume=True,wall_clock_limit_enabled=False,
            submission_cutoff=None,target_wall_seconds=None)
        p.save(batch/'batch.json',manifest)
        p.save(batch/'preparation-boundary.json',preparation_boundary)
        p.save(batch/'terminal-failure-resolution.json',dict(object_ref=info['object_ref'],
            transaction=str(transaction),transaction_marker=resolved_marker(transaction/'inflight.json',job,locks),
            markers=records,ray_job=job,at=p.now(),source_task_resubmitted=False,
            missing_IQ_remains_missing=True,physical_board_health_not_prevalidated=True))
        for name in ['authorization.json','lab_config.json','compiler-profile.json','original-source-files.json']:
            (batch/name).write_bytes((source/name).read_bytes())
        p.save(batch/'continuation-authorization.json',p.read(intent))
        p.save(batch/'source-closed-audit.json',dict(path=prior['audit'],sha256=prior['audit_sha256']))
        before={};saved={};pending=[]
        for entry in manifest['qubits']:
            session=Path(entry['session']);q=entry['qubit'];config=p.read(session/'agent_config.json')
            if config['max_experiments']!=32 or config['max_calls_per_tool']!=12:raise ValueError('Budget changed')
            target=batch/'execution-configs'/(q+'.json');target.parent.mkdir(exist_ok=True)
            target.write_bytes((source/'execution-configs'/(q+'.json')).read_bytes())
            if sha(target)!=sha(session/'agent_config.json'):raise ValueError('Config differs from original session')
            before[str(session/'session.json')]=sha(session/'session.json')
            for item in p.state(session)['attempts']:
                folder=session/item['path'];obs=p.read(folder/'observation.json')
                if not obs.get('acquisition_coverage',{}).get('complete'):raise ValueError('Partial observation needs a separate continuation')
                for name in ['observation.json','analysis.json']:saved[str(folder/name)]=sha(folder/name)
                if item['status']=='pending_review':pending.append(dict(qubit=q,attempt=item['index']))
        p.save(batch/'session-state-before.json',before);p.save(batch/'saved-observation-sources.json',saved)
        ref,system,busy=read_native_state()
        if busy is not False:raise ValueError('Hardware Manager busy')
        snapshot=batch/'current-execution-system.cloudpickle'
        with snapshot.open('xb') as stream:
            stream.write(cloudpickle.dumps(system));stream.flush();os.fsync(stream.fileno())
        p.save(batch/'native-binding.json',dict(execution_ref=ref,
            execution_state_sha256=full_system_parameter_fingerprint(system),hardware_state_sha256=digest(system),
            snapshot=str(snapshot),snapshot_sha256=sha(snapshot),busy=False,freshly_observed_at=p.now(),actual_hardware_calls=0))
        p.save(batch/'resume-readiness.json',dict(passed=True,session_budget_reset=False,
            source_task_resubmitted=False,pending_saved_decisions=pending,source_observations=len(saved)//2,
            new_hardware_requires_whole_cohort_current_SDK=True,hardware_calls=0,model_calls=0))
        pins={}
        for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
            for f in (root/folder).rglob('*.py'):pins[str(f)]=sha(f)
        for f in batch.rglob('*.json'):
            if f.name!='batch.json':pins[str(f)]=sha(f)
        pins.update(saved)
        for entry in manifest['qubits']:
            session=Path(entry['session'])
            for name in ['hardware_snapshot.json','agent_config.json','session_origin.json','session_skill.md','session_skill_manifest.json']:
                pins[str(session/name)]=sha(session/name)
            for f in (session/'session_skills').rglob('*'):
                if f.is_file():pins[str(f)]=sha(f)
        p.save(batch/'source-pins.json',pins)
        verify_resume_readiness(batch)
        p.save(batch/'job.json',dict(status='prepared',batch=str(batch),epoch=manifest['epoch'],
            deadline=None,wall_clock_limit_enabled=False,created_at=p.now(),hardware_calls=0,model_calls=0,
            continuation_same_sessions=True,source_batch=str(source)))
    p.save(report/'prepared-continuation.json',dict(batch=str(batch),epoch=manifest['epoch'],
        pins=len(pins),source_observations=65,pending=pending,hardware_calls=0,model_calls=0))
    print(json.dumps(dict(batch=str(batch),epoch=manifest['epoch'],pins=len(pins),hardware_calls=0,model_calls=0)),flush=True)
