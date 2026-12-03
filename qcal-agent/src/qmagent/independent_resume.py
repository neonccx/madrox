"""Resume the same nine sessions after a fully returned, explicit stop."""
from copy import deepcopy
from pathlib import Path
import os
from uuid import uuid4
from . import lab_pipeline as p
from .storage import SessionLock
from .batch.run_sq_parallel_aba_probe import boundary,sha


def verify_readiness(batch):
    batch=Path(batch);manifest=p.read(batch/'batch.json')
    if not manifest.get('independent_session_resume'):
        from .batch.run_sq33_full_workflow import verify_readiness as original
        return original(batch)
    receipt=p.read(batch/'resume-readiness.json');source=Path(receipt['source_batch'])
    job=p.read(source/'job.json');stats=p.read(source/'parallel-hardware-status.json')
    if (receipt.get('passed') is not True or receipt.get('session_budget_reset') is not False
            or receipt.get('hardware_replayed') is not False or not (source/'STOP_REQUESTED').exists()
            or job['status'] not in {'stopped','stopped_preserve_no_retry'} or not job.get('finished_at')
            or stats['native_tasks']!=stats['returned_tasks']):
        raise ValueError('Prior owner or saved native boundary is unresolved')
    for path,expected in receipt['session_states'].items():
        if sha(path)!=expected:raise ValueError('Session changed after resume preparation')


def prepare(source):
    from .batch import run_sq33_full_workflow as workflow
    from .native_program import read_native_state
    from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest
    import common
    import ray.cloudpickle as cloudpickle
    root=workflow.ROOT;source=Path(source).resolve()
    old=p.read(source/'batch.json');job=p.read(source/'job.json');stats=p.read(source/'parallel-hardware-status.json')
    authorization=p.read(source/'authorization.json');workflow.check_target_authorization(authorization,old)
    if (not (source/'STOP_REQUESTED').exists() or job['status'] not in {'stopped','stopped_preserve_no_retry'}
            or not job.get('finished_at') or stats['native_tasks']!=stats['returned_tasks']):
        raise ValueError('Stop and return all native tasks first')
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=root/'data'/('batch-N36C10-r3-independent-resume-'+stamp)
    with SessionLock(root/'runtime/parallel-agent-worker'),SessionLock(root):
        closed=boundary(batch);batch.mkdir()
        manifest=deepcopy(old)
        for key in ['started_at','finished_at','errors','broker','active_qubits','timing']:manifest.pop(key,None)
        manifest.update(batch=str(batch),status='prepared',previous_batch=str(source),created_at=p.now(),
            epoch=str(uuid4()),independent_session_resume=True,whole_scan_sdk_preflight=False,
            spectroscopy_first_reference_gather_seconds=30.,session_budget_reset=False)
        session_states={};superseded=[]
        for entry in manifest['qubits']:
            session=Path(entry['session']);state=p.state(session)
            before=batch/'session-before'/entry['qubit'];before.mkdir(parents=True)
            (before/'session.json').write_bytes((session/'session.json').read_bytes())
            for item in state['attempts']:
                if item['status']!='pending_review':continue
                observation=p.read(session/item['path']/'observation.json')
                if observation.get('acquisition_coverage',{}).get('complete'):continue
                item['status']='superseded_by_user_request'
                item['supersession_reason']='User requested actual parallel spectroscopy; preserve partial evidence, reacquire a complete attempt with new matched references'
                superseded.append(dict(qubit=entry['qubit'],attempt=item['index'],raw_evidence_unchanged=True))
            p.save(session/'session.json',state);session_states[str(session/'session.json')]=sha(session/'session.json')
            for key in ['pid','phase','reason','error_type','started_at','finished_at','updated_at']:entry.pop(key,None)
            entry['status']='prepared'
        p.save(batch/'batch.json',manifest)
        for name in ['authorization.json','lab_config.json','compiler-profile.json']:
            (batch/name).write_bytes((source/name).read_bytes())
        if common.system_config.get_ray_init_kwargs().get('address')!='auto':raise ValueError('Existing Ray only')
        common.connect();ref,system,busy=read_native_state()
        old_binding=p.read(source/'native-binding.json')
        if (busy is not False or ref!=old_binding['execution_ref']
                or full_system_parameter_fingerprint(system)!=old_binding['execution_state_sha256']
                or digest(system)!=old_binding['hardware_state_sha256']):raise ValueError('Loaded hardware changed')
        snapshot=batch/'current-execution-system.cloudpickle'
        with snapshot.open('xb') as stream:stream.write(cloudpickle.dumps(system));stream.flush();os.fsync(stream.fileno())
        binding=dict(old_binding,snapshot=str(snapshot),snapshot_sha256=sha(snapshot),freshly_observed_at=p.now())
        p.save(batch/'native-binding.json',binding)
        p.save(batch/'resume-readiness.json',dict(passed=True,source_batch=str(source),closed_boundary=closed,
            session_states=session_states,superseded_partial_attempts=superseded,
            completed_stages_preserved=True,session_budget_reset=False,hardware_replayed=False))
        pins={}
        for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
            for path in (root/folder).rglob('*.py'):pins[str(path)]=sha(path)
        for name in ['authorization.json','lab_config.json','compiler-profile.json','native-binding.json','resume-readiness.json']:
            pins[str(batch/name)]=sha(batch/name)
        for entry in manifest['qubits']:
            session=Path(entry['session'])
            for name in ['hardware_snapshot.json','agent_config.json','session_origin.json','session_skill.md','session_skill_manifest.json']:
                pins[str(session/name)]=sha(session/name)
            for path in (session/'session_skills').rglob('*'):
                if path.is_file():pins[str(path)]=sha(path)
        p.save(batch/'source-pins.json',pins)
        p.save(batch/'job.json',dict(status='prepared',batch=str(batch),source_batch=str(source),epoch=manifest['epoch'],
            deadline=None,created_at=p.now(),hardware_calls=0,model_calls=0))
        verify_readiness(batch)
    return batch
