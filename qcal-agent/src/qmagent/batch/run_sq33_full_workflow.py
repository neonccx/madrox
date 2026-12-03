"""Once-only complete SQ33 campaign with whole-plan cohorts and explicit timing policy."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from uuid import uuid4

from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock
from qmagent.batch.run_sq_parallel_aba_probe import boundary,sha

ROOT=Path('D:/bishe')
SOURCE=ROOT/'data/batch-N36C10-sq33-readout-context-20261107T192956660985'
MAIN=ROOT/'runtime/sq33-agents-cz10-20261107/request.json'


def execution_policy(manifest):
    mode=manifest.get('execution_mode','fixed_plan_v1')
    chunk_size=manifest.get('native_chunk_size',16)
    if mode not in {'fixed_plan_v1','throughput_v2'}:
        raise ValueError('Unknown SQ execution mode')
    if type(chunk_size) is not int or not 1<=chunk_size<=64:
        raise ValueError('Native chunk size must be an integer in 1..64')
    if mode=='throughput_v2' and any(manifest.get(key) for key in
            ('saved_prefix_resume','terminal_failure_resume','continuation_same_sessions')):
        raise ValueError('Throughput mode requires fresh sessions; historical continuations retain their executor')
    return mode,chunk_size


def controller_layout(manifest):
    """Bind controller identity and cohort readiness to the same ownership map."""
    routes=manifest['routes']
    entries=manifest['qubits']
    targets=[entry['qubit'] for entry in entries]
    flat=[q for values in routes.values() for q in values]
    if (len(targets)!=len(set(targets)) or len(flat)!=len(set(flat))
            or set(flat)!=set(targets) or manifest.get('target_count')!=len(targets)
            or any(entry['qubit'] not in routes.get(entry['route'],[]) for entry in entries)):
        raise ValueError('Controller route ownership must cover every target exactly once')
    unit=manifest.get('worker_unit','route')
    if unit not in {'route','qubit'}:raise ValueError('Unknown worker_unit')
    assignments=routes if unit=='route' else {q:[q] for q in targets}
    if (manifest.get('worker_count')!=len(assignments)
            or manifest.get('agent_assignments',assignments)!=assignments):
        raise ValueError('Controller count/assignments differ from worker ownership')
    width=manifest.get('max_parallel_width',len(assignments))
    if type(width) is not int or not 1<=width<=len(assignments):
        raise ValueError('Native width exceeds independent controller count')
    return dict(independent_agents=len(assignments),max_parallel_width=width,
        route_assignments=deepcopy(routes) if unit=='route' else None)


def request_timeout(configured,remaining_seconds):
    if remaining_seconds is None:return configured
    remaining=remaining_seconds-60
    if remaining<=0:raise InterruptedError('Reserve final60s for saving and export')
    return min(configured,remaining)


def resume_manifest(old,batch,epoch):
    result=deepcopy(old)
    result.update(batch=str(batch),epoch=epoch,status='prepared',created_at=p.now(),
        previous_owner_status=old['status'],previous_batch=old.get('batch'),
        continuation_same_sessions=True,hardware_submission_intents=0,
        hardware_acquisition_submitted=False,active_qubits=[])
    for key in ['broker','errors','started_at','finished_at','timing']:result.pop(key,None)
    for entry in result['qubits']:
        for key in ['reason','error_type','started_at','finished_at']:entry.pop(key,None)
        entry['status']='prepared'
    return result


def verify_readiness(batch):
    manifest=p.read(batch/'batch.json')
    if manifest.get('saved_prefix_resume'):
        from qmagent.bounded_cohort_resume import verify_readiness as verify_prefix
        return verify_prefix(batch)
    if manifest.get('terminal_failure_resume'):
        from qmagent.terminal_failure_resume import verify_resume_readiness
        return verify_resume_readiness(batch)
    if manifest.get('continuation_same_sessions'):
        receipt=p.read(batch/'resume-readiness.json')
        if (receipt.get('passed') is not True or receipt.get('pending_saved_decisions')!=33
                or receipt.get('no_hardware_plan_preapproved') is not True
                or receipt.get('session_budget_reset') is not False):
            raise ValueError('Saved-stage continuation readiness invalid')
        for f,value in p.read(batch/'saved-observation-sources.json').items():
            if sha(f)!=value:raise ValueError('Saved observation/analysis changed')
    elif not p.read(batch/'first-plan-preflight/verification.json')['passed']:
        raise ValueError('Initial full SDK preflight missing')


def prepare_resume(source):
    from qmagent.local_lab import LocalLabAgent
    from qmagent.native_program import read_native_state
    from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest
    from qmagent.settings import load_settings
    from qmagent.credentials import resolve_api_key
    import ray.cloudpickle as cloudpickle
    source=Path(source).resolve()
    audit_path=ROOT/'reports/sq33-multiplex-software-20261107/full33-20261108T015230/saved-boundary-closed-audit.json'
    audit=p.read(audit_path)
    if (Path(audit['batch']).resolve()!=source or audit['scope_unknown']!=0
            or audit['stop_was_controlled_full_plan_boundary'] is not True
            or audit['root_guards_absent'] is not True):raise ValueError('Closed source boundary invalid')
    authorization=p.read(source/'authorization.json');deadline=check_authorization(authorization)
    if p.datetime.now(p.TZ)>=deadline-p.timedelta(seconds=180):raise InterruptedError('Original deadline passed')
    old=p.read(source/'batch.json');oldjob=p.read(source/'job.json')
    if oldjob['status']!='stopped_preserve_no_retry':raise ValueError('Source owner not stopped')
    for pid in audit['worker_and_launcher_absent']:
        result=subprocess.run(['powershell','-NoProfile','-Command',
            f'Get-CimInstance Win32_Process -Filter "ProcessId={int(pid)}" | Select-Object -ExpandProperty CommandLine'],
            capture_output=True,text=True,check=True)
        if result.stdout.strip():raise ValueError('Source PID now exists; inspect exact identity before continuation')
    settings=load_settings(ROOT/'qcal-agent/.qcal-home')
    if settings.policy!='api' or settings.model!='gpt-6.1-sol' or not resolve_api_key(settings,ROOT/'qcal-agent/.qcal-home'):
        raise ValueError('Required actual model configuration unavailable')
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=ROOT/'data'/('batch-N36C10-sq33-full-workflow-resume-'+stamp)
    with SessionLock(ROOT/'runtime/parallel-agent-worker'),SessionLock(ROOT):
        # The closed source intentionally retains STOP_REQUESTED. Check the new
        # destination plus global guards; never remove or override the old stop.
        preparation_boundary=boundary(batch)
        batch.mkdir();manifest=resume_manifest(old,batch,str(uuid4()))
        p.save(batch/'batch.json',manifest)
        p.save(batch/'preparation-boundary.json',preparation_boundary)
        for name in ['authorization.json','lab_config.json','compiler-profile.json','original-source-files.json']:
            (batch/name).write_bytes((source/name).read_bytes())
        p.save(batch/'source-closed-audit.json',dict(path=str(audit_path),sha256=sha(audit_path)))
        saved={};before={};pending=[]
        lab=p.read(batch/'lab_config.json')
        for entry in manifest['qubits']:
            q=entry['qubit'];session=Path(entry['session']);config=p.read(session/'agent_config.json')
            assert config['max_experiments']==32 and config['max_calls_per_tool']==12
            target=batch/'execution-configs'/(q+'.json');target.parent.mkdir(exist_ok=True)
            target.write_bytes((source/'execution-configs'/(q+'.json')).read_bytes())
            assert sha(target)==sha(session/'agent_config.json')
            agent=LocalLabAgent(ROOT,pipeline=p,session_directory=session,agent_config=config,lab_config=lab|dict(qubit_id=q))
            _,state,item,attempt,obs,analysis=agent.pending()
            if not obs.get('acquisition_coverage',{}).get('complete'):raise ValueError('Saved observation incomplete')
            expected=next(e for e in audit['pending_saved_decisions'] if e['qubit']==q)
            if p.sha256_json(obs)!=expected['observation_canonical_sha256']:raise ValueError('Saved decision identity differs')
            pending.append(dict(qubit=q,attempt=item['index'],stage=item.get('stage_id'),observation_sha256=p.sha256_json(obs)))
            before[str(session/'session.json')]=sha(session/'session.json')
            for path in attempt.iterdir():
                if path.is_file():
                    archive=batch/'saved-decision-before'/q/path.name;archive.parent.mkdir(parents=True,exist_ok=True)
                    archive.write_bytes(path.read_bytes())
            for name in ['observation.json','analysis.json']:saved[str(attempt/name)]=sha(attempt/name)
        p.save(batch/'session-state-before.json',before);p.save(batch/'saved-observation-sources.json',saved)
        import common
        if common.system_config.get_ray_init_kwargs().get('address')!='auto':raise RuntimeError('Existing Ray only')
        common.connect();ref,system,busy=read_native_state()
        if busy is not False:raise RuntimeError('Hardware Manager busy')
        snapshot=batch/'current-execution-system.cloudpickle'
        with snapshot.open('xb') as f:f.write(cloudpickle.dumps(system));f.flush();os.fsync(f.fileno())
        binding=dict(execution_ref=ref,execution_state_sha256=full_system_parameter_fingerprint(system),
            hardware_state_sha256=digest(system),snapshot=str(snapshot),snapshot_sha256=sha(snapshot),
            busy=busy,freshly_observed_at=p.now(),actual_hardware_calls=0)
        p.save(batch/'native-binding.json',binding)
        p.save(batch/'resume-readiness.json',dict(passed=True,pending_saved_decisions=len(pending),pending=pending,
            no_hardware_plan_preapproved=True,session_budget_reset=False,hardware_calls=0,model_calls=0,
            future_acquisitions_require_whole_cohort_sdk_preflight=True,deadline=authorization['deadline']))
        pins={}
        for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
            for f in (ROOT/folder).rglob('*.py'):pins[str(f)]=sha(f)
        for f in (batch/'execution-configs').glob('*.json'):pins[str(f)]=sha(f)
        for name in ['authorization.json','lab_config.json','compiler-profile.json','native-binding.json',
                'original-source-files.json','source-closed-audit.json','saved-observation-sources.json','resume-readiness.json']:
            pins[str(batch/name)]=sha(batch/name)
        pins.update(saved)
        for e in manifest['qubits']:
            session=Path(e['session'])
            for name in ['hardware_snapshot.json','agent_config.json','session_origin.json','session_skill.md','session_skill_manifest.json']:
                pins[str(session/name)]=sha(session/name)
            for f in (session/'session_skills').rglob('*'):
                if f.is_file():pins[str(f)]=sha(f)
        p.save(batch/'source-pins.json',pins)
        assert all(sha(f)==value for f,value in before.items())
        p.save(batch/'job.json',dict(status='prepared',batch=str(batch),epoch=manifest['epoch'],
            deadline=authorization['deadline'],created_at=p.now(),hardware_calls=0,model_calls=0,
            continuation_same_sessions=True,source_batch=str(source)))
    print(json.dumps(dict(batch=str(batch),status='prepared',pending_saved_decisions=33,hardware_calls=0,model_calls=0)),flush=True)


def check_authorization(value):
    if isinstance(value,dict) and value.get('scope')=='fresh_r3_parallel9':
        targets=value.get('target_qubits')
        expected={'q3_11','q5_9','q5_11','q7_7','q7_9','q7_11','q9_9','q9_11','q11_11'}
        if (value.get('explicit_user_confirmation') is not True
                or value.get('user_instruction')!='现在我们继续探究并行校准，你用本地9个agent同时校准r3这9个比特'
                or not isinstance(targets,list) or len(targets)!=9 or set(targets)!=expected
                or value.get('target_count')!=9 or value.get('worker_count')!=9
                or value.get('wall_clock_limit_enabled') is not False
                or value.get('maximum_seconds') is not None or value.get('deadline') is not None
                or value.get('cz_enabled') is not False or value.get('old_q99_budget37_approved') is not False):
            raise ValueError('R3 scope requires exactly nine authorized qubits and local workers')
        return None
    if isinstance(value,dict) and value.get('scope')=='fresh_single_timing':
        if (value.get('explicit_user_confirmation') is not True
                or value.get('user_instruction')!='先校准一个单比特1-3看看每一步的速度'
                or value.get('target_qubits')!=['q1_3'] or value.get('target_count')!=1
                or value.get('worker_count')!=1 or value.get('wall_clock_limit_enabled') is not False
                or value.get('maximum_seconds') is not None or value.get('deadline') is not None
                or value.get('cz_enabled') is not False or value.get('old_q99_budget37_approved') is not False):
            raise ValueError('Single-qubit timing scope must contain q1_3 only')
        return None
    if isinstance(value,dict) and value.get('scope')=='fresh32_full12':
        from qmagent.parallel_campaign import SELECTED_QUBITS
        targets=value.get('target_qubits')
        if (value.get('explicit_user_confirmation') is not True
                or value.get('user_instruction')!='那先跳过这个比特用32个本地agent校准32个比特'
                or value.get('excluded_qubits')!=['q5_7']
                or not isinstance(targets,list) or len(targets)!=32
                or set(targets)!=SELECTED_QUBITS-{'q5_7'}
                or value.get('target_count')!=32 or value.get('worker_count')!=32
                or value.get('wall_clock_limit_enabled') is not False
                or value.get('maximum_seconds') is not None or value.get('deadline') is not None
                or value.get('cz_enabled') is not False
                or value.get('old_q99_budget37_approved') is not False):
            raise ValueError('Explicit32 scope must exclude q5_7 and preserve existing bounds')
        return None
    if (isinstance(value,dict) and value.get('scope')=='fresh33_full12'
            and value.get('wall_clock_limit_enabled') is False
            and value.get('maximum_seconds') is None and value.get('deadline') is None
            and value.get('explicit_user_confirmation') is True
            and value.get('user_instruction')=='重新做本地33agent校准33比特，先别管时间上限'
            and bool(value.get('authorization_message_id'))
            and value.get('cz_enabled') is False and value.get('old_q99_budget37_approved') is False):
        return None
    requested_full_run=(isinstance(value,dict)
        and value.get('full_workflow_execution_authorized') is True
        and value.get('user_instruction')=='我的意思是做一下33个agent同时对33个比特做全流程校准'
        and bool(value.get('authorization_message_id')))
    if (not isinstance(value,dict) or value.get('scope')!='fresh33_full12'
            or not (value.get('explicit_user_confirmation') is True or requested_full_run)
            or value.get('maximum_seconds')!=7200 or value.get('cz_enabled') is not False
            or value.get('old_q99_budget37_approved') is not False):
        raise ValueError('A human full33 execution instruction is required; heartbeat/silence is not authorization')
    start=p.datetime.fromisoformat(value['received_at'])
    deadline=p.datetime.fromisoformat(value['deadline'])
    if (deadline-start).total_seconds()!=7200:
        raise ValueError('Two-hour cap must not be reset or extended')
    return deadline


def check_target_authorization(authorization,manifest):
    """Bind the current explicit target scope to the actual local workers."""
    check_authorization(authorization)
    if authorization['scope'] in {'fresh32_full12','fresh_single_timing','fresh_r3_parallel9'}:
        targets=[e['qubit'] for e in manifest['qubits']]
        if (len(targets)!=authorization['target_count'] or set(targets)!=set(authorization['target_qubits'])
                or manifest.get('worker_unit')!='qubit' or manifest.get('worker_count')!=authorization['worker_count']):
            raise ValueError('Actual workers differ from authorized target scope')


def fresh_config(config,seed):
    """Preserve RF/bias/amplitude/budgets; move only default spectral center inward."""
    result=deepcopy(config)
    assert result['max_experiments']==32 and result['max_calls_per_tool']==12
    lo,hi=result['parameter_limits']['drive_frequency_hz'];center=seed['f10']*1e9
    if not lo<center<hi:
        raise ValueError('Saved drive seed is not strictly inside existing RF limits')
    scan=result['default_scans']['sq.spectroscopy']
    span=min(scan['frequency_span_hz'],2*min(center-lo,hi-center))
    if span<5e6:
        raise ValueError('Saved drive seed leaves no supported initial spectral window')
    scan.update(frequency_center_hz=center,frequency_span_hz=span)
    result['target_configuration_note']='Explicit new full calibration; saved values are unverified seeds; original limits and32/12 retained'
    return result


def prepare(authorization=None,*,execution_mode='throughput_v2',chunk_size=16):
    from qmagent.local_lab import LocalLabAgent
    from qmagent.parallel_campaign import prepare_sessions
    from qmagent.settings import load_settings
    from qmagent.credentials import resolve_api_key
    from qmagent.native_program import read_native_state
    from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest
    from qcal_control.stable_readout import stable_readout_compiler
    from qcal_control.parallel_sq import compile_parallel_points
    from qmagent.reference_requests import make_request
    from qmagent.native_sdk_client import PersistentSDK
    from qmagent.native_sdk_preflight import write_input
    execution_policy(dict(execution_mode=execution_mode,native_chunk_size=chunk_size))
    if authorization is None:
        main=p.read(MAIN);authorization=main.get('sq33_full_workflow_authorization')
    deadline=check_authorization(authorization)
    selected_qubits=authorization.get('target_qubits') if authorization['scope'] in {'fresh32_full12','fresh_single_timing','fresh_r3_parallel9'} else None
    count=len(selected_qubits) if selected_qubits is not None else 33
    if deadline is not None and p.datetime.now(p.TZ)>=deadline-p.timedelta(seconds=180):
        raise InterruptedError('Insufficient time remains under original campaign deadline')
    settings=load_settings(ROOT/'qcal-agent/.qcal-home')
    if settings.policy!='api' or settings.model!='gpt-6.1-sol':
        raise ValueError('Expected real gpt-6.1-sol API configuration')
    if not resolve_api_key(settings,ROOT/'qcal-agent/.qcal-home'):
        raise ValueError('Configured model credential unavailable; no hardware submission')
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=ROOT/'data'/(f'batch-N36C10-sq{count}-full-workflow-'+stamp)
    source=Path(authorization.get('seed_source_batch',str(SOURCE))).resolve()
    if source.parent!=ROOT/'data':raise ValueError('Seed source must be a saved local campaign')
    old=p.read(source/'batch.json');lab=p.read(source/'lab_config.json')
    snapshots={};configs={};origins={};originals={}
    with SessionLock(ROOT/'runtime/parallel-agent-worker'),SessionLock(ROOT):
        # Existing full sessions are read-only seed sources; no state or budget is reset there.
        for e in old['qubits']:
            q=e['qubit'];session=Path(e['session']);config=p.read(source/'execution-configs'/(q+'.json'))
            previous=LocalLabAgent(ROOT,pipeline=p,session_directory=session,
                agent_config=config,lab_config=lab|dict(qubit_id=q))
            snapshot=previous.seed_snapshot(session)
            seed=next(d for d in snapshot['registry_snapshot'] if d['__name__']==q)
            snapshots[q]=snapshot;configs[q]=fresh_config(config,seed)
            checks={str(session/name):sha(session/name) for name in ['session.json','hardware_snapshot.json','agent_config.json']}
            originals.update(checks)
            origins[q]=dict(model=settings.model,seed_source='explicit_previous_saved_full_workflow',
                source_session=str(session),source_checksums=checks,
                initial_values_are_unmeasured=True,inherited_acceptance=False,
                authorization=authorization['user_instruction'])
        manifest=prepare_sessions(ROOT,batch,stamp,snapshots,configs,origins,selected_qubits=selected_qubits)
        check_target_authorization(authorization,manifest)
        manifest.update(model=settings.model,epoch=str(uuid4()),goal_started_at=authorization['received_at'],
            deadline=authorization['deadline'],submission_cutoff=(deadline-p.timedelta(seconds=180)).isoformat() if deadline else None,
            target_wall_seconds=authorization['maximum_seconds'],scope=f'Fresh{count} full12-stage calibration, fixed cohort per complete plan',
            wall_clock_limit_enabled=deadline is not None,
            original_goal_clock_preserved=True,previous_batch=str(source),cz_enabled=False,
            max_experiments_per_qubit=32,max_calls_per_tool=12)
        manifest.update(execution_mode=execution_mode,native_chunk_size=chunk_size,
            new_cohort_wait_seconds=5. if execution_mode=='throughput_v2' else None)
        if execution_mode=='throughput_v2':
            manifest.update(point_storage='parallel_uncompressed_once_v1',point_io_workers=min(count,9),
                model_concurrency=min(count,9),metadata_json='compact')
        p.save(batch/'batch.json',manifest)
        p.save(batch/'authorization.json',authorization)
        p.save(batch/'lab_config.json',lab)
        p.save(batch/'original-source-files.json',originals)
        p.save(batch/'preparation-boundary.json',boundary(batch))
        p.save(batch/'job.json',dict(status='preparing',batch=str(batch),epoch=manifest['epoch'],
            deadline=authorization['deadline'],created_at=p.now(),hardware_calls=0,model_calls=0))
        plans={}
        for e in manifest['qubits']:
            q=e['qubit'];config=configs[q]
            p.save(batch/'execution-configs'/(q+'.json'),config)
            agent=LocalLabAgent(ROOT,pipeline=p,session_directory=Path(e['session']),
                agent_config=config,lab_config=lab|dict(qubit_id=q))
            plans[q]=agent.prepare('sq.s21')
            assert len(plans[q]['points'])==101
            p.save(batch/'verified-first-plans'/(q+'.json'),plans[q])
        profile=p.read(source/'compiler-profile.json')
        p.save(batch/'compiler-profile.json',profile)
        import common
        import ray.cloudpickle as cloudpickle
        if common.system_config.get_ray_init_kwargs().get('address')!='auto':
            raise RuntimeError('Existing Ray only')
        common.connect()
        ref,system,busy=read_native_state()
        if busy is not False:raise RuntimeError('Hardware Manager busy')
        snapshot=batch/'current-execution-system.cloudpickle'
        with snapshot.open('xb') as f:
            f.write(cloudpickle.dumps(system));f.flush();os.fsync(f.fileno())
        binding=dict(execution_ref=ref,execution_state_sha256=full_system_parameter_fingerprint(system),
            hardware_state_sha256=digest(system),snapshot=str(snapshot),snapshot_sha256=sha(snapshot),
            busy=busy,freshly_observed_at=p.now(),actual_hardware_calls=0)
        p.save(batch/'native-binding.json',binding)
        pins={}
        for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
            for f in (ROOT/folder).rglob('*.py'):pins[str(f)]=sha(f)
        for folder in ['execution-configs','verified-first-plans']:
            for f in (batch/folder).rglob('*.json'):pins[str(f)]=sha(f)
        for name in ['authorization.json','lab_config.json','compiler-profile.json','native-binding.json','original-source-files.json']:
            pins[str(batch/name)]=sha(batch/name)
        for e in manifest['qubits']:
            session=Path(e['session'])
            for name in ['hardware_snapshot.json','agent_config.json','session_origin.json','session_skill.md','session_skill_manifest.json']:
                pins[str(session/name)]=sha(session/name)
            for f in (session/'session_skills').rglob('*'):
                if f.is_file():pins[str(f)]=sha(f)
        p.save(batch/'source-pins.json',pins)
        compiler=stable_readout_compiler(compile_parallel_points,set(plans),
            readout_los=profile['readout_los'],max_if_ghz=.4)
        p.save(batch/'sdk-worker-config-preflight.json',dict(source_pins=pins,
            producer=str(ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
            input_roots=[str(batch/'first-plan-preflight')],output_root=str(batch/'first-plan-preflight'),snapshot=str(snapshot)))
        checks=[]
        with PersistentSDK(batch/'sdk-worker-config-preflight.json',log=batch/'sdk-preflight.log') as sdk:
            for index in [0,50,100]:
                group=[make_request(plans[e['qubit']],batch/'verified-first-plans',index,
                    configs[e['qubit']]['shots'],profile,'readout_search')[0] for e in manifest['qubits']]
                compiled=compiler([m.entry for m in group],plans[group[0].entry['qubit']]['wiring'])
                folder=batch/'first-plan-preflight'/f'{index:03d}';folder.mkdir(parents=True)
                bundle=folder/'input.cloudpickle';output=folder/'proof.json'
                write_input(bundle,compiled,sample_period_ns=1.,shots=1000,source_pins=pins,
                    fingerprint_module=ROOT/'qcal-agent/src/qmagent/native_program.py')
                sdk.build(bundle,output);proof=p.read(output)
                assert proof['numeric_range_passed'] and not proof['issues'] and not proof['sdk_clipping_detected']
                assert proof['actual_hardware_calls']==0 and proof['live_service_mutations']==0
                assert set(proof['measured_adc_targets'])==set(plans)
                checks.append(dict(index=index,width=count,proof=str(output),sha256=sha(output)))
        p.save(batch/'first-plan-preflight/verification.json',dict(passed=True,checks=checks,
            source_bound=True,hardware_calls=0,model_calls=0))
        job=p.read(batch/'job.json');job.update(status='prepared',prepared_at=p.now());p.save(batch/'job.json',job)
    print(json.dumps(dict(batch=str(batch),status='prepared',hardware_calls=0,model_calls=0)),flush=True)
    return batch


def execute(batch):
    from qmagent.batch.run_parallel_chip_batch import run
    from qmagent.local_lab import LocalLabAgent
    from qmagent.fixed_plan_cohorts import FixedPlanCohortAcquisition
    from qmagent.native_sdk_client import PersistentSDK
    from qmagent.native_admission import NativeSDKAdmission,PreSubmissionRefusal
    from qmagent.native_sdk_preflight import write_input
    from qmagent.reference_requests import make_request
    from qmagent.settings import load_settings
    from qmagent.api_policy import ApiPolicy
    from qcal_control.stable_readout import stable_readout_compiler
    from qcal_control.parallel_sq import compile_parallel_points
    batch=Path(batch).resolve();assert batch.parent==ROOT/'data'
    assert batch.name.startswith(('batch-N36C10-sq33-full-workflow-','batch-N36C10-sq32-full-workflow-','batch-N36C10-sq1-full-workflow-','batch-N36C10-sq9-full-workflow-'))
    job=p.read(batch/'job.json');assert job['status']=='dispatched'
    authorization=p.read(batch/'authorization.json');deadline=check_authorization(authorization)
    cutoff=deadline-p.timedelta(seconds=180) if deadline else None
    if cutoff is not None and p.datetime.now(p.TZ)>=cutoff:raise InterruptedError('Original deadline passed; no launch')
    verify_readiness(batch)
    p.save(batch/'execution-intent.json',dict(pid=os.getpid(),parent_pid=os.getppid(),epoch=job['epoch'],at=p.now()))
    import common
    if common.system_config.get_ray_init_kwargs().get('address')!='auto':raise RuntimeError('Existing Ray only')
    common.connect()
    pins=p.read(batch/'source-pins.json');binding=p.read(batch/'native-binding.json');profile=p.read(batch/'compiler-profile.json')
    manifest=p.read(batch/'batch.json');targets={e['qubit'] for e in manifest['qubits']}
    execution_mode,chunk_size=execution_policy(manifest)
    check_target_authorization(authorization,manifest)
    layout=controller_layout(manifest)
    p.save(batch/'sdk-worker-config-execute.json',dict(source_pins=pins,
        producer=str(ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
        input_roots=[str(batch/'transactions'),str(batch/'cohort-preflight')],
        output_root=str(batch),snapshot=binding['snapshot']))
    model_concurrency=min(layout['independent_agents'],9)
    slots=threading.BoundedSemaphore(model_concurrency)
    def check_stop():
        if cutoff is not None and p.datetime.now(p.TZ)>=cutoff and not (batch/'STOP_REQUESTED').exists():
            p.save(batch/'STOP_REQUESTED',dict(at=p.now(),reason='Two-hour limit; reserve180s for saves and export'))
        if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
            raise InterruptedError('Stop before next model or measurement')
    class BoundedPolicy(ApiPolicy):
        def __init__(self,settings,**kwargs):
            super().__init__(settings,**kwargs)
            self.configured_request_timeout=settings.request_timeout
        def _complete(self,payload):
            while not slots.acquire(timeout=.1):check_stop()
            try:
                check_stop()
                import httpx
                remaining=(deadline-p.datetime.now(p.TZ)).total_seconds() if deadline else None
                timeout=request_timeout(self.configured_request_timeout,remaining)
                self.client.timeout=httpx.Timeout(timeout,connect=min(15.,timeout))
                result=super()._complete(payload)
                if self.last_generation.get('returned_model')!='gpt-6.1-sol':
                    raise RuntimeError('Actual API model identity differs; preserve saved data')
                return result
            finally:slots.release()
    compiler=stable_readout_compiler(compile_parallel_points,targets,
        readout_los=profile['readout_los'],max_if_ghz=.4)
    job.update(status='running',pid=os.getpid(),parent_pid=os.getppid(),started_at=p.now());p.save(batch/'job.json',job)
    p.save(ROOT/'runtime/current_batch.json',dict(batch=str(batch),epoch=manifest['epoch'],
        source=f'fresh{len(targets)}-full12-stage-fixed-plan-cohorts',created_at=p.now()))
    main=p.read(MAIN);main.update(status=f'sq{len(targets)}_full12_fixed_cohorts_running_cz_paused',
        sq_optimization_batch=str(batch),sq_optimization_job=str(batch/'job.json'),sq_optimization_actual_worker_pid=os.getpid())
    main[f'sq{len(targets)}_full_workflow_campaign']=dict(batch=str(batch),job=str(batch/'job.json'),
        started_at=job['started_at'],deadline=authorization['deadline'],scope=authorization['scope'],
        independent_agents=layout['independent_agents'],model_concurrency=model_concurrency,status='running',cz_enabled=False,
        old_budget37_proposal_not_applied=True)
    p.save(MAIN,main)
    try:
        with PersistentSDK(batch/'sdk-worker-config-execute.json',log=batch/'sdk-execute.log') as sdk:
            admission=NativeSDKAdmission(batch,binding,pins,sdk,
                cache_proofs=execution_mode=='throughput_v2');admission.observe()
            holder={}
            acquisition_type=FixedPlanCohortAcquisition
            if execution_mode=='throughput_v2':
                from qmagent.throughput_acquisition import ThroughputAcquisition
                acquisition_type=ThroughputAcquisition
            if manifest.get('saved_prefix_resume'):
                from qmagent.bounded_cohort_resume import SavedPrefixAcquisition
                acquisition_type=SavedPrefixAcquisition
            if manifest.get('terminal_failure_resume'):
                from qmagent.terminal_failure_resume import TerminalResumeAcquisition
                acquisition_type=TerminalResumeAcquisition
            preflight_counter=[0]
            def cohort_preflight(group,plans,offsets):
                check_stop();admission.observe()
                ordinal=preflight_counter[0];preflight_counter[0]+=1
                folder=batch/'cohort-preflight'/f'{ordinal:05d}';folder.mkdir(parents=True)
                if execution_mode=='throughput_v2':
                    from qmagent.throughput_acquisition import reference_free_plans
                    if reference_free_plans(plans):
                        p.save(folder/'verification.json',dict(passed=True,hardware_calls=0,
                            whole_plan_sdk_build_deferred=True,
                            exact_sdk_admission_required_for_every_actual_frame=True,
                            reason='Explicitly reference-free scan; actual coalesced frames admitted before dispatch'))
                        return
                sources=pins|{str(m.run/'request.json'):sha(m.run/'request.json') for m in group}
                checks=[]
                for ordinal_in_plan,index in enumerate(offsets):
                    check_stop()
                    members=[make_request(plans[m.entry['qubit']],m.run,index,m.shots,profile,
                        m.entry.get('stage_id'))[0] for m in group]
                    compiled=compiler([m.entry for m in members],plans[group[0].entry['qubit']]['wiring'])
                    frame=folder/f'{index:05d}';frame.mkdir()
                    bundle=frame/'input.cloudpickle';output=frame/'proof.json'
                    write_input(bundle,compiled,sample_period_ns=1.,shots=group[0].shots,
                        source_pins=sources,fingerprint_module=ROOT/'qcal-agent/src/qmagent/native_program.py')
                    sdk.build(bundle,output,tick=check_stop);proof=p.read(output)
                    if (proof['input_sha256']!=sha(bundle) or proof['snapshot_sha256']!=sdk.snapshot_sha
                            or proof['execution_state_sha256']!=binding['execution_state_sha256']
                            or proof['hardware_state_sha256']!=binding['hardware_state_sha256']
                            or proof['actual_hardware_calls']!=0 or proof['live_service_mutations']!=0):
                        raise RuntimeError('Offline cohort command provenance differs; no submission')
                    if not proof['numeric_range_passed'] or proof['sdk_clipping_detected'] or proof['issues']:
                        p.save(folder/'known-refusal.json',dict(index=index,proof=str(output),
                            proof_sha256=sha(output),issues=proof['issues'],hardware_calls=0))
                        raise PreSubmissionRefusal('Before first cohort reference: '+'; '.join(proof['issues']))
                    admission.remember(compiled,group[0].shots,sources,bundle,output)
                    checks.append(dict(index=index,proof=str(output),sha256=sha(output)))
                    if 'broker' in holder:
                        holder['broker'].publish_scheduler('preflighting_cohort',
                            preflight_completed_frames=ordinal_in_plan+1,preflight_expected_frames=len(offsets),
                            queued_qubits=[m.entry['qubit'] for m in group],waiting_for_qubits=[])
                admission.observe()
                p.save(folder/'verification.json',dict(passed=True,qubits=[m.entry['qubit'] for m in group],
                    checks=checks,hardware_calls=0,all_plan_frames_full_sdk_built_before_first_reference=True))
            def before_submit(b,group,compiled,tx):check_stop();admission(b,group,compiled,tx)
            def broker_factory(root,destination):
                broker=acquisition_type(root,destination,targets=targets,
                    deadline=cutoff.isoformat() if cutoff else None,compiler=compiler,before_submit=before_submit,
                    cohort_preflight=cohort_preflight,max_parallel_width=layout['max_parallel_width'],
                    route_assignments=layout['route_assignments'],
                    new_cohort_wait_seconds=manifest.get('new_cohort_wait_seconds'),
                    **({'chunk_size':chunk_size} if execution_mode=='throughput_v2' else {}))
                broker.compiler_profile=profile;holder['broker']=broker
                return broker
            class CampaignAgent(LocalLabAgent):
                def policy(self):
                    settings=load_settings(self.home)
                    if settings.policy!='api' or settings.model!='gpt-6.1-sol':raise ValueError('Model configuration changed')
                    return BoundedPolicy(settings,config_home=self.home)
                def auto(self,count):
                    try:
                        if manifest.get('saved_prefix_resume'):
                            from qmagent.known_prefix_resume import complete_pending_prefix
                            complete_pending_prefix(self,manifest['previous_batch'])
                        return super().auto(count)
                    finally:self.p.broker.agent_done(self.config['qubit_id'])
                def run(self,tool,scan=None):
                    check_stop()
                    from qmagent.stage_skills import verify_pinned_skills
                    verify_pinned_skills(self.current())
                    state=p.state(self.current())
                    if not state['attempts']:
                        plan_path=batch/'verified-first-plans'/(self.config['qubit_id']+'.json')
                        first=p.read(plan_path)
                        if self.tool(tool)!='sq.s21' or self.scan('sq.s21',scan)!=first['scan']:
                            raise ValueError('First request differs from preflighted plan')
                        return self.p.acquire_plan(self.current(),plan_path,self.config['shots'])
                    return super().run(tool,scan)
            def create_agent(*args,**kwargs):
                try:return CampaignAgent(*args,**kwargs)
                except BaseException:
                    holder['broker'].agent_done(kwargs['agent_config']['qubit_id'])
                    raise
            run(batch,manifest,root=ROOT,broker_factory=broker_factory,agent_factory=create_agent,model_recovery_seconds=0)
            job.update(status=manifest['status'],finished_at=p.now())
    except BaseException as exc:
        job.update(status='stopped_preserve_no_retry' if (batch/'STOP_REQUESTED').exists() else 'blocked',
            error_type=type(exc).__name__,reason=str(exc),finished_at=p.now())
        raise
    finally:
        job['original_source_files_unchanged']=all(sha(f)==v for f,v in p.read(batch/'original-source-files.json').items())
        p.save(batch/'job.json',job)
        p.save(ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),
            pid=os.getpid(),status=job['status'],log=str(batch/'campaign.log')))


def launch(batch):
    batch=Path(batch).resolve();deadline=check_authorization(p.read(batch/'authorization.json'))
    if deadline is not None and p.datetime.now(p.TZ)>=deadline-p.timedelta(seconds=180):raise InterruptedError('Original deadline passed')
    with SessionLock(ROOT/'runtime/parallel-agent-worker'),SessionLock(batch):
        job=p.read(batch/'job.json');assert job['status']=='prepared'
        verify_readiness(batch)
        job.update(status='dispatched',dispatched_at=p.now());p.save(batch/'job.json',job)
    env=dict(os.environ)
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[name]='1'
    with (batch/'campaign.log').open('ab') as output:
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',
            'qmagent.batch.run_sq33_full_workflow','--execute',str(batch)],cwd=ROOT,
            stdout=output,stderr=subprocess.STDOUT,env=env,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    p.save(ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),
        launcher_pid=child.pid,status='dispatched',log=str(batch/'campaign.log')))
    print(json.dumps(dict(batch=str(batch),launcher_pid=child.pid)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--prepare-resume',type=Path)
    mode.add_argument('--launch',type=Path)
    mode.add_argument('--execute',type=Path)
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.prepare_resume:prepare_resume(args.prepare_resume)
    elif args.launch:launch(args.launch)
    else:execute(args.execute)
