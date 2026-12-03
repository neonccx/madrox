"""Independent local qubit controllers, coordinated through one native broker."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from uuid import uuid4

import numpy as np

from qcal_control.paths import project_file
from qmagent import lab_pipeline as p
from qmagent.api_policy import is_model_transport_error
from qmagent.execution_status import target_execution_status
from qmagent.local_lab import LocalLabAgent
from qmagent.parallel_campaign import SELECTED_QUBITS, prepare_sessions, select_complete_routes
from qmagent.settings import load_settings
from qmagent.stage_skills import verify_pinned_skills
from qmagent.storage import SessionLock

ROOT=Path(__file__).resolve().parents[4]


def target_config(base,lab,qubit,q):
    config=copy.deepcopy(base)
    fc=float(q['f10'])*1e9;fr=float(q['fread'])*1e9
    limit=min(3.2,max(1.8,float(q['PiGate']['amp'])*2.2,float(q['PiHalf']['amp'])*2.2))
    config.update(qubit_id=qubit,calibration_mode='model_automatic',decision_source='model',
        spectroscopy_variant='gaussian_pi',ramsey_phase_probe=True,generate_training=True,
        initial_drive_search_bounds_hz=[fc-500e6,fc+500e6],
        target_configuration_note='Seed parameters are starting hypotheses; all twelve stages require new measurements')
    adaptive=lab.get('adaptive_drive_search_limits_hz',{}).get(qubit)
    drive_limits=copy.deepcopy(adaptive or [fc-500e6,fc+500e6])
    if len(drive_limits)!=2 or not 0<drive_limits[0]<fc<drive_limits[1]:
        raise ValueError('Seed spectroscopy center must lie inside configured drive limits: '+qubit)
    spectroscopy_span=2*min(500e6,fc-drive_limits[0],drive_limits[1]-fc)
    # Keep the accepted seed at the scan center and retain a nondegenerate
    # envelope at least as wide as one step of the requested 1 GHz / 201 scan.
    if spectroscopy_span<1e9/(201-1):
        raise ValueError('Configured spectroscopy envelope is narrower than one requested scan step: '+qubit)
    config['parameter_limits'].update(drive_frequency_hz=drive_limits,
        readout_frequency_hz=[fr-50e6,fr+50e6],pi_amplitude=[0,limit],pi_over_2_amplitude=[0,limit])
    config['drive_search_limits_source']='operator adaptive envelope' if adaptive else 'per-qubit seed envelope'
    scans=config['default_scans']
    scans['sq.s21'].update(frequency_span_hz=40e6,frequency_points=101)
    scans['sq.spectroscopy'].update(frequency_center_hz=fc,frequency_span_hz=spectroscopy_span,frequency_points=201)
    scans['sq.piamp'].update(amplitude_max=limit,amplitude_points=41)
    scans['sq.ramsey_df'].update(delay_points=33)
    scans['sq.s21_df'].update(frequency_points=41)
    config['refinement_scan_policy']=dict(default_passes=1,targeted_retry_max=1,
        preserve_signed_ramsey_check=True,preserve_fresh_iq=True)
    return config


def _checksum(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_native(value):
    """Normalize Registry containers without changing numbers or inventing text."""
    if isinstance(value,np.ndarray):return json_native(value.tolist())
    if isinstance(value,np.generic):return json_native(value.item())
    if isinstance(value,dict):
        if not all(isinstance(key,str) for key in value):raise TypeError('Snapshot keys must be strings')
        return {key:json_native(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [json_native(item) for item in value]
    if value is None or isinstance(value,(str,bool,int,float)):return value
    raise TypeError('Unsupported Registry snapshot value: '+type(value).__name__)


def seed_difference(registry,selected):
    registry=json_native(registry);selected=json_native(selected)
    return {key:dict(registry=registry.get(key),selected=selected.get(key))
        for key in registry.keys()|selected.keys() if registry.get(key)!=selected.get(key)}


def prepare(root=ROOT,*,stamp=None,seed_from_current=True,selected_routes=None,worker_unit='qubit'):
    """Read configured inputs once and save a new campaign; never start workers."""
    if worker_unit not in {'qubit','route'}:raise ValueError('worker_unit must be qubit or route')
    root=Path(root).resolve()
    from qcal_control.interlocks import require_idle
    require_idle(root,scan_legacy=True)
    import common,ray
    from lqcs.utils.registry_wrapper2 import RegistryWrapper
    common.connect()
    required={'DataVault','Hardware Manager','Uwave Server','LQ Board Server'}
    present={item['name'] for item in ray.util.list_named_actors(all_namespaces=True)}
    if not required<=present:raise ValueError('Required native services are missing')
    if ray.get(ray.get_actor('Hardware Manager',namespace='main').get_lock_status.remote(),timeout=10)['_run_lock']:
        raise ValueError('Hardware is already in use')
    settings=load_settings(root/'qcal-agent/.qcal-home')
    if settings.policy!='api':raise ValueError('An API model must be configured')
    from qmagent.credentials import resolve_api_key
    if not resolve_api_key(settings,root/'qcal-agent/.qcal-home'):raise ValueError('Model credential missing')
    base=p.read(project_file(root/'local_agent.json'));lab=p.read(project_file(root/'lab_config.json'))
    pointer=project_file(root/'current_batch.json')
    prior_batch=Path(p.read(pointer)['batch']) if seed_from_current and pointer.exists() else None
    prior=p.read(prior_batch/'batch.json') if prior_batch else {}
    prior_entries={entry['qubit']:entry for entry in prior.get('qubits',[])}
    sample=RegistryWrapper(p.SAMPLE);active=json_native(list(sample['config']));wiring=json_native(common.load_wiring())
    amplifiers=[json_native(sample[name].copy()|{'__name__':name}) for name in active if name.startswith('impa_')]
    targets=sorted(SELECTED_QUBITS,key=lambda name:tuple(map(int,name[1:].split('_'))))
    targets.remove('q1_3');targets.insert(0,'q1_3')
    snapshots={};configs={};origins={};live={}
    for qubit in targets:
        q=json_native(sample[qubit].copy()|{'__name__':qubit})
        initial=dict(registry_snapshot=[q]+copy.deepcopy(amplifiers),original_config=active,
            sample_path=p.SAMPLE,wiring=copy.deepcopy(wiring),captured_at=p.now(),
            source='One current Registry capture; values are unmeasured seeds')
        live[qubit]=copy.deepcopy(initial);selected=initial
        origin=dict(model=settings.model,initial_values_are_unmeasured=True,inherited_acceptance=False,
            seed_source='current_registry',source_batch=str(prior_batch) if prior_batch else None)
        old=prior_entries.get(qubit,{})
        if old.get('session'):
            source=Path(old['session']).resolve();state=p.read(source/'session.json')
            if state.get('completed_steps'):
                old_config=p.read(source/'agent_config.json')
                old_lab=copy.deepcopy(lab);old_lab['qubit_id']=qubit
                previous=LocalLabAgent(root,pipeline=p,session_directory=source,
                    agent_config=old_config,lab_config=old_lab)
                selected=json_native(previous.seed_snapshot(source))
                old_q=next(item for item in selected['registry_snapshot'] if item['__name__']==qubit)
                if old_q.get('channels')!=q.get('channels'):
                    raise ValueError('Saved input wiring channels differ from live target: '+qubit)
                if selected.get('wiring')!=wiring:
                    raise ValueError('Saved input wiring differs from live wiring: '+qubit)
                files=[source/name for name in ('session.json','hardware_snapshot.json','agent_config.json')]
                extension=source/'extension_state.json'
                if extension.exists():files.append(extension)
                origin.update(seed_source='accepted_parameters_from_explicit_previous_batch',
                    source_session=str(source),source_checksums={str(path):_checksum(path) for path in files},
                    source_parameters=selected.get('seed_parameters',{}),
                    seed_difference=seed_difference(q,old_q))
        selected=copy.deepcopy(selected)
        selected['source']='Fresh campaign seed only; acceptance and measurements are not inherited'
        snapshots[qubit]=selected
        chosen=next(item for item in selected['registry_snapshot'] if item['__name__']==qubit)
        configs[qubit]=target_config(base,lab,qubit,chosen);origins[qubit]=origin
    stamp=stamp or p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=root/'data'/('batch-N36C10-parallel-'+stamp)
    manifest=prepare_sessions(root,batch,stamp,snapshots,configs,origins,
        selected_routes=selected_routes,worker_unit=worker_unit)
    capture=batch/'registry_capture.json'
    p.save(capture,dict(captured_at=p.now(),snapshots=live))
    for entry in manifest['qubits']:
        session=Path(entry['session']);origin=p.read(session/'session_origin.json')
        origin.update(registry_capture=str(capture),registry_capture_sha256=_checksum(capture),
            selected_snapshot_sha256=_checksum(session/'hardware_snapshot.json'))
        p.save(session/'session_origin.json',origin)
    p.save(batch/'lab_config.json',lab)
    manifest.update(model=settings.model,previous_batch=str(prior_batch) if prior_batch else None,
        max_experiments_per_qubit=base['max_experiments'],max_calls_per_tool=base['max_calls_per_tool'])
    p.save(batch/'batch.json',manifest)
    jobfile=batch/'job.json'
    p.save(jobfile,dict(schema_version='single-qubit-parallel-job-v1',status='prepared',
        batch=str(batch),root=str(root),model=settings.model,created_at=p.now(),
        target_count=manifest['target_count'],worker_count=manifest['worker_count'],raw_data_sent_to_model=False,
        selected_routes=list(manifest['routes']),
        authorization='User requested independent local calibration agents on the explicitly selected readout routes'))
    return jobfile


def _validate_manifest(batch,manifest,root):
    if manifest['status'] not in {'preflight_complete','prepared','pilot_waiting_model','pilot_waiting','blocked','stopped','batch_attempted','completed'}:raise ValueError('Unknown campaign status: '+str(manifest['status']))
    routes=manifest.get('routes',{})
    flattened=[qubit for qubits in routes.values() for qubit in qubits]
    scope=manifest.get('route_selection')
    target_scope=manifest.get('target_selection')
    if scope is not None and target_scope is not None:
        raise ValueError('Conflicting route and target selection scopes')
    if target_scope is not None:
        from qmagent.parallel_campaign import select_qubit_targets
        if not isinstance(target_scope,dict):raise ValueError('Invalid target selection scope')
        catalog=target_scope.get('full_routes',{})
        all_targets=[q for qs in catalog.values() for q in qs]
        if (len(catalog)!=4 or sorted(map(len,catalog.values()))!=[6,9,9,9]
                or len(all_targets)!=33 or set(all_targets)!=SELECTED_QUBITS):
            raise ValueError('Target catalog must preserve full selected33 ownership')
        selected=select_qubit_targets(catalog,target_scope.get('requested_qubits'))
        if routes!=selected:raise ValueError('Campaign differs from explicit qubit target scope')
        if (manifest.get('target_count')!=len(flattened)
                or manifest.get('worker_count')!=(len(flattened) if manifest.get('worker_unit')=='qubit' else len(routes))):
            raise ValueError('Campaign target/worker count differs from declared scope')
    elif scope is not None:
        if not isinstance(scope,dict):raise ValueError('Invalid route selection scope')
        catalog=scope.get('full_routes',{})
        all_targets=[q for qs in catalog.values() for q in qs]
        if (len(catalog)!=4 or sorted(map(len,catalog.values()))!=[6,9,9,9]
                or len(all_targets)!=33 or set(all_targets)!=SELECTED_QUBITS):
            raise ValueError('Route catalog must preserve full selected33 ownership')
        selected=select_complete_routes(catalog,scope.get('requested_adcs'))
        if routes!=selected:raise ValueError('Campaign route scope differs from explicit complete-route selection')
        if manifest.get('target_count')!=len(flattened) or manifest.get('worker_count')!=(len(flattened) if manifest.get('worker_unit')=='qubit' else len(routes)):
            raise ValueError('Campaign route/target count differs from declared scope')
    elif len(routes)!=4 or sorted(map(len,routes.values()))!=[6,9,9,9] or len(flattened)!=33 or set(flattened)!=SELECTED_QUBITS:
        raise ValueError('Campaign route assignment must cover 33 qubits exactly once across 9/6/9/9 owners')
    expected=set(flattened)
    entries=manifest['qubits']
    if len(entries)!=len(flattened) or {entry['qubit'] for entry in entries}!=expected:
        raise ValueError('Campaign entries must cover every route target once')
    if manifest.get('worker_unit')=='qubit':
        assignments=manifest.get('agent_assignments')
        if assignments!={q:[q] for q in flattened} or manifest.get('worker_count')!=len(flattened):
            raise ValueError('Qubit controllers must cover each target exactly once')
    sessions=set()
    for entry in entries:
        if entry['qubit'] not in routes.get(entry['route'],[]):raise ValueError('Campaign entry route mismatch')
        session=Path(entry['session']).resolve()
        if not session.is_relative_to(root/'data') or session in sessions:raise ValueError('Invalid or duplicate route session')
        sessions.add(session)
        if manifest['status']=='pilot_waiting_model':allowed={'prepared','waiting_model'}
        elif manifest['status'] in {'preflight_complete','prepared'}:allowed={'prepared'}
        else:allowed={'prepared','needs_review','stopped','calibration_succeeded','waiting_model','batch_attempted','blocked','running','workflow_executed'}
        if entry['status'] not in allowed:raise ValueError('Fresh campaign requires prepared target sessions')


def _validate_pilot(batch,manifest,root):
    """Verify only the explicit four-S21 pilot; never resume arbitrary native work.

    Caller holds the batch lock and global parallel-worker lease. Observation
    hashes use the same canonical parsed-JSON hash as model proposal provenance.
    """
    if manifest['status']!='pilot_waiting_model':raise ValueError('Expected explicit pilot_waiting_model state')
    from qcal_control.interlocks import require_idle
    receipt=p.read(batch/'parallel-pilot.json')
    if (receipt.get('completed') is not True or receipt.get('experiment')!='sq.s21'
            or receipt.get('target_count')!=33 or len(receipt.get('members',[]))!=4):
        raise ValueError('Pilot receipt must identify four completed S21 measurements')
    entries={entry['qubit']:entry for entry in manifest['qubits']}
    seen=set();routes=set()
    for member in receipt['members']:
        qubit=member.get('qubit');entry=entries.get(qubit)
        if entry is None or qubit in seen or entry['status']!='waiting_model':
            raise ValueError('Pilot member must match one waiting target exactly once')
        session=Path(entry['session']).resolve()
        if Path(member['session']).resolve()!=session or entry['route'] in routes:
            raise ValueError('Pilot must contain exactly one matching session per route')
        state=p.read(session/'session.json');attempts=state.get('attempts',[])
        if (state.get('identity')!=['N36C10',qubit,session.name] or state.get('completed_steps')
                or len(attempts)!=1):
            raise ValueError('Pilot session must contain exactly one unreviewed original attempt')
        attempt=attempts[0]
        if (attempt.get('status')!='pending_review' or attempt.get('tool')!='sq.s21'
                or attempt.get('index')!=member.get('attempt_index') or attempt.get('new_measurement') is False):
            raise ValueError('Pilot attempt identity or pending status changed')
        directory=(session/attempt['path']).resolve()
        if not directory.is_relative_to(session):raise ValueError('Pilot attempt path escapes session')
        observation=p.read(directory/'observation.json');coverage=observation.get('acquisition_coverage',{})
        metadata=observation.get('metadata',{})
        if (observation.get('tool')!='sq.s21' or observation.get('synthetic') is not False
                or metadata.get('qubit_id')!=qubit or metadata.get('session_id')!=session.name
                or coverage.get('complete') is not True or coverage.get('expected_points')!=101
                or coverage.get('saved_points')!=101 or len(observation.get('cloud_points',[]))!=101):
            raise ValueError('Pilot requires a complete real 101-point S21 observation')
        if p.sha256_json(observation)!=member.get('observation_sha256'):
            raise ValueError('Pilot observation checksum changed')
        require_idle(root,session=session)
        seen.add(qubit);routes.add(entry['route'])
    if (routes!=set(manifest['routes']) or
            {entry['qubit'] for entry in manifest['qubits'] if entry['status']=='waiting_model'}!=seen):
        raise ValueError('Pilot waiting states must match exactly its four route members')
    for qubit,entry in entries.items():
        if qubit in seen:continue
        session=Path(entry['session']).resolve();state=p.read(session/'session.json')
        if entry['status']!='prepared' or state.get('attempts') or state.get('completed_steps'):
            raise ValueError('Pilot continuation requires the other 29 sessions to remain unmeasured')
        require_idle(root,session=session)
    return receipt


def preflight_and_publish(jobfile):
    jobfile=Path(jobfile);job=p.read(jobfile);root=Path(job['root']);batch=Path(job['batch'])
    manifest=p.read(batch/'batch.json');_validate_manifest(batch,manifest,root)
    from .run_chip_batch import preflight
    preflight(batch,manifest)
    if any(entry['status']!='prepared' for entry in manifest['qubits']):raise ValueError('Preflight failed; no campaign published')
    manifest.update(status='preflight_complete',preflight_passed=True)
    p.save(batch/'batch.json',manifest)
    job.update(status='preflight_complete',preflight_passed=True);p.save(jobfile,job)
    p.save(project_file(root/'current_batch.json'),{'batch':str(batch)})
    p.save(root/'runtime/active_parallel_batch.json',dict(job=str(jobfile),batch=str(batch),status='preflight_complete'))
    return manifest


def mixed_broker_factory(root,batch,manifest):
    """An explicit reserved-route scope enables IPC inside the root-lease owner."""
    root=Path(root).resolve();batch=Path(batch).resolve()
    path=batch/'mixed-broker-config.json'
    if not path.exists():return None
    pinned_hash=_checksum(path);config=p.read(path)
    if (config.get('schema_version')!='sq-cz-interleaving-v1'
            or config.get('execution_mode')!='exclusive_interleaved'):
        raise ValueError('Invalid mixed broker scope/mode')
    catalog=manifest.get('route_selection',{}).get('full_routes',{})
    reserved=config.get('reserved_adc')
    if reserved not in catalog or reserved in manifest['routes']:
        raise ValueError('Mixed broker requires an explicitly reserved ADC scope')
    qubits=config.get('allowed_qubits');couplers=config.get('allowed_couplers')
    if (not isinstance(qubits,list) or len(qubits)!=len(set(qubits))
            or set(qubits)!=set(catalog[reserved])):
        raise ValueError('Mixed broker qubit scope differs from reserved route')
    if (not isinstance(couplers,list) or not couplers or not all(isinstance(c,str) and c for c in couplers)
            or len(couplers)!=len(set(couplers))):
        raise ValueError('Mixed broker requires distinct explicit coupler scope')
    qubits=copy.deepcopy(qubits);couplers=copy.deepcopy(couplers)
    def create(root_lease):
        if _checksum(path)!=pinned_hash:raise ValueError('Mixed broker scope changed before startup')
        from qmagent.mixed_broker import FileQueueService
        from qcal_control.cz_acquisition_bridge import CZPointHandler
        handler=CZPointHandler(root,allowed_couplers=couplers,allowed_qubits=qubits,root_lease=root_lease)
        epoch=str(uuid4());queue_root=batch/'mixed-broker'
        service=FileQueueService(queue_root,owner_epoch=epoch,project_root=root,root_lease=root_lease)
        def restricted(request):
            if (_checksum(path)!=pinned_hash or not set(request.get('qubits',[]))<=set(qubits)
                    or request.get('coupler') is not None and request['coupler'] not in couplers):
                raise ValueError('Mixed request exceeds or changes reserved R1 scope')
            return handler(request)
        try:
            ready=dict(queue_root=str(queue_root),owner_epoch=epoch,pid=os.getpid(),
                execution_mode='exclusive_interleaved',reserved_adc=reserved,
                allowed_qubits=qubits,allowed_couplers=couplers,config_sha256=pinned_hash,
                synchronous_sq_cz_tasks=0,created_at=p.now(),cz_started=False)
            p.save(batch/'mixed-broker-ready.json',ready)
            manifest['mixed_acquisition']=ready
        except BaseException:
            service.close();raise
        return service,restricted
    return create


def run(batch,manifest,*,root=ROOT,broker_factory=None,agent_factory=None,export_fn=None,
        model_recovery_seconds=120):
    root=Path(root).resolve();batch=Path(batch).resolve()
    _validate_manifest(batch,manifest,root)
    if broker_factory is None:
        from qmagent.parallel_acquisition import ParallelAcquisition
        interleaved_factory=mixed_broker_factory(root,batch,manifest)
        broker_factory=lambda root,batch:ParallelAcquisition(root,batch,interleaved_factory=interleaved_factory,
            max_parallel_width=manifest.get('max_parallel_width',33))
    if export_fn is None:
        from .run_chip_batch import export_batch
        export_fn=export_batch
    lab_path=batch/'lab_config.json'
    lab=p.read(lab_path if lab_path.exists() else project_file(root/'lab_config.json'))
    stop=threading.Event();aggregate=threading.Lock();errors=[];incomplete_targets=[];blocked_targets=[]
    lease=root/'runtime/parallel-agent-worker';lease.mkdir(parents=True,exist_ok=True)

    with SessionLock(lease),SessionLock(batch),broker_factory(root,batch) as broker:
        previously_submitted=bool(manifest.get('hardware_acquisition_submitted',False))
        previous_intents=manifest.get('hardware_submission_intents',0)
        if manifest['status']=='pilot_waiting_model':
            _validate_pilot(batch,manifest,root)
            previously_submitted=True
            manifest.setdefault('pilot_broker',copy.deepcopy(manifest.get('broker',{})))
        pipeline=broker.pipeline()
        class BoundAgent(LocalLabAgent):
            def run(self,tool,scan=None):
                if stop.is_set() or broker.fatal_event.is_set() or (batch/'STOP_REQUESTED').exists():
                    raise InterruptedError('Parallel campaign stopped before next acquisition')
                session=self.current();verify_pinned_skills(session)
                origin=p.read(session/'session_origin.json')
                if _checksum(session/'session_skill.md')!=origin['skill_sha256']:
                    raise RuntimeError('Pinned calibration skill changed')
                return super().run(tool,scan)
        factory=agent_factory or BoundAgent

        def checkpoint(entry=None,worker=None,*,export=False,**updates):
            with aggregate:
                if entry is not None:entry.update(updates)
                manifest['active_qubits']=[e['qubit'] for e in manifest['qubits'] if e['status'] in {'running','waiting_model'}]
                manifest['active_qubit']=None
                manifest['broker']=broker.snapshot();manifest['updated_at']=p.now()
                stats=manifest['broker']
                manifest['hardware_acquisition_submitted']=previously_submitted or stats.get('native_tasks',0)>0
                manifest['hardware_submission_intents']=previous_intents+stats.get('native_submission_intents',0)
                p.save(batch/'batch.json',manifest)
                if worker is not None:
                    p.save(worker/'status.json',dict(route=entry['route'],qubit=entry['qubit'],
                        status=entry['status'],updated_at=p.now()))
                    p.event(worker,'target_status',qubit=entry['qubit'],status=entry['status'])
                if export:export_fn(batch,manifest)

        def halted():return stop.is_set() or broker.fatal_event.is_set() or (batch/'STOP_REQUESTED').exists()

        def cancel_waiters(cause):
            stop.set()
            cancel=getattr(broker,'cancel',None)
            if cancel is not None:cancel(cause)
            else:broker.fatal_event.set()

        def worker(route,qubits):
            folder=batch/'workers'/('route-'+hashlib.sha256(route.encode()).hexdigest()[:12])
            folder.mkdir(parents=True,exist_ok=True)
            by_qubit={entry['qubit']:entry for entry in manifest['qubits']}
            for qubit in qubits:
                entry=by_qubit[qubit]
                if halted():
                    checkpoint(entry,folder,status='stopped',finished_at=p.now())
                    break
                session=Path(entry['session'])
                agent=None
                target_completed=False
                route_blocked=False
                try:
                    pipeline.require_no_uncertain_tasks(session)
                    config=p.read(session/'agent_config.json')
                    target_lab=copy.deepcopy(lab);target_lab['qubit_id']=qubit
                    agent=factory(root,pipeline=broker.pipeline(),session_directory=session,
                        agent_config=config,lab_config=target_lab)
                    checkpoint(entry,folder,status='running',started_at=p.now())
                    if halted():raise InterruptedError('Campaign stop requested')
                    agent.auto(config['max_experiments'])
                    status=agent.status()
                    terminal,attempts=target_execution_status(status)
                    final_iq=None
                    final_iq_passed=True
                    if terminal=='workflow_executed':
                        final_runner=getattr(agent,'final_iqraw',None)
                        if final_runner is not None:
                            final_iq=final_runner()
                            final_iq_passed=final_iq.get('status')=='completed' if isinstance(final_iq,dict) else bool(final_iq)
                            if not final_iq_passed:
                                raise ValueError('Controller final IQ did not complete')
                            p.save(session/'controller-terminal.json',dict(
                                ended_unix=time.time(),status=status,source='actual LocalLabAgent',
                                physical_acceptance=False,final_iq=final_iq))
                    else:
                        # Universal final IQ: every terminated target gets a fresh
                        # IQ measurement at its current working point, regardless
                        # of workflow completion (operator policy 2026-11-18).
                        try:
                            state=agent.p.state(session)
                            pending=[a for a in state['attempts'] if a['status']=='pending_review']
                            if not pending:
                                snapshot=agent.seed_snapshot(session)
                                qreg=next(x for x in snapshot['registry_snapshot']
                                         if x['__name__']==agent.config['qubit_id'])
                                scan=agent.scan('sq.iqraw',{})
                                agent.check_plan('sq.iqraw',scan,qreg)
                                agent.p.prepare_plan(session,'sq.iqraw',scan,
                                    agent.config['qubit_id'],agent.config['read_window_zpa_limits'],
                                    effective_snapshot=snapshot,auxiliary=True)
                                result=agent.p.acquire_plan(session,
                                    session/'prepared_plan.json',agent.config['shots'])
                                final_iq=result
                                analysis=json.loads(Path(result['analysis_path']).read_text(encoding='utf-8'))
                                metrics=(analysis.get('acceptance') or {}).get('metrics') or {}
                                p.save(session/'final_iq'/'status.json',dict(
                                    status='completed',tool='sq.iqraw',auxiliary=True,
                                    analysis_path=result.get('analysis_path'),
                                    observation_path=result.get('observation_path'),
                                    metrics=metrics,completed_at=p.now(),
                                    note='universal final IQ at current working point; flow incomplete'))
                                print('UNIVERSAL_FINAL_IQ %s af=%.3f snr=%.2f'%(
                                    qubit,metrics.get('assignment_fidelity',-1),
                                    metrics.get('snr',-1)),flush=True)
                        except Exception as iq_exc:
                            p.save(session/'final_iq'/'status.json',dict(
                                status='failed',error=str(iq_exc)[:200],
                                note='universal final IQ attempted but failed'))
                    checkpoint(entry,folder,
                        status=terminal,workflow=status['workflow'],attempts=attempts,
                        success_gate_passed=terminal=='workflow_executed' and final_iq_passed,
                        final_iq=final_iq,final_iq_passed=final_iq_passed,finished_at=p.now())
                    target_completed=terminal=='workflow_executed' and final_iq_passed
                    if not target_completed:
                        route_blocked=True
                        with aggregate:
                            incomplete_targets.append(dict(qubit=qubit,status=terminal,
                                attempts=attempts,reason='Target did not pass the workflow and final IQ gates'))
                            if terminal!='waiting_model':
                                blocked_targets.append(dict(qubit=qubit,status=terminal,
                                    attempts=attempts,reason='Target did not pass the workflow and final IQ gates'))
                except BaseException as exc:
                    fatal=broker.fatal_event.is_set()
                    if not fatal:
                        try:pipeline.require_no_uncertain_tasks(session)
                        except Exception:fatal=True
                    transport=is_model_transport_error(exc)
                    stopped=isinstance(exc,(KeyboardInterrupt,InterruptedError)) and halted() and not fatal
                    fatal=fatal or not (isinstance(exc,ValueError) or transport or stopped)
                    if fatal:
                        cancel_waiters(exc)
                        with aggregate:errors.append(dict(qubit=qubit,error_type=type(exc).__name__,message=str(exc)))
                    terminal='blocked' if fatal else 'stopped' if stopped else 'waiting_model' if transport else 'needs_review'
                    progress={}
                    if agent is not None:
                        try:
                            current=agent.status()
                            progress=dict(workflow=current.get('workflow'),attempts=current.get('attempts',0),
                                success_gate_passed=False)
                        except Exception:
                            pass
                    checkpoint(entry,folder,status=terminal,error_type=type(exc).__name__,
                        reason=str(exc),finished_at=p.now(),**progress)
                    route_blocked=True
                    if not fatal and not stopped:
                        with aggregate:
                            incomplete_targets.append(dict(qubit=qubit,status=terminal,
                                attempts=progress.get('attempts',0),reason=str(exc)))
                            if terminal!='waiting_model':
                                blocked_targets.append(dict(qubit=qubit,status=terminal,
                                    attempts=progress.get('attempts',0),reason=str(exc)))
                finally:
                    # Completed and terminally failed targets both release the
                    # route head so the next qubit can acquire (fail-fast); a
                    # target that failed mid-cohort still trips the broker's
                    # own frozen-cohort guard inside agent_done.
                    finish=getattr(broker,'agent_done',None)
                    if finish is not None and (target_completed or route_blocked):
                        try:finish(qubit)
                        except ValueError:pass
                # A failed target is recorded in blocked_targets and the route
                # continues: fail fast per qubit instead of parking the whole
                # serial route (operator policy 2026-11-17).
            return route

        manifest.update(status='running',started_at=p.now(),execution_authorized=True)
        checkpoint()
        assignments=(manifest['agent_assignments'] if manifest.get('worker_unit')=='qubit' else manifest['routes'])
        wall_started=time.monotonic()
        with ThreadPoolExecutor(max_workers=len(assignments),thread_name_prefix='sq-controller') as pool:
            futures=[pool.submit(worker,owner,qubits) for owner,qubits in assignments.items()]
            for future in futures:
                try:future.result()
                except BaseException as exc:
                    cancel_waiters(exc)
                    with aggregate:errors.append(dict(error_type=type(exc).__name__,message=str(exc)))
        manifest.update(status='blocked' if errors or broker.fatal_event.is_set() else
            'stopped' if (batch/'STOP_REQUESTED').exists() else 'batch_attempted',
            active_qubits=[],finished_at=p.now(),errors=errors,
            incomplete_targets=incomplete_targets,blocked_targets=blocked_targets,
            calibration_complete=False)
        checkpoint(export=True)
        # Include final aggregate export and all model waits in wall time.
        elapsed=time.monotonic()-wall_started
        target_seconds=manifest.get('target_wall_seconds',1800)
        manifest['timing']=dict(wall_seconds=elapsed,target_seconds=target_seconds,
            within_target=elapsed<=target_seconds if target_seconds is not None else None,
            scope='controller start through final export; completion and physical quality are separate')
        p.save(batch/'batch.json',manifest)
    if manifest['status']=='blocked':raise RuntimeError('Parallel campaign blocked; inspect saved task and worker evidence')
    return manifest


def execute(jobfile):
    jobfile=Path(jobfile);job=p.read(jobfile);root=Path(job['root']);batch=Path(job['batch'])
    if job.get('status') not in {'preflight_complete','pilot_waiting_model','dispatched'} or not job.get('preflight_passed'):
        raise ValueError('Only an explicit fresh preflighted job can execute')
    if load_settings(root/'qcal-agent/.qcal-home').model!=job['model']:raise ValueError('Configured model changed after preparation')
    import common
    common.connect()  # Establish Ray in the coordinator before worker threads.
    manifest=p.read(batch/'batch.json')
    job.update(status='running',pid=os.getpid(),started_at=p.now());p.save(jobfile,job)
    try:
        run(batch,manifest,root=root)
        job.update(status=manifest['status'],finished_at=p.now())
    except BaseException as exc:
        job.update(status='blocked',error_type=type(exc).__name__,finished_at=p.now());raise
    finally:
        p.save(jobfile,job)
        p.save(root/'runtime/active_parallel_batch.json',dict(job=str(jobfile),batch=str(batch),
            pid=os.getpid(),status=job['status'],log=str(batch/'campaign.log')))


def launch(jobfile):
    jobfile=Path(jobfile).resolve();job=p.read(jobfile);batch=Path(job['batch']);root=Path(job['root'])
    permitted={'preflight_complete','pilot_waiting_model'}
    if job.get('status') not in permitted or not job.get('preflight_passed'):
        raise ValueError('Launch requires a passed, unpublished execution job')
    lease=root/'runtime/parallel-agent-worker';lease.mkdir(parents=True,exist_ok=True)
    with SessionLock(lease),SessionLock(batch):
        job=p.read(jobfile)
        if job.get('status') not in permitted:raise ValueError('Campaign was already claimed')
        if job['status']=='pilot_waiting_model':
            manifest=p.read(batch/'batch.json');_validate_manifest(batch,manifest,root)
            _validate_pilot(batch,manifest,root)
        job.update(status='dispatched',dispatched_at=p.now());p.save(jobfile,job)
    try:
        with (batch/'campaign.log').open('ab') as output:
            process=subprocess.Popen([sys.executable,'-X','utf8','-u','-m',
                'qmagent.batch.run_parallel_chip_batch','--execute',str(jobfile)],
                cwd=root,stdout=output,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except BaseException as exc:
        job.update(status='launch_failed',error_type=type(exc).__name__);p.save(jobfile,job);raise
    pointer=dict(job=str(jobfile),batch=str(batch),pid=process.pid,
        log=str(batch/'campaign.log'),status=p.read(jobfile)['status'])
    p.save(root/'runtime/active_parallel_batch.json',pointer)
    return pointer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare',action='store_true')
    modes.add_argument('--preflight',type=Path)
    modes.add_argument('--execute',type=Path)
    modes.add_argument('--launch',type=Path)
    parser.add_argument('--registry-only',action='store_true')
    parser.add_argument('--worker-unit',choices=('qubit','route'),default='qubit',
        help='One controller per qubit (default) or per complete readout route')
    parser.add_argument('--route-adcs',nargs='+',help='Explicit complete ADC routes; omitted keeps the original selected33 campaign')
    args=parser.parse_args()
    if args.prepare:print(json.dumps({'job':str(prepare(seed_from_current=not args.registry_only,
        selected_routes=args.route_adcs,worker_unit=args.worker_unit))}))
    elif args.preflight:print(json.dumps(preflight_and_publish(args.preflight)))
    elif args.launch:print(json.dumps(launch(args.launch)))
    else:execute(args.execute)


if __name__=='__main__':main()


