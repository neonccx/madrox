"""33 independent acquisition agents, one strictly 33-wide readout owner, once."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import os
import queue
import threading
import time
import traceback
from uuid import uuid4
import numpy as np

from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock
from qmagent.batch.run_sq_parallel_aba_probe import (
    FixedProbeAcquisition, boundary, merge_snapshots, shared_bytes, sha)

ROOT = Path('D:/bishe')
SOURCE = ROOT/'data/batch-N36C10-sq33-readout-context-20261107T192956660985'
MAIN = ROOT/'runtime/sq33-agents-cz10-20261107/request.json'
POINTS = 11
SHOTS = 1000


def validate_cohort(group, targets, index):
    if len(targets) != 33 or len(group) != 33:
        raise ValueError('Exactly 33 agents required; never fall back to smaller groups')
    if len({m.entry['qubit'] for m in group}) != 33 or {m.entry['qubit'] for m in group} != set(targets):
        raise ValueError('Duplicate, missing or foreign agent')
    if any(m.index != index or m.shots != SHOTS for m in group):
        raise ValueError('Mismatched point index or shot count')
    for m in group:
        if (m.entry.get('tool') != 'sq.s21' or m.entry.get('reference_pair')
                or m.entry['point'].get('operations') or m.entry['point'].get('spectroscopy')):
            raise ValueError('This intent is passive synchronous readout only')
    return sorted(group, key=lambda m:m.entry['qubit'])


class CohortInbox:
    def __init__(self, targets):
        self.targets = tuple(targets)
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.pending = []

    def offer(self, member):
        with self.lock:
            if self.stopped.is_set():
                raise InterruptedError('Owner stopped; no subsequent request')
            self.pending.append(member)
            self.queue.put(member)

    def collect(self, index):
        group = [self.queue.get(timeout=20) for _ in self.targets]
        return validate_cohort(group, self.targets, index)

    def abort(self, error):
        with self.lock:
            self.stopped.set()
            for member in self.pending:
                if not member.future.done():
                    member.future.set_exception(error)


def fixed_readout_compiler(targets, readout_los):
    from qcal_control.parallel_sq import compile_parallel_points, resource_signature
    targets = frozenset(targets)
    def compile_fixed(entries, wiring):
        if len(entries) != 33 or {e['qubit'] for e in entries} != targets:
            raise ValueError('33-wide exact cohort required before compilation')
        changed = deepcopy(entries)
        for entry in changed:
            sig = resource_signature(entry, wiring)
            if sig['active_xy'] or entry.get('reference_pair'):
                raise ValueError('Drive is outside this readout-only intent')
            for carrier in sig['carriers']:
                if carrier['field'] != 'fc_read':
                    continue  # No emitted XY tone; do not alias its metadata into a drive claim.
                lo = readout_los[carrier['source']]
                if abs(carrier['frequency_ghz']-lo) >= .4:
                    raise ValueError('Readout exceeds fixed first-Nyquist IF envelope')
                entry['point'].setdefault('patches', {})['fc_read'] = lo
        seq, registry, diagnostic = compile_parallel_points(changed, wiring)
        if set(diagnostic['qubits']) != targets:
            raise ValueError('Compiled participant identity changed')
        if any(c.get('active_waveform') for c in diagnostic['carriers'] if c['field']=='fc'):
            raise ValueError('Unexpected emitted XY waveform')
        diagnostic['fixed33_readout_intent'] = dict(readout_los=dict(readout_los),
            independent_agents=33, native_readout_width=33, simultaneous_drive_width=0,
            physical_calibration_verified=False)
        return seq, registry, diagnostic
    return compile_fixed


class ReadoutProbeAgent:
    """Own one target's request stream/progress/analysis; never own hardware."""
    def __init__(self, local_agent, plan, run, inbox, start_barrier):
        self.local_agent = local_agent
        self.plan, self.run, self.inbox = plan, run, inbox
        self.start_barrier = start_barrier
        self.identity = p.read(run/'agent.json')
        self.thread = threading.Thread(target=self.run_once, name='SQAgent-'+plan['qubit'])
        self.error = None

    def run_once(self):
        from qmagent.reference_requests import make_request
        try:
            self.identity.update(status='ready', thread_id=threading.get_ident(), ready_at=p.now())
            p.save(self.run/'agent-status.json', self.identity)
            self.start_barrier.wait(timeout=30)
            self.identity.update(status='acquiring', started_at=p.now())
            p.save(self.run/'agent-status.json', self.identity)
            for index in range(POINTS):
                if self.inbox.stopped.is_set():
                    raise InterruptedError('Owner stopped at saved-frame boundary')
                member, count = make_request(self.plan, self.run, index, SHOTS,
                    {'mode':'fixed33_readout_probe'}, 'synchronous_readout_probe')
                assert count == 1
                self.inbox.offer(member)
                iq = member.future.result(timeout=180)
                assert iq.shape == (SHOTS,1,2) and np.isfinite(iq).all()
                p.save(self.run/'progress.json', dict(agent_id=self.identity['agent_id'],
                    qubit=self.plan['qubit'], expected_points=POINTS,saved_points=index+1,at=p.now()))
            self.identity.update(status='acquisition_completed',finished_at=p.now(),saved_points=POINTS)
            p.save(self.run/'agent-status.json',self.identity)
        except BaseException as exc:
            self.error = exc
            self.identity.update(status='stopped_no_retry',error=repr(exc),finished_at=p.now())
            p.save(self.run/'agent-status.json',self.identity)
            self.inbox.abort(exc)


def source_pins(batch):
    pins = {}
    for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
        for f in (ROOT/folder).rglob('*.py'):
            pins[str(f)] = sha(f)
    for f in batch.rglob('*.json'):
        if f.name not in ['job.json','agent-status.json','progress.json','preparation-boundary.json']:
            pins[str(f)] = sha(f)
    p.save(batch/'source-pins.json',pins)
    return pins


def analyze_saved(batch, targets):
    """Only measured mean IQ and source integrity; no resonance/IQ fidelity claim."""
    summaries = []
    raw_rows = []
    task_rows = []
    for tx in sorted((batch/'transactions').iterdir()):
        req=p.read(tx/'request.json'); result=p.read(tx/'result.json')
        marker=json.loads(shared_bytes(tx/'inflight.json'))
        ret=p.read(tx/'native-return.json'); proof=p.read(tx/'sdk-proof.json')
        admission=p.read(tx/'sdk-admission.json')
        assert marker['status']=='saved' and marker['object_ref']==result['native_task_id']==ret['native_task_id']
        assert result['parallel_width']==33 and len(req['members'])==33
        assert {m['qubit'] for m in req['members']}==set(targets)
        assert ret['demultiplexed'] and sha(tx/'native-return.cloudpickle')==ret['sha256']
        assert sha(tx/'sdk-proof.json')==admission['proof_sha256']
        assert sha(tx/'sdk-input.cloudpickle')==proof['input_sha256']
        assert proof['compiled_fingerprint']==admission['compiled_fingerprint']
        assert proof['numeric_range_passed'] and not proof['issues'] and not proof['sdk_clipping_detected']
        assert set(proof['measured_adc_targets'])==set(targets)
        import pickle
        returned=pickle.loads((tx/'native-return.cloudpickle').read_bytes())
        for m in req['members']:
            run=Path(m['run']);side=run/f"{m['index']:05d}.point.json";meta=p.read(side)
            raw=run/meta['raw_file'];plan=p.read(run/'request.json')
            assert meta['native_task_id']==result['native_task_id'] and meta['parallel_qubit']==m['qubit']
            assert meta['coordinates']==plan['points'][m['index']]['coordinates']
            assert p.sha256_json(plan['points'][m['index']])==m['point_sha256']
            assert sha(raw)==meta['raw_file_sha256']
            with np.load(raw,allow_pickle=False) as f:
                assert set(f.files)=={'iq'} and f['iq'].shape==(SHOTS,1,2) and np.isfinite(f['iq']).all()
                assert np.array_equal(f['iq'],np.asarray(returned[0][m['qubit']]))
            raw_rows.append(dict(path=str(raw),sha256=sha(raw),sidecar_sha256=sha(side)))
        task_rows.append(dict(transaction=str(tx),task_id=result['native_task_id'],width=33,
            sdk_input_sha256=proof['input_sha256'],sdk_proof_sha256=sha(tx/'sdk-proof.json'),
            sdk_admission_sha256=sha(tx/'sdk-admission.json'),native_return_sha256=ret['sha256'],
            native_wall_seconds=result['native_wall_seconds']))
    for q in targets:
        run=batch/'runs'/q;plan=p.read(run/'request.json');status=p.read(run/'agent-status.json')
        assert status['status']=='acquisition_completed' and status['saved_points']==POINTS
        assert len(list(run.glob('*.point.json')))==POINTS
        curve=[]
        for index in range(POINTS):
            meta=p.read(run/f'{index:05d}.point.json')
            with np.load(run/meta['raw_file'],allow_pickle=False) as f:
                iq=f['iq'][:,0,:];mean=iq.mean(axis=0)
                curve.append(dict(frequency_hz=meta['coordinates']['frequency_hz'],
                    mean_i=float(mean[0]),mean_q=float(mean[1]),
                    mean_i_standard_error=float(iq[:,0].std(ddof=1)/np.sqrt(SHOTS)),
                    mean_q_standard_error=float(iq[:,1].std(ddof=1)/np.sqrt(SHOTS))))
        summary=dict(qubit=q,agent_id=status['agent_id'],thread_id=status['thread_id'],points=POINTS,
            acquired=True,synthetic=False,curve=curve,calibration_success=False,
            scope='Narrow passive readout probe; no nominal0/1/IQ or full resonance validation')
        p.save(run/'analysis.json',summary);summaries.append(summary)
    assert len(raw_rows)==363 and len({v['path'] for v in raw_rows})==363 and len(task_rows)==11
    assert len({s['agent_id'] for s in summaries})==len({s['thread_id'] for s in summaries})==33
    originals=p.read(batch/'original-source-files.json')
    assert all(sha(f)==v for f,v in originals.items())
    assert not any((ROOT/'runtime'/n).exists() for n in ['hardware_inflight.json','gate_inflight.json'])
    receipt=dict(batch=str(batch),independent_agents=33,simultaneously_started_thread_count=33,
        native_tasks=11,native_returns=11,native_width_every_task=33,simultaneous_drive_width=0,
        original_calibration_states_unchanged=True,scope_member_points=363,shots_per_member_point=1000,
        all_raw_sha_shape_finite_and_native_identity_verified=True,all_sdk_input_proof_admission_sha_verified=True,
        native_worker_command_consumption_independently_attested=False,
        model_calls=0,calibration_parameters_updated=False,calibration_successes_added=0,
        full33x12_calibration_completed=False,cz_enabled=False,q99_budget37_approved=False,
        narrow_readout_span_hz=2e6,root_guards_absent=True,raw=raw_rows,tasks=task_rows,summaries=summaries)
    p.save(batch/'audit.json',receipt)
    return receipt


def run_once():
    from qmagent.local_lab import LocalLabAgent
    from qcal_control.legacy_plan import build
    from qcal_control.parallel_sq import resource_signature
    from qmagent.reference_requests import make_request
    from qmagent.native_sdk_client import PersistentSDK
    from qmagent.native_sdk_preflight import write_input
    from qmagent.native_admission import NativeSDKAdmission
    from qmagent.native_program import read_native_state
    from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest
    started=time.monotonic()
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=ROOT/'data'/('batch-N36C10-sq33-sync-readout-probe-'+stamp)
    batch.mkdir(exist_ok=False)
    manifest=p.read(SOURCE/'batch.json');targets=tuple(e['qubit'] for e in manifest['qubits'])
    assert len(targets)==len(set(targets))==33
    job=dict(status='preparing',batch=str(batch),epoch=str(uuid4()),pid=os.getpid(),parent_pid=os.getppid(),
        created_at=p.now(),deadline=(p.datetime.now(p.TZ)+p.timedelta(seconds=600)).isoformat(),
        max_native_tasks=11,max_member_points=363,model_calls=0,cz_enabled=False)
    p.save(batch/'job.json',job)
    inbox=None;agents=[];broker=None
    main=p.read(MAIN)
    main['sq33_sync_readout_probe']=dict(user_authorized=True,
        instruction='那现在做一下33agent同时采集33比特',batch=str(batch),job=str(batch/'job.json'),
        created_at=job['created_at'],status='preparing',maximum_native_tasks=11,maximum_member_points=363,
        actual_scope='33 independent request streams, same-frame passive readout; no simultaneous drive/full route',
        prior_q99_budget_proposal_approved=False,original_goal_clock_preserved=True)
    main['status']='sq33_sync_readout_probe_preparing_cz_paused';p.save(MAIN,main)
    try:
        with SessionLock(ROOT/'runtime/parallel-agent-worker'),SessionLock(batch),SessionLock(ROOT):
            p.save(batch/'preparation-boundary.json',boundary(batch))
            lab=p.read(SOURCE/'lab_config.json');local_agents={};snapshots={};seeds={};configs={};originals={}
            for e in manifest['qubits']:
                q=e['qubit'];session=Path(e['session']);config=p.read(SOURCE/'execution-configs'/(q+'.json'))
                local=LocalLabAgent(ROOT,pipeline=p,session_directory=session,agent_config=config,
                    lab_config=lab|dict(qubit_id=q));local_agents[q]=local
                snapshot=local.seed_snapshot(session);snapshots[q]=snapshot;configs[q]=config
                seeds[q]=next(d for d in snapshot['registry_snapshot'] if d['__name__']==q)
                for name in ['session.json','hardware_snapshot.json','agent_config.json']:
                    originals[str(session/name)]=sha(session/name)
            registry=merge_snapshots(snapshots,seeds)
            wiring=snapshots[targets[0]]['wiring']
            assert all(s['wiring']==wiring for s in snapshots.values())
            profile=p.read(SOURCE/'compiler-profile.json')
            plans={};drive_frequencies=[]
            for q in targets:
                seed=seeds[q];config=configs[q];center=seed['fread']*1e9
                lo,hi=config['parameter_limits']['readout_frequency_hz']
                assert lo<=center-1e6<center+1e6<=hi
                scan=dict(frequency_center_hz=center,frequency_span_hz=2e6,frequency_points=POINTS)
                plan=dict(qubit=q,tool='sq.s21',stage_id='synchronous_readout_probe',scan=scan,
                    registry_snapshot=registry,wiring=wiring,
                    points=build('sq.s21',seed,scan,config['read_window_zpa_limits']),
                    current_parameters=dict(readout_frequency_hz=center),
                    scope='User-authorized new diagnostic; original route/budget/labels unchanged')
                assert len(plan['points'])==POINTS
                plans[q]=plan
                p.save(batch/'runs'/q/'request.json',plan)
                p.save(batch/'runs'/q/'agent.json',dict(agent_id=str(uuid4()),qubit=q,
                    source_session=str(local_agents[q].current()),source_session_sha256=sha(local_agents[q].current()/'session.json'),
                    class_name='ReadoutProbeAgent',local_controller='LocalLabAgent',native_owner=False))
                p.save(batch/'configs'/(q+'.json'),config)
                drive_frequencies.append(seed['f10'])
            p.save(batch/'original-source-files.json',originals)
            p.save(batch/'design.json',dict(independent_agents=33,frames=11,native_width=33,
                shots=SHOTS,member_points=363,readout_span_hz=2e6,frequency_points=11,
                fixed_readout_los=profile['readout_los'],shared_drive_rf_span_ghz=max(drive_frequencies)-min(drive_frequencies),
                allowed_if_ghz=.4,simultaneous_drive_enabled=False,full_calibration_enabled=False,
                retries=0,fallback_group_splitting=False,maximum_seconds=600,
                source_settings_are_unverified_seeds=True,model_calls=0,cz_enabled=False))
            import common
            import ray.cloudpickle as cloudpickle
            if common.system_config.get_ray_init_kwargs().get('address')!='auto':
                raise RuntimeError('Existing Ray only; never create/restart service')
            common.connect()
            ref,system,busy=read_native_state()
            if busy is not False:
                raise RuntimeError('Hardware Manager busy')
            snapshot=batch/'current-execution-system.cloudpickle'
            with snapshot.open('xb') as stream:
                stream.write(cloudpickle.dumps(system));stream.flush();os.fsync(stream.fileno())
            binding=dict(execution_ref=ref,execution_state_sha256=full_system_parameter_fingerprint(system),
                hardware_state_sha256=digest(system),snapshot=str(snapshot),snapshot_sha256=sha(snapshot),
                busy=busy,freshly_observed_at=p.now(),actual_hardware_calls=0,read_only_service_queries=True)
            p.save(batch/'native-binding.json',binding)
            pins=source_pins(batch)
            p.save(batch/'sdk-worker-config.json',dict(source_pins=pins,
                producer=str(ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
                input_roots=[str(batch/'preflight'),str(batch/'transactions')],
                output_root=str(batch),snapshot=str(snapshot)))
            compiler=fixed_readout_compiler(targets,profile['readout_los'])
            with PersistentSDK(batch/'sdk-worker-config.json',log=batch/'sdk-worker.log') as sdk:
                # Exhaustive complete SDK build for all eleven 33-target frames, zero native calls.
                checks=[]
                for index in range(POINTS):
                    group=[make_request(plans[q],batch/'runs'/q,index,SHOTS,
                        {'mode':'fixed33_readout_probe'},'synchronous_readout_probe')[0] for q in targets]
                    group=validate_cohort(group,targets,index)
                    compiled=compiler([m.entry for m in group],wiring)
                    folder=batch/'preflight'/f'{index:03d}';folder.mkdir(parents=True)
                    bundle=folder/'input.cloudpickle';output=folder/'proof.json'
                    write_input(bundle,compiled,sample_period_ns=1.,shots=SHOTS,source_pins=pins,
                        fingerprint_module=ROOT/'qcal-agent/src/qmagent/native_program.py')
                    sdk.build(bundle,output);proof=p.read(output)
                    assert proof['numeric_range_passed'] and not proof['sdk_clipping_detected'] and not proof['issues']
                    assert proof['actual_hardware_calls']==0 and proof['live_service_mutations']==0
                    assert set(proof['measured_adc_targets'])==set(targets)
                    checks.append(dict(index=index,targets=33,proof=str(output),sha256=sha(output)))
                    print('PREFLIGHT_33',index+1,flush=True)
                p.save(batch/'preflight-verification.json',dict(passed=True,full33_sdk_checks=11,
                    checks=checks,actual_hardware_calls=0,model_calls=0))
                admission=NativeSDKAdmission(batch,binding,pins,sdk);admission.observe()
                def before_submit(b,group,compiled,tx):
                    validate_cohort(group,targets,group[0].index)
                    if p.datetime.now(p.TZ)>=p.datetime.fromisoformat(job['deadline']):
                        raise InterruptedError('Bounded diagnostic deadline')
                    if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
                        raise InterruptedError('Stop at saved-frame boundary')
                    assert b.stats['native_tasks']<POINTS
                    admission(b,group,compiled,tx)
                broker=FixedProbeAcquisition(ROOT,batch,compiler=compiler,max_parallel_width=33,before_submit=before_submit)
                broker.wiring=wiring
                job.update(status='running',started_at=p.now());p.save(batch/'job.json',job)
                p.save(ROOT/'runtime/current_batch.json',dict(batch=str(batch),epoch=job['epoch'],
                    source='33-independent-agent-same-frame-readout-probe',created_at=p.now()))
                main=p.read(MAIN);main['sq33_sync_readout_probe'].update(status='running',pid=os.getpid())
                main['status']='sq33_sync_readout_probe_running_cz_paused';p.save(MAIN,main)
                inbox=CohortInbox(targets);barrier=threading.Barrier(34)
                agents=[ReadoutProbeAgent(local_agents[q],plans[q],batch/'runs'/q,inbox,barrier) for q in targets]
                for agent in agents:agent.thread.start()
                barrier.wait(timeout=30)
                for index in range(POINTS):
                    group=inbox.collect(index)
                    compiled=compiler([m.entry for m in group],wiring)
                    broker._execute_group(group,compiled)
                    p.save(batch/'progress.json',dict(at=p.now(),completed_frames=index+1,
                        expected_frames=11,actual_native_width=33,stats=broker.snapshot()))
                    print('SAVED_33',index+1,'native',broker.stats['returned_tasks'],flush=True)
                for agent in agents:
                    agent.thread.join(timeout=10)
                    if agent.thread.is_alive() or agent.error:
                        raise RuntimeError('Agent did not close successfully: '+agent.plan['qubit'])
                receipt=analyze_saved(batch,targets)
                assert all(sha(f)==v for f,v in pins.items())
                job.update(status='readout_probe_completed_no_full_calibration',native_frames=11,
                    member_points=363,independent_agents=33,readout_width=33,simultaneous_drive_width=0,
                    audit=str(batch/'audit.json'),audit_sha256=sha(batch/'audit.json'))
    except BaseException as exc:
        if inbox:inbox.abort(exc)
        for agent in agents:agent.thread.join(timeout=1)
        job.update(status='stopped_preserve_no_retry',error=repr(exc),traceback=traceback.format_exc())
        p.save(batch/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),retry=False))
    finally:
        job.update(finished_at=p.now(),elapsed_seconds=time.monotonic()-started,
            stats=broker.snapshot() if broker else {},model_calls=0,calibration_success=False)
        p.save(batch/'job.json',job)
        main=p.read(MAIN)
        main['sq33_sync_readout_probe'].update(status=job['status'],pid=None,result=str(batch/'job.json'),
            finished_at=job['finished_at'],stats=job['stats'],audit=job.get('audit'),
            native_scope_complete=job.get('native_frames')==11,full_calibration_completed=False)
        main['status']='sq33_sync_readout_probe_closed_cz_paused';p.save(MAIN,main)
        print(json.dumps(job,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-once',action='store_true',required=True)
    parser.parse_args()
    run_once()
