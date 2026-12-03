"""Nine independent calibration threads with an optional native joint endpoint."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import FunctionType
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
from . import lab_pipeline as p
from .local_lab import LocalLabAgent
from .storage import SessionLock
from qcal_control.interlocks import HardwareTask,require_idle


def save(path,value):
    def encode(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,default=encode,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
    for retry in range(20):
        try:temporary.replace(path);return
        except PermissionError:
            if retry==19:raise
            time.sleep(.025*(retry+1))


class NativeRequests:
    """Records native requests; never queues, groups, or admits a program."""
    def __init__(self,batch):
        self.batch=Path(batch);self.lock=threading.Lock();self.stop=threading.Event()
        self.stats=dict(native_tasks=0,returned_tasks=0,failed_native_tasks=0,native_submission_intents=0,saved_member_points=0,
            active_native_requests=0,max_active_native_requests=0,max_parallel_width=1,
            parallel_width_counts={'1':0},execution_mode='direct_single_qubit_threads_v1',
            physical_simultaneous_width_verified=False,native_wall_seconds=0.,fatal=False,error=None)
    def flight_type(self,session):
        owner=self;session=Path(session);(session/'runtime').mkdir(exist_ok=True)
        class SingleQubitFlight(HardwareTask):
            def __init__(self,root,run,index):super().__init__(session,run,index)
            def __enter__(self):
                owner.check_stop()
                self.started=time.monotonic()
                return super().__enter__()
            def submitted(self,task_id):
                super().submitted(task_id)
                with owner.lock:
                    s=owner.stats;s['native_tasks']+=1;s['native_submission_intents']+=1;s['active_native_requests']+=1
                    s['max_active_native_requests']=max(s['max_active_native_requests'],s['active_native_requests'])
            def returned(self):
                super().returned()
                with owner.lock:
                    owner.stats['returned_tasks']+=1;owner.stats['active_native_requests']-=1
                    owner.stats['native_wall_seconds']+=time.monotonic()-self.started
            def __exit__(self,kind,exc,tb):
                try:return super().__exit__(kind,exc,tb)
                finally:
                    with owner.lock:
                        terminal=kind is not None and any(c.__name__=='RayTaskError' for c in kind.__mro__)
                        if terminal and not self.known_returned and self.info['task_id'] is not None:
                            owner.stats['failed_native_tasks']+=1
                            owner.stats['active_native_requests']-=1
                        if exc is None:
                            owner.stats['saved_member_points']+=1;owner.stats['parallel_width_counts']['1']+=1
                        elif not self.known_returned:
                            owner.stop.set();owner.stats.update(fatal=True,error=type(exc).__name__)
        return SingleQubitFlight
    def snapshot(self):
        with self.lock:return dict(self.stats,parallel_width_counts=dict(self.stats['parallel_width_counts']))

    def check_stop(self):
        if (self.batch/'STOP_REQUESTED').exists():raise InterruptedError('User requested stop')
        if self.stop.is_set():
            raise RuntimeError('Acquisition stopped after peer failure: '+str(self.snapshot().get('error')))


class DirectPipeline:
    """Use the original acquire_plan body with per-thread task records.

    The parent owns the project lease. Each normal HardwareTask records its own
    session's native call, allowing the native SDK to receive concurrent calls.
    """
    def __init__(self,root,session,requests,*,point_interface=None,native_client=None):
        if point_interface is not None and native_client is not None:
            raise ValueError('Select either joint points or independent native contexts')
        self.root=Path(root);self.session=Path(session)
        scope=self.session
        environment=dict(p.acquire_plan.__globals__,
            HardwareTask=requests.flight_type(scope),
            SessionLock=lambda path:nullcontext() if Path(path)==self.root else SessionLock(Path(path)),
            require_no_uncertain_tasks=self.require_no_uncertain_tasks,
            print=lambda *args,**kwargs:None)
        self.acquire_plan=FunctionType(p.acquire_plan.__code__,environment,p.acquire_plan.__name__,p.acquire_plan.__defaults__)
        self.acquire_plan.__kwdefaults__=p.acquire_plan.__kwdefaults__
        if point_interface is not None:
            acquire=self.acquire_plan
            self.acquire_plan=lambda *a,**kw:acquire(*a,**kw,point_executor=point_interface.point_executor)
        elif native_client is not None:
            acquire=self.acquire_plan
            self.acquire_plan=lambda *a,**kw:acquire(*a,**kw,native_submit=native_client.submit)
    def require_no_uncertain_tasks(self,directory):require_idle(self.session,session=Path(directory))
    def __getattr__(self,name):return getattr(p,name)


def release_batch_record(root,batch,sessions):
    root=Path(root);batch=Path(batch);path=root/'runtime/hardware_inflight.json'
    record=p.read(path)
    if record.get('batch')!=str(batch) or record.get('owner_pid')!=os.getpid():raise ValueError('Hardware owner changed')
    remaining=[str(Path(s)/'runtime/hardware_inflight.json') for s in sessions if (Path(s)/'runtime/hardware_inflight.json').exists()]
    if remaining:
        record.update(state='ended_with_unresolved_native_requests',worker_guards=remaining);save(path,record)
        return False
    path.unlink();return True


def selected_execution_entries(manifest):
    """Resume only explicitly selected agents without reopening ended peers."""
    selected=manifest.get('execute_qubits')
    if selected is None:return manifest['qubits']
    available={entry['qubit']:entry for entry in manifest['qubits']}
    if (not isinstance(selected,list) or not selected or any(not isinstance(q,str) for q in selected)
            or len(set(selected))!=len(selected) or set(selected)-set(available)):
        raise ValueError('Explicit distinct existing qubits required for selective continuation')
    return [available[q] for q in selected]


def execute(batch):
    import common
    from . import local_training_export
    from .api_policy import is_model_transport_error
    from .execution_status import MINIMUM_SUCCESS_ATTEMPTS, target_execution_status
    from .model_decision_recovery import propose_saved_decision
    root=Path('D:/bishe');batch=Path(batch);manifest=p.read(batch/'batch.json');job=p.read(batch/'job.json')
    if job['status']!='dispatched' or manifest['worker_count']!=9:raise ValueError('Expected a dispatched nine-thread job')
    if not manifest.get('normal_direct_sessions'):
        from .independent_resume import verify_readiness
        verify_readiness(batch)
    entries=manifest['qubits'];active_entries=selected_execution_entries(manifest)
    sessions=[Path(e['session']) for e in entries]
    requests=NativeRequests(batch);aggregate=threading.RLock();p.save=save
    interface_mode=manifest.get('acquisition_interface','direct_single_qubit_threads_v1')
    if interface_mode not in {'direct_single_qubit_threads_v1','native_joint_points_v1','independent_native_contexts_v1'}:
        raise ValueError('Unknown acquisition interface')
    joint=None;native_client=None
    requests.stats['execution_mode']=interface_mode
    if interface_mode=='native_joint_points_v1':
        from .joint_point_interface import JointPointInterface
        joint=JointPointInterface(root,batch,requests,shared_carriers=manifest.get('shared_carriers'),
            xy_max_if_ghz=manifest.get('calibration_xy_max_if_ghz'))
    original_training_enabled=local_training_export.training_enabled
    local_training_export.training_enabled=lambda session:False if Path(session) in sessions else original_training_enabled(session)
    p.plot=lambda observation,analysis,destination:None
    with SessionLock(root/'runtime/parallel-agent-worker'),SessionLock(root):
        require_idle(root,scan_legacy=True)
        if common.system_config.get_ray_init_kwargs().get('address')!='auto':raise ValueError('Existing Ray only')
        common.connect()
        guards=[str(s/'runtime/hardware_inflight.json') for s in sessions]
        if joint:guards.append(str(joint.guard_scope/'runtime/hardware_inflight.json'))
        guard=root/'runtime/hardware_inflight.json'
        with guard.open('x',encoding='utf-8') as stream:
            json.dump(dict(source='nine_direct_single_qubit_threads',state='running',batch=str(batch),
                owner_pid=os.getpid(),worker_guards=guards,created_at=p.now()),stream)
        manifest.update(status='running',execution_mode=interface_mode,
            worker_execution='nine_direct_single_qubit_threads',automatic_plots=False,training_export=False,
            resource_broker=False,whole_scan_sdk_preflight=False,started_at=p.now())
        job.update(status='running',pid=os.getpid(),started_at=p.now());save(batch/'job.json',job)
        save(root/'runtime/current_batch.json',dict(batch=str(batch),source='Nine normal single-qubit threads',created_at=p.now()))
        def phase(entry,value,**extra):
            with aggregate:entry.update(phase=value,updated_at=p.now(),**extra)
        def run_one(entry):
            q=entry['qubit'];session=Path(entry['session']);config=p.read(session/'agent_config.json')
            folder=batch/'workers'/q;folder.mkdir(parents=True,exist_ok=True);timings=[]
            phase(entry,'starting',status='running',pid=os.getpid(),thread_id=threading.get_native_id())
            agent=LocalLabAgent(root,pipeline=DirectPipeline(root,session,requests,
                point_interface=joint,native_client=native_client),session_directory=session,
                agent_config=config,lab_config=p.read(batch/'lab_config.json')|dict(qubit_id=q))
            policy=None
            try:
                policy=agent.policy()
                for _ in range(config['max_experiments']):
                    requests.check_stop()
                    state=p.state(session)
                    if not any(a['status']=='pending_review' for a in state['attempts']):
                        route=p.RouteState.from_dict(state['route'])
                        if route.next_stage() is None:break
                        last=state['completed_steps'][-1] if state['completed_steps'] else None
                        tool=last['next_experiment'] if last else route.context()['next_experiment']
                        if tool not in __import__('qmagent.full_route',fromlist=['CLOUD_TOOLS']).CLOUD_TOOLS:break
                        phase(entry,'acquiring_and_analyzing',tool=tool);started=time.monotonic()
                        agent.run(tool,last['next_experiment_parameters'] if last else None)
                        timings.append(dict(phase='experiment',tool=tool,seconds=time.monotonic()-started,at=p.now()))
                    phase(entry,'model_decision');started=time.monotonic()
                    propose_saved_decision(agent,policy,check_stop=requests.check_stop)
                    label=agent.accept_model()
                    timings.append(dict(phase='model_decision',seconds=time.monotonic()-started,at=p.now(),
                        http_seconds=(policy.last_generation or {}).get('seconds')))
                    save(folder/'timings.json',timings)
                    if label['next_action'] in {'finish','escalate_human','discard_record'}:break
                result=agent.status();terminal,attempts=target_execution_status(result)
                phase(entry,'finished',status=terminal,workflow=result['workflow'],attempts=attempts,
                    minimum_success_attempts=MINIMUM_SUCCESS_ATTEMPTS,
                    success_gate_passed=terminal=='workflow_executed')
            except BaseException as exc:
                phase(entry,'stopped' if isinstance(exc,InterruptedError) else 'failed',
                    status='stopped' if isinstance(exc,InterruptedError) else 'waiting_model' if is_model_transport_error(exc) else 'needs_review',reason=str(exc),error_type=type(exc).__name__)
            finally:
                if policy:policy.close()
                save(folder/'timings.json',timings)
        try:
            if interface_mode=='independent_native_contexts_v1':
                from .independent_native_contexts import IndependentNativeClient
                native_client=IndependentNativeClient(root,batch)
            with (joint if joint else nullcontext()),ThreadPoolExecutor(max_workers=9,thread_name_prefix='single-qubit') as pool:
                futures=[pool.submit(run_one,e) for e in active_entries]
                while True:
                    with aggregate:
                        manifest['active_qubits']=[e['qubit'] for e in entries if e['status']=='running']
                        save(batch/'batch.json',manifest)
                    if native_client is not None:
                        try:service_status=native_client.status()
                        except Exception as exc:service_status=dict(status='unavailable',error=str(exc))
                        with requests.lock:requests.stats['native_service']=service_status
                    stats=requests.snapshot();stats['scheduler']=dict(phase='acquiring' if stats['active_native_requests'] else 'model_request')
                    save(batch/'parallel-hardware-status.json',stats)
                    if all(f.done() for f in futures):break
                    time.sleep(.5)
                for future in futures:future.result()
            terminal='stopped' if (batch/'STOP_REQUESTED').exists() else 'failed' if requests.snapshot()['fatal'] else 'batch_attempted'
            manifest.update(status=terminal,finished_at=p.now())
            job.update(status=manifest['status'])
        except BaseException as exc:
            job.update(status='failed',error_type=type(exc).__name__,reason=str(exc))
            manifest.update(status='failed',error_type=type(exc).__name__,reason=str(exc))
            raise
        finally:
            scopes=sessions+([joint.guard_scope] if joint else [])
            unresolved=any((s/'runtime/hardware_inflight.json').exists() for s in scopes)
            cleanup_error=None
            if native_client is not None and not unresolved:
                try:
                    with requests.lock:requests.stats['native_service']=native_client.status()
                    native_client.close()
                except Exception as exc:cleanup_error=str(exc)
            clean=release_batch_record(root,batch,scopes) if cleanup_error is None else False
            if cleanup_error:job['native_service_cleanup_error']=cleanup_error
            if not clean:job['status']='blocked';manifest['status']='blocked'
            job.update(finished_at=p.now(),native_requests=requests.snapshot());save(batch/'job.json',job);save(batch/'batch.json',manifest)
            save(root/'runtime/active_parallel_batch.json',dict(batch=str(batch),status=job['status'],pid=os.getpid()))


def launch(batch):
    batch=Path(batch);job=p.read(batch/'job.json')
    if job['status']!='prepared':raise ValueError('Expected a fresh prepared job')
    job.update(status='dispatched',dispatched_at=p.now());save(batch/'job.json',job)
    with (batch/'campaign.log').open('ab') as stream:
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m','qmagent.direct_threads','--execute',str(batch)],
            cwd='D:/bishe',stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    mode=p.read(batch/'batch.json').get('acquisition_interface','direct_single_qubit_threads_v1')
    return dict(batch=str(batch),launcher_pid=child.pid,threads=9,acquisition_broker=False,
        acquisition_interface=mode,native_joint_points=mode=='native_joint_points_v1')


def prepare_fresh(source,*,acquisition_interface='direct_single_qubit_threads_v1',shared_carriers=None,
                  xy_max_if_ghz=.4):
    """Normal new sessions, seeded from saved settings; no inherited acceptance."""
    from copy import deepcopy
    from .stage_skills import pin_skills
    if acquisition_interface not in {'direct_single_qubit_threads_v1','native_joint_points_v1','independent_native_contexts_v1'}:
        raise ValueError('Unknown acquisition interface')
    root=Path('D:/bishe');source=Path(source);old=p.read(source/'batch.json');job=p.read(source/'job.json')
    targets={'q3_11','q5_9','q5_11','q7_7','q7_9','q7_11','q9_9','q9_11','q11_11'}
    if ({e['qubit'] for e in old['qubits']}!=targets or len(old['qubits'])!=9
            or job['status'] not in {'stopped','stopped_preserve_no_retry'} or not job.get('finished_at')):
        raise ValueError('Prior nine-qubit owner must be stopped')
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=root/'data'/('batch-N36C10-r3-normal-nine-'+stamp)
    with SessionLock(root/'runtime/parallel-agent-worker'),SessionLock(root):
        require_idle(root,scan_legacy=True);batch.mkdir();entries=[];lab=p.read(source/'lab_config.json')
        for entry in old['qubits']:
            q=entry['qubit'];previous=Path(entry['session']);config=p.read(previous/'agent_config.json')
            agent=LocalLabAgent(root,pipeline=p,session_directory=previous,agent_config=config,lab_config=lab|dict(qubit_id=q))
            snapshot=agent.seed_snapshot(previous);session=root/'data'/f'N36C10-{q}-normal-{stamp}';session.mkdir()
            state=p.state(session);state['identity']=['N36C10',q,session.name]
            config=deepcopy(config);config['generate_training']=False
            save(session/'session.json',state);save(session/'hardware_snapshot.json',snapshot)
            save(session/'agent_config.json',config);pin_skills(root,session)
            save(session/'session_origin.json',dict(created_at=p.now(),seed_session=str(previous),
                backend='local_lqcs',synthetic=False,all_stages_require_new_measurement=True,
                user_requested_normal_single_qubit_threads=True))
            entries.append(dict(qubit=q,route=entry['route'],session=str(session),status='prepared'))
        manifest=dict(schema_version='single-qubit-parallel-v1',batch=str(batch),status='prepared',created_at=p.now(),
            worker_count=9,worker_unit='qubit',target_count=9,qubits=entries,routes=old['routes'],
            route_labels=old.get('route_labels',{}),model=old['model'],normal_direct_sessions=True,
            execution_mode=acquisition_interface,acquisition_interface=acquisition_interface,
            shared_carriers=deepcopy(shared_carriers),worker_execution='nine_direct_single_qubit_threads',
            calibration_xy_max_if_ghz=xy_max_if_ghz if acquisition_interface=='native_joint_points_v1' else None,
            resource_broker=False,whole_scan_sdk_preflight=False,automatic_plots=False,training_export=False,
            previous_batch=str(source),physical_quality_verified=False)
        save(batch/'batch.json',manifest);save(batch/'lab_config.json',lab)
        save(batch/'authorization.json',dict(target_qubits=sorted(targets),worker_count=9,cz_enabled=False,
            user_instruction='删除新增排队、资源调度、预检，回归正常单比特流程，同时开9线程校准R3九比特',
            fresh_sessions_requested_to_avoid_inherited_terminal_states=True,received_at=p.now()))
        save(batch/'job.json',dict(status='prepared',batch=str(batch),created_at=p.now(),hardware_calls=0,model_calls=0))
    return batch


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',required=True,type=Path)
    execute(parser.parse_args().execute)
