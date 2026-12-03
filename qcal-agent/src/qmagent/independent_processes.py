"""Independent LocalLabAgent processes sharing only the native hardware transport.

Each process owns its experiment, analysis, model connection and session. The
transport preserves reference membership but never precompiles a full scan.
"""
from concurrent.futures import Future
from copy import deepcopy
from multiprocessing.managers import BaseManager
from pathlib import Path
import argparse
import hashlib
import os
import secrets
import subprocess
import sys
import threading
import time

from . import lab_pipeline as p
from .fixed_plan_cohorts import PlanCohort,plan_offsets,screen_plan_group
from .execution_status import MINIMUM_SUCCESS_ATTEMPTS,target_execution_status
from .parallel_acquisition import ParallelAcquisition,Pipeline,PointRequest
from .reference_requests import make_request
from .throughput_acquisition import ThroughputAcquisition
from qcal_control.parallel_sq import ParallelCompatibilityError


class PointTransport(ThroughputAcquisition):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.default_gather_seconds=self.new_cohort_wait_seconds
        self.pending_spectroscopy={}

    def submit(self,member,wiring):
        if member.index==0 and member.entry.get('tool')=='sq.spectroscopy':
            with self.guard:
                self.pending_spectroscopy[member.entry['qubit']]=str(member.run)
                # Give compatible peers time to reach the first reference. Once
                # it has run, adding peers would invalidate its readout context.
                self.new_cohort_wait_seconds=30.
        return super().submit(member,wiring)

    def agent_done(self,q):
        with self.guard:
            self.pending_spectroscopy.pop(q,None)
            self.new_cohort_wait_seconds=30. if self.pending_spectroscopy else self.default_gather_seconds
        return super().agent_done(q)

    def _form(self,unassigned):
        for m in unassigned:
            key=str(m.run)
            if key not in self.plans:self.plans[key]=p.read(m.run/'request.json')
        first=unassigned[0];group=[first];family=self._family(first)
        candidates=[m for m in unassigned[1:] if self._family(m)==family]
        # Scan only RF/resource metadata before fixing a reference context;
        # actual waveforms receive the full SDK admission at each submitted point.
        plans={m.entry['qubit']:self.plans[str(m.run)] for m in unassigned}
        for m in candidates:
            if m.entry['qubit'] not in {v.entry['qubit'] for v in group} and screen_plan_group(group+[m],plans,self.wiring,self.compiler_profile):
                group.append(m)
        while True:
            try:self.compiler([m.entry for m in group],self.wiring);break
            except ParallelCompatibilityError:
                if len(group)==1:raise
                group.pop()
        offsets=plan_offsets(plans[first.entry['qubit']],self.compiler_profile)
        if any(m.index!=offsets[0] for m in group):raise ValueError('New experiment must start at its first point')
        cohort=PlanCohort(f'context-{self.cohort_serial:04d}',group,offsets,
            {str(m.run/'request.json'):p.sha256_json(self.plans[str(m.run)]) for m in group})
        self.cohort_serial+=1
        with self.guard:
            self.cohorts.append(cohort)
            for m in group:self.pending_spectroscopy.pop(m.entry['qubit'],None)
            self.new_cohort_wait_seconds=30. if self.pending_spectroscopy else self.default_gather_seconds
        return cohort


class TransportEndpoint:
    def __init__(self,broker,sessions):self.broker=broker;self.sessions={q:Path(s).resolve() for q,s in sessions.items()}
    def healthy(self):self.broker.assert_healthy();return True
    def done(self,q):
        if q not in self.sessions:raise ValueError('Unknown local worker')
        self.broker.agent_done(q)
    def request(self,entry,run,index,shots,wiring):
        q=entry['qubit'];run=Path(run).resolve()
        if q not in self.sessions or run.parent!=self.sessions[q]/'acquisitions':raise ValueError('Request escapes assigned session')
        plan=p.read(run/'request.json')
        expected,_=make_request(plan,run,index,shots,self.broker.compiler_profile,plan.get('stage_id'))
        if plan['qubit']!=q or entry!=expected.entry or not 256<=shots<=1000:raise ValueError('Request differs from saved local plan')
        return self.broker.submit(PointRequest(entry,run,index,shots,Future()),wiring)


class TransportClient:
    acquire_plan=ParallelAcquisition.acquire_plan
    def __init__(self,batch,endpoint):
        self.batch=Path(batch);self.endpoint=endpoint
        self.compiler_profile=p.read(self.batch/'compiler-profile.json');self.fatal_event=threading.Event()
    def assert_healthy(self):
        if (self.batch/'STOP_REQUESTED').exists():raise InterruptedError('User requested stop')
        self.endpoint.healthy()
    def pipeline(self):return Pipeline(self)
    def submit(self,member,wiring):
        try:return self.endpoint.request(member.entry,str(member.run),member.index,member.shots,wiring)
        except BaseException:
            self.fatal_event.set()
            raise


class LocalManager(BaseManager):pass


def worker(batch,q):
    from .local_lab import LocalLabAgent
    from .api_policy import ApiPolicy,is_model_transport_error
    from .parallel_postprocess import save_compact_observation
    from .settings import load_settings
    batch=Path(batch);manifest=p.read(batch/'batch.json');entry=next(e for e in manifest['qubits'] if e['qubit']==q)
    connection=p.read(batch/'local-transport.json')
    LocalManager.register('transport')
    manager=LocalManager(address=('127.0.0.1',connection['port']),authkey=bytes.fromhex(connection['authkey']))
    manager.connect();endpoint=manager.transport();client=TransportClient(batch,endpoint)
    p.save=save_compact_observation
    p.plot=lambda obs,analysis,destination:p.save(Path(destination).with_name('plot-status.json'),dict(status='on_demand'))
    folder=batch/'workers'/q;folder.mkdir(exist_ok=True,parents=True);events=[]
    def status(phase,**extra):
        p.save(folder/'status.json',dict(qubit=q,pid=os.getpid(),status=phase,updated_at=p.now(),**extra))
    def timed(phase,call,**extra):
        status(phase,**extra);started=time.monotonic()
        try:return call()
        finally:
            events.append(dict(phase=phase,seconds=time.monotonic()-started,finished_at=p.now(),**extra));p.save(folder/'timings.json',events)
    class IndependentAgent(LocalLabAgent):
        def run(self,tool,scan=None):
            client.assert_healthy()
            return timed('acquiring_and_analyzing',lambda:super(IndependentAgent,self).run(tool,scan),tool=tool)
        def propose(self,policy=None):return timed('model_decision',lambda:super(IndependentAgent,self).propose(policy))
        def policy(self):
            settings=load_settings(self.home)
            if settings.policy!='api' or settings.model!=manifest['model']:raise ValueError('Model configuration differs')
            class IndependentPolicy(ApiPolicy):
                def _complete(self,payload):
                    client.assert_healthy();started=time.monotonic()
                    try:
                        response=super()._complete(payload)
                        if self.last_generation.get('returned_model')!=settings.model:raise ValueError('Returned model identity differs')
                        return response
                    finally:
                        generation=self.last_generation or {}
                        events.append(dict(phase='model_http',seconds=time.monotonic()-started,finished_at=p.now(),
                            generation={k:generation[k] for k in ['http_status','failure_layer','error_type','returned_model'] if k in generation}))
                        p.save(folder/'timings.json',events)
            return IndependentPolicy(settings,config_home=self.home)
    session=Path(entry['session']);config=p.read(session/'agent_config.json')
    agent=IndependentAgent(Path('D:/bishe'),pipeline=client.pipeline(),session_directory=session,
        agent_config=config,lab_config=p.read(batch/'lab_config.json')|dict(qubit_id=q))
    try:
        status('running');agent.auto(config['max_experiments']);result=agent.status()
        terminal,attempts=target_execution_status(result)
        status(terminal,workflow=result['workflow'],attempts=attempts,
            minimum_success_attempts=MINIMUM_SUCCESS_ATTEMPTS,
            success_gate_passed=terminal=='workflow_executed')
    except BaseException as exc:
        stopped=isinstance(exc,InterruptedError)
        status('stopped' if stopped else 'waiting_model' if is_model_transport_error(exc) else 'needs_review',
            error_type=type(exc).__name__,reason=str(exc))
    finally:
        try:endpoint.done(q)
        except Exception:pass


def execute(batch):
    from .batch import run_sq33_full_workflow as workflow
    from .native_sdk_client import PersistentSDK
    from .native_admission import NativeSDKAdmission
    from .storage import SessionLock
    from .parallel_postprocess import save_compact_observation
    from qcal_control.stable_readout import stable_readout_compiler
    from qcal_control.parallel_sq import compile_parallel_points
    import common
    batch=Path(batch);manifest=p.read(batch/'batch.json');authorization=p.read(batch/'authorization.json')
    workflow.check_target_authorization(authorization,manifest)
    from .independent_resume import verify_readiness
    verify_readiness(batch)
    job=p.read(batch/'job.json')
    if job['status']!='dispatched':raise ValueError('Job must be dispatched once')
    pins=p.read(batch/'source-pins.json');binding=p.read(batch/'native-binding.json');profile=p.read(batch/'compiler-profile.json')
    targets={e['qubit'] for e in manifest['qubits']};sessions={e['qubit']:e['session'] for e in manifest['qubits']}
    if common.system_config.get_ray_init_kwargs().get('address')!='auto':raise ValueError('Existing Ray only')
    common.connect();p.save=save_compact_observation
    compiler=stable_readout_compiler(compile_parallel_points,targets,readout_los=profile['readout_los'],max_if_ghz=.4)
    p.save(batch/'sdk-worker-config-execute.json',dict(source_pins=pins,
        producer=str(workflow.ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
        input_roots=[str(batch/'transactions')],output_root=str(batch),snapshot=binding['snapshot']))
    children=[];streams=[];broker=None
    with SessionLock(workflow.ROOT/'runtime/parallel-agent-worker'),PersistentSDK(batch/'sdk-worker-config-execute.json',log=batch/'sdk-execute.log') as sdk:
        admission=NativeSDKAdmission(batch,binding,pins,sdk,cache_proofs=True);admission.observe()
        def before_submit(b,group,compiled,tx):admission(b,group,compiled,tx)
        try:
            with PointTransport(workflow.ROOT,batch,targets=targets,deadline=None,compiler=compiler,
                    before_submit=before_submit,max_parallel_width=len(targets),new_cohort_wait_seconds=.1,
                    chunk_size=1) as broker:
                broker.compiler_profile=profile
                endpoint=TransportEndpoint(broker,sessions);LocalManager.register('transport',callable=lambda:endpoint)
                key=secrets.token_bytes(32);manager=LocalManager(address=('127.0.0.1',0),authkey=key);server=manager.get_server()
                threading.Thread(target=server.serve_forever,daemon=True,name='local-hardware-access').start()
                p.save(batch/'local-transport.json',dict(port=server.address[1],authkey=key.hex()))
                manifest.update(status='running',started_at=p.now(),active_qubits=sorted(targets),
                    execution_mode='independent_processes_v1',whole_scan_sdk_preflight=False,automatic_plots=False)
                job.update(status='running',pid=os.getpid(),started_at=p.now());p.save(batch/'job.json',job)
                p.save(workflow.ROOT/'runtime/current_batch.json',dict(batch=str(batch),source='Nine independent LocalLabAgent processes',created_at=p.now()))
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                for e in manifest['qubits']:
                    q=e['qubit'];folder=batch/'workers'/q;folder.mkdir(parents=True,exist_ok=True)
                    stream=(folder/'agent.log').open('ab');streams.append(stream)
                    child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__name__ if __name__!='__main__' else 'qmagent.independent_processes',
                        '--worker',str(batch),q],cwd=workflow.ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    children.append(child);e.update(pid=child.pid,status='running')
                while True:
                    for e in manifest['qubits']:
                        path=batch/'workers'/e['qubit']/'status.json'
                        if path.exists():
                            state=p.read(path);phase=state.pop('status');state.pop('qubit',None)
                            e.update(state,phase=phase,status=phase if phase in {'waiting_model','needs_review','stopped','workflow_executed'} else 'running')
                    manifest['active_qubits']=[e['qubit'] for e in manifest['qubits'] if e['status']=='running']
                    manifest['updated_at']=p.now();p.save(batch/'batch.json',manifest)
                    if all(c.poll() is not None for c in children):break
                    time.sleep(.5)
                manifest.update(status='stopped' if (batch/'STOP_REQUESTED').exists() else 'batch_attempted',finished_at=p.now())
                p.save(batch/'batch.json',manifest);job.update(status=manifest['status'])
        except BaseException as exc:
            job.update(status='stopped_preserve_no_retry' if (batch/'STOP_REQUESTED').exists() else 'blocked',reason=str(exc),error_type=type(exc).__name__)
            if children:
                for child in children:child.wait()
            raise
        finally:
            for stream in streams:stream.close()
            job['finished_at']=p.now();p.save(batch/'job.json',job)
            p.save(workflow.ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),pid=os.getpid(),status=job['status']))


def launch(batch):
    from .batch import run_sq33_full_workflow as workflow
    from .storage import SessionLock
    batch=Path(batch);manifest=p.read(batch/'batch.json')
    workflow.check_target_authorization(p.read(batch/'authorization.json'),manifest)
    with SessionLock(workflow.ROOT/'runtime/parallel-agent-worker'),SessionLock(batch):
        job=p.read(batch/'job.json')
        if job['status']!='prepared':raise ValueError('Only a fresh prepared job may launch')
        from .independent_resume import verify_readiness
        verify_readiness(batch)
        if p.read(batch/'source-pins.json').get(str(Path(__file__).resolve()))!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('Independent worker module must be pinned')
        manifest.update(worker_execution='nine_independent_local_processes',automatic_plots=False)
        p.save(batch/'batch.json',manifest);job.update(status='dispatched',dispatched_at=p.now());p.save(batch/'job.json',job)
    with (batch/'campaign.log').open('ab') as stream:
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m','qmagent.independent_processes','--execute',str(batch)],
            cwd=workflow.ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    p.save(workflow.ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),launcher_pid=child.pid,status='dispatched'))
    return dict(batch=str(batch),launcher_pid=child.pid,independent_processes=manifest['worker_count'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execute',type=Path);mode.add_argument('--worker',nargs=2)
    args=parser.parse_args()
    if args.execute:execute(args.execute)
    else:worker(Path(args.worker[0]),args.worker[1])
