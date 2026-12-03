"""Keep large JSON formatting and plotting off the parallel decision path.

Raw IQ, finite-number validation and acceptance rules are unchanged. Plot
workers receive immutable saved files, never a live hardware object or model
client. All queued plots are drained before the owner closes the context.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import multiprocessing
import os
import threading
import time

import numpy as np
from qcal_control.paths import project_file
from . import lab_pipeline as p


def save_compact_observation(path,value):
    def encode(obj):
        if isinstance(obj,np.ndarray):return obj.tolist()
        if isinstance(obj,np.generic):return obj.item()
        raise TypeError(type(obj).__name__)
    # dumps enables the C encoder; dump(indent=2) iterates tiny fragments in
    # Python. Reject NaN/Inf exactly as the original strict writer does.
    payload=json.dumps(value,default=encode,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    path=project_file(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8') as handle:handle.write(payload)
    for retry in range(20):
        try:temporary.replace(path);break
        except PermissionError:
            if retry==19:raise
            time.sleep(.025*(retry+1))


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _offline_plot_worker():
    import socket
    def denied(*args,**kwargs):raise RuntimeError('Plot worker cannot access hardware or network')
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=denied
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'


def render_saved_plot(job):
    observation=Path(job['observation']).resolve();analysis=Path(job['analysis']).resolve()
    destination=Path(job['destination']).resolve()
    if (observation.name!='observation.json' or analysis.name!='analysis.json' or destination.name!='plot.png'
            or observation.parent!=analysis.parent or observation.parent!=destination.parent):
        raise ValueError('Plot inputs and output must share one saved attempt')
    def verify():
        if _sha(observation)!=job['observation_sha256'] or _sha(analysis)!=job['analysis_sha256']:
            raise ValueError('Plot source changed')
    verify()
    temporary=destination.with_name('plot.rendering.png')
    p.plot(p.read(observation),p.read(analysis),temporary)
    verify();temporary.replace(destination)
    return dict(plot=str(destination),observation_sha256=job['observation_sha256'],
                analysis_sha256=job['analysis_sha256'])


class ParallelPostprocess:
    def __init__(self,batch,*,workers=4,allowed_sessions=None):
        if type(workers) is not int or not 1<=workers<=8:raise ValueError('Plot workers must be in 1..8')
        self.batch=Path(batch);self.workers=workers
        self.allowed=[Path(v).resolve() for v in (allowed_sessions or [batch])]
        self.guard=threading.RLock();self.futures=[]
        self.status=dict(plots_queued=0,plots_completed=0,plot_errors=[],raw_iq_changed=False,
                         model_waits_for_plot=False,workers=workers)
    def _publish(self):
        self._save(self.batch/'postprocess-status.json',dict(self.status,updated_at=p.now()))
    def _finished(self,future):
        with self.guard:
            try:future.result();self.status['plots_completed']+=1
            except Exception as exc:self.status['plot_errors'].append(dict(type=type(exc).__name__,reason=str(exc)[:1000]))
            self._publish()
    def __enter__(self):
        self._save=p.save;self._plot=p.plot
        self.pool=ProcessPoolExecutor(max_workers=self.workers,mp_context=multiprocessing.get_context('spawn'),
                                      initializer=_offline_plot_worker)
        def save(path,value):
            return save_compact_observation(path,value)
        def plot(observation,analysis,destination):
            destination=Path(destination).resolve();folder=destination.parent
            if not any(destination.is_relative_to(root) for root in self.allowed):
                raise ValueError('Plot output escapes selected sessions')
            obs=folder/'observation.json';ana=folder/'analysis.json'
            if not obs.is_file() or not ana.is_file():return self._plot(observation,analysis,destination)
            job=dict(observation=str(obs),analysis=str(ana),destination=str(destination),
                     observation_sha256=_sha(obs),analysis_sha256=_sha(ana))
            with self.guard:
                future=self.pool.submit(render_saved_plot,job);self.futures.append(future)
                self.status['plots_queued']+=1;self._publish()
                future.add_done_callback(self._finished)
        p.save=save;p.plot=plot;self._publish();return self
    def __exit__(self,*args):
        try:self.pool.shutdown(wait=True,cancel_futures=False)
        finally:
            p.save=self._save;p.plot=self._plot
            with self.guard:self._publish()


def execute(batch):
    """Execute a freshly prepared parallel job with isolated postprocessing."""
    from .batch import run_sq33_full_workflow as workflow
    batch=Path(batch).resolve();manifest=p.read(batch/'batch.json')
    if manifest.get('worker_count',0)<=1 or manifest.get('execution_mode')!='throughput_v2':
        raise ValueError('Acceleration entrypoint requires a fresh parallel throughput campaign')
    if manifest.get('postprocess_mode')!='compact_observation_and_process_plot_v1':
        raise ValueError('Postprocessing mode must be recorded before launch')
    pins=p.read(batch/'source-pins.json')
    if pins.get(str(Path(__file__).resolve()))!=_sha(__file__):
        raise ValueError('Postprocessor must be included in the frozen source pins')
    with ParallelPostprocess(batch,workers=4,allowed_sessions=[e['session'] for e in manifest['qubits']]):
        workflow.execute(batch)


def launch(batch):
    """Launch only a fresh prepared job whose source pins include this module."""
    import subprocess
    import sys
    from .batch import run_sq33_full_workflow as workflow
    from .storage import SessionLock
    batch=Path(batch).resolve();root=workflow.ROOT
    if batch.parent!=root/'data':raise ValueError('Expected a local prepared batch')
    manifest=p.read(batch/'batch.json');pins=p.read(batch/'source-pins.json')
    if (manifest.get('worker_count',0)<=1 or manifest.get('execution_mode')!='throughput_v2'
            or pins.get(str(Path(__file__).resolve()))!=_sha(__file__)):
        raise ValueError('A fresh parallel preparation must pin the postprocessor before launch')
    authorization=p.read(batch/'authorization.json')
    deadline=workflow.check_authorization(authorization)
    workflow.check_target_authorization(authorization,manifest)
    if deadline is not None and p.datetime.now(p.TZ)>=deadline-p.timedelta(seconds=180):
        raise InterruptedError('Original deadline passed')
    with SessionLock(root/'runtime/parallel-agent-worker'),SessionLock(batch):
        job=p.read(batch/'job.json')
        if job['status']!='prepared':raise ValueError('Only a fresh prepared job may launch')
        workflow.verify_readiness(batch)
        manifest['postprocess_mode']='compact_observation_and_process_plot_v1'
        p.save(batch/'batch.json',manifest)
        job.update(status='dispatched',dispatched_at=p.now(),postprocess_mode=manifest['postprocess_mode'])
        p.save(batch/'job.json',job)
    env=dict(os.environ)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[name]='1'
    with (batch/'campaign.log').open('ab') as stream:
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',
            'qmagent.parallel_postprocess','--execute',str(batch)],cwd=root,stdout=stream,
            stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    p.save(root/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),
        launcher_pid=child.pid,status='dispatched',log=str(batch/'campaign.log')))
    return dict(batch=str(batch),launcher_pid=child.pid,postprocess_mode=manifest['postprocess_mode'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',type=Path,required=True)
    execute(parser.parse_args().execute)
