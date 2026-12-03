"""Independent single-qubit requests on nine native context workers.

No request is joined to another Sequence. The original compiled SDK run_cmds
body is retained, but runs in a private execution view with its own context
lock, instead of the original manager's process-wide run lock. Existing board
actors, command tags, immutable system refs and per-context result APIs remain
in use. Driver-level physical buffer isolation and speed require live validation.
"""
from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import os
from pathlib import Path
import threading

MODE='independent_native_contexts_v1'
_sdk_binding_lock=threading.Lock()


class IndependentContextRunner:
    def __init__(self,manager,*,max_workers=9):
        if type(max_workers) is not int or not 1<=max_workers<=9:
            raise ValueError('One to nine independent native workers required')
        self.manager=manager;self.max_workers=max_workers
        self.pool=ThreadPoolExecutor(max_workers=max_workers,thread_name_prefix='native-context')
        self.guard=threading.Lock();self.accepting=True;self.outstanding=set();self.executing=set()
        self.peak=0;self.completed=0;self.failed=0;self.worker_ids=set()

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()

    def run_cmds(self,ctx,sampling_time):
        if not isinstance(ctx,(int,str)) or isinstance(ctx,bool) or ctx=='':
            raise ValueError('Explicit independent context identity required')
        if isinstance(sampling_time,bool) or not isinstance(sampling_time,(int,float)) or not math.isfinite(sampling_time) or sampling_time<0:
            raise ValueError('Finite nonnegative native sampling time required')
        with self.guard:
            if not self.accepting:raise RuntimeError('Independent context service is closed')
            if ctx in self.outstanding:raise ValueError('Native context already executing; no replay')
            if len(self.outstanding)>=self.max_workers:
                raise RuntimeError('All independent native workers are occupied; no hidden queue')
            self.outstanding.add(ctx)
        try:return self.pool.submit(self._execute,ctx,sampling_time).result()
        finally:
            with self.guard:self.outstanding.discard(ctx)

    def _execute(self,ctx,sampling_time):
        from lqcs.servers.hardware_manager import _HardwareManagerActor
        # Keep the SDK command implementation and stable handler references.
        # Only execution-local fields are replaced; the original manager is not mutated.
        view=object.__new__(type(self.manager));view.__dict__.update(vars(self.manager))
        view._run_lock=threading.Lock()
        with self.guard:
            self.executing.add(ctx);self.worker_ids.add(threading.get_native_id())
            self.peak=max(self.peak,len(self.executing))
        try:
            result=inspect.unwrap(_HardwareManagerActor.run_cmds)(view,ctx,sampling_time)
        except BaseException:
            with self.guard:self.failed+=1
            raise
        else:
            with self.guard:self.completed+=1
            return result
        finally:
            with self.guard:self.executing.discard(ctx)

    def status(self):
        with self.guard:
            return dict(mode=MODE,workers=self.max_workers,accepting=self.accepting,
                outstanding_contexts=len(self.outstanding),executing_contexts=len(self.executing),
                active_context_ids=[str(v) for v in self.executing],peak_executing_contexts=self.peak,
                completed_contexts=self.completed,failed_contexts=self.failed,
                worker_thread_ids=sorted(self.worker_ids),physical_parallelism_verified=False)

    def close(self):
        with self.guard:self.accepting=False
        self.pool.shutdown(wait=True,cancel_futures=False)


class _IndependentManagerService:
    """Batch-owned auxiliary manager; never reloads/restarts original services."""
    def __init__(self,binding):
        import ray
        from lqcs.servers.hardware_manager import _HardwareManagerActor
        self.binding=binding
        handlers=ray.get(binding['handlers_ref'])
        manager=object.__new__(_HardwareManagerActor)
        manager._run_lock=threading.Lock()
        manager.thread_executor=ThreadPoolExecutor(max_workers=9,thread_name_prefix='native-command')
        manager.LQ_board_server_handler=handlers['LQ_board_actor_handler']
        manager.uwave_server_handler=handlers['uwave_server_handler']
        self.runner=IndependentContextRunner(manager,max_workers=9)

    def run_cmds(self,ctx,sampling_time):return self.runner.run_cmds(ctx,sampling_time)

    def get_hardware_system_and_server_handler_ref(self):
        return self.binding['system_ref'],self.binding['handlers_ref']

    def get_hardware_system(self):
        import ray
        return ray.get(self.binding['system_ref'])

    def get_lock_status(self):
        status=self.runner.status()
        return dict(_run_lock=bool(status['outstanding_contexts']),independent_contexts=status)

    def status(self):return self.runner.status()

    def close(self):
        if self.runner.status()['outstanding_contexts']:
            raise RuntimeError('Independent contexts still executing; service retained')
        self.runner.close();self.runner.manager.thread_executor.shutdown(wait=True)


def run_independent_sequence(sequence,registry,shots,manager):
    """One Ray task executes exactly one single-qubit Sequence, without joining.

    A process-local binding lock prevents a reused SDK worker from exposing a
    temporary manager getter to another local SDK call. Nine Ray workers submit
    to the nine native execution threads; this is not a shared acquisition lock.
    """
    import lqcs.dataking.run_experiment as native
    with _sdk_binding_lock:
        original=native.get_hardware_manager_handler
        native.get_hardware_manager_handler=lambda:manager
        try:return [native.run_sequence(sequence,registry,shots)]
        finally:native.get_hardware_manager_handler=original


class IndependentNativeClient:
    def __init__(self,root,batch):
        import ray
        from . import lab_pipeline as p
        self.root=Path(root).resolve();self.batch=Path(batch).resolve();self.service=None
        owner=p.read(self.root/'runtime/hardware_inflight.json')
        if owner.get('batch')!=str(self.batch) or owner.get('owner_pid')!=os.getpid():
            raise ValueError('Independent native service requires the current batch hardware owner')
        if not self.batch.is_relative_to(self.root/'data'):raise ValueError('Batch must stay inside project data')
        manager=ray.get_actor('Hardware Manager',namespace='main')
        if ray.get(manager.get_lock_status.remote(),timeout=10).get('_run_lock') is not False:
            raise ValueError('Original Hardware Manager is executing another task')
        refs=ray.get(manager.get_hardware_system_and_server_handler_ref.remote(),timeout=10)
        self.name='qcal-independent-'+self.batch.name
        service_class=ray.remote(num_cpus=0,max_concurrency=12)(_IndependentManagerService)
        self.service=service_class.options(name=self.name,namespace='main',lifetime='detached').remote(
            dict(system_ref=refs[0],handlers_ref=refs[1]))
        try:status=self.status()
        except BaseException:
            ray.kill(self.service,no_restart=True);raise
        self.remote_sequence=ray.remote(num_cpus=1,max_retries=0,retry_exceptions=False)(run_independent_sequence)
        p.save(self.batch/'independent-native-service.json',dict(name=self.name,
            actor_id=self.service._actor_id.hex(),system_ref=refs[0].hex(),handlers_ref=refs[1].hex(),
            mode=MODE,status=status,original_services_restarted=False,loaded_configuration_changed=False))

    def submit(self,sequence,registry,shots):
        return self.remote_sequence.remote(sequence,registry,shots,self.service)

    def status(self):
        import ray
        return ray.get(self.service.status.remote(),timeout=5)

    def close(self):
        import ray
        if self.service is not None:
            if self.status()['outstanding_contexts']:
                raise RuntimeError('Native contexts still executing; auxiliary service retained')
            ray.get(self.service.close.remote(),timeout=10)
            ray.kill(self.service,no_restart=True);self.service=None
