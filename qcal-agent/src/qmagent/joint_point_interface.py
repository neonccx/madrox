"""One ready multiqubit frame -> one native Sequence -> per-agent IQ.

The batch owner holds the project lease. Ready points are collected for 5 ms.
Compatible RF spans use a shared calibration LO; incompatible acquisition
settings are explicitly recorded as separate frames. A local compile rejection
does not stop healthy agents. Native failures/uncertain results still stop
hardware submission. This endpoint never decides experiments or changes RFs.
"""
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np

from . import lab_pipeline as p
from qcal_control.interlocks import HardwareTask
from qcal_control.parallel_sq import compile_parallel_points


MODE = 'native_joint_points_v1'


def compile_joint_points(entries, wiring, *, shared_carriers=None, compiler=compile_parallel_points,
                         xy_max_if_ghz=None):
    """Apply explicitly requested shared LOs before building native envelopes.

    ``shared_carriers`` maps fc/fc_read -> source address -> GHz. All f10/f21/
    fread values and pulse parameters remain the agent's measured/requested
    values. No common-LO value or analog passband is invented here.
    """
    entries=deepcopy(entries);changes=[];profile=shared_carriers or {}
    if set(profile)-{'fc','fc_read'}:
        raise ValueError('Shared carriers may only contain fc and fc_read')
    if xy_max_if_ghz is not None and profile.get('fc'):
        raise ValueError('Select explicit XY carriers or automatic calibration XY carriers')
    used=set()
    for entry in entries:
        devices=[d for d in entry['registry_snapshot'] if d.get('__name__')==entry['qubit']]
        if len(devices)!=1:raise ValueError('One target snapshot required per qubit')
        device=devices[0]
        for field,kind in [('fc','xy'),('fc_read','readin')]:
            channel=device.get('channels',{}).get(kind)
            source=wiring.get(' '.join(channel)) if channel else None
            if source not in profile.get(field,{}):continue
            value=profile[field][source]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<20:
                raise ValueError('Explicit shared carrier must be finite GHz in 0..20')
            patches=entry['point'].setdefault('patches',{})
            before=patches.get(field,device.get(field));patches[field]=value;used.add((field,source))
            changes.append(dict(qubit=entry['qubit'],field=field,source=source,
                requested_ghz=before,applied_ghz=value))
    if {(field,source) for field,values in profile.items() for source in values}-used:
        raise ValueError('Shared carrier profile contains an unused source')
    if xy_max_if_ghz is not None:
        from qcal_control.calibration_carriers import calibration_compiler
        compiler=calibration_compiler(compiler,{entry['qubit'] for entry in entries},
            max_if_ghz=xy_max_if_ghz,fields=('fc',))
    sequence,registry,diagnostic=compiler(entries,wiring)
    return sequence,registry,dict(diagnostic,shared_carrier_changes=changes,
        carrier_profile_is_physical_qualification=False)


@dataclass
class _Point:
    entry: dict
    wiring: dict
    run: Path
    index: int
    shots: int
    timeout: float
    future: Future


class JointPointInterface:
    def __init__(self,root,batch,metrics,*,shared_carriers=None,collect_seconds=.005,
                 compiler=compile_parallel_points,submit=None,get=None,xy_max_if_ghz=None):
        if not 0<=collect_seconds<=.1:raise ValueError('Point collection window must be 0..100 ms')
        self.root=Path(root).resolve();self.batch=Path(batch).resolve();self.metrics=metrics
        if not self.batch.is_relative_to(self.root/'data'):raise ValueError('Batch must stay inside project data')
        self.guard_scope=self.batch/'joint-interface';(self.guard_scope/'runtime').mkdir(parents=True,exist_ok=True)
        self.shared_carriers=deepcopy(shared_carriers);self.collect_seconds=collect_seconds
        if xy_max_if_ghz is not None and (isinstance(xy_max_if_ghz,bool) or
            not isinstance(xy_max_if_ghz,(int,float)) or not 0<xy_max_if_ghz<.5):
            raise ValueError('Explicit first-Nyquist XY calibration budget required')
        self.xy_max_if_ghz=xy_max_if_ghz
        self.compiler=compiler;self.native_submit=submit;self.native_get=get
        self.condition=threading.Condition();self.pending=[];self.closed=False;self.failure=None
        self.thread=None
        with metrics.lock:
            metrics.stats.update(execution_mode=MODE,max_parallel_width=0,parallel_width_counts={},
                compiled_native_frame_width_verified=False,physical_simultaneous_width_verified=False,
                compatibility_splits=0,local_compile_rejections=0,frame_planning_seconds=0.)

    def __enter__(self):
        if self.thread is not None:raise ValueError('Joint endpoint is single-use')
        self.thread=threading.Thread(target=self._serve,name='native-joint-points',daemon=True)
        self.thread.start();return self

    def __exit__(self,*exc):
        with self.condition:self.closed=True;self.condition.notify_all()
        self.thread.join(timeout=30)
        if self.thread.is_alive():raise RuntimeError('Native request is still in flight; owner guard must remain')

    def _owner(self):
        try:owner=p.read(self.root/'runtime/hardware_inflight.json')
        except (OSError,ValueError) as exc:raise ValueError('Joint parent batch owner is missing or unreadable') from exc
        if owner.get('batch')!=str(self.batch) or owner.get('owner_pid')!=os.getpid():
            raise ValueError('Joint interface requires the exact live parent batch owner')
        if str(self.guard_scope/'runtime/hardware_inflight.json') not in owner.get('worker_guards',[]):
            raise ValueError('Parent batch owner does not track the native joint guard')

    def _stopped(self):
        return self.metrics.stop.is_set() or (self.batch/'STOP_REQUESTED').exists()

    def _stop_error(self):
        if (self.batch/'STOP_REQUESTED').exists():return InterruptedError('User requested stop')
        stats=self.metrics.snapshot()
        return RuntimeError('Acquisition stopped after peer failure: '+str(stats.get('error') or self.failure))

    def submit(self,entry,wiring,run,index,shots,timeout):
        run=Path(run).resolve()
        if not run.is_relative_to(self.root/'data'):raise ValueError('Member run must stay inside project data')
        if type(shots) is not int or not 256<=shots<=10000:raise ValueError('Native shots must be 256..10000')
        if not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout<=0:
            raise ValueError('Positive finite native timeout required')
        point=_Point(deepcopy(entry),deepcopy(wiring),run,index,shots,timeout,Future())
        with self.condition:
            if self.failure:raise self.failure
            if self.closed or self._stopped():raise self._stop_error()
            if self.thread is None:raise ValueError('Joint endpoint is not running')
            if any(v.entry['qubit']==entry['qubit'] for v in self.pending):
                raise ValueError('One outstanding point per agent required')
            self.pending.append(point);self.condition.notify_all()
        # No timeout/retry here: the native endpoint owns timeout and task identity.
        return point.future.result()

    @contextmanager
    def point_executor(self,*,plan,point,run_dir,index,shots,timeout,**unused):
        result=self.submit(dict(qubit=plan['qubit'],registry_snapshot=plan['registry_snapshot'],
            point=point,tool=plan['tool'],stage_id=plan.get('stage_id')),plan['wiring'],run_dir,index,shots,timeout)
        yield result

    def _serve(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.pending or self.closed)
                if self.closed and not self.pending:return
                deadline=time.monotonic()+self.collect_seconds
                while not self.closed and time.monotonic()<deadline:
                    self.condition.wait(timeout=max(0.,deadline-time.monotonic()))
                group=self.pending;self.pending=[]
            try:
                if self.closed or self._stopped():raise self._stop_error()
                self._owner()
                frames=self._plan_frames(group)
                for members,compiled in frames:
                    if self.closed or self._stopped():raise self._stop_error()
                    result=self._execute(members,compiled=compiled)
                    for item in members:item.future.set_result(result)
            except BaseException as exc:
                with self.condition:
                    self.failure=exc;waiting=self.pending;self.pending=[]
                self.metrics.stop.set()
                with self.metrics.lock:
                    self.metrics.stats.update(fatal=not isinstance(exc,InterruptedError),
                        error=str(exc),error_type=type(exc).__name__)
                for item in group+waiting:
                    if not item.future.done():item.future.set_exception(exc)
                return

    def _compile(self,group):
        first=group[0]
        if any(v.wiring!=first.wiring or v.shots!=first.shots for v in group):
            raise ValueError('Separate frames required for different wiring or shots')
        return compile_joint_points([v.entry for v in group],first.wiring,
            shared_carriers=self.shared_carriers,compiler=self.compiler,
            xy_max_if_ghz=self.xy_max_if_ghz)

    def _plan_frames(self,group):
        """Compile before submission; failures here cannot leave QPU work in flight."""
        started=time.monotonic();frames=[];rejections=[];reason=None
        try:
            try:return [(group,self._compile(group))]
            except ValueError as exc:reason=str(exc)
            for item in group:
                for ordinal,(members,compiled) in enumerate(frames):
                    try:candidate=self._compile(members+[item])
                    except ValueError:continue
                    frames[ordinal]=(members+[item],candidate);break
                else:
                    try:compiled=self._compile([item])
                    except ValueError as exc:
                        rejections.append(dict(qubit=item.entry['qubit'],reason=str(exc)))
                        item.future.set_exception(exc)
                    else:frames.append(([item],compiled))
            event=dict(at=p.now(),input_qubits=[v.entry['qubit'] for v in group],reason=reason,
                frames=[[v.entry['qubit'] for v in members] for members,_ in frames],
                rejected=rejections,hardware_submissions_during_planning=0)
            with (self.batch/'frame-planning-events.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            with self.metrics.lock:
                self.metrics.stats['compatibility_splits']+=max(0,len(frames)-1)
                self.metrics.stats['local_compile_rejections']+=len(rejections)
            return frames
        finally:
            with self.metrics.lock:self.metrics.stats['frame_planning_seconds']+=time.monotonic()-started

    def _execute(self,group,*,compiled=None):
        self._owner()
        first=group[0];entries=[v.entry for v in group];qubits=[v['qubit'] for v in entries]
        if len(qubits)!=len(set(qubits)):raise ValueError('Distinct qubits required per native frame')
        if any(v.wiring!=first.wiring or v.shots!=first.shots for v in group):
            raise ValueError('Joint points require the same wiring and shots; no serial fallback')
        started=time.monotonic()
        sequence,registry,diag=compiled if compiled is not None else self._compile(group)
        if list(diag.get('qubits',[]))!=qubits:raise ValueError('Compiled targets differ from requested qubits')
        compiled_at=time.monotonic();self._owner()
        if self._stopped():raise self._stop_error()
        submit=self.native_submit
        if submit is None:
            from lqcs.dataking.run_experiment import run_sequences_remote
            def submit(sequences,registry,shots):
                return run_sequences_remote.options(max_retries=0,retry_exceptions=False).remote(
                    sequences,reg=registry,stats=shots)
        get=self.native_get
        if get is None:
            import ray
            def get(task,timeout):return ray.get(task,timeout=timeout)
        with self.metrics.lock:
            ordinal=self.metrics.stats['native_submission_intents']
        transaction=self.batch/'joint-transactions'/f'{ordinal:06d}';transaction.mkdir(parents=True,exist_ok=False)
        p.save(transaction/'request.json',dict(qubits=qubits,shots=first.shots,compiled=diag,
            members=[dict(qubit=v.entry['qubit'],run=str(v.run),index=v.index,point=v.entry['point']) for v in group],
            compiler_seconds=compiled_at-started,created_at=p.now()))
        with HardwareTask(self.guard_scope,transaction,ordinal,require_durable_save=True) as flight:
            # Compilation/configuration refusals have already happened; no native retry.
            with self.metrics.lock:self.metrics.stats['native_submission_intents']+=1
            task=submit([sequence],registry,first.shots);flight.submitted(task.hex())
            with self.metrics.lock:
                stats=self.metrics.stats;stats['native_tasks']+=1;stats['active_native_requests']+=1
                stats['max_active_native_requests']=max(stats['max_active_native_requests'],stats['active_native_requests'])
            for item in group:p.save(item.run/'inflight.json',dict(index=item.index,object_ref=task.hex(),
                status='submitted; joint native frame; never auto-retry',parallel_transaction=str(transaction)))
            p.save(transaction/'inflight.json',dict(index=ordinal,object_ref=task.hex(),status='submitted'))
            try:result=get(task,max(v.timeout for v in group))
            except BaseException as exc:
                if any(c.__name__=='RayTaskError' for c in type(exc).__mro__):
                    with self.metrics.lock:
                        stats=self.metrics.stats;stats['active_native_requests']-=1
                        stats['returned_tasks']+=1
                        stats['native_terminal_errors']=stats.get('native_terminal_errors',0)+1
                raise
            flight.returned()
            with self.metrics.lock:
                stats=self.metrics.stats;stats['returned_tasks']+=1;stats['active_native_requests']-=1
            if not isinstance(result,(list,tuple)) or len(result)!=1 or not isinstance(result[0],dict):
                raise ValueError('Native joint IQ return must contain one frame')
            arrays={}
            if set(result[0])!=set(qubits):raise ValueError('Native joint IQ targets differ')
            for q in qubits:
                iq=np.asarray(result[0][q],dtype=float)
                if iq.shape!=(first.shots,1,2) or not np.isfinite(iq).all():
                    raise ValueError('Malformed native joint IQ for '+q)
                arrays[q]=iq
            # Commit one complete raw group before any agent sees a successful return.
            raw=transaction/'raw.npz';temporary=transaction/'raw.npz.tmp'
            with temporary.open('xb') as stream:
                np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
            temporary.replace(raw)
            receipt=transaction/'saved.json'
            p.save(receipt,dict(native_task_id=task.hex(),all_members_raw_saved=True,qubits=qubits,
                raw_file='raw.npz',raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                saved_at=p.now(),native_frame_width=len(qubits),physical_quality_verified=False))
            with receipt.open('r+b') as stream:stream.flush();os.fsync(stream.fileno())
            flight.durably_saved(receipt)
            for item in group:p.save(item.run/'inflight.json',dict(index=item.index,
                object_ref=task.hex(),status='returned; joint raw saved; member persistence pending',
                parallel_transaction=str(transaction),native_frame_width=len(qubits)))
        with self.metrics.lock:
            stats=self.metrics.stats;width=len(qubits);key=str(width)
            stats['saved_member_points']+=width;stats['max_parallel_width']=max(stats['max_parallel_width'],width)
            stats['parallel_width_counts'][key]=stats['parallel_width_counts'].get(key,0)+1
            stats['native_wall_seconds']+=time.monotonic()-compiled_at
            stats['compiled_native_frame_width_verified']=True
        return SimpleNamespace(task=task,result=[arrays],transaction=str(transaction),width=len(qubits))
