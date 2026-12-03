"""Durable execution/demultiplexing for atomic nominal 0/1 reference frames."""
from pathlib import Path
from concurrent.futures import Future
import hashlib
import pickle
import time
import numpy as np
from . import lab_pipeline as p
from .parallel_acquisition import PointRequest,save_member,_sync_saved_file
from qcal_control.interlocks import HardwareTask


def execute_reference_pairs(broker,group,compiled):
    import ray
    from lqcs.dataking.run_experiment import run_sequences_remote
    seq,registry,diagnostic=compiled
    if diagnostic.get('native_readout_windows_per_target')!=2:raise ValueError('Atomic reference program must declare two windows')
    with broker.guard:
        ordinal=broker.stats['native_submission_intents'];broker.stats['native_submission_intents']+=1
    tx=broker.batch/'transactions'/f'{ordinal:06d}';tx.mkdir(parents=True,exist_ok=False)
    flattened=[]
    for frame in range(2):
        for member in group:
            point=member.entry['reference_pair'][frame]
            flattened.append((frame,PointRequest(dict(member.entry,point=point),member.run,member.index+frame,member.shots,Future())))
    identities=[dict(qubit=m.entry['qubit'],run=str(m.run),index=m.index,
        point_sha256=p.sha256_json(m.entry['point']),window_index=frame) for frame,m in flattened]
    p.save(tx/'request.json',dict(members=identities,shots=group[0].shots,compiled_diagnostics=diagnostic,
        submitted_at=p.now(),synthetic=False,contract='one native sequence, two matched reference windows per target'))
    started=time.monotonic()
    with HardwareTask(broker.root,tx,0,require_durable_save=True) as flight:
        try:
            broker._verify_submission(group,compiled)
            if broker.before_submit is not None:broker.before_submit(broker,group,compiled,tx)
        except BaseException:
            flight.cancel_before_submission();raise
        task=run_sequences_remote.options(max_retries=0,retry_exceptions=False).remote([seq],reg=registry,stats=group[0].shots)
        task_id=task.hex()
        with broker.guard:broker.stats['native_tasks']+=1
        p.save(tx/'inflight.json',dict(index=0,object_ref=task_id,status='submitted'))
        flight.submitted(task_id)
        for member in group:
            p.save(member.run/'inflight.json',dict(index=member.index,object_ref=task_id,
                status='submitted; never auto-retry',parallel_transaction=str(tx)))
        result=ray.get(task,timeout=120);flight.returned()
        # Preserve the full trusted native return even when decoding/shape fails.
        returned=tx/'native-return.cloudpickle'
        with returned.open('xb') as handle:
            handle.write(pickle.dumps(result));handle.flush();__import__('os').fsync(handle.fileno())
        p.save(tx/'native-return.json',dict(native_task_id=task_id,
            sha256=hashlib.sha256(returned.read_bytes()).hexdigest(),returned=True,demultiplexed=False))
        if not isinstance(result,(list,tuple)) or len(result)!=1:raise ValueError('One returned atomic sequence required')
        arrays={}
        for member in group:
            q=member.entry['qubit'];iq=np.asarray(result[0][q],dtype=float)
            if iq.shape!=(member.shots,2,2) or not np.isfinite(iq).all():
                raise ValueError('Atomic reference IQ must contain exactly two windows: '+q)
            arrays[q]=iq
        for frame,member in flattened:
            save_member(member,arrays[member.entry['qubit']][:,frame:frame+1,:],tx,task_id)
        for saved in identities:
            meta=p.read(Path(saved['run'])/f"{saved['index']:05d}.point.json")
            saved['raw_sha256']=meta['raw_file_sha256']
        p.save(tx/'inflight.json',dict(index=0,object_ref=task_id,status='saved',members=identities,returned_at=p.now()))
        p.save(tx/'result.json',dict(native_task_id=task_id,members=identities,parallel_width=len(group),
            native_readout_windows_per_target=2,reference_context_matched=True,all_members_raw_saved=True,
            native_wall_seconds=time.monotonic()-started,returned_at=p.now(),physical_quality_verified=False))
        p.save(tx/'native-return.json',dict(native_task_id=task_id,
            sha256=hashlib.sha256(returned.read_bytes()).hexdigest(),returned=True,demultiplexed=True))
        # Independent readback of each original point and the final run marker.
        files=[tx/name for name in ['request.json','inflight.json','result.json','native-return.json','native-return.cloudpickle']]
        for (frame,member),saved in zip(flattened,identities):
            raw=member.run/f'{member.index:05d}.npz';side=member.run/f'{member.index:05d}.point.json';meta=p.read(side)
            if (meta['native_task_id']!=task_id or meta['parallel_qubit']!=member.entry['qubit']
                    or meta['role']!=member.entry['point']['role'] or meta['coordinates']!=member.entry['point']['coordinates']
                    or hashlib.sha256(raw.read_bytes()).hexdigest()!=saved['raw_sha256']):
                raise ValueError('Atomic reference point identity/checksum differs')
            with np.load(raw,allow_pickle=False) as archive:
                if set(archive.files)!={'iq'} or not np.array_equal(archive['iq'],arrays[member.entry['qubit']][:,frame:frame+1,:]):
                    raise ValueError('Atomic reference raw data differs')
            files.extend([raw,side])
        for member in group:
            marker=member.run/'inflight.json';v=p.read(marker)
            if (v.get('status')!='saved' or v.get('index')!=member.index+1 or v.get('object_ref')!=task_id
                    or v.get('parallel_transaction')!=str(tx)):raise ValueError('Atomic reference save marker differs')
            files.append(marker)
        for f in files:_sync_saved_file(f)
        flight.durably_saved(tx/'result.json')
    with broker.guard:
        broker.stats['returned_tasks']+=1;broker.stats['saved_member_points']+=2*len(group)
        key=str(len(group));counts=broker.stats['parallel_width_counts'];counts[key]=counts.get(key,0)+1
        broker.stats['max_parallel_width']=max(broker.stats['max_parallel_width'],len(group))
        broker.stats['native_wall_seconds']+=time.monotonic()-started
    p.save(broker.batch/'parallel-hardware-status.json',broker.snapshot())
    for member in group:member.future.set_result(arrays[member.entry['qubit']])
