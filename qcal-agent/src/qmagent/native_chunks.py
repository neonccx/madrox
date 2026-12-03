"""Bounded native Sequence-list dispatch with original per-frame receipts.

One remote call may carry several sequential programs, never several registries.
All programs are admitted before submission and every return is saved before the
hardware lease is released. This module never resolves controller Futures.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import os
import pickle
import time

import numpy as np

from . import lab_pipeline as p
from .parallel_acquisition import save_member, _sync_saved_file
from qcal_control.analog_calibration import digest
from qcal_control.interlocks import HardwareTask


@dataclass
class CompiledFrame:
    members: list
    compiled: tuple


def _context(frame):
    return (digest([dict(v) for v in frame.compiled[1]]),
            tuple((m.entry['qubit'], str(m.run), m.shots) for m in frame.members))


def common_registry_chunk(frames, limit=16):
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError('Chunk limit must be an integer in 1..64')
    selected=[]
    for frame in frames:
        if len(selected)==limit or (selected and _context(frame)!=_context(selected[0])):
            break
        selected.append(frame)
    return selected


def _points(frame):
    windows=frame.compiled[2].get('native_readout_windows_per_target', 1)
    for member in frame.members:
        for window in range(windows):
            point=member.entry['reference_pair'][window] if windows==2 else member.entry['point']
            yield window, replace(member, entry=dict(member.entry, point=point), index=member.index+window)


def validate_chunk(frames):
    if not frames or len(frames)>64:
        raise ValueError('A bounded nonempty native chunk is required')
    seen=set()
    for frame in frames:
        if not frame.members or _context(frame)!=_context(frames[0]):
            raise ValueError('Chunk registry, participants, runs or shots differ')
        qubits=[m.entry['qubit'] for m in frame.members]
        windows=frame.compiled[2].get('native_readout_windows_per_target', 1)
        if type(windows) is not int or windows not in (1, 2) or len(qubits)!=len(set(qubits)):
            raise ValueError('Ambiguous native readout rail count or participants')
        if frame.compiled[2].get('qubits', qubits)!=qubits:
            raise ValueError('Compiled participants differ')
        for m in frame.members:
            if type(m.shots) is not int or m.shots<=0 or m.shots!=frame.members[0].shots:
                raise ValueError('Chunk shots differ')
            if bool(m.entry.get('reference_pair'))!=(windows==2):
                raise ValueError('Reference pair/window contract differs')
            if windows==2 and (len(m.entry['reference_pair'])!=2 or
                    [v['role'] for v in m.entry['reference_pair']]!=['reference_0','reference_1'] or
                    frame.compiled[2].get('reference_context_matched') is not True):
                raise ValueError('Matched atomic reference pair required')
        for _, member in _points(frame):
            key=(str(member.run), member.index)
            if key in seen:
                raise ValueError('Duplicate original point in chunk')
            seen.add(key)


def execute_chunk(broker, frames, *, submit=None, get=None):
    validate_chunk(frames)
    for frame in frames:
        for _, member in _points(frame):
            if any((member.run/f'{member.index:05d}{suffix}').exists()
                   for suffix in ('.npz', '.point.json')):
                raise ValueError('Refuse to overwrite an already saved point')
    if submit is None:
        from lqcs.dataking.run_experiment import run_sequences_remote
        def submit(sequences, registry, shots):
            return run_sequences_remote.options(max_retries=0, retry_exceptions=False).remote(
                sequences, reg=registry, stats=shots)
    if get is None:
        import ray
        def get(task):
            return ray.get(task, timeout=120*len(frames))
    with broker.guard:
        ordinal=broker.stats['native_submission_intents']
        broker.stats['native_submission_intents']+=1
    tx=broker.batch/'transactions'/f'{ordinal:06d}'
    tx.mkdir(parents=True, exist_ok=False)
    folders=[]; identities=[]
    for index, frame in enumerate(frames):
        folder=tx/'frames'/f'{index:05d}'; folder.mkdir(parents=True)
        members=[dict(qubit=m.entry['qubit'], run=str(m.run), index=m.index,
                      point_sha256=p.sha256_json(m.entry['point']), window_index=window)
                 for window, m in _points(frame)]
        p.save(folder/'request.json', dict(members=members, shots=frame.members[0].shots,
            compiled_diagnostics=frame.compiled[2], sequence_index=index,
            submitted_at=p.now(), synthetic=False, parent_transaction=str(tx)))
        folders.append(folder); identities.append(members)
    p.save(tx/'request.json', dict(native_sequences=len(frames), frames=[str(v) for v in folders],
                                  synthetic=False, submitted_at=p.now()))
    started=time.monotonic(); outputs={}; saved_files=[]; last_markers={}
    with HardwareTask(broker.root, tx, 0, require_durable_save=True) as flight:
        try:
            for frame, folder in zip(frames, folders):
                broker._verify_submission(frame.members, frame.compiled)
                if broker.before_submit is not None:
                    broker.before_submit(broker, frame.members, frame.compiled, folder)
        except BaseException:
            flight.cancel_before_submission()
            raise
        task=submit([f.compiled[0] for f in frames], frames[0].compiled[1], frames[0].members[0].shots)
        task_id=task.hex()
        with broker.guard:
            broker.stats['native_tasks']+=1
            broker.stats['native_sequences']=broker.stats.get('native_sequences', 0)+len(frames)
        flight.submitted(task_id)
        p.save(tx/'inflight.json', dict(index=0, object_ref=task_id, status='submitted', native_sequences=len(frames)))
        for frame, folder in zip(frames, folders):
            p.save(folder/'inflight.json', dict(index=0, object_ref=task_id, status='submitted'))
            for m in frame.members:
                p.save(m.run/'inflight.json', dict(index=m.index, object_ref=task_id,
                    status='submitted; never auto-retry', parallel_transaction=str(folder)))
        result=get(task); flight.returned()
        returned=tx/'native-return.cloudpickle'
        with returned.open('xb') as handle:
            handle.write(pickle.dumps(result)); handle.flush(); os.fsync(handle.fileno())
        returned_hash=hashlib.sha256(returned.read_bytes()).hexdigest()
        p.save(tx/'native-return.json', dict(native_task_id=task_id, sha256=returned_hash,
                                             returned=True, demultiplexed=False))
        if not isinstance(result, (list, tuple)) or len(result)!=len(frames):
            raise ValueError('Returned native sequence count differs')
        arrays=[]
        # Validate the entire return before writing any original raw point.
        for frame, native_result in zip(frames, result):
            windows=frame.compiled[2].get('native_readout_windows_per_target', 1)
            if not isinstance(native_result, dict) or set(native_result)!={m.entry['qubit'] for m in frame.members}:
                raise ValueError('Returned native participants differ')
            frame_arrays={}
            for m in frame.members:
                iq=np.asarray(native_result[m.entry['qubit']], dtype=float)
                if iq.shape!=(m.shots, windows, 2) or not np.isfinite(iq).all():
                    raise ValueError('Native IQ shape or finite range differs')
                frame_arrays[m.entry['qubit']]=iq
            arrays.append(frame_arrays)
        pool=getattr(broker,'point_io_pool',None)
        writer=getattr(broker,'point_writer',save_member)
        for frame, folder, members, iq_arrays in zip(frames, folders, identities, arrays):
            def save_target(jobs):
                stored=[]
                # Reference windows for one qubit share a marker: preserve their order.
                for window,m,saved in jobs:
                    iq=iq_arrays[m.entry['qubit']][:,window:window+1,:]
                    writer(m,iq,folder,task_id)
                    _verify_saved_point(m,iq,folder,task_id,saved)
                    stored.append((m,folder))
                return stored
            jobs={}
            for (window,m),saved in zip(_points(frame),members):
                jobs.setdefault(str(m.run),[]).append((window,m,saved))
            stored=list(pool.map(save_target,jobs.values())) if pool else [save_target(v) for v in jobs.values()]
            for target in stored:
                for m,point_folder in target:
                    saved_files.extend([m.run/f'{m.index:05d}.npz',m.run/f'{m.index:05d}.point.json'])
                    last_markers[str(m.run)]=(m,point_folder)
            receipt=dict(native_task_id=task_id, members=members, parallel_width=len(frame.members),
                native_readout_windows_per_target=frame.compiled[2].get('native_readout_windows_per_target', 1),
                reference_context_matched=frame.compiled[2].get('reference_context_matched', False),
                all_members_raw_saved=True, physical_quality_verified=False, returned_at=p.now())
            p.save(folder/'result.json', receipt)
            p.save(folder/'inflight.json', dict(index=0, object_ref=task_id, status='saved', members=members))
            saved_files.extend(folder/name for name in ('request.json', 'inflight.json', 'result.json'))
            for m in frame.members:
                outputs[str(m.run), m.index]=iq_arrays[m.entry['qubit']]
        for m, folder in last_markers.values():
            marker=m.run/'inflight.json'; value=p.read(marker)
            if (value.get('index')!=m.index or value.get('object_ref')!=task_id
                    or value.get('parallel_transaction')!=str(folder) or value.get('status')!='saved'):
                raise ValueError('Saved chunk final marker differs')
            saved_files.append(marker)
        p.save(tx/'result.json', dict(native_task_id=task_id, native_sequences=len(frames),
            frames=[str(f) for f in folders], all_members_raw_saved=True, physical_quality_verified=False))
        p.save(tx/'inflight.json', dict(index=0, object_ref=task_id, status='saved', native_sequences=len(frames)))
        p.save(tx/'native-return.json', dict(native_task_id=task_id, sha256=returned_hash,
                                             returned=True, demultiplexed=True))
        saved_files.extend(tx/name for name in ('request.json', 'inflight.json', 'result.json',
                                                 'native-return.json', 'native-return.cloudpickle'))
        unique=list(dict.fromkeys(saved_files))
        if pool:list(pool.map(_sync_saved_file,unique))
        else:
            for path in unique:_sync_saved_file(path)
        flight.durably_saved(tx/'result.json')
    with broker.guard:
        broker.stats['returned_tasks']+=1
        broker.stats['returned_sequences']=broker.stats.get('returned_sequences', 0)+len(frames)
        broker.stats['saved_member_points']+=sum(len(v) for v in identities)
        broker.stats['width_counts_unit']='native_sequences'
        counts=broker.stats['parallel_width_counts']
        for frame in frames:
            key=str(len(frame.members)); counts[key]=counts.get(key, 0)+1
            broker.stats['max_parallel_width']=max(broker.stats['max_parallel_width'], len(frame.members))
        sizes=broker.stats.setdefault('chunk_size_counts', {})
        sizes[str(len(frames))]=sizes.get(str(len(frames)), 0)+1
        broker.stats['native_wall_seconds']+=time.monotonic()-started
    p.save(broker.batch/'parallel-hardware-status.json', broker.snapshot())
    return outputs


def _verify_saved_point(m,iq,folder,task_id,saved):
    raw=m.run/f'{m.index:05d}.npz';side=m.run/f'{m.index:05d}.point.json'
    meta=p.read(side);saved['raw_sha256']=meta['raw_file_sha256']
    if (meta['native_task_id']!=task_id or meta['parallel_qubit']!=m.entry['qubit']
            or meta['parallel_transaction']!=str(folder) or meta['index']!=m.index
            or meta['role']!=m.entry['point']['role'] or meta['coordinates']!=m.entry['point']['coordinates']
            or hashlib.sha256(raw.read_bytes()).hexdigest()!=saved['raw_sha256']):
        raise ValueError('Saved chunk point identity/checksum differs')
    with np.load(raw,allow_pickle=False) as archive:
        if set(archive.files)!={'iq'} or not np.array_equal(archive['iq'],iq):
            raise ValueError('Saved chunk raw data differs')
