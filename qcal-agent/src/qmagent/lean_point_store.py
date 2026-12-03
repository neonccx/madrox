"""Write each measured point and its final metadata once, without compression."""
from pathlib import Path
import hashlib
import io
import numpy as np

from . import lab_pipeline as p


def save_member_once(member, iq, transaction, task_id):
    """Same numeric/sidecar contract; native_chunks still reads back and syncs."""
    iq=np.asarray(iq)
    if iq.shape!=(member.shots,1,2) or not np.isfinite(iq).all():
        raise ValueError('Malformed measured point')
    raw=member.run/f'{member.index:05d}.npz'
    side=member.run/f'{member.index:05d}.point.json'
    if raw.exists() or side.exists():raise ValueError('Refuse to overwrite a measured point')
    payload=io.BytesIO()
    np.savez(payload,iq=iq)
    data=payload.getvalue()
    temporary=raw.with_suffix('.npz.tmp')
    with temporary.open('xb') as stream:stream.write(data)
    temporary.replace(raw)
    point=member.entry['point']
    p.save(side,dict(index=member.index,role=point['role'],coordinates=point['coordinates'],
        raw_file=raw.name,raw_file_sha256=hashlib.sha256(data).hexdigest(),
        selected_window=-1,mean_iq=iq[:,-1,:].mean(axis=0).tolist(),shots=member.shots,
        saved_at=p.now(),parallel_qubit=member.entry['qubit'],parallel_transaction=str(transaction),
        native_task_id=task_id))
    p.save(member.run/'inflight.json',dict(index=member.index,object_ref=task_id,
        status='saved',parallel_transaction=str(transaction)))
