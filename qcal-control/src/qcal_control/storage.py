"""Durable native acquisition records; no dependence on the model/agent package."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import tempfile
import time
import uuid
import numpy as np

_REPLACE_RETRY_DELAYS_S=(.01,.02,.04,.08,.16)


def now():return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _json_bytes(value):
    def encode(obj):
        if isinstance(obj,np.ndarray):return obj.tolist()
        if isinstance(obj,np.generic):return obj.item()
        raise TypeError(type(obj).__name__)
    return (json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2,default=encode)+'\n').encode('utf-8')


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=_json_bytes(value)
    fd,name=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        for attempt in range(len(_REPLACE_RETRY_DELAYS_S)+1):
            try:
                os.replace(name,path)
                break
            except OSError as exc:
                # Readers without FILE_SHARE_DELETE can briefly block a rename.
                # Retry only the atomic publication, never acquisition or writing.
                if (os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33)
                        or attempt==len(_REPLACE_RETRY_DELAYS_S)):
                    raise
                time.sleep(_REPLACE_RETRY_DELAYS_S[attempt])
    except BaseException as exc:
        try:Path(name).unlink(missing_ok=True)
        except OSError as cleanup:
            exc.add_note(f'Pending JSON cleanup failed for {name}: {cleanup}')
        raise
    else:Path(name).unlink(missing_ok=True)


class HardwareLock:
    """Same root .lock and one-byte Windows lock as legacy qmagent.storage.SessionLock."""
    def __init__(self,directory):
        self.handle=(Path(directory)/'.lock').open('a+b')
        try:
            if os.name=='nt':
                import msvcrt
                if self.handle.seek(0,os.SEEK_END)==0:self.handle.write(b'\0');self.handle.flush()
                self.handle.seek(0);msvcrt.locking(self.handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            self.handle.close();raise ValueError('hardware/session is locked by another process') from e
    def __enter__(self):return self
    def __exit__(self,*exc):
        if not self.handle.closed:
            if os.name=='nt':
                import msvcrt
                self.handle.seek(0);msvcrt.locking(self.handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.handle,fcntl.LOCK_UN)
            self.handle.close()


class RunStore:
    def __init__(self,directory):self.path=Path(directory)
    @classmethod
    def create(cls,parent,plan,devices,wiring):
        parent=Path(parent);parent.mkdir(parents=True,exist_ok=True)
        name=plan['experiment'].replace('.','-')+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
        folder=parent/name;folder.mkdir();(folder/'acquisitions').mkdir()
        write_json(folder/'plan.json',plan);write_json(folder/'snapshot.json',dict(devices=devices,wiring=wiring))
        write_json(folder/'run.json',dict(schema_version=1,kind='gate-control',experiment=plan['experiment'],
            created_at=now(),status='prepared',completed_points=0,expected_points=len(plan['points']),
            records=[],inflight=None,gate_verified=False,
            checksums={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('plan.json','snapshot.json')}))
        return cls(folder)
    def read(self):return read_json(self.path/'run.json')
    def update(self,**fields):
        s=self.read();s.update(fields);s['updated_at']=now();write_json(self.path/'run.json',s);return s
    def reserve_point(self,index):
        s=self.read()
        if s['inflight'] or s['status'] in ('uncertain','completed') or index!=s['completed_points']:
            raise ValueError('uncertain, completed or out-of-order point; refusing to resubmit')
        self.update(status='acquiring',inflight=dict(index=index,task_id=None,submitted_at=now(),state='submission_pending'))
    def append_task_receipt(self,index,task_id):
        """Fsync one immutable task ID before publishing mutable run/guard state.

        A receipt only proves the returned submission reference was recorded;
        it never proves completion or permits resubmission. Preserve any partial
        file on a write/fsync failure for explicit inspection, never overwrite it.
        """
        if type(index) is not int or index<0 or not isinstance(task_id,str) or not task_id.strip():
            raise ValueError('task receipt requires a nonnegative index and nonempty task_id')
        s=self.read();pending=s.get('inflight')
        if (s['status']!='acquiring' or index!=s['completed_points'] or not pending
                or pending['index']!=index or pending.get('task_id') is not None):
            raise ValueError('task receipt requires this exact pending submission')
        path=self.path/'acquisitions'/f'{index:04d}.native-task.json'
        receipt=dict(schema_version='native-task-receipt-v1',run=str(self.path.resolve()),
            index=index,task_id=task_id,submitted_at=now(),checksums=dict(s['checksums']),
            state='submitted_receipt_only',completion_confirmed=False)
        payload=_json_bytes(receipt)
        with path.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        return path
    def start_task(self,index,task_id):
        s=self.read();pending=s['inflight']
        if pending and (pending['index']!=index or pending.get('task_id') is not None):
            raise ValueError('uncertain native task already exists; refusing to resubmit')
        if s['status'] in ('uncertain','completed') or index!=s['completed_points']:
            raise ValueError('uncertain or invalid point; refusing to resubmit')
        self.update(status='acquiring',inflight=dict(index=index,task_id=task_id,submitted_at=now(),state='submitted'))
    def commit_point(self,index,raw,analysis):
        s=self.read()
        if index!=s['completed_points'] or not s['inflight'] or s['inflight']['index']!=index:
            raise ValueError('cannot overwrite or skip a raw point')
        path=self.path/'acquisitions'/f'{index:04d}.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,**{k:np.asarray(v) for k,v in raw.items()});f.flush();os.fsync(f.fileno())
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(path.with_suffix('.json'),dict(index=index,raw=path.name,sha256=digest,analysis=analysis,completed_at=now()))
        record=dict(index=index,raw=str(path.relative_to(self.path)),sha256=digest,analysis=analysis)
        self.update(completed_points=index+1,records=s['records']+[record],inflight=None,status='acquiring')
    def fail(self,message,uncertain=False):
        self.update(status='uncertain' if uncertain else 'failed',error=str(message),failed_at=now())

    def verify(self):
        s=self.read()
        for name,digest in s['checksums'].items():
            if hashlib.sha256((self.path/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('prepared plan/snapshot checksum mismatch: '+name)
        for record in s['records']:
            if hashlib.sha256((self.path/record['raw']).read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError('raw point checksum mismatch')
        return s
