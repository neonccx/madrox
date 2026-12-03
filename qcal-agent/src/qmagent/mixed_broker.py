"""Private file IPC for exclusive CZ points served by ONE existing SQ broker.

No daemon, SDK, root lock, Registry, remote call or guard manipulation lives here.
serve_one(handler) MUST be called by the root-lease owner at a saved SQ-point
boundary. The injected CZ handler is the sole native submitter/RunStore writer
and returns only after durable saving and safe guard release. This file alone
does not integrate or enable hardware sharing. There is no automatic replay.
"""
import hashlib
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import time
import threading
from uuid import UUID, uuid4


class QueueProtocolError(ValueError):
    """Inspect the original request; never interpret failure as replay permission."""


_HEARTBEAT_READ_RETRY_DELAYS_S = (.01, .02, .04)
_HEARTBEAT_MAX_BYTES = 65536
_HEARTBEAT_IO_LOCK_TIMEOUT_S = .5


@contextmanager
def _open_shared_heartbeat(path):
    """Only the mutable heartbeat: exact Win32 errors, FILE_SHARE_DELETE reader.

    ReadFile preserves ERROR_LOCK_VIOLATION too; CRT read would collapse it to
    errno13 without winerror. Normal immutable records retain their reader.
    """
    if os.name != 'nt':
        with Path(path).open('rb') as stream:
            yield stream
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    kernel.ReadFile.restype = wintypes.BOOL
    handle = kernel.CreateFileW(str(Path(path).resolve()), 0x80000000, 7, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    class Reader:
        def read(self, size=_HEARTBEAT_MAX_BYTES + 1):
            if type(size) is not int or not 0 <= size <= _HEARTBEAT_MAX_BYTES + 1:
                raise QueueProtocolError('bounded heartbeat read required')
            data = ctypes.create_string_buffer(size)
            count = wintypes.DWORD()
            if not kernel.ReadFile(handle, data, size, ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            return data.raw[:count.value]
    try:
        yield Reader()
    finally:
        kernel.CloseHandle(handle)


def _load_heartbeat(path):
    """Retry ONLY definite Windows sharing/byte-lock errors; never stale data."""
    for attempt in range(len(_HEARTBEAT_READ_RETRY_DELAYS_S) + 1):
        try:
            with _open_shared_heartbeat(path) as stream:
                raw = stream.read(_HEARTBEAT_MAX_BYTES + 1)
            if len(raw) > _HEARTBEAT_MAX_BYTES:
                raise QueueProtocolError('heartbeat exceeds bounded control-record size')
            return json.loads(raw.decode('utf-8-sig'))
        except OSError as exc:
            if (os.name != 'nt' or getattr(exc, 'winerror', None) not in (32, 33)
                    or attempt == len(_HEARTBEAT_READ_RETRY_DELAYS_S)):
                raise
            time.sleep(_HEARTBEAT_READ_RETRY_DELAYS_S[attempt])


def _load(path):
    # These are immutable queue records, never active hardware interlock files.
    with Path(path).open('r', encoding='utf-8-sig') as handle:
        return json.load(handle)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf8')


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _create(path, value):
    """fsync then atomic create, never overwrite a request or execution receipt."""
    path = Path(path)
    temporary = path.with_name('.pending-' + uuid4().hex)
    try:
        with temporary.open('xb') as handle:
            handle.write(_canonical(value) + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise QueueProtocolError('immutable record already exists: ' + path.name) from exc
    finally:
        # Only this publication's own temporary file, never a task/inflight file.
        temporary.unlink(missing_ok=True)


def _request_id(value):
    try:
        if str(UUID(value)) != value:
            raise ValueError('noncanonical UUID')
    except (ValueError, TypeError, AttributeError) as exc:
        raise QueueProtocolError('canonical request UUID required') from exc
    return value


def _process_token(pid):
    """OS process-creation identity, so a reused PID cannot become the owner."""
    if type(pid) is not int or pid <= 0:
        raise QueueProtocolError('invalid broker PID')
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            raise QueueProtocolError('broker process is unavailable')
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            code = wintypes.DWORD()
            if (not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times))
                    or not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259):
                raise QueueProtocolError('broker process has exited or cannot be identified')
            return str(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    try:
        stat = Path('/proc')/str(pid)/'stat'
        fields = stat.read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            raise QueueProtocolError('broker process has exited')
        return fields[19]
    except (OSError, IndexError) as exc:
        raise QueueProtocolError('cannot verify broker process creation identity') from exc


def _owner(root, epoch, *, live=False):
    descriptor = _load(Path(root)/'owner.json')
    if descriptor.get('owner_epoch') != epoch or descriptor.get('schema_version') != 'mixed-broker-owner-v1':
        raise QueueProtocolError('broker epoch/protocol changed; never automatically requeue')
    if live:
        if (Path(root)/'closed.json').exists():
            raise QueueProtocolError('broker is closed; keep original request, never replay')
        if _process_token(descriptor['pid']) != descriptor.get('process_token'):
            raise QueueProtocolError('broker process identity changed')
        heartbeat = _load_heartbeat(Path(root)/'heartbeat.json')
        # IO retries grant no lease extension. Recheck authority after the read,
        # and compute age from the saved timestamp against the CURRENT clock.
        if ((Path(root)/'closed.json').exists() or _load(Path(root)/'owner.json') != descriptor
                or _process_token(descriptor['pid']) != descriptor.get('process_token')):
            raise QueueProtocolError('broker closed or owner identity changed during heartbeat read')
        ttl = descriptor.get('heartbeat_ttl_s')
        stamp = heartbeat.get('at_unix') if isinstance(heartbeat, dict) else None
        if (type(ttl) not in (int, float) or not math.isfinite(ttl) or not 5 <= ttl <= 300
                or type(stamp) not in (int, float) or not math.isfinite(stamp)):
            raise QueueProtocolError('broker heartbeat timestamp/TTL is malformed')
        age = time.time()-stamp
        if (heartbeat.get('owner_epoch') != epoch or heartbeat.get('pid') != descriptor['pid']
                or heartbeat.get('process_token') != descriptor['process_token']
                or heartbeat.get('root_lease_open') is not True or not -2 <= age <= ttl):
            raise QueueProtocolError('broker heartbeat/lease evidence is stale; never replay')
    return descriptor


def _validate(request, project_root):
    """Read saved input files only. Full native authorization stays in CZ handler."""
    required = {'schema_version', 'run', 'index', 'checksums', 'point_sha256',
                'qubits', 'coupler', 'shots', 'native_options', 'execution_mode'}
    if set(request) != required or request['schema_version'] != 'cz-broker-point-v1':
        raise QueueProtocolError('canonical cz-broker-point-v1 fields required')
    if request['execution_mode'] != 'exclusive_interleaved':
        raise QueueProtocolError('only exclusive_interleaved is implemented')
    run = Path(request['run'])
    allowed = Path(project_root).resolve()/'data/gate-calibrations'
    if not run.is_absolute() or run.resolve() != run or not run.is_relative_to(allowed) or run == allowed:
        raise QueueProtocolError('run must be confined to project data/gate-calibrations')
    index = request['index']
    if type(index) is not int or index < 0:
        raise QueueProtocolError('nonnegative integer point index required')
    if type(request['shots']) is not int or not 256 <= request['shots'] <= 1000:
        raise QueueProtocolError('shots outside existing broker range 256..1000')
    options = request['native_options']
    if (not isinstance(options, dict) or set(options) != {'correctX', 'correctZ'}
            or any(type(v) is not bool or v for v in options.values())):
        raise QueueProtocolError('CZ requires explicit correctX=False and correctZ=False')
    checksums = request['checksums']
    if not isinstance(checksums, dict) or set(checksums) != {'plan.json', 'snapshot.json'}:
        raise QueueProtocolError('checksums require plan.json and snapshot.json only')
    for name, digest in checksums.items():
        if not isinstance(digest, str) or len(digest) != 64 or _hash_file(run/name) != digest:
            raise QueueProtocolError('source checksum differs: ' + name)
    plan = _load(run/'plan.json')
    points = [p for p in plan['points'] if p.get('index') == index]
    if len(points) != 1 or hashlib.sha256(_canonical(points[0])).hexdigest() != request['point_sha256']:
        raise QueueProtocolError('exact source point checksum/index differs')
    if (plan['qubits'] != request['qubits'] or len(request['qubits']) != 2
            or len(set(request['qubits'])) != 2 or plan['shots'] != request['shots']):
        raise QueueProtocolError('source qubits/shots differ')
    coupler = plan.get('coupler') or plan.get('context_coupler') or (plan.get('cz') or {}).get('coupler')
    if coupler != request['coupler']:
        raise QueueProtocolError('source coupler differs')
    return run


def _verify_receipt(request, receipt):
    """Bind saved reply to the immutable request and original RunStore artifacts.

    CZ bridge additionally validates full RunStore/native shape and finite IQ.
    A saved reply is not a claim that the calibration or gate quality passed.
    """
    if (not isinstance(receipt, dict) or receipt.get('status') != 'saved'
            or receipt.get('run') != request['run'] or receipt.get('index') != request['index']
            or receipt.get('execution_mode') != 'exclusive_interleaved'
            or not isinstance(receipt.get('task_id'), str) or not receipt['task_id']):
        raise QueueProtocolError('saved receipt identity differs')
    run = Path(request['run']); index = request['index']
    raw = run/'acquisitions'/f'{index:04d}.npz'
    sidecar = _load(raw.with_suffix('.json'))
    task = _load(raw.with_suffix('.native-task.json'))
    state = _load(run/'run.json')
    records = [r for r in state['records'] if r.get('index') == index]
    digest = _hash_file(raw)
    if (len(records) != 1 or records[0].get('sha256') != digest
            or receipt.get('raw_sha256') != digest or sidecar.get('sha256') != digest
            or sidecar.get('index') != index or sidecar.get('raw') != raw.name
            or records[0].get('raw') != str(raw.relative_to(run))
            or records[0].get('analysis', {}).get('native_task_id') != receipt['task_id']
            or sidecar.get('analysis', {}).get('native_task_id') != receipt['task_id']
            or task.get('task_id') != receipt['task_id'] or task.get('index') != index
            or task.get('checksums') != request['checksums']
            or task.get('run') != str(run.resolve()) or state.get('checksums') != request['checksums']
            or state.get('completed_points', 0) < index+1 or state.get('inflight') is not None):
        raise QueueProtocolError('saved RunStore/task/raw checksum or identity differs')
    return receipt


class FileQueueService:
    """Endpoint owned by the existing broker; no thread/daemon or hardware call.

    Constructor does NOT acquire a root lease; caller must already own it before
    serving. Epoch/PID identify the owner, not authentication or proof of liveness.
    Keep the spool private. The worker publishes its path/epoch in its manifest.
    """
    def __init__(self, queue_root, *, owner_epoch, project_root, root_lease, heartbeat_ttl_s=30.):
        if not isinstance(owner_epoch, str) or not owner_epoch:
            raise QueueProtocolError('owner epoch required')
        self.root = Path(queue_root).resolve()
        self.project_root = Path(project_root).resolve()
        self.owner_epoch = owner_epoch
        self.root_lease = root_lease
        self._check_lease()
        if type(heartbeat_ttl_s) not in (int, float) or not 5 <= heartbeat_ttl_s <= 300:
            raise QueueProtocolError('heartbeat TTL must be 5..300 seconds')
        self.owner_path = self.root/'owner.json'
        self.root.mkdir(parents=True, exist_ok=True)
        self._serving = False
        self._closed = threading.Event()
        self._heartbeat_error = None
        self._heartbeat_io_lock = threading.Lock()
        descriptor = dict(schema_version='mixed-broker-owner-v1', owner_epoch=owner_epoch,
            pid=os.getpid(), process_token=_process_token(os.getpid()),
            root_lease_path=str(self.project_root/'.lock'), heartbeat_ttl_s=heartbeat_ttl_s,
            project_root=str(self.project_root), execution_mode='exclusive_interleaved')
        if self.owner_path.exists():
            if _owner(self.root, owner_epoch) != descriptor:
                raise QueueProtocolError('existing broker owner differs')
        else:
            _create(self.owner_path, descriptor)
        if (self.root/'closed.json').exists():
            raise QueueProtocolError('closed broker epoch cannot be restarted')
        self._descriptor = descriptor
        self._heartbeat()
        self._thread = threading.Thread(target=self._pulse, name='mixed-broker-heartbeat', daemon=True)
        self._thread.start()

    def _check_lease(self):
        handle = getattr(self.root_lease, 'handle', None)
        if (handle is None or handle.closed or Path(handle.name).resolve() != self.project_root/'.lock'):
            raise QueueProtocolError('open actual project root lease required')
        try:
            os.fstat(handle.fileno())
        except (OSError, ValueError) as exc:
            raise QueueProtocolError('project root lease handle is no longer open') from exc

    @contextmanager
    def _heartbeat_io(self):
        # Serialize this service's publisher and its own admission read. Shared
        # delete access alone does NOT guarantee MoveFileEx replace succeeds on
        # Windows. A timeout fails closed, never authorizes cached admission.
        if not self._heartbeat_io_lock.acquire(timeout=_HEARTBEAT_IO_LOCK_TIMEOUT_S):
            raise QueueProtocolError('broker heartbeat IO coordination timed out')
        try:
            yield
        finally:
            self._heartbeat_io_lock.release()

    def _heartbeat(self):
        from qcal_control.storage import write_json
        with self._heartbeat_io():
            self._check_lease()
            write_json(self.root/'heartbeat.json', dict(owner_epoch=self.owner_epoch,
                pid=os.getpid(), process_token=self._descriptor['process_token'],
                root_lease_open=True, at_unix=time.time()))

    def _pulse(self):
        while not self._closed.wait(1.):
            try:
                self._heartbeat()
            except BaseException as exc:
                self._heartbeat_error = exc
                return

    def close(self):
        """Stop admission; preserve every request/claim/receipt and caller's lease."""
        if self._closed.is_set():
            return
        if self._serving:
            raise QueueProtocolError('cannot close while a CZ handler is active')
        self._closed.set()
        self._thread.join(timeout=5.)
        _create(self.root/'closed.json', dict(owner_epoch=self.owner_epoch, pid=os.getpid(),
            closed_at_unix=time.time(), pending_requests_preserved=True))

    def pending(self):
        self._check_lease()
        with self._heartbeat_io():
            if self._heartbeat_error is not None:
                raise QueueProtocolError('broker heartbeat failed') from self._heartbeat_error
            _owner(self.root, self.owner_epoch, live=True)
        requests = [p for p in self.root.glob('requests/*/request.json') if not (p.parent/'claim').exists()]
        return [p.parent.name for p in sorted(requests, key=lambda p: (p.stat().st_mtime_ns, str(p)))]

    def serve_one(self, handler):
        """handler(cz_request)->saved receipt; synchronous at one SQ-point boundary.

        Unknown native/save failure propagates to the sole broker's fatal path.
        A claim is never automatically replayed, even if no task ID was saved.
        """
        if self._serving:
            raise QueueProtocolError('service cannot dispatch reentrantly')
        pending = self.pending()
        if not pending:
            return False
        request_id = _request_id(pending[0])
        folder = self.root/'requests'/request_id
        envelope = _load(folder/'request.json')
        if envelope['owner_epoch'] != self.owner_epoch or envelope['request_id'] != request_id:
            raise QueueProtocolError('request owner/identity differs')
        try:
            (folder/'claim').mkdir()
        except FileExistsError as exc:
            raise QueueProtocolError('already claimed; never replay') from exc
        _create(folder/'claimed.json', dict(owner_epoch=self.owner_epoch, request_id=request_id))
        self._serving = True
        try:
            request = envelope['request']
            _validate(request, self.project_root)
            receipt = handler(request)
            _validate(request, self.project_root)
            _verify_receipt(request, receipt)
            _create(folder/'saved.json', dict(owner_epoch=self.owner_epoch,
                request_id=request_id, receipt=receipt))
        except BaseException as exc:
            # No second invocation, cancellation, queue deletion or guard clearing.
            try:
                _create(folder/'failed.json', dict(owner_epoch=self.owner_epoch, request_id=request_id,
                    error_type=type(exc).__name__, message=str(exc), hardware_replayed=False))
            except Exception as diagnostic:
                exc.add_note('Failed to persist IPC failure; original claim remains unresolved: ' + str(diagnostic))
            raise
        finally:
            self._serving = False
        return True


class FileQueueClient:
    """CZ submit_point callable; returns saved metadata, never raw IQ or Sequence."""
    def __init__(self, queue_root, *, owner_epoch, timeout=120., poll_interval=.1):
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0
                or type(poll_interval) not in (int, float) or not math.isfinite(poll_interval)
                or not 0 < poll_interval <= 1):
            raise ValueError('finite timeout>=0 and poll_interval in (0,1] required')
        self.root = Path(queue_root).resolve()
        self.owner_epoch = owner_epoch
        self.timeout, self.poll_interval = timeout, poll_interval

    def enqueue_point(self, request):
        owner = _owner(self.root, self.owner_epoch, live=True)
        _validate(request, owner['project_root'])
        request_id = str(uuid4())
        # One source run/index can be enqueued only ONCE in this owner epoch.
        # Crash after this reservation is unresolved, not permission to resubmit.
        reservations = self.root/'point-reservations'
        reservations.mkdir(exist_ok=True)
        key = hashlib.sha256(_canonical([request['run'], request['index']])).hexdigest()
        _create(reservations/(key+'.json'), dict(request_id=request_id, owner_epoch=self.owner_epoch))
        folder = self.root/'requests'/request_id
        folder.mkdir(parents=True)
        _create(folder/'request.json', dict(schema_version='mixed-broker-envelope-v1',
            owner_epoch=self.owner_epoch, request_id=request_id, request=request))
        return request_id

    def status(self, request_id):
        _owner(self.root, self.owner_epoch)
        folder = self.root/'requests'/_request_id(request_id)
        envelope = _load(folder/'request.json')
        if envelope['request_id'] != request_id or envelope['owner_epoch'] != self.owner_epoch:
            raise QueueProtocolError('request identity/epoch differs')
        for state in ('saved', 'failed', 'claimed'):
            path = folder/(state+'.json')
            if path.is_file():
                value = _load(path)
                if value['owner_epoch'] != self.owner_epoch or value['request_id'] != request_id:
                    raise QueueProtocolError('response identity/epoch differs')
                return dict(state=state, **value)
        return dict(state='claim_uncertain' if (folder/'claim').exists() else 'pending')

    def wait_saved(self, request_id):
        deadline = time.monotonic()+self.timeout
        while True:
            value = self.status(request_id)
            if value['state'] == 'saved':
                request = _load(self.root/'requests'/request_id/'request.json')['request']
                _validate(request, _owner(self.root, self.owner_epoch)['project_root'])
                return _verify_receipt(request, value['receipt'])
            if value['state'] == 'failed':
                raise QueueProtocolError('broker request failed; inspect original, never replay: ' + value['message'])
            _owner(self.root, self.owner_epoch, live=True)
            if time.monotonic() >= deadline:
                raise TimeoutError('CZ request still pending/claimed; inspect SAME request, never replay: ' + request_id)
            time.sleep(min(self.poll_interval, max(0., deadline-time.monotonic())))

    def submit_point(self, request):
        return self.wait_saved(self.enqueue_point(request))
