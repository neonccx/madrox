"""Workbench admission and fresh native adapters, without startup discovery.

SQ accepts qubits, canonical experiments, calibrate and simulation. Calibration
uses the existing workspace policy; diagnostics never interpret arbitrary text.
Parallel SQ accepts complete route labels only and runs a fresh managed worker.
CZ primitive accepts experiment, two qubits, a saved profile, scan and shots.
CZ mode=calibrate accepts explicit couplers, coarse and optional map_bounds;
it prepares a NEW model-guided native batch and runs its existing CLI worker.
Only shape/scan validation is possible before approval; native plan, profile,
wiring, interlocks and authorization are checked again by the existing backend.
No resume, profile editing, mixed SQ/CZ, shell text or external stop is exposed.
Returned acquisition receipts are never calibration acceptance decisions.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import errno
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time


ROUTES = {'R1': 'ADC_LQ 4140', 'R2': 'ADC_LQ 4160',
          'R3': 'ADC_LQ 4180', 'R4': 'ADC_LQ 4200'}
CZ_SCANS = {
    'pair.cz_phase': {'phases_rad', 'phase_reference_protocol'},
    'pair.cz_local_phase': {'phases_rad', 'phase_reference_protocol'},
    'pair.cz_diabatic_map': {'amplitudes', 'durations_ns', 'gate_z_amplitudes',
                             'gate_z_qubit', 'low_qubit', 'repetitions'},
    'pair.cz_validate': {'phases_rad', 'phase_reference_protocol', 'point_budget'},
}
POINTERS = ('active_parallel_batch', 'active_fresh_batch', 'current_batch',
            'current_cz_campaign', 'current_cz_collection', 'workbench_cz_batch',
            'workbench_parallel_batch')
IDLE = {'prepared', 'preflight_complete', 'completed', 'stopped', 'stopped_by_user',
        'failed', 'launch_failed', 'batch_attempted', 'needs_review', 'calibration_succeeded'}
TERMINAL = IDLE - {'prepared', 'preflight_complete'}
RESULT_FIELDS = {'status', 'gate_verified', 'calibration_success', 'calibration_status',
                 'hardware_acquisition_submitted', 'hardware_acquired', 'preflight_passed',
                 'completed_points', 'expected_points', 'target_count', 'worker_count',
                 'terminal', 'counts'}


def capabilities() -> dict:
    """JSON contract for parent planning, not a claim hardware is available."""
    from .natural_requests import ALIASES
    return {
        'sq': {'required': ['qubits'], 'experiments': list(ALIASES),
               'optional': {'experiments': [], 'calibrate': False, 'simulation': False,
                            'parameters': {}, 'scan': {}, 'shots': 'optional integer 256..10000'},
               'controls': 'parameters, scan and shots use natural_requests.validate_request; unsupported keys and nonnumeric values rejected; native limits checked by existing execution.',
               'calibrate': 'Full existing workspace calibration; experiments must be empty. Native calibration uses the configured existing policy.'},
        'parallel_sq': {'required': ['routes'], 'routes': dict(ROUTES),
                        'scope': 'Fresh full calibration on complete selected routes; existing worker may use its configured model. No simulation or resume.'},
        'cz': {'modes': ['primitive', 'calibrate'],
               'required': ['experiment', 'qubits', 'profile'],
               'optional': {'scan': {}, 'shots': 256},
               'experiments': {key: sorted(value) for key, value in CZ_SCANS.items()},
               'scope': 'Omitted mode means primitive: fresh native gate run using an enabled saved profile matching the ordered pair.',
               'calibrate': {'required': ['mode=calibrate', 'couplers'],
                             'optional': {'coarse': False, 'map_bounds': None},
                             'couplers': '1..64 distinct cN_N identifiers; the entire requested set must have supported saved SQ inputs.',
                             'map_bounds': 'Optional object keyed only by selected couplers, each containing amplitude_limits and/or duration_limits_ns: two finite increasing numbers. Native preparation intersects these with declared physical limits.',
                             'scope': 'Existing run_cz_batch.prepare_batch + fresh CLI run; fixed existing gpt-6.1-sol model and root/qcal-agent/.qcal-home configuration; saved SQ inventory required. Existing CZ workflow publishes new profiles/evidence. No resume/replay or existing request paths.'},
               'validation': 'Unknown keys rejected; distinct qubits; profile identifier; finite bounded scan arrays; shots 256..1000. Native plan and physical limits checked at execution.'},
        'mixed_sq_cz': False,
        'acceptance': 'not_evaluated; inspect saved native evidence',
    }


def _qubits(value, *, pair=False):
    if (not isinstance(value, list) or not 1 <= len(value) <= 64
            or any(not isinstance(item, str) or not re.fullmatch(r'q\d{1,2}_\d{1,2}', item) for item in value)
            or len(set(value)) != len(value) or (pair and len(value) != 2)):
        raise ValueError('distinct valid qubits required')
    return list(value)


def validate_spec(kind: str, spec: dict) -> dict:
    """Pure structural validation for the parent's pre-approval boundary."""
    if not isinstance(spec, dict):
        raise ValueError('spec must be an object')
    if kind == 'sq':
        if set(spec) - {'qubits', 'experiments', 'calibrate', 'simulation', 'parameters', 'scan', 'shots'}:
            raise ValueError('unsupported SQ fields')
        for name in ('calibrate', 'simulation'):
            if type(spec.get(name, False)) is not bool:
                raise ValueError(name + ' must be boolean')
        calibrate = spec.get('calibrate', False)
        if calibrate and spec.get('experiments'):
            raise ValueError('calibrate requires empty experiments')
        from .natural_requests import validate_request
        try:
            request = validate_request(dict(action='calibrate' if calibrate else 'measure',
                qubits=_qubits(spec.get('qubits')), experiments=spec.get('experiments', []),
                **{key: spec[key] for key in ('parameters', 'scan', 'shots') if key in spec}))
        except (TypeError, KeyError) as exc:
            raise ValueError('invalid SQ request') from exc
        controls = {key: json.loads(json.dumps(request[key])) for key in ('parameters', 'scan', 'shots')
                    if key in spec and key in request}
        if 'shots' in spec and 'shots' not in request:
            raise ValueError('shots must be an explicit integer')
        return dict(qubits=request['qubits'], experiments=list(request['experiments']),
                    calibrate=calibrate, simulation=spec.get('simulation', False), **controls)
    if kind == 'parallel_sq':
        labels = spec.get('routes')
        if (set(spec) != {'routes'} or not isinstance(labels, list) or not labels
                or any(not isinstance(label, str) or label not in ROUTES for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError('routes must be distinct labels R1..R4')
        return {'routes': list(labels)}
    if kind != 'cz':
        raise ValueError('unsupported experiment kind; mixed SQ/CZ is unavailable')
    if spec.get('mode') == 'calibrate':
        if set(spec) - {'mode', 'couplers', 'coarse', 'map_bounds'}:
            raise ValueError('unsupported CZ calibration fields; no resume or existing request')
        couplers = spec.get('couplers')
        if (not isinstance(couplers, list) or not 1 <= len(couplers) <= 64
                or any(not isinstance(name, str) or not re.fullmatch(r'c\d{1,2}_\d{1,2}', name) for name in couplers)
                or len(set(couplers)) != len(couplers)):
            raise ValueError('distinct explicit couplers required')
        if type(spec.get('coarse', False)) is not bool:
            raise ValueError('coarse must be boolean')
        bounds = spec.get('map_bounds')
        if bounds is not None:
            if not isinstance(bounds, dict) or set(bounds) - set(couplers):
                raise ValueError('map_bounds must be keyed by selected couplers')
            for limits in bounds.values():
                if not isinstance(limits, dict) or set(limits) - {'amplitude_limits', 'duration_limits_ns'}:
                    raise ValueError('unsupported map bounds')
                for key, values in limits.items():
                    if (not isinstance(values, list) or len(values) != 2
                            or any(type(number) not in (int, float) or not math.isfinite(number) for number in values)
                            or values[0] >= values[1] or (key == 'duration_limits_ns' and values[0] <= 0)):
                        raise ValueError('map bounds require two finite increasing limits; durations positive')
        return dict(mode='calibrate', couplers=list(couplers), coarse=spec.get('coarse', False),
                    map_bounds=json.loads(json.dumps(bounds)))
    if spec.get('mode', 'primitive') != 'primitive':
        raise ValueError('unsupported CZ mode')
    if set(spec) - {'mode', 'experiment', 'qubits', 'profile', 'scan', 'shots'}:
        raise ValueError('unsupported CZ fields; existing session replay is unavailable')
    experiment = spec.get('experiment')
    if not isinstance(experiment, str) or experiment not in CZ_SCANS:
        raise ValueError('unsupported CZ primitive')
    qubits = _qubits(spec.get('qubits'), pair=True)
    profile = spec.get('profile')
    if not isinstance(profile, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', profile):
        raise ValueError('invalid saved profile identifier')
    shots = spec.get('shots', 256)
    if type(shots) is not int or not 256 <= shots <= 1000:
        raise ValueError('shots must be an integer in 256..1000')
    scan = spec.get('scan', {})
    if not isinstance(scan, dict) or set(scan) - CZ_SCANS[experiment]:
        raise ValueError('unsupported CZ scan fields')
    for key, value in scan.items():
        if key in {'gate_z_qubit', 'low_qubit'}:
            if value not in qubits:
                raise ValueError(key + ' must identify a selected qubit')
        elif key == 'phase_reference_protocol':
            if value not in ('matched_gate_off_v1', 'matched_gate_zero_off_v2'):
                raise ValueError('unsupported phase reference protocol')
        elif key == 'point_budget':
            if type(value) is not int or not 1 <= value <= 512:
                raise ValueError(key + ' must be an integer in 1..512')
            if key == 'point_budget' and value != 512:
                raise ValueError('workbench point_budget is limited to 512')
        elif (not isinstance(value, list) or not 1 <= len(value) <= 512
              or any(type(number) not in (int, float) or not math.isfinite(number) for number in value)):
            raise ValueError(key + ' requires 1..512 finite numbers')
        if key == 'repetitions' and any(type(number) is not int or not 1 <= number <= 64 for number in value):
            raise ValueError('repetitions requires integers in 1..64')
    return dict(experiment=experiment, qubits=qubits, profile=profile,
                scan=json.loads(json.dumps(scan)), shots=shots)


def _pid_alive(pid):
    """Tri-state liveness; never send a signal on Windows."""
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        return None
    if os.name == 'nt':
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        return None


def _lock_busy(path):
    """Probe SessionLock/HardwareLock protocol without creating/extending files.

    qcal_control.storage.HardwareLock and qmagent.storage.SessionLock both use
    flock on POSIX and a nonblocking byte-zero lock on Windows. Constructors
    write empty Windows locks, so snapshot deliberately uses r+b on existing,
    nonempty files instead. Unknown/invalid probes block admission.
    """
    try:
        with path.open('r+b') as stream:
            if os.name == 'nt':
                import msvcrt
                if path.stat().st_size < 1:
                    return None
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream, fcntl.LOCK_UN)
        return False
    except OSError as exc:
        return True if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) else None


def _read(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError('metadata exceeds local read limit')
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('metadata must be an object')
    return value


def _result(value):
    if not isinstance(value, dict):
        return {'status': 'unknown'}
    return {key: item for key, item in value.items() if key in RESULT_FIELDS
            and (item is None or type(item) in (str, int, float, bool)
                 or (key == 'counts' and isinstance(item, dict)
                     and all(isinstance(label, str) and len(label) < 80 and type(count) is int
                             for label, count in item.items())))}


@contextmanager
def _stop_listener(stop, callback):
    finished = threading.Event()
    def listen():
        while not finished.wait(.05):
            if stop.is_set():
                callback()
                return
    listener = threading.Thread(target=listen, name='workbench-stop', daemon=True)
    listener.start()
    try:
        if stop.is_set():
            callback()
        yield
    finally:
        finished.set()
        listener.join()


class ExperimentTools:
    def __init__(self, root: Path, home: Path):
        self.root = Path(root).resolve()
        self.home = Path(home).resolve()
        self._admission = threading.Lock()

    def validate_spec(self, kind, spec):
        return validate_spec(kind, spec)

    def _path(self, value, parent=None):
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError('invalid local metadata path')
        path = Path(value)
        if not path.is_absolute():
            path = self.root / path
        path = path.resolve()
        allowed = [parent] if parent is not None else [self.root / 'runtime', self.root / 'data', self.root / 'qcal-agent/data']
        if not any(path.is_relative_to(base) and path != base for base in allowed):
            raise ValueError('path outside permitted experiment data')
        return path

    def snapshot(self) -> dict:
        return self._snapshot()

    def _snapshot(self, owned_lock=None):
        reasons, campaigns = [], []
        runtime = self.root / 'runtime'
        for name in ('hardware_inflight.json', 'gate_inflight.json'):
            if os.path.lexists(runtime / name):
                reasons.append(name + ': unresolved or unknown hardware state')
        locks = {self.root / '.lock', runtime / '.lock'}
        for name in ('parallel-agent-worker', 'cz-agent-worker', 'workbench-experiment-worker'):
            locks.add(runtime / name / '.lock')
        try:
            locks.update((runtime / 'batch-workers').glob('*/.lock'))
        except OSError:
            reasons.append('worker leases: unknown')
        for name in POINTERS:
            for pointer in (runtime / (name + '.json'), self.root / (name + '.json')):
                if not os.path.lexists(pointer):
                    continue
                row = {'kind': name, 'pointer': str(pointer)}
                campaigns.append(row)
                visited = {}
                def assess(path, depth=0):
                    if path in visited:
                        return visited[path]
                    if depth > 5:
                        raise ValueError('metadata nesting limit')
                    visited[path] = False
                    if path.is_symlink() or not path.resolve().is_relative_to(self.root):
                        raise ValueError('invalid pointer path')
                    info = _read(path)
                    status = info.get('status')
                    if status is not None and not isinstance(status, str):
                        raise ValueError('invalid status')
                    if isinstance(status, str):
                        row['status'] = status[:80]
                    known = False
                    dead = True
                    for key in ('pid', 'worker_pid'):
                        if info.get(key) is None:
                            continue
                        known = True
                        alive = _pid_alive(info[key])
                        dead = dead and alive is False
                        if alive is not False:
                            reasons.append(name + (': live worker' if alive else ': unknown worker liveness'))
                    linked = False
                    children_terminal = True
                    for key in ('job', 'request', 'batch'):
                        if info.get(key) is None:
                            continue
                        target = self._path(info[key])
                        if key == 'batch':
                            locks.add(target / '.lock')
                            target = target / 'batch.json'
                        else:
                            locks.add(target.parent / '.lock')
                        linked = True
                        children_terminal = assess(target, depth + 1) and children_terminal
                    resolved_pointer = (depth == 0 and status in {'dispatched', 'running'}
                                        and known and dead and linked and children_terminal)
                    if status not in IDLE and not resolved_pointer and (status is not None or not linked):
                        reasons.append(name + ': unknown or unfinished campaign state')
                    if not known and not linked and (status is None or depth == 0):
                        raise ValueError('missing state')
                    visited[path] = status in TERMINAL or resolved_pointer
                    return visited[path]
                try:
                    assess(pointer)
                except (OSError, ValueError, TypeError, KeyError, RecursionError):
                    reasons.append(name + ': unknown metadata')
        for lock in sorted(locks):
            if lock == owned_lock:
                continue
            if not os.path.lexists(lock):
                continue
            if lock.is_symlink() or not lock.resolve().is_relative_to(self.root):
                reasons.append('worker lease: unknown path')
                continue
            state = _lock_busy(lock)
            if state is not False:
                reasons.append(str(lock.relative_to(self.root)) + (': locked' if state else ': unknown lock'))
        return dict(busy=bool(reasons), reasons=list(dict.fromkeys(reasons)), campaigns=campaigns)

    def execute(self, task: dict, stop: threading.Event, emit: callable) -> dict:
        if not isinstance(task, dict) or not isinstance(task.get('id'), str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', task['id']):
            raise ValueError('invalid task id')
        spec = validate_spec(task.get('kind'), task.get('spec'))
        if task['kind'] == 'sq' and spec['simulation']:
            if stop.is_set():
                return dict(status='stopped', acceptance='not_evaluated', synthetic=True)
            emit('Explicit simulated experiment dispatched', synthetic=True)
            return self._save_receipt(self._execute_sq(spec, stop, emit))
        if not self._admission.acquire(blocking=False):
            raise ValueError('hardware busy: workbench task already executing')
        try:
            state = self.snapshot()
            if state['busy']:
                raise ValueError('hardware busy: ' + '; '.join(state['reasons']))
            if stop.is_set():
                return dict(status='stopped', acceptance='not_evaluated')
            from qcal_control.storage import HardwareLock
            lease = self.root / 'runtime/workbench-experiment-worker'
            lease.mkdir(parents=True, exist_ok=True)
            try:
                lock = HardwareLock(lease)
            except ValueError as exc:
                raise ValueError('hardware busy: workbench scheduling lease') from exc
            with lock:
                self._require_available()
                from qcal_control.interlocks import require_idle
                require_idle(self.root, scan_legacy=True)
                emit('Validated experiment dispatched', kind=task['kind'])
                adapter = {'sq': self._execute_sq, 'parallel_sq': self._execute_parallel,
                           'cz': self._execute_cz}[task['kind']]
                return self._save_receipt(adapter(spec, stop, emit))
        finally:
            self._admission.release()

    def _save_receipt(self, result):
        from .storage import atomic_json
        from uuid import uuid4
        folder = self.root / 'runtime/workbench-results' / uuid4().hex
        folder.mkdir(parents=True, exist_ok=False)
        images = []
        for artifact in result.get('artifacts', []):
            if isinstance(artifact, dict) and artifact.get('image_path'):
                images.append(self._path(artifact['image_path']).relative_to(self.root).as_posix())
        result = dict(result, image_paths=images, result_path=str(folder / 'result.json'))
        atomic_json(folder / 'result.json', result)
        return result

    def _require_available(self):
        state = self._snapshot(self.root / 'runtime/workbench-experiment-worker/.lock')
        if state['busy']:
            raise ValueError('hardware busy: ' + '; '.join(state['reasons']))

    def _worker_progress(self, record, emit, *, manifest=None, field='job'):
        event = {field: str(record)}
        try:
            saved = _read(record)
            event.update(_result(saved))
            state = _read(manifest) if manifest is not None else saved
            rows = state.get('qubits', state.get('targets', []))
            active = []
            counts = {}
            if isinstance(rows, list):
                for row in rows[:64]:
                    if not isinstance(row, dict):
                        continue
                    status = row.get('status')
                    if not isinstance(status, str) or not re.fullmatch(r'[a-z_]{1,64}', status):
                        continue
                    counts[status] = counts.get(status, 0) + 1
                    name = row.get('qubit', row.get('coupler'))
                    if (status in {'running', 'acquiring', 'waiting_model', 'measuring'}
                            and isinstance(name, str) and re.fullmatch(r'[qc]\d{1,2}_\d{1,2}', name)):
                        active.append(name)
            if counts:
                event['counts'] = counts
            name = saved.get('active_coupler')
            if isinstance(name, str) and re.fullmatch(r'c\d{1,2}_\d{1,2}', name) and name not in active:
                active.append(name)
            event['active_targets'] = active
        except (OSError, ValueError, TypeError):
            event['status'] = 'unknown'
        status = event.get('status', 'unknown')
        if not isinstance(status, str) or not re.fullmatch(r'[a-z_]{1,64}', status):
            status = 'unknown'
        summary = 'Native worker ' + status
        if event.get('active_targets'):
            summary += ' · ' + ', '.join(event['active_targets'])
        counts = event.get('counts', {})
        safe_counts = {key: value for key, value in counts.items()
                       if re.fullmatch(r'[a-z_]{1,64}', key) and type(value) is int}
        if safe_counts:
            summary += ' · ' + ', '.join(f'{key}={value}' for key, value in safe_counts.items())
        emit(summary, **event)

    def _wait_worker(self, process, record, stop, callback, emit, *, manifest=None, field='job'):
        next_update = time.monotonic() + 4.
        with _stop_listener(stop, callback):
            while process.poll() is None:
                try:
                    process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
                now = time.monotonic()
                if now >= next_update:
                    self._worker_progress(record, emit, manifest=manifest, field=field)
                    next_update = now + 4.
        self._worker_progress(record, emit, manifest=manifest, field=field)
        return process.wait()

    def _workspace(self, spec):
        from .interactive import CalibrationWorkspace
        if spec['simulation']:
            hardware = dict(synthetic=True, backend='physical_simulator', chip='SIMULATOR',
                            qubits=spec['qubits'], pairs=[])
        else:
            from .discovery import native_probe
            hardware = native_probe(self.root)
            if hardware.get('synthetic') is not False:
                raise ValueError('native discovery did not confirm a native backend')
            self._require_available()
        if not set(spec['qubits']) <= set(hardware['qubits']):
            raise ValueError('requested qubits absent from explicit discovery')
        return CalibrationWorkspace(self.root, self.home,
            dict(hardware=hardware, model={'status': 'not_probed'}), generate_training=False)

    def _execute_sq(self, spec, stop, emit):
        from .natural_requests import validate_request
        request = validate_request(dict(action='calibrate' if spec['calibrate'] else 'measure',
            qubits=spec['qubits'], experiments=spec['experiments'],
            **{key: spec[key] for key in ('parameters', 'scan', 'shots') if key in spec}))
        workspace = self._workspace(spec)
        artifacts = []
        def forward(event):
            kind = event.get('kind')
            if kind in {'status', 'execution', 'result', 'error', 'decision'}:
                evidence = {}
                if kind == 'result' and event.get('attempt') and getattr(workspace, 'folder', None):
                    try:
                        folder = self._path(workspace.folder, self.root / 'qcal-agent/data')
                        attempt = self._path(event['attempt'], folder)
                        evidence['attempt'] = str(attempt)
                        for key, name in (('analysis_path', 'analysis.json'), ('image_path', 'plot.png'),
                                          ('result_path', 'result.json')):
                            path = self._path(attempt / name, attempt)
                            if path.is_file():
                                evidence[key] = str(path)
                        artifacts.append(evidence)
                    except (OSError, ValueError, TypeError):
                        evidence = {}
                emit('Workspace ' + kind, kind=kind, synthetic=spec['simulation'], **evidence)
        workspace.listeners.append(forward)
        try:
            with _stop_listener(stop, workspace.request_stop):
                for qubit in spec['qubits']:
                    if stop.is_set():
                        break
                    workspace.current_qubit = qubit
                    workspace.busy = True
                    if spec['simulation']:
                        workspace.run_simulated(qubit, request)
                    else:
                        workspace.run_native(qubit, request)
            saved = workspace.snapshot()
            return dict(status='stopped' if stop.is_set() else 'returned', acceptance='not_evaluated',
                        synthetic=spec['simulation'], artifacts=artifacts, snapshot={key: saved[key] for key in
                        ('directory', 'session', 'sessions') if key in saved})
        finally:
            workspace.busy = False
            workspace.listeners.remove(forward)
            workspace.close()

    def _execute_parallel(self, spec, stop, emit):
        from .batch import run_parallel_chip_batch as runner
        job = self._path(runner.prepare(root=self.root, seed_from_current=False,
            selected_routes=[ROUTES[label] for label in spec['routes']]), self.root / 'data')
        saved = _read(job)
        batch = self._path(saved.get('batch'), self.root / 'data')
        if job.parent != batch or Path(saved.get('root', '')).resolve() != self.root:
            raise ValueError('prepared job path or root mismatch')
        self._require_available()
        runner.preflight_and_publish(job)
        saved = _read(job)
        if saved.get('status') != 'preflight_complete' or saved.get('preflight_passed') is not True:
            raise ValueError('parallel preflight did not pass')
        if stop.is_set():
            (batch / 'STOP_REQUESTED').touch(exist_ok=True)
            return dict(status='stopped', acceptance='not_evaluated', job=str(job))
        self._require_available()
        emit('Parallel native worker starting', routes=spec['routes'])
        from qcal_control.storage import write_json
        pointer = self.root / 'runtime/workbench_parallel_batch.json'
        write_json(pointer, dict(job=str(job), batch=str(batch), status='launch_pending'))
        with (batch / 'workbench-worker.log').open('ab') as output:
            process = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-m',
                'qmagent.batch.run_parallel_chip_batch', '--execute', str(job)],
                cwd=self.root, stdout=output, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        published = dict(job=str(job), batch=str(batch), pid=process.pid, status='dispatched')
        write_json(pointer, published)
        write_json(self.root / 'runtime/active_parallel_batch.json', published)
        returncode = self._wait_worker(process, job, stop,
            lambda: (batch / 'STOP_REQUESTED').touch(exist_ok=True), emit, manifest=batch / 'batch.json')
        receipt = _result(_read(job))
        if returncode != 0 or receipt.get('status') in {'failed', 'blocked'}:
            raise RuntimeError('parallel worker failed; inspect owned job and log; no replay')
        return dict(status='stopped' if stop.is_set() else 'returned', acceptance='not_evaluated',
                    job=str(job), result=receipt)

    def _prepare_cz(self, spec):
        from qcal_control.backend_lqcs import LQCSBackend
        from qcal_control.gates import CZPulse
        from qcal_control import plans
        from qcal_control.storage import RunStore, write_json
        interface = _read(self.root / 'configs/lq-interface.json')
        profiles = _read(self.root / 'configs/cz-profiles.json')['profiles']
        profile = profiles.get(spec['profile'])
        if not isinstance(profile, dict) or profile.get('enabled') is not True:
            raise ValueError('unknown or disabled saved CZ profile')
        pulse = profile['pulse']
        parsed = CZPulse.from_dict(pulse)
        if list(parsed.qubits) != spec['qubits']:
            raise ValueError('profile qubits differ from requested ordered pair')
        interface['cz_profiles'] = profiles
        backend = LQCSBackend(self.root, interface)
        devices, wiring = backend.snapshot(spec['qubits'], parsed.coupler)
        plan = plans.build(spec['experiment'], spec['qubits'], spec['scan'], devices, spec['shots'], pulse)
        plan['profile_name'] = spec['profile']
        plans.validate(plan, devices)
        store = RunStore.create(self.root / 'data/gate-calibrations', plan, devices, wiring)
        write_json(store.path / 'interface.json', interface)
        return store.path

    def _run_cz(self, directory, emit):
        from qcal_control.backend_lqcs import LQCSBackend
        from qcal_control.runner import execute
        backend = LQCSBackend(self.root, _read(directory / 'interface.json'))
        return execute(directory, backend, self.root,
                       progress=lambda text: emit('Native CZ point saved', session=str(directory)))

    def _execute_cz(self, spec, stop, emit):
        if spec.get('mode') == 'calibrate':
            return self._execute_cz_calibration(spec, stop, emit)
        directory = self._path(self._prepare_cz(spec), self.root / 'data/gate-calibrations')
        if stop.is_set():
            (directory / 'STOP_REQUESTED').touch(exist_ok=True)
            return dict(status='stopped', acceptance='not_evaluated', session=str(directory))
        self._require_available()
        with _stop_listener(stop, lambda: (directory / 'STOP_REQUESTED').touch(exist_ok=True)):
            result = self._run_cz(directory, emit)
        return dict(status='stopped' if stop.is_set() else 'returned', acceptance='not_evaluated',
                    session=str(directory), result=_result(result))

    def _execute_cz_calibration(self, spec, stop, emit):
        from .batch import run_cz_batch as runner
        from qcal_control.storage import write_json
        from uuid import uuid4
        folder = self.root / 'runtime' / ('workbench-cz-' + uuid4().hex)
        folder.mkdir(parents=True, exist_ok=False)
        request = folder / 'request.json'
        runner.prepare_batch(self.root, request, count=len(spec['couplers']),
            couplers=spec['couplers'], coarse=spec['coarse'], map_bounds=spec['map_bounds'])
        saved = _read(request)
        targets = saved.get('targets')
        if (saved.get('status') != 'prepared' or not isinstance(targets, list)
                or len(targets) != len(spec['couplers'])
                or {target.get('coupler') for target in targets} != set(spec['couplers'])):
            raise ValueError('CZ batch preparation did not preserve exact requested couplers')
        rounds = [self._path(target.get('round'), self.root / 'data/gate-calibrations') for target in targets]
        def request_stop():
            request.with_suffix('.STOP_REQUESTED').touch(exist_ok=True)
            for directory in rounds:
                if directory.is_dir():
                    (directory / 'STOP_REQUESTED').touch(exist_ok=True)
                    for run in (directory / 'stages').glob('*/*/run.json'):
                        path = self._path(run.parent, directory)
                        (path / 'STOP_REQUESTED').touch(exist_ok=True)
        if stop.is_set():
            request_stop()
            return dict(status='stopped', acceptance='not_evaluated', request=str(request))
        self._require_available()
        emit('Fresh full CZ calibration worker starting', couplers=spec['couplers'])
        pointer = self.root / 'runtime/workbench_cz_batch.json'
        write_json(pointer, dict(request=str(request), status='launch_pending'))
        with (folder / 'workbench-worker.log').open('ab') as output:
            process = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-m',
                'qmagent.batch.run_cz_batch', 'run', '--root', str(self.root), '--request', str(request)],
                cwd=self.root, stdout=output, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        write_json(pointer, dict(request=str(request), pid=process.pid, status='dispatched'))
        returncode = self._wait_worker(process, request, stop, request_stop, emit, field='request')
        result = _result(_read(request))
        if returncode != 0 or result.get('status') in {'failed', 'blocked'}:
            raise RuntimeError('CZ calibration worker failed or blocked; inspect owned request and log; no replay')
        return dict(status='stopped' if stop.is_set() else 'returned', acceptance='not_evaluated',
                    request=str(request), result=result)
