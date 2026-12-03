"""Durable cross-run task exclusion, used while holding the project hardware lock."""
from pathlib import Path
import hashlib
from .storage import read_json, write_json, now, HardwareLock, RunStore


def _saved_sq_resolution(root, guard):
    """An exact archived, returned point is resolved; new/changed guards are not."""
    receipt_path=Path(root)/'runtime/saved-sq-task-resolution.json'
    if not receipt_path.is_file():return False
    try:
        r=read_json(receipt_path);e=r['evidence'];j=e['job']
        if (r.get('disposition')!='returned_saved_no_resubmission' or j.get('IsDead') is not True
            or e['hardware_manager_locks'].get('_run_lock') is not False):return False
        for name,digest in r['source_checksums'].items():
            p=Path(name).resolve()
            if not p.is_relative_to(Path(root).resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:return False
        return r['source_checksums'].get(str(guard.resolve()))==hashlib.sha256(guard.read_bytes()).hexdigest()
    except (OSError,ValueError,KeyError,TypeError):return False


def reconcile_saved_sq_task(root, observe, *, reviewer, reason):
    """Preserve markers; bind resolution to a saved point and its exact ended Ray owner.

    No acquisition, deletion, retry or synthetic task receipt is performed. A new
    task may replace the active pointer only after this original is archived.
    """
    from datetime import datetime
    root=Path(root).resolve();guard_path=root/'runtime/hardware_inflight.json'
    if not reviewer or not reason:raise ValueError('reviewer and reason required')
    with HardwareLock(root):
        original=guard_path.read_bytes();guard=read_json(guard_path)
        run=Path(guard['run']).resolve()
        if guard.get('source')!='single-qubit' or not run.is_relative_to(root/'data'):
            raise ValueError('only this project saved single-qubit task can be reconciled')
        marker=run/'inflight.json';saved=read_json(marker);index=guard['index']
        if (type(index) is not int or saved.get('status')!='saved' or saved.get('index')!=index
            or saved.get('object_ref')!=guard.get('task_id') or not guard.get('task_id')):
            raise ValueError('exact task must have a returned and saved point receipt')
        point=run/f'{index:05d}.point.json';meta=read_json(point)
        raw=(run/meta['raw_file']).resolve()
        if (raw.parent!=run or meta.get('index')!=index
            or hashlib.sha256(raw.read_bytes()).hexdigest()!=meta.get('raw_file_sha256')):
            raise ValueError('saved raw point checksum differs')
        evidence=observe(guard['task_id']);job=evidence.get('job',{})
        submitted=datetime.fromisoformat(guard['created_at']).timestamp()*1000
        if (evidence.get('object_ref')!=guard['task_id'] or evidence.get('previous_object_job_id')!=job.get('JobID')
            or job.get('IsDead') is not True or not job.get('StartTime',0)<=submitted<=job.get('EndTime',0)
            or not job.get('EndTime',0)>0 or evidence.get('hardware_manager_locks',{}).get('_run_lock') is not False):
            raise ValueError('exact task owner ended with hardware idle is not proven')
        digest=hashlib.sha256(original).hexdigest()
        archive=root/'runtime/hardware-task-history'/digest/'guard.json'
        archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists() and archive.read_bytes()!=original:raise ValueError('guard archive differs')
        if not archive.exists():archive.write_bytes(original)
        sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (guard_path,marker,point,raw,archive)}
        receipt=dict(schema_version='saved-sq-task-resolution-v1',disposition='returned_saved_no_resubmission',
            observed_at=now(),reviewer=reviewer,reason=reason,original_guard=guard,archive=str(archive),
            source_checksums=sources,evidence=evidence,partial_acquisition_preserved=True,hardware_resubmitted=False)
        write_json(root/'runtime/saved-sq-task-resolution.json',receipt)
        write_json(archive.with_name('resolution.json'),receipt)
        return receipt


def legacy_markers(root, session=None):
    """Inspect marker directories only; never traverse raw arrays or training data."""
    sessions = {Path(session)} if session is not None else set()
    data = Path(root)/"data"
    if data.exists():
        sessions.update(p for p in data.iterdir() if p.is_dir() and not p.is_symlink())
    interactive = Path(root)/"qcal-agent"/"data"
    if interactive.is_dir():
        for workspace in interactive.iterdir():
            if not workspace.is_dir() or workspace.is_symlink():continue
            if (workspace/"acquisitions").is_dir():sessions.add(workspace)
            for target in workspace.iterdir():
                if target.is_dir() and not target.is_symlink() and (target/"acquisitions").is_dir():sessions.add(target)
    for folder in sorted(sessions):
        acquisitions = folder/"acquisitions"
        if acquisitions.is_dir():
            for attempt in acquisitions.iterdir():
                if attempt.is_dir() and not attempt.is_symlink():
                    marker = attempt/"inflight.json"
                    if marker.is_file():
                        yield marker


def require_idle(root, session=None, scan_legacy=False):
    root = Path(root)
    for name, label in (("hardware_inflight.json", "hardware task"),
                        ("gate_inflight.json", "native gate task")):
        guard = root/"runtime"/name
        if guard.exists():
            if name=='hardware_inflight.json' and _saved_sq_resolution(root,guard):continue
            raise ValueError(f"Unresolved {label} at {guard}; inspect it before acquiring")
    if not scan_legacy and session is None:
        return
    resolution_path = root/"runtime/legacy-task-resolutions.json"
    resolutions = read_json(resolution_path).get("records", {}) if resolution_path.exists() else {}
    markers = legacy_markers(root, session) if scan_legacy else (Path(session)/"acquisitions").glob("*/inflight.json")
    for marker in markers:
        try:
            info = read_json(marker)
            status = str(info.get("status", ""))
            if status.startswith(("submitted", "submission_pending")):
                resolved = resolutions.get(str(marker.resolve()), {})
                job = resolved.get("ray_job", {})
                locks = resolved.get("hardware_manager_locks", {})
                if (resolved.get("marker_sha256") == hashlib.sha256(marker.read_bytes()).hexdigest()
                    and resolved.get("object_ref") == info.get("object_ref")
                    and job.get("IsDead") is True and job.get("EndTime", 0) > 0
                    and locks.get("_run_lock") is False):
                    continue  # Explicit reconciliation of this exact historical task only.
                failure = marker.parent/"failure.json"
                if failure.is_file():
                    error = read_json(failure)
                    if error.get("terminal_native_task") or "RayTaskError" in error.get("error", ""):
                        continue
                raise ValueError(f"Unresolved hardware task at {marker}; inspect its status before retrying")
        except (OSError, TypeError, AttributeError) as exc:
            raise ValueError(f"Unresolved unreadable hardware task marker at {marker}") from exc


def reconcile_ended_gate_job(root, run, job_id, observe, *, reviewer, reason):
    """Abandon an uncertain gate run after its exact Ray owner has ended.

    ``observe(previous_object_ref)`` must query current Ray job state and the
    public Hardware Manager lock status while these locks are held. This path
    never resubmits a point or represents an unreturned result as acquired.
    """
    from datetime import datetime
    root=Path(root).resolve();run=Path(run).resolve()
    if not run.is_relative_to(root/'data/gate-calibrations'):
        raise ValueError('reconciliation requires a native gate session in this project')
    if not reviewer or not reason or not job_id:
        raise ValueError('explicit reviewer, reason and Ray job are required')
    guard_path=root/'runtime/hardware_inflight.json'
    with HardwareLock(root),HardwareLock(run):
        store=RunStore(run);state=store.verify();pending=state.get('inflight')
        guard=read_json(guard_path)
        if (state['status']!='uncertain' or not pending or not state['records'] or
            Path(guard['run']).resolve()!=run or guard.get('index')!=pending.get('index') or
            guard.get('task_id')!=pending.get('task_id')):
            raise ValueError('guard and uncertain session must identify the same pending task')
        previous=state['records'][-1]['analysis'].get('native_task_id')
        if not previous:raise ValueError('cannot bind this session to an observed Ray owner')
        evidence=observe(previous);job=evidence.get('job',{});locks=evidence.get('hardware_manager_locks',{})
        submitted=1000*datetime.fromisoformat(pending['submitted_at']).timestamp()
        if (job.get('JobID')!=job_id or evidence.get('previous_object_job_id')!=job_id or
            job.get('IsDead') is not True or not job.get('StartTime',0)<=submitted<=job.get('EndTime',0) or
            job.get('EndTime',0)<=0 or locks.get('_run_lock') is not False):
            raise ValueError('current evidence does not prove this exact owner ended with hardware idle')
        receipt=dict(schema_version='ended-gate-job-v1',observed_at=now(),reviewer=reviewer,reason=reason,
            run=str(run),guard_sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest(),
            pending=pending,previous_object_ref=previous,evidence=evidence,
            disposition='abandoned_without_resubmission',unreturned_data_recovered=False)
        write_json(run/'ended-job-reconciliation.json',receipt)
        store.update(status='failed',inflight=None,abandoned_task=pending,
            reconciliation='ended-job-reconciliation.json',gate_verified=False)
        # The durable receipt and failed state precede releasing this exact guard.
        guard_path.unlink()
        return receipt


class HardwareTask:
    """Persist submission intent before remote(); never retry an uncertain task.

    Caller holds the same project lock as the gate runner. A returned RayTaskError
    is terminal; transport errors and interruptions retain the durable guard.
    """
    def __init__(self, root, run, index, *, require_durable_save=False):
        self.path = Path(root)/"runtime/hardware_inflight.json"
        self.root = Path(root)
        self.info = dict(run=str(Path(run).resolve()), index=index, task_id=None,
                         state="submission_pending", created_at=now(), source="single-qubit")
        if type(require_durable_save) is not bool:
            raise ValueError('require_durable_save must be boolean')
        self.require_durable_save = require_durable_save
        self.known_saved = False
        if require_durable_save:
            self.info['save_contract'] = 'strict-returned-vs-durably-saved-v1'
        self.known_returned = False
        self.submission_cancelled = False

    def __enter__(self):
        require_idle(self.root)
        write_json(self.path, self.info)
        return self

    def _assert_strict_owner(self):
        try:
            current=read_json(self.path)
        except FileNotFoundError as exc:
            raise ValueError('strict hardware guard owner missing; refusing state mutation') from exc
        if (not isinstance(current,dict) or current.keys()!=self.info.keys()
                or any(type(current[key]) is not type(value) or current[key]!=value
                    for key,value in self.info.items())):
            raise ValueError('strict hardware guard owner changed or unexpected state; refusing mutation')

    def _publish_strict(self, updated):
        # Root lease serializes cooperative writers. Never publish stale local
        # state over an owner/state that no longer matches our last commit.
        self._assert_strict_owner()
        write_json(self.path,updated)
        self.info=updated

    def submitted(self, task_id):
        if self.submission_cancelled:
            raise ValueError('Cannot mark a cancelled submission as submitted')
        if self.require_durable_save:
            if self.info['state']!='submission_pending' or self.info['task_id'] is not None:
                raise ValueError('strict submission has unexpected prior state')
            if not isinstance(task_id,str) or not task_id.strip():
                raise ValueError('strict submission requires a native task identity')
            self._publish_strict(dict(self.info,task_id=task_id,state='submitted'))
        else:
            self.info.update(task_id=task_id, state="submitted")
            write_json(self.path, self.info)

    def cancel_before_submission(self):
        """Only for a caller that knows remote() was never invoked.

        A transport failure before receiving a task reference is uncertain and
        must never use this path; it retains the normal durable guard.
        """
        if self.info['task_id'] is not None or self.info['state'] != 'submission_pending':
            raise ValueError('Cannot cancel an already submitted task')
        if self.require_durable_save:self._assert_strict_owner()
        self.submission_cancelled = True

    def returned(self):
        if self.require_durable_save:
            self._assert_strict_owner()
            if self.info['state']!='submitted' or not self.info['task_id'] or self.known_returned:
                raise ValueError('strict returned transition has unexpected prior state')
        # Persist hardware completion before validation/storage can fail. The old
        # per-acquisition marker is also consulted during migration reconciliation.
        marker = Path(self.info['run'])/'inflight.json'
        if marker.exists():
            record = read_json(marker)
            if self.require_durable_save and (record.get('index')!=self.info['index']
                    or record.get('object_ref')!=self.info['task_id']):
                raise ValueError('strict transaction marker owner differs before return')
            record.update(status='returned; raw validation or saving pending', returned_at=now())
            write_json(marker, record)
        if self.require_durable_save:
            self._publish_strict(dict(self.info,state='returned_pending_save',returned_at=now()))
        self.known_returned = True

    def durably_saved(self, receipt):
        """Caller has verified/synced all raw/sidecars and the group receipt.

        Persist this acknowledgement BEFORE allowing strict guard release.
        Failure here retains the pending-save guard and never permits replay.
        """
        if not self.known_returned or not self.info['task_id'] or self.submission_cancelled:
            raise ValueError('a submitted, returned task is required before durable save')
        receipt=Path(receipt).resolve();run=Path(self.info['run']).resolve()
        if not receipt.is_relative_to(run) or receipt==run:
            raise ValueError('durable receipt must belong to this transaction')
        body=read_json(receipt)
        if body.get('native_task_id')!=self.info['task_id'] or body.get('all_members_raw_saved') is not True:
            raise ValueError('durable receipt does not identify the saved native group')
        if self.require_durable_save:
            self._assert_strict_owner()
            if self.info['state']!='returned_pending_save':
                raise ValueError('strict save acknowledgement has unexpected prior state')
        else:
            current=read_json(self.path)
            if any(current.get(key)!=self.info[key] for key in ('run','index','task_id')):
                raise ValueError('hardware guard identity changed before save acknowledgement')
        confirmed=dict(self.info,state='durably_saved',saved_at=now(),
            saved_receipt=str(receipt),saved_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
        if self.require_durable_save:self._publish_strict(confirmed)
        else:
            write_json(self.path,confirmed)
            self.info=confirmed
        self.known_saved=True

    def __exit__(self, exc_type, exc, tb):
        terminal = exc_type is not None and any(c.__name__ == "RayTaskError" for c in exc_type.__mro__)
        if self.require_durable_save:
            release=(self.submission_cancelled or (terminal and not self.known_returned)
                or (exc is None and self.known_saved))
            if release:
                self._assert_strict_owner()
                self.path.unlink(missing_ok=True)
            elif exc is None:
                raise ValueError('strict task exited without a durable saved receipt; guard retained')
        elif exc is None or self.known_returned or self.submission_cancelled or terminal:
            self.path.unlink(missing_ok=True)
        return False
