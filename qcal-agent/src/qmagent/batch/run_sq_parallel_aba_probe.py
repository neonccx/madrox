"""Once-only fixed-carrier SQ A/B/A diagnostic; no calibration state updates."""
from copy import deepcopy
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from uuid import uuid4

from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock
from qmagent.parallel_acquisition import (ParallelAcquisition, save_member,
    _verify_and_sync_group, _sync_saved_file)
from qcal_control.interlocks import HardwareTask, legacy_markers, require_idle
import numpy as np

ROOT = Path('D:/bishe')
MAIN = ROOT/'runtime/sq33-agents-cz10-20261107/request.json'
SOURCE = ROOT/'data/batch-N36C10-sq33-readout-context-20261107T192956660985'
TARGETS = ('q3_3', 'q1_1')
BLOCKS = [('solo_before_q3_3', ['q3_3']), ('solo_before_q1_1', ['q1_1']),
          ('parallel', list(TARGETS)), ('solo_after_q3_3', ['q3_3']),
          ('solo_after_q1_1', ['q1_1'])]
original_read = p.read


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shared_bytes(path):
    """Interlocks may be atomically replaced: always permit Windows DELETE share."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    read = kernel.ReadFile
    read.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    read.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    handle = create(str(Path(path).absolute()), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    chunks = []
    try:
        buf = ctypes.create_string_buffer(65536)
        while True:
            count = wintypes.DWORD()
            if not read(handle, buf, len(buf), ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if not count.value:
                break
            chunks.append(buf.raw[:count.value])
        return b''.join(chunks)
    finally:
        close(handle)


def safe_read(path):
    if Path(path).name in {'inflight.json', 'hardware_inflight.json', 'gate_inflight.json'}:
        return json.loads(shared_bytes(path))
    return original_read(path)


# Confined to this dedicated owner; production files and historical bytes stay intact.
p.read = safe_read
# The strict HardwareTask owner checks use this module-level reader too.
import qcal_control.interlocks as _interlocks
_interlocks.read_json = safe_read


def boundary(batch):
    for name in ['hardware_inflight.json', 'gate_inflight.json']:
        if (ROOT/'runtime'/name).exists():
            raise RuntimeError('Unresolved root guard; preserve and stop: '+name)
    if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
        raise InterruptedError('Stop requested; no new native task')
    resolutions_path = ROOT/'runtime/legacy-task-resolutions.json'
    resolutions = p.read(resolutions_path).get('records', {}) if resolutions_path.exists() else {}
    counts = {}
    exceptions = []
    for marker in legacy_markers(ROOT):
        raw = shared_bytes(marker)
        info = json.loads(raw)
        status = str(info.get('status', ''))
        counts[status] = counts.get(status, 0)+1
        if status.startswith(('submitted', 'submission_pending')):
            r = resolutions.get(str(marker.resolve()), {})
            job = r.get('ray_job', {})
            resolved = (r.get('marker_sha256') == hashlib.sha256(raw).hexdigest()
                and r.get('object_ref') == info.get('object_ref')
                and job.get('IsDead') is True and job.get('EndTime', 0) > 0
                and r.get('hardware_manager_locks', {}).get('_run_lock') is False)
            failure = marker.parent/'failure.json'
            error = p.read(failure) if failure.exists() else {}
            terminal = error.get('terminal_native_task') or 'RayTaskError' in error.get('error', '')
            if not resolved and not terminal:
                raise RuntimeError('Unresolved task, never resubmit: '+str(marker))
            exceptions.append(dict(path=str(marker), sha256=hashlib.sha256(raw).hexdigest(),
                exact_prior_resolution=resolved, terminal_failure=bool(terminal)))
    return dict(at=p.now(), marker_statuses=counts, historical_exceptions=exceptions,
        unresolved=0, root_guards_absent=True, marker_read_share=7)


def compiler_for(profile):
    from qcal_control.parallel_sq import compile_parallel_points, resource_signature
    from qcal_control.reference_pairs import compile_reference_pairs
    def compile_fixed(entries, wiring):
        changed = deepcopy(entries)
        for e in changed:
            if e['qubit'] not in TARGETS:
                raise ValueError('Target outside bounded probe')
            for c in resource_signature(e, wiring)['carriers']:
                lo = profile['carriers'][c['field']][c['source']]
                if abs(c['frequency_ghz']-lo) >= .4:
                    raise ValueError('Fixed RF exceeds first-Nyquist .4GHz envelope')
                e['point'].setdefault('patches', {})[c['field']] = lo
                if e.get('reference_pair'):
                    for point in e['reference_pair']:
                        point.setdefault('patches', {})[c['field']] = lo
        atomic = all(e.get('reference_pair') for e in changed)
        if any(e.get('reference_pair') for e in changed) and not atomic:
            raise ValueError('Reference and signal frame cannot mix')
        compiled = (compile_reference_pairs(changed, wiring) if atomic
                    else compile_parallel_points(changed, wiring))
        compiled[2]['fixed_probe_carriers'] = profile['carriers']
        return compiled
    return compile_fixed


class FixedProbeAcquisition(ParallelAcquisition):
    """Maintained strict-save path with full signal return saved before decoding.

    No queue, adaptive packing, fallback splitting, model or parameter update.
    """
    def _execute_group(self, group, compiled):
        if all(m.entry.get('reference_pair') for m in group):
            from qmagent.reference_acquisition import execute_reference_pairs
            return execute_reference_pairs(self, group, compiled)
        import ray
        from lqcs.dataking.run_experiment import run_sequences_remote
        seq, registry, diagnostic = compiled
        ordinal = self.stats['native_submission_intents']
        self.stats['native_submission_intents'] += 1
        tx = self.batch/'transactions'/f'{ordinal:06d}'
        tx.mkdir(parents=True, exist_ok=False)
        members = [dict(qubit=m.entry['qubit'], run=str(m.run), index=m.index,
            point_sha256=p.sha256_json(m.entry['point'])) for m in group]
        p.save(tx/'request.json', dict(members=members, shots=group[0].shots,
            compiled_diagnostics=diagnostic, submitted_at=p.now(), synthetic=False,
            contract='fixed A/B/A synchronous frame; no fallback split'))
        started = time.monotonic()
        with HardwareTask(self.root, tx, 0, require_durable_save=True) as flight:
            try:
                self._verify_submission(group, compiled)
                self.before_submit(self, group, compiled, tx)
            except BaseException:
                flight.cancel_before_submission()
                raise
            task = run_sequences_remote.options(max_retries=0, retry_exceptions=False).remote(
                [seq], reg=registry, stats=group[0].shots)
            task_id = task.hex()
            self.stats['native_tasks'] += 1
            p.save(tx/'inflight.json', dict(index=0, object_ref=task_id, status='submitted'))
            flight.submitted(task_id)
            for m in group:
                p.save(m.run/'inflight.json', dict(index=m.index, object_ref=task_id,
                    status='submitted; never auto-retry', parallel_transaction=str(tx)))
            result = ray.get(task, timeout=120)
            flight.returned()
            returned = tx/'native-return.cloudpickle'
            with returned.open('xb') as stream:
                stream.write(pickle.dumps(result)); stream.flush(); os.fsync(stream.fileno())
            p.save(tx/'native-return.json', dict(native_task_id=task_id,
                sha256=sha(returned), returned=True, demultiplexed=False))
            arrays = {}
            if not isinstance(result, (list, tuple)) or len(result) != 1:
                raise ValueError('Exactly one native sequence return required')
            for m in group:
                iq = np.asarray(result[0][m.entry['qubit']], dtype=float)
                if iq.shape != (m.shots, 1, 2) or not np.isfinite(iq).all():
                    raise ValueError('Signal must have exactly one finite IQ window')
                arrays[m.entry['qubit']] = iq
            for m in group:
                save_member(m, arrays[m.entry['qubit']], tx, task_id)
            for m in members:
                m['raw_sha256'] = p.read(Path(m['run'])/f"{m['index']:05d}.point.json")['raw_file_sha256']
            p.save(tx/'inflight.json', dict(index=0, object_ref=task_id, status='saved',
                members=members, returned_at=p.now()))
            p.save(tx/'result.json', dict(native_task_id=task_id, members=members,
                parallel_width=len(group), native_wall_seconds=time.monotonic()-started,
                all_members_raw_saved=True, returned_at=p.now(), physical_quality_verified=False))
            p.save(tx/'native-return.json', dict(native_task_id=task_id,
                sha256=sha(returned), returned=True, demultiplexed=True))
            _verify_and_sync_group(group, arrays, tx, task_id)
            for name in ['native-return.cloudpickle', 'native-return.json']:
                _sync_saved_file(tx/name)
            flight.durably_saved(tx/'result.json')
        self.stats['returned_tasks'] += 1
        self.stats['saved_member_points'] += len(group)
        key = str(len(group))
        self.stats['parallel_width_counts'][key] += 1
        self.stats['max_parallel_width'] = max(self.stats['max_parallel_width'], len(group))
        self.stats['native_wall_seconds'] += time.monotonic()-started
        p.save(self.batch/'parallel-hardware-status.json', self.snapshot())
        for m in group:
            m.future.set_result(arrays[m.entry['qubit']])


def merge_snapshots(snapshots, seeds):
    devices = {}
    for snapshot in snapshots.values():
        for d in snapshot['registry_snapshot']:
            name = d['__name__']
            if name in devices and devices[name] != d:
                raise ValueError('Shared snapshot conflict: '+name)
            devices[name] = deepcopy(d)
    for q, seed in seeds.items():
        devices[q] = deepcopy(seed)
    return list(devices.values())


def prepare(failed_scope=None):
    from qmagent.local_lab import LocalLabAgent
    from qcal_control.legacy_plan import build
    from qcal_control.parallel_sq import resource_signature
    stamp = p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch = ROOT/'data'/('batch-N36C10-sq-parallel-aba-probe-'+stamp)
    batch.mkdir(exist_ok=False)
    p.save(batch/'job.json', dict(status='preparing', epoch=str(uuid4()), created_at=p.now()))
    if failed_scope is not None:
        failed_scope = Path(failed_scope).resolve()
        assert p.read(failed_scope/'job.json')['status'] == 'preparation_failed_no_acquisition'
        assert not (failed_scope/'transactions').exists() and not (failed_scope/'native-binding.json').exists()
        p.save(batch/'contained-zero-call-preparation.json', dict(previous=str(failed_scope),
            previous_job_sha256=sha(failed_scope/'job.json'), native_replayed=False,
            reason='Target-local snapshots must be unioned, shared devices must agree'))
    main = p.read(MAIN)
    main['sq_parallel_probe'] = dict(user_authorized=True, batch=str(batch),
        instruction='那你现在采集试一下，确保我们并行校准设计好', received_at=p.now(),
        status='preparing', cz_enabled=False, old_q99_budget_proposal_approved=False,
        maximum_native_calls=210, maximum_member_points=258, maximum_seconds=3600,
        original_goal_clock_preserved=True)
    main['status'] = 'sq_parallel_aba_probe_preparing_cz_paused'
    p.save(MAIN, main)
    try:
        lab = p.read(SOURCE/'lab_config.json')
        seeds = {}; configs = {}; snapshots = {}; originals = {}
        for q in TARGETS:
            session = ROOT/'data'/f'N36C10-{q}-parallel-20261107T130350485865'
            config = p.read(SOURCE/'execution-configs'/(q+'.json'))
            agent = LocalLabAgent(ROOT, pipeline=p, session_directory=session,
                agent_config=config, lab_config=lab | dict(qubit_id=q))
            snapshots[q] = agent.seed_snapshot(session)
            seeds[q] = next(d for d in snapshots[q]['registry_snapshot'] if d['__name__'] == q)
            configs[q] = config
            for f in ['session.json', 'hardware_snapshot.json', 'agent_config.json']:
                originals[str(session/f)] = sha(session/f)
        registry = merge_snapshots(snapshots, seeds)
        profile = dict(mode='stable_reference_pair_v1', carriers={'fc': {}, 'fc_read': {}},
            max_if_ghz=.4, atomic_window_gap_ns=80000, minimum_tail_padding_ns=20000,
            nominal_references_not_ideal_reset=True)
        wiring = snapshots[TARGETS[0]]['wiring']
        tones = {}
        plans = {}
        for q in TARGETS:
            config = configs[q]
            high = min(config['default_scans']['sq.piamp']['amplitude_max'],
                config['parameter_limits']['pi_amplitude'][1], seeds[q]['PiGate']['amp']*2.2)
            scan = dict(amplitude_min=0, amplitude_max=high, amplitude_points=41)
            plan = dict(qubit=q, tool='sq.piamp', stage_id='fixed_parallel_diagnostic',
                registry_snapshot=registry, wiring=wiring, scan=scan,
                points=build('sq.piamp', seeds[q], scan, config['read_window_zpa_limits']),
                current_parameters=dict(drive_frequency_hz=seeds[q]['f10']*1e9,
                    readout_frequency_hz=seeds[q]['fread']*1e9,
                    pi_amplitude=seeds[q]['PiGate']['amp'],
                    pi_over_2_amplitude=seeds[q]['PiHalf']['amp'],z_bias=seeds[q]['ReadIn']['zpa']),
                source='Saved settings are unverified seeds today; no calibration label/update')
            assert len(plan['points']) == 43
            plans[q] = plan
            for c in resource_signature(dict(qubit=q, registry_snapshot=registry,
                    point=plan['points'][1]), wiring)['carriers']:
                tones.setdefault((c['field'], c['source']), []).append(c['frequency_ghz'])
            p.save(batch/'configs'/(q+'.json'), config)
        for (field, source), values in tones.items():
            profile['carriers'][field][source] = (min(values)+max(values))/2
        p.save(batch/'compiler-profile.json', profile)
        p.save(batch/'original-source-files.json', originals)
        for label, targets in BLOCKS:
            for q in targets:
                run = batch/'runs'/label/q
                p.save(run/'request.json', plans[q])
        p.save(batch/'design.json', dict(blocks=BLOCKS, targets=TARGETS, shots=1000,
            maximum_native_calls=210, member_points=258, maximum_seconds=3600,
            one_scan_only=True, no_adaptive_retry=True, no_model_calls=True,
            no_parameter_updates=True, fixed_readout_and_drive_carriers=True,
            not_a_33_qubit_scheduler_qualification=True,
            stop_after_reference_if_assignment_below=.7,
            minimum_each_state_assignment=.65,
            not_a_physical_crosstalk_root_cause_test=True))
        with SessionLock(ROOT/'runtime/parallel-agent-worker'), SessionLock(batch), SessionLock(ROOT):
            p.save(batch/'preparation-boundary.json', boundary(batch))
            import common
            import ray
            kwargs = common.system_config.get_ray_init_kwargs()
            if kwargs.get('address') != 'auto':
                raise RuntimeError('Existing Ray only; never create a cluster')
            common.connect()
            from qmagent.native_program import read_native_state
            from qcal_control.analog_calibration import full_system_parameter_fingerprint, digest
            ref, system, busy = read_native_state()
            if busy is not False:
                raise RuntimeError('Hardware Manager busy; no new owner')
            snapshot = batch/'current-execution-system.cloudpickle'
            import ray.cloudpickle as cloudpickle
            with snapshot.open('xb') as stream:
                stream.write(cloudpickle.dumps(system)); stream.flush(); os.fsync(stream.fileno())
            binding = dict(execution_ref=ref, execution_state_sha256=full_system_parameter_fingerprint(system),
                hardware_state_sha256=digest(system), snapshot=str(snapshot), snapshot_sha256=sha(snapshot),
                busy=busy, actual_hardware_calls=0, read_only_service_queries=True)
            p.save(batch/'native-binding.json', binding)
            pins = {}
            for folder in ['qcal-agent/src/qmagent', 'qcal-control/src/qcal_control']:
                for f in (ROOT/folder).rglob('*.py'):
                    pins[str(f)] = sha(f)
            for f in batch.rglob('*.json'):
                if f.name not in ['job.json', 'preparation-boundary.json']:
                    pins[str(f)] = sha(f)
            p.save(batch/'source-pins.json', pins)
            p.save(batch/'sdk-worker-config-preflight.json', dict(source_pins=pins,
                producer=str(ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
                input_roots=[str(batch/'preflight')], output_root=str(batch/'preflight'),
                snapshot=str(snapshot)))
            from qmagent.native_sdk_client import PersistentSDK
            from qmagent.native_sdk_preflight import write_input
            from qmagent.reference_requests import make_request
            compile_fixed = compiler_for(profile)
            checks = []
            with PersistentSDK(batch/'sdk-worker-config-preflight.json', log=batch/'sdk-preflight.log') as sdk:
                for targets in [[TARGETS[0]], [TARGETS[1]], list(TARGETS)]:
                    for index in [0, 2, 22, 42]:
                        group = [make_request(plans[q], batch/'runs'/'parallel'/q,
                            index, 1000, profile, 'fixed_parallel_diagnostic')[0] for q in targets]
                        compiled = compile_fixed([m.entry for m in group], wiring)
                        folder = batch/'preflight'/f'{len(checks):03d}'
                        folder.mkdir(parents=True)
                        bundle = folder/'input.cloudpickle'; output = folder/'proof.json'
                        write_input(bundle, compiled, sample_period_ns=1., shots=1000,
                            source_pins=pins, fingerprint_module=ROOT/'qcal-agent/src/qmagent/native_program.py')
                        sdk.build(bundle, output)
                        proof = p.read(output)
                        assert proof['numeric_range_passed'] and not proof['sdk_clipping_detected'] and not proof['issues']
                        assert proof['actual_hardware_calls'] == 0 and proof['live_service_mutations'] == 0
                        checks.append(dict(targets=targets, index=index, proof=str(output), sha256=sha(output)))
                        print('OFFLINE_PREFLIGHT', len(checks), flush=True)
            p.save(batch/'preflight-verification.json', dict(passed=True, checks=checks,
                actual_hardware_calls=0, model_calls=0, current_hm_binding=True))
            job = p.read(batch/'job.json')
            job.update(status='prepared', prepared_at=p.now())
            p.save(batch/'job.json', job)
        print(json.dumps(dict(batch=str(batch), status='prepared', hardware_calls=0)), flush=True)
    except BaseException as exc:
        job = p.read(batch/'job.json')
        job.update(status='preparation_failed_no_acquisition', error=repr(exc), traceback=traceback.format_exc())
        p.save(batch/'job.json', job)
        print('PRESERVED_FAILED_PREPARATION', str(batch), flush=True)
        raise


def analyze_run(run, plan):
    from qmagent.cloud_analysis import analyze_cloud
    from qmagent.reference_context import reference_context, annotate_analysis
    records = []; arrays = []
    for f in sorted(run.glob('*.point.json')):
        meta = p.read(f)
        raw = run/meta['raw_file']
        assert sha(raw) == meta['raw_file_sha256']
        with np.load(raw, allow_pickle=False) as archive:
            iq = archive['iq'].copy()
        assert iq.shape == (1000, 1, 2) and np.isfinite(iq).all()
        assert meta['coordinates'] == plan['points'][meta['index']]['coordinates']
        records.append(meta); arrays.append(iq)
    a = analyze_cloud('sq.piamp' if len(records)>2 else 'sq.iqraw', records, arrays, plan['current_parameters'])
    context_plan = plan if len(records)>2 else dict(plan, points=plan['points'][:2])
    context = reference_context(run, context_plan)
    annotate_analysis(a, context, 'sq.piamp' if len(records)>2 else 'sq.iqraw')
    p.save(run/('analysis.json' if len(records)>2 else 'reference-analysis.json'), a)
    return a


def contiguous_prefix(run, plan):
    present = sorted(int(f.name.split('.')[0]) for f in run.glob('*.point.json'))
    if present != list(range(len(present))) or len(present) > len(plan['points']):
        raise ValueError('Noncontiguous saved prefix; no automatic repair/replay')
    for index in present:
        meta = p.read(run/f'{index:05d}.point.json')
        if (sha(run/meta['raw_file']) != meta['raw_file_sha256']
                or meta['role'] != plan['points'][index]['role']
                or meta['coordinates'] != plan['points'][index]['coordinates']):
            raise ValueError('Saved prefix source identity differs')
    if len(present) == 1:
        raise ValueError('Incomplete atomic pair; preserve without replay')
    return len(present)


def prepare_remaining(source):
    """New unique owner for missing suffix only; completed old entry is not rerun."""
    from qmagent.native_sdk_client import PersistentSDK
    from qmagent.native_sdk_preflight import write_input
    from qmagent.reference_requests import make_request
    from qmagent.native_program import read_native_state
    from qcal_control.analog_calibration import full_system_parameter_fingerprint, digest
    import common
    import ray.cloudpickle as cloudpickle
    source = Path(source).resolve()
    oldjob = p.read(source/'job.json')
    assert oldjob['status'] == 'stopped_preserve_no_retry'
    assert oldjob['stats']['native_tasks'] == oldjob['stats']['returned_tasks'] == 151
    audit = ROOT/'reports/sq33-multiplex-software-20261107/aba-before-internal-shared-delete-fix/source-and-return-check.json'
    a = p.read(audit)
    assert Path(a['batch']) == source and a['raw_points_verified'] == 198 and a['native_returns_verified'] == 151
    assert sha(a['archive']) == a['original_sha256']
    stamp = p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch = ROOT/'data'/('batch-N36C10-sq-parallel-aba-probe-remaining-'+stamp)
    batch.mkdir(exist_ok=False)
    with SessionLock(ROOT/'runtime/parallel-agent-worker'), SessionLock(batch), SessionLock(ROOT):
        p.save(batch/'preparation-boundary.json', boundary(batch))
        starts = {}
        for label, targets in BLOCKS:
            counts = [contiguous_prefix(source/'runs'/label/q,
                p.read(source/'runs'/label/q/'request.json')) for q in targets]
            assert len(set(counts)) == 1
            starts[label] = counts[0]
        remaining_native = sum(43-n-(1 if n == 0 else 0) for n in starts.values())
        assert remaining_native == 59 and starts['parallel'] == 43
        p.save(batch/'continuation.json', dict(source=str(source), source_job_sha256=sha(source/'job.json'),
            prefix_audit=str(audit), prefix_audit_sha256=sha(audit), starts=starts,
            run_root=str(source/'runs'), maximum_native_calls=59, maximum_member_points=60,
            original_probe_deadline=oldjob['deadline'], no_saved_frame_replayed=True,
            change='Internal strict-owner interlock reads also FILE_SHARE_DELETE; physical plans/carriers unchanged'))
        for name in ['compiler-profile.json','design.json','original-source-files.json']:
            (batch/name).write_bytes((source/name).read_bytes())
        profile = p.read(batch/'compiler-profile.json')
        plans = {q:p.read(source/'runs'/'parallel'/q/'request.json') for q in TARGETS}
        for label, targets in BLOCKS:
            for q in targets:
                p.save(batch/'plans'/label/(q+'.json'), p.read(source/'runs'/label/q/'request.json'))
        if common.system_config.get_ray_init_kwargs().get('address') != 'auto':
            raise RuntimeError('Existing Ray only')
        common.connect()
        ref, system, busy = read_native_state()
        oldbinding = p.read(source/'native-binding.json')
        assert busy is False and ref == oldbinding['execution_ref']
        assert full_system_parameter_fingerprint(system) == oldbinding['execution_state_sha256']
        assert digest(system) == oldbinding['hardware_state_sha256']
        snapshot = batch/'current-execution-system.cloudpickle'
        with snapshot.open('xb') as stream:
            stream.write(cloudpickle.dumps(system)); stream.flush(); os.fsync(stream.fileno())
        binding = dict(oldbinding, snapshot=str(snapshot), snapshot_sha256=sha(snapshot),
            freshly_observed_at=p.now(), same_execution_state_as_prefix=True)
        p.save(batch/'native-binding.json', binding)
        pins = {}
        for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
            for f in (ROOT/folder).rglob('*.py'):
                pins[str(f)] = sha(f)
        for f in batch.rglob('*.json'):
            if f.name != 'preparation-boundary.json':
                pins[str(f)] = sha(f)
        for f in source.glob('runs/*/*/request.json'):
            pins[str(f)] = sha(f)
        p.save(batch/'source-pins.json', pins)
        p.save(batch/'sdk-worker-config-preflight.json', dict(source_pins=pins,
            producer=str(ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
            input_roots=[str(batch/'preflight')], output_root=str(batch/'preflight'),snapshot=str(snapshot)))
        checks = []
        compile_fixed = compiler_for(profile)
        with PersistentSDK(batch/'sdk-worker-config-preflight.json', log=batch/'sdk-preflight.log') as sdk:
            # Only still-unmeasured suffix: next, middle and last; plus fresh q1_1 references.
            for label, targets in BLOCKS:
                start = starts[label]
                if start == 43:
                    continue
                for index in sorted({start, (start+42)//2, 42}):
                    group = [make_request(plans[q], source/'runs'/label/q,
                        index,1000,profile,'fixed_parallel_diagnostic')[0] for q in targets]
                    compiled = compile_fixed([m.entry for m in group],plans[targets[0]]['wiring'])
                    folder = batch/'preflight'/f'{len(checks):03d}';folder.mkdir(parents=True)
                    bundle = folder/'input.cloudpickle'; output = folder/'proof.json'
                    write_input(bundle,compiled,sample_period_ns=1.,shots=1000,source_pins=pins,
                        fingerprint_module=ROOT/'qcal-agent/src/qmagent/native_program.py')
                    sdk.build(bundle,output)
                    proof = p.read(output)
                    assert proof['numeric_range_passed'] and not proof['issues'] and not proof['sdk_clipping_detected']
                    assert proof['actual_hardware_calls'] == 0 and proof['live_service_mutations'] == 0
                    checks.append(dict(block=label,index=index,proof=str(output),sha256=sha(output)))
        p.save(batch/'preflight-verification.json',dict(passed=True,checks=checks,
            actual_hardware_calls=0,model_calls=0,current_hm_binding=True))
        p.save(batch/'job.json',dict(status='prepared',epoch=str(uuid4()),created_at=p.now(),
            missing_suffix_only=True,maximum_native_calls=59))
        main = p.read(MAIN)
        main['sq_parallel_probe'].update(batch=str(batch),previous_batch=str(source),
            status='remaining_prepared',maximum_native_calls=210,total_scope_unchanged=True)
        p.save(MAIN,main)
    print(json.dumps(dict(batch=str(batch),status='prepared',remaining_native=59,hardware_calls=0)),flush=True)


def execute(batch):
    from qmagent.native_admission import NativeSDKAdmission
    from qmagent.native_sdk_client import PersistentSDK
    from qmagent.reference_requests import make_request
    batch = Path(batch).resolve()
    assert batch.parent == ROOT/'data' and batch.name.startswith('batch-N36C10-sq-parallel-aba-probe-')
    assert p.read(batch/'preflight-verification.json')['passed']
    started = time.monotonic()
    with SessionLock(ROOT/'runtime/parallel-agent-worker'), SessionLock(batch), SessionLock(ROOT):
        job = p.read(batch/'job.json')
        assert job['status'] == 'prepared', 'Once-only owner: never rerun an attempted scope'
        continuation = p.read(batch/'continuation.json') if (batch/'continuation.json').exists() else None
        run_root = Path(continuation['run_root']) if continuation else batch/'runs'
        max_calls = continuation['maximum_native_calls'] if continuation else 210
        job.update(status='running', pid=os.getpid(), parent_pid=os.getppid(), started_at=p.now(),
            deadline=(continuation['original_probe_deadline'] if continuation else
                (p.datetime.now(p.TZ)+p.timedelta(seconds=3600)).isoformat()))
        p.save(batch/'job.json', job)
        p.save(ROOT/'runtime/current_batch.json', dict(batch=str(batch), epoch=job['epoch'],
            source='bounded-two-qubit-fixed-carrier-ABA-diagnostic', created_at=p.now()))
        main = p.read(MAIN)
        main['sq_parallel_probe'].update(status='running', pid=os.getpid(), job=str(batch/'job.json'))
        main['status'] = 'sq_parallel_aba_probe_running_cz_paused'
        p.save(MAIN, main)
        broker = None
        try:
            p.save(batch/'execution-boundary.json', boundary(batch))
            assert all(sha(f) == v for f,v in p.read(batch/'original-source-files.json').items())
            import common
            if common.system_config.get_ray_init_kwargs().get('address') != 'auto':
                raise RuntimeError('Existing Ray only')
            common.connect()
            pins = p.read(batch/'source-pins.json')
            binding = p.read(batch/'native-binding.json')
            profile = p.read(batch/'compiler-profile.json')
            p.save(batch/'sdk-worker-config-execute.json', dict(source_pins=pins,
                producer=str(ROOT/'qcal-agent/src/qmagent/native_sdk_preflight.py'),
                input_roots=[str(batch/'transactions')], output_root=str(batch/'transactions'),
                snapshot=binding['snapshot']))
            with PersistentSDK(batch/'sdk-worker-config-execute.json', log=batch/'sdk-execute.log') as sdk:
                admission = NativeSDKAdmission(batch, binding, pins, sdk)
                admission.observe()
                def before_submit(b, group, compiled, tx):
                    if p.datetime.now(p.TZ) >= p.datetime.fromisoformat(job['deadline']):
                        raise InterruptedError('Bounded probe deadline reached')
                    assert b.stats['native_tasks'] < max_calls
                    admission(b, group, compiled, tx)
                compiler = compiler_for(profile)
                broker = FixedProbeAcquisition(ROOT, batch, compiler=compiler,
                    before_submit=before_submit, max_parallel_width=2)
                blocks = []
                for label, targets in BLOCKS:
                    block_start = time.monotonic()
                    plans = {q:p.read(run_root/label/q/'request.json') for q in targets}
                    index = continuation['starts'][label] if continuation else 0
                    if index == 43:
                        continue
                    assert all(contiguous_prefix(run_root/label/q,plans[q]) == index for q in targets)
                    while index < 43:
                        if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
                            raise InterruptedError('Stop at saved frame boundary')
                        group = []; count = None
                        for q in targets:
                            member, n = make_request(plans[q], run_root/label/q, index,
                                1000, profile, 'fixed_parallel_diagnostic')
                            assert count is None or n == count
                            count = n; group.append(member)
                        compiled = compiler([m.entry for m in group], plans[targets[0]]['wiring'])
                        assert set(compiled[2]['qubits']) == set(targets)
                        broker.wiring = plans[targets[0]]['wiring']
                        broker._execute_group(group, compiled)
                        for m in group:
                            m.future.result(timeout=0)
                        index += count
                        p.save(batch/'progress.json', dict(at=p.now(), block=label,
                            saved_in_block=index, stats=broker.snapshot(), elapsed_seconds=time.monotonic()-started))
                        if index == 2:
                            for q in targets:
                                a = analyze_run(run_root/label/q, plans[q])
                                metrics = a.get('reference_iq', {}).get('metrics', {})
                                if not a['reference_context'].get('matched'):
                                    raise RuntimeError('Reference declaration mismatch; no signal acquisition')
                                if (metrics.get('assignment_fidelity', 0) < .7
                                        or min(metrics.get('f0', 0), metrics.get('f1', 0)) < .65):
                                    raise RuntimeError('Fresh nominal references unusable; preserve and stop: '+q)
                        if index % 10 == 3 or index == 43:
                            print('SAVED', label, index, 'native', broker.stats['returned_tasks'], flush=True)
                    analyses = {q:analyze_run(run_root/label/q, plans[q]) for q in targets}
                    blocks.append(dict(label=label, targets=targets,
                        wall_seconds=time.monotonic()-block_start,
                        summaries={q:dict(reference_iq=a.get('reference_iq'), fit_result=a.get('fit_result'),
                            quality=a.get('quality'), reference_context=a['reference_context']) for q,a in analyses.items()}))
                    p.save(batch/'block-results.json', blocks)
                job['status'] = 'acquisition_completed_quality_separate'
        except BaseException as exc:
            job.update(status='stopped_preserve_no_retry', error=repr(exc), traceback=traceback.format_exc())
            p.save(batch/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(), no_retry=True))
        finally:
            job.update(finished_at=p.now(), elapsed_seconds=time.monotonic()-started,
                stats=broker.snapshot() if broker else {}, physical_calibration_accepted=False, model_calls=0)
            p.save(batch/'job.json', job)
            originals = p.read(batch/'original-source-files.json')
            p.save(batch/'original-preservation.json', dict(unchanged=all(sha(f)==v for f,v in originals.items()),
                sha256=originals, calibration_labels_updated=False, model_calls=0))
            main = p.read(MAIN)
            main['sq_parallel_probe'].update(status=job['status'], finished_at=job['finished_at'],
                pid=None, stats=job['stats'], result=str(batch/'job.json'))
            main['status'] = 'sq_parallel_aba_probe_closed_cz_paused'
            p.save(MAIN, main)
            print(json.dumps(job, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--prepare-from-zero-call-failure', type=Path)
    mode.add_argument('--prepare-remaining', type=Path)
    mode.add_argument('--execute', type=Path)
    args = parser.parse_args()
    if args.prepare_remaining:
        prepare_remaining(args.prepare_remaining)
    elif args.prepare or args.prepare_from_zero_call_failure:
        prepare(args.prepare_from_zero_call_failure)
    else:
        execute(args.execute)
