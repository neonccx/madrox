"""One fixed, data-supported spectrum window per selected SQ33 target."""
from pathlib import Path
from copy import deepcopy
import argparse
import json
import os
import subprocess
import sys
from uuid import uuid4
from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock
from qmagent.batch.run_sq33_saved_resume import ROOT, REPORT, sha


def prepare(source):
    source = Path(source).resolve()
    closure = p.read(REPORT/'policy-resume-closed-audit.json')
    review_root = REPORT/'eight-spectrum-window-native-review'
    review = p.read(review_root/'verification.json')
    assert Path(closure['batch']) == source and closure['workers_absent']
    assert closure['unresolved_markers'] == 0 and closure['all_raw_file_sha256_reverified'] == 57737
    assert p.read(source/'job.json')['status'] == 'batch_attempted'
    for pid in [48252, 55376]:
        result = subprocess.run(['powershell', '-NoProfile', '-Command',
            f'Get-CimInstance Win32_Process -Filter "ProcessId = {pid}" | '
            'Select-Object ProcessId,CommandLine | ConvertTo-Json'], capture_output=True, text=True, check=True)
        assert not result.stdout.strip(), result.stdout
    from qcal_control.interlocks import require_idle
    require_idle(ROOT)
    archive = p.read(REPORT/'before-ramsey-keep-settings/source-check.json')['sources']
    for name, digest in p.read(source/'source-pins.json').items():
        if sha(name) != digest:
            assert archive[name]['sha256'] == digest and sha(archive[name]['archive']) == digest
    stamp = p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch = ROOT/'data'/('batch-N36C10-sq33-tail-windows-'+stamp)
    batch.mkdir(exist_ok=False)
    m = deepcopy(p.read(source/'batch.json'))
    m.update(batch=str(batch), epoch=str(uuid4()), status='prepared', resume_from=str(source),
        previous_owner_job=str(source/'job.json'), mixed_cz_enabled=False, calibration_complete=False,
        controller_recovery='One saved-tail-directed 50%-overlap spectroscopy window per target; Gaussian Pi variant; no automatic further windows')
    m.pop('finished_at', None)
    selected = {row['qubit']: row for row in review['cases']}
    assert len(selected) == 8
    from qmagent.local_lab import LocalLabAgent
    lab = p.read(source/'lab_config.json')
    actions = {}
    for entry in m['qubits']:
        q = entry['qubit']
        session = Path(entry['session'])
        config = p.read(source/'execution-configs'/(q+'.json'))
        if q in selected:
            case = selected[q]
            assert all(sha(name) == digest for name, digest in case['source_files'].items())
            candidate = p.read(review_root/(q+'.candidate-config.json'))
            diff = {k for k in config if config[k] != candidate[k]}
            assert diff == {'parameter_limits'}
            assert {k for k in config['parameter_limits']
                    if config['parameter_limits'][k] != candidate['parameter_limits'][k]} == {'drive_frequency_hz'}
            config = candidate
        config_path = batch/'execution-configs'/(q+'.json')
        p.save(config_path, config)
        action = dict(qubit=q, action='one_tail_window' if q in selected else 'preserve_needs_review',
                      session=str(session), session_sha256=sha(session/'session.json'))
        if q in selected:
            action.update(entry_tool='sq.spectroscopy', entry_scan=selected[q]['scan'],
                          source_files=selected[q]['source_files'], direction=selected[q]['direction'])
            previous = session/'prepared_plan.json'
            saved = batch/'before-prepare'/(q+'.json')
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(previous.read_bytes())
            agent = LocalLabAgent(ROOT, pipeline=p, session_directory=session,
                agent_config=config | dict(runtime_execution_config=dict(path=str(config_path),
                    sha256=sha(config_path), source='Prospective fixed tail window; original config unchanged')),
                lab_config=lab | dict(qubit_id=q))
            plan = agent.prepare('sq.spectroscopy', action['entry_scan'])
            assert len(plan['points']) == 203 and plan['excitation_variant']
            assert not any(point.get('spectroscopy') for point in plan['points'])
            p.save(batch/'verified-next-plans'/(q+'.json'), plan)
            action['plan_sha256'] = p.sha256_json(plan)
        actions[q] = action
        entry.update(previous_owner_status=entry['status'], recovery_action=action['action'], status='prepared')
        if q in selected:
            for key in ['started_at', 'finished_at', 'error_type', 'reason']:
                entry.pop(key, None)
    p.save(batch/'resume-actions.json', actions)
    for name in ['lab_config.json', 'native-binding.json', 'compiler-profile.json']:
        (batch/name).write_bytes((source/name).read_bytes())
    pins = {}
    for folder in ['qcal-agent/src/qmagent', 'qcal-control/src/qcal_control']:
        for path in (ROOT/folder).rglob('*.py'):
            pins[str(path)] = sha(path)
    for path in (batch/'execution-configs').glob('*.json'):
        pins[str(path)] = sha(path)
    for path in (batch/'verified-next-plans').glob('*.json'):
        pins[str(path)] = sha(path)
    pins[str(batch/'resume-actions.json')] = sha(batch/'resume-actions.json')
    for entry in m['qubits']:
        session = Path(entry['session'])
        for name in ['hardware_snapshot.json', 'agent_config.json', 'session_origin.json',
                     'session_skill.md', 'session_skill_manifest.json']:
            pins[str(session/name)] = sha(session/name)
        for path in (session/'session_skills').rglob('*'):
            if path.is_file():
                pins[str(path)] = sha(path)
    p.save(batch/'source-pins.json', pins)
    p.save(batch/'batch.json', m)
    p.save(batch/'source-resume-boundary.json', dict(source=str(source),
        closure_receipt=str(REPORT/'policy-resume-closed-audit.json'),
        range_review=str(review_root/'verification.json'), changed_targets=sorted(selected),
        first_window_points=1624, no_further_spectroscopy_windows=True,
        goal_started_at=m['goal_started_at'], cz_enabled=False, hardware_calls=0))
    p.save(batch/'job.json', dict(status='prepared', batch=str(batch), root=str(ROOT),
                                epoch=m['epoch'], model=m['model']))
    return batch


def execute(batch, *, run_gate=None, execution_config_source='Prospective fixed tail window; original config unchanged'):
    from qmagent.batch.run_parallel_chip_batch import run
    from qmagent.parallel_acquisition import ParallelAcquisition
    from qmagent.native_admission import NativeSDKAdmission
    from qmagent.native_sdk_client import PersistentSDK
    from qmagent.local_lab import LocalLabAgent
    from qmagent.sq_resume import resume_saved_work
    from qmagent.spectrum_window_followup import start_window_once
    from qcal_control.stable_readout import stable_readout_compiler
    from qcal_control.parallel_sq import compile_parallel_points
    from qcal_control.interlocks import require_idle
    batch = Path(batch).resolve()
    job = p.read(batch/'job.json')
    if job['status'] != 'dispatched' or (batch/'execution-intent.json').exists():
        raise ValueError('One fresh dispatched execution required')
    require_idle(ROOT, scan_legacy=True)
    p.save(batch/'execution-intent.json', dict(pid=os.getpid(), epoch=job['epoch'], at=p.now(), cz_enabled=False))
    import common
    common.connect()
    pins = p.read(batch/'source-pins.json')
    binding = p.read(batch/'native-binding.json')
    p.save(batch/'sdk-worker-config.json', dict(source_pins=pins,
        producer=str(Path(__file__).parents[1]/'native_sdk_preflight.py'),
        input_roots=[str(batch/'transactions')], output_root=str(batch/'transactions'), snapshot=binding['snapshot']))
    job.update(status='running', pid=os.getpid(), started_at=p.now())
    p.save(batch/'job.json', job)
    m = p.read(batch/'batch.json')
    try:
        with PersistentSDK(batch/'sdk-worker-config.json', log=batch/'sdk-worker.log') as sdk:
            admission = NativeSDKAdmission(batch, binding, pins, sdk)
            admission.observe()
            profile = p.read(batch/'compiler-profile.json')
            compiler = stable_readout_compiler(compile_parallel_points, {e['qubit'] for e in m['qubits']},
                readout_los=profile['readout_los'], max_if_ghz=.4)
            def broker_factory(root, destination):
                broker = ParallelAcquisition(root, destination, compiler=compiler, coalesce_seconds=.2,
                    max_parallel_width=33, before_submit=admission)
                broker.compiler_profile = profile
                return broker
            actions = p.read(batch/'resume-actions.json')
            class BoundedAgent(LocalLabAgent):
                def __init__(self, *args, **kwargs):
                    config_path = batch/'execution-configs'/(kwargs['agent_config']['qubit_id']+'.json')
                    config = p.read(config_path)
                    config['runtime_execution_config'] = dict(path=str(config_path), sha256=sha(config_path),
                        source=execution_config_source)
                    kwargs['agent_config'] = config
                    super().__init__(*args, **kwargs)
                def run(self, tool, scan=None):
                    if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
                        raise InterruptedError('Stop before next acquisition')
                    self.p.broker.assert_healthy()
                    if run_gate is not None:
                        run_gate(self, self.tool(tool), scan, actions[self.config['qubit_id']], batch)
                    if self.tool(tool) == 'sq.spectroscopy' and not getattr(self, '_window_entry_submitting', False):
                        raise ValueError('Fixed single tail window already consumed; no automatic additional spectrum')
                    return super().run(tool, scan)
                def auto(self, count):
                    action = actions[self.config['qubit_id']]
                    if action['action'] == 'preserve_needs_review':
                        return None
                    start_window_once(self, batch, action)
                    return resume_saved_work(self, count, super().auto)
            run(batch, m, root=ROOT, broker_factory=broker_factory, agent_factory=BoundedAgent)
            m['timing']['goal_wall_seconds'] = (p.datetime.now(p.TZ)-p.datetime.fromisoformat(m['goal_started_at'])).total_seconds()
            m['timing']['within_target'] = m['timing']['goal_wall_seconds'] <= 1800
            p.save(batch/'batch.json', m)
        job.update(status=m['status'], finished_at=p.now())
    except BaseException as exc:
        job.update(status='blocked', error_type=type(exc).__name__, reason=str(exc), finished_at=p.now())
        raise
    finally:
        p.save(batch/'job.json', job)
        p.save(ROOT/'runtime/active_parallel_batch.json', dict(batch=str(batch), job=str(batch/'job.json'),
            status=job['status'], pid=os.getpid(), log=str(batch/'campaign.log')))


def launch(batch):
    batch = Path(batch).resolve()
    if not p.read(batch/'actual-plan-native-preflight/verification.json')['passed']:
        raise ValueError('Actual Gaussian-Pi plan preflight required')
    with SessionLock(ROOT/'runtime/parallel-agent-worker'), SessionLock(batch):
        job = p.read(batch/'job.json')
        if job['status'] != 'prepared':
            raise ValueError('Fresh prepared job required')
        job.update(status='dispatched', dispatched_at=p.now())
        p.save(batch/'job.json', job)
    env = dict(os.environ)
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    with (batch/'campaign.log').open('ab') as output:
        child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', '-u', '-m',
            'qmagent.batch.run_sq33_tail_windows', '--execute', str(batch)], cwd=ROOT,
            stdout=output, stderr=subprocess.STDOUT, env=env,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    p.save(ROOT/'runtime/active_parallel_batch.json', dict(batch=str(batch), job=str(batch/'job.json'),
        status='dispatched', pid=child.pid, log=str(batch/'campaign.log')))
    return dict(batch=str(batch), launcher_pid=child.pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', type=Path)
    group.add_argument('--launch', type=Path)
    group.add_argument('--execute', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(batch=str(prepare(args.prepare)), hardware_calls=0)))
    elif args.launch:
        print(json.dumps(launch(args.launch)))
    else:
        execute(args.execute)


if __name__ == '__main__':
    main()
