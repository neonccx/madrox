"""One saved spectrum grid at each of three newly supported readout pairs."""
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


SELECTED = {'q7_7': 16, 'q9_9': 12, 'q9_11': 13}


def prepare(source):
    from qmagent.local_lab import LocalLabAgent
    from qmagent.bias_response import provisional_validation
    from qmagent.readout_context_followup import validate_new_readout
    from qmagent.sq_resume import acquisition_call_budget
    from qcal_control.interlocks import require_idle
    source = Path(source).resolve()
    closure = p.read(REPORT/'tail-windows-closed-audit.json')
    assert Path(closure['batch']) == source and closure['workers_absent']
    assert closure['unresolved_markers'] == 0 and closure['all_raw_file_sha256_reverified'] == 60817
    assert p.read(source/'job.json')['status'] == 'batch_attempted'
    for pid in [47124, 11908]:
        result = subprocess.run(['powershell', '-NoProfile', '-Command',
            f'Get-CimInstance Win32_Process -Filter "ProcessId = {pid}" | '
            'Select-Object ProcessId,CommandLine | ConvertTo-Json'], capture_output=True, text=True, check=True)
        assert not result.stdout.strip(), result.stdout
    require_idle(ROOT)
    archive = p.read(REPORT/'before-readout-context-resume/source-check.json')['sources']
    for name, digest in p.read(source/'source-pins.json').items():
        if sha(name) != digest:
            assert archive[name]['sha256'] == digest and sha(archive[name]['archive']) == digest
    stamp = p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch = ROOT/'data'/('batch-N36C10-sq33-readout-context-'+stamp)
    batch.mkdir(exist_ok=False)
    m = deepcopy(p.read(source/'batch.json'))
    m.update(batch=str(batch), epoch=str(uuid4()), status='prepared', resume_from=str(source),
        previous_owner_job=str(source/'job.json'), mixed_cz_enabled=False, calibration_complete=False,
        controller_recovery='Three saved supported new readout contexts; unchanged existing frequency grids; first gate requires this-intent matching usable IQ')
    m.pop('finished_at', None)
    lab = p.read(source/'lab_config.json')
    actions = {}
    for entry in m['qubits']:
        q = entry['qubit']
        session = Path(entry['session'])
        config_path = batch/'execution-configs'/(q+'.json')
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_bytes((source/'execution-configs'/(q+'.json')).read_bytes())
        config = p.read(config_path)
        action = dict(qubit=q, session=str(session), session_sha256=sha(session/'session.json'),
            action='one_tail_window' if q in SELECTED else 'preserve_needs_review')
        if q in SELECTED:
            state = p.state(session)
            p.require_no_uncertain_tasks(session)
            assert not any(a['status'] == 'pending_review' for a in state['attempts'])
            assert len(state['attempts']) + 10 <= config['max_experiments']
            calls, limit = acquisition_call_budget(state['attempts'], config, 'sq.iqraw', 'iq_initial')
            assert calls < limit
            attempt = session/'attempts'/f'{SELECTED[q]:04d}'
            obs = p.read(attempt/'observation.json')
            analysis = p.read(attempt/'analysis.json')
            review = p.read(attempt/'model_review.json')
            proposal = p.read(attempt/'model_proposal.json')
            assert obs['tool'] == 'sq.s21_zpa2d' and obs['acquisition_coverage'] == dict(complete=True, expected_points=210, saved_points=210)
            assert proposal['observation_sha256'] == p.sha256_json(obs)
            assert proposal['generation']['returned_model'] == 'gpt-6.1-sol' and proposal['generation']['http_status'] == 200
            assert review['calibration_success'] and review['next_experiment'] == 'sq.spectroscopy'
            supported = provisional_validation(analysis)
            assert supported['status'] == 'ready_for_validation'
            agent = LocalLabAgent(ROOT, pipeline=p, session_directory=session, agent_config=config,
                lab_config=lab | dict(qubit_id=q))
            snapshot = agent.seed_snapshot(session)
            seed = next(v for v in snapshot['registry_snapshot'] if v['__name__'] == q)
            current = dict(readout_frequency_hz=seed['fread']*1e9, z_bias=seed['ReadIn']['zpa'])
            paired = validate_new_readout(obs['current_parameters'], review['calibrated_parameters'],
                [v['parameters'] for v in supported['points']], current)
            original = p.read(source/'resume-actions.json')[q]
            scan = original['entry_scan']
            source_files = {str(attempt/name): sha(attempt/name) for name in
                ['observation.json', 'analysis.json', 'model_review.json', 'model_proposal.json']}
            action.update(entry_tool='sq.spectroscopy', entry_scan=scan, direction=original['direction'],
                source_files=source_files, old_readout_context=obs['current_parameters'],
                new_readout_context=paired, remaining_initial_iq_calls=limit-calls,
                remaining_decisions=config['max_experiments']-len(state['attempts']),
                purpose='Different saved readout context, not another tail expansion or failed-context replay')
            saved = batch/'before-prepare'/(q+'.json')
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes((session/'prepared_plan.json').read_bytes())
            agent.config['runtime_execution_config'] = dict(path=str(config_path), sha256=sha(config_path),
                source='Same bounds and budgets; one new saved readout context')
            plan = agent.prepare('sq.spectroscopy', scan)
            assert len(plan['points']) == 203 and plan['excitation_variant']
            assert not any(point.get('spectroscopy') for point in plan['points'])
            assert plan['scan'] == scan
            p.save(batch/'verified-next-plans'/(q+'.json'), plan)
            action['plan_sha256'] = p.sha256_json(plan)
        actions[q] = action
        entry.update(previous_owner_status=entry['status'], recovery_action=action['action'], status='prepared')
        if q in SELECTED:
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
        for name in ['hardware_snapshot.json', 'agent_config.json', 'session_origin.json', 'session_skill.md', 'session_skill_manifest.json']:
            pins[str(session/name)] = sha(session/name)
        for path in (session/'session_skills').rglob('*'):
            if path.is_file():
                pins[str(path)] = sha(path)
    p.save(batch/'source-pins.json', pins)
    p.save(batch/'batch.json', m)
    p.save(batch/'source-resume-boundary.json', dict(source=str(source),
        closure_receipt=str(REPORT/'tail-windows-closed-audit.json'),
        closure_receipt_sha256=sha(REPORT/'tail-windows-closed-audit.json'),
        selected=SELECTED, preserved_targets=30, first_spectrum_points=609,
        configs_byte_identical=True, goal_started_at=m['goal_started_at'], cz_enabled=False))
    p.save(batch/'job.json', dict(status='prepared', batch=str(batch), root=str(ROOT), epoch=m['epoch'], model=m['model']))
    return batch


def execute(batch):
    from qmagent.batch.run_sq33_tail_windows import execute as maintained_execute
    from qmagent.readout_context_followup import gate
    batch = Path(batch).resolve()
    assert batch.name.startswith('batch-N36C10-sq33-readout-context-')
    actions = p.read(batch/'resume-actions.json')
    assert {q for q, a in actions.items() if a['action'] == 'one_tail_window'} == set(SELECTED)
    maintained_execute(batch, run_gate=gate,
        execution_config_source='Same bounds and budgets; one new saved readout context')


def launch(batch):
    batch = Path(batch).resolve()
    assert p.read(batch/'actual-plan-native-preflight/verification.json')['passed']
    assert batch.name.startswith('batch-N36C10-sq33-readout-context-')
    with SessionLock(ROOT/'runtime/parallel-agent-worker'), SessionLock(batch):
        job = p.read(batch/'job.json')
        assert job['status'] == 'prepared'
        job.update(status='dispatched', dispatched_at=p.now())
        p.save(batch/'job.json', job)
    env = dict(os.environ)
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    with (batch/'campaign.log').open('ab') as output:
        child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', '-u', '-m',
            'qmagent.batch.run_sq33_readout_context_resume', '--execute', str(batch)], cwd=ROOT,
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
