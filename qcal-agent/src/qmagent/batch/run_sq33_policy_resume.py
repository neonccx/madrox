"""New bounded SQ intent for saved q7_3 decision and first q1_11 validation.

Execution reuses the maintained single-owner executor, native SDK admission and
frozen original session skills. No CZ executor is created.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
from uuid import uuid4

from qmagent import lab_pipeline as p
from qmagent.batch.run_sq33_saved_resume import ROOT, REPORT, sha, launch


def prepare(source):
    source = Path(source).resolve()
    closure = p.read(REPORT/'saved-resume-closed-audit.json')
    markers = p.read(REPORT/'saved-resume-marker-boundary-audit.json')
    oldjob = p.read(source/'job.json')
    if (Path(closure['batch']).resolve() != source or oldjob['status'] != 'batch_attempted'
            or not oldjob.get('finished_at') or markers['unresolved_markers'] != 0
            or closure['all_saved_raw_points_reverified'] != 54745):
        raise ValueError('Exact closed, fully audited source owner required')
    result = subprocess.run(['powershell', '-NoProfile', '-Command',
        'Get-CimInstance Win32_Process -Filter "ProcessId = '+str(int(oldjob['pid']))+
        '" | Select-Object ProcessId,CommandLine | ConvertTo-Json'],
        capture_output=True, text=True, encoding='utf8', check=True)
    if result.stdout.strip():
        raise ValueError('Prior PID exists; inspect identity before preparing')
    from qcal_control.interlocks import require_idle
    require_idle(ROOT)
    archives = p.read(REPORT/'before-policy-recovery/source-check.json')['sources']
    for name, digest in p.read(source/'source-pins.json').items():
        if sha(name) != digest:
            archived = archives.get(name, {})
            if archived.get('sha256') != digest or sha(archived['archive']) != digest:
                raise ValueError('Old frozen source lacks exact preserved bytes: '+name)
    prior = p.read(source/'batch.json')
    stamp = p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch = ROOT/'data'/('batch-N36C10-sq33-policy-resume-'+stamp)
    batch.mkdir(exist_ok=False)
    manifest = deepcopy(prior)
    manifest.update(batch=str(batch), epoch=str(uuid4()), status='prepared',
        resume_from=str(source), goal_started_at=prior['goal_started_at'],
        previous_owner_job=str(source/'job.json'),
        previous_native_stats=p.read(source/'parallel-hardware-status.json'),
        controller_recovery='Saved q7_3 unresolved Ramsey decision; distinct q1_11 independent IQ budget',
        mixed_cz_enabled=False, calibration_complete=False)
    manifest.pop('finished_at', None)
    actions = {}
    lab = p.read(source/'lab_config.json')
    from qmagent.local_lab import LocalLabAgent
    for entry in manifest['qubits']:
        q = entry['qubit']
        session = Path(entry['session'])
        state = p.state(session)
        action = ('saved_decision' if q == 'q7_3' else
                  'independent_iq_next_stage' if q == 'q1_11' else 'preserve_needs_review')
        config = p.read(source/'execution-configs'/(q+'.json'))
        if q == 'q7_3':
            pending = [a for a in state['attempts'] if a['status'] == 'pending_review']
            if len(pending) != 1 or pending[0]['stage_id'] != 'drive_refinement':
                raise ValueError('Exact saved q7_3 Ramsey decision required')
            obs = p.read(session/pending[0]['path']/'observation.json')
            if not obs['acquisition_coverage']['complete'] or len(obs['cloud_points']) != 402:
                raise ValueError('Incomplete saved Ramsey observation')
        if q == 'q1_11':
            if (any(a['status'] == 'pending_review' for a in state['attempts'])
                    or p.RouteState.from_dict(state['route']).next_stage().stage_id != 'iq_validation'
                    or any(a['stage_id'] == 'iq_validation' for a in state['attempts'])):
                raise ValueError('First independent IQ at the updated readout setting required')
            config['stage_call_budgets'] = {'iq_validation': 2}
        config_path = batch/'execution-configs'/(q+'.json')
        p.save(config_path, config)
        runtime_config = config | dict(runtime_execution_config=dict(path=str(config_path),
            sha256=sha(config_path), source='prospective SQ continuation; old session configuration unchanged'))
        if q == 'q1_11':
            previous = session/'prepared_plan.json'
            target = batch/'before-prepare'/(q+'.json')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(previous.read_bytes())
            agent = LocalLabAgent(ROOT, pipeline=p, session_directory=session,
                agent_config=runtime_config, lab_config=lab | dict(qubit_id=q))
            plan = agent.prepare('sq.iqraw', {})
            if len(plan['points']) != 2:
                raise ValueError('Exactly one fresh independent 0/1 pair required')
            p.save(batch/'verified-next-plans'/(q+'.json'), plan)
        actions[q] = dict(action=action, session=str(session),
            session_sha256=sha(session/'session.json'),
            pending_sources={str(session/a['path']/'observation.json'):
                             sha(session/a['path']/'observation.json')
                             for a in state['attempts'] if a['status'] == 'pending_review'})
        entry.update(previous_owner_status=entry['status'], status='prepared', recovery_action=action)
        if action != 'preserve_needs_review':
            entry['reason'] = ''
    p.save(batch/'resume-actions.json', actions)
    for name in ['lab_config.json', 'native-binding.json', 'compiler-profile.json']:
        (batch/name).write_bytes((source/name).read_bytes())
    pins = {}
    for folder in ['qcal-agent/src/qmagent', 'qcal-control/src/qcal_control']:
        for path in (ROOT/folder).rglob('*.py'):
            pins[str(path)] = sha(path)
    for path in (batch/'execution-configs').glob('*.json'):
        pins[str(path)] = sha(path)
    pins[str(batch/'resume-actions.json')] = sha(batch/'resume-actions.json')
    for entry in manifest['qubits']:
        session = Path(entry['session'])
        for name in ['hardware_snapshot.json', 'agent_config.json', 'session_origin.json',
                     'session_skill.md', 'session_skill_manifest.json']:
            pins[str(session/name)] = sha(session/name)
        for path in (session/'session_skills').rglob('*'):
            if path.is_file():
                pins[str(path)] = sha(path)
    p.save(batch/'source-pins.json', pins)
    p.save(batch/'batch.json', manifest)
    p.save(batch/'source-resume-boundary.json', dict(source=str(source),
        closure_receipt=str(REPORT/'saved-resume-closed-audit.json'),
        markers_receipt=str(REPORT/'saved-resume-marker-boundary-audit.json'),
        hardware_replayed=False, goal_started_at=manifest['goal_started_at'],
        changed_targets=['q7_3', 'q1_11'], cz_enabled=False))
    p.save(batch/'job.json', dict(status='prepared', epoch=manifest['epoch'],
        batch=str(batch), root=str(ROOT), model=manifest['model']))
    p.save(ROOT/'runtime/current_batch.json', dict(batch=str(batch), epoch=manifest['epoch'],
        source='sq33-contained-policy-and-independent-iq-continuation', created_at=p.now()))
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--prepare', type=Path)
    options.add_argument('--launch', type=Path)
    args = parser.parse_args()
    import json
    print(json.dumps(dict(batch=str(prepare(args.prepare)), hardware_calls=0)
                     if args.prepare else launch(args.launch)))


if __name__ == '__main__':
    main()
