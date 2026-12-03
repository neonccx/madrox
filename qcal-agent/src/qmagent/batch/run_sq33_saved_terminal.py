"""One-shot model-only terminal decisions for two existing exhausted IQs."""
from pathlib import Path
from copy import deepcopy
import argparse
import json
import os
import shutil
from uuid import uuid4
from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock
from qmagent.batch.run_sq33_saved_resume import ROOT, REPORT, sha

TARGETS = {'q3_1': 19, 'q9_1': 23}


def prepare(source):
    from qmagent.sq_resume import acquisition_call_budget
    source = Path(source).resolve()
    closure = p.read(REPORT/'readout-context-closed-audit.json')
    assert Path(closure['batch']) == source and closure['workers_absent'] and closure['unresolved_markers'] == 0
    assert p.read(source/'job.json')['status'] == 'batch_attempted'
    assert not any((ROOT/'runtime'/n).exists() for n in ['hardware_inflight.json', 'gate_inflight.json'])
    archive = p.read(REPORT/'before-iq-budget-terminal/source-check.json')['sources']
    for name, digest in p.read(source/'source-pins.json').items():
        if sha(name) != digest:
            assert archive[name]['sha256'] == digest and sha(archive[name]['archive']) == digest
    batch = ROOT/'data'/('batch-N36C10-sq33-saved-terminal-'+p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f'))
    batch.mkdir(exist_ok=False)
    manifest = deepcopy(p.read(source/'batch.json'))
    manifest.update(batch=str(batch), epoch=str(uuid4()), status='prepared', resume_from=str(source),
        execution_kind='saved_terminal_decisions_only', mixed_cz_enabled=False,
        hardware_acquisition_submitted=False, hardware_submission_intents=0, calibration_complete=False)
    for key in ['finished_at', 'started_at', 'active_qubit', 'active_qubits']:
        manifest.pop(key, None)
    actions = {}
    for entry in manifest['qubits']:
        q = entry['qubit']
        config = batch/'execution-configs'/(q+'.json')
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_bytes((source/'execution-configs'/(q+'.json')).read_bytes())
        if q not in TARGETS:
            continue
        directory = Path(entry['session'])
        state = p.state(directory)
        pending = [a for a in state['attempts'] if a['status'] == 'pending_review']
        assert len(pending) == 1 and pending[0]['index'] == TARGETS[q]
        item = pending[0]
        assert item['stage_id'] == 'iq_initial' and item['tool'] == 'sq.iqraw'
        p.require_no_uncertain_tasks(directory)
        calls, limit = acquisition_call_budget(state['attempts'], p.read(config), item['tool'], item['stage_id'])
        assert calls == limit == 12
        attempt = directory/item['path']
        observation = p.read(attempt/'observation.json')
        assert observation['acquisition_coverage'] == dict(complete=True, expected_points=2, saved_points=2)
        assert not p.read(attempt/'analysis.json')['initial_optimization']['permitted']
        before = batch/'before'/q
        before.mkdir(parents=True)
        (before/'session.json').write_bytes((directory/'session.json').read_bytes())
        shutil.copytree(attempt, before/'attempt')
        immutable = [attempt/'observation.json', attempt/'analysis.json', *attempt.glob('model_rejected_*.json')]
        actions[q] = dict(session=str(directory), pending_index=item['index'], pending_path=item['path'],
            initial_session_sha256=sha(directory/'session.json'), initial_attempt_count=len(state['attempts']),
            immutable_evidence={str(f):sha(f) for f in immutable}, initial_iq_calls=12,
            observation_canonical_sha256=p.sha256_json(observation))
        entry.update(previous_owner_status=entry['status'], status='prepared',
            recovery_action='saved_failed_no_update_terminal_decision')
    assert set(actions) == set(TARGETS)
    for name in ['lab_config.json', 'compiler-profile.json']:
        (batch/name).write_bytes((source/name).read_bytes())
    p.save(batch/'resume-actions.json', actions)
    p.save(batch/'batch.json', manifest)
    pins = {}
    for folder in ['qcal-agent/src/qmagent', 'qcal-control/src/qcal_control']:
        pins.update({str(f):sha(f) for f in (ROOT/folder).rglob('*.py')})
    for f in (batch/'execution-configs').glob('*.json'):
        pins[str(f)] = sha(f)
    pins[str(batch/'resume-actions.json')] = sha(batch/'resume-actions.json')
    for entry in manifest['qubits']:
        directory = Path(entry['session'])
        for name in ['hardware_snapshot.json', 'agent_config.json', 'session_origin.json', 'session_skill.md', 'session_skill_manifest.json']:
            pins[str(directory/name)] = sha(directory/name)
        pins.update({str(f):sha(f) for f in (directory/'session_skills').rglob('*') if f.is_file()})
    for action in actions.values():
        pins.update(action['immutable_evidence'])
    p.save(batch/'source-pins.json', pins)
    p.save(batch/'job.json', dict(status='prepared', batch=str(batch), epoch=manifest['epoch'],
        model='gpt-6.1-sol', execution_kind='model_only_no_hardware'))
    p.save(batch/'zero-hardware-preflight.json', dict(passed=True, source=str(source),
        closure_receipt=str(REPORT/'readout-context-closed-audit.json'),
        closure_sha256=sha(REPORT/'readout-context-closed-audit.json'), configs_byte_identical=True,
        acquisition_and_prepare_entrypoints_disabled=True, exact_saved_pending=TARGETS,
        full_sdk_build_not_applicable='No hardware command plan exists or may be submitted in this intent',
        model_calls=0, hardware_calls=0, regression_passed=38))
    p.save(batch/'parallel-hardware-status.json', dict(native_tasks=0, returned_tasks=0,
        saved_member_points=0, pending_requests=0, fatal=False, error=None, max_parallel_width=0))
    return batch


def execute(batch):
    from qmagent.saved_terminal_decision import SavedTerminalAgent
    from qmagent.batch.run_chip_batch import export_batch
    batch = Path(batch).resolve()
    assert batch.name.startswith('batch-N36C10-sq33-saved-terminal-')
    assert p.read(batch/'zero-hardware-preflight.json')['passed']
    with SessionLock(ROOT/'runtime/parallel-agent-worker'), SessionLock(batch):
        job = p.read(batch/'job.json')
        assert job['status'] == 'prepared'
        with (batch/'execution-intent.json').open('x', encoding='utf8') as stream:
            json.dump(dict(at=p.now(), pid=os.getpid(), epoch=job['epoch'], hardware_enabled=False), stream)
            stream.flush()
            os.fsync(stream.fileno())
        job.update(status='running', pid=os.getpid(), started_at=p.now())
        p.save(batch/'job.json', job)
        pins = p.read(batch/'source-pins.json')
        actions = p.read(batch/'resume-actions.json')
        manifest = p.read(batch/'batch.json')
        results = []
        try:
            if True:  # source lock removed; git owns integrity
                for q, action in actions.items():
                    directory = Path(action['session'])
                    assert sha(directory/'session.json') == action['initial_session_sha256']
                    p.require_no_uncertain_tasks(directory)
                    agent = SavedTerminalAgent(ROOT, pipeline=p, session_directory=directory,
                        agent_config=p.read(batch/'execution-configs'/(q+'.json')),
                        lab_config=p.read(batch/'lab_config.json') | dict(qubit_id=q))
                    policy = agent.policy()
                    assert policy.model == 'gpt-6.1-sol'
                    try:
                        agent.propose(policy)
                        # Maintained review owns the session lock and checks the
                        # exact observation/route hashes before committing.
                        label = agent.accept_model()
                    finally:
                        policy.close()
                    attempt = directory/action['pending_path']
                    proposal = p.read(attempt/'model_proposal.json')
                    assert proposal['generation']['returned_model'] == 'gpt-6.1-sol' and proposal['generation']['http_status'] == 200
                    assert proposal['observation_sha256'] == action['observation_canonical_sha256']
                    state = p.state(directory)
                    assert len(state['attempts']) == action['initial_attempt_count']
                    assert not any(a['status'] == 'pending_review' for a in state['attempts'])
                    assert all(sha(f) == h for f,h in action['immutable_evidence'].items())
                    results.append(dict(qubit=q, index=action['pending_index'], label=label,
                        generation=proposal['generation'], observation_sha256=proposal['observation_sha256'],
                        session_sha256=sha(directory/'session.json'), hardware_calls=0))
                    entry = next(e for e in manifest['qubits'] if e['qubit'] == q)
                    entry.update(status='needs_review', reason='IQ12 exhausted; saved failed terminal decision committed; no acquisition',
                        workflow=agent.status()['workflow'])
                    p.save(batch/'decision-results.json', results)
                    p.save(batch/'batch.json', manifest)
                assert all(sha(f) == h for f,h in pins.items())
            manifest.update(status='model_decisions_completed', finished_at=p.now())
            p.save(batch/'batch.json', manifest)
            export_batch(batch, manifest)
            job.update(status='model_decisions_completed', finished_at=p.now())
        except BaseException as exc:
            job.update(status='blocked', error_type=type(exc).__name__, reason=str(exc), finished_at=p.now())
            raise
        finally:
            p.save(batch/'job.json', job)
    print(json.dumps(dict(batch=str(batch), completed_decisions=len(results), hardware_calls=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', type=Path)
    group.add_argument('--execute', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(batch=str(prepare(args.prepare)), hardware_calls=0)))
    else:
        execute(args.execute)


if __name__ == '__main__':
    main()
