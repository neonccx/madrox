"""One source-bound local refinement after c3_10's independent phase failure."""
from copy import deepcopy
from pathlib import Path
import json
import shutil

from qcal_control import cz_workflow as wf
from qcal_control.gates import CZPulse
from qcal_control.interlocks import require_idle
from qcal_control.storage import HardwareLock, now, read_json, write_json
from .run_cz_batch import source


def main():
    root = Path('D:/bishe')
    request = root / 'runtime/cz20-20261102.json'
    with HardwareLock(root / 'runtime/cz-agent-worker'):
        require_idle(root, scan_legacy=True)
        batch = read_json(request)
        target = batch['targets'][0]
        if batch['status'] != 'blocked' or target['coupler'] != 'c3_10' or target['status'] != 'needs_review':
            raise ValueError('Expected the saved c3_10 independent validation failure')
        previous = deepcopy(target)
        old_folder = Path(target['round'])
        old = wf.load_workflow(root, target['workflow'])
        result = read_json(old_folder / 'results/result.json')
        sq_path = old_folder / 'inputs/current-sq-check.json'
        sq = read_json(sq_path)
        if not sq.get('accepted') or result['quality']['checks']['q3_11 conditional']:
            raise ValueError('Expected qualified SQ inputs and a real first-direction phase failure')
        folder = old_folder.with_name(old_folder.name + '-refine01')
        if folder.exists():
            raise ValueError('Refinement already claimed; do not duplicate it')
        pulse = deepcopy(old['pulse'])
        pulse.update(amplitude=1.2154, phase_compensation_verified=False, local_phase_rad={})
        CZPulse.from_dict(pulse)
        path = wf.create_workflow(root, old['qubits'], old['coupler'], deepcopy(old['context']), pulse, round_directory=folder)
        inputs = folder / 'inputs'
        shutil.copytree(old_folder / 'inputs', inputs)
        prior = dict(scope='Actual prior phase/validation evidence; proposed refinement is untested, not accepted',
                     previous_workflow=source(old_folder / 'workflow.json'), previous_result=source(old_folder / 'results/result.json'),
                     previous_sq_check=source(sq_path), proposed_amplitude=1.2154,
                     hypothesis='Reduce amplitude between prior 1.214008057 and 1.217169 measured near-pi points to balance both directions',
                     conditional={q: {k: d['conditional_phase'][k] for k in
                                      ('conditional_phase_rad', 'phase_se_rad', 'distance_to_pi_rad')}
                                  for q, d in result['quality']['conditional'].items()})
        write_json(inputs / 'prior-round-evidence.json', prior)
        patch = read_json(inputs / 'working-point-patch.json')
        patch['sources'] += [source(inputs / 'prior-round-evidence.json'), source(sq_path)]
        write_json(inputs / 'working-point-patch.json', patch)
        sq.update(reused_from=source(sq_path), reused_at=now(),
                  reuse_scope='Same exact operating-point fingerprint, within minutes; new round independently rechecks IQ and all CZ stages')
        write_json(inputs / 'current-sq-check.json', sq)
        spec = read_json(path)
        assert wf.fingerprint(spec['context']) == wf.fingerprint(old['context'])
        spec.update(model_summary_revision='compact-cz-v1', acquisition_resolution='coarse')
        write_json(path, spec)
        for key in wf.PREREQUISITES:
            if key != 'joint_readout':
                wf.accept_prerequisite(root, path, key, inputs / f'prerequisite-{key}.json',
                                       'Source-bound local refinement', 'Identical current SQ context; fresh CZ evidence is mandatory')
        agent = read_json(inputs / 'agent-input.json')
        agent['profile_name'] += '-refine01'
        scans = agent['recommended_scans']
        scans['pair.cz_diabatic_map'].update(amplitudes=[1.2145, 1.2154, 1.2163], durations_ns=[50.], gate_z_amplitudes=[0.])
        write_json(inputs / 'agent-input.json', agent)
        skill = (root / 'qcal-agent/skills/cz-calibration/SKILL.md').read_text(encoding='utf8')
        skill += '\nThis is a source-bound local refinement, preserving the prior failed round. Current SQ context is identical and independently qualified minutes ago. The prior pulse at amplitude1.217169,50ns,Gate-Z0 had valid compensated local phases but independent total conditional phases q3_11=-2.7628424323+-0.0476750193rad and q3_9=-2.9270671166+-0.0541958628rad. Both phases are above pi if positively unwrapped; first direction fails. Earlier amplitude1.214008057 had second-direction phase2.7441365377+-0.0507805181rad. Amplitude1.2154 is an UNTESTED interpolation to balance the two directions; use fresh data, not this prediction, for acceptance. No old local compensation or validation is inherited. Do not waste phase budget reexploring remote off-target amplitudes. Prefer the center when the new return candidates are statistically indistinguishable; the prior directional mismatch matters more than a noisy return maximum. The new suggested local scans supersede generic scans: ' + json.dumps(scans) + '\n'
        (inputs / 'calibration-skill.md').write_text(skill, encoding='utf8')
        from qmagent.cz_agent import _profile
        _profile(root, agent['profile_name'], pulse)
        target.setdefault('previous_rounds', []).append(previous)
        target.update(round=str(folder), workflow=str(path), status='prepared')
        for key in ('result', 'started_at', 'finished_at', 'error', 'error_type'):
            target.pop(key, None)
        target.setdefault('recovery_history', []).append(dict(at=now(), action='New local refinement; preserve terminal prior round', source=str(inputs / 'prior-round-evidence.json')))
        with HardwareLock(root / 'runtime'):
            write_json(request, batch)
        print(path)


if __name__ == '__main__':
    main()
