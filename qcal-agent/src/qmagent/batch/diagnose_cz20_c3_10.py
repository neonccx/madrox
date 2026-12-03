"""Single-use current population/exchange map after a real failed IRB."""
from copy import deepcopy
from pathlib import Path
import os
import traceback
import argparse

from qcal_control import cz_workflow as wf
from qcal_control.interlocks import require_idle
from qcal_control.storage import HardwareLock, now, read_json, write_json
from qmagent.cz_agent import _profile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--corrected',action='store_true')
    args=parser.parse_args()
    suffix='-v2' if args.corrected else ''
    root = Path('D:/bishe')
    request = root / 'runtime/cz20-20261102.json'
    receipt = root / ('runtime/cz20-20261102-exchange-diagnosis'+suffix+'.json')
    with HardwareLock(root / 'runtime/cz-agent-worker'):
        if receipt.exists():
            raise ValueError('Diagnosis already claimed; no acquisition replay')
        require_idle(root, scan_legacy=True)
        batch = read_json(request)
        target = batch['targets'][0]
        if batch['status'] != 'blocked' or target['coupler'] != 'c3_10' or target['status'] != 'needs_review':
            raise ValueError('Expected terminal failed c3_10 IRB')
        old_folder = Path(target['round'])
        old = wf.load_workflow(root, target['workflow'])
        result = read_json(old_folder / 'results/result.json')
        if result['quality']['checks']['irb_estimate'] or not result['workflow_executed']:
            raise ValueError('Expected complete route with unavailable/failed IRB')
        state = dict(status='running', pid=os.getpid(), started_at=now(), runs=[],
                     scope='Binary population/exchange diagnostic, not leakage certification or gate fidelity')
        write_json(receipt, state)
        try:
            for bits in ('10', '01', '11'):
                if request.with_suffix('.STOP_REQUESTED').exists():
                    raise InterruptedError('User stop')
                require_idle(root, scan_legacy=True)
                qs = list(reversed(old['qubits'])) if bits == '01' else list(old['qubits'])
                pulse = deepcopy(old['pulse'])
                pulse.update(qubits=qs, phase_compensation_verified=False, local_phase_rad={})
                folder = root / 'data/gate-calibrations' / ('c3_10-exchange-diagnosis-20261102-' + bits+suffix)
                path = wf.create_workflow(root, qs, old['coupler'], deepcopy(old['context']), pulse, round_directory=folder)
                inputs = folder / 'inputs'
                inputs.mkdir()
                patch = inputs / 'working-point-patch.json'
                write_json(patch, read_json(old_folder / 'inputs/working-point-patch.json'))
                for key in wf.PREREQUISITES:
                    wf.accept_prerequisite(root, path, key, old_folder / f'inputs/prerequisite-{key}.json',
                                           'Current source-bound exchange diagnosis', 'Identical two endpoints/context; independently acquired current references remain required')
                profile = folder.name
                _profile(root, profile, pulse)
                scan = dict(amplitudes=[1.1954, 1.2054, 1.2154, 1.2254, 1.2354],
                            durations_ns=[34., 38., 42., 46., 50., 54., 58., 62., 66.])
                experiment = 'pair.cz_coarse' if bits == '11' else 'pair.swap'
                prepared = wf.prepare(root, path, experiment, scan, shots=512, profile_name=profile, working_point_patch=patch)
                plan=read_json(Path(prepared['session'])/'plan.json')
                for point in plan['points'][4:]:
                    expected=[q for q,b in zip(qs,point['coordinates']['prepared_bits']) if b=='1']
                    actual=[op['qubit'] for op in point['operations'] if op['op']=='xy']
                    if actual!=expected:raise ValueError('Planned preparations differ from declared bits; no hardware submission')
                state.update(session=prepared['session'], prepared_original_order=bits, updated_at=now())
                write_json(receipt, state)
                wf.execute_run(root, path, prepared['session'])
                directory, run, plan = wf.verify_run(root, prepared['session'])
                if run['status'] != 'completed':
                    raise ValueError('Incomplete native diagnostic; no replay')
                analysis = read_json(directory / 'analysis.json')
                if analysis.get('population_validation', {}).get('readout_separated') is not True:
                    raise ValueError('Current diagnostic references failed; populations unavailable')
                state['runs'].append(dict(prepared_original_order=bits, session=str(directory)))
                write_json(receipt, state)
            state.update(status='completed', finished_at=now())
            write_json(receipt, state)
        except BaseException as exc:
            state.update(status='stopped' if isinstance(exc, InterruptedError) else 'failed',
                         error=str(exc), traceback=traceback.format_exc(), updated_at=now())
            write_json(receipt, state)
            raise


if __name__ == '__main__':
    main()
