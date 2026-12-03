"""Single-use serial current IQ screening of the unused CZ20 candidates."""
from copy import deepcopy
from pathlib import Path
import os
import traceback

from qcal_control import cz_workflow as wf
from qcal_control.cz_readout import fresh_binary_readout
from qcal_control.interlocks import require_idle
from qcal_control.storage import HardwareLock, now, read_json, write_json


def main():
    root = Path('D:/bishe')
    request = root / 'runtime/cz20-20261102.json'
    receipt = root / 'runtime/cz20-20261102-input-screen.json'
    with HardwareLock(root / 'runtime/cz-agent-worker'):
        if receipt.exists():
            raise ValueError('Screen already claimed; inspect saved evidence without replay')
        require_idle(root, scan_legacy=True)
        batch = read_json(request)
        if batch['status'] != 'blocked':
            raise ValueError('Expected blocked campaign without an active worker')
        state = dict(status='running', pid=os.getpid(), started_at=now(), candidates=[],
                     scope='Serial fresh joint IQ only; frozen target inputs, no parameter changes or CZ acceptance')
        write_json(receipt, state)
        try:
            for target in batch['targets']:
                if target['status'] != 'prepared':
                    continue
                if request.with_suffix('.STOP_REQUESTED').exists():
                    raise InterruptedError('User stop')
                require_idle(root, scan_legacy=True)
                spec = read_json(target['workflow'])
                if spec['runs']:
                    raise ValueError('Screen must precede the target CZ stages')
                diagnostic = root / 'data/gate-calibrations' / (target['coupler'] + '-input-screen-20261102')
                path = wf.create_workflow(root, spec['qubits'], spec['coupler'], deepcopy(spec['context']), round_directory=diagnostic)
                patch = diagnostic / 'inputs/working-point-patch.json'
                write_json(patch, read_json(Path(target['round']) / 'inputs/working-point-patch.json'))
                prepared = wf.prepare(root, path, 'pair.iqraw', {}, shots=512, working_point_patch=patch)
                state.update(active_coupler=target['coupler'], session=prepared['session'], updated_at=now())
                write_json(receipt, state)
                wf.execute_run(root, path, prepared['session'])
                directory, run, plan = wf.verify_run(root, prepared['session'])
                if run['status'] != 'completed':
                    raise ValueError('Incomplete screening acquisition; do not replay')
                fresh = fresh_binary_readout(plan, run['records'], directory)
                write_json(directory / 'fresh-reference-review.json', fresh)
                row = dict(coupler=target['coupler'], qubits=spec['qubits'], session=str(directory),
                           passed=fresh['readout_separated'],
                           minimum_assignment=min(v['assignment'] for v in fresh['per_qubit'].values()),
                           minimum_snr=min(v['snr'] for v in fresh['per_qubit'].values()),
                           per_qubit={q: {k: v[k] for k in ('assignment', 'snr', 'visibility', 'f0', 'f1')}
                                      for q, v in fresh['per_qubit'].items()})
                state['candidates'].append(row)
                write_json(receipt, state)
                print(row, flush=True)
            require_idle(root, scan_legacy=True)
            state.update(status='completed', finished_at=now())
            write_json(receipt, state)
        except BaseException as exc:
            state.update(status='stopped' if isinstance(exc, InterruptedError) else 'failed',
                         error=str(exc), traceback=traceback.format_exc(), updated_at=now())
            write_json(receipt, state)
            raise


if __name__ == '__main__':
    main()
