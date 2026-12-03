"""One current SQ amplitude diagnosis after c3_10's failed full-Clifford IRB."""
from copy import deepcopy
from pathlib import Path
import os
import traceback
import numpy as np

from qcal_control import cz_workflow as wf
from qcal_control.raw_pi01 import summarize
from qcal_control.interlocks import require_idle
from qcal_control.storage import HardwareLock, now, read_json, write_json


def main():
    root=Path('D:/bishe');request=root/'runtime/cz20-20261102.json'
    receipt=root/'runtime/cz20-20261102-c3_10-pi01-diagnosis.json'
    with HardwareLock(root/'runtime/cz-agent-worker'):
        if receipt.exists():raise ValueError('Diagnosis already claimed; no replay')
        require_idle(root,scan_legacy=True)
        batch=read_json(request);target=batch['targets'][0];old=wf.load_workflow(root,target['workflow'])
        if batch['status']!='blocked' or target['coupler']!='c3_10':raise ValueError('Expected inactive saved c3_10 campaign')
        state=dict(status='running',pid=os.getpid(),started_at=now(),fits={},runs=[],parameters_applied=False,
                   scope='Analog SQ response and amplitude diagnosis, not gate fidelity or automatic acceptance')
        write_json(receipt,state)
        try:
            for q in old['qubits']:
                state['fits'][q]={}
                for gate in ('PiGate','PiHalf'):
                    if request.with_suffix('.STOP_REQUESTED').exists():raise InterruptedError('User stop')
                    require_idle(root,scan_legacy=True)
                    amplitude=old['context']['operating_point'][q][gate]['amp']
                    maximum=min(3.2,2.2*amplitude)
                    folder=root/'data/gate-calibrations'/f'c3_10-pi01-diagnosis-20261102-{q}-{gate}'
                    path=wf.create_workflow(root,old['qubits'],old['coupler'],deepcopy(old['context']),round_directory=folder)
                    pp=folder/'inputs/working-point-patch.json';write_json(pp,read_json(Path(target['round'])/'inputs/working-point-patch.json'))
                    scan=dict(target=q,gate=gate,amplitudes=np.linspace(0.,maximum,37).tolist(),repetitions=[1],phase_cycles=['same'],limits={'amplitude':[0.,maximum]})
                    prepared=wf.prepare(root,path,'pair.pi01_rabi',scan,shots=512,working_point_patch=pp)
                    state.update(session=prepared['session'],qubit=q,gate=gate,updated_at=now());write_json(receipt,state)
                    wf.execute_run(root,path,prepared['session']);directory,run,plan=wf.verify_run(root,prepared['session'])
                    if run['status']!='completed':raise ValueError('Incomplete native SQ diagnosis; no replay')
                    fit=summarize(plan,run['records'],directory);write_json(directory/'raw-rabi-fit.json',fit)
                    state['runs'].append(str(directory));state['fits'][q][gate]=fit;write_json(receipt,state)
            state.update(status='completed',finished_at=now());write_json(receipt,state)
        except BaseException as exc:
            state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed',error=str(exc),traceback=traceback.format_exc(),updated_at=now());write_json(receipt,state);raise


if __name__=='__main__':main()
