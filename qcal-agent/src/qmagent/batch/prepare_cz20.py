"""Single-use metadata preparation for the user's fresh coarse85 twenty-coupler request."""
from pathlib import Path
from copy import deepcopy
import math

from qcal_control.storage import read_json,write_json,HardwareLock
from qcal_control.gates import CZPulse
from qcal_control import cz_workflow as workflow
from .run_cz_batch import prepare_batch


def main():
    root=Path('D:/bishe');request=root/'runtime/cz20-20261102.json'
    with HardwareLock(root/'runtime/cz-agent-worker'):
        body=prepare_batch(root,request,20,selection='recent',coarse=True,priority_couplers=['c1_2'])
        body.update(qualify_current_sq_inputs=True,prioritize_one_success=True,
                    scope='Twenty distinct couplers, fresh coarse full-flow attempts; priority is one valid >=85% gate, no invented success.')
        target=body['targets'][0]
        if target['coupler']!='c1_2':raise ValueError('Priority pair differs')
        folder=Path(target['round']);wf=Path(target['workflow']);spec=read_json(wf)
        if spec['runs']:raise ValueError('Never modify a measured workflow seed')
        pulse=deepcopy(spec['pulse']);pulse.update(amplitude=1.10,duration_ns=72.)
        pulse['qubit_z']['q1_1']['amplitude']=.13;CZPulse.from_dict(pulse)
        workflow.update_pulse(root,wf,pulse,'Codex fresh seed proposal',
            'Untested starting hypothesis only; former raw CZ data deleted by user; all current stages and IRB must be freshly measured.')
        data=read_json(folder/'inputs/agent-input.json');scans=data['recommended_scans']
        scans['pair.cz_diabatic_map'].update(amplitudes=[1.06,1.10,1.14],durations_ns=[68.,72.,76.],
            gate_z_qubit='q1_1',low_qubit='q1_3',gate_z_amplitudes=[.125,.13,.135])
        write_json(folder/'inputs/agent-input.json',data)
        from qmagent.cz_agent import _profile
        _profile(root,data['profile_name'],pulse)
        skill=folder/'inputs/calibration-skill.md'
        text=skill.read_text(encoding='utf8')
        text+='\nPriority pair c1_2 has a proposed fresh seed amplitude1.10,72ns,q1_1 Gate-Z0.13. This seed is NOT an accepted gate; old raw CZ data were deleted. Current SQ checks are separate and source-bound before this loop. Prefer bounded fine 1-2ns or small amplitude probes and inspect return/phase jointly. Initial priority scans supersede the generic map: '+__import__('json').dumps(scans)+'\n'
        skill.write_text(text,encoding='utf8')
        with HardwareLock(request.parent):write_json(request,body)
    print(request)


if __name__=='__main__':main()
