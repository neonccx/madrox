"""Continue in a new immutable round after repairing missing model input evidence."""
from copy import deepcopy
from pathlib import Path
import shutil

from qcal_control import cz_workflow as wf
from qcal_control.interlocks import require_idle
from qcal_control.storage import HardwareLock, now, read_json, write_json
from qmagent.cz_agent import _profile, current_sq_qualification
from .run_cz_batch import source


def main():
    root=Path('D:/bishe');request=root/'runtime/cz20-20261102.json'
    with HardwareLock(root/'runtime/cz-agent-worker'):
        require_idle(root,scan_legacy=True)
        batch=read_json(request);target=batch['targets'][0];previous=deepcopy(target)
        old_folder=Path(target['round']);old=wf.load_workflow(root,target['workflow'])
        if (batch['status']!='blocked' or target['coupler']!='c3_10' or target['status']!='needs_review'
                or not old_folder.name.endswith('-refine02') or len(old['runs'])!=1):
            raise ValueError('Expected one IQ-only stop from missing published SQ evidence')
        qualification=current_sq_qualification(root,old_folder,old)
        folder=old_folder.with_name(old_folder.name.removesuffix('-refine02')+'-refine03')
        if folder.exists():raise ValueError('Evidence-repaired round already claimed')
        path=wf.create_workflow(root,old['qubits'],old['coupler'],deepcopy(old['context']),deepcopy(old['pulse']),round_directory=folder)
        inputs=folder/'inputs';shutil.copytree(old_folder/'inputs',inputs)
        write_json(inputs/'controller-repair-evidence.json',dict(scope='Previously completed SQ qualification now explicitly summarized to the model; no physical gate acceptance',
            prior_workflow=source(old_folder/'workflow.json'),prior_result=source(old_folder/'results/result.json'),
            current_sq_check=source(old_folder/'inputs/current-sq-check.json'),qualification=qualification))
        spec=read_json(path);spec.update(model_summary_revision='compact-cz-v1',acquisition_resolution='coarse');write_json(path,spec)
        for key in wf.PREREQUISITES:
            if key!='joint_readout':wf.accept_prerequisite(root,path,key,inputs/f'prerequisite-{key}.json',
                'Source-bound controller evidence repair','Same exact qualified current SQ context; fresh CZ core required')
        agent=read_json(inputs/'agent-input.json');agent['profile_name']=agent['profile_name'].removesuffix('-refine02')+'-refine03';write_json(inputs/'agent-input.json',agent)
        skill=inputs/'calibration-skill.md'
        text=skill.read_text(encoding='utf8')
        text+='\nController evidence repair: the current changed SQ inputs HAVE completed independent IQ, Ramsey frequency recheck and two-axis verification. The controller verifies their final context fingerprint and supplies current_sq_input_qualification in each observation. Use that actual measured summary; do not infer missing evidence merely because the core CZ observation list starts with IQ. This certifies current input checks only, not SQ/CZ gate fidelity. Preserve the previous IQ-only stop as a controller evidence failure. All six CZ core stages and the declared fixed32-sequence IRB still require new actual measurements.\n'
        skill.write_text(text,encoding='utf8');_profile(root,agent['profile_name'],old['pulse'])
        assert current_sq_qualification(root,folder,spec)['accepted']
        target.setdefault('previous_rounds',[]).append(previous);target.update(round=str(folder),workflow=str(path),status='prepared')
        for key in ('result','started_at','finished_at','error','error_type'):target.pop(key,None)
        target.setdefault('recovery_history',[]).append(dict(at=now(),action='Published actual matching SQ qualification; immutable new core round',source=str(inputs/'controller-repair-evidence.json')))
        with HardwareLock(root/'runtime'):write_json(request,batch)
        print(path)


if __name__=='__main__':main()
