"""One new CZ round after independently measured current SQ amplitude corrections."""
from copy import deepcopy
from pathlib import Path
import json
import shutil

from qcal_control import cz_workflow as wf
from qcal_control.cz_evidence import SCHEMA
from qcal_control.interlocks import require_idle
from qcal_control.storage import HardwareLock, now, read_json, write_json
from .run_cz_batch import source


def main():
    root=Path('D:/bishe');request=root/'runtime/cz20-20261102.json'
    diagnosis=root/'runtime/cz20-20261102-c3_10-pi01-diagnosis.json'
    with HardwareLock(root/'runtime/cz-agent-worker'):
        require_idle(root,scan_legacy=True)
        batch=read_json(request);target=batch['targets'][0];previous=deepcopy(target)
        old_folder=Path(target['round']);old=wf.load_workflow(root,target['workflow'])
        if batch['status']!='blocked' or target['coupler']!='c3_10' or not old_folder.name.endswith('-refine01'):
            raise ValueError('Expected inactive first refinement with real failed IRB')
        d=read_json(diagnosis)
        if d['status']!='completed' or not all(f['identifiable'] for gates in d['fits'].values() for f in gates.values()):
            raise ValueError('All four current analog amplitude fits must be identifiable')
        folder=old_folder.with_name(old_folder.name.removesuffix('-refine01')+'-refine02')
        if folder.exists():raise ValueError('Second refinement already claimed')
        context=deepcopy(old['context']);pulse=deepcopy(old['pulse'])
        pulse.update(phase_compensation_verified=False,local_phase_rad={})
        patch=read_json(old_folder/'inputs/working-point-patch.json')
        for q,gates in d['fits'].items():
            for gate,f in gates.items():
                value=f['candidate_amplitude'];previous_value=context['operating_point'][q][gate]['amp']
                maximum=min(3.2,2.2*previous_value)
                if not 0.<value<maximum:raise ValueError('Candidate amplitude outside its measured scan')
                context['operating_point'][q][gate]['amp']=value
                patch['changes'][q][gate+'.amp']=dict(value=value,bounds=[0.,maximum])
        patch['sources'] += [source(diagnosis)]+[source(Path(r)/'raw-rabi-fit.json') for r in d['runs']]
        patch['note']='Current measured four analog amplitude candidates; all SQ input checks and CZ stages must be independently remeasured'
        path=wf.create_workflow(root,old['qubits'],old['coupler'],context,pulse,round_directory=folder)
        inputs=folder/'inputs';shutil.copytree(old_folder/'inputs',inputs)
        (inputs/'current-sq-check.json').rename(inputs/'prior-context-sq-check.json')
        write_json(inputs/'working-point-patch.json',patch)
        prior=dict(scope='Source-bound SQ correction after failed IRB; no gate success inherited',
                   previous_workflow=source(old_folder/'workflow.json'),previous_result=source(old_folder/'results/result.json'),
                   amplitude_diagnosis=source(diagnosis),exchange_diagnosis=source(root/'runtime/cz20-20261102-exchange-diagnosis-v2.json'),
                   irb_precision_plan='One fixed 32-sequence independent IRB after changed SQ amplitudes; prior 12-sequence CI width0.335 required better precision. Preserve both results; never repeat unchanged sampling until a favorable value.')
        write_json(inputs/'prior-round-evidence.json',prior)
        spec=read_json(path);spec.update(model_summary_revision='compact-cz-v1',acquisition_resolution='coarse');write_json(path,spec)
        for key in wf.PREREQUISITES:
            if key=='joint_readout':continue
            evidence=inputs/f'prerequisite-{key}.json'
            write_json(evidence,dict(schema_version=SCHEMA,workflow_context_id=wf.fingerprint(context),prerequisite=key,
                reviewer='Current analog SQ diagnosis',note='Provisional source-bound changed input; current SQ qualification must run before CZ.',
                checks=[dict(name='Measured bounded amplitude candidate; independently recheck before gate acquisition',passed=True)],
                sources=[source(inputs/'prior-round-evidence.json'),source(inputs/'working-point-patch.json')]))
            wf.accept_prerequisite(root,path,key,evidence,'Source-bound input refinement','Input proposal only, no gate acceptance')
        agent=read_json(inputs/'agent-input.json');agent['profile_name']=agent['profile_name'].removesuffix('-refine01')+'-refine02'
        scans=agent['recommended_scans'];scans['pair.cz_irb'].update(sequences=32,seed=20261117)
        write_json(inputs/'agent-input.json',agent)
        skill=(root/'qcal-agent/skills/cz-calibration/SKILL.md').read_text(encoding='utf8')
        skill+='\nThis new round follows a real complete but unsuccessful CZ route. Prior pulse amplitude1.2154,50ns,Gate-Z0 had passing independent bidirectional phase/local checks, but 12-sequence IRB was unavailable: unconstrained diagnostic0.80753,CI95[0.64167,0.97647], width0.33480. Do not relabel that as success. Correctly prepared native exchange maps found small exchange; the earlier incorrectly prepared pair.swap diagnostic is invalid and preserved. Four new current analog Rabi fits identified changed PiGate/PiHalf amplitudes for both endpoints. This context is DIFFERENT and must pass fresh IQ/Ramsey/axis qualification before the core. These amplitudes are not a gate fidelity certificate. Keep the already phase-supported physical CZ seed; fresh local compensation and validation still required. Use the declared fixed32-sequence IRB because the prior12-sequence interval was too broad; this is a prespecified precision check after changed SQ inputs, not sampling until a favorable result. Preserve the prior failure and do not claim improvement until independent IRB validates it. The new local suggested scans supersede generic scans: '+json.dumps(scans)+'\n'
        (inputs/'calibration-skill.md').write_text(skill,encoding='utf8')
        from qmagent.cz_agent import _profile
        _profile(root,agent['profile_name'],pulse)
        target.setdefault('previous_rounds',[]).append(previous)
        target.update(round=str(folder),workflow=str(path),status='prepared')
        for key in ('result','started_at','finished_at','error','error_type'):target.pop(key,None)
        target.setdefault('recovery_history',[]).append(dict(at=now(),action='Measured current SQ amplitude correction; fresh qualification/core/IRB required',source=str(inputs/'prior-round-evidence.json')))
        with HardwareLock(root/'runtime'):write_json(request,batch)
        print(path)


if __name__=='__main__':main()
