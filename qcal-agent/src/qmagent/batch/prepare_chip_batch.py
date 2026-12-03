"""Capture the user-selected 33-qubit initial configurations once; no acquisition."""
from qcal_control.paths import project_file
import copy,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'qcal-agent/src')]
from qmagent import lab_pipeline as p
import common,ray
from lqcs.utils.registry_wrapper2 import RegistryWrapper
from qmagent.storage import SessionLock

def main():
    targets=[f'q{r}_{c}' for r in [1,3,5,7,9,11] for c in [1,3,5,7,9,11]
             if (r,c) not in {(9,7),(11,7),(11,9)}]
    targets.remove('q1_3');targets.insert(0,'q1_3')
    assert len(targets)==33 and len(set(targets))==33
    common.connect()
    actors={item['name'] for item in ray.util.list_named_actors(all_namespaces=True)}
    required={'DataVault','Hardware Manager','Uwave Server','LQ Board Server'}
    if not required<=actors:raise RuntimeError('Missing registered services: '+str(required-actors))
    if ray.get(ray.get_actor('Hardware Manager',namespace='main').get_lock_status.remote(),timeout=10)['_run_lock']:
        raise RuntimeError('Hardware already in use')
    sample=RegistryWrapper(p.SAMPLE)
    active=list(sample['config']);wiring=common.load_wiring()
    amplifiers=[sample[name].copy()|{'__name__':name} for name in active if name.startswith('impa_')]
    from qmagent.settings import load_settings
    configured_model=load_settings(ROOT/'qcal-agent/.qcal-home').model
    base=p.read(project_file(ROOT/'local_agent.json'));lab=p.read(project_file(ROOT/'lab_config.json'))
    skill=ROOT/'qcal-agent/skills/calibration-provisional-retry/SKILL.md'
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    batch=ROOT/'data'/('batch-N36C10-'+stamp)
    entries=[]
    with SessionLock(ROOT):
        batch.mkdir(parents=True,exist_ok=False)
        p.save(batch/'original_local_agent.json',base);p.save(batch/'original_lab_config.json',lab)
        for target in targets:
            try:
                q=sample[target].copy()|{'__name__':target}
                sid='N36C10-'+target+'-'+stamp
                session=ROOT/'data'/sid;session.mkdir(parents=True,exist_ok=False)
                config=copy.deepcopy(base);config['qubit_id']=target
                config.update(calibration_mode='model_automatic',decision_source='model',
                              spectroscopy_variant='gaussian_pi',ramsey_phase_probe=True)
                # Per-qubit broad searches; initial values remain unmeasured seeds.
                fc=float(q['f10'])*1e9;fr=float(q['fread'])*1e9
                config['parameter_limits']['drive_frequency_hz']=lab.get('adaptive_drive_search_limits_hz',{}).get(target,[fc-500e6,fc+500e6])
                config['initial_drive_search_bounds_hz']=[fc-500e6,fc+500e6]
                config['drive_search_limits_source']='operator adaptive envelope' if target in lab.get('adaptive_drive_search_limits_hz',{}) else 'per-qubit configured initial envelope'
                config['parameter_limits']['readout_frequency_hz']=[fr-50e6,fr+50e6]
                limit=min(3.2,max(1.8,float(q['PiGate']['amp'])*2.2,float(q['PiHalf']['amp'])*2.2))
                config['parameter_limits']['pi_amplitude']=[0,limit]
                config['parameter_limits']['pi_over_2_amplitude']=[0,limit]
                config['default_scans']['sq.s21'].update(frequency_span_hz=40e6,frequency_points=101)
                config['default_scans']['sq.spectroscopy'].update(frequency_center_hz=fc,frequency_span_hz=1e9,frequency_points=201)
                config['default_scans']['sq.piamp']['amplitude_max']=limit
                # Operator preference: one useful refinement scan, then fresh IQ.
                config['default_scans']['sq.piamp']['amplitude_points']=41
                config['default_scans']['sq.ramsey_df']['delay_points']=33
                config['default_scans']['sq.s21_df']['frequency_points']=41
                config['refinement_scan_policy']=dict(default_passes=1,targeted_retry_max=1,
                    preserve_signed_ramsey_check=True,preserve_fresh_iq=True)
                config['target_configuration_note']='Per-qubit initial configuration; no inherited calibration measurements'
                snapshot=dict(registry_snapshot=[q]+copy.deepcopy(amplifiers),original_config=active,
                    sample_path=p.SAMPLE,wiring=wiring,captured_at=p.now(),
                    source='one initial batch configuration read; seeds are not measured results')
                state=p.state(session);state['identity']=['N36C10',target,sid]
                p.save(session/'session.json',state);p.save(session/'hardware_snapshot.json',snapshot)
                p.save(session/'agent_config.json',config)
                from qmagent.stage_skills import pin_skills
                pin_skills(ROOT,session)
                p.save(session/'session_origin.json',dict(created_at=p.now(),batch=str(batch),
                    previous_data_preserved=True,new_independent_measurements=True,backend='local_lqcs',synthetic=False,
                    model=configured_model,skill_sha256=hashlib.sha256(skill.read_bytes()).hexdigest(),
                    initial_values_are_unmeasured=True,all_stages_require_new_measurements=True))
                entry=dict(qubit=target,session=str(session),status='prepared',
                    readout_seed_ghz=q['fread'],drive_seed_ghz=q['f10'],
                    spectroscopy_range_ghz=[(fc-500e6)/1e9,(fc+500e6)/1e9])
            except (KeyError,ValueError) as exc:
                entry=dict(qubit=target,status='configuration_error',reason=str(exc))
            entries.append(entry)
        manifest=dict(batch=str(batch),created_at=p.now(),status='prepared',target_count=len(targets),
            sample_path=p.SAMPLE,model=configured_model,qubits=entries,
            max_experiments_per_qubit=base['max_experiments'],max_calls_per_tool=base['max_calls_per_tool'],shots=1000,
            hardware_acquisition_submitted=False,review_source='model',human_reviewed=False)
        manifest.update(workflow_version=state['route']['workflow_version'],
            conditional_extensions_policy='Only within explicit operator-declared axis limits; do not invent power/timing/bias bounds',
            previous_batch=p.read(project_file(ROOT/'current_batch.json')).get('batch') if (project_file(ROOT/'current_batch.json')).exists() else None)
        p.save(batch/'batch.json',manifest)
        p.save(project_file(ROOT/'current_batch.json'),dict(batch=str(batch)))
        first=next(e for e in entries if e['qubit']=='q1_3' and e['status']=='prepared')
        p.save(project_file(ROOT/'current_session.json'),dict(session=first['session']))
        p.save(project_file(ROOT/'local_agent.json'),p.read(Path(first['session'])/'agent_config.json'))
        lab['qubit_id']='q1_3';p.save(project_file(ROOT/'lab_config.json'),lab)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    ray.shutdown()

if __name__=='__main__':main()
