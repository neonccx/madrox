"""One immediately requested 33-qubit local-agent run; no scheduler."""
from qcal_control.paths import project_file
from pathlib import Path
import sys,json,subprocess,os,traceback
R=Path(__file__).resolve().parents[4];sys.path[:0]=[str(R),str(R/'qcal-control/src/qcal_control/lab')]
from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock
from qmagent.stage_skills import verify_pinned_skills

def execute(jobfile):
    job=p.read(jobfile);guard=Path(job['guard'])
    with SessionLock(guard):
        try:
            job.update(status='checking',pid=os.getpid(),started_at=p.now());p.save(jobfile,job)
            from qmagent.local_lab import LocalLabAgent
            from qmagent.settings import load_settings
            from qmagent.credentials import resolve_api_key
            a=LocalLabAgent(R);settings=load_settings(a.home)
            assert settings.model==job['model'] and resolve_api_key(settings,a.home)
            import common,ray
            common.connect();required={'DataVault','Hardware Manager','Uwave Server','LQ Board Server'}
            names={a['name'] for a in ray.util.list_named_actors(all_namespaces=True)}
            assert required<=names,required-names
            assert not ray.get(ray.get_actor('Hardware Manager',namespace='main').get_lock_status.remote(),timeout=10)['_run_lock']
            old=Path(p.read(project_file(R/'current_batch.json'))['batch']);prior=p.read(old/'batch.json')
            for e in prior['qubits']:
                if e.get('session'):p.require_no_uncertain_tasks(Path(e['session']))
            # Old reviewed results and pending labels stay in their old sessions.
            ray.shutdown()
            from . import prepare_chip_batch,run_chip_batch
            prepare_chip_batch.main()
            batch=Path(p.read(project_file(R/'current_batch.json'))['batch']);manifest=p.read(batch/'batch.json')
            assert len(manifest['qubits'])==33 and len({e['qubit'] for e in manifest['qubits']})==33
            for e in manifest['qubits']:
                assert e['status']=='prepared',e
                s=Path(e['session']);receipt=verify_pinned_skills(s);assert receipt
                state=p.state(s);assert len(state['route']['execution_order'])==12
                config=p.read(s/'agent_config.json');assert config['calibration_mode']=='model_automatic'
                assert config['default_scans']['sq.piamp']['amplitude_points']==41
                assert config['default_scans']['sq.ramsey_df']['delay_points']==33
                assert config['default_scans']['sq.s21_df']['frequency_points']==41
            job.update(status='preflight',batch=str(batch),training=str(R/'training_data'/batch.name));p.save(jobfile,job)
            manifest.update(skill_loading='qcal-stage-skills-v1',refinement_policy='one useful pass; one targeted retry if justified; fresh IQ retained',
                max_experiments_per_qubit=config['max_experiments'],max_calls_per_tool=config['max_calls_per_tool'])
            p.save(batch/'batch.json',manifest)
            run_chip_batch.preflight(batch,manifest)
            assert all(e['status']=='prepared' for e in manifest['qubits']),'Preflight failed; no hardware scan submitted'
            job.update(status='running',preflight_passed=True);p.save(jobfile,job)
            run_chip_batch.run(batch,manifest)
            job.update(status='completed',finished_at=p.now(),batch_status=manifest['status']);p.save(jobfile,job)
        except BaseException as exc:
            job.update(status='failed',failed_at=p.now(),error_type=type(exc).__name__,message=str(exc),
                note='Inspect saved evidence before recovery; no blind task resubmission')
            p.save(jobfile,job);traceback.print_exc();raise

def launch():
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f')
    guard=R/'runtime/batch-workers'/stamp;guard.mkdir(parents=True,exist_ok=False)
    jobfile=guard/'job.json';log=guard/'agent.log'
    from qmagent.settings import load_settings
    configured_model=load_settings(R/'qcal-agent/.qcal-home').model
    p.save(jobfile,dict(status='dispatched',requested_at=p.now(),guard=str(guard),log=str(log),
        user_request='继续用本地的agent做新一轮33比特的全流程校准并保存好数据',
        model=configured_model,target_count=33,summary_gateway_authorization='Existing explicit user authorization for all 33 qubits',
        skill_loading='qcal-stage-skills-v1',raw_data_sent_to_model=False))
    with log.open('ab') as output:
        process=subprocess.Popen([sys.executable,'-X','utf8','-u','-m','qmagent.batch.run_fresh_chip_batch','--execute',str(jobfile)],
            cwd=R,stdout=output,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    pointer=dict(job=str(jobfile),pid=process.pid,log=str(log),dispatched_at=p.now())
    p.save(R/'runtime/active_fresh_batch.json',pointer);print(json.dumps(pointer),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--execute':execute(Path(sys.argv[2]))
    elif sys.argv[1:] == ['--launch']:launch()
    else:raise SystemExit('Use --launch, or --execute job.json')
