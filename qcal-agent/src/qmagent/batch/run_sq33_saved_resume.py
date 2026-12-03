"""Saved-decision and signed-Ramsey budget SQ continuation using maintained code and exact SDK admission.

No CZ executor is created. Exact saved SQ sessions continue after their sole
owner exits; accepted measurements remain historical evidence and are not replayed.
Registry is never written.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
from uuid import uuid4
from qmagent import lab_pipeline as p
from qmagent.storage import SessionLock

ROOT=Path('D:/bishe')
REPORT=ROOT/'reports/sq33-multiplex-software-20261107'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source):
    from qcal_control.interlocks import require_idle
    require_idle(ROOT,scan_legacy=True)
    source=Path(source).resolve();prior=p.read(source/'batch.json');oldjob=p.read(source/'job.json')
    stats=p.read(source/'parallel-hardware-status.json')
    if (oldjob['status']=='running' or not oldjob.get('finished_at')
            or oldjob['status']!='batch_attempted' or stats['native_tasks']!=stats['returned_tasks']):
        raise ValueError('Ended owner and exact saved-boundary stop required')
    # A current process, even with a reused PID, must be inspected explicitly.
    result=subprocess.run(['powershell','-NoProfile','-Command',
        'Get-CimInstance Win32_Process -Filter "ProcessId = '+str(int(oldjob['pid']))+'" | Select-Object ProcessId,CommandLine | ConvertTo-Json'],
        capture_output=True,text=True,encoding='utf8',check=True)
    if result.stdout.strip():raise ValueError('Prior PID exists; verify command line before continuing')
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f');batch=ROOT/'data'/('batch-N36C10-sq33-saved-resume-'+stamp)
    batch.mkdir(exist_ok=False)
    m=deepcopy(prior)
    m.update(batch=str(batch),epoch=str(uuid4()),status='prepared',resume_from=str(source),
        goal_started_at=prior.get('goal_started_at',prior['started_at']),
        previous_native_stats=stats,previous_owner_job=str(source/'job.json'),
        controller_recovery='Decision-only transport reentry plus exact prospective 402-point signed Ramsey budget; no accepted stages replayed',
        hardware_acquisition_submitted=True,hardware_submission_intents=stats['native_submission_intents'])
    from qmagent.known_prefix_resume import verified_prefix
    from qmagent.local_lab import LocalLabAgent
    actions={};configs={};verified=0;lab=p.read(source/'lab_config.json')
    for entry in m['qubits']:
        q=entry['qubit'];directory=Path(entry['session']);state=p.state(directory)
        reason=entry.get('reason','');action=('saved_decision' if reason=='No new explicit context correction; do not replay or silently continue' else 'signed_ramsey_next_stage' if reason=='Ramsey phase probe exceeds point budget' else 'preserve_needs_review')
        pending=[a for a in state['attempts'] if a['status']=='pending_review']
        if action=='saved_decision':
            if len(pending)!=1:raise ValueError('One exact saved pending decision required')
            obs=p.read(directory/pending[0]['path']/'observation.json');coverage=obs['acquisition_coverage']
            if not coverage['complete'] or coverage['saved_points']!=coverage['expected_points']:raise ValueError('No partial/unknown measurement can be resumed as a decision')
        if action=='signed_ramsey_next_stage':
            if pending or p.RouteState.from_dict(state['route']).next_stage().stage_id!='drive_refinement':raise ValueError('Exact next Ramsey milestone required')
        actions[q]=dict(action=action,source_reason=reason,session=str(directory),pending_sources={str(directory/a['path']/'observation.json'):sha(directory/a['path']/'observation.json') for a in pending})
        for run in (directory/'acquisitions').iterdir():
            if not (run/'request.json').is_file():continue
            plan=p.read(run/'request.json');header=p.read(run/'observation_header.json')
            verified+=len(verified_prefix(run,plan,header['acquisition']['shots']))
        config=p.read(directory/'agent_config.json');config['compound_point_budgets']={'drive_refinement':402}
        config_path=batch/'execution-configs'/(q+'.json');p.save(config_path,config)
        config['runtime_execution_config']=dict(path=str(config_path),sha256=sha(config_path),source='prospective SQ continuation; old session configuration unchanged')
        configs[q]=config
        if action=='signed_ramsey_next_stage':
            saved=directory/'prepared_plan.json';archive=batch/'before-prepare'/(q+'.json');archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(saved.read_bytes())
            agent=LocalLabAgent(ROOT,pipeline=p,session_directory=directory,agent_config=config,lab_config=dict(lab,qubit_id=q))
            plan=agent.prepare('sq.ramsey_df',{})
            if len(plan['points'])!=402 or plan['execution_budget']['allowed_points']!=402:raise ValueError('Exact 402-point declared compound plan required')
            p.save(batch/'verified-next-plans'/(q+'.json'),plan)
        entry.update(previous_owner_status=entry['status'],status='prepared',recovery_action=action)
        if action!='preserve_needs_review':entry['reason']=''
    p.save(batch/'resume-actions.json',actions)
    p.save(batch/'preserved-raw-audit.json',dict(verified_points=verified,raw_sha256_all_verified=True,source_batch=str(source),all_source_tasks_returned=True,hardware_calls=0))
    (batch/'compiler-profile.json').write_bytes((source/'compiler-profile.json').read_bytes())
    m.pop('monitor_annotation',None)
    pins={}
    for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
        for f in (ROOT/folder).rglob('*.py'):pins[str(f)]=sha(f)
    for f in (batch/'execution-configs').glob('*.json'):pins[str(f)]=sha(f)
    pins[str(batch/'resume-actions.json')]=sha(batch/'resume-actions.json')
    for e in m['qubits']:
        directory=Path(e['session'])
        for name in ['hardware_snapshot.json','agent_config.json','session_origin.json','session_skill.md','session_skill_manifest.json']:
            f=directory/name;pins[str(f)]=sha(f)
        for f in (directory/'session_skills').rglob('*'):
            if f.is_file():pins[str(f)]=sha(f)
    for name in ['lab_config.json','native-binding.json']:(batch/name).write_bytes((source/name).read_bytes())
    p.save(batch/'source-pins.json',pins);p.save(batch/'batch.json',m)
    p.save(batch/'source-resume-boundary.json',dict(source=str(source),prior_pid=oldjob['pid'],prior_exited=True,
        returned_tasks=stats['returned_tasks'],native_tasks=stats['native_tasks'],saved_member_points=stats['saved_member_points'],
        hardware_replayed=False,goal_started_at=m['goal_started_at']))
    p.save(batch/'job.json',dict(status='prepared',epoch=m['epoch'],batch=str(batch),root=str(ROOT),model=m['model']))
    p.save(ROOT/'runtime/current_batch.json',dict(batch=str(batch),epoch=m['epoch'],source='sq33-saved-decision-and-ramsey-continuation',created_at=p.now()))
    return batch


def execute(batch):
    # Set CPU math budgets before process start in launch(), not during fits.
    from qmagent.batch.run_parallel_chip_batch import run
    from qmagent.parallel_acquisition import ParallelAcquisition
    from qmagent.native_admission import NativeSDKAdmission
    from qmagent.native_sdk_client import PersistentSDK
    from qcal_control.stable_readout import stable_readout_compiler
    from qcal_control.parallel_sq import compile_parallel_points
    from qcal_control.interlocks import require_idle
    batch=Path(batch).resolve();job=p.read(batch/'job.json')
    if job['status']!='dispatched' or (batch/'execution-intent.json').exists():raise ValueError('One fresh dispatched execution required')
    require_idle(ROOT,scan_legacy=True)
    p.save(batch/'execution-intent.json',dict(pid=os.getpid(),epoch=job['epoch'],at=p.now(),cz_enabled=False))
    import common
    common.connect()
    binding=p.read(batch/'native-binding.json');pins=p.read(batch/'source-pins.json')
    config=dict(source_pins=pins,producer=str(Path(__file__).parents[1]/'native_sdk_preflight.py'),
        input_roots=[str(batch/'transactions')],output_root=str(batch/'transactions'),snapshot=binding['snapshot'])
    p.save(batch/'sdk-worker-config.json',config)
    job.update(status='running',pid=os.getpid(),started_at=p.now());p.save(batch/'job.json',job)
    p.save(ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),status='running',pid=os.getpid(),log=str(batch/'campaign.log')))
    m=p.read(batch/'batch.json')
    try:
        with PersistentSDK(batch/'sdk-worker-config.json',log=batch/'sdk-worker.log') as sdk:
            admission=NativeSDKAdmission(batch,binding,pins,sdk);admission.observe()
            profile=p.read(batch/'compiler-profile.json')
            compiler=stable_readout_compiler(compile_parallel_points,{e['qubit'] for e in m['qubits']},readout_los=profile['readout_los'],max_if_ghz=.4)
            def broker_factory(root,destination):
                broker=ParallelAcquisition(root,destination,compiler=compiler,coalesce_seconds=.2,
                    max_parallel_width=33,before_submit=admission)
                broker.compiler_profile=profile
                return broker
            from qmagent.local_lab import LocalLabAgent
            from qmagent.sq_resume import resume_saved_work
            actions=p.read(batch/'resume-actions.json')
            class ResumingAgent(LocalLabAgent):
                def run(self,tool,scan=None):
                    if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
                        raise InterruptedError('Stop before next continuation acquisition')
                    self.p.broker.assert_healthy()
                    return super().run(tool,scan)
                def __init__(self,*args,**kwargs):
                    config_path=batch/'execution-configs'/(kwargs['agent_config']['qubit_id']+'.json')
                    config=p.read(config_path);config['runtime_execution_config']=dict(path=str(config_path),sha256=sha(config_path),source='prospective SQ continuation; old session configuration unchanged')
                    kwargs['agent_config']=config
                    super().__init__(*args,**kwargs)
                def auto(self,count):
                    action=actions[self.config['qubit_id']]['action']
                    if action=='preserve_needs_review':return None
                    return resume_saved_work(self,count,super().auto)
            run(batch,m,root=ROOT,broker_factory=broker_factory,agent_factory=ResumingAgent)
            elapsed=(p.datetime.now(p.TZ)-p.datetime.fromisoformat(m['goal_started_at'])).total_seconds()
            m['timing']['goal_wall_seconds']=elapsed
            m['timing']['within_target']=elapsed<=m.get('target_wall_seconds',1800)
            m['timing']['includes_prior_owner_and_recovery']=True
            p.save(batch/'batch.json',m)
        job.update(status=m['status'],finished_at=p.now())
    except BaseException as exc:
        job.update(status='blocked',error_type=type(exc).__name__,reason=str(exc),finished_at=p.now());raise
    finally:
        p.save(batch/'job.json',job)
        p.save(ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),status=job['status'],pid=os.getpid(),log=str(batch/'campaign.log')))


def launch(batch):
    batch=Path(batch).resolve()
    with SessionLock(ROOT/'runtime/parallel-agent-worker'),SessionLock(batch):
        job=p.read(batch/'job.json')
        if job['status']!='prepared':raise ValueError('Only a fresh prepared SQ33 job can launch')
        job.update(status='dispatched',dispatched_at=p.now());p.save(batch/'job.json',job)
    env=dict(os.environ)
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
    with (batch/'campaign.log').open('ab') as output:
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m','qmagent.batch.run_sq33_saved_resume','--execute',str(batch)],
            cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    p.save(ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),status='dispatched',pid=child.pid,log=str(batch/'campaign.log')))
    return dict(batch=str(batch),launcher_pid=child.pid,job=str(batch/'job.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',type=Path);group.add_argument('--launch',type=Path);group.add_argument('--execute',type=Path)
    a=parser.parse_args()
    if a.prepare:print(json.dumps(dict(batch=str(prepare(a.prepare)),hardware_calls=0)))
    elif a.launch:print(json.dumps(launch(a.launch)))
    else:execute(a.execute)


if __name__=='__main__':main()
