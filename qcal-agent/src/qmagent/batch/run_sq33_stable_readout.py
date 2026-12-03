"""Fixed-readout/atomic-reference 33-controller SQ recovery using maintained code and exact SDK admission.

No CZ executor is created. Preparation uses explicit closed-session seeds; no
acceptance/measurement is inherited and Registry is never written.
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
    stats=p.read(source/'parallel-hardware-status.json');failure=p.read(source/'parallel-hardware-failure.json')
    if (oldjob['status']=='running' or not oldjob.get('finished_at')
            or failure.get('error_type')!='InterruptedError' or stats['native_tasks']!=stats['returned_tasks']):
        raise ValueError('Ended owner and exact saved-boundary stop required')
    # A current process, even with a reused PID, must be inspected explicitly.
    result=subprocess.run(['powershell','-NoProfile','-Command',
        'Get-CimInstance Win32_Process -Filter "ProcessId = '+str(int(oldjob['pid']))+'" | Select-Object ProcessId,CommandLine | ConvertTo-Json'],
        capture_output=True,text=True,encoding='utf8',check=True)
    if result.stdout.strip():raise ValueError('Prior PID exists; verify command line before continuing')
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f');batch=ROOT/'data'/('batch-N36C10-sq33-fixed-reference-'+stamp)
    batch.mkdir(exist_ok=False)
    m=deepcopy(prior)
    m.update(batch=str(batch),epoch=str(uuid4()),status='prepared',resume_from=str(source),
        goal_started_at=prior.get('goal_started_at',prior['started_at']),
        previous_native_stats=stats,previous_owner_job=str(source/'job.json'),
        controller_recovery='Reference cohorts/LO mismatch: preserve raw history; replace only affected reference-dependent stages using fixed readout LO and atomic 0/1 frames',
        hardware_acquisition_submitted=True,hardware_submission_intents=stats['native_submission_intents'])
    for e in m['qubits']:
        e.update(previous_owner_status=e['status'],status='prepared',reason='');e.pop('reason_before_reference_correction',None)
    from qmagent.reference_recovery import inspect_correction
    from qmagent.known_prefix_resume import verified_prefix
    corrections={};verified=0
    for entry in m['qubits']:
        directory=Path(entry['session']);correction=inspect_correction(directory)
        if correction is None:raise ValueError('Explicit source-bound correction required for every target in this recovery')
        for run in (directory/'acquisitions').iterdir():
            if not (run/'request.json').is_file():continue
            plan=p.read(run/'request.json');header=p.read(run/'observation_header.json')
            verified+=len(verified_prefix(run,plan,header['acquisition']['shots']))
        corrections[entry['qubit']]=correction
    p.save(batch/'planned-context-corrections.json',corrections)
    p.save(batch/'preserved-raw-audit.json',dict(verified_points=verified,raw_sha256_all_verified=True,source_batch=str(source),all_source_tasks_returned=True,hardware_calls=0))
    profile=p.read(REPORT/'fixed-readout-carriers.json')
    proof=p.read(REPORT/'atomic-reference-native-audit.json')
    if sum(r['width'] for r in proof['frames'])!=33 or not all(r['all_two_windows'] and r['hardware_calls']==0 for r in proof['frames']):raise ValueError('Complete native atomic-reference proof required')
    p.save(batch/'compiler-profile.json',profile)
    m.pop('monitor_annotation',None)
    pins={}
    for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
        for f in (ROOT/folder).rglob('*.py'):pins[str(f)]=sha(f)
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
    p.save(ROOT/'runtime/current_batch.json',dict(batch=str(batch),epoch=m['epoch'],source='sq33-fixed-readout-reference-recovery',created_at=p.now()))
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
            from qmagent.reference_recovery import inspect_correction,apply_correction
            class ResumingAgent(LocalLabAgent):
                def run(self,tool,scan=None):
                    if (ROOT/'STOP_REQUESTED').exists() or (batch/'STOP_REQUESTED').exists():
                        raise InterruptedError('Stop before next continuation acquisition')
                    self.p.broker.assert_healthy()
                    return super().run(tool,scan)
                def auto(self,count):
                    correction=inspect_correction(self.current())
                    if correction is None:raise ValueError('No new explicit context correction; do not replay or silently continue')
                    stage=apply_correction(self.current(),correction)
                    next_stage=p.RouteState.from_dict(p.state(self.current())['route']).next_stage()
                    if next_stage.stage_id!=stage:raise ValueError('Correction must preserve all prior mandatory stages')
                    self.run(next_stage.tool,{})
                    return super().auto(count)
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
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m','qmagent.batch.run_sq33_stable_readout','--execute',str(batch)],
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
