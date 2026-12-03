"""Fresh 33-controller SQ collection using maintained code and exact SDK admission.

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
    from qmagent.local_lab import LocalLabAgent
    from qmagent.parallel_campaign import prepare_sessions,SELECTED_QUBITS
    from qmagent.settings import load_settings
    from qcal_control.interlocks import require_idle
    require_idle(ROOT,scan_legacy=True)
    source=Path(source).resolve();prior=p.read(source/'batch.json')
    if set(e['qubit'] for e in prior['qubits'])!=SELECTED_QUBITS:raise ValueError('Explicit closed selected33 batch required')
    if prior['status']=='running':raise ValueError('Seed batch is active')
    lab=p.read(source/'lab_config.json');caps=p.read(REPORT/'native-scan-bounds.json')
    binding=p.read(REPORT/'current-execution-state.json')
    for f in caps['evidence']+caps['pi_evidence']:
        proof=p.read(f)
        if not proof['numeric_range_passed'] or proof['issues'] or proof['execution_state_sha256']!=binding['execution_state_sha256']:
            raise ValueError('Native scan bounds do not match loaded calibration evidence')
    snapshots={};configs={};origins={};sources={str(source/'batch.json'):sha(source/'batch.json')}
    for e in prior['qubits']:
        q=e['qubit'];session=Path(e['session']);config=p.read(session/'agent_config.json')
        agent=LocalLabAgent(ROOT,pipeline=p,session_directory=session,agent_config=config,lab_config=dict(lab,qubit_id=q))
        snapshot=agent.seed_snapshot(session)
        config=deepcopy(config);lo,hi=caps['zpa'][q]
        config.update(max_experiments=32,ramsey_phase_probe=True,generate_training=True,
            target_configuration_note='33 independent SQ controllers; same-ADC multiplexing; full12 fresh measurements; native IF-incompatible drives require explicit frames, never aliased')
        config['parameter_limits']['z_bias']=[lo,hi]
        for key in ['pi_amplitude','pi_over_2_amplitude']:
            config['parameter_limits'][key][1]=min(config['parameter_limits'][key][1],caps['pi_amplitude_max'])
        config['default_scans']['sq.s21_zpa2d'].update(zpa_center=(lo+hi)/2,zpa_span=hi-lo)
        config['default_scans']['sq.piamp']['amplitude_max']=min(config['default_scans']['sq.piamp']['amplitude_max'],caps['pi_amplitude_max'])
        config['default_scans']['sq.ramsey_df']['delay_points']=33
        config['native_scan_bounds_source']=dict(path=str(REPORT/'native-scan-bounds.json'),sha256=sha(REPORT/'native-scan-bounds.json'))
        bound={str(session/n):sha(session/n) for n in ['session.json','hardware_snapshot.json','agent_config.json']}
        sources.update(bound)
        snapshots[q]=snapshot;configs[q]=config
        origins[q]=dict(model=load_settings(ROOT/'qcal-agent/.qcal-home').model,
            seed_source='explicit_closed_session_settings_only',source_session=str(session),
            source_checksums=bound,initial_values_are_unmeasured=True,inherited_acceptance=False)
    stamp=p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S%f');batch=ROOT/'data'/('batch-N36C10-sq33-multiplex-'+stamp)
    m=prepare_sessions(ROOT,batch,stamp,snapshots,configs,origins)
    m.update(epoch=str(uuid4()),status='prepared',target_wall_seconds=1800,
        preparation_note='Software/native-command checks passed; awaiting actual first submission',
        source_batch=str(source),model=load_settings(ROOT/'qcal-agent/.qcal-home').model,
        physical_quality_verified=False,calibration_complete=False,mixed_cz_enabled=False,max_parallel_width=33)
    p.save(batch/'lab_config.json',lab);p.save(batch/'native-binding.json',binding)
    for folder in ['qcal-agent/src/qmagent','qcal-control/src/qcal_control']:
        for f in (ROOT/folder).rglob('*.py'):sources[str(f)]=sha(f)
    for e in m['qubits']:
        session=Path(e['session'])
        for name in ['hardware_snapshot.json','agent_config.json','session_origin.json','session_skill.md','session_skill_manifest.json']:
            f=session/name;sources[str(f)]=sha(f)
        for f in (session/'session_skills').rglob('*'):
            if f.is_file():sources[str(f)]=sha(f)
        # Build the exact first plan before admitting any hardware.
        agent=LocalLabAgent(ROOT,pipeline=p,session_directory=session,agent_config=configs[e['qubit']],lab_config=dict(lab,qubit_id=e['qubit']))
        agent.prepare('sq.s21')
    p.save(batch/'source-pins.json',sources);p.save(batch/'batch.json',m)
    p.save(batch/'job.json',dict(status='prepared',epoch=m['epoch'],batch=str(batch),root=str(ROOT),model=m['model']))
    p.save(ROOT/'runtime/current_batch.json',dict(batch=str(batch),epoch=m['epoch'],source='sq33-multiplex',created_at=p.now()))
    p.save(ROOT/'runtime/active_parallel_batch.json',dict(batch=str(batch),job=str(batch/'job.json'),status='prepared',log=str(batch/'campaign.log')))
    return batch


def execute(batch):
    # Set CPU math budgets before process start in launch(), not during fits.
    from qmagent.batch.run_parallel_chip_batch import run
    from qmagent.parallel_acquisition import ParallelAcquisition
    from qmagent.native_admission import NativeSDKAdmission
    from qmagent.native_sdk_client import PersistentSDK
    from qcal_control.calibration_carriers import calibration_compiler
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
            compiler=calibration_compiler(compile_parallel_points,{e['qubit'] for e in m['qubits']},max_if_ghz=.4)
            def broker_factory(root,destination):
                return ParallelAcquisition(root,destination,compiler=compiler,coalesce_seconds=.2,
                    max_parallel_width=33,before_submit=admission)
            run(batch,m,root=ROOT,broker_factory=broker_factory)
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
        child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m','qmagent.batch.run_sq33_multiplex','--execute',str(batch)],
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
