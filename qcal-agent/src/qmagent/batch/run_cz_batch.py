"""Prepare and run one serial, single-use CZ Agent batch."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import traceback

from qcal_control.storage import read_json,write_json,now,HardwareLock
from qcal_control import cz_workflow as workflow


def source(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def publish_request(path,request):
    request['updated_at']=now()
    request['counts']={s:sum(t['status']==s for t in request['targets']) for s in {t['status'] for t in request['targets']}}
    request['hardware_acquired']=any(read_json(p).get('completed_points',0)>0 for t in request['targets']
        for p in (Path(t['round'])/'stages').glob('*/*/run.json'))
    write_json(path,request)


def joint_carriers(saved_devices):
    result={}
    for field in ('fc','fc_read'):
        values=[float(d[field]) for d in saved_devices.values()]
        if not values or any(not math.isclose(v,values[0],abs_tol=1e-10,rel_tol=0) for v in values):
            raise ValueError('saved SQ carrier mismatch; select a compatible saved context instead of inventing a new LO')
        result[field]=values[0]
    return result


def coupler_sweep(device):
    values=[float(v['zpa_c']) for v in device.get('qc_swap',{}).values()]
    if len(values)!=2 or any(not math.isfinite(v) for v in values) or not any(values):
        raise ValueError('two finite saved qubit-coupler exchange amplitudes required')
    limits=[min(0.,*values),max(0.,*values)]
    axis=sorted({round(v*f,9) for v in values for f in (.6,.8,1.)})
    axis=[min(limits[1],max(limits[0],v)) for v in axis]
    return limits,sorted(set(axis))


def choose_pairs(root,count=10,*,selection='best',couplers=None):
    inventory=read_json(Path(root)/'reports/single-qubit-session-inventory.json')['sessions'];best={}
    for row in inventory:
        iq=row.get('latest_iq',{})
        if not row['usable'] or not iq.get('passed') or iq.get('changed_working_parameters_after_iq'):continue
        score=iq['metrics']['assignment_fidelity']
        current=best.get(row['qubit'])
        if current is None or (selection=='recent' and row['session']>current[1]['session']) or (selection=='best' and score>current[0]):
            best[row['qubit']]=(score,row)
    pairs=[p for p in read_json(Path(root)/'configs/lq-topology.json')['pairs']
        if len(p['qubits'])==2 and all(q in best for q in p['qubits']) and (couplers is None or p['coupler'] in couplers)]
    pairs.sort(key=lambda p:(-min(best[q][0] for q in p['qubits']),p['coupler']))
    if len(pairs)<count:raise ValueError('not enough configured pairs with supported SQ inputs')
    return [(p,{q:best[q][1] for q in p['qubits']}) for p in pairs[:count]]


def _saved_scalars(row):
    folder=Path(row['path']);s=read_json(folder/'session.json')
    obs=read_json(folder/'attempts'/f"{row['latest_iq']['index']:04d}"/'observation.json')
    params=dict(obs['current_parameters'])
    for step in s['completed_steps']:
        if step['step_index']>=row['latest_iq']['index']:params.update(step.get('calibrated_parameters',{}))
    return params,[source(folder/'session.json'),source(folder/'hardware_snapshot.json'),
        source(folder/'attempts'/f"{row['latest_iq']['index']:04d}"/'observation.json')]


def prepare_batch(root,request_path,count=10,*,selection='best',couplers=None,coarse=False,priority_couplers=(),map_bounds=None):
    from qcal_control.backend_lqcs import LQCSBackend
    from qcal_control.gates import CZPulse
    from qcal_control.cz_evidence import SCHEMA
    root=Path(root).resolve();request_path=Path(request_path).resolve()
    if request_path.exists():raise ValueError('single-use CZ batch request already exists')
    if map_bounds is not None and not isinstance(map_bounds,dict):raise ValueError('map_bounds must be keyed by coupler')
    interface=read_json(root/'configs/lq-interface.json');backend=LQCSBackend(root,interface)
    connection=backend.connect();sample=backend.sample();wiring=backend._common().load_wiring()
    stamp=now().replace('-','').replace(':','').replace('.','').split('+')[0]
    rows=[];reviewer='Codex under explicit fresh CZ acquisition authorization'
    selected=choose_pairs(root,count,selection=selection,couplers=couplers)
    for name in reversed(priority_couplers):
        priority=choose_pairs(root,1,selection=selection,couplers=[name])[0]
        selected=[priority]+[item for item in selected if item[0]['coupler']!=name]
    selected=selected[:count]
    for pair,sq in selected:
        qs=pair['qubits'];coupler=pair['coupler'];folder=root/'data/gate-calibrations'/f'{coupler}-agent-{stamp}'
        folder.mkdir(parents=True);inputs=folder/'inputs';inputs.mkdir()
        names=set(qs)|{coupler}|{n for n in sample['config'] if sample[n].copy().get('_type')=='impa'}
        devices={n:deepcopy(sample[n].copy())|{'__name__':n} for n in sorted(names)}
        write_json(inputs/'registry-snapshot.json',dict(devices=devices,wiring=wiring,read_only=True,connection=connection))
        devices=read_json(inputs/'registry-snapshot.json')['devices']
        changes={};sources=[source(inputs/'registry-snapshot.json')];parameters={};saved_devices={}
        for q in qs:
            params,evidence=_saved_scalars(sq[q]);sources+=evidence;parameters[q]=params
            saved_devices[q]=next(d for d in read_json(Path(sq[q]['path'])/'hardware_snapshot.json')['registry_snapshot'] if d.get('__name__')==q)
            f10=params['drive_frequency_hz']/1e9;oldf10=devices[q]['f10']
            scalars={'f10':f10,'f21':devices[q]['f21']+f10-oldf10,'fread':params['readout_frequency_hz']/1e9,
                'PiGate.amp':params['pi_amplitude'],'PiHalf.amp':params['pi_over_2_amplitude'],'ReadIn.zpa':params['z_bias']}
            changes[q]={k:dict(value=float(v),bounds=[float(v),float(v)]) for k,v in scalars.items()}
        # Reuse the actually calibrated LO context, including analog mixer calibration.
        for field,value in joint_carriers(saved_devices).items():
            for q in qs:changes[q][field]=dict(value=value,bounds=[value,value])
        # SQ scans exclude the physical coupler: preserve that zero-baseline input locally.
        changes[coupler]={'bias_z':dict(value=0.,bounds=[0.,0.]),'read_zpa':dict(value=0.,bounds=[0.,0.])}
        from qcal_control.gates import required_slot_guard
        guard=required_slot_guard(devices,qs,coupler)
        if guard>24.:
            for q in qs:changes[q]['operation_guard_ns']=dict(value=guard,bounds=[guard,guard])
        patch=dict(schema_version=1,reviewer=reviewer,note='Frozen saved SQ working parameters; explicit joint carriers and local zero coupler baseline; no Registry write.',sources=sources,changes=changes)
        patch_path=inputs/'working-point-patch.json';write_json(patch_path,patch)
        normalized=workflow._load_working_point_patch(root,patch_path,qs,coupler=coupler)
        effective=workflow._apply_working_point_patch(devices,normalized)
        effective=workflow._align_patched_carriers(effective,normalized,qs,wiring,coupler)
        workflow._check_working_point_preflight(effective,qs,wiring,coupler)
        context=dict(sample_id='/'.join(interface['sample_path'][1:]),operating_point={q:effective[q] for q in qs},
            coupler_operating_point={coupler:{k:effective[coupler][k] for k in ('bias_z','read_zpa','timing')}},
            readout_revision='saved SQ inputs; current same-batch references required',
            waveform_revision='native-xu-ripple-20261101',phase_convention_revision='matched-gate-zero-off-v2',
            topology_revision=source(root/'configs/lq-topology.json')['sha256'],neighbor_context='current inactive Registry neighbors; serial pair acquisition')
        # These are delegated, explicit exploration bounds, not measured gate acceptance.
        limits,amplitudes=coupler_sweep(devices[coupler]);gate_limits=[-.16,.16]
        pulse=dict(qubits=qs,coupler=coupler,amplitude=amplitudes[len(amplitudes)//2],duration_ns=80.,amplitude_limits=limits,
            duration_limits_ns=[24.,280.],time_grid_ns=1.,edge_ns=2.,qubit_z={q:dict(amplitude=0.,limits=gate_limits) for q in qs},
            local_phase_rad={},phase_compensation_verified=False,
            waveform=dict(kind='xu_ripple_rect',r1=.1,r2=0.,gaussian_fwhm_ns=2.))
        CZPulse.from_dict(pulse)
        profile=f'{coupler}-agent-{stamp}'
        bounds=dict(scope='User-delegated bounded CZ exploration; no claim these bounds are calibrated interaction regions.',
            amplitude_limits=limits,duration_limits_ns=[24.,280.],gate_z_limits=gate_limits,
            source_scope='This exact coupler saved signed qc_swap.zpa_c endpoints bracket the delegated exploration; not critical_zpa, readout bias, or another coupler profile.',
            registry_coupler_reference=devices[coupler],nonzero_pulses_require_current_readout=True)
        write_json(inputs/'exploration-bounds.json',bounds)
        wf=workflow.create_workflow(root,qs,coupler,context,pulse,round_directory=folder)
        spec=read_json(wf);spec['model_summary_revision']='compact-cz-v1'
        if coarse:spec['acquisition_resolution']='coarse'
        low=min(qs,key=lambda q:parameters[q]['drive_frequency_hz']);high=next(q for q in qs if q!=low)
        from qmagent.cz_defaults import default_scans,scan_policy
        pair_bounds=(map_bounds or {}).get(coupler)
        irb_seed=int(hashlib.sha256((profile+' independent IRB').encode('utf-8')).hexdigest()[:8],16)
        scans=default_scans(pulse,low,high,coarse=coarse,
            seed=irb_seed,map_bounds=pair_bounds)
        policy=scan_policy(pulse,scans,map_bounds=pair_bounds)
        from qcal_control import plans
        preview=plans.build('pair.cz_diabatic_map',qs,scans['pair.cz_diabatic_map'],effective,
            512 if coarse else 1000,pulse)
        if preview['expected_points']!=229:raise ValueError('new default map must contain 225 signals plus four references')
        policy.update(shots_per_point=preview['shots'],total_map_shots=preview['total_shots'])
        spec['cz_agent_design']=policy;write_json(wf,spec)
        write_json(inputs/'scan-policy.json',policy)
        skill=(root/'qcal-agent/skills/cz-calibration/SKILL.md').read_text(encoding='utf-8')
        skill+='\nFrozen new-round design: '+json.dumps(policy,ensure_ascii=False)
        skill+='\nDeclared initial scans for this exact pair; one map, then source-supported phase refinement:\n'+json.dumps(scans,ensure_ascii=False)
        (inputs/'calibration-skill.md').write_text(skill,encoding='utf-8')
        write_json(inputs/'agent-input.json',dict(profile_name=profile,shots=512 if coarse else 1000,
            design_revision=policy['revision'],single_qubit_sources={q:sq[q]['path'] for q in qs},recommended_scans=scans))
        from qmagent.cz_agent import _profile
        _profile(root,profile,pulse)
        # Input knowledge is explicitly provisional, never newly measured physics.
        for key in workflow.PREREQUISITES:
            if key=='joint_readout':continue
            path=inputs/f'prerequisite-{key}.json'
            write_json(path,dict(schema_version=SCHEMA,workflow_context_id=workflow.fingerprint(context),prerequisite=key,
                reviewer=reviewer,note='Frozen input knowledge for bounded exploration only; actual phase/interaction/current readout measured in this round, not strict physical certification.',
                checks=[dict(name='sources frozen and declared under delegated bounded exploration',passed=True)],sources=sources+[source(inputs/'exploration-bounds.json')]))
            workflow.accept_prerequisite(root,wf,key,path,reviewer,'Input scope only; fresh native stages and final quality still required.')
        rows.append(dict(coupler=coupler,qubits=qs,round=str(folder),workflow=str(wf),status='prepared'))
    request=dict(schema_version='cz-agent-batch-v1',status='prepared',terminal=False,created_at=now(),model='gpt-6.1-sol',
        target_count=count,campaign_target_count=count,targets=rows,root=str(root),single_qubit_batch_remains_stopped=True,hardware_acquired=False,
        scope='Five-step core CZ plus identifiable IRB; success requires declared independent working targets, not just workflow completion')
    write_json(request_path,request);return request


def run_batch(root,request_path,*,resume=False):
    """Hold a dedicated worker lease across both measurement and model waits."""
    root=Path(root).resolve();lease=root/'runtime/cz-agent-worker';lease.mkdir(parents=True,exist_ok=True)
    with HardwareLock(lease):
        return _run_batch_impl(root,request_path,resume=resume)


def _run_batch_impl(root,request_path,*,resume=False):
    from qmagent.settings import load_settings
    from qmagent.api_policy import ApiPolicy
    from qmagent.cz_agent import run_round,ModelDecisionValidationError
    from qcal_control.interlocks import require_idle
    from contextlib import redirect_stdout,redirect_stderr
    root=Path(root).resolve();request_path=Path(request_path).resolve()
    # Validate model configuration before claiming the single-use worker intent.
    settings=replace(load_settings(root/'qcal-agent/.qcal-home'),max_new_tokens=4096,request_timeout=180.)
    if settings.model!='gpt-6.1-sol':raise ValueError('CZ batch pins the user-requested actual gpt-6.1-sol model')
    with HardwareLock(request_path.parent):
        request=read_json(request_path)
        if resume:
            import psutil
            if request['status']!='blocked':raise ValueError('only a saved blocked batch can resume')
            own_family={os.getpid(),*(p.pid for p in psutil.Process().parents())}
            for process in psutil.process_iter(['pid','name','cmdline']):
                command=' '.join(process.info['cmdline'] or [])
                if process.pid not in own_family and str(process.info['name']).lower().startswith('python') and 'qmagent.batch.run_cz_batch' in command and str(request_path).replace('\\','/') in command.replace('\\','/'):
                    raise ValueError('a worker for this exact request is still active')
            request.setdefault('recovery_history',[]).append(dict(previous_pid=request.get('pid'),previous_error=request.get('error'),
                resumed_at=now(),scope='saved decision continuation, no repeated acquisition'))
        elif request['status']!='prepared':raise ValueError('batch already claimed; inspect exact saved worker')
        request.update(status='running',pid=os.getpid());request.setdefault('started_at',now())
        if resume:request['resumed_at']=now()
        write_json(request_path,request)
        request.pop('error',None);request.pop('error_type',None)
    policy=ApiPolicy(settings,config_home=root/'qcal-agent/.qcal-home')
    stop=request_path.with_suffix('.STOP_REQUESTED')
    with request_path.with_suffix('.log').open('a',encoding='utf-8',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            for target in request['targets']:
                if target['status'] in ('calibration_succeeded','needs_review','stopped'):continue
                if resume and target['status']=='failed':
                    progress=Path(target['round'])/'progress.json'
                    if not progress.exists() or read_json(progress).get('status')!='pending_model_decision':
                        target.setdefault('recovery_history',[]).append(dict(at=now(),
                            action='preserve_native_failure_without_replay',
                            reason='Only a completed acquisition pending model decision may resume; failed/unused native plans stay archived.'))
                        publish_request(request_path,request)
                        continue
                if stop.exists():request.update(status='stopped',terminal=True);break
                require_idle(root,scan_legacy=True)
                if resume and target.get('error'):
                    target.setdefault('recovery_history',[]).append(dict(at=now(),
                        action='resume_saved_model_decision',previous_error=target.pop('error'),
                        previous_error_type=target.pop('error_type',None)))
                    target.pop('finished_at',None)
                request['active_coupler']=target['coupler'];target.update(status='running');target.setdefault('started_at',now())
                publish_request(request_path,request)
                try:
                    if request.get('qualify_current_sq_inputs'):
                        from qmagent.cz_inputs import qualify_pair
                        qualify_pair(root,target,stop_path=stop)
                    result=run_round(root,target['round'],policy,stop_path=stop,resume=resume)
                    target.update(status=result['status'],result=str(Path(target['round'])/'results/result.json'),finished_at=now())
                except InterruptedError as exc:
                    target.update(status='stopped',reason=str(exc),finished_at=now())
                    request.update(status='stopped',terminal=True)
                    break
                except BaseException as exc:
                    target.update(status='failed',error_type=type(exc).__name__,error=str(exc),finished_at=now())
                    write_json(Path(target['round'])/'results/failure.json',dict(**target,traceback=traceback.format_exc()))
                    progress=Path(target['round'])/'progress.json'
                    if progress.exists():
                        saved=read_json(progress)
                        saved.update(worker_state='blocked',worker_error=str(exc),worker_error_type=type(exc).__name__,updated_at=now())
                        if saved.get('status')!='pending_model_decision' or isinstance(exc,ModelDecisionValidationError):
                            saved['previous_status']=saved.get('status');saved.update(status='failed',terminal=True)
                            if isinstance(exc,ModelDecisionValidationError):
                                saved['failure_scope']='round_model_decision_validation'
                        write_json(progress,saved)
                    publish_request(request_path,request)
                    # Transport/protocol failures preserve the exact pending decision.
                    if (Path(target['round'])/'progress.json').exists() and read_json(Path(target['round'])/'progress.json').get('status')=='pending_model_decision':raise
                    require_idle(root,scan_legacy=True)
                publish_request(request_path,request)
                if (request.get('prioritize_one_success') and target is request['targets'][0]
                        and target['status']!='calibration_succeeded'):
                    request.update(status='blocked',terminal=False,
                        error='Priority coupler needs targeted review before expanding the queue')
                    break
            else:request.update(status='completed',terminal=True)
        except BaseException as exc:
            request.update(status='blocked',terminal=False,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
        finally:
            request.update(updated_at=now(),counts={s:sum(t['status']==s for t in request['targets']) for s in {t['status'] for t in request['targets']}})
            publish_request(request_path,request);policy.close()
    return request


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','resume'])
    parser.add_argument('--root',type=Path,default=Path('D:/bishe'));parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--map-bounds',type=Path,help='JSON object keyed by coupler, with optional amplitude_limits/duration_limits_ns within declared pulse limits')
    args=parser.parse_args();value=prepare_batch(args.root,args.request,map_bounds=read_json(args.map_bounds) if args.map_bounds else None) if args.action=='prepare' else run_batch(args.root,args.request,resume=args.action=='resume')
    print(json.dumps({'status':value['status'],'targets':value['target_count']}))


if __name__=='__main__':main()
