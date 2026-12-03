"""Model-driven native CZ controller; raw IQ remains inside qcal_control."""
from copy import deepcopy
from pathlib import Path
import json
import math

from qcal_control import cz_dataset as dataset
from qcal_control import cz_workflow as workflow
from qcal_control.storage import HardwareLock,read_json,write_json,now

CORE_EXPERIMENTS=('pair.iqraw','pair.cz_diabatic_map','pair.cz_phase','pair.cz_local_phase','pair.cz_validate','pair.cz_irb')
EXPERIMENT_LIMITS={e:(8 if e=='pair.cz_phase' else 3) for e in CORE_EXPERIMENTS}
WORKING_TARGETS=dict(policy='user-cz-coarse-fidelity-85-v1',minimum_irb_fidelity_estimate=.85,
                     minimum_statistical_ci95_lower=None,report_full_uncertainty=True)


class ModelDecisionValidationError(ValueError):
    """Bounded model proposal retries exhausted; isolate this measured round."""


def parse_model_decision(message,current_experiment=None):
    from .training_contract import parse_served_decision_message
    if current_experiment is None:
        calls=message.get('tool_calls',[]) if isinstance(message,dict) else []
        if len(calls)!=1 or calls[0].get('function',{}).get('name')!=dataset.TOOL_NAME:
            raise ValueError('exactly one CZ decision tool call is required')
        label=json.loads(calls[0]['function']['arguments'])
        if not isinstance(label,dict):raise ValueError('CZ tool arguments must be an object')
        return label
    return parse_served_decision_message(message,current_experiment,dataset.TOOL_NAME)


def working_quality(observations):
    latest={o['experiment']:o['analysis_tool_output'] for o in observations if o.get('status')=='completed'}
    validation=latest.get('pair.cz_validate',{});irb=latest.get('pair.cz_irb',{})
    directions=validation.get('compensated_validation',{});local=validation.get('local_phase',{})
    checks={}
    for q,v in directions.items():
        p=v.get('conditional_phase',{})
        checks[q+' conditional']=bool(p.get('identifiable') and p.get('distance_to_pi_rad') is not None
            and p['distance_to_pi_rad']+1.96*p['phase_se_rad']<=.35)
    for q,p in local.items():
        checks[q+' local']=bool(p.get('identifiable') and p.get('local_z_phase_rad') is not None
            and abs(p['local_z_phase_rad'])+1.96*p['phase_se_rad']<=.35)
    fit=irb.get('irb',{});ci=fit.get('statistical_ci95') or []
    estimate=fit.get('fidelity_estimate')
    estimate_ok=(isinstance(estimate,(int,float)) and not isinstance(estimate,bool)
                 and math.isfinite(estimate) and WORKING_TARGETS['minimum_irb_fidelity_estimate']<=estimate<=1.)
    checks['independent_bidirectional']=len(directions)==2 and len(local)==2
    vobs=next((o for o in reversed(observations) if o['experiment']=='pair.cz_validate'),{})
    iobs=next((o for o in reversed(observations) if o['experiment']=='pair.cz_irb'),{})
    checks['same_final_candidate']=bool(vobs.get('pulse') and vobs.get('pulse')==iobs.get('pulse')
        and observations[-1].get('pulse')==iobs.get('pulse'))
    checks['irb_estimate']=bool(irb.get('gate_fidelity_measured') and fit.get('estimate_available')
        and estimate_ok and len(ci)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in ci)
        and ci[0]<=ci[1])
    return dict(passed=all(checks.values()),checks=checks,conditional=directions,local=local,irb=fit,
        acceptance_criteria=deepcopy(WORKING_TARGETS),gate_verified=False,
        scope='declared working phase and IRB targets; no strict leakage/XEB certification')


def validate_finish(label,observations):
    if label.get('next_action')!='finish':return
    done={o['experiment'] for o in observations if o.get('status')=='completed'}
    missing=set(CORE_EXPERIMENTS)-done
    if missing:raise ValueError('mandatory measured CZ stages missing: '+', '.join(sorted(missing)))
    if label.get('calibration_success') and not working_quality(observations)['passed']:
        raise ValueError('independent working quality targets not met; do not claim successful finish')


def validate_budget(label,counts,limit=20):
    if sum(counts.values())>=limit and label.get('next_action') not in ('finish','escalate_human'):
        raise ValueError('measurement budget exhausted; choose a truthful terminal action with an empty scan')


def stage_limits(spec):
    """New policy applies only to explicitly versioned future rounds."""
    from .cz_defaults import DESIGN_REVISION,MAP_EXPERIMENT
    limits=dict(EXPERIMENT_LIMITS)
    if spec.get('cz_agent_design',{}).get('revision')==DESIGN_REVISION:
        limits[MAP_EXPERIMENT]=1
    return limits


def validate_stage_request(spec,experiment,scan,counts,*,calibrated_parameters=None):
    from .cz_defaults import DESIGN_REVISION,MAP_EXPERIMENT
    policy=spec.get('cz_agent_design',{})
    if policy.get('revision')!=DESIGN_REVISION:return
    if experiment==MAP_EXPERIMENT:
        if counts.get(experiment,0)>=1:raise ValueError('new design permits only one CZ parameter map')
        if scan!=policy['exact_map_scan']:raise ValueError('use the exact declared 15x15 map with fixed endpoint Gate-Z')
        if calibrated_parameters or spec['pulse']!=policy['initial_pulse']:
            raise ValueError('preserve the frozen initial pulse before the map')
    if experiment=='pair.cz_irb' and scan!=policy['declared_scans'][experiment]:
        raise ValueError('use the declared IRB lengths, sequences and independent seed')
    if experiment=='pair.cz_phase' and counts.get('pair.cz_phase',0):
        changes=calibrated_parameters or {}
        variables=sum(len(value) if key=='gate_z_amplitudes' and isinstance(value,dict) else 1
            for key,value in changes.items() if key in ('amplitude','duration_ns','gate_z_amplitudes'))
        if variables>1:raise ValueError('phase refinement changes one physical variable at a time')


def _profile(root,name,pulse):
    path=Path(root)/'configs/cz-profiles.json'
    with HardwareLock(path.parent):
        body=read_json(path)
        body['profiles'][name]=dict(enabled=True,pulse=pulse,gate_verified=False,
            status='agent_candidate_requires_measurement',provenance={'source':'actual CZ Agent candidate'})
        write_json(path,body)


def execution_options(spec,counts,observations=(),limit=20):
    p=spec['pulse'];t=p['duration_ns'];lo,hi=p['duration_limits_ns'];grid=p['time_grid_ns']
    probes=[round((t+d)/grid)*grid for d in (-8.,8.) if lo<=round((t+d)/grid)*grid<=hi]
    fine=sorted({round((t+d)/grid)*grid for d in (-2.,2.) if lo<=round((t+d)/grid)*grid<=hi and round((t+d)/grid)*grid!=t})
    single=[]
    if 'amplitude' in p:
        alo,ahi=p['amplitude_limits']
        single.extend({'amplitude':round(p['amplitude']+d,9)} for d in (-.02,.02)
            if alo<=round(p['amplitude']+d,9)<=ahi)
    for q,z in p.get('qubit_z',{}).items():
        zlo,zhi=z['limits']
        single.extend({'gate_z_amplitudes':{q:round(z['amplitude']+d,9)}} for d in (-.005,.005)
            if zlo<=round(z['amplitude']+d,9)<=zhi)
    phase_history=[]
    for observation in observations:
        if observation.get('status')!='completed' or observation.get('experiment')!='pair.cz_phase':continue
        fit=observation['analysis_tool_output'].get('conditional_phase',{})
        phase_history.append(dict(pulse=observation.get('pulse'),**{k:fit.get(k) for k in
            ('conditional_phase_rad','phase_se_rad','distance_to_pi_rad','identifiable','scope')}))
    options=dict(remaining_measured_stages=limit-sum(counts.values()),experiment_counts=counts,
        acceptance_criteria=deepcopy(WORKING_TARGETS),
        experiment_limits=stage_limits(spec),single_variable_pulse_probes=single,measured_phase_history=phase_history,
        next_candidate_probes=[{'duration_ns':v} for v in probes],
        fine_duration_probes=[{'duration_ns':v} for v in fine],
        phase_alias_warning='Fast diabatic phase can wind by more than pi across an 8 ns step. Use a bounded 1-2 grid-step probe near a good-return candidate to resolve an ambiguous duration slope; do not assume shortest-arc phase differences establish a global linear gradient.',
        proposal_scope='Untested future candidate, not an already measured/calibrated value. Choose via calibrated_parameters for the NEXT measurement, while keeping calibration_success=false for a failed current stage.',
        next_phase_scan={'phases_rad':[2*math.pi*i/(8 if spec.get('acquisition_resolution')=='coarse' else 16) for i in range(8 if spec.get('acquisition_resolution')=='coarse' else 16)],'phase_reference_protocol':'matched_gate_zero_off_v2'},
        parameter_placement='Physical amplitude/duration/gate-Z changes belong in calibrated_parameters; pair.cz_phase scan contains ONLY phases_rad and phase_reference_protocol. Terminal scan must be {}.')
    from .cz_defaults import DESIGN_REVISION,MAP_EXPERIMENT
    policy=spec.get('cz_agent_design',{})
    if policy.get('revision')==DESIGN_REVISION:
        options.update(design_revision=DESIGN_REVISION,next_map_scan=deepcopy(policy['exact_map_scan']),
            next_phase_scan=deepcopy(policy['declared_scans']['pair.cz_phase']),
            next_irb_scan=deepcopy(policy['declared_scans']['pair.cz_irb']),
            map_policy='One declared amplitude-duration map; both endpoint Gate-Z values fixed. No mandatory coarse/fine or extra Gate-Z map.')
    return options


def current_sq_qualification(root,folder,spec):
    receipt=Path(folder)/'inputs/current-sq-check.json'
    if not receipt.exists():return None
    state=read_json(receipt)
    if state.get('status')!='completed' or state.get('accepted') is not True or not state.get('runs'):
        raise ValueError('Current SQ qualification is not completed and accepted')
    directory,run,plan=workflow.verify_run(root,Path(state['runs'][-1]))
    if (run['status']!='completed' or plan['experiment']!='pair.phase_verify'
            or plan.get('workflow_context_id')!=workflow.fingerprint(spec['context'])):
        raise ValueError('Current SQ qualification does not match the actual operating context')
    analysis=read_json(directory/'analysis.json')
    if not analysis.get('phase_convention_consistent'):
        raise ValueError('Saved independent SQ axis check did not pass')
    return dict(status='completed',accepted=True,context_matches=True,
        independent_phase_axis_check_passed=True,current_readout_separated=True,
        frequency_checks={q:{k:f[k] for k in ('phase_slope_rad_per_ns','slope_se_rad_per_ns','reduced_chi_squared')}
                          for q,f in state['frequency_checks'].items()},
        completed_at=state.get('finished_at'),single_qubit_gate_fidelity_measured=False,
        scope=state.get('qualification_scope','Current measured SQ inputs, not a gate fidelity certificate'))


def _propose(root,wf,folder,session,policy,system,observation,observations,counts,stop_path=None,max_stages=20):
    feedback=[]
    for retry in range(4):
        if (folder/'STOP_REQUESTED').exists() or (stop_path and Path(stop_path).exists()):
            raise InterruptedError('user stop while saved model decision is pending')
        current=deepcopy(observation)
        spec=workflow.load_workflow(root,wf)
        current['controller_execution_options']=execution_options(spec,counts,observations,max_stages)
        declared=read_json(Path(folder)/'inputs/agent-input.json').get('recommended_scans',{})
        if 'pair.cz_irb' in declared:
            current['controller_execution_options']['next_irb_scan']=deepcopy(declared['pair.cz_irb'])
            current['controller_execution_options']['irb_parameter_contract']='next_experiment_parameters contains ONLY lengths, sequences, seed. Do not include shots: the controller supplies shots. After passing compensated validation preserve the current pulse with calibrated_parameters={}; do not resend existing physical parameters or local compensation.'
        qualification=current_sq_qualification(root,folder,spec)
        if qualification is not None:current['controller_execution_options']['current_sq_input_qualification']=qualification
        if feedback:current['controller_validation_feedback']=list(feedback)
        messages=[{'role':'system','content':system},{'role':'user','content':json.dumps(current,ensure_ascii=False,allow_nan=False)}]
        payload=policy._payload(messages,4096)
        payload.pop(policy.token_limit_parameter,None)
        payload.update(max_tokens=4096,temperature=0.0,tools=dataset.served_decision_tools(),
            parallel_tool_calls=False,tool_choice='auto')
        previous=list(session.glob('model-response-*.json'))
        if not previous and (session/'model-response.json').exists():
            write_json(session/'model-response-001.json',read_json(session/'model-response.json'))
        indices=[int(p.stem.rsplit('-',1)[1]) for p in session.glob('model-*.json') if p.stem.rsplit('-',1)[-1].isdigit()]
        number=max(indices,default=0)+1
        write_json(session/f'model-request-{number:03d}.json',dict(messages=messages,tools=payload['tools'],model=policy.model,raw_iq_sent=False))
        try:
            response=policy._complete(payload)
            receipt=dict(message=response,generation=policy.last_generation)
            write_json(session/f'model-response-{number:03d}.json',receipt);write_json(session/'model-response.json',receipt)
            label=parse_model_decision(response,observation['experiment'])
            dataset._model_review_receipt(label,policy.model,policy.last_generation,response,system)
            validate_budget(label,counts,max_stages)
            validate_finish(label,observations)
            if observation['experiment']=='pair.iqraw':
                fresh=read_json(session/'fresh-reference-review.json')
                if not fresh['readout_separated'] and label['next_action']!='escalate_human':
                    raise ValueError('current pair readout failed; escalate without nonzero CZ acquisition')
            if label['next_action']=='escalate_human' and observation['experiment'] in ('pair.cz_phase','pair.cz_validate'):
                a=observation['analysis_tool_output'];phase=a.get('conditional_phase',{})
                if observation['experiment']=='pair.cz_validate':
                    phase=next((v.get('conditional_phase',{}) for v in a.get('compensated_validation',{}).values()),{})
                if (phase.get('identifiable') and a.get('complete') and counts.get('pair.cz_phase',0)<EXPERIMENT_LIMITS['pair.cz_phase']
                    and sum(counts.values())<max_stages-3 and current['controller_execution_options']['next_candidate_probes']):
                    raise ValueError('The user already authorizes bounded candidate exploration and budget remains. An identifiable off-target phase needs a one-variable future phase probe before escalation; choose a bounded duration, amplitude or Gate-Z probe from controller_execution_options, put it in calibrated_parameters and use ONLY the provided phase scan fields. This proposes a measurement, not an accepted parameter or successful gate.')
            if label['next_action'] not in ('finish','escalate_human'):
                if label['next_experiment'] not in CORE_EXPERIMENTS:raise ValueError('next experiment must stay within the core route')
                if counts.get(label['next_experiment'],0)>=stage_limits(spec)[label['next_experiment']]:raise ValueError('next experiment retry budget exhausted; escalate')
                validate_stage_request(spec,label['next_experiment'],label['next_experiment_parameters'],counts,
                    calibrated_parameters=label.get('calibrated_parameters'))
            spec=workflow.load_workflow(root,wf)
            internal=dataset._load(root,wf)[3][-1]
            if 'local_phase_rad' in label.get('calibrated_parameters',{}):
                if observation['experiment']!='pair.cz_local_phase':
                    raise ValueError('Do not resend existing local compensation after validation. To preserve the current validated pulse use calibrated_parameters={}. For IRB use ONLY lengths, sequences and seed in next_experiment_parameters; shots are supplied by the controller.')
                measured=observation['analysis_tool_output'].get('local_phase',{})
                exact={q:p['local_z_phase_rad'] for q,p in measured.items()}
                if label['calibrated_parameters']!={'local_phase_rad':exact} or set(exact)!=set(spec['qubits']):
                    raise ValueError('local compensation must contain only the exact two measured local phases')
                if any(not p.get('identifiable') or p['phase_se_rad']>.25 for p in measured.values()):
                    raise ValueError('local phase is not identifiable within 0.25 rad SE')
                from qcal_control import plans
                candidate=deepcopy(spec['pulse']);candidate.update(local_phase_rad=exact,phase_compensation_verified=True)
                plans.build(label['next_experiment'],spec['qubits'],label['next_experiment_parameters'],internal['_devices'],1000,candidate)
            else:dataset._validate_decision(label,internal,spec)
            return label,response,current
        except ValueError as exc:
            from .api_policy import is_model_transport_error
            transport=is_model_transport_error(exc)
            if not transport:feedback.append(str(exc))
            write_json(session/f'model-rejected-{number:03d}.json',dict(reason=str(exc),generation=policy.last_generation,hardware_resubmitted=False))
            if retry==3:
                if transport:raise
                raise ModelDecisionValidationError(str(exc)) from exc
            if transport:
                import time
                time.sleep((5.,15.,30.)[retry])
        except Exception:
            write_json(session/f'model-error-{number:03d}.json',dict(generation=policy.last_generation,hardware_resubmitted=False))
            raise


def run_round(root,round_directory,policy,*,stop_path=None,max_stages=20,resume=False,executor=None):
    """Single-use worker; existing saved stages are inspected, never reacquired."""
    root=Path(root);folder=Path(round_directory);wf=folder/'workflow.json';progress=folder/'progress.json'
    inputs=read_json(folder/'inputs/agent-input.json');profile=inputs['profile_name']
    write_json(root/'runtime/latest_cz_workflow.json',dict(workflow=str(wf),updated_at=now()))
    system=dataset.SERVED_SYSTEM_PROMPT
    started=now();next_experiment='pair.iqraw';next_scan={};counts={};observations=[];pending=None
    existing=workflow.load_workflow(root,wf)['runs']
    if existing:
        if not resume:raise ValueError('round already contains stages; explicit resume required')
        started=read_json(Path(existing[0])/'run.json')['created_at']
        d=dataset.draft(root,wf)
        for a,o in zip(d['attempts'],d['observations']):
            counts[o['experiment']]=counts.get(o['experiment'],0)+1
            if a['review_status']=='approved':observations.append(o)
        last=d['attempts'][-1]
        if last['review_status']=='pending':
            if last['status']!='completed':raise ValueError('pending uncertain hardware cannot be resumed automatically')
            pending=Path(last['session']);next_experiment=d['observations'][-1]['experiment']
        else:
            label=last['review']['decision']
            if label['next_action'] in ('finish','escalate_human'):raise ValueError('terminal round cannot acquire again')
            next_experiment=label['next_experiment'];next_scan=label['next_experiment_parameters']
    for index in range(len(observations),max_stages):
        if (folder/'STOP_REQUESTED').exists() or (stop_path and Path(stop_path).exists()):
            write_json(progress,dict(status='stopped',terminal=True,updated_at=now()));return read_json(progress)
        if pending is None:
            spec=workflow.load_workflow(root,wf)
            validate_stage_request(spec,next_experiment,next_scan,counts)
            counts[next_experiment]=counts.get(next_experiment,0)+1
            if counts[next_experiment]>stage_limits(spec)[next_experiment]:raise ValueError('measured experiment retry budget exhausted')
            write_json(progress,dict(status='preparing',experiment=next_experiment,step=index+1,updated_at=now()))
            prepared=workflow.prepare(root,wf,next_experiment,next_scan,shots=inputs.get('shots',1000),
                profile_name=profile,working_point_patch=folder/'inputs/working-point-patch.json',
                purpose='independent_validation' if next_experiment in ('pair.cz_validate','pair.cz_irb') else 'calibration')
            session=Path(prepared['session'])
            if prepared['expected_points']>512:raise ValueError('CZ Agent plan point budget exceeded')
            write_json(progress,dict(status='acquiring',session=str(session),experiment=next_experiment,step=index+1,updated_at=now()))
            if executor is None:workflow.execute_run(root,wf,session)
            else:workflow.execute_run(root,wf,session,executor=executor)
        else:session=pending;pending=None
        _,state,plan=workflow.verify_run(root,session)
        if state['status']!='completed':raise ValueError('saved acquisition is incomplete; no automatic repetition')
        if next_experiment=='pair.iqraw':
            from qcal_control.cz_readout import fresh_binary_readout
            fresh=fresh_binary_readout(plan,state['records'],session)
            write_json(session/'fresh-reference-review.json',fresh)
            if fresh['readout_separated']:
                spec=workflow.load_workflow(root,wf);evidence=folder/'inputs/prerequisite-joint_readout.json'
                from qcal_control.cz_evidence import SCHEMA
                import hashlib
                sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in
                    [session/'plan.json',session/'run.json',session/'fresh-reference-review.json']]
                write_json(evidence,dict(schema_version=SCHEMA,workflow_context_id=workflow.fingerprint(spec['context']),
                    prerequisite='joint_readout',reviewer='local CZ Agent controller',
                    note='Current native joint IQ and held-out references separate; no SQ optimization or gate acceptance.',
                    checks=[dict(name='fresh_binary_readout_separated',passed=True)],sources=sources))
                workflow.accept_prerequisite(root,wf,'joint_readout',evidence,'local CZ Agent controller','Current raw-IQ reference check only.')
        draft=dataset.draft(root,wf);attempt=draft['attempts'][-1]
        observation=draft['observations'][-1];observations.append(observation)
        observation=deepcopy(observation)
        observation['previous_decisions']=[a['review']['decision'] for a in draft['attempts'][:-1]]
        write_json(progress,dict(status='pending_model_decision',session=str(session),step=index+1,updated_at=now()))
        label,response,model_observation=_propose(root,wf,folder,session,policy,system,observation,observations,counts,stop_path=stop_path,max_stages=max_stages)
        spec=workflow.load_workflow(root,wf)
        # The only compensation handoff is the exact identifiable measured phase.
        if 'local_phase_rad' in label.get('calibrated_parameters',{}):
            measured=observation['analysis_tool_output'].get('local_phase',{})
            exact={q:p['local_z_phase_rad'] for q,p in measured.items()}
            if label['calibrated_parameters']['local_phase_rad']!=exact:
                raise ValueError('model compensation differs from measured local phases')
            workflow.apply_local_phase(root,wf,session,'local CZ Agent '+policy.model,.25)
            spec=workflow.load_workflow(root,wf)
        # Validate both schema and the compiled next scan before committing a decision.
        internals=dataset._load(root,wf);internal=internals[3][-1]
        _,context=dataset._validate_decision(label,internal,spec)
        if context.get('pulse') and 'local_phase_rad' not in label['calibrated_parameters']:
            workflow.update_pulse(root,wf,context['pulse'],'local CZ Agent '+policy.model,label['calibration_reason'])
        spec=workflow.load_workflow(root,wf);_profile(root,profile,spec['pulse'])
        dataset.review(root,wf,session.name,label,reviewer='local CZ Agent',source='model',model=policy.model,
            generation=policy.last_generation,model_message=response,system_prompt=system,model_observation=model_observation)
        if label['next_action'] in ('finish','escalate_human'):
            quality=working_quality(observations)
            result=dict(status='calibration_succeeded' if label['next_action']=='finish' and label['calibration_success'] and quality['passed'] else 'needs_review',
                terminal=True,started_at=started,finished_at=now(),workflow=str(wf),actual_model=policy.model,
                workflow_executed=set(CORE_EXPERIMENTS)<={o['experiment'] for o in observations},
                quality=quality,gate_verified=False,pulse=spec['pulse'],reason=label['calibration_reason'])
            write_json(folder/'results/result.json',result)
            bundle=dataset.export_workflow(root,wf,assistant_final=True)
            import sys
            if str(root/'qcal-training') not in sys.path:sys.path.insert(0,str(root/'qcal-training'))
            from finetune.dataset import validate_session_example
            validate_session_example(bundle['example']);dataset._verify_export(bundle)
            training=root/'training_data/gate-calibrations'/folder.name;training.mkdir(parents=True,exist_ok=True)
            write_json(training/'bundle.json',bundle)
            line=json.dumps(bundle['example'],ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
            (training/'training.model.jsonl').write_text(line,encoding='utf-8')
            write_json(training/'manifest.json',bundle['source_manifest'])
            result['training_path']=str(training/'training.model.jsonl')
            write_json(folder/'results/result.json',result);write_json(progress,result)
            return result
        next_experiment=label['next_experiment'];next_scan=label['next_experiment_parameters']
        if next_experiment not in CORE_EXPERIMENTS:raise ValueError('experiment outside authorized core CZ Agent route')
    raise ValueError('CZ round measurement budget exhausted; saved measurements and decisions preserved')
