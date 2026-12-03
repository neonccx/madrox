"""Separate useful calibration progress from final readout certification."""
from .initial_iq import initial_optimization_evidence

WORK_PARAMETERS={'drive_frequency_hz','readout_frequency_hz','z_bias','pi_amplitude','pi_over_2_amplitude'}

def same_value(key,a,b):
    return abs(a-b)<=(1. if key.endswith('frequency_hz') else 1e-9)


def visible_iq(analysis):
    complete=analysis.get('acquisition_coverage',{}).get('complete') is True
    evidence=analysis.get('initial_optimization')
    if evidence is None:evidence=initial_optimization_evidence(analysis,complete)
    return bool(complete and evidence.get('permitted'))


def working_point_memory(state,analysis=None,parameters=None,step_index=None):
    checkpoints=[]
    for step in state.get('completed_steps',[]):
        if step.get('step_index') in state.get('invalid_context_step_indices',[]):continue
        if step.get('experiment')!='sq.iqraw':continue
        a=step.get('analysis_summary',{})
        if not visible_iq(a):continue
        values=step.get('acquisition_parameters',{})
        if not values:continue
        checkpoints.append(dict(step_index=step['step_index'],parameters=values.copy(),
            metrics=a.get('fit_result',{}).copy(),final_gate_passed=bool(a.get('acceptance',{}).get('passed'))))
    if analysis and visible_iq(analysis) and parameters:
        checkpoints.append(dict(step_index=step_index,parameters=parameters.copy(),
            metrics=analysis.get('fit_result',{}).copy(),final_gate_passed=bool(analysis.get('acceptance',{}).get('passed'))))
    if not checkpoints:return dict(has_usable_checkpoint=False,policy='No invented successful workpoint')
    # Actual IQ measurements only; scan winners are not independent checkpoints.
    best=max(checkpoints,key=lambda c:(c['final_gate_passed'],c['metrics'].get('assignment_fidelity',0),c['metrics'].get('snr',0)))
    current=(analysis or {}).get('fit_result',{});fidelity=current.get('assignment_fidelity')
    restore={k:v for k,v in best['parameters'].items() if k in WORK_PARAMETERS and k in (parameters or {}) and not same_value(k,v,parameters[k])}
    return dict(has_usable_checkpoint=True,best=best,usable_iq_count=len(checkpoints),restore_updates=restore,
        current_has_visible_separation=visible_iq(analysis or {}),
        assignment_change_from_best=(fidelity-best['metrics']['assignment_fidelity'] if isinstance(fidelity,(int,float)) else None),
        policy='Preserve the best measured workpoint. A final numerical gate failure alone does not identify wrong f10/fread. Use local diagnostics; do not exhaust unrelated peaks.')


def add_progress_evidence(analysis,state,parameters,step_index=None):
    memory=working_point_memory(state,analysis,parameters,step_index)
    analysis['working_point_memory']=memory
    working=analysis.setdefault('working_decision',{})
    options=[o for o in working.get('options',[]) if not o.get('evidence','').startswith('Restore measured IQ checkpoint ')]
    if memory.get('restore_updates'):
        values=memory['restore_updates']
        options.append(dict(parameters=values.copy(),tolerance={k:1. if k.endswith('frequency_hz') else 1e-9 for k in values},status='provisional',evidence='Restore measured IQ checkpoint '+str(memory['best']['step_index'])+'; fresh IQ still required; no final acceptance inferred'))
    working['options']=options
    return memory


def restoration_matches(memory,updates):
    expected=memory.get('restore_updates',{})
    return bool(expected and set(expected)==set(updates) and all(same_value(k,expected[k],v) for k,v in updates.items()))
