"""Observable initial separation permits optimization, never final acceptance."""
import math

def initial_optimization_evidence(analysis,complete=True):
    metric=analysis.get('fit_result',{});counts=analysis.get('acceptance',{}).get('test_shots_per_state',[])
    thresholds=dict(assignment_fidelity=.60,f0=.55,f1=.55,visibility=.20,snr=.30)
    checks={k:isinstance(metric.get(k),(int,float)) and math.isfinite(metric[k]) and metric[k]>=v for k,v in thresholds.items()}
    checks['complete']=bool(complete)
    checks['heldout_samples']=len(counts)==2 and all(isinstance(n,(int,float)) and n>=64 for n in counts)
    lower=[]
    if checks['heldout_samples']:
        for key,n in zip(['f0','f1'],counts):
            value=metric.get(key)
            if not isinstance(value,(int,float)) or not 0<=value<=1:break
            z=1.96
            lower.append((value+z*z/(2*n)-z*math.sqrt(value*(1-value)/n+z*z/(4*n*n)))/(1+z*z/n))
    checks['both_states_above_chance']=len(lower)==2 and min(lower)>.5
    return dict(version='initial-optimization-v1',permitted=all(checks.values()),checks=checks,thresholds=thresholds,
        class_accuracy_95pct_lower=lower,final_acceptance_unchanged=True,
        scope='Observable provisional initial separation; not final readout fidelity or usable population references',
        next_experiment_if_permitted='sq.piamp',
        reference_usable_for_work_is_not_an_initial_optimization_veto=True)
