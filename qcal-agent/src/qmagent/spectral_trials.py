"""One candidate registry for execution, summaries and bounded saved-data review."""
import math

def same_workpoint(a,b):
    return all(k in a and k in b and abs(a[k]-b[k])<=t
               for k,t in [('z_bias',1e-9),('readout_frequency_hz',1.)])

def spectral_trials(state,current_parameters=None,pending_tool=None):
    parameters={};source=None;tried=[]
    for step in state.get('completed_steps',[]):
        if step.get('step_index') in state.get('invalid_context_step_indices',[]):continue
        before=dict(parameters,**step.get('acquisition_parameters',{}))
        if step.get('experiment')=='sq.spectroscopy':
            a=step.get('analysis_summary',{})
            candidates=a.get('candidates') or a.get('raw_response_analysis',{}).get('candidates',[])
            if candidates:
                if not source or not same_workpoint(source['parameters'],before):tried=[]
                review=a.get('saved_spectrum_review',{})
                source=dict(step_index=review.get('source_step_index',step['step_index']),parameters=before,analysis=a,candidates=candidates)
        if source and step.get('experiment')=='sq.iqraw' and same_workpoint(source['parameters'],before):
            if isinstance(before.get('drive_frequency_hz'),(int,float)):tried.append(before['drive_frequency_hz'])
        parameters.update(step.get('calibrated_parameters',{}))
    current=dict(parameters,**(current_parameters or {}))
    result=dict(version='spectral-trials-v2',source_step_index=None,status='no_saved_spectrum',
        untried_candidates=[],tried_frequency_hz=sorted(set(tried)),excluded_candidates=[],
        policy='Use analyzer-approved options; weak phase is not a veto; fresh IQ is mandatory')
    if not source:return result
    result['source_step_index']=source['step_index']
    coverage=source['analysis'].get('spectrum_coverage',{})
    result['spectrum_coverage']=coverage
    if coverage.get('needs_extension'):
        result['coverage_extension_request']=dict(next_action='continue',next_experiment='sq.spectroscopy',next_experiment_parameters=coverage['suggested_scan'])
    if not same_workpoint(source['parameters'],current):
        result.update(status='workpoint_changed',reason='Different or unknown bias/readout; empty list does not mean peaks exhausted')
        return result
    if pending_tool=='sq.iqraw' and isinstance(current.get('drive_frequency_hz'),(int,float)):tried.append(current['drive_frequency_hz'])
    a=source['analysis'];step=a.get('sampling_step_hz',a.get('raw_response_analysis',{}).get('sampling_step_hz',1.))
    tolerance=max(float(step)*.51,1.)
    options=a.get('working_decision',{}).get('options',[])
    for c in source['candidates']:
        f=c.get('drive_frequency_hz',c.get('frequency_hz'))
        if not isinstance(f,(int,float)) or not math.isfinite(f):continue
        local=c.get('local_analysis',{})
        fitted=local.get('fit_result',{}).get('drive_frequency_hz')
        preferred=fitted if local.get('frequency_reliable') and isinstance(fitted,(int,float)) and math.isfinite(fitted) else f
        matching=[o for o in options if abs(o.get('parameters',{}).get('drive_frequency_hz',-1)-preferred)<=max(o.get('tolerance',{}).get('drive_frequency_hz',1),tolerance)]
        eligible=bool(matching) or bool(c.get('trial_eligible')) or (
            not c.get('edge_hit',True) and max(c.get('prominence_snr',0),c.get('phase_evidence',{}).get('phase_snr',0))>=5)
        if c.get('edge_hit') or not eligible:
            result['excluded_candidates'].append(dict(candidate_id=c.get('candidate_id'),drive_frequency_hz=f,reason='edge or no analyzer-supported option'))
            continue
        measured=matching[0]['parameters']['drive_frequency_hz'] if matching else preferred
        if any(min(abs(measured-v),abs(f-v))<=tolerance for v in tried):continue
        if any(abs(measured-o['drive_frequency_hz'])<1 for o in result['untried_candidates']):continue
        result['untried_candidates'].append(dict(candidate_id=c.get('candidate_id'),drive_frequency_hz=measured,
            amplitude_prominence_snr=c.get('prominence_snr',0),joint_support=c.get('joint_support'),
            evidence_score=c.get('evidence_score',math.log1p(c.get('prominence_snr',0)))))
    result['untried_candidates'].sort(key=lambda c:c['evidence_score'],reverse=True)
    result.update(status='available' if result['untried_candidates'] else 'exhausted',
                  tried_frequency_hz=sorted(set(tried)),frequency_matching_tolerance_hz=tolerance)
    if result['untried_candidates']:
        result['next_request']=dict(calibration_success=False,calibrated_parameters=dict(drive_frequency_hz=result['untried_candidates'][0]['drive_frequency_hz']),next_action='continue',next_experiment='sq.iqraw',next_experiment_parameters={})
    return result


def readout_trials(state,analysis=None):
    context=(analysis or {}).get('s21_candidate_context')
    if not context:
        context=next((s.get('analysis_summary',{}).get('s21_candidate_context') for s in reversed(state.get('completed_steps',[])) if s.get('analysis_summary',{}).get('s21_candidate_context')), {})
    ids=set(context.get('untried_dip_ids',[]));candidates=[c for c in context.get('candidates',[]) if c.get('id') in ids]
    return dict(status='available' if candidates else 'none_confirmed_untried',untried_dips=candidates,
        next_requests=[dict(next_action='continue',next_experiment='sq.s21_zpa2d',next_experiment_parameters=dict(frequency_center_hz=c['frequency_hz'])) for c in candidates],
        note='Actual ZPA scans determine coverage; do not infer exhaustion from missing metadata')


def add_cached_spectrum_options(analysis,state,parameters):
    """Expose next-candidate evidence on IQ without inventing another experiment."""
    import copy
    trials=spectral_trials(state,parameters,'sq.iqraw')
    analysis['saved_spectrum_candidates']=trials
    working=analysis.setdefault('working_decision',{})
    working['options']=[o for o in working.get('options',[]) if not o.get('evidence','').startswith('Untried f10 from saved spectroscopy step ')]
    options=working['options']
    for candidate in trials['untried_candidates']:
        options.append(dict(parameters=dict(drive_frequency_hz=candidate['drive_frequency_hz']),
            tolerance=dict(drive_frequency_hz=min(trials.get('frequency_matching_tolerance_hz',1.),1e6)),
            status='provisional',evidence='Untried f10 from saved spectroscopy step '+str(trials['source_step_index'])+
                '; IQ at current f10 failed, selecting next trial is not accepting that IQ'))
    return trials
