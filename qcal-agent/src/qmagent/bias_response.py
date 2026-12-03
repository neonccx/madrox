"""Describe resolved readout-valley motion; never assign a physical qubit."""
import math
import numpy as np


def _summarize_strongest_dip(rows):
    result=dict(status='insufficient_evidence',reconsider_fread=False,total_rows=len(rows),
        bias_scope='readout_window_amplitude',method='strongest resolved interior magnitude dip per row',
        meaning='Valley motion is a candidate diagnostic, not target assignment or a sweet-spot proof')
    selected=[];steps=[];ambiguous_rows=0
    for row in sorted(rows,key=lambda r:r['z_bias']):
        step=row.get('sampling_step_hz',0)
        if isinstance(step,(int,float)) and math.isfinite(step) and step>0:steps.append(step)
        candidates=[c for c in row.get('candidates',[]) if c.get('kind')=='dip' and not c.get('edge_hit',False)
            and c.get('prominence_snr',0)>=5 and math.isfinite(c.get('frequency_hz',float('nan')))]
        if not candidates:continue
        candidates.sort(key=lambda c:c.get('prominence',0),reverse=True)
        if len(candidates)>1 and candidates[1].get('prominence',0)>=.8*candidates[0].get('prominence',0):ambiguous_rows+=1
        selected.append((row['z_bias'],candidates[0]['frequency_hz']))
    result.update(resolved_rows=len(selected),row_coverage=len(selected)/max(1,len(rows)))
    if len(rows)<5 or len(selected)<5 or result['row_coverage']<.7 or not steps:return result
    z,f=np.array(selected).T;resolution=float(np.median(steps))
    if np.ptp(z)<=0:return result
    span=float(np.quantile(f,.95)-np.quantile(f,.05));jumps=float(np.max(abs(np.diff(f))))
    result.update(bias_min=float(z.min()),bias_max=float(z.max()),frequency_resolution_hz=resolution,
        ridge_frequency_min_hz=float(f.min()),ridge_frequency_max_hz=float(f.max()),
        robust_frequency_span_hz=span,flat_tolerance_hz=2*resolution,maximum_row_jump_hz=jumps,
        competing_dip_rows=ambiguous_rows)
    if jumps>4*resolution or ambiguous_rows>=max(2,len(selected)*.3):
        result.update(status='ambiguous_branch_tracking',suggested_action='inspect missing rows, competing modes and branch continuity')
    elif span<=2*resolution:
        result.update(status='flat_at_scan_resolution',reconsider_fread=True,
            suggested_action='revisit saved S21; try another untried supported response, then repeat ZPA2D before spectroscopy',
            caution='A nearly fixed valley raises wrong-response suspicion; limited range, resolution or weak coupling can also hide motion')
    else:
        d=np.diff(f);signs=set(np.sign(d[abs(d)>.5*resolution]))
        result.update(status='bias_dependent_branch',shape='turning_branch' if len(signs)>1 else 'locally_monotonic_branch',
            suggested_action='choose an interior supported bias/frequency pair; validate with spectroscopy and fresh IQ')
    return result


def summarize_bias_response(rows,grid=None):
    from .zpa_branch_tracking import track_bias_branches
    from .zpa_features import enrich_valleys,contrast_summary
    if grid is not None:enrich_valleys(rows,grid)
    result=_summarize_strongest_dip(rows)
    result['strongest_dip_diagnostic']=dict(result)
    result['branch_tracking']=track_bias_branches(rows)
    result['analysis_version']='zpa-curve-contrast-v1'
    result['baseline_contrast']=contrast_summary(rows)
    result['curve_name']='resonator bias-dependence / dispersive-shift valley trace; flux spectroscopy only when flux mapping is established'
    result['method']='all resolved dip branches; separate legacy strongest-dip diagnostic'
    if result['branch_tracking']['moving_branch_ids']:
        result.update(status='bias_dependent_branch',reconsider_fread=False,
            caution='Local trend and contrast override the legacy quantized-bin flat warning; target assignment still requires spectroscopy/IQ',
            suggested_action='Match each S21 source at its actual reference bias to an individual tracked branch; prefer supported moving branches and verify by spectroscopy/IQ')
    if result['branch_tracking'].get('supported_validation_branch_ids') and not result['branch_tracking']['moving_branch_ids']:
        result.update(status='strong_response_motion_unresolved',reconsider_fread=False,
            suggested_action='Strong local baseline contrast supports a provisional same-branch working point; lack of resolved curvature is not a veto. Validate spectroscopy and fresh IQ.')
    return result


def add_s21_context(analysis,completed_steps,current_frequency_hz,zpa_scans=None,reference_bias_by_step=None):
    """Give the decision maker prior alternatives without raw curves or shots."""
    # Keep the latest IDs stable; retain older wide-scan alternatives with
    # source-qualified IDs so a fine scan cannot erase other readout branches.
    import copy
    sources=[v for v in reversed(completed_steps) if v['experiment']=='sq.s21']
    prior=copy.deepcopy(sources[0].get('analysis_summary',{})) if sources else {}
    retained=list(prior.get('candidates',[]))
    latest_resolution=float(prior.get('sampling_step_hz',0))
    for source in sources[1:]:
        summary=source.get('analysis_summary',{})
        tolerance=max(1.,2*latest_resolution,2*float(summary.get('sampling_step_hz',0)))
        for candidate in summary.get('candidates',[]):
            if candidate.get('edge_hit') or candidate.get('prominence_snr',0)<5:continue
            if any(c.get('kind')==candidate.get('kind') and abs(c['frequency_hz']-candidate['frequency_hz'])<=tolerance for c in retained):continue
            candidate=copy.deepcopy(candidate)
            candidate['candidate_id']='s'+str(source['step_index'])+':'+candidate['candidate_id']
            candidate['source_step_index']=source['step_index']
            retained.append(candidate)
        prior['sampling_step_hz']=max(float(prior.get('sampling_step_hz',0)),float(summary.get('sampling_step_hz',0)))
    prior['candidates']=retained
    step=float(prior.get('sampling_step_hz',0));tolerance=max(1.,2*step)
    selected=[v['calibrated_parameters']['readout_frequency_hz'] for v in completed_steps
        if 'readout_frequency_hz' in v.get('calibrated_parameters',{})]
    options=[];grouped=set()
    by_id={c.get('candidate_id'):c for c in prior.get('candidates',[])}
    for group in prior.get('response_groups',[]):
        grouped.update(group.get('candidate_ids',[]))
        options.append(dict(id=group['response_group_id'],frequency_hz=group['frequency_hz'],kind='complex_response_group',
            source_step_index=sources[0]['step_index'],shape='contains_dip' if any(by_id.get(k,{}).get('kind')=='dip' for k in group.get('candidate_ids',[])) else 'unspecified',
            member_candidate_ids=group.get('candidate_ids',[]),
            prominence_snr=max((by_id.get(k,{}).get('prominence_snr',0) for k in group.get('candidate_ids',[])),default=0),
            target_assignment='unconfirmed'))
    for candidate in prior.get('candidates',[]):
        if candidate.get('candidate_id') in grouped or candidate.get('edge_hit') or candidate.get('prominence_snr',0)<5:continue
        options.append(dict(source_step_index=candidate.get('source_step_index',sources[0]['step_index'] if sources else None),id=candidate['candidate_id'],frequency_hz=candidate['frequency_hz'],kind='measured_peak_or_dip',
            shape=candidate.get('kind','unspecified'),prominence_snr=candidate['prominence_snr'],frequency_fit_reliable=candidate.get('local_analysis',{}).get('frequency_reliable',False),target_assignment='unconfirmed'))
    for option in options:
        option['previously_selected']=any(abs(v-option['frequency_hz'])<=tolerance for v in selected)
        option['near_current_frequency']=abs(current_frequency_hz-option['frequency_hz'])<=tolerance
    for option in options:
        option['selection_priority']=0 if option.get('shape') in {'dip','contains_dip'} else (2 if option.get('shape')=='peak' else 1)
    options.sort(key=lambda v:(v['selection_priority'],-v.get('prominence_snr',0)))
    scans=[]
    for saved in zpa_scans or []:
        scan=dict(saved)
        if options and scan.get('complete'):
            match=min(options,key=lambda v:abs(v['frequency_hz']-scan['center_hz']))
            if abs(match['frequency_hz']-scan['center_hz'])<=tolerance:scan['matched_candidate_id']=match['id']
        scans.append(scan)
    for option in options:
        option['previously_zpa_scanned']=any(v.get('matched_candidate_id')==option['id'] for v in scans)
    from .zpa_branch_tracking import match_s21_branches
    report=analysis.get('bias_response_summary',{}).get('branch_tracking',{})
    match_s21_branches(report,options,reference_bias_by_step or {})
    options.sort(key=lambda v:({'prefer_for_validation':0,'reconsider_static_neighbor':2}.get(v.get('branch_priority'),1),v['selection_priority'],-v.get('prominence_snr',0)))
    for option in options:
        evidence=[]
        for past in completed_steps:
            if past.get('experiment')!='sq.s21_zpa2d':continue
            summary=past.get('analysis_summary',{})
            past_scans=summary.get('s21_candidate_context',{}).get('actual_zpa_scans',[])
            contrast=summary.get('bias_response_summary',{}).get('baseline_contrast',{})
            if past_scans and abs(past_scans[-1].get('center_hz',0)-option['frequency_hz'])<=tolerance and contrast.get('status')=='measured_local_contrast':
                evidence.append(dict(source_step_index=past['step_index'],baseline_contrast=contrast))
        if evidence:option['previous_zpa_contrast']=evidence
    analysis['s21_candidate_context']=dict(summary_version=6,
        actual_zpa_scans=scans,
        untried_dip_ids=[v['id'] for v in options if v.get('shape') in {'dip','contains_dip'} and not v['previously_zpa_scanned']],selection_policy='resolved dips first, strongest supported dip first; peaks usually backup',
        unselected_dip_ids=[v['id'] for v in options if v.get('shape') in {'dip','contains_dip'} and not v['previously_selected']],
        current_frequency_hz=current_frequency_hz,matching_tolerance_hz=tolerance,
        candidates=options,note='Candidate IDs and response-group IDs differ; prior choice does not certify a target. No new S21 measurement.')
    return analysis


def provisional_validation(analysis):
    """Match measured same-row options to unique S21-anchored branches.

    A flat frequency trace can still support a readout working point. This
    receipt authorizes spectroscopy/fresh IQ only, never target certification.
    """
    result=dict(status='insufficient_evidence',points=[],target_assignment_verified=False,
        next_experiments=['sq.spectroscopy','sq.iqraw'],motion_is_required=False)
    if analysis.get('judgment',{}).get('acquisition',{}).get('status')!='passed':return result
    coverage=analysis.get('acquisition_coverage',{})
    if coverage.get('complete') is False:return result
    report=analysis.get('bias_response_summary',{}).get('branch_tracking',{})
    branches={b['branch_id']:b for b in report.get('branches',[])}
    matches={}
    for candidate in analysis.get('s21_candidate_context',{}).get('candidates',[]):
        match=candidate.get('zpa_branch_match',{})
        if match.get('status')!='unique' or len(match.get('matches',[]))!=1:continue
        branch=branches.get(match['matches'][0]['branch_id'])
        if branch and branch['status'] not in {'ambiguous','insufficient_coverage'}:
            matches[branch['branch_id']]=candidate['id']
    options=analysis.get('working_decision',{}).get('options',[])
    for identity,source in matches.items():
        branch=branches[identity]
        for point in branch.get('working_points',[]):
            contrast=point.get('valley_contrast',{})
            if not contrast.get('reliable') or point.get('prominence_snr',0)<5:continue
            updates=dict(z_bias=point['z_bias'],readout_frequency_hz=point['frequency_hz'])
            if not any(all(abs(o.get('parameters',{}).get(k,float('inf'))-v)<=o.get('tolerance',{}).get(k,1e-9)
                for k,v in updates.items()) for o in options):continue
            result['points'].append(dict(parameters=updates,branch_id=identity,s21_candidate_id=source,
                prominence_snr=point['prominence_snr'],normalized_depth=contrast.get('normalized_depth'),
                motion_resolved=branch.get('curve_evidence',{}).get('supported',False)))
    if result['points']:result['status']='ready_for_validation'
    return result


def validation_before_abandoning(state,analysis,remaining_decisions):
    """Request one fresh validation, respecting trusted termination/history."""
    if (remaining_decisions is None or remaining_decisions<2
            or state.get('status') in {'stopped','paused','blocked','failed'}
            or state.get('deadline_exhausted') or state.get('acquisition_fault')):
        return False
    validation=provisional_validation(analysis)
    if validation['status']!='ready_for_validation':return False
    # A completed IQ on this branch makes abandonment reviewable; never force
    # the identical validation again just because the old ZPA still has options.
    for step in state.get('completed_steps',[]):
        if step.get('experiment')!='sq.iqraw':continue
        params=step.get('acquisition_parameters',{})
        for point in validation['points']:
            target=point['parameters']
            if (abs(params.get('z_bias',float('inf'))-target['z_bias'])<=1e-6
                    and abs(params.get('readout_frequency_hz',float('inf'))-target['readout_frequency_hz'])<=2e5):
                return False
    return True
