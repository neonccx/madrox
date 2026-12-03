"""Deterministic, text-only decision summaries shared by training and serving."""
from __future__ import annotations
import copy
import math

SUMMARY_VERSION='physical-decision-summary-2'
RAW_KEYS={'measurement','cloud_points','iq','curve','grid','quadratures','measured_response_excerpt',
          'discrimination_curve','covariance','residuals','residual','predicted','values'}


def facts(value):
    """Keep semantic facts, not numerical series or raw arrays."""
    if isinstance(value,dict):
        return {k:facts(v) for k,v in value.items() if k not in RAW_KEYS
                and (not isinstance(v,list) or not v or isinstance(v[0],(dict,str)))}
    if isinstance(value,list):return [facts(v) for v in value]
    return copy.deepcopy(value)


def candidate_summary(candidate,*,detailed=True):
    keys=('candidate_id','response_group_id','frequency_hz','drive_frequency_hz','kind','kind_label','prominence',
          'prominence_snr','edge_hit','target_assignment','phase_evidence','joint_support','joint_rank','evidence_score','valley_contrast','trial_eligible','phase_role')
    result={k:copy.deepcopy(candidate[k]) for k in keys if k in candidate}
    if detailed:
        for key in ('local_analysis','complex_response_fit'):
            section=candidate.get(key)
            if isinstance(section,dict):
                result[key]={k:facts(section[k]) for k in ('fit_result','quality','frequency_reliable','linewidth_reliable',
                    'reliable','frequency_hz','frequency_standard_error_hz','fit_r2','checks','empirical_fit') if k in section}
    return result


def gate_summary(gate):
    return {k:facts(gate[k]) for k in ('passed','metrics','checks','thresholds','evaluation','reason') if k in gate}


def curve_features(curve):
    if not isinstance(curve,dict):return {}
    axis_key=next((k for k in ('delay_us','amplitude') if isinstance(curve.get(k),list)),None)
    x=curve.get(axis_key,[]) if axis_key else curve.get('sweep',{}).get('values',[])
    y=curve.get('nominal_excited_probability',curve.get('mean_iq_projection',curve.get('measurement',{}).get('i',[])))
    if not isinstance(x,list) or not isinstance(y,list) or len(x)!=len(y) or not x:return {}
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in x+y):return {}
    return dict(axis=axis_key or 'sweep',point_count=len(x),axis_min=min(x),axis_max=max(x),
        response_min=min(y),response_max=max(y),initial_response=y[0],final_response=y[-1],
        tail_mean=sum(y[-min(5,len(y)):])/min(5,len(y)))


def decision_evidence(output):
    """Represent repeated baseline conventions once; keep every measured option."""
    conventions=[]
    def visit(value,key=None):
        if isinstance(value,list):return [visit(item) for item in value]
        if not isinstance(value,dict):return value
        if key=='valley_contrast':
            convention={k:value[k] for k in ('method','units','limitation') if k in value}
            if convention and convention not in conventions:conventions.append(convention)
            return {k:visit(v,k) for k,v in value.items() if k not in convention}
        return {k:visit(v,k) for k,v in value.items()}
    result=visit(output)
    tracking=result.get('bias_response_summary',{}).get('branch_tracking',{})
    contrasts={(row.get('z_bias'),candidate.get('frequency_hz')):candidate.get('valley_contrast')
        for row in result.get('row_candidates',[]) for candidate in row.get('candidates',[])}
    def remove_duplicate_contrast(point):
        contrast=point.get('valley_contrast')
        if contrast is not None and contrast==contrasts.get((point.get('z_bias'),point.get('frequency_hz'))):
            point.pop('valley_contrast')
    for branch in tracking.get('branches',[]):
        # Per-candidate contrast metrics are already in row_candidates. Preserve
        # every branch point and all trend/fit/reliability fields, without a
        # second full copy of the same baseline measurements at each point.
        if result.get('row_candidates'):
            for key in ('points','working_points'):
                for point in branch.get(key,[]):remove_duplicate_contrast(point)
            remove_duplicate_contrast(branch.get('near_zero_bias_anchor',{}))
    if result.get('row_candidates'):
        for option in result.get('working_decision',{}).get('options',[]):
            evidence=option.get('evidence')
            if isinstance(evidence,str) and 'local baseline contrast=' in evidence:
                option['evidence']=evidence.split(';',1)[0]
                option['evidence_details']='row_candidates and bias_response_summary.branch_tracking; verify branch identity'
    if conventions:result['valley_contrast_conventions']=conventions
    return result


def compact_analysis(analysis):
    if analysis.get('summary_version')==SUMMARY_VERSION:return copy.deepcopy(analysis)
    keys=('reference_context','reference_context_warning','analysis_tool','analysis_version','hardware_validated','fit_result','quality','judgment','frequency_reliable',
          'linewidth_reliable','ambiguous','response_detected','response_summary','sampling_step_hz',
          'target_assignment','reference_usable_for_work','reference_is_provisional','population_summary',
          'paired_coverage','acquisition_coverage','working_decision',
          'initial_optimization','spectrum_coverage','working_point_memory','gate_response','saved_spectrum_candidates','saved_spectrum_review','backend_validation','empirical_fit','frequency_optimization_fit','frequency_refinement',
          'ramsey_probe_fits','spectral_evidence_summary','bias_response_summary','s21_candidate_context',
          'raw_response_summary','provisional_readout_validation','response_features','ramsey_sampling',
          'discrimination_summary','valley_contrast_conventions','error','analysis_error_type','note')
    output={k:facts(analysis[k]) for k in keys if k in analysis}
    output['summary_version']=SUMMARY_VERSION
    if analysis.get('bias_response_summary') and not analysis.get('summary_version'):
        from .bias_response import provisional_validation
        output['provisional_readout_validation']=provisional_validation(analysis)
    if output.get('bias_response_summary',{}).get('analysis_version')=='zpa-curve-contrast-v1':
        output['bias_response_summary'].pop('strongest_dip_diagnostic',None)
    for key in ('acceptance','reference_iq'):
        if isinstance(analysis.get(key),dict):output[key]=gate_summary(analysis[key])
    if 'candidates' in analysis:
        output['candidates']=[candidate_summary(c) for c in analysis['candidates']]
    if 'response_groups' in analysis:output['response_groups']=facts(analysis['response_groups'])
    if 'row_candidates' in analysis:
        rows=[]
        for row in analysis['row_candidates']:
            result={k:facts(row[k]) for k in ('z_bias','readout_amplitude','frequency_reliable',
                'linewidth_reliable','sampling_step_hz','ambiguous','response_groups','valley_contrast_summary') if k in row}
            result['candidates']=[candidate_summary(c,detailed=False) for c in row.get('candidates',[])]
            rows.append(result)
        output['row_candidates']=rows
    # Raw-spectrum fallback may have useful fit/ambiguity evidence absent at top level.
    raw=analysis.get('raw_response_analysis')
    if isinstance(raw,dict):
        output['raw_response_summary']={k:facts(raw[k]) for k in ('fit_result','quality','frequency_reliable',
            'ambiguous','response_summary','sampling_step_hz','response_detected') if k in raw}
    features=curve_features(analysis.get('curve',{}))
    if features:output['response_features']=features
    quadratures=analysis.get('quadratures',{})
    delays=quadratures.get('delay_us',[]) if isinstance(quadratures,dict) else []
    if len(delays)>1:
        step=(delays[-1]-delays[0])/(len(delays)-1)
        if step>0:
            nyquist=.5/step;rotation=analysis.get('fit_result',{}).get('observed_rotation_mhz')
            output['ramsey_sampling']=dict(delay_min_us=delays[0],delay_max_us=delays[-1],
                delay_points=len(delays),delay_step_us=step,nyquist_mhz=nyquist,
                rotation_near_sampling_limit=isinstance(rotation,(int,float)) and abs(rotation)>=.8*nyquist)
    curve=analysis.get('discrimination_curve',[])
    if curve:
        selected=analysis.get('fit_result',{}).get('readout_frequency_hz')
        index=(min(range(len(curve)),key=lambda i:abs(curve[i]['frequency_hz']-selected))
               if selected is not None else max(range(len(curve)),key=lambda i:curve[i]['heldout_accuracy']))
        fields=('frequency_hz','heldout_accuracy','f0','f1','accuracy_standard_error','normalized_distance')
        output['discrimination_summary']=dict(frequency_count=len(curve),
            frequency_min_hz=min(r['frequency_hz'] for r in curve),frequency_max_hz=max(r['frequency_hz'] for r in curve),
            minimum_accuracy=min(r['heldout_accuracy'] for r in curve),maximum_accuracy=max(r['heldout_accuracy'] for r in curve),
            selected_and_neighbors=[{k:row[k] for k in fields if k in row}
                for row in curve[max(0,index-1):min(len(curve),index+2)]])
    return decision_evidence(output)


def compact_history(steps):
    keys=('step_index','experiment','calibration_success','calibrated_parameters','calibration_reason',
          'next_action','next_experiment','next_experiment_parameters','review_source')
    # Preserve every failure/retest and accepted update; do not copy its full analysis.
    result=[]
    for step in steps:
        source=step | step.get('label',{})
        row={k:copy.deepcopy(source[k]) for k in keys if k in source}
        if 'source' in step:row['review_source']=step['source']
        result.append(row)
    return result


def compact_scan(scan):
    if not isinstance(scan,dict):return copy.deepcopy(scan)
    result={}
    for key,value in scan.items():
        if isinstance(value,list) and value and all(isinstance(v,(int,float)) for v in value):
            result[key+'_summary']=dict(minimum=min(value),maximum=max(value),count=len(value))
        elif key not in RAW_KEYS:result[key]=copy.deepcopy(value)
    return result


def compact_workflow(workflow):
    result=copy.deepcopy(workflow)
    if 'route' in result:result['route']=[{k:row[k] for k in ('stage_id','tool') if k in row} for row in result['route']]
    if isinstance(result.get('after_current'),dict):
        result['after_current'].pop('route',None)
        result['after_current'].pop('optional_experiments',None)
        result['after_current'].pop('meaning',None)
        result['after_current'].pop('conditional_extensions',None)
    result.pop('meaning',None)
    return result


def compact_physical_context(context):
    result=copy.deepcopy(context)
    for key in ('analysis_tool_output','analysis'):
        if isinstance(result.get(key),dict):result[key]=compact_analysis(result[key])
    for key in ('completed_steps','history'):
        if isinstance(result.get(key),list):result[key]=compact_history(result[key])
    if 'workflow' in result:result['workflow']=compact_workflow(result['workflow'])
    if 'scan' in result:result['scan']=compact_scan(result['scan'])
    limits=result.get('local_execution_limits')
    if isinstance(limits,dict) and isinstance(limits.get('default_scans'),dict):
        workflow=result.get('workflow',{})
        needed={result.get('experiment'),workflow.get('next_experiment'),
            workflow.get('after_current',{}).get('next_experiment')}
        # The executor owns defaults for the rest of the route. Send current
        # and immediate-next defaults; retain every tool's authorized bounds
        # and scan-key contract, including recovery actions.
        limits['default_scans']={tool:scan for tool,scan in limits['default_scans'].items() if tool in needed}
        limits['other_tool_defaults_applied_locally']=True
    return result
