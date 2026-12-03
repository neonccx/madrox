"""Measured population, phase and circuit diagnostics for diabatic CZ.

No optimization label or gate-fidelity claim is inferred from a population peak.
"""
import math
from pathlib import Path
import numpy as np
from .analysis import fit_phase, conditional_phase, wrap_phase, marginals


def _fit(group,target,shots):
    return fit_phase([r['analysis_phase_rad'] for r in group],
                     [r['marginals'][target] for r in group],shots)


def _conditional(fs):
    result=conditional_phase(*fs)
    result['phase_ci95_halfwidth_rad']=1.96*result['phase_se_rad']
    return result



def _phase_key(value):
    return round(wrap_phase(float(value)), 10)


def _reference_operations_match(plan, target, groups, *, zero=False, local=False):
    """Keep the entire fixed wrapper; replace only the CZ slot by T or zero."""
    points = {}
    for point in plan['points']:
        c = point['coordinates']; role = c.get('role')
        if role not in ('signal', 'phase_zero_reference') or c.get('target') != target:
            continue
        key = (c.get('control_state', 0), role, c.get('cz_enabled', True), _phase_key(c['analysis_phase_rad']))
        if key in points: return False
        points[key] = point.get('operations')
    for (control, enabled), rows in groups.items():
        if not enabled: continue
        for row in rows:
            angle = _phase_key(row['analysis_phase_rad'])
            on = points.get((control, 'signal', True, angle))
            reference_role = 'phase_zero_reference' if zero and not local else 'signal'
            off = points.get((control, reference_role, False, angle))
            if not isinstance(on, list) or not isinstance(off, list) or not on or not off: return False
            if sum(op.get('op') == 'cz' for op in on) != 1 or any(op.get('op') == 'cz' for op in off): return False
            normalized = []
            for op in on:
                if op.get('op') == 'cz':
                    duration = op.get('pulse', {}).get('duration_ns')
                    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0: return False
                    normalized.append(dict(op='wait', duration_ns=0. if zero else duration))
                else: normalized.append(op)
            if normalized != off: return False
    return True


def _fit_or_none(group, target, shots):
    try: return _fit(group, target, shots)
    except (ValueError, KeyError, TypeError): return None


def _matching_axes(groups):
    axes = [[_phase_key(r['analysis_phase_rad']) for r in group] for group in groups]
    return bool(axes and len(axes[0]) >= 4 and all(len(a) == len(set(a)) and set(a) == set(axes[0]) for a in axes))


def _phase_difference(first, reference, fits, scope, flags, definition):
    result = dict(conditional_phase_rad=None, phase_se_rad=None, distance_to_pi_rad=None,
        phase_ci95_halfwidth_rad=None, identifiable=False, status='needs_review', gate_verified=False,
        reference_subtracted=False, scope=scope, matching_reference_flags=flags, definition=definition,
        uncertainty_method='Quadrature of four independent phase-fit standard errors; shared systematic uncertainty is not estimated.')
    if first is not None and reference is not None:
        theta = wrap_phase(first['conditional_phase_rad']-reference['conditional_phase_rad'])
        se = math.sqrt(sum(f['phase_se_rad']**2 for f in fits))
        ok = all(flags.values())
        result.update(conditional_phase_rad=theta, phase_se_rad=se,
            distance_to_pi_rad=abs(wrap_phase(theta-math.pi)), phase_ci95_halfwidth_rad=1.96*se,
            reference_subtracted=True, identifiable=ok, status='characterized' if ok else 'needs_review')
    return result


def _matched_conditional(plan, rows, target, shots, *, complete, readout_valid):
    from .cz_plans import PHASE_ZERO_PROTOCOL
    groups = {(c, e): [r for r in rows if r.get('role') == 'signal' and
        r.get('control_state') == c and r.get('cz_enabled', True) is e]
        for c in (0, 1) for e in (False, True)}
    zero_groups = {c: [r for r in rows if r.get('role') == 'phase_zero_reference' and
        r.get('control_state') == c] for c in (0, 1)}
    fits = {key: _fit_or_none(group, target, shots) for key, group in groups.items()}
    on = [fits[(c, True)] for c in (0, 1)]; off = [fits[(c, False)] for c in (0, 1)]
    zero = [_fit_or_none(zero_groups[c], target, shots) for c in (0, 1)]
    conditional = lambda fs: _conditional(fs) if all(f is not None for f in fs) else None
    raw_on, raw_off, raw_zero = map(conditional, (on, off, zero))
    same_axes = _matching_axes(groups.values())
    base_flags = dict(all_four_branches=all(bool(group) for group in groups.values()),
        matching_axes=same_axes,
        matching_operations_and_duration=same_axes and _reference_operations_match(plan, target, groups),
        all_four_fits_identifiable=all(f is not None and f['identifiable'] for f in fits.values()),
        fresh_readout_validated=bool(readout_valid), complete_acquisition=bool(complete))
    zero_axes = _matching_axes(list(groups.values())+list(zero_groups.values()))
    zero_flags = dict(base_flags,
        explicit_zero_protocol=plan.get('scan', {}).get('phase_reference_protocol') == PHASE_ZERO_PROTOCOL,
        both_zero_branches=all(bool(g) for g in zero_groups.values()),
        matching_zero_axes=zero_axes,
        matching_zero_operations=zero_axes and _reference_operations_match(plan, target, groups, zero=True),
        zero_fits_identifiable=all(f is not None and f['identifiable'] for f in zero))
    relative = _phase_difference(raw_on, raw_off, on+off, 'relative_idle', base_flags,
        'wrap[(phi0,on(T)-phi1,on(T))-(phi0,off(T)-phi1,off(T))]')
    idle = _phase_difference(raw_off, raw_zero, off+zero, 'idle_slot', zero_flags,
        'wrap[(phi0,off(T)-phi1,off(T))-(phi0,zero(0)-phi1,zero(0))]')
    is_v2 = zero_flags['explicit_zero_protocol']
    if is_v2:
        result = _phase_difference(raw_on, raw_zero, on+zero, 'gate_slot_total', zero_flags,
            'wrap[(phi0,on(T)-phi1,on(T))-(phi0,zero(0)-phi1,zero(0))]')
    else:
        # Preserve the historical number as a relative-idle diagnostic, never a physical gate result.
        result = dict(relative, identifiable=False, status='needs_review', matching_reference_flags=zero_flags)
    result.update(physical_gate_phase_qualified=is_v2 and result['identifiable'],
        raw_on_conditional_phase=raw_on, gate_off_conditional_phase=raw_off, zero_conditional_phase=raw_zero,
        note='Effective kappa includes the fixed wrapper, XY pulses and guards; the zero-slot anchor is not pure preparation. '
             'On-minus-idle is relative-idle only; on-minus-zero measures the total gate slot, not gate fidelity.')
    return dict(branch_fits=on, reference_branch_fits=off, zero_reference_branch_fits=zero,
        conditional_phase_on=raw_on, conditional_phase_off=raw_off, conditional_phase_zero=raw_zero,
        relative_idle_phase=relative, idle_slot_phase=idle, conditional_phase=result)


def _local_phase_result(plan, target, group, shots, *, complete, readout_valid, validation=None):
    from .cz_plans import PHASE_ZERO_PROTOCOL
    v2 = plan.get('scan', {}).get('phase_reference_protocol') == PHASE_ZERO_PROTOCOL
    if validation is None:
        groups={(0,e): [r for r in group if r.get('role') == 'signal' and r.get('cz_enabled') is e] for e in (False,True)}
        fs=[_fit_or_none(groups[0,e],target,shots) for e in (False,True)]
        matching = _matching_axes(groups.values()) and _reference_operations_match(plan,target,groups,zero=v2,local=True)
    else:
        fs=[validation['zero_reference_branch_fits' if v2 else 'reference_branch_fits'][0],validation['branch_fits'][0]]
        matching=validation['conditional_phase']['identifiable']
    flags=dict(explicit_zero_protocol=v2,matching_reference=bool(matching),complete_acquisition=bool(complete),
        fresh_readout_validated=bool(readout_valid),both_fits_identifiable=all(f is not None and f['identifiable'] for f in fs))
    local=dict(local_z_phase_rad=None,correction_rz_rad=None,phase_se_rad=None,phase_ci95_halfwidth_rad=None,
        identifiable=False,branch_fits=fs,scope='gate_slot_total' if v2 else 'relative_idle',
        qualified_for_native_compensation=False,matching_reference_flags=flags,
        note='Zero-to-on total gate-slot local Z; fixed XY/guard wrapper is retained. Legacy equal-T subtraction is relative-idle only.')
    if all(f is not None for f in fs):
        theta=wrap_phase(fs[0]['phase_rad']-fs[1]['phase_rad']);se=math.hypot(fs[0]['phase_se_rad'],fs[1]['phase_se_rad'])
        local.update(local_z_phase_rad=theta,correction_rz_rad=-theta,phase_se_rad=se,
            phase_ci95_halfwidth_rad=1.96*se,identifiable=all(flags.values()),
            qualified_for_native_compensation=all(flags.values()))
    return local


def _groups(rows,keys):
    groups={}
    for row in rows:
        key=tuple(row.get(k) for k in keys)
        groups.setdefault(key,[]).append(row)
    return [(dict(zip(keys,key)),group) for key,group in groups.items()]


def binomial_interval95(probability,shots):
    """Wilson interval stays nonzero at finite-shot zero-event boundaries."""
    from .gates import finite
    p=finite(probability,'binomial probability')
    if not 0<=p<=1 or type(shots) is not int or shots<=0:raise ValueError('valid probability and positive integer shots required')
    z=1.959963984540054;denom=1+z*z/shots
    center=(p+z*z/(2*shots))/denom
    half=z*math.sqrt(p*(1-p)/shots+z*z/(4*shots*shots))/denom
    return max(0.,center-half),min(1.,center+half)


def _qutrit(out,plan,records,directory):
    """Train joint 4-D nearest centroids on half the shots; test on held-out half.

    Reference states are nominal preparations, so this is not SPAM-free readout
    fidelity or assignment-error mitigation. The raw I/Q remains unchanged.
    """
    if directory is None:
        out.update(qutrit_status='raw IQ directory required',status='needs_review');return
    qs=plan['qubits'];labels=[str(i)+str(j) for i in range(3) for j in range(3)]
    vectors={};centers={}
    for point,record in zip(plan['points'],records):
        if point['coordinates']['role']!='reference':continue
        label=point['coordinates']['prepared_bits']
        with np.load(Path(directory)/record['raw'],allow_pickle=False) as raw:
            arrays=[np.asarray(raw[q],float) for q in qs]
        if any(a.ndim!=3 or a.shape[-1]!=2 or len(a)<32 or not np.isfinite(a).all() for a in arrays) or arrays[0].shape!=arrays[1].shape:
            raise ValueError('qutrit IQ shot/window alignment invalid')
        vector=np.concatenate([a[:,-1,:] for a in arrays],axis=1)
        vectors[label]=vector;centers[label]=vector[:len(vector)//2].mean(axis=0)
    if set(centers)!=set(labels):raise ValueError('all nine qutrit references required')
    c=np.array([centers[k] for k in labels])
    scale=np.std(np.concatenate([vectors[k][:len(vectors[k])//2] for k in labels]),axis=0)
    if np.any(scale<=0):raise ValueError('qutrit reference feature variance is zero')
    def classify(x):return np.argmin(np.sum(((x[:,None,:]-c[None,:,:])/scale)**2,axis=2),axis=1)
    confusion=[]
    for label in labels:
        x=vectors[label];cls=classify(x[len(x)//2:])
        confusion.append((np.bincount(cls,minlength=9)/len(cls)).tolist())
    diagonal=np.diag(confusion);valid=bool(np.min(diagonal)>=.8 and np.linalg.cond(confusion)<100)
    out['qutrit_readout']=dict(labels=labels,confusion_matrix=confusion,
        nominal_assignment=float(np.mean(diagonal)),worst_state_assignment=float(min(diagonal)),
        condition_number=float(np.linalg.cond(confusion)) if np.linalg.matrix_rank(confusion)==9 else None,
        held_out=True,readout_separated=valid,preparation_independently_verified=False,
        correction_applied=False,model='joint nearest centroids; nominal states, half-shot holdout')
    for point,record,row in zip(plan['points'],records,out['rows']):
        if row['role']!='signal':continue
        with np.load(Path(directory)/record['raw'],allow_pickle=False) as raw:
            arrays=[np.asarray(raw[q],float) for q in qs]
        if arrays[0].shape!=arrays[1].shape or any(a.ndim!=3 or a.shape[-1]!=2 or not np.isfinite(a).all() for a in arrays):
            raise ValueError('signal qutrit IQ alignment invalid')
        x=np.concatenate([a[:,-1,:] for a in arrays],axis=1);cls=classify(x)
        probs=dict(zip(labels,(np.bincount(cls,minlength=9)/len(cls)).tolist()))
        leak=sum(v for k,v in probs.items() if '2' in k)
        lo,hi=binomial_interval95(leak,len(cls))
        row.update(qutrit_probabilities=probs,nominal_leakage=leak,
                   leakage_se=math.sqrt(leak*(1-leak)/len(cls)),qutrit_readout_separated=valid,
                   qutrit_shots=len(cls),nominal_leakage_lower95=lo,nominal_leakage_upper95=hi)
    out['leakage_measured']=bool(valid and any(r.get('role')=='signal' for r in out['rows']))
    out['caveats'].append('Three-state populations use nominal PiGate21 preparations; leakage includes preparation/readout error and needs independent calibration.')
    if not valid:out['status']='needs_review'


def summarize(plan,records,directory=None):
    if plan['experiment']=='pair.cz_irb':
        from .cz_irb import summarize as summarize_irb
        return summarize_irb(plan,records,directory)
    if plan['experiment']=='pair.coherence':
        from .coherence import summarize as summarize_coherence
        return summarize_coherence(plan,records,directory)
    if plan['experiment']=='pair.pi01_rabi':
        from .cz_pi01 import summarize as summarize_pi01
        return summarize_pi01(plan,records,directory)
    if plan['experiment'] in ('pair.pi21_rabi','pair.pi21_verify'):
        from .cz_pi21 import summarize as summarize_pi21
        return summarize_pi21(plan,records,directory)
    if plan['experiment']=='pair.phase_verify':
        from .cz_phase_verify import summarize as summarize_phase
        return summarize_phase(plan,records,directory)
    from .cz_prerequisite_plans import EXPERIMENTS as prerequisite_experiments
    if plan['experiment'] in prerequisite_experiments:
        from .cz_prerequisite_analysis import summarize as summarize_prerequisite
        return summarize_prerequisite(plan,records,directory)
    qs=plan['qubits'];experiment=plan['experiment'];rows=[]
    if len(records)>len(plan['points']):raise ValueError('more records than planned points')
    for i,(point,record) in enumerate(zip(plan['points'],records)):
        if record.get('index',i)!=i:raise ValueError('out-of-order observation records')
        rows.append(dict(**point['coordinates'],**record['analysis']))
    out=dict(experiment=experiment,qubits=qs,completed_points=len(records),expected_points=len(plan['points']),
        complete=len(records)==len(plan['points']),rows=rows,gate_verified=False,gate_fidelity_measured=False,
        leakage_measured=False,readout_correction_applied=False,status='characterized',metrics={},
        protocol='diabatic-cz-xu-pp50-56-v1',
        caveats=['Nominal preparation and readout include SPAM; probabilities are not gate fidelity.',
                 'Phase near pi and population return require separate leakage and independent benchmark evidence.'])
    signals=[r for r in rows if r['role'] in ('signal','phase_zero_reference') and 'marginals' in r and r.get('accepted_shape',True)]
    try:
        refs=[r for r in rows if r['role']=='reference' and 'joint' in r]
        if refs:
            labels=sorted({r['prepared_bits'] for r in refs})
            if all(set(k)<=set('01') for k in labels):
                matrix=[[r['joint']['probabilities'].get(k,0) for k in labels] for r in refs]
                out['metrics']['readout']=dict(labels=labels,nominal_assignment_matrix=matrix,
                    mean_nominal_assignment=float(np.mean([r['joint']['probabilities'].get(r['prepared_bits'],0) for r in refs])),
                    preparation_independently_verified=False)
                out['metrics']['readout'].update(source='Saved Registry classifier in original record.analysis; all recorded shots',
                                                 correction_applied=False,held_out=False)
        qutrit = plan.get('readout_levels')==3 or experiment in ('pair.qutrit_iq','pair.cz_leakage')
        if experiment!='pair.iqraw' and not qutrit:
            out.update(population_source='unvalidated_saved_registry',
                population_validation=dict(held_out=False,readout_separated=False,correction_applied=False))
            if directory is None:
                out['status']='needs_review'
                out['caveats'].append('Legacy saved-Registry populations only: no raw directory or fresh reference validation; diagnostic metrics are ineligible for acceptance.')
            else:
                from .cz_readout import fresh_binary_populations
                fresh,populations=fresh_binary_populations(plan,records,directory)
                out['metrics']['fresh_readout']=fresh
                out['population_validation']={k:fresh[k] for k in ('held_out','readout_separated','correction_applied')}
                if populations is None:
                    out.update(status='needs_review' if out['complete'] else 'incomplete',
                        analysis_error=fresh.get('population_analysis_error') or fresh.get('reason','Fresh references unavailable'))
                    out['caveats'].append('Original Registry populations are retained as unvalidated diagnostics; no fresh population result is available.')
                    return out
                out['population_source']='fresh_same_batch_binary_references'
                for row,population in zip(rows,populations):
                    row.update(joint=population,marginals=marginals(population),shots=population['shots'],
                               population_source=out['population_source'])
                signals=[r for r in rows if r['role'] in ('signal','phase_zero_reference') and r.get('accepted_shape',True)]
                out['caveats'].append('Populations are reclassified from raw IQ using fixed current-batch reference LDA; held-out diagnostics include SPAM. Original records and Registry are unchanged; no assignment correction applied.')
        if experiment=='pair.iqraw':
            from .cz_readout import fresh_binary_readout
            fresh=fresh_binary_readout(plan,records,directory)
            out['metrics']['fresh_readout']=fresh
            if 'readout' in out['metrics']:
                out['metrics']['readout'].update(source='Saved Registry classifier in original record.analysis; all recorded shots',
                    correction_applied=False,held_out=False)
            if not fresh['readout_separated']:out['status']='needs_review'
            out['caveats'].append('Fresh LDA uses first-half training and second-half testing within each nominal reference; it is not SPAM-free readout fidelity. Saved Registry populations remain unchanged.')
        elif experiment in ('pair.cz_coarse','pair.swap','pair.cz_diabatic_map'):
            candidates=[]
            for row in signals:
                bits=row['prepared_bits'];j=row['joint']['probabilities'];n=row.get('shots',plan['shots'])
                value=j[bits];row['population_return']=value
                candidate={k:row[k] for k in ('amplitude','gate_z_amplitude','duration_ns','repetitions') if k in row}
                candidate.update(population_return=value,population_return_se=math.sqrt(value*(1-value)/n))
                low=row.get('low_qubit',plan.get('scan',{}).get('low_qubit'))
                if low in qs:
                    proxy=1-row['marginals'][low];row['leakage_proxy_p0']=proxy
                    candidate.update(leakage_proxy_p0=proxy,leakage_proxy_se=math.sqrt(proxy*(1-proxy)/n))
                if experiment=='pair.swap':row['exchange_probability']=j.get(bits[::-1],0)
                candidates.append(candidate)
            out['metrics']['candidates']=candidates
            out['caveats'].append('Low-frequency P0 is a leakage proxy only under the specified diabatic exchange and preparation assumptions. No oscillation does not prove zero coupling.')
        elif experiment=='pair.cz_tomography':
            coherence=[];keys=['amplitude','gate_z_amplitude','duration_ns','repetitions','target','cz_enabled']
            for coords,group in _groups(signals,keys):
                values={round(wrap_phase(r['analysis_phase_rad']),9):1-r['marginals'][r['target']] for r in group}
                at=lambda a:values[round(wrap_phase(a),9)]
                dx=at(0)-at(math.pi);dy=at(math.pi/2)-at(-math.pi/2)
                c=math.hypot(dx,dy)
                se=math.sqrt(sum(v*(1-v)/plan['shots'] for v in values.values()))
                coherence.append(dict(**coords,two_abs_rho01=c,coherence_se_upper_bound=se,
                    phase_inferred=False))
            out['metrics']['coherence']=coherence
        elif experiment == 'pair.cz_phase':
            out.update(_matched_conditional(plan,signals,qs[1],plan['shots'],complete=out['complete'],
                readout_valid=out.get('population_validation',{}).get('readout_separated') is True))
            matched=out['conditional_phase']['identifiable']
            if not matched:out['status']='needs_review'
            out['caveats'].append('Total gate-slot phase requires on(T) minus zero(0), with both control states and fixed wrapper/guards. Equal-T on-minus-off is only relative-idle because idle ZZ is real; legacy results are retained as diagnostics.')
        elif experiment == 'pair.zz':
            phases=[]
            for coords,group in _groups(signals,['delay_ns']):
                fs=[_fit([r for r in group if r['control_state']==state],qs[1],plan['shots']) for state in (0,1)]
                result=_conditional(fs);phases.append(dict(**coords,**result))
                if not result['identifiable']:out['status']='needs_review'
            out['conditional_phase_vs_delay']=phases
            out['zz_rate_status']='Phase samples only; time-window alias and detuning confounds must be resolved before reporting a rate or off point.'
        elif experiment in ('pair.cz_local_phase','pair.cz_validate'):
            out['local_phase']={};validation={}
            for target in qs:
                group=[r for r in signals if r['target']==target]
                if experiment=='pair.cz_validate':
                    validation[target]=_matched_conditional(plan,group,target,plan['shots'],complete=out['complete'],
                        readout_valid=out.get('population_validation',{}).get('readout_separated') is True)
                    if not validation[target]['conditional_phase']['identifiable']:out['status']='needs_review'
                local=_local_phase_result(plan,target,group,plan['shots'],complete=out['complete'],
                    readout_valid=out.get('population_validation',{}).get('readout_separated') is True,
                    validation=validation.get(target))
                out['local_phase'][target]=local
                if not local['identifiable']:out['status']='needs_review'
            if validation:
                out['compensated_validation']=validation
                out['caveats'].append('Each validation direction uses on-minus-zero total gate-slot phase; on-minus-idle and idle-minus-zero remain diagnostics. Four on/zero fit errors are combined in quadrature. Compensation requires the same explicit v2 zero-slot protocol.')
        elif experiment=='pair.cz_echo':
            out['echo_fits']=[dict(cycles=c['cycles'],fringe_fit=_fit(g,qs[1],plan['shots'])) for c,g in _groups(signals,['cycles'])]
            out['echo_phase_status']='Each cycle has 2 CZ + 4 X; m-fold phase has aliases. Compare orthogonal axes and conditional phase, do not select a single maximum.'
            if any(not f['fringe_fit']['identifiable'] for f in out['echo_fits']):out['status']='needs_review'
        if plan.get('readout_levels')==3 or experiment in ('pair.qutrit_iq','pair.cz_leakage'):
            _qutrit(out,plan,records,directory)
        if experiment=='pair.cz_xeb':
            qutrit_xeb=plan.get('readout_levels')==3
            out['metrics']['xeb_readout']=dict(source='same_batch_qutrit_references' if qutrit_xeb else out['population_source'],
                leakage_event_score=0 if qutrit_xeb else None,computational_subspace_renormalized=False,
                correction_applied=False)
            if qutrit_xeb:
                signals=[r for r in rows if r['role']=='signal' and r.get('accepted_shape',True)]
                out['caveats'].append('Three-state XEB scores |2> events with zero ideal probability; all shots remain in the denominator. Computational populations are not postselected or renormalized.')
            estimates=[];non_estimable=[]
            for coords,group in _groups(signals,['circuit_depth']):
                numer=[];denom=[];shot_variances=[]
                for row in group:
                    ideal=row['ideal_probabilities'];observed=row['qutrit_probabilities'] if qutrit_xeb else row['joint']['probabilities']
                    denom.append(sum(v*v for v in ideal.values())-.25)
                    mean=sum(v*observed.get(k,0) for k,v in ideal.items())
                    numer.append(mean-.25)
                    shot_variances.append(max(0,sum(v*v*observed.get(k,0) for k,v in ideal.items())-mean**2)/plan['shots'])
                total=sum(denom)
                if total<=1e-8:
                    non_estimable.append(dict(**coords,xeb=None,xeb_se=None,estimable=False,
                        circuits=len(group),shots_per_circuit=plan['shots'],ideal_contrast_sum=total,
                        reason='insufficient_ideal_probability_contrast'))
                    continue
                value=sum(numer)/total
                # Cluster uncertainty over random circuits, not an artificial number of shots.
                residual=np.array(numer)-value*np.array(denom)
                cluster_var=float(np.var(residual,ddof=1)*len(group)) if len(group)>1 else 0.
                se=math.sqrt(max(cluster_var,sum(shot_variances)))/total
                estimates.append(dict(**coords,xeb=value,xeb_se=se,circuits=len(group),shots_per_circuit=plan['shots']))
            out['metrics']['xeb_by_depth']=sorted(estimates,key=lambda r:r['circuit_depth'])
            out['metrics']['xeb_non_estimable_depths']=sorted(non_estimable,key=lambda r:r['circuit_depth'])
            if non_estimable:
                out['status']='needs_review'
                out['caveats'].append('Declared XEB depth(s) have insufficient ideal probability contrast; no normalized score or standard error is identifiable there. Other depths are analyzed independently; all declared depths have not passed.')
            out['caveats'].append('XEB is a circuit-level estimator with local gates and SPAM; no isolated CZ fidelity or Pauli error is inferred. No unvalidated exponential conversion.')
    except (ValueError,KeyError,TypeError,OSError) as exc:
        out.update(status='needs_review',analysis_error=str(exc))
    if not out['complete']:out['status']='incomplete'
    if any(not r.get('accepted_shape',True) for r in rows) and out['complete']:out['status']='needs_review'
    return out
