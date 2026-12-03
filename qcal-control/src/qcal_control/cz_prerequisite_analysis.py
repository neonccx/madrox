"""Raw-IQ diagnostics for CZ physical prerequisites, without parameter writes.

Same-acquisition references include nominal preparation/SPAM. Spectral IQ shifts
are receiver-unit responses, and timing overlap is a diagnostic with scan-window
and coherent-dynamics confounds; neither is a gate-quality acceptance rule.
"""
from collections import defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np

from .cz_readout import fresh_binary_readout
from .cz_analysis import binomial_interval95

EXPERIMENTS = ('pair.f12_spectroscopy', 'pair.coupler_exchange', 'pair.coupler_timing')
THRESHOLDS = dict(min_contrast=.10, min_snr=5., maximum_control_drift=.15,
                  maximum_control_fraction=.5, minimum_fit_r2=.7, minimum_fwhm_intervals=2., minimum_halfheight_points=3)


def _group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    return [(dict(zip(keys, values)), group) for values, group in groups.items()]


def _raw(plan, record, directory):
    if directory is None:
        raise ValueError('saved raw IQ directory required')
    base = Path(directory).resolve()
    path = (base/record['raw']).resolve()
    if not path.is_relative_to(base) or path.suffix != '.npz':
        raise ValueError('raw IQ path outside session')
    if hashlib.sha256(path.read_bytes()).hexdigest() != record.get('sha256'):
        raise ValueError('raw IQ checksum missing or mismatched')
    with np.load(path, allow_pickle=False) as archive:
        arrays = [np.asarray(archive[q], dtype=float) for q in plan['qubits']]
    shots = plan['shots']
    if (any(a.ndim != 3 or a.shape[0] != shots or a.shape[1] < 1 or a.shape[2] != 2 or
            not np.isfinite(a).all() for a in arrays) or arrays[0].shape != arrays[1].shape):
        raise ValueError('raw IQ shot/window/shape alignment invalid')
    return {q: a[:, -1, :] for q, a in zip(plan['qubits'], arrays)}


def _mean(row):
    return np.asarray(row['iq_mean'], float)


def _cov(row):
    return np.asarray(row['iq_mean_covariance'], float)


def _norm(vector, covariance):
    value = float(np.linalg.norm(vector))
    direction = vector/value if value > 1e-15 else np.array([1., 0.])
    se = math.sqrt(max(0., float(direction@covariance@direction)))
    conservative_se = math.sqrt(max(float(np.linalg.eigvalsh(covariance).max()), 1e-24))
    return value, se, value/conservative_se


def _controls(group, fields, expected):
    controls = {}
    for row in group:
        key = tuple(row.get(field) for field in fields)
        if key not in expected or key in controls or any(type(v) is not type(e) for v, e in zip(key, next(iter(expected)))):
            return {}, False
        if row.get('analysis_error'):
            return {}, False
        controls[key] = row
    return controls, set(controls) == set(expected)


def _f12_fit(rows, fresh_ok, complete):
    from scipy.optimize import curve_fit
    from scipy.signal import find_peaks
    usable = sorted([r for r in rows if r['complete_controls']], key=lambda r: r['frequency_hz'])
    flags = dict(complete_controls=len(usable) == len(rows), readout_separated=fresh_ok,
                 snr=False, interior_peak=False, prep_selective=False, single_peak=False,
                 fit_identifiable=False, linewidth_resolved=False, sufficient_points=len(usable) >= 7, complete_acquisition=complete)
    result = dict(flags=flags, identifiable=False, candidate_frequency_hz=None, frequency_se_hz=None,
                  fitted_response=None, detected_peak_frequencies_hz=[], observed_peak_frequency_hz=None,
                  frequency_step_hz=None, sampled_points_per_fwhm=None, response_points_above_half_max=None)
    if usable:
        observed=max(usable,key=lambda r:r['displacement'])
        result['observed_peak_frequency_hz']=float(observed['frequency_hz'])
    if len(usable) < 7:
        return result
    f = np.array([r['frequency_hz'] for r in usable])
    y = np.array([r['displacement'] for r in usable])
    se = np.array([max(r['displacement_se'], 1e-12) for r in usable])
    peak = int(np.argmax(y)); noise = float(np.median(se))
    baseline = float(np.median(np.r_[y[:2], y[-2:]]))
    prominence = max(4*noise, .15*float(np.ptp(y)))
    peaks, _ = find_peaks(y, prominence=prominence)
    result['detected_peak_frequencies_hz'] = [float(f[i]) for i in peaks]
    flags['single_peak'] = len(peaks) == 1
    flags['interior_peak'] = bool(0 < peak < len(y)-1 and f[0] < f[peak] < f[-1])
    flags['snr'] = bool(usable[peak]['snr'] >= THRESHOLDS['min_snr'] and
                         (y[peak]-baseline)/math.hypot(se[peak], noise) >= THRESHOLDS['min_snr'])
    prepared = usable[peak]['preparation_response']
    flags['prep_selective'] = bool(prepared['1']['snr'] >= THRESHOLDS['min_snr'] and
        prepared['0']['displacement'] <= THRESHOLDS['maximum_control_fraction']*prepared['1']['displacement']+3*noise)
    span = float(f[-1]-f[0])
    if span <= 0 or len(np.unique(f)) != len(f):
        return result
    x = (f-f[0])/span
    spacing=np.diff(f);step=float(np.median(spacing));local_step=float(max(spacing[max(0,peak-1):min(len(spacing),peak+1)]))
    result['frequency_step_hz']=step
    def model(t, base, slope, amplitude, center, width):
        return base+slope*(t-.5)+amplitude/(1+((t-center)/width)**2)
    try:
        scale = max(float(y.max()), noise)
        p, covariance = curve_fit(model, x, y, sigma=se, absolute_sigma=True,
            p0=[baseline, 0., max(y[peak]-baseline, noise), float(x[peak]), .08],
            bounds=([-scale, -5*scale, 0., 0., .001], [2*scale, 5*scale, 5*scale, 1., .5]), maxfev=20000)
        predicted = model(x, *p)
        total = float(np.sum((y-y.mean())**2))
        r2 = 1-float(np.sum((y-predicted)**2))/total if total > 1e-20 else 0.
        center_se = math.sqrt(max(0., float(covariance[3, 3])))*span
        center = float(f[0]+p[3]*span)
        fwhm=float(2*p[4]*span)
        above=y >= baseline+.5*max(float(y[peak]-baseline),0.)
        halfheight_points=int(above.sum())
        sampled=int(np.count_nonzero(np.abs(f-center)<=fwhm/2))
        flags['linewidth_resolved']=bool(fwhm >= THRESHOLDS['minimum_fwhm_intervals']*local_step and
            halfheight_points >= THRESHOLDS['minimum_halfheight_points'] and sampled >= THRESHOLDS['minimum_halfheight_points'] and
            np.any(above & (f<f[peak])) and np.any(above & (f>f[peak])))
        result.update(sampled_points_per_fwhm=sampled,response_points_above_half_max=halfheight_points,
            local_frequency_step_hz=local_step)
        flags['fit_identifiable'] = bool(np.isfinite(covariance).all() and r2 >= THRESHOLDS['minimum_fit_r2']
            and 0 < p[3] < 1 and 0 < center_se < span/5 and p[4] < .49)
        result.update(fitted_response=dict(model='Lorentzian magnitude + linear background; empirical candidate only',
            baseline=float(p[0]), slope=float(p[1]), amplitude=float(p[2]), frequency_hz=center,
            frequency_se_hz=center_se, fwhm_hz=float(2*p[4]*span), r2=r2,
            frequency_origin_hz=float(f[0]), frequency_span_hz=span),
            candidate_frequency_hz=center, frequency_se_hz=center_se)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        pass
    result['identifiable'] = all(flags.values())
    if not result['identifiable']:
        result.update(candidate_frequency_hz=None, frequency_se_hz=None)
    return result


def _spectroscopy(out, signals):
    responses = []
    for coords, group in _group(signals, ('target', 'z_amplitude', 'frequency_hz')):
        controls, valid = _controls(group, ('prepared_state', 'probe_enabled'),
                                   {(1, True), (1, False), (0, True), (0, False)})
        row = dict(**coords, complete_controls=valid)
        if valid:
            vectors = {}; covariances = {}; prepared = {}
            for state in (0, 1):
                on, off = controls[(state, True)], controls[(state, False)]
                vector = _mean(on)-_mean(off); cov = _cov(on)+_cov(off)
                vectors[state] = vector; covariances[state] = cov
                value, se, snr = _norm(vector, cov)
                prepared[str(state)] = dict(iq_difference=vector.tolist(), iq_covariance=cov.tolist(),
                    displacement=value, displacement_se=se, snr=snr)
            vector = vectors[1]-vectors[0]; cov = covariances[1]+covariances[0]
            value, se, snr = _norm(vector, cov)
            row.update(did_iq_mean=vector.tolist(), did_iq_covariance=cov.tolist(),
                did_iq_se=np.sqrt(np.maximum(0., np.diag(cov))).tolist(), displacement=value,
                displacement_se=se, snr=snr, preparation_response=prepared,
                uncertainty='Independent task mean covariances; no between-task drift/systematic error included')
        responses.append(row)
    slices = []; candidates = []
    for coords, group in _group(responses, ('target', 'z_amplitude')):
        fit = _f12_fit(group, out['metrics']['fresh_readout']['readout_separated'], out['complete'])
        entry = dict(**coords, **fit); slices.append(entry)
        if entry['identifiable']:
            candidates.append(dict(target=coords['target'], z_amplitude=coords['z_amplitude'],
                candidate_frequency_hz=entry['candidate_frequency_hz'], frequency_se_hz=entry['frequency_se_hz'],
                flags=entry['flags'], transition_assignment='candidate only; not independently verified'))
    out['metrics'].update(f12_response=responses, f12_slices=slices, f12_candidates=candidates)
    if not candidates:out['status'] = 'needs_review'
    out['caveats'].append('2-D IQ difference-in-differences is a receiver-unit response, not a state population. Controls reject common probe response; local drift and other transitions can remain.')


def _exchange(out, plan, signals):
    estimates = []; n = plan['shots']
    for coords, group in _group(signals, ('target', 'amplitude', 'duration_ns')):
        controls, valid = _controls(group, ('coupler_enabled', 'qubit_z_enabled'), {(True, False), (False, False)})
        flags = dict(complete_controls=valid, readout_separated=out['metrics']['fresh_readout']['readout_separated'],
                     complete_acquisition=out['complete'], strong_contrast=False)
        row = dict(**coords, coupler=plan['scan'].get('coupler', plan.get('coupler')),
            edge_ns=plan['scan'].get('edge_ns'), off_nominal_p1=None, on_nominal_p1=None,
            exchange_contrast=None, exchange_contrast_se=None, contrast_snr=None, flags=flags, identifiable=False)
        if valid:
            on, off = controls[(True, False)], controls[(False, False)]
            if 'nominal_p1' in on and 'nominal_p1' in off:
                contrast = off['nominal_p1']-on['nominal_p1']
                se = math.hypot(on['nominal_p1_se'], off['nominal_p1_se'])
                snr = contrast/max(se, 1/n)
                flags['strong_contrast'] = contrast >= THRESHOLDS['min_contrast'] and snr >= THRESHOLDS['min_snr']
                row.update(off_nominal_p1=off['nominal_p1'], on_nominal_p1=on['nominal_p1'],
                    exchange_contrast=contrast, exchange_contrast_se=se, contrast_snr=snr)
        row['identifiable'] = all(flags.values()); estimates.append(row)
    all_controls = bool(estimates) and all(r['flags']['complete_controls'] for r in estimates)
    for row in estimates:
        row['flags']['all_scan_controls'] = all_controls
        row['identifiable'] = all(row['flags'].values())
    out['metrics'].update(exchange_candidates=estimates, exchange_detected=any(r['identifiable'] for r in estimates))
    if not out['metrics']['exchange_detected']:out['status'] = 'needs_review'
    out['caveats'].append('Excitation loss with a coupler pulse is a nominal on/off diagnostic; detuning, relaxation and SPAM confound an exchange interpretation. No coupling rate is inferred.')


def _timing_estimate(group, pref1, pref1_se, fresh_ok, complete, shots):
    from scipy.signal import find_peaks
    usable = sorted([r for r in group if r['complete_controls']], key=lambda r: r['offset_ns'])
    flags = dict(complete_controls=len(usable) == len(group), complete_acquisition=complete,
        readout_separated=fresh_ok, baseline_exchange=False, stable_controls=False, response_snr=False,
        bilateral_edges=False, scan_brackets_zero=False, single_lobe=False, no_coherent_rebound=False, positive_detuning_response=False, sufficient_points=len(usable) >= 9)
    result = dict(identifiable=False, diagnostic_overlap_center_ns=None, center_se_ns=None,
        left_edge_ns=None, right_edge_ns=None, flags=flags,
        interpretation='Half-height center of control-subtracted diagnostic overlap; no hardware timing update')
    if len(usable) < 9 or pref1 is None:return result
    x = np.array([r['offset_ns'] for r in usable]); y = np.array([r['interaction_difference'] for r in usable])
    flags['scan_brackets_zero'] = bool(x.min() < 0 < x.max())
    se = np.array([max(r['interaction_se'], 1/shots) for r in usable])
    only = np.array([r['controls']['coupler_only']['nominal_p1'] for r in usable])
    zonly = np.array([r['controls']['qubit_z_only']['nominal_p1'] for r in usable])
    baseline_loss = pref1-float(np.mean(only))
    baseline_se = math.sqrt(sum(r['controls']['coupler_only']['nominal_p1_se']**2 for r in usable)/len(usable)**2+pref1_se**2)
    flags['baseline_exchange'] = baseline_loss >= THRESHOLDS['min_contrast'] and baseline_loss/max(baseline_se,1/shots) >= THRESHOLDS['min_snr']
    flags['stable_controls'] = bool(np.ptp(only) <= THRESHOLDS['maximum_control_drift'] and
        np.ptp(zonly) <= THRESHOLDS['maximum_control_drift'] and abs(float(zonly.mean())-pref1) <= .15)
    baseline = float(np.median(np.r_[y[:2],y[-2:]]))
    yy = y-baseline; peak = int(np.argmax(yy)); height = float(yy[peak]); noise = float(np.median(se))
    flags['positive_detuning_response'] = bool(height > 0 and height >= abs(float(yy.min())))
    flags['response_snr'] = height >= THRESHOLDS['min_contrast'] and height/max(math.hypot(se[peak],noise),1/shots) >= THRESHOLDS['min_snr']
    peaks, _ = find_peaks(yy, prominence=max(4*noise,.30*height), distance=2)
    flags['single_lobe'] = len(peaks) == 1
    flags['no_coherent_rebound'] = bool(float(yy.min()) >= -max(.3*height,4*noise))
    result.update(baseline_exchange_contrast=baseline_loss, baseline_exchange_se=baseline_se,
                  control_drift=max(float(np.ptp(only)),float(np.ptp(zonly))), response_amplitude=height)
    half = height/2; left = right = None
    for i in range(peak-1,-1,-1):
        if yy[i] <= half < yy[i+1]:left = i;break
    for i in range(peak,len(x)-1):
        if yy[i] >= half > yy[i+1]:right = i;break
    flags['bilateral_edges'] = bool(left is not None and right is not None and x[0] < x[peak] < x[-1]
        and abs(yy[0]) <= max(.35*height,4*noise) and abs(yy[-1]) <= max(.35*height,4*noise))
    if flags['bilateral_edges']:
        roots = []; errors = []
        for i in (left, right):
            slope = (yy[i+1]-yy[i])/(x[i+1]-x[i])
            if abs(slope) < 1e-15:flags['bilateral_edges'] = False;break
            roots.append(float(x[i]+(half-yy[i])/slope))
            errors.append(math.sqrt(se[i]**2+se[i+1]**2+.25*se[peak]**2)/abs(slope))
        if len(roots) == 2 and all(flags.values()):
            result.update(identifiable=True, diagnostic_overlap_center_ns=float(np.mean(roots)),
                center_se_ns=math.hypot(*errors)/2, left_edge_ns=roots[0],right_edge_ns=roots[1])
    return result


def _timing(out, plan, signals, pref1, pref1_se):
    response = []; names = {(True,True):'both',(True,False):'coupler_only',(False,True):'qubit_z_only'}
    fields = ('target','amplitude','duration_ns','qubit_z_amplitude','offset_ns')
    for coords, group in _group(signals, fields):
        controls, valid = _controls(group, ('coupler_enabled','qubit_z_enabled'), set(names))
        valid = valid and pref1 is not None and all('nominal_p1' in r for r in controls.values())
        row = dict(**coords, complete_controls=valid, controls={})
        if valid:
            row['controls'] = {name:dict(nominal_p1=controls[key]['nominal_p1'],
                nominal_p1_se=controls[key]['nominal_p1_se']) for key,name in names.items()}
            both, only, zonly = (row['controls'][key] for key in ('both','coupler_only','qubit_z_only'))
            row.update(interaction_difference=both['nominal_p1']-only['nominal_p1']-zonly['nominal_p1']+pref1,
                interaction_se=math.sqrt(sum(c['nominal_p1_se']**2 for c in row['controls'].values())+pref1_se**2))
        response.append(row)
    estimates = []
    for coords,group in _group(response, fields[:-1]):
        estimate = _timing_estimate(group,pref1,pref1_se,out['metrics']['fresh_readout']['readout_separated'],out['complete'],plan['shots'])
        estimates.append(dict(**coords,**estimate))
    out['metrics'].update(timing_response=response,timing_overlap=estimates)
    if not any(r['identifiable'] for r in estimates):out['status'] = 'needs_review'
    out['caveats'].append('Timing overlap can be distorted by slow local drift, coherent exchange/revival and scan-window truncation; a diagnostic center is not an electronics delay calibration.')


def summarize(plan, records, directory=None):
    experiment = plan['experiment']
    if experiment not in EXPERIMENTS:raise ValueError('unknown prerequisite experiment')
    if len(records)>len(plan['points']):raise ValueError('more records than planned points')
    shots=plan['shots']
    if type(shots) is not int or shots < 128:raise ValueError('at least 128 aligned shots required')
    target=plan['scan'].get('target')
    if target not in plan['qubits']:raise ValueError('unknown prerequisite target')
    out=dict(experiment=experiment,qubits=plan['qubits'],rows=[],metrics={},gate_verified=False,
        gate_fidelity_measured=False,leakage_measured=False,complete=len(records)==len(plan['points']),
        completed_points=len(records),expected_points=len(plan['points']),status='characterized',
        protocol='cz-prerequisites-v1',caveats=[
            'Same-acquisition nominal references include preparation and readout error; no SPAM correction is applied.',
            'Displayed uncertainties cover shot sampling within tasks, excluding shared reference-fit uncertainty and between-task drift.'])
    fresh_plan=dict(plan,points=plan['points'][:4])
    fresh=fresh_binary_readout(fresh_plan,records[:4],directory)
    fresh['source']='First four current '+experiment+' raw reference files; nominal 00/01/10/11, last IQ window.'
    out['metrics'].update(fresh_readout=fresh,diagnostic_thresholds=dict(THRESHOLDS))
    classifier=fresh.get('per_qubit',{}).get(target,{}).get('classifier')
    pref=[]
    for index,(point,record) in enumerate(zip(plan['points'],records)):
        if type(record.get('index',index)) is not int or record.get('index',index)!=index:
            raise ValueError('out-of-order observation records')
        row=dict(point['coordinates'],record_index=index)
        if row.get('role')=='signal' and row.get('target')!=target:raise ValueError('signal target differs from scan')
        try:
            raw=_raw(plan,record,directory);iq=raw[target]
            row.update(shots=shots,iq_mean=iq.mean(axis=0).tolist(),
                iq_mean_covariance=(np.cov(iq,rowvar=False,ddof=1)/shots).tolist())
            if classifier:
                bits=iq@np.array(classifier['axis'])>classifier['threshold'];p=float(bits.mean())
                row.update(nominal_p1=p,nominal_p1_se=math.sqrt(p*(1-p)/shots),
                    nominal_p1_ci95=list(binomial_interval95(p,shots)),classifier_source='same_batch_reference_first_half')
                if row.get('role')=='reference' and row.get('prepared_bits','')[plan['qubits'].index(target)]=='1':pref.append((p,row['nominal_p1_se']))
        except (OSError,ValueError,KeyError,TypeError):
            row['analysis_error']='Saved raw IQ failed checksum, location, finite-value or aligned-shape validation'
            out['complete']=False
        out['rows'].append(row)
    signals=[r for r in out['rows'] if r.get('role')=='signal']
    if experiment=='pair.f12_spectroscopy':_spectroscopy(out,signals)
    elif experiment=='pair.coupler_exchange':_exchange(out,plan,signals)
    else:
        pref1=float(np.mean([p for p,se in pref])) if pref else None
        pref1_se=math.sqrt(sum(se*se for p,se in pref))/len(pref) if pref else 0.
        out['metrics']['reference_nominal_p1']=dict(target=target,value=pref1,se=pref1_se if pref else None)
        _timing(out,plan,signals,pref1,pref1_se)
    if not out['complete']:out['status']='incomplete'
    if not signals and out['complete']:out['status']='needs_review'
    return out
