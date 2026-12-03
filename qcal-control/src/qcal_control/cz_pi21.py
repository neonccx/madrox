"""Bounded 1->2 amplitude and return diagnostics; candidates never apply themselves.

A signed PCA projection retains full 2-D IQ difference-in-differences. The fit
is a receiver-response sin^2 model, not calibrated state population. Frequency,
pulse length, shape and physical operating context must accompany any candidate.
"""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from . import cz_prerequisite_plans as probes
from .cz_prerequisite_analysis import _raw, _controls, _norm
from .cz_prerequisite_plotting import _acquisition_origin
from .cz_readout import fresh_binary_readout
from .gates import bounded, finite, lower_operations, SLOT_GUARD_NS
from .storage import write_json, read_json

EXPERIMENTS=('pair.pi21_rabi','pair.pi21_verify')
SCAN_KEYS={EXPERIMENTS[0]:frozenset(('target','frequency_hz','z_amplitude','amplitudes',
    'probe_length_ns','window_ns','edge_ns','guard_ns','limits')),
    EXPERIMENTS[1]:frozenset(('target','repetitions','limits'))}
REVISION=probes.REVISION
THRESHOLDS=dict(minimum_points=9,minimum_snr=5.,minimum_fit_r2=.90,maximum_reduced_chi2=5.,
    minimum_halfcycle_intervals=3.,minimum_side_points=3,alias_delta_chi2=9.,minimum_pca_variance=.90)
VERIFY_THRESHOLDS=dict(minimum_separation_snr=5.,maximum_normalized_distance_upper95=.15,
    confidence_radius_multiplier=math.sqrt(-2*math.log(.025)))


def build(experiment,qubits,scan,devices,shots=256,cz=None):
    if experiment not in EXPERIMENTS:raise ValueError('unknown Pi21 experiment')
    if cz is not None:raise ValueError('Pi21 probe cannot contain CZ')
    if experiment==EXPERIMENTS[1]:return _build_verify(qubits,scan,devices,shots)
    if not isinstance(scan,dict) or set(scan)!=SCAN_KEYS[experiment]:raise ValueError('Pi21 scan fields differ from schema')
    values=scan['amplitudes']
    if not isinstance(values,(list,tuple)) or not values or 4+4*len(values)>512:
        raise ValueError('Pi21 amplitudes require nonempty axis within 512-point budget')
    if not isinstance(scan['limits'],dict):raise ValueError('explicit Pi21 limits required')
    amplitudes=[bounded(v,scan['limits'].get('probe_amplitude'),'Pi21 amplitude') for v in values]
    if len(set(amplitudes))!=len(amplitudes):raise ValueError('duplicate Pi21 amplitude')
    points=[];base=None
    for amplitude in amplitudes:
        local=dict(target=scan['target'],frequencies_hz=[scan['frequency_hz']],z_amplitudes=[scan['z_amplitude']],
            probe_amplitude=amplitude,probe_length_ns=scan['probe_length_ns'],window_ns=scan['window_ns'],
            edge_ns=scan['edge_ns'],guard_ns=scan['guard_ns'],limits=scan['limits'])
        candidate=probes.build('pair.f12_spectroscopy',qubits,local,devices,shots)
        if base is None:
            base=candidate;points=deepcopy(candidate['points'][:4])
        for point in candidate['points'][4:]:
            point=deepcopy(point);point['index']=len(points);point['coordinates']['amplitude']=amplitude;points.append(point)
    out=dict(base,experiment=experiment,scan=deepcopy(scan),points=points,expected_points=len(points),
        total_shots=len(points)*shots,protocol='cz-pi21-rabi-v1',gate_verified=False,
        pi21_probe_shape=dict(gate='PiGate21',length_ns=float(scan['probe_length_ns']),alpha=0.,zpa=0.))
    return out


def _frequency_search(a,y,se):
    """Profile the linear offset/contrast over every resolvable frequency basin."""
    from scipy.optimize import minimize_scalar
    from scipy.signal import find_peaks
    scale=max(float(np.max(np.abs(a))),float(np.ptp(a)),1e-12);x=a/scale
    maximum_step=float(np.max(np.diff(a)))
    low=.05*math.pi;high=math.pi*scale/(2*maximum_step)*.999
    if high<=low:return None,[]
    weight=1/se
    def evaluate(omega):
        wave=np.sin(omega*x)**2
        design=np.column_stack((np.ones(len(x)),wave))
        coefficients=np.linalg.lstsq(design*weight[:,None],y*weight,rcond=None)[0]
        if coefficients[1]<0:coefficients=np.array([np.average(y,weights=weight*weight),0.])
        residual=y-design@coefficients
        return float(np.sum((residual*weight)**2)),coefficients,residual
    grid=np.linspace(low,high,max(256,32*len(a)))
    chi=np.array([evaluate(v)[0] for v in grid]);minima=list(find_peaks(-chi)[0])
    minima+=list({int(np.argmin(chi)),0,len(grid)-1})
    fits=[]
    for index in minima:
        lo=grid[max(0,index-1)];hi=grid[min(len(grid)-1,index+1)]
        if hi<=lo:continue
        optimum=minimize_scalar(lambda v:evaluate(v)[0],bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
        omega=float(optimum.x);value,coefficients,residual=evaluate(omega)
        if any(abs(omega-f['omega'])<1e-4 for f in fits):continue
        fits.append(dict(omega=omega,chi2=value,offset=float(coefficients[0]),contrast=float(coefficients[1]),
            pi21_amplitude=math.pi*scale/(2*omega),residuals=residual.tolist()))
    fits.sort(key=lambda f:f['chi2'])
    if not fits:return None,[]
    best=dict(fits[0]);omega=best['omega'];contrast=best['contrast']
    jac=np.column_stack((np.ones(len(x)),np.sin(omega*x)**2,contrast*x*np.sin(2*omega*x)))/se[:,None]
    dof=max(1,len(a)-3);reduced=best['chi2']/dof
    covariance=np.linalg.pinv(jac.T@jac)*max(1.,reduced)
    rank=int(np.linalg.matrix_rank(jac));omega_se=math.sqrt(max(0.,float(covariance[2,2])))
    pi_se=best['pi21_amplitude']/omega*omega_se
    variance=float(np.sum((y-y.mean())**2));rss=float(np.sum(np.array(best['residuals'])**2))
    best.update(pi21_amplitude_se=pi_se,contrast_se=math.sqrt(max(0.,float(covariance[1,1]))),
        fit_r2=1-rss/variance if variance>1e-20 else 0.,reduced_chi2=reduced,fit_rank=rank,
        scale=scale,frequency_covariance=covariance.tolist(),maximum_step=maximum_step,
        omega_upper_bound=high,omega_lower_bound=low)
    candidates=[dict(omega=r['omega'],pi21_amplitude=r['pi21_amplitude'],chi2=r['chi2'],delta_chi2=r['chi2']-best['chi2']) for r in fits]
    return best,candidates


def _fit(response,plan,fresh,complete):
    from scipy.signal import find_peaks
    rows=sorted([r for r in response if r['complete_controls']],key=lambda r:r['amplitude'])
    flags=dict(complete_controls=len(rows)==len(response),complete_acquisition=complete,
        fresh_references=bool(fresh.get('readout_separated')),sufficient_points=len(rows)>=THRESHOLDS['minimum_points'],
        zero_amplitude_anchor=False,snr=False,one_dimensional_response=False,internal_turning=False,
        amplitude_resolved=False,fit_r2=False,residuals_compatible=False,fit_uncertainty=False,alias_resolved_in_band=False)
    result=dict(identifiable=False,pi21_amplitude=None,pi21_amplitude_se=None,
        frequency_hz=plan['scan']['frequency_hz'],length_ns=plan['scan']['probe_length_ns'],
        z_amplitude=plan['scan']['z_amplitude'],pulse_shape=dict(alpha=0.,zpa=0.,gate='PiGate21'),
        flags=flags,pca_axis=None,sign_rule='Axis sign points toward the largest observed 2-D DID excursion; no state assignment implied',
        fit_r2=None,reduced_chi2=None,residuals=[],alias_candidates=[],fit=None,
        alias_search_scope=dict(above_nyquist_excluded=False,
            scope='Multistart/profile search over amplitude-grid Nyquist baseband only; higher-frequency aliases remain unexcluded',
            validation='Confirm on fresh interleaved amplitudes or a nonuniform grid before accepting a gate'),
        applied=False,calibration_verified=False)
    if len(rows)<3:return result
    a=np.array([r['amplitude'] for r in rows],float);vectors=np.array([r['did_iq_mean'] for r in rows])
    covariances=np.array([r['did_iq_covariance'] for r in rows])
    if not np.isfinite(a).all() or len(np.unique(a))!=len(a):return result
    flags['zero_amplitude_anchor']=bool(np.any(np.abs(a)<=1e-12))
    centered=vectors-vectors.mean(0);values,axes=np.linalg.eigh(centered.T@centered/max(1,len(rows)-1))
    axis=axes[:,-1];largest=int(np.argmax(np.linalg.norm(vectors,axis=1)))
    if float(axis@vectors[largest])<0:axis=-axis
    y=vectors@axis;se=np.sqrt(np.maximum(np.einsum('i,nij,j->n',axis,covariances,axis),1e-24))
    explained=float(max(values[-1],0)/max(float(values.sum()),1e-24))
    flags['one_dimensional_response']=explained>=THRESHOLDS['minimum_pca_variance']
    result.update(pca_axis=axis.tolist(),pca_explained_variance=explained)
    for row,value,error in zip(rows,y,se):row.update(projected_response=float(value),projected_se=float(error))
    fit,aliases=_frequency_search(a,y,se)
    if fit is None:return result
    result.update(fit=fit,fit_r2=fit['fit_r2'],reduced_chi2=fit['reduced_chi2'],residuals=fit['residuals'],alias_candidates=aliases)
    result['alias_search_scope'].update(omega_upper_bound=fit['omega_upper_bound'],amplitude_scale=fit['scale'],
        maximum_amplitude_gap=fit['maximum_step'],search_minima=len(aliases))
    pi=fit['pi21_amplitude'];pi_se=fit['pi21_amplitude_se'];noise=float(np.median(se))
    flags['snr']=bool(fit['contrast']/max(fit['contrast_se'],noise,1e-12)>=THRESHOLDS['minimum_snr'])
    flags['fit_r2']=fit['fit_r2']>=THRESHOLDS['minimum_fit_r2']
    flags['residuals_compatible']=fit['reduced_chi2']<=THRESHOLDS['maximum_reduced_chi2']
    flags['fit_uncertainty']=bool(fit['fit_rank']==3 and 0<pi_se<.2*pi)
    flags['amplitude_resolved']=bool(pi/fit['maximum_step']>=THRESHOLDS['minimum_halfcycle_intervals'])
    peaks,_=find_peaks(y,prominence=max(4*noise,.15*float(np.ptp(y))))
    positive=[i for i in peaks if a[i]>0]
    if positive:
        peak=positive[0];before=np.flatnonzero((a>=0)&(a<a[peak]));after=np.flatnonzero(a>a[peak])
        flags['internal_turning']=bool(a[0]<pi<a[-1] and abs(a[peak]-pi)<=1.5*fit['maximum_step'] and
            len(before)>=THRESHOLDS['minimum_side_points'] and len(after)>=THRESHOLDS['minimum_side_points'] and
            float(y[peak]-min(y[after]))>=THRESHOLDS['minimum_snr']*math.hypot(se[peak],noise))
    alternatives=[r for r in aliases[1:] if abs(r['omega']-fit['omega'])>.05*fit['omega'] and r['delta_chi2']<=THRESHOLDS['alias_delta_chi2']]
    flags['alias_resolved_in_band']=not alternatives
    result['identifiable']=all(flags.values())
    if result['identifiable']:result.update(pi21_amplitude=pi,pi21_amplitude_se=pi_se)
    return result


def summarize(plan,records,directory=None):
    if plan['experiment'] not in EXPERIMENTS:raise ValueError('unknown Pi21 experiment')
    if plan['experiment']==EXPERIMENTS[1]:return _summarize_verify(plan,records,directory)
    if len(records)>len(plan['points']):raise ValueError('more records than planned')
    target=plan['scan']['target']
    if target not in plan['qubits']:raise ValueError('unknown Pi21 target')
    out=dict(experiment=plan['experiment'],qubits=plan['qubits'],rows=[],metrics={},
        completed_points=len(records),expected_points=len(plan['points']),complete=len(records)==len(plan['points']),
        status='needs_review',gate_verified=False,leakage_measured=False,gate_fidelity_measured=False,
        caveats=['Signed IQ response is not population or gate fidelity; nominal references and preparation include SPAM.',
            'Fit SE is conditional on the estimated PCA axis and within-task sampling; between-task drift and axis uncertainty are excluded.',
            'A pi-amplitude candidate needs independent state-preparation validation and the same frequency, length, shape and physical context.'])
    fresh=fresh_binary_readout(dict(plan,points=plan['points'][:4]),records[:4],directory)
    fresh['source']='First four current Pi21 Rabi nominal binary references; first-half training / second-half evaluation'
    groups={}
    for index,(point,record) in enumerate(zip(plan['points'],records)):
        if type(record.get('index',index)) is not int or record.get('index',index)!=index:raise ValueError('out-of-order Pi21 record')
        row=dict(point['coordinates'],record_index=index)
        if row.get('role')=='signal' and row.get('target')!=target:raise ValueError('Pi21 signal target differs')
        try:
            iq=_raw(plan,record,directory)[target]
            row.update(shots=len(iq),iq_mean=iq.mean(0).tolist(),iq_mean_covariance=(np.cov(iq,rowvar=False)/len(iq)).tolist())
        except (OSError,ValueError,KeyError,TypeError):
            row['analysis_error']='Saved raw IQ failed checksum/location/aligned finite shape validation';out['complete']=False
        out['rows'].append(row)
        if row.get('role')=='signal':groups.setdefault(row.get('amplitude'),[]).append(row)
    response=[]
    for amplitude,group in groups.items():
        controls,valid=_controls(group,('prepared_state','probe_enabled'),{(1,True),(1,False),(0,True),(0,False)})
        row=dict(amplitude=amplitude,complete_controls=valid,preparation_response={})
        if valid:
            differences={};covariances={}
            for state in (0,1):
                on,off=controls[(state,True)],controls[(state,False)]
                vector=np.array(on['iq_mean'])-off['iq_mean'];cov=np.array(on['iq_mean_covariance'])+off['iq_mean_covariance']
                differences[state]=vector;covariances[state]=cov;value,se,snr=_norm(vector,cov)
                row['preparation_response'][str(state)]=dict(iq_difference=vector.tolist(),displacement=value,displacement_se=se,snr=snr)
            vector=differences[1]-differences[0];cov=covariances[1]+covariances[0]
            row.update(did_iq_mean=vector.tolist(),did_iq_covariance=cov.tolist(),did_iq_se=np.sqrt(np.diag(cov)).tolist())
        response.append(row)
    fit=_fit(response,plan,fresh,out['complete'])
    out['metrics'].update(fresh_readout=fresh,pi21_response=response,pi21_rabi=fit,diagnostic_thresholds=dict(THRESHOLDS))
    out['status']='characterized' if fit['identifiable'] else 'needs_review'
    if not out['complete']:out['status']='incomplete'
    return out


def render(plan,records,destination,directory=None):
    if plan['experiment']==EXPERIMENTS[1]:return _render_verify(plan,records,destination,directory)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=summarize(plan,records,directory);fit=report['metrics']['pi21_rabi']
    rows=sorted([r for r in report['metrics']['pi21_response'] if 'projected_response' in r],key=lambda r:r['amplitude'])
    if not rows:return dict(rendered=False,reason='No complete matched raw-IQ amplitude controls')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    origin=_acquisition_origin(plan,records,directory)
    style={'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42}
    with plt.rc_context(style):
        fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
        try:
            a=np.array([r['amplitude'] for r in rows]);y=np.array([r['projected_response'] for r in rows]);se=np.array([r['projected_se'] for r in rows])
            axes[0].errorbar(a,y,yerr=se,fmt='o',ms=4,lw=.9,capsize=2,color='#3973a6',label='Signed PCA: IQ DID')
            model=fit.get('fit')
            if model:
                grid=np.linspace(min(a),max(a),400)
                curve=model['offset']+model['contrast']*np.sin(model['omega']*grid/model['scale'])**2
                axes[0].plot(grid,curve,color='#31887d',lw=1.3,ls='-' if fit['identifiable'] else '--',label='sin² fit'+(' (diagnostic only)' if not fit['identifiable'] else ''))
            if fit['identifiable']:
                axes[0].axvline(fit['pi21_amplitude'],color='#31887d',lw=1,ls='--',label=f'Pi candidate {fit["pi21_amplitude"]:.4g} ± {fit["pi21_amplitude_se"]:.2g}')
            axes[0].set(title=f'{plan["scan"]["target"]}: 1→2 Rabi response',xlabel='Probe amplitude (platform units)',ylabel='Signed IQ difference-in-differences (receiver units)')
            axes[0].legend(fontsize=8)
            for state,color in [('1','#3973a6'),('0','#c59242')]:
                axes[1].errorbar(a,[r['preparation_response'][state]['displacement'] for r in rows],
                    yerr=[r['preparation_response'][state]['displacement_se'] for r in rows],fmt='o',ms=4,lw=.9,capsize=2,color=color,label=f'Prep |{state}>: probe on - off')
            axes[1].set(title='Preparation-matched raw-IQ controls',xlabel='Probe amplitude (platform units)',ylabel='2-D IQ on/off displacement (receiver units)');axes[1].legend(fontsize=8)
            prefix={'synthetic':'SYNTHETIC TEST DATA | ','real':'MEASURED DATA | '}.get(origin,'PROVENANCE UNVERIFIED | ')
            fig.suptitle(prefix+plan['experiment']+f' | {plan["scan"]["frequency_hz"]/1e9:.6f} GHz, {plan["scan"]["probe_length_ns"]:g} ns',fontsize=12,fontweight='bold')
            failed=[k for k,v in fit['flags'].items() if not v]
            footer=f'{len(records)}/{len(plan["points"])} saved points | '+('Candidate requires fresh validation' if fit['identifiable'] else 'No candidate: '+', '.join(failed))
            fig.supxlabel(footer+'\nIQ response is not population or gate fidelity; no parameters applied. Higher-than-Nyquist aliases remain unexcluded.',fontsize=8,color='#627583')
            fig.canvas.draw();paths={}
            with tempfile.TemporaryDirectory(prefix='.pi21-figure-',dir=destination.parent) as temporary:
                for suffix in ('.png','.svg','.pdf'):
                    temp=Path(temporary)/('figure'+suffix);path=destination.with_suffix(suffix)
                    fig.savefig(temp,dpi=300);os.replace(temp,path);paths[suffix[1:]]=str(path)
            panels=[dict(kind='pi21_rabi',xlabel='Probe amplitude (platform units)',sample_count=len(rows),error_bars='1 SE from projected sum of four independent raw-IQ mean covariances',
                identifiable=fit['identifiable'],pi21_amplitude=fit['pi21_amplitude']),
                dict(kind='pi21_controls',xlabel='Probe amplitude (platform units)',sample_count=2*len(rows),error_bars='1 SE of preparation-specific 2-D on/off displacement',controls=['prep1 on/off','prep0 on/off'])]
            write_json(destination.with_suffix('.figure.json'),dict(schema_version=1,experiment=plan['experiment'],data_origin=origin,
                recorded_points=len(records),planned_points=len(plan['points']),complete=report['complete'],status=report['status'],gate_verified=False,
                panels=panels,flags=fit['flags'],pi21_amplitude=fit['pi21_amplitude'],frequency_hz=fit['frequency_hz'],length_ns=fit['length_ns'],
                alias_search_scope=fit['alias_search_scope'],missing_data='No missing matched controls imputed',
                layout=[dict(panel=i,bounds_inches=[float(v) for v in ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).bounds]) for i,ax in enumerate(axes)]))
            return dict(rendered=True,**paths,panels=panels)
        finally:plt.close(fig)


def _verify_limits(limits):
    if not isinstance(limits,dict) or set(limits)!=probes.LIMIT_KEYS:
        raise ValueError('explicit prerequisite profile limits required')
    for key in probes.LIMIT_KEYS-{'time_grid_ns'}:
        bounds=limits[key]
        if not isinstance(bounds,(list,tuple)) or len(bounds)!=2:raise ValueError('invalid limits: '+key)
        bounded(bounds[0],bounds,key)
    if finite(limits['time_grid_ns'],'time grid')<=0:raise ValueError('positive time grid required')


def _native_verify_parameters(target,device,limits):
    _verify_limits(limits)
    try:
        gate=device['PiGate21']
        frequency=bounded(finite(device['f21'],'native f21 GHz')*1e9,limits['frequency_hz'],'frequency_hz')
        amp=bounded(gate['amp'],limits['probe_amplitude'],'PiGate21 amplitude')
        length=probes._value(gate['length'],'probe_length_ns',limits,True)
        alpha=finite(gate['alpha'],'PiGate21 alpha');zpa=finite(gate['zpa'],'PiGate21 zpa')
    except KeyError as exc:raise ValueError('complete snapshot PiGate21 and f21 required') from exc
    if frequency<=0 or length<=0 or alpha!=0. or zpa!=0.:
        raise ValueError('Pi21 verification requires positive frequency/length and Rabi-matched alpha=zpa=0')
    return dict(target=target,frequency_hz=frequency,amplitude=amp,length_ns=length,alpha=alpha,zpa=zpa,
        native_gate='PiGate21',transition='12',support_ns=3*length,
        slot_guard_ns=lower_operations([],{target:device})['slot_guard_ns'])


def _build_verify(qubits,scan,devices,shots):
    qs=tuple(qubits)
    if len(qs)!=2 or len(set(qs))!=2 or not set(qs)<=devices.keys():raise ValueError('two distinct known endpoints required')
    if type(shots) is not int or not 256<=shots<=1000:raise ValueError('shots must be in [256,1000]')
    if not isinstance(scan,dict) or set(scan)!=SCAN_KEYS[EXPERIMENTS[1]]:raise ValueError('Pi21 verification scan fields differ from schema')
    target=scan['target'];reps=scan['repetitions']
    if target not in qs:raise ValueError('verification target must be an endpoint')
    if not isinstance(reps,(list,tuple)) or not 3<=len(reps)<=5 or any(type(n) is not int or not 0<=n<=4 for n in reps) or len(set(reps))!=len(reps) or not {0,1,2}<=set(reps):
        raise ValueError('explicit unique integer repetitions in 0..4 must include 0,1,2')
    actual=_native_verify_parameters(target,devices[target],scan['limits']);points=[]
    max_reps=max(reps)
    for q in qs:
        if finite(devices[q]['PiGate']['length'],'Pi01 length')<=0:raise ValueError('positive native Pi01 length required')
    def operations(bits,n):
        ops=[dict(op='xy',qubit=q,gate='PiGate',phase_rad=0.) if bit=='1' else
             dict(op='wait',duration_ns=3*float(devices[q]['PiGate']['length'])) for q,bit in zip(qs,bits)]
        ops.extend(dict(op='xy',qubit=target,gate='PiGate21',phase_rad=0.) if j<n else
                   dict(op='wait',duration_ns=actual['support_ns']) for j in range(max_reps))
        return ops
    def add(bits,n,**coordinates):
        ops=operations(bits,n);duration=lower_operations(ops,{q:devices[q] for q in qs})['duration_ns']
        if duration>80000:raise ValueError('verification exceeds sequence budget')
        points.append(dict(index=len(points),coordinates=coordinates,operations=ops))
    for bits in ('00','01','10','11'):add(bits,0,role='reference',prepared_bits=bits)
    for state in (0,1):
        bits=''.join(str(state) if q==target else '0' for q in qs)
        for n in reps:add(bits,n,role='signal',target=target,prepared_state=state,prepared_bits=bits,repetitions=n)
    return dict(schema_version=1,experiment=EXPERIMENTS[1],qubits=list(qs),scan=deepcopy(scan),shots=shots,
        cz=None,coupler=None,points=points,expected_points=len(points),total_shots=len(points)*shots,
        units=dict(time='ns',amplitude='platform amplitude',frequency='Hz'),compiler_revision=REVISION,
        protocol='cz-pi21-verify-v1',gate_verified=False,pi21_actual_parameters=actual,
        timing_contract='All references and signals have identical native-support slots; absent Pi01/Pi21 pulses use full 3L waits and the same slot guards.')


def _verify_distance(first,second,denominator_lower=None):
    vector=np.asarray(first['iq_mean'])-second['iq_mean']
    covariance=np.asarray(first['iq_mean_covariance'])+second['iq_mean_covariance']
    distance,se,snr=_norm(vector,covariance)
    radius=VERIFY_THRESHOLDS['confidence_radius_multiplier']*math.sqrt(max(0.,float(np.linalg.eigvalsh(covariance).max())))
    result=dict(iq_difference=vector.tolist(),iq_difference_covariance=covariance.tolist(),distance=distance,
        distance_se=se,snr=snr,distance_lower95=max(0.,distance-radius),distance_upper95=distance+radius,
        confidence_scope='Each 2-D Gaussian mean-difference region has 97.5% coverage using the largest covariance eigenvalue; numerator upper and denominator lower bounds jointly cover at least 95% by Bonferroni. Within-task sampling only; not simultaneous over all controls.')
    if denominator_lower is not None:
        result['normalized_distance_upper95']=(distance+radius)/denominator_lower if denominator_lower>0 else None
    return result


def _summarize_verify(plan,records,directory):
    if len(records)>len(plan['points']):raise ValueError('more verification records than planned')
    actual=plan.get('pi21_actual_parameters')
    if not isinstance(actual,dict):raise ValueError('actual snapshot Pi21 parameters required')
    target=plan['scan']['target'];limits=plan['scan']['limits']
    check=_native_verify_parameters(target,dict(f21=actual['frequency_hz']/1e9,PiGate21=dict(
        amp=actual['amplitude'],length=actual['length_ns'],alpha=actual['alpha'],zpa=actual['zpa'])),limits)
    if check!=actual:raise ValueError('actual Pi21 parameters differ from recorded native contract')
    if directory is not None and (Path(directory)/'snapshot.json').is_file():
        snapshot=read_json(Path(directory)/'snapshot.json')
        if _native_verify_parameters(target,snapshot['devices'][target],limits)!=actual:
            raise ValueError('actual Pi21 parameters differ from source snapshot')
    out=dict(experiment=plan['experiment'],qubits=plan['qubits'],rows=[],metrics={},
        completed_points=len(records),expected_points=len(plan['points']),complete=len(records)==len(plan['points']),
        status='needs_review',gate_verified=False,leakage_measured=False,gate_fidelity_measured=False,
        caveats=['Raw IQ separation and return are nominal preparation diagnostics, not population or process fidelity.',
            'Fresh reference holdout and confidence regions cover within-task sampling; shared baseline uncertainty, drift and pulse-history effects require independent review.',
            'A distinct one-pulse IQ centroid is a candidate third-state response; state identity is not established by separation alone.'])
    fresh=fresh_binary_readout(dict(plan,points=plan['points'][:4]),records[:4],directory)
    for index,(point,record) in enumerate(zip(plan['points'],records)):
        if type(record.get('index',index)) is not int or record.get('index',index)!=index:raise ValueError('out-of-order Pi21 verification record')
        row=dict(point['coordinates'],record_index=index,raw_sha256=record.get('sha256'))
        if row.get('role')=='signal' and row.get('target')!=target:raise ValueError('verification target differs')
        try:
            iq=_raw(plan,record,directory)[target]
            row.update(shots=len(iq),iq_mean=iq.mean(0).tolist(),iq_mean_covariance=(np.cov(iq,rowvar=False)/len(iq)).tolist())
        except (OSError,ValueError,KeyError,TypeError):
            row['analysis_error']='Raw checksum/location/aligned finite IQ validation failed';out['complete']=False
        out['rows'].append(row)
    signal=[r for r in out['rows'] if r.get('role')=='signal'];reps=plan['scan']['repetitions']
    controls,valid=_controls(signal,('prepared_state','repetitions'),{(s,n) for s in (0,1) for n in reps})
    flags=dict(complete_acquisition=out['complete'],complete_controls=valid,fresh_references=bool(fresh.get('readout_separated')),
        baseline_separated=False,reference_baselines_consistent=False,zero_input_stable=False,
        one_pulse_distinct_from_zero=False,one_pulse_distinct_from_one=False,two_pulse_returns_one=False,
        optional_repetitions_consistent=False)
    result=dict(diagnostic_pass=False,flags=flags,actual_parameters=deepcopy(actual),baseline_separation=None,
        baseline_controls=[],zero_input_controls=[],one_pulse_separation={},return_controls=[],optional_controls=[],
        source_actual_run_controls=deepcopy(signal),thresholds=dict(VERIFY_THRESHOLDS),
        applied=False,calibration_verified=False,preparation_independently_verified=False)
    if valid:
        zero,one=controls[0,0],controls[1,0];baseline=_verify_distance(one,zero);denominator=baseline['distance_lower95']
        result['baseline_separation']=baseline
        flags['baseline_separated']=baseline['snr']>=VERIFY_THRESHOLDS['minimum_separation_snr'] and denominator>0
        references={r.get('prepared_bits'):r for r in out['rows'][:4] if not r.get('analysis_error')}
        one_bits=''.join('1' if q==target else '0' for q in plan['qubits'])
        for bits,base in [('00',zero),(one_bits,one)]:
            if bits in references:result['baseline_controls'].append(dict(prepared_bits=bits,**_verify_distance(base,references[bits],denominator)))
        acceptable=lambda r:r.get('normalized_distance_upper95') is not None and r['normalized_distance_upper95']<=VERIFY_THRESHOLDS['maximum_normalized_distance_upper95']
        flags['reference_baselines_consistent']=len(result['baseline_controls'])==2 and all(acceptable(r) for r in result['baseline_controls'])
        for n in reps:
            if n:result['zero_input_controls'].append(dict(repetitions=n,**_verify_distance(controls[0,n],zero,denominator)))
        flags['zero_input_stable']=bool(result['zero_input_controls']) and all(acceptable(r) for r in result['zero_input_controls'])
        first=controls[1,1]
        result['one_pulse_separation']=dict(from_zero=_verify_distance(first,zero),from_one=_verify_distance(first,one))
        for label,key in [('zero','one_pulse_distinct_from_zero'),('one','one_pulse_distinct_from_one')]:
            flags[key]=result['one_pulse_separation']['from_'+label]['snr']>=VERIFY_THRESHOLDS['minimum_separation_snr']
        for n in sorted(reps):
            if n>=2 and n%2==0:
                r=dict(repetitions=n,**_verify_distance(controls[1,n],one,denominator),separation_from_zero=_verify_distance(controls[1,n],zero))
                result['return_controls'].append(r)
            if n>2:result['optional_controls'].append(dict(repetitions=n,**_verify_distance(controls[1,n],first if n%2 else one,denominator)))
        returns=[r for r in result['return_controls'] if r['repetitions']==2]
        flags['two_pulse_returns_one']=len(returns)==1 and acceptable(returns[0]) and returns[0]['separation_from_zero']['snr']>=VERIFY_THRESHOLDS['minimum_separation_snr']
        flags['optional_repetitions_consistent']=all(acceptable(r) for r in result['optional_controls'])
    result['diagnostic_pass']=all(flags.values());out['metrics'].update(fresh_readout=fresh,pi21_verification=result)
    if result['diagnostic_pass']:out['status']='characterized'
    if not out['complete']:out['status']='incomplete'
    return out


def _render_verify(plan,records,destination,directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=_summarize_verify(plan,records,directory);verification=report['metrics']['pi21_verification']
    rows=[r for r in report['rows'] if r.get('role')=='signal' and 'iq_mean' in r]
    if not rows:return dict(rendered=False,reason='No saved finite raw verification controls')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);origin=_acquisition_origin(plan,records,directory)
    with plt.rc_context({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42}):
        fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained')
        try:
            for state,color in [(0,'#c59242'),(1,'#3973a6')]:
                group=sorted([r for r in rows if r['prepared_state']==state],key=lambda r:r['repetitions'])
                xy=np.array([r['iq_mean'] for r in group]);se=np.sqrt(np.array([np.diag(r['iq_mean_covariance']) for r in group]))
                axes[0].errorbar(xy[:,0],xy[:,1],xerr=se[:,0],yerr=se[:,1],fmt='o--',ms=4,lw=.8,capsize=2,color=color,label=f'Prep |{state}>')
                for r,v in zip(group,xy):axes[0].annotate(str(r['repetitions']),v,xytext=(7,7+10*r['repetitions']),
                    textcoords='offset points',fontsize=8,color=color,arrowprops=dict(arrowstyle='-',lw=.5,color=color))
            axes[0].set(title='Actual native Pi21: matched raw-IQ controls',xlabel='I (receiver units)',ylabel='Q (receiver units)');axes[0].margins(x=.08,y=.2);axes[0].legend()
            groups=[(verification['zero_input_controls'],'#c59242','Prep |0>: displacement'),
                    (verification['return_controls'],'#3973a6','Prep |1>: even-pulse return')]
            for group,color,label in groups:
                available=[r for r in group if r.get('normalized_distance_upper95') is not None]
                if available:
                    lower=verification['baseline_separation']['distance_lower95'];values=np.array([r['distance']/lower for r in available]);upper=np.array([r['normalized_distance_upper95'] for r in available])
                    axes[1].errorbar([r['repetitions'] for r in available],values,yerr=np.array([np.zeros(len(values)),upper-values]),fmt='o',capsize=3,color=color,label=label)
            axes[1].axhline(VERIFY_THRESHOLDS['maximum_normalized_distance_upper95'],ls='--',lw=.9,color='#9a5a5a',label='Diagnostic upper-95% limit')
            axes[1].set(title='Baseline-normalized stability and return',xlabel='Repetitions of native PiGate21',ylabel='Raw-IQ distance / baseline lower-95% separation');axes[1].legend(fontsize=8)
            axes[1].set_xticks(sorted(n for n in plan['scan']['repetitions'] if n>0))
            actual=verification['actual_parameters'];prefix={'synthetic':'SYNTHETIC TEST DATA | ','real':'MEASURED DATA | '}.get(origin,'PROVENANCE UNVERIFIED | ')
            fig.suptitle(prefix+f'{plan["scan"]["target"]} Pi21 verification | {actual["frequency_hz"]/1e9:.6f} GHz, {actual["length_ns"]:g} ns, amp {actual["amplitude"]:g}',fontsize=11,fontweight='bold')
            failed=[k for k,v in verification['flags'].items() if not v]
            fig.supxlabel(('Diagnostic checks pass; independent preparation review required' if not failed else 'Needs review: '+', '.join(failed))+
                '\nRaw IQ is not population or process fidelity. Error bars: within-task sampling; no parameters applied.',fontsize=8,color='#627583')
            fig.canvas.draw();paths={}
            with tempfile.TemporaryDirectory(prefix='.pi21-verify-',dir=destination.parent) as temporary:
                for suffix in ('.png','.svg','.pdf'):
                    temp=Path(temporary)/('figure'+suffix);path=destination.with_suffix(suffix);fig.savefig(temp,dpi=300);os.replace(temp,path);paths[suffix[1:]]=str(path)
            panels=[dict(kind='pi21_raw_iq',error_bars='1 SE of raw I and Q mean',sample_count=len(rows)),
                dict(kind='pi21_return',xlabel='Repetitions',error_bars='Conservative 2-D Gaussian regions, 97.5% each; normalized numerator/denominator bound has at least 95% joint coverage')]
            write_json(destination.with_suffix('.figure.json'),dict(schema_version=1,experiment=plan['experiment'],data_origin=origin,
                actual_parameters=actual,complete=report['complete'],status=report['status'],gate_verified=False,diagnostic_pass=verification['diagnostic_pass'],
                flags=verification['flags'],thresholds=verification['thresholds'],panels=panels))
            return dict(rendered=True,**paths,panels=panels)
        finally:plt.close(fig)
