"""Analog 01 Rabi diagnostic: raw receiver response, never a population/fidelity label."""
import math
import numpy as np
from .cz_pi21 import _frequency_search
from .coherence import _raw


def fit_trace(amplitudes,response,se):
    x=np.asarray(amplitudes,float);y=np.asarray(response,float);s=np.asarray(se,float)
    if (len(x)<9 or x.shape!=y.shape or y.shape!=s.shape or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.isfinite(s).all() or np.any(s<=0)
            or np.any(np.diff(x)<=0) or abs(x[0])>1e-12):
        raise ValueError('Finite ordered zero-anchored analog Rabi axis and positive errors required')
    out=dict(identifiable=False,candidate_amplitude=None,candidate_amplitude_se=None,
        population_calibrated=False,gate_fidelity_measured=False,parameters_applied=False,
        scope='Receiver projection sin-squared peak; independent candidate verification required')
    if np.ptp(y)<5*np.median(s):return out
    fit,aliases=_frequency_search(x,y,s)
    if fit is None:return out
    peak=fit['pi21_amplitude'];error=fit['pi21_amplitude_se']
    alternatives=[a for a in aliases[1:] if abs(a['omega']-fit['omega'])>.05*fit['omega'] and a['delta_chi2']<=9.]
    flags=dict(model_compatible=fit['fit_r2']>=.90 and fit['reduced_chi2']<=5.,
        internal_peak=sum(x<peak)>=3 and sum(x>peak)>=3,
        resolved_step=np.max(np.diff(x))<=peak/3.,
        finite_uncertainty=math.isfinite(error) and 0<error<=.10*peak,
        contrast=fit['contrast']>5*np.median(s),in_band_alias_resolved=not alternatives)
    out.update(flags=flags,fit_r2=fit['fit_r2'],reduced_chi_squared=fit['reduced_chi2'],
               empirical_peak_amplitude=peak,above_nyquist_aliases_excluded=False)
    if all(flags.values()):out.update(identifiable=True,candidate_amplitude=peak,candidate_amplitude_se=error)
    return out


def summarize(plan,records,directory):
    if plan['experiment']!='pair.pi01_rabi' or len(records)!=len(plan['points']):
        raise ValueError('Complete native Pi01 Rabi run required')
    q=plan['scan']['target'];refs=[];signals=[]
    for i,(point,record) in enumerate(zip(plan['points'],records)):
        values=_raw(plan,record,directory,i)[q]
        c=point['coordinates'];item=dict(c,mean=values.mean(axis=0),cov=np.cov(values,rowvar=False,ddof=1)/len(values))
        if c['role']=='reference':refs.append(item)
        elif c.get('repetitions',1)==1 and c.get('phase_cycle','same')=='same':signals.append(item)
    k=plan['qubits'].index(q)
    ground=np.mean([r['mean'] for r in refs if r['prepared_bits'][k]=='0'],axis=0)
    excited=np.mean([r['mean'] for r in refs if r['prepared_bits'][k]=='1'],axis=0)
    axis=excited-ground;norm=np.linalg.norm(axis)
    if norm<1e-9:raise ValueError('Reference projection direction undefined')
    axis/=norm;signals.sort(key=lambda r:r['amplitude'])
    x=[r['amplitude'] for r in signals];y=[float((r['mean']-ground)@axis) for r in signals]
    se=[math.sqrt(max(float(axis@r['cov']@axis),1e-12)) for r in signals]
    out=fit_trace(x,y,se)
    out.update(target=q,gate=plan['scan']['gate'],axis=axis.tolist(),amplitudes=x,
               receiver_response=y,receiver_response_se=se,
               caveats=['No binary classifier or P1 inferred.','Shared projection/preparation/drift uncertainty not included.',
                        'A guarded PiHalf pair is not independently certified as an ideal single half rotation.'])
    return out
