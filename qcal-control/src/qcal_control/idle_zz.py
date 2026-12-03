"""Conditioned fixed-anchor Ramsey diagnostic; no gate acceptance or bias update."""
import math
import numpy as np
from .analysis import fit_phase,conditional_phase


def fit_wrapped_phase_slope(delays, phases, phase_se):
    """Fit the shortest-arc initial branch, then test off-grid/longer delays."""
    x=np.asarray(delays,float);raw=np.asarray(phases,float);se=np.asarray(phase_se,float)
    if (len(x)<10 or x[:9].tolist()!=[float(i*8) for i in range(9)] or 73. not in x
            or len(raw)!=len(x) or len(se)!=len(x) or not np.isfinite(raw).all()
            or not np.isfinite(se).all() or np.any(se<=0) or np.any(np.diff(x)<=0)):
        raise ValueError('ordered initial 8ns grid, 73ns cross-check, finite phases and positive SE required')
    unwrapped=list(np.unwrap(raw[:9]))
    for index in range(9,len(x)):
        design=np.column_stack([np.ones(index),x[:index]])
        coef=np.linalg.lstsq(design/se[:index,None],np.asarray(unwrapped)/se[:index],rcond=None)[0]
        prediction=coef[0]+coef[1]*x[index]
        unwrapped.append(float(raw[index]+2*math.pi*round((prediction-raw[index])/(2*math.pi))))
    design=np.column_stack([np.ones(len(x)),x]);weight=np.diag(1/se**2)
    cov=np.linalg.inv(design.T@weight@design);coef=cov@design.T@weight@np.array(unwrapped)
    chi=float(np.sum(((np.array(unwrapped)-design@coef)/se)**2)/(len(x)-2));cov*=max(1.,chi)
    return dict(reduced_chi_squared=chi,phase_slope_rad_per_ns=float(coef[1]),
                slope_se_rad_per_ns=float(np.sqrt(cov[1,1])),unwrapped_phase_rad=unwrapped,
                phase_offset_rad=float(coef[0]),branch_consistent=chi<=5.)


def summarize(plan,analysis):
    scan=plan['scan']
    if (plan['experiment']!='pair.coherence' or scan['protocols']!=['ramsey']
            or scan['control_states']!=[0,1]):
        raise ValueError('conditioned Ramsey with both control preparations required')
    out=dict(status='needs_review',gate_verified=False,gate_fidelity_measured=False,
        target=scan['target'],conditional_phases=[],effective_rate_hz=None,rate_se_hz=None,
        scope='Conditioned Ramsey phase slope under the saved control/readout context; not a complete Hamiltonian or gate certificate',
        caveats=['Phase-slope branch starts on the shortest arc of the initial 8 ns grid; the 73 ns check tests that branch.',
                 'Shared classifier/preparation uncertainty, drift and alternative higher-frequency aliases are not included in the sampling SE.',
                 'No persistent bias or Registry parameter is updated by this analysis.'])
    if not analysis.get('complete') or not analysis.get('population_interpretable'):return out
    delays=sorted(scan['delays_ns'])
    if len(delays)<10 or delays[:9]!=[float(i*8) for i in range(9)] or 73. not in delays:
        raise ValueError('initial 0..64 ns 8ns grid plus an off-grid 73ns check required')
    for delay in delays:
        fits=[]
        for control in (0,1):
            rows=[r for r in analysis['rows'] if r.get('protocol')=='ramsey'
                  and r['delay_ns']==delay and r['control_state']==control]
            if len(rows)!=len(scan['phases_rad']):raise ValueError('incomplete phase/control axis')
            fits.append(fit_phase([r['analysis_phase_rad'] for r in rows],[r['nominal_p1'] for r in rows],plan['shots']))
        phase=conditional_phase(*fits)
        out['conditional_phases'].append(dict(delay_ns=delay,**phase,branch_fits=fits))
    if any(not p['identifiable'] for p in out['conditional_phases']):return out
    fit=fit_wrapped_phase_slope(delays,[p['conditional_phase_rad'] for p in out['conditional_phases']],
                               [p['phase_se_rad'] for p in out['conditional_phases']])
    out.update(fit)
    if fit['branch_consistent']:
        out.update(status='phase_slope_characterized',effective_rate_hz=fit['phase_slope_rad_per_ns']/(2*math.pi)*1e9,
            rate_se_hz=fit['slope_se_rad_per_ns']/(2*math.pi)*1e9)
    return out
