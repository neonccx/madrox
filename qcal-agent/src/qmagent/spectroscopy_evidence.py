"""Measured amplitude/phase evidence for spectral candidates, never target assignment."""
import copy
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks


def add_spectral_evidence(result,records,arrays):
    selected=[(r['coordinates']['frequency_hz'],np.asarray(a)[:,0,:]) for r,a in zip(records,arrays) if r['role']=='signal']
    if len(selected)<11:return result
    selected.sort(key=lambda row:row[0])
    f=np.array([v[0] for v in selected]);means=np.array([v[1].mean(axis=0) for v in selected])
    if not np.isfinite(f).all() or np.any(np.diff(f)<=0):return result
    from .spectrum_coverage import spectrum_coverage
    result['spectrum_coverage']=spectrum_coverage(f,[a[:,None,:] for _,a in selected])
    mag=np.linalg.norm(means,axis=1);phase=np.unwrap(np.arctan2(means[:,1],means[:,0]))
    noise=float(1.4826*np.median(abs(np.diff(phase,2)-np.median(np.diff(phase,2))))/np.sqrt(6))
    noise=max(noise,1e-9)
    window=min(21,len(phase)//2*2-1)
    baseline=median_filter(phase,size=window,mode='nearest');residual=phase-baseline
    phase_indices,props=find_peaks(abs(residual),height=5*noise,distance=2)
    raw=result.get('raw_response_analysis',{})
    candidates=copy.deepcopy(raw.get('candidates',[]))
    # Keep population candidates too; population fits remain a separate layer.
    for candidate in result.get('candidates',[]):
        frequency=candidate.get('drive_frequency_hz',candidate.get('frequency_hz'))
        if frequency is None:continue
        if not any(abs(frequency-v.get('frequency_hz',v.get('drive_frequency_hz'))) < .5*np.median(np.diff(f)) for v in candidates):
            candidates.append(copy.deepcopy(candidate))
    for index in phase_indices:
        if index<2 or index>=len(f)-2:continue
        data=selected[index][1];sem=np.linalg.norm(data.std(axis=0,ddof=1))/np.sqrt(len(data))
        if mag[index]<=5*max(sem,1e-9):continue
        if any(abs(f[index]-v.get('frequency_hz',v.get('drive_frequency_hz'))) <= np.median(np.diff(f)) for v in candidates):continue
        candidates.append(dict(candidate_id='phase_'+str(index).zfill(3),frequency_hz=float(f[index]),
            drive_frequency_hz=float(f[index]),kind='phase_feature',prominence_snr=0.,edge_hit=False,
            source='local phase excursion; candidate requires new IQ validation',target_assignment='unconfirmed'))
    for candidate in candidates:
        frequency=candidate.get('frequency_hz',candidate.get('drive_frequency_hz'))
        index=int(np.argmin(abs(f-frequency)))
        # Evaluate phase at the same frequency; do not borrow a neighboring mode.
        excursion=float(abs(residual[index]))
        data=selected[index][1];sem=float(np.linalg.norm(data.std(axis=0,ddof=1))/np.sqrt(len(data)))
        mean_iq_snr=float(mag[index]/max(sem,1e-9))
        phase_snr=excursion/noise if mean_iq_snr>=5 else 0.
        amp_snr=float(candidate.get('prominence_snr',0))
        joint=amp_snr>=5 and phase_snr>=5
        candidate['phase_evidence']=dict(phase_excursion_rad=excursion,background_noise_rad=noise,
            phase_snr=phase_snr,supported=phase_snr>=5,mean_iq_snr=mean_iq_snr,method='unwrapped phase minus local median background',
            scope='candidate evidence, not transition assignment or readout fidelity')
        candidate['joint_support']=joint
        candidate['trial_eligible']=bool(not candidate.get('edge_hit',False) and mean_iq_snr>=5 and (amp_snr>=5 or phase_snr>=5))
        candidate['evidence_score']=float(np.log1p(amp_snr)+.25*np.log1p(phase_snr))
        candidate['phase_role']='supporting evidence; weak phase is not an amplitude-candidate veto'
        candidate['drive_frequency_hz']=float(frequency)
    candidates.sort(key=lambda c:(c['trial_eligible'],not c.get('edge_hit',False),c['evidence_score']),reverse=True)
    for rank,candidate in enumerate(candidates,1):candidate['joint_rank']=rank
    result['candidates']=candidates
    if raw:raw['candidates']=copy.deepcopy(candidates)
    result['spectral_evidence_summary']=dict(method='amplitude and colocated phase; retain peaks, dips and phase-only candidates',
        phase_noise_rad=noise,candidate_count=len(candidates),joint_candidate_count=sum(v['joint_support'] for v in candidates),
        no_population_inferred_from_raw_amplitude=True,no_automatic_target_assignment=True,
        ranking_policy='amplitude strength plus a soft phase bonus; retain strong-amplitude weak-phase trials; new IQ decides usability')
    return result


def annotate_spectral_candidates(axes,candidates,frequency_ghz,magnitude,phase):
    """Use the same IDs and frequencies on magnitude and phase panels."""
    for candidate in candidates[:8]:
        frequency=candidate.get('drive_frequency_hz',candidate.get('frequency_hz'))
        if frequency is None:continue
        x=frequency/1e9;index=int(np.argmin(abs(np.asarray(frequency_ghz)-x)))
        kind=candidate.get('kind','population_candidate')
        color='tab:green' if candidate.get('joint_support') else ('tab:orange' if kind=='phase_feature' else 'tab:gray')
        name=candidate.get('candidate_id','candidate')
        label=f'{name} {kind}: {x:.6f} GHz'
        for ax,y in zip(axes,[magnitude,phase]):
            ax.axvline(x,color=color,alpha=.55,linestyle='--')
            ax.plot(x,y[index],marker='v' if kind=='dip' else ('^' if kind=='peak' else 'o'),color=color,markersize=5)
        axes[0].plot([],[],color=color,linestyle='--',label=label)
    if candidates:axes[0].legend(fontsize=7,loc='best')
