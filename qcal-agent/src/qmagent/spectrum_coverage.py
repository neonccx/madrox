"""Detect unresolved response at spectrum endpoints without claiming a qubit line."""
import numpy as np


def spectrum_coverage(frequencies,arrays):
    f=np.asarray(frequencies,dtype=float)
    if len(f)<21:return dict(status='insufficient_samples',needs_extension=False)
    order=np.argsort(f);f=f[order];data=[np.asarray(arrays[i])[:,0,:] for i in order]
    means=np.array([a.mean(axis=0) for a in data]);magnitude=np.linalg.norm(means,axis=1)
    phase=np.unwrap(np.arctan2(means[:,1],means[:,0]))
    k=max(5,len(f)//20);interior=slice(len(f)//5,4*len(f)//5)
    def noise(x):
        d=np.diff(x,2)
        return max(float(1.4826*np.median(abs(d-np.median(d)))/np.sqrt(6)),1e-9)
    amp_noise=noise(magnitude);phase_noise=noise(phase);amplitude_baseline=float(np.median(magnitude[interior]));phase_baseline=float(np.median(phase[interior]))
    sides=[]
    for name,sl in [('lower',slice(0,k)),('upper',slice(-k,None))]:
        am=float(np.median(magnitude[sl]));ph=float(np.median(phase[sl]));ad=abs(am-amplitude_baseline);pd=abs(ph-phase_baseline)
        amp_snr=ad/amp_noise;phase_snr=pd/phase_noise
        consistent=float(np.mean(abs(magnitude[sl]-amplitude_baseline)>=max(2*amp_noise,.5*ad)))
        # A broad endpoint that differs jointly in amplitude and phase cannot
        # be described solely by a small interior peak list. It may be an edge
        # of a line, transfer-function step or drift; extension disambiguates.
        unresolved=bool(consistent>=.8 and ((amp_snr>=3 and phase_snr>=5) or amp_snr>=8))
        sides.append(dict(side=name,unresolved_response=unresolved,amplitude_difference=ad,
            amplitude_difference_snr=amp_snr,phase_difference_rad=pd,phase_difference_snr=phase_snr,
            endpoint_consistency=consistent,edge_frequency_hz=float(f[0] if name=='lower' else f[-1])))
    affected=[s for s in sides if s['unresolved_response']]
    best=max(affected,key=lambda s:s['amplitude_difference_snr']+s['phase_difference_snr']) if affected else None
    span=float(f[-1]-f[0]);low=float(f[0]);high=float(f[-1]);suggested={}
    if best:
        if best['side']=='lower':low-=.5*span;high-=.5*span
        else:low+=.5*span;high+=.5*span
        suggested=dict(frequency_center_hz=(low+high)/2,frequency_span_hz=high-low,frequency_points=len(f))
    return dict(version='spectrum-coverage-v1',status='endpoint_response_unresolved' if affected else 'no_endpoint_warning',
        needs_extension=bool(affected),preferred_direction=best['side'] if best else None,
        frequency_min_hz=float(f[0]),frequency_max_hz=float(f[-1]),frequency_step_hz=float(np.median(np.diff(f))),
        endpoint_evidence=sides,suggested_scan=suggested,
        overlap_fraction=.5 if best else None,
        policy='Inspect missing baseline/unfinished envelope before weak peak trials; add a window toward the indicated side with 50% overlap. Preserve span, step and point count within authorized limits; combined coverage expands. A warning is not a target assignment.')
