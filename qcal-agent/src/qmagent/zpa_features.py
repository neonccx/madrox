"""Local baseline contrast and resolution-aware bias-curve evidence."""
import math
import numpy as np


def enrich_valleys(rows, grid):
    by_bias={r['z_bias']:r for r in rows}
    for bias,row in by_bias.items():
        points=sorted((p for p in grid if p['z_bias']==bias),key=lambda p:p['frequency_hz'])
        if len(points)<7:continue
        x=np.array([p['frequency_hz'] for p in points],float)
        y=np.array([np.hypot(p['mean_i'],p['mean_q']) for p in points],float)
        step=float(np.median(np.diff(x)));n=max(2,int(np.ceil(len(x)*.2)))
        dips=[c['frequency_hz'] for c in row.get('candidates',[]) if c.get('kind')=='dip']
        for candidate in row.get('candidates',[]):
            if candidate.get('kind')!='dip':continue
            f=candidate['frequency_hz'];i=int(np.argmin(abs(x-f)))
            valid=np.isfinite(y)
            for other in dips:
                if abs(other-f)>step:valid&=abs(x-other)>step
            left=np.where(valid&(x<f-1.5*step))[0][:n]
            right=np.where(valid&(x>f+1.5*step))[0][-n:]
            if len(left)<2 or len(right)<2:
                candidate['valley_contrast']=dict(reliable=False,reason='Insufficient uncontaminated sidebands on both sides')
                continue
            xl,xr=float(np.median(x[left])),float(np.median(x[right]))
            yl,yr=float(np.median(y[left])),float(np.median(y[right]))
            baseline=yl+(yr-yl)*(f-xl)/(xr-xl)
            delta=baseline-float(y[i]);ratio=delta/max(abs(baseline),1e-12)
            candidate['valley_contrast']=dict(reliable=bool(baseline>0 and delta>0),
                method='linear local baseline between robust off-resonance sidebands; resolved neighbor dips excluded',
                baseline_magnitude=baseline,valley_magnitude=float(y[i]),absolute_depth=delta,
                normalized_depth=ratio,sideband_points_left=len(left),sideband_points_right=len(right),
                units='receiver amplitude; not dB; compare normalized contrast as well as absolute depth',
                limitation='Baseline is local and window-dependent; overlapping broad modes can bias it')
        usable=[c for c in row.get('candidates',[]) if c.get('valley_contrast',{}).get('reliable')]
        if usable:
            best=max(usable,key=lambda c:c['valley_contrast']['normalized_depth'])
            row['valley_contrast_summary']=dict(frequency_hz=best['frequency_hz'],**best['valley_contrast'])
    return rows


def branch_point(row,candidate):
    point=dict(z_bias=row['z_bias'],frequency_hz=candidate['frequency_hz'],prominence_snr=candidate['prominence_snr'])
    resolution=row.get('sampling_step_hz',0)
    for fit in [candidate.get('complex_response_fit',{}),candidate.get('local_analysis',{}).get('empirical_fit',{})]:
        reliable=fit.get('reliable',candidate.get('local_analysis',{}).get('frequency_reliable',False))
        center=fit.get('frequency_hz');error=fit.get('frequency_standard_error_hz')
        if reliable and isinstance(center,(int,float)) and isinstance(error,(int,float)) and math.isfinite(center) and 0<error<=resolution and abs(center-point['frequency_hz'])<=1.5*resolution:
            point.update(shape_frequency_hz=center,shape_uncertainty_hz=max(error,resolution/10),shape_frequency_source='local_response_fit')
            break
    if candidate.get('valley_contrast'):point['valley_contrast']=candidate['valley_contrast']
    return point


def curve_evidence(points,resolution):
    """Detect a supported local trend; do not demand a globally quadratic curve."""
    best=None;n=len(points)
    for length in range(n,5,-1):
        for start in range(n-length+1):
            segment=points[start:start+length]
            # A local curve requires contiguous rows, not a connection across missing data.
            z=np.array([p['z_bias'] for p in segment]);dz=np.diff(z)
            if np.max(dz)>1.6*np.median(dz):continue
            x=(z-z.mean())/max(float(np.ptp(z))/2,1e-12)
            y=np.array([p.get('shape_frequency_hz',p['frequency_hz']) for p in segment]);y-=y.mean()
            sigma=np.array([p.get('shape_uncertainty_hz',resolution/np.sqrt(12)) for p in segment])
            constant=float(np.sum(((y-np.average(y,weights=1/sigma**2))/sigma)**2))
            for degree in [1,2]:
                design=np.column_stack([x**k for k in range(degree+1)])
                weighted=design/sigma[:,None];coef=np.linalg.lstsq(weighted,y/sigma,rcond=None)[0]
                predicted=design@coef;rss=float(np.sum(((y-predicted)/sigma)**2))
                r2=1-float(np.sum((y-predicted)**2))/max(float(np.sum((y-y.mean())**2)),1e-12)
                improvement=constant-rss-degree*np.log(length)
                dense=np.linspace(x.min(),x.max(),100);model=sum(coef[k]*dense**k for k in range(degree+1));span=float(np.ptp(model))
                covariance=np.linalg.pinv(weighted.T@weighted)*max(1,rss/max(1,length-degree-1))
                significance=abs(float(coef[-1]))/max(float(np.sqrt(covariance[-1,-1])),1e-12)
                vertex=-coef[1]/(2*coef[2]) if degree==2 and coef[2] else None
                turning=degree==2 and vertex is not None and x.min()+.15*np.ptp(x)<vertex<x.max()-.15*np.ptp(x)
                if degree==2 and not turning:continue
                if improvement<6 or r2<.75 or significance<2.5 or span<max(.75*resolution,3*float(np.median(sigma))):continue
                item=dict(supported=True,kind='local_turning_curve' if turning else 'local_monotonic_trend',
                    model='local quadratic' if turning else 'local linear',row_count=length,
                    bias_min=float(z.min()),bias_max=float(z.max()),fit_r2=r2,
                    weighted_information_improvement=float(improvement),coefficient_significance=significance,
                    fitted_span_hz=span,median_frequency_uncertainty_hz=float(np.median(sigma)),
                    frequency_source='local fits when reliable, otherwise measured bins',
                    interpretation='resonator bias-dependence evidence, not a global parabola, flux conversion or sweet-spot certificate')
                score=length+(.5 if turning else 0)+min(improvement,20)/100
                if best is None or score>best[0]:best=(score,item)
    return best[1] if best else dict(supported=False,kind='not_resolved',reason='Insufficient contiguous, noise-resolved trend; absence is not proof of a wrong response')


def contrast_summary(rows):
    candidates=[]
    for row in rows:
        for c in row.get('candidates',[]):
            if c.get('valley_contrast',{}).get('reliable') and not c.get('edge_hit'):
                candidates.append(dict(z_bias=row['z_bias'],frequency_hz=c['frequency_hz'],candidate_id=c.get('candidate_id'),**c['valley_contrast']))
    if not candidates:return dict(status='unavailable',reason='No locally validated sideband baseline')
    nonzero=[c for c in candidates if abs(c['z_bias'])>1e-12]
    low=min(c['z_bias'] for c in candidates);high=max(c['z_bias'] for c in candidates)
    interior=[c for c in nonzero if low<c['z_bias']<high] or nonzero or candidates
    ranked=sorted(interior,key=lambda c:(-c['normalized_depth'],-c['absolute_depth']))
    return dict(status='measured_local_contrast',best_interior_point=ranked[0],
        median_absolute_depth=float(np.median([c['absolute_depth'] for c in candidates])),
        median_normalized_depth=float(np.median([c['normalized_depth'] for c in candidates])),
        maximum_absolute_depth=max(c['absolute_depth'] for c in candidates),
        maximum_normalized_depth=max(c['normalized_depth'] for c in candidates),
        selection='Prefer strong absolute AND normalized local contrast after branch correspondence; contrast alone does not certify target assignment')
