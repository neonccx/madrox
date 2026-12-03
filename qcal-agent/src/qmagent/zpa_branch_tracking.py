"""Track every resolved dip, independently of relative depth."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def track_bias_branches(rows):
    from .zpa_features import branch_point,curve_evidence
    rows=sorted(rows,key=lambda r:r['z_bias'])
    steps=[r['sampling_step_hz'] for r in rows if r.get('sampling_step_hz',0)>0]
    resolution=float(np.median(steps)) if steps else 0.
    output=dict(method='all interior dips; one-to-one frequency-continuity assignment with local prediction',
        frequency_resolution_hz=resolution,branches=[],moving_branch_ids=[],static_branch_ids=[],status='insufficient_evidence',
        meaning='Moving-branch evidence selects readout candidates; spectroscopy and fresh IQ still verify usability')
    if not resolution:return output
    tracks=[]
    for ri,row in enumerate(rows):
        cs=[c for c in row.get('candidates',[]) if c.get('kind')=='dip' and not c.get('edge_hit')
            and c.get('prominence_snr',0)>=5 and math.isfinite(c.get('frequency_hz',float('nan')))]
        cs.sort(key=lambda c:c['frequency_hz'])
        active=[t for t in tracks if ri-t['last_row']<=2]
        used=set()
        if active and cs:
            cost=np.zeros((len(active),len(cs)))
            for i,t in enumerate(active):
                last=t['points'][-1];pred=last['frequency_hz']
                if len(t['points'])>=2:
                    prev=t['points'][-2];dz=last['z_bias']-prev['z_bias']
                    if dz:pred+=(last['frequency_hz']-prev['frequency_hz'])*(row['z_bias']-last['z_bias'])/dz
                for j,c in enumerate(cs):cost[i,j]=abs(c['frequency_hz']-pred)
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                t=active[i];last=t['points'][-1]
                # Reject long jumps instead of connecting arbitrary neighboring modes.
                if cost[i,j]>4*resolution or abs(cs[j]['frequency_hz']-last['frequency_hz'])>6*resolution:continue
                ambiguous=(len(cs)>1 and sorted(cost[i])[1]-cost[i,j]<resolution) or (len(active)>1 and sorted(cost[:,j])[1]-cost[i,j]<resolution)
                t['ambiguous']|=bool(ambiguous)
                t['points'].append(branch_point(row,cs[j]))
                t['last_row']=ri;used.add(j)
        for j,c in enumerate(cs):
            if j not in used:tracks.append(dict(last_row=ri,ambiguous=False,points=[branch_point(row,c)]))
    for i,t in enumerate(tracks):
        pts=t['points'];z=np.array([v['z_bias'] for v in pts]);f=np.array([v['frequency_hz'] for v in pts])
        span=float(np.ptp(f));coverage=len(pts)/max(1,len(rows))
        enough=len(pts)>=5 and coverage>=.7
        diffs=np.diff(f);directions=set(np.sign(diffs[abs(diffs)>.5*resolution]))
        status='ambiguous' if t['ambiguous'] else ('insufficient_coverage' if not enough else ('moving' if span>2*resolution else 'static_at_resolution'))
        trend=curve_evidence(pts,resolution)
        contrasts=[v['valley_contrast'] for v in pts if v.get('valley_contrast',{}).get('reliable')]
        strong=bool(enough and contrasts and np.median([c['normalized_depth'] for c in contrasts])>=.35 and min(v['prominence_snr'] for v in pts)>=10)
        if status=='static_at_resolution' and trend['supported']:status='structured_bias_dependence'
        anchor=min(pts,key=lambda v:abs(v['z_bias']))
        output['branches'].append(dict(branch_id=f'branch_{i+1:03d}',status=status,row_count=len(pts),row_coverage=coverage,
            curve_evidence=trend,strong_local_contrast=strong,
            median_normalized_depth=float(np.median([c['normalized_depth'] for c in contrasts])) if contrasts else None,
            median_absolute_depth=float(np.median([c['absolute_depth'] for c in contrasts])) if contrasts else None,
            bias_min=float(z.min()),bias_max=float(z.max()),frequency_min_hz=float(f.min()),frequency_max_hz=float(f.max()),
            frequency_span_hz=span,shape='turning' if len(directions)>1 else 'locally_monotonic_or_flat',
            near_zero_bias_anchor=anchor,minimum_prominence_snr=min(v['prominence_snr'] for v in pts),
            working_points=[v for v in pts if abs(v['z_bias'])>1e-12 and v['z_bias'] not in (z.min(),z.max())],
            points=pts))
    moving=[v['branch_id'] for v in output['branches'] if v['status'] in {'moving','structured_bias_dependence'}]
    supported=[v['branch_id'] for v in output['branches'] if v['status'] not in {'ambiguous','insufficient_coverage'} and (v.get('strong_local_contrast') or v.get('curve_evidence',{}).get('supported'))]
    output['supported_validation_branch_ids']=supported
    static=[v['branch_id'] for v in output['branches'] if v['status']=='static_at_resolution']
    output.update(status='moving_branches_resolved' if moving else 'no_unambiguous_moving_branch',moving_branch_ids=moving,static_branch_ids=static,
        next_action='prefer a same-row bias/frequency pair on a resolved moving branch; check S21 source-bias correspondence' if moving else 'adjust resolution/window or try another saved S21 dip; do not infer a branch from deepest dip alone')
    return output


def match_s21_branches(report,options,reference_bias_by_step):
    """Compare at the actual S21 bias; never assume its bias was zero."""
    tolerance=max(1.,2*report.get('frequency_resolution_hz',0))
    for option in options:
        bias=reference_bias_by_step.get(str(option.get('source_step_index')))
        if bias is None:
            option['zpa_branch_match']=dict(status='source_bias_unknown')
            continue
        matches=[]
        for branch in report.get('branches',[]):
            pts=branch['points']
            if len(pts)<2 or not branch['bias_min']<=bias<=branch['bias_max']:continue
            z=[p['z_bias'] for p in pts];f=[p['frequency_hz'] for p in pts]
            predicted=float(np.interp(bias,z,f));error=abs(predicted-option['frequency_hz'])
            if error<=tolerance:matches.append(dict(branch_id=branch['branch_id'],branch_status=branch['status'],frequency_error_hz=error,
                curve_supported=branch.get('curve_evidence',{}).get('supported',False),strong_local_contrast=branch.get('strong_local_contrast',False),
                median_normalized_depth=branch.get('median_normalized_depth'),median_absolute_depth=branch.get('median_absolute_depth')))
        option['zpa_branch_match']=dict(status='unique' if len(matches)==1 else ('ambiguous' if matches else 'no_resolved_match'),
            source_z_bias=bias,matches=matches,tolerance_hz=tolerance)
        if len(matches)==1 and (matches[0]['branch_status'] in {'moving','structured_bias_dependence'} or matches[0].get('curve_supported') or (matches[0]['branch_status']!='ambiguous' and matches[0].get('strong_local_contrast'))):option['branch_priority']='prefer_for_validation'
        elif len(matches)==1 and matches[0]['branch_status']=='static_at_resolution':option['branch_priority']='reconsider_static_neighbor'
    return options
