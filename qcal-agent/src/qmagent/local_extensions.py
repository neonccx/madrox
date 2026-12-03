"""Versioned local-only calibration extensions; legacy training tools stay frozen.

All plans are inspectable before execution. New physical axes require explicit
limits in the request or local_agent.extension_limits. No lab Registry writes.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import numpy as np

VERSION='local-extensions-v1'
ALIASES={'power2d':'powershift','s21_power2d':'powershift','pulse_shape':'pulse_shape',
         'pulseshape':'pulse_shape','timingxyz':'timingxyz'}
NAMES={
    'powershift':'双态读出功率/频率扫描（dBm）',
    'spectrum2d':'驱动窗口Z脉冲×频率二维能谱',
    'opt_pipulse':'重复π门幅度 / AllXY DRAG优化',
    'timingxyz':'XY–Z脉冲相对时序诊断',
    'pulse_shape':'读出ring长度/功率波形优化',
    't1_2d':'等待窗口Z脉冲×T1二维表征',
    'xeb':'单比特随机π/2序列相关衰减（含SPAM）',
}
SYSTEM=('你是本地真机扩展实验校准助手。只使用精简分析和实测候选，不推测原始数据。'
        'native参数为本机单位：GHz、ns、dBm或平台幅度；drive/wait Z脉冲不是持续bias_z。'
        '只可提交analysis.candidates中某一个完整updates，不能组合不同候选或改未测量参数。'
        'IQ判别率、AllXY误差和单比特XEB相关衰减不等于独立门保真度。'
        '边缘候选、参考失效、覆盖不足需要保留失败并设计一次重测，失败不提交更新。'
        '仅输出submit_extension_decision工具调用；采用参数后仍需独立IQ/相应验证。')


def name(value):
    value=value.removeprefix('local.').removeprefix('sq.').lower()
    value=ALIASES.get(value,value)
    return value if value in NAMES else None


def tools():
    return [dict(type='function',function=dict(name='submit_extension_decision',strict=False,
        parameters=dict(type='object',additionalProperties=False,required=[
            'calibration_success','calibration_reason','calibrated_parameters',
            'next_action','next_experiment','next_experiment_parameters'],properties=dict(
            calibration_success=dict(type='boolean'),calibration_reason=dict(type='string'),
            calibrated_parameters=dict(type='object',additionalProperties=dict(type='number')),
            next_action=dict(type='string',enum=['continue','repeat_same','repeat_modified','finish','escalate_human','discard_record']),
            next_experiment=dict(type='string'),next_experiment_parameters=dict(type='object')))))]


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _values(scan,key,*,default=None,minimum=2,maximum=101):
    values=scan.get(key,default)
    if not isinstance(values,list) or not minimum<=len(values)<=maximum or not all(_finite(v) for v in values):
        raise ValueError(f'{key}: explicit finite list, {minimum}..{maximum} entries required')
    if len(set(values))!=len(values) or values!=sorted(values):raise ValueError(key+': require sorted unique values')
    return values


def _count(scan,key,default,low,high):
    n=scan.get(key,default)
    if type(n) is not int or not low<=n<=high:raise ValueError(f'{key}: integer {low}..{high} required')
    return n


def _bounded(scan,key,values,config):
    limits=config.get('extension_limits',{}).get(key)
    # Request limits are an explicit operator declaration, never a default.
    supplied=scan.get('limits',{}).get(key)
    if supplied is not None:
        if limits is None:limits=supplied
        else:
            if len(supplied)!=2 or supplied[0]<limits[0] or supplied[1]>limits[1]:
                raise ValueError(key+': request cannot enlarge configured bounds')
            limits=supplied
    if not isinstance(limits,list) or len(limits)!=2 or not all(_finite(v) for v in limits) or limits[0]>=limits[1]:
        raise ValueError('Explicit extension_limits or scan.limits required: '+key)
    if any(not limits[0]<=v<=limits[1] for v in values):raise ValueError('Outside declared bounds: '+key)


def _point(coords,ops=(),role='signal',patches=None,**extra):
    return dict(coordinates=coords,operations=list(ops),role=role,patches=patches or {},spectroscopy=False,**extra)


def _refs(coords=None,patches=None):
    return [_point(coords or {},role='reference_0',patches=patches),
            _point(coords or {},[('PiGate',0,None,0)],role='reference_1',patches=patches)]


def _frequency(scan,q,drive,config):
    center=scan.get('frequency_center_hz',q['f10' if drive else 'fread']*1e9)
    span=scan.get('frequency_span_hz',20e6 if drive else 4e6)
    n=_count(scan,'frequency_points',21,5,501)
    if not _finite(center) or not _finite(span) or not 0<span<=(1e9 if drive else 300e6):
        raise ValueError('Invalid frequency scan')
    values=np.linspace(center-span/2,center+span/2,n).tolist()
    key='drive_frequency_hz' if drive else 'readout_frequency_hz'
    lo,hi=config['parameter_limits'][key]
    if not lo<=values[0]<values[-1]<=hi:raise ValueError('Frequency outside local configured bounds')
    return values


def _freqpatch(q,f,drive=False):
    native,lo=('f10','fc') if drive else ('fread','fc_read')
    result={native:f/1e9,lo:f/1e9-(q[native]-q[lo])}
    if drive and 'f21' in q:result['f21']=f/1e9+(q['f21']-q['f10'])
    return result


# Standard AllXY gate pairs, ideal probabilities computed independently below.
ALLXY=(('I','I'),('X','X'),('Y','Y'),('X','Y'),('Y','X'),
       ('x','I'),('y','I'),('x','y'),('y','x'),('x','Y'),('y','X'),
       ('X','y'),('Y','x'),('x','X'),('X','x'),('y','Y'),('Y','y'),
       ('X','I'),('Y','I'),('x','x'),('y','y'))


def _gate(token,amp=None):
    if token=='I':return (None,30.,None,0.)
    return ('PiHalf' if token.islower() else 'PiGate',0,amp,
            math.pi/2 if token.lower()=='y' else 0.)


def ideal_probability(operations):
    state=np.array([1.,0.],dtype=complex)
    for gate,_,_,phase in operations:
        if gate is None:continue
        angle=math.pi/2 if gate=='PiHalf' else math.pi
        c,s=math.cos(angle/2),math.sin(angle/2)
        state=np.array([[c,-1j*np.exp(-1j*phase)*s],[-1j*np.exp(1j*phase)*s,c]])@state
    return float(abs(state[1])**2)


def build(experiment,q,scan,config):
    """Pure plan builder. No service connection, mutation or hardware submission."""
    experiment=name(experiment)
    if experiment is None:raise ValueError('Unknown local extension')
    if not isinstance(scan,dict):raise ValueError('Extension scan must be an object')
    shared={'limits'}
    freq={'frequency_center_hz','frequency_span_hz','frequency_points'}
    keys={
        'powershift':freq|{'power_dbm_values'},
        'spectrum2d':freq|{'bias_values','bias_scope'},
        'opt_pipulse':{'mode','amplitude_values','repeat_counts','alpha_values'},
        'timingxyz':{'offset_ns_values','z_amplitude','z_length_ns'},
        'pulse_shape':{'ring_length_ns_values','ring_power_dbm_values'},
        't1_2d':{'bias_values','bias_scope','delay_max_us','delay_points'},
        'xeb':{'max_depth','depth_points','circuits_per_depth','seed'},
    }
    if set(scan)-keys[experiment]-shared:raise ValueError('Unknown extension scan keys')
    if 'limits' in scan and not isinstance(scan['limits'],dict):raise ValueError('limits must be an object')
    points=[];variant='';axis=''
    if experiment=='powershift':
        powers=_values(scan,'power_dbm_values',maximum=21)
        ring_delta=q['ReadIn']['ring_power']-q['ReadIn']['power']
        _bounded(scan,'readout_power_dbm',powers,config)
        _bounded(scan,'ring_power_dbm',[v+ring_delta for v in powers],config)
        for power in powers:
            for f in _frequency(scan,q,False,config):
                patch=_freqpatch(q,f)|{'ReadIn.power':power,'ReadIn.ring_power':power+ring_delta}
                coords=dict(power_dbm=power,frequency_hz=f)
                points+=_refs(coords,patch)
        variant='Paired nominal 0/1 at every dBm/frequency point; preserve ring-minus-flat dB'
        axis='power_dbm'
    elif experiment=='spectrum2d':
        if scan.get('bias_scope')!='drive_window':raise ValueError('spectrum2d requires bias_scope=drive_window; not continuous bias_z')
        rows=_values(scan,'bias_values',maximum=21)
        _bounded(scan,'drive_z_amplitude',rows,config)
        for row in rows:
            points+=_refs(dict(row=row))
            for f in _frequency(scan,q,True,config):
                patch=_freqpatch(q,f,True)|{'PiGate.zpa':0.}
                points.append(_point(dict(row=row,frequency_hz=f,drive_z_amplitude=row),
                    [('PiGate',0,None,0)],patches=patch,z_pulse=dict(start_ns=0.,amplitude=row,length_ns=q['PiGate']['length'])))
        variant='Gaussian drive with explicit concurrent Z pulse; read-window and continuous biases unchanged'
        axis='drive_z_amplitude'
    elif experiment=='opt_pipulse':
        mode=scan.get('mode','amplitude')
        points=_refs()
        if mode=='amplitude':
            amps=_values(scan,'amplitude_values',minimum=5,maximum=61)
            lo,hi=config['parameter_limits']['pi_amplitude']
            if not all(lo<=a<=hi for a in amps):raise ValueError('Pi amplitude outside configured bounds')
            repeats=scan.get('repeat_counts',[1,3,5])
            if not isinstance(repeats,list) or not 2<=len(repeats)<=7 or len(set(repeats))!=len(repeats) or any(type(n)is not int or not 1<=n<=31 for n in repeats):
                raise ValueError('repeat_counts: distinct integers 1..31, at least two')
            for a in amps:
                for n in repeats:points.append(_point(dict(amplitude=a,repeat_count=n),[('PiGate',0,a,0)]*n))
            axis='amplitude';variant='Repeated same-axis Pi gates; joint cosine fit over amplitudes and repetition counts'
        elif mode=='drag':
            alphas=_values(scan,'alpha_values',minimum=5,maximum=11)
            _bounded(scan,'drag_alpha',alphas,config)
            for alpha in alphas:
                for i,pair in enumerate(ALLXY):
                    ops=[_gate(t) for t in pair]
                    points.append(_point(dict(alpha=alpha,sequence_index=i,ideal_p1=ideal_probability(ops)),ops,
                        patches={'PiGate.alpha':alpha,'PiHalf.alpha':alpha}))
            axis='alpha';variant='21 AllXY pairs at each shared native DRAG alpha; includes SPAM/detuning/amplitude errors'
        else:raise ValueError('opt_pipulse mode must be amplitude or drag')
    elif experiment=='timingxyz':
        offsets=_values(scan,'offset_ns_values',minimum=5,maximum=101)
        amp=scan.get('z_amplitude');length=scan.get('z_length_ns')
        if not _finite(amp) or not _finite(length) or not 1<=length<=1000:raise ValueError('Explicit z_amplitude and z_length_ns=1..1000 required')
        _bounded(scan,'xy_z_offset_ns',offsets,config);_bounded(scan,'drive_z_amplitude',[amp],config)
        guard=max(0.,-min(offsets))+100.
        points=_refs()
        for offset in offsets:
            points.append(_point(dict(offset_ns=offset),[('PiGate',guard,None,0)],
                patches={'PiGate.zpa':0.},z_pulse=dict(start_ns=guard+offset,amplitude=amp,length_ns=length)))
        axis='offset_ns';variant='Explicit Z pulse start relative to Gaussian XY; two-edge alignment diagnostic, native timing.z sign not assumed'
    elif experiment=='pulse_shape':
        lengths=_values(scan,'ring_length_ns_values',minimum=2,maximum=31)
        powers=_values(scan,'ring_power_dbm_values',default=[q['ReadIn']['ring_power']],minimum=1,maximum=21)
        _bounded(scan,'ring_length_ns',lengths,config);_bounded(scan,'ring_power_dbm',powers,config)
        if not all(0<v<q['ReadIn']['length'] for v in lengths):raise ValueError('Ring must fit within existing readout duration')
        for length in lengths:
            for power in powers:
                points+=_refs(dict(ring_length_ns=length,ring_power_dbm=power),
                    {'ReadIn.ring_length':length,'ReadIn.ring_power':power})
        axis='ring_length_ns';variant='Paired 0/1 readout ring-length/power scan; ADC window and total read duration unchanged'
    elif experiment=='t1_2d':
        if scan.get('bias_scope')!='wait_window':raise ValueError('t1_2d requires bias_scope=wait_window; not continuous bias_z')
        rows=_values(scan,'bias_values',maximum=11);_bounded(scan,'wait_z_amplitude',rows,config)
        maximum=scan.get('delay_max_us',80.)
        if not _finite(maximum) or not 0<maximum<=90:raise ValueError('Local T1 delay in (0,90] us required')
        delays=np.linspace(0,maximum,_count(scan,'delay_points',21,5,81))
        for row in rows:
            points+=_refs(dict(row=row))
            for delay in delays:
                extra={} if delay==0 else dict(z_pulse=dict(start_ns=q['PiGate']['length'],amplitude=row,length_ns=float(delay*1000)))
                points.append(_point(dict(row=row,wait_z_amplitude=row,delay_us=float(delay)),
                    [('PiGate',0,None,0),(None,float(delay*1000),None,0)],**extra))
        axis='wait_z_amplitude';variant='Pi preparation at original working point, Z pulse only during wait, return before fixed readout'
    else:
        depth=_count(scan,'max_depth',32,4,128)
        count=_count(scan,'depth_points',5,3,16)
        circuits=_count(scan,'circuits_per_depth',16,8,64)
        seed=_count(scan,'seed',42,0,2**32-1)
        # One equatorial PiHalf always has ideal P1=1/2, hence no XEB
        # denominator. Start at depth two to retain an identifiable signal.
        depths=np.unique(np.rint(np.geomspace(2,depth,count)).astype(int))
        if len(depths)!=count:raise ValueError('max_depth too small for distinct depth_points')
        rng=np.random.default_rng(seed);points=_refs()
        for d in depths:
            for c in range(circuits):
                phases=(rng.integers(0,4,int(d))*math.pi/2).tolist()
                ops=[('PiHalf',0,None,phase) for phase in phases]
                points.append(_point(dict(depth=int(d),circuit=c,seed=seed,ideal_p1=ideal_probability(ops),phases_rad=phases),ops))
        axis='depth';variant='Single-qubit random PiHalf sequences and ideal SU(2) output; correlation benchmark, not RB/CZ fidelity'
    if len(points)>config['max_points_per_experiment']:raise ValueError(f'Extension point budget exceeded ({len(points)}); reduce grid counts')
    return dict(tool='local.'+experiment,extension_version=VERSION,extension_name=experiment,
                scan=copy.deepcopy(scan),points=points,expected_points=len(points),axis_key=axis,
                excitation_variant=variant)


def pending(agent):
    path=agent.current()/'extension_state.json'
    state=agent.p.read(path) if path.exists() else dict(version=VERSION,attempts=[],accepted_patches=[])
    items=[a for a in state['attempts'] if a['status']=='pending_review']
    if len(items)>1:raise ValueError('More than one pending extension; inspect recovery records')
    return (state,items[0]) if items else (state,None)


def apply_accepted(agent,snapshot):
    state,_=pending(agent)
    q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==agent.config['qubit_id'])
    for entry in state['accepted_patches']:
        # Standard route updates after this extension supersede only matching
        # native keys. The remaining pulse/readout settings stay active.
        later=agent.p.state(agent.current())['completed_steps'][entry['core_step_count']:]
        changed={k for step in later for k in step['calibrated_parameters']}
        superseded=set()
        if 'drive_frequency_hz' in changed:superseded|={'f10','fc','f21'}
        if 'readout_frequency_hz' in changed:superseded|={'fread','fc_read'}
        if 'pi_amplitude' in changed:superseded.add('PiGate.amp')
        if 'pi_over_2_amplitude' in changed:superseded.add('PiHalf.amp')
        for key,value in entry['updates'].items():
            if key in superseded:continue
            if '.' in key:
                parent,child=key.split('.');q[parent][child]=value
            else:q[key]=value
    return snapshot


def prepare(agent,experiment,scan):
    session=agent.current();state,item=pending(agent)
    if item or any(a['status']=='pending_review' for a in agent.p.state(session)['attempts']):
        raise ValueError('Review pending experiment before preparing an extension')
    agent.p.require_no_uncertain_tasks(session)
    if len(state['attempts'])>=agent.config['max_experiments']:raise ValueError('Extension session budget exhausted')
    if sum(a['experiment']==name(experiment) for a in state['attempts'])>=agent.config['max_calls_per_tool']:
        raise ValueError('Extension retry budget exhausted')
    snapshot=agent.seed_snapshot(session)
    q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==agent.config['qubit_id'])
    plan=build(experiment,q,scan or {},agent.config)
    plan.update(qubit=agent.config['qubit_id'],sample_path=agent.config['sample_path'],
        registry_snapshot=snapshot['registry_snapshot'],wiring=snapshot['wiring'],
        original_config=snapshot['original_config'],created_at=agent.p.now(),
        stage_id='extension:'+name(experiment),requested_experiment=name(experiment),
        current_parameters=dict(readout_frequency_hz=q['fread']*1e9,drive_frequency_hz=q['f10']*1e9,
            pi_amplitude=q['PiGate']['amp'],pi_over_2_amplitude=q['PiHalf']['amp'],z_bias=q['ReadIn']['zpa']),
        hardware_snapshot_sha256=agent.p.sha256_json(snapshot),
        route_sha256=agent.p.sha256_json(agent.p.state(session)['route']),
        extension_state_sha256=agent.p.sha256_json(state),
        parameter_application='accepted request-local patches only; Registry unchanged')
    agent.p.save(session/'prepared_plan.json',plan)
    return plan


def _iq(g0,g1):
    from .analysis_tools import iq_gate
    arrays=[np.asarray(v,dtype=float)[:,0,:] for v in (g0,g1)]
    if any(len(a)<256 or not np.isfinite(a).all() for a in arrays):raise ValueError('Invalid IQ shots')
    p=np.concatenate(arrays)
    return iq_gate(dict(i=p[:,0].tolist(),q=p[:,1].tolist(),prepared_state=[0]*len(arrays[0])+[1]*len(arrays[1])))


def analyze(observation,plan):
    from .cloud_analysis import analyze_cloud
    points=observation['cloud_points'];experiment=plan['extension_name']
    if len(points)!=plan['expected_points'] or not observation['acquisition_coverage']['complete']:
        return dict(quality=dict(reliable=False,reason='Incomplete acquisition; retain failure, no updates'),candidates=[],rows=[])
    arrays=[np.asarray(p['iq'],dtype=float) for p in points]
    if any(a.ndim!=3 or a.shape[2]!=2 or not np.isfinite(a).all() for a in arrays):raise ValueError('Malformed extension IQ')
    result=dict(version=VERSION,hardware_validated=False,quality=dict(reliable=False),candidates=[],rows=[],
                note='Nominal preparation includes SPAM; candidate selection requires independent validation')
    def candidate(updates,score,**values):
        result['candidates'].append(dict(updates=updates,score=float(score),**values))
    if experiment in {'powershift','pulse_shape'}:
        for i in range(0,len(points),2):
            if [points[i]['role'],points[i+1]['role']]!=['reference_0','reference_1'] or points[i]['coordinates']!=points[i+1]['coordinates']:
                raise ValueError('Missing or mismatched prepared-state pair')
            gate=_iq(arrays[i],arrays[i+1]);coords=points[i]['coordinates'];metrics=gate.get('metrics',{})
            score=metrics.get('assignment_fidelity',0.)
            row=dict(**coords,assignment_fidelity=score,snr=metrics.get('snr',0.),f0=metrics.get('f0',0.),f1=metrics.get('f1',0.),passed=gate.get('passed',False))
            result['rows'].append(row)
            if score>=.7 and min(row['f0'],row['f1'])>=.65:
                candidate(copy.deepcopy(plan['points'][i]['patches']),score,coordinates=coords,strict_iq_passed=row['passed'])
        result['quality']['reason']='Paired held-out assignment comparison; in-scan winner needs a new independent IQ batch'
    elif experiment in {'spectrum2d','t1_2d'}:
        for row in sorted({p['coordinates']['row'] for p in points}):
            ids=[i for i,p in enumerate(points) if p['coordinates']['row']==row]
            records=[dict(role=points[i]['role'],coordinates=points[i]['coordinates']) for i in ids]
            tool='sq.spectroscopy' if experiment=='spectrum2d' else 'sq.t1'
            a=analyze_cloud(tool,records,[arrays[i] for i in ids],observation['current_parameters'])
            result['rows'].append(dict(bias=row,analysis=a))
        result['quality']['reason']='Per-row analysis; window-Z scan does not justify updating continuous bias_z or fixed f10'
    elif experiment=='xeb':
        a=analyze_cloud('sq.xeb',[dict(role=p['role'],coordinates=p['coordinates']) for p in points],arrays,observation['current_parameters'])
        result.update(benchmark=a,quality=a['quality'])
    else:
        gate=_iq(arrays[0],arrays[1]);result['reference_iq']=gate
        m=gate.get('metrics',{})
        if not ('classifier' in gate and m.get('assignment_fidelity',0)>=.7 and min(m.get('f0',0),m.get('f1',0))>=.65):
            result['quality']['reason']='Fresh references not usable; no population fit or parameter update'
            return result
        axis=np.array(gate['classifier']['axis']);threshold=gate['classifier']['threshold']
        p0=float(np.mean(arrays[0][:,0,:]@axis>=threshold));p1=float(np.mean(arrays[1][:,0,:]@axis>=threshold))
        if p1-p0<.3:raise ValueError('Reference contrast too small')
        for point,array in zip(points[2:],arrays[2:]):
            pop=float(np.mean(array[:,0,:]@axis>=threshold))
            result['rows'].append(point['coordinates']|dict(population=pop,normalized_population=(pop-p0)/(p1-p0)))
        if experiment=='opt_pipulse' and plan['scan'].get('mode','amplitude')=='amplitude':
            from scipy.optimize import least_squares
            rows=result['rows'];amps=np.array([r['amplitude'] for r in rows]);n=np.array([r['repeat_count'] for r in rows]);y=np.array([r['normalized_population'] for r in rows])
            seed=observation['current_parameters']['pi_amplitude'];lo=max(min(amps),.6*seed,1e-6);hi=min(max(amps),1.4*seed)
            if lo>=hi:raise ValueError('Amplitude scan must bracket current pi amplitude')
            def residual(v):return v[1]-v[2]*np.cos(n*np.pi*amps/v[0])-y
            fits=[least_squares(residual,[s,.5,.5],bounds=([lo,0,0],[hi,1,1])) for s in np.linspace(lo+1e-8,hi-1e-8,11)]
            fit=min(fits,key=lambda f:float(np.sum(f.fun**2)));error=float(np.mean(fit.fun**2));r2=float(1-np.sum(fit.fun**2)/max(np.sum((y-y.mean())**2),1e-12))
            result['fit_result']=dict(pi_amplitude=float(fit.x[0]),fit_r2=r2,mse=error)
            if r2>=.8 and lo+.02*(hi-lo)<fit.x[0]<hi-.02*(hi-lo) and fit.x[2]>=.2:
                candidate({'PiGate.amp':float(fit.x[0])},-error,fit_r2=r2)
            result['quality']['reason']='Joint repeat-count cosine model; boundary/low-contrast/poor fits cannot update PiGate'
        elif experiment=='opt_pipulse':
            diagnostics=[]
            for alpha in sorted({r['alpha'] for r in result['rows']}):
                rows=[r for r in result['rows'] if r['alpha']==alpha]
                score=-float(np.mean([(r['normalized_population']-r['ideal_p1'])**2 for r in rows]))
                diagnostics.append(dict(alpha=alpha,score=score))
            result['drag_scores']=diagnostics
            best=max(diagnostics,key=lambda d:d['score'])
            # Refuse a flat/noise-dominated optimum and an unbounded edge
            # optimum. Preserve scores for a narrower or expanded remeasure.
            scores=[d['score'] for d in diagnostics]
            if max(scores)-min(scores)>=.005 and best['alpha'] not in {diagnostics[0]['alpha'],diagnostics[-1]['alpha']}:
                for d in diagnostics:candidate({'PiGate.alpha':d['alpha'],'PiHalf.alpha':d['alpha']},d['score'],alpha=d['alpha'])
            result['quality']['reason']='AllXY normalized squared error; flat/edge optima require remeasurement, other gate/SPAM errors remain confounded'
        else:
            x=np.array([r['offset_ns'] for r in result['rows']]);y=np.array([r['normalized_population'] for r in result['rows']])
            # Alignment requires a localized suppression with both edges seen;
            # an extremum at a scan boundary cannot establish a timing offset.
            baseline=float((y[0]+y[-1])/2);contrast=baseline-float(y.min());half=baseline-contrast/2
            inside=np.flatnonzero(y<half)
            if contrast>=.2 and len(inside)>=2 and inside[0]>0 and inside[-1]<len(x)-1 and np.all(np.diff(inside)==1):
                def cross(i,j):return float(x[i]+(half-y[i])*(x[j]-x[i])/(y[j]-y[i]))
                left=cross(inside[0]-1,inside[0]);right=cross(inside[-1],inside[-1]+1)
                center=(left+right)/2;index=int(np.argmin(abs(x-center)))
                result['fit_result']=dict(relative_z_pulse_offset_ns=float(x[index]),edge_center_ns=center,
                    left_edge_ns=left,right_edge_ns=right,contrast=contrast,native_timing_update_verified=False)
            result['quality']['reason']='Two-edge XY–Z overlap center; diagnostic offset only until native timing.z sign is independently verified'
    result['candidates'].sort(key=lambda c:c['score'],reverse=True)
    for i,c in enumerate(result['candidates'],1):c['candidate_id']=f'candidate{i:03d}'
    result['quality']['has_candidate']=bool(result['candidates'])
    return result


def plot(observation,analysis,plan,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    rows=analysis.get('rows',[]);experiment=plan['extension_name']
    panels=2 if experiment in {'spectrum2d','t1_2d','powershift','pulse_shape','xeb'} or analysis.get('candidates') else 1
    fig,grid=plt.subplots(panels,1,figsize=(10,4*panels),layout='constrained',squeeze=False)
    axes=grid[:,0]
    signals=[p for p in observation['cloud_points'] if p['role']=='signal']
    if experiment in {'spectrum2d','t1_2d'} and signals:
        xkey='frequency_hz' if experiment=='spectrum2d' else 'delay_us'
        x=sorted({p['coordinates'][xkey] for p in signals});y=sorted({p['coordinates']['row'] for p in signals})
        z=np.full((len(y),len(x)),np.nan);phase=z.copy()
        for p in signals:
            a=np.asarray(p['iq'])[:,0,:].mean(axis=0);c=p['coordinates'];i,j=y.index(c['row']),x.index(c[xkey])
            z[i,j]=np.linalg.norm(a);phase[i,j]=np.arctan2(a[1],a[0])
        for ax,data,title in zip(axes,(z,phase),('Mean IQ magnitude','IQ phase (rad)')):
            im=ax.pcolormesh(x,y,data,shading='auto');fig.colorbar(im,ax=ax);ax.set(xlabel=xkey,ylabel=plan['axis_key'],title=title)
    elif experiment in {'powershift','pulse_shape'} and rows:
        xkey='frequency_hz' if experiment=='powershift' else 'ring_length_ns';ykey='power_dbm' if experiment=='powershift' else 'ring_power_dbm'
        for ax,key in zip(axes,('assignment_fidelity','snr')):
            values=ax.scatter([r[xkey] for r in rows],[r[ykey] for r in rows],c=[r[key] for r in rows],s=70)
            fig.colorbar(values,ax=ax,label=key);ax.set(xlabel=xkey,ylabel=ykey)
    elif experiment=='xeb':
        curve=analysis.get('benchmark',{}).get('curve',{});x=curve.get('sweep',{}).get('values',[])
        axes[0].errorbar(x,curve.get('measurement',{}).get('i',[]),yerr=curve.get('measurement',{}).get('q',[]),fmt='o-')
        axes[0].set(xlabel='PiHalf gates per circuit',ylabel='Single-qubit XEB correlation')
        axes[1].text(.02,.8,analysis.get('benchmark',{}).get('note',analysis.get('quality',{}).get('reason','No valid fit')),wrap=True,transform=axes[1].transAxes)
    elif rows:
        key=plan['axis_key'];groups='repeat_count' if key=='amplitude' else 'alpha' if key=='alpha' else None
        if groups:
            for value in sorted({r[groups] for r in rows}):
                sub=[r for r in rows if r[groups]==value]
                xkey='sequence_index' if key=='alpha' else key
                axes[0].plot([r[xkey] for r in sub],[r['normalized_population'] for r in sub],'.-',label=f'{groups}={value:g}')
            axes[0].legend(fontsize=7);axes[0].set(xlabel=xkey,ylabel='Reference-normalized nominal P1')
        else:
            axes[0].plot([r[key] for r in rows],[r['normalized_population'] for r in rows],'.-');axes[0].set(xlabel='Z start relative to XY start (ns)' if experiment=='timingxyz' else key,ylabel='Reference-normalized nominal P1')
        c=analysis.get('candidates',[])
        if c:axes[1].plot(range(len(c)),[v['score'] for v in c],'o-');axes[1].set(xlabel='Candidate rank',ylabel='Score (larger is better)')
    else:axes[0].text(.05,.5,'No complete analyzable data',transform=axes[0].transAxes)
    fig.suptitle(plan['tool']+' | '+observation['metadata']['qubit_id']+' | '+('SIMULATED TEST' if observation.get('synthetic') else 'measured'))
    fig.savefig(destination,dpi=140);plt.close(fig)


def ingest(p,session,plan,obs,run_dir):
    folder=session/'extensions'/run_dir.name;folder.mkdir(parents=True,exist_ok=False)
    statepath=session/'extension_state.json'
    state=p.read(statepath) if statepath.exists() else dict(version=VERSION,attempts=[],accepted_patches=[])
    p.save(folder/'observation.json',obs);p.save(folder/'plan.json',plan)
    try:analysis=analyze(obs,plan)
    except (ValueError,RuntimeError,KeyError,IndexError) as exc:
        analysis=dict(quality=dict(reliable=False,reason=str(exc)),candidates=[],rows=[],analysis_error=True)
    p.save(folder/'analysis.json',analysis)
    if p.automatic_plots_enabled(session):
        try:plot(obs,analysis,plan,folder/'plot.png')
        except (ValueError,RuntimeError,KeyError,IndexError) as exc:p.save(folder/'plot_failure.json',dict(error=repr(exc)))
    state['attempts'].append(dict(id=run_dir.name,experiment=plan['extension_name'],path=str(folder.relative_to(session)),status='pending_review'))
    p.save(statepath,state)
    return folder


def context(agent):
    _,item=pending(agent)
    if item is None:raise ValueError('No pending extension')
    folder=agent.current()/item['path'];a=agent.p.read(folder/'analysis.json');plan=agent.p.read(folder/'plan.json')
    # No point arrays or complete curves sent to the model.
    summary={k:v for k,v in a.items() if k not in {'rows','benchmark','reference_iq'}}
    summary['candidates']=summary.get('candidates',[])[:8]
    summary['row_summaries']=[dict(bias=r['bias'],fit_result=r['analysis'].get('fit_result',{}),
        candidates=r['analysis'].get('candidates',[])[:3],quality=r['analysis'].get('quality',{}))
        for r in a.get('rows',[]) if 'analysis' in r]
    if 'benchmark' in a:summary['benchmark']={k:a['benchmark'].get(k) for k in ('fit_result','quality','note')}
    from .stage_skills import select_skills
    selection=select_skills(agent.root,agent.current(),extension=item['experiment'],analysis=a)
    agent.p.save(folder/'skill_selection.json',{k:v for k,v in selection.items() if k!='text'})
    return dict(calibration_skill=selection['text'],contract_version=VERSION,experiment=item['experiment'],scan=plan['scan'],
                analysis=summary,source='real_hardware_saved_analysis',target=agent.config['qubit_id'])


def validate(agent,label,*,source='model'):
    from .training_contract import LABEL_KEYS,NEXT_ACTIONS
    _,item=pending(agent)
    if item is None:raise ValueError('No pending extension')
    if not isinstance(label,dict) or set(label)!=LABEL_KEYS:raise ValueError('Extension decision requires six fields')
    if type(label['calibration_success'])is not bool or not isinstance(label['calibration_reason'],str) or not label['calibration_reason'].strip():raise ValueError('Invalid success/reason')
    updates=label['calibrated_parameters'];action=label['next_action'];nxt=label['next_experiment'];scan=label['next_experiment_parameters']
    if not isinstance(updates,dict) or not all(_finite(v) for v in updates.values()) or not isinstance(scan,dict) or action not in NEXT_ACTIONS:raise ValueError('Invalid extension parameters/action')
    if (not label['calibration_success'] or action=='discard_record') and updates:raise ValueError('Failed/discarded experiment cannot update')
    folder=agent.current()/item['path'];analysis=agent.p.read(folder/'analysis.json');obs=agent.p.read(folder/'observation.json')
    if label['calibration_success'] and not obs['acquisition_coverage']['complete']:
        raise ValueError('Incomplete acquisition cannot be marked successful')
    if updates and (not obs['acquisition_coverage']['complete'] or not any(updates==c['updates'] for c in analysis.get('candidates',[])[:8])):
        raise ValueError('Updates must exactly equal one complete measured candidate, no unmeasured native keys')
    if action in {'repeat_same','repeat_modified'} and name(nxt)!=item['experiment']:raise ValueError('Repeat must name current extension')
    if action=='finish':
        if nxt!='FINISH' or scan:raise ValueError('finish requires FINISH and empty scan')
    elif action in {'discard_record','escalate_human'}:
        if nxt!='ESCALATE_HARDWARE_REVIEW' or scan:raise ValueError('escalation requires ESCALATE_HARDWARE_REVIEW')
    elif name(nxt):
        if source=='model':
            original=agent.p.read(folder/'plan.json')['scan'].get('limits',{})
            configured=agent.config.get('extension_limits',{})
            for key,bounds in scan.get('limits',{}).items():
                prior=configured.get(key,original.get(key))
                if prior is None or not isinstance(bounds,list) or len(bounds)!=2 or bounds[0]<prior[0] or bounds[1]>prior[1]:
                    raise ValueError('Model cannot authorize or enlarge a physical scan bound: '+key)
        snapshot=agent.seed_snapshot(agent.current());q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==agent.config['qubit_id'])
        build(nxt,q,scan,agent.config)
    else:
        tool=agent.tool(nxt);snapshot=agent.seed_snapshot(agent.current());q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==agent.config['qubit_id'])
        agent.check_plan(tool,agent.scan(tool,scan),q)
    return label


def propose(agent,policy=None):
    own=policy is None;policy=policy or agent.policy()
    try:
        observation=context(agent)
        skill_text=observation.pop('calibration_skill','')
        messages=[dict(role='system',content=SYSTEM+'\n'+skill_text),dict(role='user',content=json.dumps(observation,ensure_ascii=False,allow_nan=False))]
        payload=policy._payload(messages,policy.max_new_tokens)
        payload.update(tools=tools(),parallel_tool_calls=False,tool_choice=dict(type='function',function=dict(name='submit_extension_decision')))
        import time
        started=time.monotonic()
        status=dict(state='requesting',started_at=agent.p.now(),model=policy.model,
            request_attempt=1,automatic_retry=False)
        agent.p.save(agent.current()/'model_request_status.json',status)
        try:message=policy._complete(payload)
        except Exception as exc:
            from .api_policy import is_model_transport_error
            if is_model_transport_error(exc):
                agent.p.save(agent.current()/'model_request_status.json',dict(status,state='waiting_model',
                    seconds=time.monotonic()-started,error_type=type(exc).__name__,reason=str(exc),
                    decision_received=False,hardware_resubmitted=False))
            else:
                agent.p.save(agent.current()/'model_request_status.json',dict(status,state='failed',
                    seconds=time.monotonic()-started,error_type=type(exc).__name__))
            raise
        agent.p.save(agent.current()/'model_request_status.json',dict(status,state='received',
            seconds=time.monotonic()-started))
        if policy.last_generation and policy.last_generation.get('hit_output_limit'):raise ValueError('Extension model output truncated')
        calls=message.get('tool_calls',[])
        if len(calls)!=1 or calls[0]['function']['name']!='submit_extension_decision':raise ValueError('Expected one extension decision tool call')
        label=validate(agent,json.loads(calls[0]['function']['arguments']))
        _,item=pending(agent);folder=agent.current()/item['path']
        agent.p.save(folder/'model_proposal.json',dict(label=label,source='model',model=policy.model,
            observation_sha256=agent.p.sha256_json(agent.p.read(folder/'observation.json')),generation=policy.last_generation))
        return label
    finally:
        if own:policy.close()


def review(agent,label,source='human',model=None):
    from .storage import SessionLock
    session=agent.current()
    with SessionLock(session),SessionLock(agent.root):
        validate(agent,label,source=source);state,item=pending(agent);folder=session/item['path']
        agent.p.require_no_uncertain_tasks(session)
        if label['calibrated_parameters']:
            state['accepted_patches'].append(dict(attempt_id=item['id'],updates=label['calibrated_parameters'],
                core_step_count=len(agent.p.state(session)['completed_steps']),requires_independent_iq=True))
            from .full_route import RouteState
            core=agent.p.state(session);route=RouteState.from_dict(core['route'])
            updates=label['calibrated_parameters'];changed=set()
            if 'fread' in updates:changed.add('readout_frequency_hz')
            if set(updates)&{'ReadIn.power','ReadIn.ring_power','ReadIn.ring_length'}:changed.add('readout_amplitude')
            if set(updates)&{'PiGate.amp','PiGate.alpha','PiHalf.alpha','timing.z'}:changed.add('pi_amplitude')
            route.invalidate(changed);core['route']=route.to_dict()
            agent.p.save(session/'session.json',core)
        item.update(status='reviewed',label=label,source=source,model=model)
        agent.p.save(folder/'label.json',dict(label=label,source=source,model=model))
        agent.p.save(session/'extension_state.json',state)
        export_training(agent,state)
    return label


def export_training(agent,state):
    from .local_training_export import training_enabled
    if not training_enabled(agent.current()):return None
    session=agent.current();messages=[dict(role='system',content=SYSTEM)]
    reviewed=[item for item in state['attempts'] if item['status']=='reviewed']
    for index,item in enumerate(reviewed):
        folder=session/item['path'];a=agent.p.read(folder/'analysis.json');plan=agent.p.read(folder/'plan.json')
        summary={k:v for k,v in a.items() if k not in {'rows','reference_iq','benchmark'}}
        if 'benchmark' in a:summary['benchmark']={k:a['benchmark'].get(k) for k in ('fit_result','quality','note')}
        # Keep training inputs bounded like inference context.
        summary['candidates']=summary.get('candidates',[])[:8]
        summary['row_summaries']=[dict(bias=r['bias'],fit_result=r['analysis'].get('fit_result',{}),quality=r['analysis'].get('quality',{})) for r in a.get('rows',[]) if 'analysis' in r]
        messages.append(dict(role='user',content=json.dumps(dict(experiment=item['experiment'],scan=plan['scan'],analysis=summary),ensure_ascii=False,allow_nan=False)))
        call='extension_'+item['id']
        messages.append(dict(role='assistant',tool_calls=[dict(id=call,type='function',function=dict(name='submit_extension_decision',arguments=json.dumps(item['label'],ensure_ascii=False,allow_nan=False)))]))
        if index<len(reviewed)-1:
            messages.append(dict(role='tool',tool_call_id=call,content=json.dumps(dict(saved=True,source=item['source'],model=item.get('model'),updates_applied_to_future_requests=True,registry_written=False))))
    destination=agent.root/'training_data'/session.name/'extensions';destination.mkdir(parents=True,exist_ok=True)
    value=dict(messages=messages,tools=tools(),parallel_tool_calls=False)
    from .training_projection import write_export
    rows=[dict(record_id=i['id'],source=i.get('source'),model=i.get('model')) for i in reviewed]
    info=write_export(destination,[value],rows,archive_root=agent.root/'reports/history/backups/training-source-neutral-versions')
    agent.p.save(destination/'manifest.json',info)
    agent.p.save(destination/'provenance.json',dict(contract_version=VERSION,session=str(session),
        records=[dict(id=i['id'],source=i.get('source'),model=i.get('model')) for i in state['attempts'] if i['status']=='reviewed'],
        raw_arrays_in_training=False,legacy_training_modified=False))
