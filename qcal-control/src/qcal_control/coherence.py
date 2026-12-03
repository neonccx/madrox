"""Fixed-readout, nominal-preparation coherence diagnostics; no T1/T2 fitting."""
from copy import deepcopy
import hashlib
import itertools
import math
from pathlib import Path

import numpy as np

from .gates import finite,lower_operations
from .cz_waveforms import NATIVE_CZ_REVISION
from .storage import read_json,write_json

EXPERIMENTS=('pair.coherence',)
PROTOCOLS=('relaxation','ramsey','hahn_x','hahn_y')
SCAN_KEYS={'pair.coherence':{'target','protocols','delays_ns','phases_rad','control_states'}}
REVISION='pair-coherence-fixed-readout-v1'


def _xy(q,gate='PiHalf',phase=0.):return dict(op='xy',qubit=q,gate=gate,phase_rad=phase)
def _wait(t):return dict(op='wait',duration_ns=t)


def build(experiment,qubits,scan,devices,shots=256,cz=None):
    if experiment not in EXPERIMENTS or cz is not None:raise ValueError('coherence is a no-CZ diagnostic')
    qs=tuple(qubits)
    if len(qs)!=2 or len(set(qs))!=2 or not set(qs)<=devices.keys():raise ValueError('two distinct known endpoints required')
    if type(shots) is not int or not 256<=shots<=1000:raise ValueError('shots must be an integer in [256,1000]')
    if not isinstance(scan,dict) or set(scan)-SCAN_KEYS[experiment]:raise ValueError('unknown coherence scan keys')
    target=scan.get('target');protocols=scan.get('protocols');controls=scan.get('control_states')
    if target not in qs:raise ValueError('explicit target must name an endpoint')
    if (not isinstance(protocols,(list,tuple)) or not protocols or any(p not in PROTOCOLS for p in protocols)
            or len(set(protocols))!=len(protocols)):raise ValueError('protocols must be a distinct nonempty subset')
    if (not isinstance(controls,(list,tuple)) or list(controls) not in ([0],[0,1])
            or any(type(v) is not int for v in controls)):raise ValueError('control_states must be [0] or [0,1]')
    values=scan.get('delays_ns')
    if not isinstance(values,(list,tuple)) or not 1<=len(values)<=512:raise ValueError('bounded nonempty delays_ns required')
    delays=[finite(v,'delay_ns') for v in values]
    if len(set(delays))!=len(delays) or any(not 0<=v<=12000 for v in delays):raise ValueError('distinct delays_ns must be in [0,12000]')
    phases=[]
    if any(p!='relaxation' for p in protocols) or 'phases_rad' in scan:
        values=scan.get('phases_rad')
        if not isinstance(values,(list,tuple)) or not 8<=len(values)<=512:raise ValueError('at least 8 phase angles required')
        phases=[finite(v,'analysis_phase_rad') for v in values]
        wrapped=np.mod(phases,2*math.pi)
        if any(abs((a-b+math.pi)%(2*math.pi)-math.pi)<1e-10 for i,a in enumerate(wrapped) for b in wrapped[:i]):
            raise ValueError('phase angles must be physically distinct')
        if np.linalg.matrix_rank(np.column_stack((np.ones(len(phases)),np.cos(phases),np.sin(phases))))<3:
            raise ValueError('phase angles are not identifiable')
    count=4+len(controls)*len(delays)*sum(1 if p=='relaxation' else len(phases) for p in protocols)
    if count>512:raise ValueError('coherence plan exceeds 512 point budget')
    other=next(q for q in qs if q!=target)
    control_slot=lower_operations([_xy(other,'PiGate')],devices)['duration_ns']
    points=[]
    def add(ops,**coordinates):points.append(dict(index=len(points),coordinates=coordinates,operations=ops))
    for bits in ('00','01','10','11'):
        add([_xy(q,'PiGate') for q,b in zip(qs,bits) if b=='1'],role='reference',prepared_bits=bits)
    for delay,protocol in itertools.product(delays,protocols):
        for beta,control in itertools.product([None] if protocol=='relaxation' else phases,controls):
            ops=[_xy(other,'PiGate')] if control else [_wait(control_slot)]
            if protocol=='relaxation':ops += [_xy(target,'PiGate'),_wait(delay)]
            else:
                ops.append(_xy(target))
                if protocol=='ramsey':ops.append(_wait(delay))
                else:ops += [_wait(delay/2),_xy(target,'PiGate',0. if protocol=='hahn_x' else math.pi/2),_wait(delay/2)]
                ops.append(_xy(target,phase=beta))
            add(ops,role='signal',target=target,protocol=protocol,control_state=control,
                delay_ns=delay,analysis_phase_rad=beta)
    # A strictly positive prefix keeps guard counts affine even for zero waits
    # and the empty |00> reference. Equal native IR ends fix the readout anchor.
    durations=[lower_operations([_wait(24.)]+p['operations'],devices)['duration_ns'] for p in points]
    anchor=max(durations)
    if anchor>80000:raise ValueError('coherence sequence exceeds 80000 ns duration budget')
    for point,duration in zip(points,durations):
        padding=24.+anchor-duration;point['operations'].insert(0,_wait(padding))
        ir=lower_operations(point['operations'],devices)
        centers=[e['start_ns']+finite(devices[target][e['gate']]['length'],'gate length')/2
                 for e in ir['events'] if e.get('qubit')==target and e['op']=='xy']
        if not math.isclose(ir['duration_ns'],anchor,abs_tol=1e-8,rel_tol=0):raise ValueError('fixed anchor construction failed')
        point['coordinates'].update(padding_ns=padding,native_ir_duration_ns=ir['duration_ns'],
            target_center_intervals_ns=np.diff(centers).tolist(),
            last_center_to_ir_anchor_ns=anchor-centers[-1] if centers else None)
    guard=lower_operations([],devices)['slot_guard_ns']
    return dict(schema_version=1,experiment=experiment,qubits=list(qs),scan=deepcopy(scan),shots=shots,cz=None,
        points=points,expected_points=len(points),total_shots=len(points)*shots,gate_verified=False,
        units=dict(phase='rad',time='ns',amplitude='platform amplitude'),compiler_revision=NATIVE_CZ_REVISION,
        protocol=REVISION,coherence_timing=dict(fixed_ir_duration_ns=anchor,minimum_prefix_ns=24.,
            anchor_scope='Common IR end; backend adds the same context-dependent native readout-isolation offset.',
            delay_scope=f'Nominal wait excludes finite 3L XY slots and {guard:g}ns guards; actual pulse-center intervals are saved per point.',
            **({'slot_guard_ns':guard} if guard!=24. else {}),
            pulse_center='Gaussian finite support midpoint = native anchor + L/2; timing.xy translates same-target centers equally.'))


def _raw(plan,record,directory,index):
    if directory is None:raise ValueError('saved raw IQ directory required')
    if type(record.get('index')) is not int or record['index']!=index:raise ValueError('ordered raw record indices required')
    base=Path(directory).resolve();path=(base/record['raw']).resolve()
    if not path.is_relative_to(base) or path.suffix!='.npz':raise ValueError('raw IQ path outside session')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record.get('sha256'):raise ValueError('raw IQ checksum missing or mismatched')
    with np.load(path,allow_pickle=False) as archive:arrays=[np.asarray(archive[q],float) for q in plan['qubits']]
    if (any(a.ndim!=3 or a.shape[0]!=plan['shots'] or a.shape[1]<1 or a.shape[2]!=2 or not np.isfinite(a).all() for a in arrays)
            or arrays[0].shape!=arrays[1].shape):raise ValueError('raw IQ shot/window/shape alignment invalid')
    return {q:a[:,-1,:] for q,a in zip(plan['qubits'],arrays)}


def _harmonic(rows,values,covariances):
    x=np.asarray([r['analysis_phase_rad'] for r in rows]);y=np.asarray(values,float)
    if y.ndim==1:y=y[:,None]
    design=np.column_stack((np.ones(len(x)),np.cos(x),np.sin(x)));weight=np.linalg.pinv(design)
    coef=weight@y;residual=y-design@coef;amplitude=float(np.linalg.norm(coef[1:]))
    scatter=residual.T@residual/max(1,len(x)-3)
    covariances=np.asarray(covariances,float)+scatter[None,:,:]
    if amplitude>1e-15:
        gradient=coef[1:]/amplitude
        influence=weight[1,:,None]*gradient[0]+weight[2,:,None]*gradient[1]
        variance=sum(float(v@c@v) for v,c in zip(influence,covariances))
    else:variance=sum(float((a*a+b*b)*np.trace(c)) for a,b,c in zip(weight[1],weight[2],covariances))
    se=math.sqrt(max(0.,variance))
    return dict(amplitude=amplitude,se=se,identifiable=bool(amplitude>3*se),
        offset=coef[0].tolist(),rmse=float(np.sqrt(np.mean(residual**2))))


def summarize(plan,records,directory=None):
    from .cz_readout import fresh_binary_populations
    from .analysis import marginals
    if len(records)>len(plan['points']):raise ValueError('more records than planned observations')
    fresh,populations=fresh_binary_populations(plan,records,directory)
    rows=[];raw_ok=True;native_ok=True;target=plan['scan']['target']
    for i,(point,record) in enumerate(zip(plan['points'],records)):
        row=dict(point['coordinates'],record_index=i)
        native=record.get('analysis',{})
        if native.get('accepted_shape') is False or native.get('analysis_error'):native_ok=False
        try:
            raw=_raw(plan,record,directory,i);values=raw[target]
            row.update(iq_mean=values.mean(axis=0).tolist(),iq_se=(values.std(axis=0,ddof=1)/math.sqrt(len(values))).tolist(),
                iq_mean_covariance=(np.cov(values,rowvar=False,ddof=1)/len(values)).tolist(),shots=len(values))
        except (OSError,ValueError,KeyError,TypeError) as exc:row['analysis_error']=str(exc);raw_ok=False
        rows.append(row)
    population_ok=bool(raw_ok and native_ok and fresh.get('readout_separated') and populations is not None)
    if population_ok:
        for row,population in zip(rows,populations):
            p=marginals(population)[target]
            row.update(nominal_p1=p,nominal_p1_se=math.sqrt(p*(1-p)/plan['shots']),
                classifier_source='same_batch_reference_first_half')
    complete=len(records)==len(plan['points']) and raw_ok and native_ok
    coherence=[];relaxation=[r for r in rows if r.get('protocol')=='relaxation' and 'iq_mean' in r]
    for protocol,control,delay in itertools.product(plan['scan']['protocols'],plan['scan']['control_states'],plan['scan']['delays_ns']):
        if protocol=='relaxation':continue
        group=[r for r in rows if r.get('protocol')==protocol and r.get('control_state')==control and r.get('delay_ns')==delay]
        item=dict(protocol=protocol,control_state=control,delay_ns=delay,fringe_amplitude=None,fringe_amplitude_se=None,
            raw_iq_fringe_amplitude=None,raw_iq_fringe_amplitude_se=None,complete_axis=len(group)==len(plan['scan']['phases_rad']),
            identifiable=False)
        if item['complete_axis'] and all('iq_mean' in r for r in group):
            fit=_harmonic(group,[r['iq_mean'] for r in group],[r['iq_mean_covariance'] for r in group])
            item.update(raw_iq_fringe_amplitude=fit['amplitude'],raw_iq_fringe_amplitude_se=fit['se'],raw_iq_identifiable=fit['identifiable'])
            if population_ok:
                fit=_harmonic(group,[r['nominal_p1'] for r in group],[[[r['nominal_p1_se']**2]] for r in group])
                item.update(fringe_amplitude=fit['amplitude'],fringe_amplitude_se=fit['se'],identifiable=fit['identifiable'],
                    nominal_offset=fit['offset'][0],nominal_fit_rmse=fit['rmse'])
        coherence.append(item)
    return dict(experiment=plan['experiment'],qubits=plan['qubits'],protocol=REVISION,
        complete=complete,completed_points=len(records),expected_points=len(plan['points']),
        status='incomplete' if not complete else 'characterized' if population_ok else 'needs_review',
        gate_verified=False,gate_fidelity_measured=False,decay_times_fitted=False,population_interpretable=population_ok,
        readout_correction_applied=False,metrics=dict(fresh_readout=fresh,coherence=coherence,relaxation=relaxation,
            coherence_timing=plan['coherence_timing']),rows=rows,
        caveats=['Nominal binary populations include preparation and readout SPAM; they are not true P1 or gate fidelity.',
            'When same-batch fresh references fail, only receiver-unit raw IQ observations are interpretable; no P1 is emitted.',
            f'Nominal wait is not pulse-center separation: finite Gaussian slots and {plan["coherence_timing"].get("slot_guard_ns",24.):g}ns guards remain, with fixed final readout anchor.',
            'Fringe errors include mean sampling plus residual scatter, excluding shared classifier uncertainty and between-task drift.',
            'No T1/T2 exponential fit or parameter update is performed; conditioned branches can include control relaxation and residual coupling.'])


def render(plan,records,destination,directory=None):
    if not records:return dict(rendered=False,reason='No saved observations; no substitute figure generated')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .provenance import acquisition_origin
    report=summarize(plan,records,directory);population=report['population_interpretable']
    state={'records':records};interface={}
    if directory is not None:
        for name,value in (('run.json',state),('interface.json',interface)):
            path=Path(directory)/name
            if path.is_file():value.update(read_json(path))
    origin=acquisition_origin(plan,state,interface)
    prefix='SYNTHETIC TEST DATA | ' if origin=='synthetic' else 'UNVERIFIED ORIGIN | ' if origin!='real' else ''
    protocols=plan['scan']['protocols'];destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    panels=[]
    with plt.rc_context({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,len(protocols),figsize=(4*len(protocols),3.7),squeeze=False,layout='constrained')
        try:
            for ax,protocol in zip(axes[0],protocols):
                panel=dict(protocol=protocol,xlabel='Nominal free delay (ns)',quantity='nominal_p1' if population else 'raw_iq_mean',series=[])
                if protocol!='relaxation':panel['quantity']='nominal_fringe_amplitude' if population else 'raw_iq_fringe_amplitude'
                for control in plan['scan']['control_states']:
                    source=report['metrics']['relaxation' if protocol=='relaxation' else 'coherence']
                    group=sorted([r for r in source if r.get('protocol')==protocol and r['control_state']==control],key=lambda r:r['delay_ns'])
                    fields=[('nominal_p1','nominal_p1_se','Nominal P(1)')] if population else [('iq_mean','iq_se','I'),('iq_mean','iq_se','Q')]
                    if protocol!='relaxation':fields=[('fringe_amplitude','fringe_amplitude_se','Nominal fringe amplitude')] if population else [('raw_iq_fringe_amplitude','raw_iq_fringe_amplitude_se','Raw IQ fringe amplitude')]
                    for component,(value_key,se_key,label) in enumerate(fields):
                        usable=[r for r in group if r.get(value_key) is not None]
                        x=[r['delay_ns'] for r in usable]
                        y=[r[value_key][component] if protocol=='relaxation' and not population else r[value_key] for r in usable]
                        se=[r[se_key][component] if protocol=='relaxation' and not population else r[se_key] for r in usable]
                        if usable:ax.errorbar(x,y,yerr=se,fmt='o-',ms=4,capsize=2,lw=.8,label=f'Control {control}: {label}')
                        panel['series'].append(dict(control_state=control,component=label,x_ns=x,value=y,se=se))
                ax.set(xlabel=panel['xlabel'],ylabel='Nominal probability / amplitude (SPAM)' if population else 'Receiver IQ units',title=protocol)
                if any(s['x_ns'] for s in panel['series']):ax.legend(fontsize=7)
                else:ax.text(.5,.5,'No validated saved observations',transform=ax.transAxes,ha='center')
                panels.append(panel)
            fig.suptitle(prefix+'Fixed-readout coherence diagnostic | '+plan['scan']['target'])
            fig.supxlabel(f'{len(records)}/{len(plan["points"])} points | '+('Fresh nominal readout; includes SPAM' if population else 'READOUT NEEDS REVIEW: RAW IQ ONLY')+' | No T1/T2 fit',fontsize=8)
            paths={}
            for suffix in ('.png','.svg','.pdf'):
                path=destination.with_suffix(suffix);fig.savefig(path,dpi=240);paths[suffix[1:]]=str(path)
            write_json(destination.with_suffix('.figure.json'),dict(experiment=plan['experiment'],data_origin=origin,
                complete=report['complete'],status=report['status'],population_interpretable=population,
                gate_verified=False,decay_times_fitted=False,panels=panels,coherence_timing=plan['coherence_timing']))
            return dict(rendered=True,**paths,panels=panels)
        finally:plt.close(fig)
