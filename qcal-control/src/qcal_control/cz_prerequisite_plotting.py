"""Measured physical-coordinate figures for CZ prerequisite diagnostics.

Saved mean IQ and matched native controls only. No invented points, hardware
updates, state-|2> probabilities or isolated gate-fidelity interpretation.
"""
from collections import defaultdict
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .cz_prerequisite_analysis import summarize
from .storage import read_json, write_json
from .provenance import acquisition_origin

BLUE, GOLD, TEAL, GREY = '#3973a6', '#c59242', '#31887d', '#8b929b'


def _groups(rows, keys):
    result=defaultdict(list)
    for row in rows:result[tuple(row.get(key) for key in keys)].append(row)
    return list(result.items())


def _empty(ax, text='No complete matched observations'):
    ax.text(.5,.5,text,ha='center',va='center',transform=ax.transAxes,color='#627583',fontsize=9)


def _f12_jobs(report, panels):
    jobs=[]
    for key,group in _groups(report['metrics'].get('f12_response',[]),('target','z_amplitude')):
        target,z=key;rows=sorted([r for r in group if r['complete_controls']],key=lambda r:r['frequency_hz'])
        fit=next((r for r in report['metrics']['f12_slices'] if r['target']==target and r['z_amplitude']==z),{})
        def did(ax,rows=rows,fit=fit,target=target,z=z):
            x=np.array([r['frequency_hz']/1e9 for r in rows]);y=[r['displacement'] for r in rows]
            error=[r['displacement_se'] for r in rows]
            if rows:ax.errorbar(x,y,yerr=error,fmt='o',color=BLUE,ms=4,lw=.9,capsize=2,label='2-D IQ DID magnitude')
            else:_empty(ax)
            model=fit.get('fitted_response')
            if fit.get('identifiable') and model and len(x)>1:
                grid=np.linspace(min(x),max(x),240);u=(grid*1e9-model['frequency_origin_hz'])/model['frequency_span_hz']
                center=(model['frequency_hz']-model['frequency_origin_hz'])/model['frequency_span_hz']
                width=model['fwhm_hz']/(2*model['frequency_span_hz'])
                predicted=model['baseline']+model['slope']*(u-.5)+model['amplitude']/(1+((u-center)/width)**2)
                ax.plot(grid,predicted,color=TEAL,lw=1.2,label='Empirical candidate fit')
            ax.set(xlabel='Probe frequency (GHz)',ylabel='IQ DID magnitude (receiver units)',title=f'{target}: gate-window Z = {z:g}')
            if rows:ax.legend(fontsize=8)
            flags=fit.get('flags',{});failed=[key for key,value in flags.items() if not value]
            ax.text(.02,.98,'Candidate only' if fit.get('identifiable') else 'Not identifiable: '+', '.join(failed),
                transform=ax.transAxes,va='top',fontsize=7,color='#627583',wrap=True)
            panels.append(dict(kind='f12_did',target=target,z_amplitude=z,xlabel='Probe frequency (GHz)',
                ylabel='IQ DID magnitude (receiver units)',sample_count=len(rows),error_bars='1 SE of independent raw-IQ task means, delta method for magnitude',
                flags=flags,missing_controls=len(group)-len(rows),x_ghz=x.tolist(),value=y,se=error))
        def controls(ax,rows=rows,target=target,z=z):
            for state,color in [('1',BLUE),('0',GOLD)]:
                if rows:
                    ax.errorbar([r['frequency_hz']/1e9 for r in rows],
                        [r['preparation_response'][state]['displacement'] for r in rows],
                        yerr=[r['preparation_response'][state]['displacement_se'] for r in rows],
                        fmt='o',ms=3.7,lw=.8,capsize=2,color=color,label=f'Prep |{state}>: probe on - off')
            ax.set(xlabel='Probe frequency (GHz)',ylabel='2-D IQ on/off shift (receiver units)',
                   title=f'{target}, Z={z:g}: preparation-matched controls')
            if rows:ax.legend(fontsize=8)
            else:_empty(ax)
            panels.append(dict(kind='f12_controls',target=target,z_amplitude=z,xlabel='Probe frequency (GHz)',
                sample_count=len(rows)*2,error_bars='1 SE from summed on/off mean-IQ covariances',
                controls=['prep1 probe on/off','prep0 probe on/off']))
        jobs.extend((did,controls))
    return jobs


def _exchange_jobs(report, panels):
    estimates=report['metrics'].get('exchange_candidates',[]);jobs=[]
    for key,group in _groups(estimates,('target','amplitude')):
        target,amplitude=key;rows=sorted([r for r in group if r['exchange_contrast'] is not None],key=lambda r:r['duration_ns'])
        def population(ax,rows=rows,target=target,amplitude=amplitude):
            for enabled,color,label in [(True,BLUE,'Coupler on'),(False,GOLD,'Coupler off')]:
                signals=[r for r in report['rows'] if r.get('role')=='signal' and not r.get('analysis_error') and
                    r.get('target')==target and r.get('amplitude')==amplitude and r.get('coupler_enabled') is enabled and
                    'nominal_p1' in r]
                signals=sorted(signals,key=lambda r:r['duration_ns'])
                if signals:ax.errorbar([r['duration_ns'] for r in signals],[r['nominal_p1'] for r in signals],
                    yerr=[r['nominal_p1_se'] for r in signals],fmt='o',ms=4,lw=.9,capsize=2,color=color,label=label)
            ax.set(xlabel='Coupler total support (ns)',ylabel=f'Nominal P(1), {target}',ylim=(-.05,1.05),
                   title=f'{target}: coupler Z = {amplitude:g}; qubit Z off')
            if rows:ax.legend(fontsize=8)
            else:_empty(ax)
            panels.append(dict(kind='exchange_controls',target=target,amplitude=amplitude,xlabel='Coupler total support (ns)',
                sample_count=2*len(rows),error_bars='Binomial standard error; Wilson intervals retained in analysis',
                controls=['coupler on','coupler off']))
        def contrast(ax,rows=rows,target=target,amplitude=amplitude):
            if rows:ax.errorbar([r['duration_ns'] for r in rows],[r['exchange_contrast'] for r in rows],
                yerr=[r['exchange_contrast_se'] for r in rows],fmt='o',color=TEAL,ms=4,lw=.9,capsize=2)
            else:_empty(ax)
            ax.axhline(0,color='#ccd4da',lw=.8)
            ax.set(xlabel='Coupler total support (ns)',ylabel='Nominal P(1): off - on',
                   title=f'{target}, Z={amplitude:g}: matched excitation loss')
            panels.append(dict(kind='exchange_contrast',target=target,amplitude=amplitude,xlabel='Coupler total support (ns)',
                sample_count=len(rows),error_bars='Quadrature sum of matched on/off binomial SE',
                value=[r['exchange_contrast'] for r in rows],identifiable=[r['identifiable'] for r in rows]))
        jobs.extend((population,contrast))
    return jobs


def _timing_jobs(report,panels):
    jobs=[];fields=('target','amplitude','duration_ns','qubit_z_amplitude')
    for key,group in _groups(report['metrics'].get('timing_response',[]),fields):
        target,amplitude,duration,z=key;rows=sorted([r for r in group if r['complete_controls']],key=lambda r:r['offset_ns'])
        fit=next((r for r in report['metrics']['timing_overlap'] if tuple(r.get(k) for k in fields)==key),{})
        def controls(ax,rows=rows,target=target,amplitude=amplitude,z=z):
            for key,color,label in [('both',BLUE,'Coupler + qubit Z'),('coupler_only',GOLD,'Coupler only'),('qubit_z_only',GREY,'Qubit Z only')]:
                if rows:ax.errorbar([r['offset_ns'] for r in rows],[r['controls'][key]['nominal_p1'] for r in rows],
                    yerr=[r['controls'][key]['nominal_p1_se'] for r in rows],fmt='o',ms=3.5,lw=.8,capsize=1.5,color=color,label=label)
            ax.set(xlabel='Coupler start - qubit-Z start (ns)',ylabel=f'Nominal P(1), {target}',ylim=(-.05,1.05),
                title=f'{target}: coupler Z={amplitude:g}, qubit Z={z:g}')
            if rows:ax.legend(fontsize=8)
            else:_empty(ax)
            panels.append(dict(kind='timing_controls',target=target,xlabel='Coupler start - qubit-Z start (ns)',
                sample_count=len(rows)*3,error_bars='Binomial standard error per matched task',
                controls=['coupler + qubit Z','coupler only','qubit Z only']))
        def overlap(ax,rows=rows,target=target,fit=fit):
            if rows:ax.errorbar([r['offset_ns'] for r in rows],[r['interaction_difference'] for r in rows],
                yerr=[r['interaction_se'] for r in rows],fmt='o',ms=4,color=TEAL,lw=.9,capsize=2)
            else:_empty(ax)
            ax.axhline(0,color='#ccd4da',lw=.8)
            ax.set(xlabel='Coupler start - qubit-Z start (ns)',ylabel='Control-subtracted nominal P(1) change',
                   title=f'{target}: detuning overlap diagnostic')
            if fit.get('identifiable'):
                ax.axvspan(fit['left_edge_ns'],fit['right_edge_ns'],color=TEAL,alpha=.08)
                ax.axvline(fit['diagnostic_overlap_center_ns'],color=TEAL,lw=1,ls='--',
                    label=f'Diagnostic center {fit["diagnostic_overlap_center_ns"]:.1f} ± {fit["center_se_ns"]:.1f} ns')
                ax.legend(fontsize=8)
            else:
                failed=[k for k,v in fit.get('flags',{}).items() if not v]
                ax.text(.02,.98,'No center: '+', '.join(failed),transform=ax.transAxes,va='top',fontsize=7,color='#627583',wrap=True)
            panels.append(dict(kind='timing_overlap',target=target,xlabel='Coupler start - qubit-Z start (ns)',sample_count=len(rows),
                error_bars='Quadrature sum of matched-control sampling SE; systematic drift excluded',
                identifiable=fit.get('identifiable',False),diagnostic_overlap_center_ns=fit.get('diagnostic_overlap_center_ns'),
                flags=fit.get('flags',{})))
        jobs.extend((controls,overlap))
    return jobs



def _acquisition_origin(plan,records,directory):
    state={};interface={}
    if directory is not None:
        base=Path(directory).resolve()
        for name in ('run.json','interface.json'):
            path=(base/name).resolve()
            if path.parent!=base:continue
            try:value=read_json(path)
            except (OSError,ValueError):continue
            if not isinstance(value,dict):continue
            if name=='run.json':state=value
            else:interface=value
    state=dict(state,records=records)
    return acquisition_origin(plan,state,interface)


def render(plan,records,destination,directory=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=summarize(plan,records,directory);panels=[]
    builders={'pair.f12_spectroscopy':_f12_jobs,'pair.coupler_exchange':_exchange_jobs,'pair.coupler_timing':_timing_jobs}
    jobs=builders[plan['experiment']](report,panels)
    if not jobs:
        return dict(rendered=False,reason='No saved signal groups; no substitute figure generated')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    style={'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,
        'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,
        'axes.labelcolor':'#344252','xtick.color':'#526171','ytick.color':'#526171','savefig.facecolor':'white'}
    columns=min(2,len(jobs));nrows=math.ceil(len(jobs)/columns)
    origin=_acquisition_origin(plan,records,directory)
    with plt.rc_context(style):
        fig,axes=plt.subplots(nrows,columns,figsize=(6.0*columns,3.6*nrows+1.05),squeeze=False,layout='constrained')
        try:
            for job,ax in zip(jobs,axes.flat):job(ax)
            for ax in list(axes.flat)[len(jobs):]:ax.set_visible(False)
            prefix={'synthetic':'SYNTHETIC TEST DATA | ','real':'MEASURED DATA | '}.get(origin,'PROVENANCE UNVERIFIED | ')
            fig.suptitle(prefix+plan['experiment']+' | '+' / '.join(plan['qubits']),fontsize=12,fontweight='bold')
            coverage=f'{len(records)}/{len(plan["points"])} saved points'
            if not report['complete']:coverage='PARTIAL / INVALID ACQUISITION | '+coverage
            boundary='Nominal controls include SPAM; response is not state-|2> population and not gate fidelity.'
            if plan['experiment']=='pair.coupler_timing':boundary+=' Positive offset: coupler later; center is not an absolute cable delay.'
            fig.supxlabel(coverage+'\n'+boundary,fontsize=8,color='#526171')
            fig.canvas.draw()
            geometry=[dict(panel=i,bounds_inches=[float(v) for v in ax.get_window_extent().transformed(
                fig.dpi_scale_trans.inverted()).bounds]) for i,ax in enumerate(axes.flat) if ax.get_visible()]
            paths={}
            with tempfile.TemporaryDirectory(prefix='.prerequisite-figure-',dir=destination.parent) as temporary:
                for suffix in ('.png','.svg','.pdf'):
                    path=destination.with_suffix(suffix);temp=Path(temporary)/('figure'+suffix)
                    fig.savefig(temp,dpi=300);os.replace(temp,path);paths[suffix[1:]]=str(path)
            write_json(destination.with_suffix('.figure.json'),dict(schema_version=1,experiment=plan['experiment'],
                data_origin=origin,declared_data_origin=plan.get('data_origin'),recorded_points=len(records),planned_points=len(plan['points']),
                complete=report['complete'],status=report['status'],gate_verified=False,panels=panels,layout=geometry,
                missing_data='Only complete matched control sets contribute contrasts; no missing values are imputed.',
                uncertainty_scope='Sampling within tasks only; shared classifier estimation and between-task drift excluded'))
            return dict(rendered=True,**paths,panels=panels)
        finally:plt.close(fig)
