"""Local lqcs acquisition and durable review; never imports the lab config.py."""
from __future__ import annotations
from qcal_control.paths import project_file
import argparse
import copy
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys
import traceback
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'qcal-agent/src'), str(ROOT / 'qcal-training/build_dateset'),
                str(ROOT / 'qcal-training'), str(ROOT / 'qcal-control/src/qcal_control/lab')]
from build_dataset import (atomic_write_json as _save, sha256_json, build_training_record,
                           measurement_batch_id, collect_human_label)
from qmagent.full_route import RouteState
from qmagent.hardware_observation import analyze_hardware_observation
from qmagent.storage import SessionLock
from qcal_control.interlocks import HardwareTask
from finetune.dataset import read_record, training_example

TZ = timezone(timedelta(hours=8))
SAMPLE = ['', 'LQ', 'LQN36C10', '20261019_LQ']

def save(path, value):
    def encode(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    path=project_file(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8') as handle:
        json.dump(value,handle,default=encode,ensure_ascii=False,indent=2,allow_nan=False)
        handle.write('\n')
    # Windows readers can briefly hold a destination without FILE_SHARE_DELETE.
    # Retry only this atomic metadata rename, never a hardware acquisition.
    for retry in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if retry==19:
                raise
            time.sleep(.025*(retry+1))

def persist_point(directory,index,point,iq,*,native_task_id=None,parallel_transaction=None,native_frame_width=None):
    destination=directory/f'{index:05d}.npz'
    temporary=directory/f'{index:05d}.npz.tmp'
    with temporary.open('wb') as handle:
        np.savez_compressed(handle,iq=iq)
    temporary.replace(destination)
    provenance={} if native_task_id is None else dict(native_task_id=native_task_id)
    if parallel_transaction is not None:
        provenance.update(parallel_transaction=str(parallel_transaction),native_frame_width=native_frame_width)
    save(directory/f'{index:05d}.point.json',dict(index=index,role=point['role'],
        coordinates=point['coordinates'],raw_file=destination.name,
        raw_file_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        selected_window=-1,mean_iq=iq[:,-1,:].mean(axis=0).tolist(),shots=iq.shape[0],saved_at=now(),**provenance))

def load_saved_acquisition(directory):
    """Rebuild saved points for analysis; never submit or retry hardware tasks."""
    observation=read(directory/'observation_header.json')
    for path in sorted(directory.glob('*.point.json')):
        point=read(path)
        raw=directory/f"{point['index']:05d}.npz"
        if hashlib.sha256(raw.read_bytes()).hexdigest()!=point['raw_file_sha256']:
            raise ValueError(f'Raw point checksum mismatch: {raw}')
        with np.load(raw,allow_pickle=False) as archive:
            iq=archive['iq']
        observation['cloud_points'].append(dict(role=point['role'],coordinates=point['coordinates'],
                                                iq=iq[:,-1:,:].tolist()))
    expected=observation['acquisition_coverage']['expected_points']
    observation['acquisition_coverage']=dict(complete=len(observation['cloud_points'])==expected,
        expected_points=expected,saved_points=len(observation['cloud_points']))
    return observation

def now():
    return datetime.now(TZ).isoformat()

def read(path):
    return json.loads(project_file(path).read_text(encoding='utf-8'))

def event(directory, kind, **values):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(dict(time=now(), event=kind, **values), ensure_ascii=False) + '\n')
        handle.flush()

def state(directory):
    path = directory / 'session.json'
    from qmagent.full_route import new_local_route
    return read(path) if path.exists() else dict(route=new_local_route().to_dict(), completed_steps=[], attempts=[])

def require_no_uncertain_tasks(directory):
    from qcal_control.interlocks import require_idle
    require_idle(ROOT,session=directory)


def automatic_plots_enabled(directory):
    config=Path(directory)/'agent_config.json'
    return read(config).get('automatic_plots',False) if config.exists() else True

def plot(observation, analysis, destination):
    if observation['tool'] == 'sq.iqraw':
        import shutil
        from qmagent.iq_report import render_iq_report, analyze_iq, gates_equivalent
        if 'cloud_points' in observation:
            groups={point['role']:np.asarray(point['iq'])[:,-1,:]
                    for point in observation['cloud_points']}
            samples=np.concatenate([groups['reference_0'],groups['reference_1']])
            measurement=dict(i=samples[:,0].tolist(),q=samples[:,1].tolist(),
                prepared_state=[0]*len(groups['reference_0'])+[1]*len(groups['reference_1']))
        else:
            measurement=observation['measurement']
        recorded=analysis.get('acceptance',analysis.get('reference_iq'))
        thresholds=recorded.get('thresholds') if recorded is not None else None
        gate=analyze_iq(measurement,thresholds=thresholds)['gate']
        if recorded is not None and not gates_equivalent(gate,recorded):
            raise ValueError('IQ report gate differs from saved acquisition analysis')
        destination=Path(destination)
        report_dir=destination.parent/'iq_report'
        if report_dir.exists():
            report_dir=destination.parent/('iq_report_'+datetime.now(TZ).strftime('%Y%m%dT%H%M%S%f'))
        render_iq_report(measurement,report_dir,policy='reference',
            status='gate_passed' if gate['passed'] else 'gate_failed',
            step=int(destination.parent.name) if destination.parent.name.isdigit() else None,
            consecutive_passes=0,synthetic=observation.get('synthetic',True),thresholds=thresholds)
        save(report_dir/'source.json',dict(renderer='qmagent.iq_report.render_iq_report',
            selected_iq_window=-1,metadata=observation['metadata'],
            measurement_source='saved observation; no new acquisition',
            gate_matches_saved_analysis=recorded is not None))
        shutil.copy2(report_dir/'iq_report.png',destination)
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=3 if observation['tool']=='sq.spectroscopy' and 'measurement' in analysis.get('curve',{}) else 2
    fig, axes = plt.subplots(panels, 1, figsize=(9, 3.5*panels))
    if 'cloud_points' in observation:
        points = observation['cloud_points']
        if observation['tool'] in {'sq.s21_zpa2d','sq.s21_power2d'}:
            key='z_bias' if observation['tool']=='sq.s21_zpa2d' else 'readout_amplitude'
            signals=[point for point in points if point.get('role','signal')=='signal']
            frequencies=sorted({point['coordinates']['frequency_hz'] for point in signals})
            rows=sorted({point['coordinates'][key] for point in signals})
            z=np.full((len(rows),len(frequencies)),np.nan+1j*np.nan)
            for point in signals:
                mean=np.array(point['iq'])[:,-1,:].mean(axis=0)
                z[rows.index(point['coordinates'][key]),frequencies.index(point['coordinates']['frequency_hz'])]=complex(*mean)
            for ax,values,label in [(axes[0],abs(z),'Magnitude (receiver units)'),
                                     (axes[1],np.angle(z),'Phase (rad)')]:
                mesh=ax.pcolormesh(np.array(frequencies)/1e9,rows,values,shading='auto')
                axis_name='ReadIn.zpa' if key=='z_bias' else 'readout_amplitude'
                ax.set(xlabel='Readout frequency (GHz)',ylabel=f'{axis_name} (platform amplitude)')
                fig.colorbar(mesh,ax=ax,label=label)
            for row in analysis.get('row_candidates',[]):
                for candidate in row.get('candidates',[]):
                    axes[0].plot(candidate['frequency_hz']/1e9,row[key],
                                 'v' if candidate['kind']=='dip' else '^',color='white',markersize=4)
        elif observation['tool'] == 'sq.s21_df':
            curve=analysis.get('discrimination_curve',[])
            x=np.array([row['frequency_hz'] for row in curve])/1e9
            for prepared in (0,1):
                means=np.array([row[f'mean_{prepared}'] for row in curve])
                axes[0].plot(x,np.linalg.norm(means,axis=1),'.-',label=f'Nominal |{prepared}>')
            axes[0].set(xlabel='Readout frequency (GHz)',ylabel='Mean IQ magnitude (receiver units)')
            axes[0].legend()
            axes[1].errorbar(x,[row['heldout_accuracy'] for row in curve],
                yerr=[row['accuracy_standard_error'] for row in curve],fmt='.-',
                label='Held-out nominal assignment (includes SPAM)',capsize=2)
            axes[1].axhline(.5,color='gray',linestyle=':')
            selected=analysis.get('fit_result',{}).get('readout_frequency_hz')
            if selected is not None:
                for ax in axes:
                    ax.axvline(selected/1e9,color='tab:red',linestyle='--')
                axes[1].set_title(f'Candidate {selected/1e9:.7f} GHz; independent IQ validation required',fontsize=10)
            axes[1].set(xlabel='Readout frequency (GHz)',ylabel='Held-out assignment',ylim=(.45,1.02))
            axes[1].legend(fontsize=8)
        elif observation['tool'] == 'sq.iqraw':
            for p in points:
                a = np.array(p['iq'])[:, -1, :]
                axes[0].scatter(a[:, 0], a[:, 1], s=2, label=p['role'])
            axes[0].set(xlabel='I (receiver units)', ylabel='Q (receiver units)')
            axes[0].legend()
            classifier=analysis.get('acceptance',{}).get('classifier')
            if classifier:
                for point in points:
                    a=np.array(point['iq'])[:,-1,:]
                    axes[1].hist(a@np.array(classifier['axis']),bins=50,alpha=.5,label=point['role'])
                axes[1].axvline(classifier['threshold'],color='black',linestyle='--')
                axes[1].set(xlabel='IQ projection',ylabel='Shot count')
                axes[1].legend()
        elif observation['tool']=='sq.spectroscopy' and 'measurement' in analysis.get('curve',{}):
            curve=analysis['curve'];x=np.array(curve['sweep']['values'])/1e9
            axes[0].plot(x,curve['measurement']['i'],'.-',label='Nominal P(1), including SPAM')
            fit=analysis.get('fit_result',{})
            for candidate in fit.get('peak_candidates',[]):
                frequency=candidate['frequency_hz']/1e9
                axes[0].axvline(frequency,alpha=.5,linestyle='--')
                axes[0].annotate(f'{frequency:.6f} GHz',(frequency,.02),rotation=90,fontsize=8)
            if {'base','amplitude','frequency_hz','linewidth_hz'}<=set(fit):
                dense=np.linspace(x.min(),x.max(),1000)
                predicted=fit['base']+fit['amplitude']/(1+(2*(dense*1e9-fit['frequency_hz'])/fit['linewidth_hz'])**2)
                axes[0].plot(dense,predicted,'--',label=f"Single-peak fit R2={analysis.get('quality',{}).get('fit_r2',0):.3f}; review required")
            axes[0].set(xlabel='Drive frequency (GHz)',ylabel='Nominal P(1)',ylim=(-.05,1.05))
            axes[0].legend(fontsize=8)
            signals=[point for point in points if point.get('role','signal')=='signal']
            means=np.array([np.array(point['iq'])[:,-1,:].mean(axis=0) for point in signals])
            axes[1].plot(x,np.linalg.norm(means,axis=1),'.-')
            axes[1].set(xlabel='Drive frequency (GHz)',ylabel='Raw IQ magnitude (receiver units)')
            phase=np.unwrap(np.arctan2(means[:,1],means[:,0]))
            axes[2].plot(x,phase,'.-')
            axes[2].set(xlabel='Drive frequency (GHz)',ylabel='Raw IQ phase (rad)')
            from qmagent.spectroscopy_evidence import annotate_spectral_candidates
            annotate_spectral_candidates(axes[1:3],analysis.get('candidates',[]),x,np.linalg.norm(means,axis=1),phase)
        elif observation['tool']=='sq.spectroscopy':
            signals=[point for point in points if point.get('role','signal')=='signal']
            x=np.array([point['coordinates']['frequency_hz'] for point in signals])/1e9
            means=np.array([np.array(point['iq'])[:,-1,:].mean(axis=0) for point in signals])
            magnitude=np.linalg.norm(means,axis=1)
            axes[0].plot(x,magnitude,'.-')
            axes[0].set(xlabel='Drive frequency (GHz)',ylabel='Raw IQ magnitude (receiver units)')
            axes[1].plot(x,np.unwrap(np.arctan2(means[:,1],means[:,0])),'.-')
            axes[1].set(xlabel='Drive frequency (GHz)',ylabel='Raw IQ phase (rad)')
            from qmagent.spectroscopy_evidence import annotate_spectral_candidates
            annotate_spectral_candidates(axes,analysis.get('candidates',[]),x,magnitude,np.unwrap(np.arctan2(means[:,1],means[:,0])))
            axes[0].set_title('Nominal state references unusable: population not inferred',fontsize=10)
        elif analysis.get('ramsey_probe_curves'):
            for item in analysis['ramsey_probe_curves']:
                curve=item['quadratures'];x=curve['delay_us']
                coherence=np.asarray(curve['i'])+1j*np.asarray(curve['q'])
                coords=next(p['coordinates'] for p in points
                    if p.get('coordinates',{}).get('ramsey_probe_group')==item['probe_group'])
                offset=coords['drive_probe_offset_hz']/1e6
                program=coords['probe_programmed_detuning_mhz']
                label=(f'drive {offset:+g} MHz, ramp {program:+g} MHz' if offset
                       else f'phase ramp {program:+g} MHz')
                axes[0].plot(x,np.unwrap(np.angle(coherence)),'.-',label=label)
                axes[1].plot(x,np.abs(coherence),'.-',label=label)
            axes[0].set(xlabel='Delay (us)',ylabel='Unwrapped coherence phase (rad)')
            axes[1].set(xlabel='Delay (us)',ylabel='Coherence magnitude')
            axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
        elif analysis.get('quadratures'):
            curve=analysis['quadratures'];x=curve['delay_us']
            axes[0].plot(x,curve['i'],'.-',label='I quadrature')
            axes[0].plot(x,curve['q'],'.-',label='Q quadrature')
            axes[0].set(xlabel='Delay (us)',ylabel='Nominal coherence')
            axes[0].legend()
            axes[1].plot(x,np.hypot(curve['i'],curve['q']),'.-')
            axes[1].set(xlabel='Delay (us)',ylabel='Coherence magnitude')
        elif {'nominal_excited_probability','mean_iq_projection'} & analysis.get('curve',{}).keys():
            curve=analysis['curve']
            key='amplitude' if observation['tool']=='sq.piamp' else 'delay_us'
            x=curve[key]
            response_key='mean_iq_projection' if 'mean_iq_projection' in curve else 'nominal_excited_probability'
            axes[0].plot(x,curve[response_key],'.-')
            if response_key=='mean_iq_projection':
                axes[0].set(xlabel=key,ylabel='Mean IQ projection (not population)')
            else:axes[0].set(xlabel=key,ylabel='Nominal P(1) including SPAM',ylim=(-.05,1.05))
            signals=[point for point in points if point.get('role','signal')=='signal']
            means=np.array([np.array(point['iq'])[:,-1,:].mean(axis=0) for point in signals])
            axes[1].plot(x,np.linalg.norm(means,axis=1),'.-')
            axes[1].set(xlabel=key,ylabel='Raw IQ magnitude (receiver units)')
        else:
            signals = [p for p in points if p.get('role', 'signal') == 'signal']
            key = next(iter(signals[0]['coordinates']))
            x = [p['coordinates'][key] for p in signals]
            z = np.array([np.array(p['iq'])[:, -1, :].mean(axis=0) for p in signals])
            axes[0].plot(x, np.linalg.norm(z, axis=1), '.-')
            if key == 'frequency_hz':
                for candidate in analysis.get('candidates', []):
                    candidate_frequency=candidate.get('frequency_hz',candidate.get('drive_frequency_hz'))
                    if candidate_frequency is None:
                        continue
                    kind=candidate.get('kind','unknown')
                    color={'dip':'tab:green','peak':'tab:orange'}.get(kind,'tab:gray')
                    shape={'dip':'dip/valley','peak':'peak'}.get(kind,'unknown')
                    axes[0].axvline(candidate_frequency, color=color, alpha=.6, linestyle='--')
                    axes[0].annotate(candidate.get('candidate_id', '?')+' ['+shape+']',
                                     (candidate_frequency, float(np.linalg.norm(z, axis=1).min())),
                                     rotation=90, fontsize=7)
                for group in analysis.get('response_groups', []):
                    axes[0].axvline(group['frequency_hz'],color='tab:red',linestyle=':',
                                    label=f"{group['response_group_id']} {group['frequency_hz']/1e9:.9f} GHz (unconfirmed)")
                if analysis.get('response_groups'):
                    axes[0].legend(fontsize=8)
            axes[1].plot(x, np.unwrap(np.arctan2(z[:, 1], z[:, 0])), '.-')
            axes[1].set(xlabel=key, ylabel='Phase (rad)')
            axes[0].set_ylabel('Magnitude (receiver units)')
    else:
        x = observation['sweep'].get('values', [])
        z = np.array(observation['measurement']['i']) + 1j*np.array(observation['measurement']['q'])
        if z.ndim == 1 and len(x) == len(z):
            axes[0].plot(x, abs(z), '.-')
            axes[1].plot(x, np.unwrap(np.angle(z)), '.-')
            axes[1].set_xlabel(observation['sweep'].get('unit', 'scan'))
        else:
            axes[0].imshow(abs(z), aspect='auto', origin='lower')
        axes[0].set_ylabel('Magnitude (receiver units)')
        axes[1].set_ylabel('Phase (rad)')
    for ax in axes:
        ax.grid(alpha=.3)
    fig.suptitle(f"{observation['tool']} | {observation['metadata']['qubit_id']} | "
                 f"{observation.get('provenance', {}).get('source', 'unspecified')}")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)

def ingest(directory, observation, *, allow_pending=False):
    directory.mkdir(parents=True, exist_ok=True)
    s = state(directory)
    if any(a['status'] == 'pending_review' for a in s['attempts']) and not allow_pending:
        raise ValueError('Review the pending attempt before adding another acquisition')
    meta = observation['metadata']
    identity = [meta['device_id'], meta['qubit_id'], meta['session_id']]
    if s.get('identity', identity) != identity:
        raise ValueError('Session identity mismatch')
    s['identity'] = identity
    index = max((item['index'] for item in s['attempts']), default=0) + 1
    meta['step_index'] = index
    attempt = directory / 'attempts' / f'{index:04d}'
    attempt.mkdir(parents=True, exist_ok=False)
    save(attempt / 'observation.json', observation)
    route = RouteState.from_dict(s['route'])
    stage = route.stage_for(observation['tool'])
    item = dict(index=index, path=str(attempt.relative_to(directory)), stage_id=stage.stage_id,
                tool=observation['tool'], status='pending_review', created_at=now(),parameter_revision=route.parameter_revision)
    s['attempts'].append(item)
    save(directory / 'session.json', s)
    try:
        analysis = analyze_hardware_observation(observation)
    except Exception as exc:
        analysis = dict(fit_result={}, quality=dict(reliable=False, reason='analysis_error'), error=str(exc))
        event(directory, 'analysis_failed', attempt=index, error=str(exc))
    context=observation.get('provenance',{}).get('reference_context')
    if context:
        from qmagent.reference_context import annotate_analysis
        annotate_analysis(analysis,context,observation['tool'])
    if observation['tool']=='sq.iqraw':
        from qmagent.calibration_progress import add_progress_evidence
        add_progress_evidence(analysis,s,observation.get('current_parameters',{}),index)
        from qmagent.spectral_trials import add_cached_spectrum_options
        add_cached_spectrum_options(analysis,s,observation.get('current_parameters',{}))
    if observation.get('metadata',{}).get('saved_spectrum_review'):
        analysis['saved_spectrum_review']=observation['metadata']['saved_spectrum_review']
    save(attempt / 'analysis.json', analysis)
    if observation['tool']=='sq.s21_zpa2d':
        from qmagent.bias_response import add_s21_context
        actual_scans=[]
        for run in sorted((directory/'acquisitions').glob('*')):
            if not (run/'observation_header.json').is_file():continue
            header=read(run/'observation_header.json')
            if header.get('tool')!='sq.s21_zpa2d':continue
            sweep=header['sweep'];progress=read(run/'progress.json')
            actual_scans.append(dict(run_id=run.name,
                center_hz=sweep.get('frequency_center_hz',header['current_parameters']['readout_frequency_hz']),
                span_hz=sweep['frequency_span_hz'],
                zpa_min=sweep['zpa_center']-sweep['zpa_span']/2,zpa_max=sweep['zpa_center']+sweep['zpa_span']/2,
                complete=bool(progress.get('saved_points')==progress.get('expected_points') and progress.get('expected_points'))))
        reference_biases={}
        for saved_item in s['attempts']:
            if saved_item['tool']!='sq.s21':continue
            saved_obs_path=directory/saved_item['path']/'observation.json'
            if saved_obs_path.is_file():
                saved_parameters=read(saved_obs_path).get('current_parameters',{})
                if 'z_bias' in saved_parameters:reference_biases[str(saved_item['index'])]=saved_parameters['z_bias']
        add_s21_context(analysis,s['completed_steps'],observation.get('current_parameters',{}).get('readout_frequency_hz',0),actual_scans,reference_biases)
        save(attempt/'analysis.json',analysis)
    convention=analysis.get('frequency_refinement',{})
    if observation['tool']=='sq.ramsey_df' and convention.get('validated') and 'ramsey_probe_fits' in analysis:
        save(directory/'ramsey_phase_convention.json',convention|dict(
            evidence_observation_sha256=sha256_json(observation),evidence_attempt=item['path'],
            target=meta['qubit_id'],method='three measured Ramsey contrasts in one acquisition'))
    if automatic_plots_enabled(directory):
        try:
            plot(observation, analysis, attempt / 'plot.png')
        except Exception as exc:
            event(directory, 'plot_failed', attempt=index, error=str(exc))
    save(attempt / 'human_review.json', dict(calibration_success=None, calibrated_parameters={},
         calibration_reason='', next_action='', next_experiment='', next_experiment_parameters={}))
    event(directory, 'pending_human_review', attempt=index, raw_sha256=sha256_json(observation))
    print(attempt)
    return attempt

def ingest_auxiliary(directory, observation, run_dir):
    from .reference_context import annotate_analysis
    final_directory = directory / 'final_iq'
    status_path = final_directory / 'status.json'
    if status_path.exists():
        existing = read(status_path)
        if existing.get('status') == 'completed':
            return existing
        raise ValueError('Final IQ record already exists but is incomplete')
    final_directory.mkdir(parents=True, exist_ok=True)
    analysis = analyze_hardware_observation(observation)
    context = observation.get('provenance', {}).get('reference_context')
    if context:
        annotate_analysis(analysis, context, observation['tool'])
    save(final_directory / 'observation.json', observation)
    save(final_directory / 'analysis.json', analysis)
    try:
        plot(observation, analysis, final_directory / 'plot.png')
    except Exception as exc:
        event(directory, 'final_iq_plot_failed', error=repr(exc))
    result = dict(status='completed', tool=observation['tool'],
                  acquisition_path=str(run_dir), observation_path=str(final_directory / 'observation.json'),
                  analysis_path=str(final_directory / 'analysis.json'), completed_at=now())
    save(status_path, result)
    event(directory, 'final_iq_complete', acquisition_path=str(run_dir))
    return result

def review(directory, label_path=None, *, source=None, model=None, decision_system_prompt=None):
    with SessionLock(directory):
        s = state(directory)
        item = next(a for a in s['attempts'] if a['status'] == 'pending_review')
        attempt = directory / item['path']
        observation, analysis = read(attempt / 'observation.json'), read(attempt / 'analysis.json')
        source=source or observation.get('review_source','human')
        model=model or (observation.get('teacher_model') if source=='model' else None)
        if source not in {'human','model'} or (source=='model' and not (isinstance(model,str) and model.strip())):
            raise ValueError('Model decisions require an explicit model identity')
        label = read(label_path) if label_path else collect_human_label(item['tool'], physical=True)
        if observation.get('synthetic') and observation.get('review_source') == 'human':
            raise ValueError('Offline examples must use fixture/model provenance')
        route = RouteState.from_dict(s['route'])
        batch = measurement_batch_id(observation, sha256_json(observation))
        next_route = route.after_review(item['stage_id'], batch, label, observation.get('current_parameters', {}),reused_measurement=__import__('qmagent.saved_spectrum',fromlist=['is_review']).is_review(observation))
        # Acquisition identity remains immutable; review numbering follows the
        # current retained session after an explicit operator renumbering.
        review_observation=copy.deepcopy(observation)
        review_observation.setdefault('metadata',{})['step_index']=item['index']
        from qmagent.local_training_export import training_enabled
        record_path = None
        save(attempt / ('human_review.json' if source=='human' else 'model_review.json'), label)
        if training_enabled(directory):
            record = build_training_record(observation=review_observation, analysis=analysis, experiment=item['tool'],
                completed_steps=s['completed_steps'], human_label=label,
                raw_reference=str((attempt / 'observation.json').relative_to(directory)),
                raw_sha256=sha256_json(observation), recorded_at=datetime.fromisoformat(item['created_at']), route=route,
                system_prompt_override=decision_system_prompt)
            record['review_source']=source
            record['teacher_model']=model if source=='model' else None
            record['provenance']['review_source']=source
            record['provenance']['human_review_status']='completed' if source=='human' else 'not_human_reviewed'
            record_path = directory / ('dateset' if source=='human' else 'dataset_model') / (record['record_id'] + '.json')
            # Raw references are relative to each training JSON's parent.
            record['provenance']['raw_data_reference'] = '../' + record['provenance']['raw_data_reference']
            record['provenance']['raw_file_sha256'] = hashlib.sha256((attempt/'observation.json').read_bytes()).hexdigest()
            save(record_path, record)
            loaded = read_record(record_path)
            save(attempt / 'training_upload.json', training_example(loaded))
        item['status'] = 'reviewed'
        item['review_source']=source
        item['teacher_model']=model if source=='model' else None
        if record_path is not None:item['record'] = str(record_path.relative_to(directory))
        s['route'] = next_route.to_dict()
        s['completed_steps'].append(dict(step_index=item['index'], experiment=item['tool'],review_source=source,
            analysis_summary=analysis, acquisition_parameters=observation.get('current_parameters',{}),new_measurement=not __import__('qmagent.saved_spectrum',fromlist=['is_review']).is_review(observation), **label))
        save(directory / 'session.json', s)
        event(directory, source+'_review_committed', attempt=item['index'], next_action=label['next_action'],
              parameters_accepted=label['calibrated_parameters'], parameters_applied={})
        if record_path is not None:print(record_path)
        if label['next_action']=='finish':
            save(directory/'session_completion.json',dict(closed_at=now(),
                status='workflow_finished_not_independent_physical_certification',
                workflow=next_route.context(),review_source=source,teacher_model=model))
        if source=='human' and directory.resolve().is_relative_to((ROOT/'data').resolve()):
            from qmagent.local_training_export import export_saved_session,refresh_batch
            export_saved_session(ROOT,directory,'review_recorded')
            if source=='human':refresh_batch(ROOT,directory)

def lab_snapshot(qubit):
    import common
    import ray
    from lqcs.utils.registry_wrapper2 import RegistryWrapper
    common.connect()
    sample = RegistryWrapper(SAMPLE)
    active = list(sample['config'])
    # Keep the already configured amplifier biases. Swap only the target in a local copy.
    names = [qubit] + [name for name in active if name.startswith('impa_')]
    import sequencer
    reg = sequencer.Registry([sample[name].copy() | {'__name__': name} for name in names])
    return sample, reg, active

def acquire_s21(directory, qubit, start=None, stop=None, count=101, shots=1000, timeout=90):
    import common
    import ray
    from sequencer.circuit import Circuit
    from lqcs.dataking.run_experiment import run_circuits_remote
    directory.mkdir(parents=True, exist_ok=True)
    with SessionLock(directory), SessionLock(ROOT):
        require_no_uncertain_tasks(directory)
        s = state(directory)
        if any(a['status'] == 'pending_review' for a in s['attempts']):
            raise ValueError('Pending review: no new hardware acquisition submitted')
        _, reg, active = lab_snapshot(qubit)
        q = reg[qubit]
        center = q['fread']
        start = center-.01 if start is None else start
        stop = center+.01 if stop is None else stop
        if not (0 < start < stop < 20 and 5 <= count <= 1001 and 2 <= shots <= 10000):
            raise ValueError('Invalid frequency/count/shots')
        frequencies = np.linspace(start, stop, count)
        sid = s.get('identity', ['', '', directory.name])[2]
        obs = dict(tool='sq.s21', synthetic=False,
            metadata=dict(device_id='N36C10', qubit_id=qubit, session_id=sid),
            current_parameters=dict(readout_frequency_hz=center*1e9, drive_frequency_hz=q['f10']*1e9,
                                    pi_amplitude=q['PiGate']['amp']),
            acquisition=dict(shots=shots, backend='lqcs', iq_window=-1), cloud_points=[],
            provenance=dict(source='real_quantum_hardware', sample_path=SAMPLE, original_config=active,
                local_config=[d['__name__'] for d in reg], units=dict(frequency_native='GHz', frequency_payload='Hz'),
                note='Registry parameters are not updated; task waveform/bias settings still reach instruments'))
        run_dir = directory / 'acquisitions' / datetime.now(TZ).strftime('%Y%m%dT%H%M%S%f')
        run_dir.mkdir(parents=True)
        save(run_dir / 'request.json', dict(start_ghz=start, stop_ghz=stop, count=count, shots=shots,
             qubit=qubit, registry_snapshot=[copy.deepcopy(d) for d in reg], source_examples='local_lab copied from D:/lq/examples'))
        wiring = common.load_wiring()
        sideband = center-q['fc_read']
        c = Circuit()
        common.add_readout(c, reg, [qubit])
        task = None
        try:
            for index, frequency in enumerate(frequencies):
                if (run_dir/'STOP_REQUESTED').exists():
                    raise InterruptedError('User requested stop at the saved-point boundary')
                q['fread'] = float(frequency)
                q['fc_read'] = float(frequency-sideband)
                common.align_shared_hardware(reg, qubit, wiring)
                event(directory, 'submitting_point', index=index, frequency_ghz=float(frequency))
                with HardwareTask(ROOT,run_dir,index) as flight:
                    task = run_circuits_remote.options(max_retries=0,retry_exceptions=False).remote([c], reg=reg, stats=shots)
                    save(run_dir / 'inflight.json', dict(index=index, object_ref=task.hex(), frequency_ghz=float(frequency),
                         status='submitted; on timeout inspect task; never automatically resubmit'))
                    flight.submitted(task.hex())
                    result = ray.get(task, timeout=timeout)
                    flight.returned()
                    data = result[0]
                    iq = np.asarray(data[qubit], dtype=float)
                    if iq.ndim != 3 or iq.shape[0] != shots or iq.shape[2] != 2 or not np.isfinite(iq).all():
                        raise ValueError(f'Invalid hardware IQ shape: {iq.shape}')
                    np.savez_compressed(run_dir / f'{index:05d}.npz', iq=iq)
                    # The analyzer consumes window 0; explicitly select the lab's last window.
                    obs['cloud_points'].append(dict(role='signal', coordinates=dict(frequency_hz=float(frequency*1e9)),
                                                    iq=iq[:, -1:, :].tolist()))
                    obs['acquisition_coverage'] = dict(complete=False, expected_points=count, saved_points=index+1)
                    save(run_dir / 'observation.json', obs)
                    save(run_dir / 'inflight.json', dict(index=index, object_ref=task.hex(), status='saved'))
                print(f'{index+1}/{count}: {frequency:.9f} GHz', flush=True)
            obs['acquisition_coverage']['complete'] = True
            save(run_dir / 'observation.json', obs)
            event(directory, 'acquisition_complete', path=str(run_dir), points=count)
        except BaseException as exc:
            obs['acquisition_coverage'] = dict(complete=False, expected_points=count, saved_points=len(obs['cloud_points']))
            save(run_dir / 'observation.json', obs)
            save(run_dir / 'failure.json', dict(time=now(), error=repr(exc), traceback=traceback.format_exc(),
                 task_object_ref=task.hex() if task else None, auto_retry=False,
                 shutdown='No verified global shutdown API; inspect ServerControl before another run'))
            event(directory, 'acquisition_failed_or_uncertain', error=repr(exc), saved_points=len(obs['cloud_points']))
            if obs['cloud_points']:
                ingest(directory, obs)
            raise
        return ingest(directory, obs)

def prepare_plan(directory, tool, scan, qubit='q1_1', zpa_limits=None, effective_snapshot=None, auxiliary=False):
    from qcal_control.legacy_plan import build
    import sequencer
    snapshot_path=directory/'hardware_snapshot.json'
    if snapshot_path.exists():
        snapshot=read(snapshot_path)
    else:
        requests=sorted((directory/'acquisitions').glob('*/request.json'))
        prior=next((read(path) for path in requests if 'registry_snapshot' in read(path)),None)
        if prior is None:
            _,initial,active=lab_snapshot(qubit)
            native=[copy.deepcopy(d) for d in initial]
        else:
            native=prior['registry_snapshot']
            active=prior.get('original_config',[d['__name__'] for d in native])
        import common
        common.connect()
        snapshot=dict(registry_snapshot=native,original_config=active,sample_path=SAMPLE,
                      wiring=common.load_wiring(),captured_at=now(),
                      source='session initial acquisition snapshot; wiring captured once')
        save(snapshot_path,snapshot)
    if effective_snapshot is not None:snapshot=effective_snapshot
    reg=sequencer.Registry(copy.deepcopy(snapshot['registry_snapshot']))
    active=snapshot['original_config']
    s = state(directory)
    route = RouteState.from_dict(s['route'])
    if not auxiliary:
        route.stage_for(tool)
    updates = {}
    for step in ([] if effective_snapshot is not None else s['completed_steps']):
        updates.update(step['calibrated_parameters'])
    q = reg[qubit]
    mapping = {'readout_frequency_hz': ('fread', 1e-9), 'drive_frequency_hz': ('f10', 1e-9)}
    for key, (native, scale) in mapping.items():
        if key in updates:
            # Keep the IF used by the existing lab program.
            lo = 'fc_read' if native == 'fread' else 'fc'
            sideband = q[native]-q[lo]
            if native=='f10' and 'f21' in q:
                q['f21'] += updates[key]*scale-q[native]
            q[native] = updates[key]*scale
            q[lo] = q[native]-sideband
    for key, section in [('pi_amplitude','PiGate'),('pi_over_2_amplitude','PiHalf')]:
        if key in updates:
            q[section]['amp'] = updates[key]
    if 'z_bias' in updates:
        q['ReadIn']['zpa'] = updates['z_bias']
    points = build(tool, q, scan, zpa_limits)
    current = dict(readout_frequency_hz=q['fread']*1e9, drive_frequency_hz=q['f10']*1e9,
                   pi_amplitude=q['PiGate']['amp'], pi_over_2_amplitude=q['PiHalf']['amp'],
                   z_bias=q['ReadIn']['zpa'])
    plan = dict(tool=tool, qubit=qubit, sample_path=snapshot['sample_path'], original_config=active,
        wiring=snapshot['wiring'],hardware_snapshot_sha256=sha256_json(snapshot),
        route_sha256=sha256_json(s['route']),
        registry_snapshot=[copy.deepcopy(d) for d in reg], scan=scan, points=points,
        current_parameters=current, zpa_limits=zpa_limits, created_at=now(),
        expected_points=len(points), parameter_application='accepted updates applied to this request only; Registry unchanged')
    plan['stage_id']='final_iq' if auxiliary else route.stage_for(tool).stage_id
    if auxiliary:
        plan['auxiliary_final_iq'] = True
    directory.mkdir(parents=True, exist_ok=True)
    save(directory / 'prepared_plan.json', plan)
    print(f'Prepared {tool}: {len(points)} points; no hardware task submitted')
    return plan

def acquire_plan(directory, plan_path, shots=1000, timeout=90, *, point_executor=None, native_submit=None):
    import ray
    import sequencer
    import common
    from qcal_control.legacy_plan import compile_point
    from lqcs.dataking.run_experiment import run_sequences_remote
    plan = read(plan_path)
    if not 256 <= shots <= 10000:
        raise ValueError('Full-route analysis requires at least 256 shots per reference')
    directory.mkdir(parents=True, exist_ok=True)
    with SessionLock(directory), SessionLock(ROOT):
        require_no_uncertain_tasks(directory)
        s = state(directory)
        if plan.get('route_sha256') != sha256_json(s['route']):
            raise ValueError('Session changed since preparation; prepare a fresh plan')
        if any(a['status']=='pending_review' for a in s['attempts']):
            raise ValueError('Review pending acquisition before continuing')
        extension=bool(plan.get('extension_version'))
        if extension:
            from qmagent.local_extensions import VERSION
            if plan['extension_version']!=VERSION:raise ValueError('Unknown extension contract')
            extension_state=read(directory/'extension_state.json') if (directory/'extension_state.json').exists() else dict(version=VERSION,attempts=[],accepted_patches=[])
            if plan['extension_state_sha256']!=sha256_json(extension_state):raise ValueError('Stale extension plan')
            if any(a['status']=='pending_review' for a in extension_state['attempts']):raise ValueError('Review pending extension first')
        else:
            if plan.get('auxiliary_final_iq'):
                stage_id = plan.get('stage_id', 'final_iq')
            else:
                RouteState.from_dict(s['route']).stage_for(plan['tool'])
        common.connect()
        reg=sequencer.Registry(plan['registry_snapshot'])
        wiring=plan.get('wiring')
        if wiring is None:
            wiring=common.load_wiring()
        obs=dict(tool=plan['tool'],synthetic=False,
            metadata=dict(device_id='N36C10',qubit_id=plan['qubit'],session_id=s.get('identity',['','',directory.name])[2]),
            current_parameters=plan['current_parameters'],sweep=plan['scan'],acquisition=dict(shots=shots,backend='lqcs',iq_window=-1,
                excitation_variant=plan.get('excitation_variant','native default sequence'),
                calibration_target=plan.get('calibration_target'),stage_id=plan.get('stage_id')),
            provenance=dict(source='real_quantum_hardware',sample_path=plan['sample_path'],
                plan_sha256=sha256_json(plan),pulse_conventions='local sequencer; Ramsey sign and pulse phases require physical verification'),
            parameter_application=plan['parameter_application'],cloud_points=[])
        run_dir=directory/'acquisitions'/datetime.now(TZ).strftime('%Y%m%dT%H%M%S%f')
        run_dir.mkdir(parents=True)
        save(run_dir/'request.json',plan)
        obs['acquisition_coverage']=dict(complete=False,expected_points=len(plan['points']),saved_points=0)
        save(run_dir/'observation_header.json',obs)
        task=None
        try:
            for i,point in enumerate(plan['points']):
                if (run_dir/'STOP_REQUESTED').exists():
                    raise InterruptedError('User requested stop at the saved-point boundary')
                if point_executor is None:
                    seq,point_reg=compile_point(point,reg,plan['qubit'],wiring)
                    flight_context=HardwareTask(ROOT,run_dir,i)
                else:
                    flight_context=point_executor(plan=dict(plan,wiring=wiring),point=point,
                        run_dir=run_dir,index=i,shots=shots,timeout=timeout)
                with flight_context as flight:
                    if point_executor is None:
                        task=(native_submit(seq,point_reg,shots) if native_submit is not None else
                            run_sequences_remote.options(max_retries=0,retry_exceptions=False).remote([seq],reg=point_reg,stats=shots))
                        save(run_dir/'inflight.json',dict(index=i,object_ref=task.hex(),status='submitted; never auto-retry'))
                        flight.submitted(task.hex())
                        result=ray.get(task,timeout=timeout)
                        flight.returned()
                    else:
                        task=flight.task;result=flight.result
                    result=result[0]
                    iq=np.asarray(result[plan['qubit']],dtype=float)
                    if iq.ndim!=3 or iq.shape[0]!=shots or iq.shape[2]!=2 or not np.isfinite(iq).all():
                        raise ValueError('Malformed hardware IQ')
                    persist_point(run_dir,i,point,iq,native_task_id=task.hex(),
                        parallel_transaction=flight.transaction if point_executor is not None else None,
                        native_frame_width=flight.width if point_executor is not None else None)
                    obs['cloud_points'].append(dict(role=point['role'],coordinates=point['coordinates'],iq=iq[:,-1:,:].tolist()))
                    obs['acquisition_coverage']=dict(complete=False,expected_points=len(plan['points']),saved_points=i+1)
                    save(run_dir/'progress.json',dict(updated_at=now(),**obs['acquisition_coverage']))
                    marker=dict(index=i,object_ref=task.hex(),status='saved')
                    if point_executor is not None:
                        marker.update(parallel_transaction=flight.transaction,native_frame_width=flight.width)
                    save(run_dir/'inflight.json',marker)
                print(f"{i+1}/{len(plan['points'])}: {point['coordinates']}",flush=True)
            obs['acquisition_coverage']['complete']=True
            save(run_dir/'observation.json',obs)
            save(run_dir/'progress.json',dict(updated_at=now(),**obs['acquisition_coverage']))
            if extension:
                from qmagent.local_extensions import ingest as ingest_extension
                return ingest_extension(sys.modules[__name__],directory,plan,obs,run_dir)
            return ingest_auxiliary(directory, obs, run_dir) if plan.get('auxiliary_final_iq') else ingest(directory, obs)
        except BaseException as exc:
            obs['acquisition_coverage']=dict(complete=False,expected_points=len(plan['points']),saved_points=len(obs['cloud_points']))
            save(run_dir/'observation.json',obs)
            save(run_dir/'failure.json',dict(time=now(),error=repr(exc),traceback=traceback.format_exc(),
                task_object_ref=task.hex() if task else None,auto_retry=False))
            event(directory,'acquisition_failed_or_uncertain',error=repr(exc),saved_points=len(obs['cloud_points']))
            if obs['cloud_points']:
                if extension:
                    from qmagent.local_extensions import ingest as ingest_extension
                    if not (directory/'extensions'/run_dir.name).exists():
                        ingest_extension(sys.modules[__name__],directory,plan,obs,run_dir)
                else:
                    if plan.get('auxiliary_final_iq'):
                        ingest_auxiliary(directory, obs, run_dir)
                    else:
                        ingest(directory, obs)
            raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('s21'); p.add_argument('--session', type=Path, required=True)
    p.add_argument('--qubit', default='q1_1'); p.add_argument('--start-ghz', type=float)
    p.add_argument('--stop-ghz', type=float); p.add_argument('--points', type=int, default=101)
    p.add_argument('--shots', type=int, default=1000)
    p = sub.add_parser('ingest'); p.add_argument('payload', type=Path); p.add_argument('--session', type=Path, required=True)
    p = sub.add_parser('review'); p.add_argument('--session', type=Path, required=True); p.add_argument('--label', type=Path)
    p = sub.add_parser('status'); p.add_argument('--session', type=Path, required=True)
    p = sub.add_parser('prepare'); p.add_argument('--session',type=Path,required=True)
    p.add_argument('--tool',required=True);p.add_argument('--scan',default='{}')
    p.add_argument('--qubit',default='q1_1');p.add_argument('--zpa-limits',nargs=2,type=float)
    p = sub.add_parser('run-plan');p.add_argument('--session',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--shots',type=int,default=1000)
    args = parser.parse_args()
    if args.command == 's21':
        acquire_s21(args.session.resolve(), args.qubit, args.start_ghz, args.stop_ghz, args.points, args.shots)
    elif args.command == 'review':
        review(args.session.resolve(), args.label)
    elif args.command == 'ingest':
        args.session.mkdir(parents=True, exist_ok=True)
        with SessionLock(args.session):
            ingest(args.session, read(args.payload))
    elif args.command == 'prepare':
        prepare_plan(args.session.resolve(),args.tool,json.loads(args.scan),args.qubit,args.zpa_limits)
    elif args.command == 'run-plan':
        acquire_plan(args.session.resolve(),args.plan,args.shots)
    else:
        print(json.dumps(state(args.session), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc, SystemExit) or exc.code:
            event(ROOT / 'reports/diagnostics', 'command_failed', argv=sys.argv[1:], error=repr(exc),
                  traceback=traceback.format_exc())
        raise
