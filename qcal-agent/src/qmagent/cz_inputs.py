"""Current, source-bound SQ input qualification before fresh CZ acquisition."""
from copy import deepcopy
from pathlib import Path
import math
import os
import traceback
import uuid

from qcal_control import cz_workflow as workflow
from qcal_control.analysis import fit_phase
from qcal_control.idle_zz import fit_wrapped_phase_slope
from qcal_control.interlocks import require_idle
from qcal_control.storage import read_json,write_json,now

DELAYS=[float(i*8) for i in range(9)]+[73.,96.,128.,192.,256.,384.,512.]
AXES=[i*math.pi/4 for i in range(8)]


def frequency_passed(fit,coarse=False):
    small_residual=abs(fit['phase_slope_rad_per_ns'])+1.96*fit['slope_se_rad_per_ns']<=.001
    bounded=(coarse and fit.get('phase_excursion_upper95_rad',float('inf'))<=.5
             and fit.get('maximum_phase_se_rad',float('inf'))<=.10)
    return bool(small_residual and (fit['reduced_chi_squared']<=5. or bounded))


def frequency_shift(fit):
    shift=fit['phase_slope_rad_per_ns']/(2*math.pi)
    if fit['reduced_chi_squared']>5. or not math.isfinite(shift) or abs(shift)>.006:
        raise ValueError('Current frequency hypothesis is nonlinear or outside +/-6MHz maintenance window')
    return shift


def _frequency(analysis):
    if not analysis['complete'] or not analysis['population_interpretable']:
        raise ValueError('Current Ramsey requires complete data and separated fresh references')
    fits=[]
    for delay in DELAYS:
        rows=[r for r in analysis['rows'] if r.get('protocol')=='ramsey' and r['delay_ns']==delay]
        if len(rows)!=8:raise ValueError('Incomplete Ramsey phase axis')
        f=fit_phase([r['analysis_phase_rad'] for r in rows],[r['nominal_p1'] for r in rows],512)
        if not f['identifiable']:raise ValueError('Current frequency fringe not identifiable')
        fits.append(f)
    out=fit_wrapped_phase_slope(DELAYS,[f['phase_rad'] for f in fits],[f['phase_se_rad'] for f in fits])
    phases=out['unwrapped_phase_rad'];errors=[f['phase_se_rad'] for f in fits]
    out.update(phase_excursion_upper95_rad=max(abs(p-phases[0])+1.96*math.hypot(e,errors[0]) for p,e in zip(phases,errors)),
               minimum_visibility=min(f['visibility'] for f in fits),maximum_phase_se_rad=max(errors))
    return out


def qualify_pair(root,target,stop_path=None):
    """Called under the batch's exclusive worker lease; never resumes an uncertain task."""
    from .batch.run_cz_batch import source
    from qcal_control.cz_evidence import SCHEMA
    root=Path(root);folder=Path(target['round']);wf=folder/'workflow.json'
    receipt=folder/'inputs/current-sq-check.json'
    spec=read_json(wf);coarse=spec.get('acquisition_resolution')=='coarse';prefix=None
    if receipt.exists():
        saved=read_json(receipt)
        if saved.get('accepted') is True:return saved
        session=Path(saved.get('session',''));plan_path=session/'plan.json'
        if (coarse and saved.get('stage')=='ramsey-'+spec['qubits'][0] and plan_path.exists()
                and read_json(plan_path).get('workflow_context_id')==workflow.fingerprint(spec['context'])):
            _,run,_=workflow.verify_run(root,session)
            fit=_frequency(read_json(session/'analysis.json'))
            if run['status']!='completed' or not frequency_passed(fit,coarse=True):
                raise ValueError('Saved SQ result does not satisfy even bounded coarse phase requirements')
            index=1
            while (folder/f'inputs/sq-check-failed{index:03d}.json').exists():index+=1
            history=folder/f'inputs/sq-check-failed{index:03d}.json';receipt.rename(history)
            prefix=deepcopy(saved);prefix.update(status='running',accepted=False,continued_at=now(),
                coarse_phase_check='Bounded observed phase wander; strict linear-model failure preserved; no frequency change inferred',
                prior_failure_source=source(history))
            prefix['frequency_checks'][spec['qubits'][0]]=fit
            prefix.pop('error',None);prefix.pop('traceback',None)
        else:raise ValueError('Saved SQ qualification did not pass; do not replay its measurements')
    attempt_id=uuid.uuid4().hex[:8]
    if spec['runs']:raise ValueError('Current input qualification must precede all CZ model stages')
    ctx=deepcopy(spec['context']);patch=read_json(folder/'inputs/working-point-patch.json')
    base_freq={q:ctx['operating_point'][q]['f10'] for q in spec['qubits']}
    state=prefix or dict(status='running',accepted=False,pid=os.getpid(),started_at=now(),runs=[],frequency_checks={},
               scope='Fresh current SQ frequency/frame checks, frozen readout, no CZ or DC scan, no SQ33 restart or Registry writes')
    state['pid']=os.getpid()
    state['single_qubit_gate_fidelity_measured']=False
    state['qualification_scope']='Current references, bounded Ramsey phase and independent phase axes; Ramsey contrast is retained as a coherence diagnostic, not an SQ gate fidelity certificate'
    write_json(receipt,state)

    def execute(tag,context,wp,experiment,scan):
        if stop_path and Path(stop_path).exists():raise InterruptedError('User stop during current SQ qualification')
        require_idle(root,scan_legacy=True)
        diagnostic=root/'data/gate-calibrations'/f"{spec['coupler']}-sq-{spec['workflow_id']}-{attempt_id}-{tag}"
        current=workflow.create_workflow(root,spec['qubits'],spec['coupler'],deepcopy(context),round_directory=diagnostic)
        pp=diagnostic/'inputs/working-point-patch.json';write_json(pp,deepcopy(wp))
        prepared=workflow.prepare(root,current,experiment,scan,shots=512,working_point_patch=pp)
        state.update(session=prepared['session'],stage=tag,updated_at=now());write_json(receipt,state)
        workflow.execute_run(root,current,prepared['session'])
        directory,run,plan=workflow.verify_run(root,prepared['session'])
        if run['status']!='completed':raise ValueError('Incomplete native SQ input check; no replay')
        state['runs'].append(str(directory));write_json(receipt,state)
        return read_json(directory/'analysis.json'),directory,run,plan

    try:
        if prefix is None:
            _,directory,run,plan=execute('joint-iq',ctx,patch,'pair.iqraw',{})
            from qcal_control.cz_readout import fresh_binary_readout
            fresh=fresh_binary_readout(plan,run['records'],directory)
            state['fresh_readout']=fresh;write_json(receipt,state)
            if not fresh['readout_separated']:raise ValueError('Current joint SQ preparation/readout reference failed; CZ is not submitted')
        changed=False
        for q in spec['qubits']:
            if prefix is not None and q==spec['qubits'][0]:continue
            scan=dict(target=q,protocols=['ramsey'],delays_ns=DELAYS,phases_rad=AXES,control_states=[0])
            a,_,_,_=execute('ramsey-'+q,ctx,patch,'pair.coherence',scan)
            fit=_frequency(a);state['frequency_checks'][q]=fit;write_json(receipt,state)
            if not frequency_passed(fit,coarse=coarse):
                shift=frequency_shift(fit);changed=True
                for key in ('f10','f21'):
                    initial=ctx['operating_point'][q][key];value=initial+shift
                    ctx['operating_point'][q][key]=value
                    patch['changes'][q][key]=dict(value=value,bounds=[initial-.006,initial+.006])
        if changed:
            patch['sources'] += [source(Path(p)/'analysis.json') for p in state['runs']]
            for q in spec['qubits']:
                scan=dict(target=q,protocols=['ramsey'],delays_ns=DELAYS,phases_rad=AXES,control_states=[0])
                a,_,_,_=execute('frequency-check-'+q,ctx,patch,'pair.coherence',scan)
                fit=_frequency(a);state['frequency_checks'][q]=fit;write_json(receipt,state)
                if not frequency_passed(fit,coarse=coarse):raise ValueError('Independent current SQ frequency check failed; preserve result for targeted review')
        a,directory,_,_=execute('phase-measure',ctx,patch,'pair.phase_verify',dict(angles_rad=AXES))
        for q,check in a['phase_axis_check'].items():
            if not check['identifiable'] or abs(check['separation_error_rad'])>.2:
                raise ValueError('Current SQ axes unresolved; do not fabricate a software correction')
            correction=ctx['operating_point'][q]['PiHalf'].get('virtual_z_correction_rad',0.)+check['common_offset_rad']
            if abs(correction)>math.pi:raise ValueError('Current software frame correction outside [-pi,pi]')
            ctx['operating_point'][q]['PiHalf']['virtual_z_correction_rad']=correction
            patch['changes'][q]['PiHalf.virtual_z_correction_rad']=dict(value=correction,bounds=[-math.pi,math.pi])
        patch['sources'].append(source(directory/'analysis.json'))
        a,_,_,_=execute('phase-check',ctx,patch,'pair.phase_verify',dict(angles_rad=[x+math.pi/8 for x in AXES]))
        if not a['phase_convention_consistent']:raise ValueError('Independent current SQ frame verification failed')
        state.update(status='completed',accepted=True,finished_at=now(),
                     frequency_shifts_GHz={q:ctx['operating_point'][q]['f10']-base_freq[q] for q in spec['qubits']})
        write_json(receipt,state)
        patch['sources'] += [source(receipt)]+[source(Path(p)/'analysis.json') for p in state['runs']]
        if prefix is not None:patch['sources'].append(state['prior_failure_source'])
        patch['note']='Fresh independently checked current SQ frequency/frame; original amplitudes/readout retained; no DC change or historical gate acceptance'
        write_json(folder/'inputs/working-point-patch.json',patch)
        spec['context']=ctx;write_json(wf,spec)
        sources=[source(receipt),source(folder/'inputs/working-point-patch.json')]
        for key in workflow.PREREQUISITES:
            if key=='joint_readout':continue
            evidence=folder/f'inputs/prerequisite-{key}.json'
            write_json(evidence,dict(schema_version=SCHEMA,workflow_context_id=workflow.fingerprint(ctx),prerequisite=key,
                reviewer='Current SQ input qualification',note='Measured current SQ input checks plus frozen bounded exploratory context; not gate acceptance.',
                checks=[dict(name='Current SQ drive/frame independently checked; current CZ still required',passed=True)],sources=sources))
            workflow.accept_prerequisite(root,wf,key,evidence,'local input qualifier','New SQ input context; no CZ success inherited')
        return state
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed',accepted=False,
                     error=str(exc),traceback=traceback.format_exc(),updated_at=now())
        write_json(receipt,state)
        raise
