"""Explicit native execution, durable intent, zero automatic hardware retries."""
from pathlib import Path
import hashlib
import traceback
import numpy as np
from . import plans
from .interlocks import require_idle
from .analysis import joint_population, marginals, summarize
from .storage import RunStore, HardwareLock, read_json, write_json, now


_FRESH_REFERENCE_CZ_EXPERIMENTS={'pair.iqraw','pair.cz_diabatic_map','pair.cz_phase',
    'pair.cz_local_phase','pair.cz_validate','pair.cz_irb'}


def _native_analysis(raw,plan,devices,task_id):
    """Raw alignment is mandatory; a stale nominal classifier is not a CZ measurement."""
    shape=None
    for q in plan['qubits']:
        x=np.asarray(raw.get(q))
        if (x.ndim!=3 or x.shape[0]!=plan['shots'] or x.shape[1]<1 or x.shape[2]!=2
                or x.dtype.kind not in 'fiu' or not np.isfinite(x).all()):
            raise ValueError('malformed joint IQ or native shot count differs from request')
        if shape is not None and x.shape!=shape:raise ValueError('joint shot/window count mismatch')
        shape=x.shape
    try:
        population=joint_population(raw,plan['qubits'],{q:devices[q]['discriminator'] for q in plan['qubits']})
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        if plan['experiment'] not in _FRESH_REFERENCE_CZ_EXPERIMENTS:raise
        return dict(native_task_id=task_id,shots=plan['shots'],accepted_shape=True,
            nominal_registry_analysis_error=str(exc),fresh_classifier_required=True,
            population_source='pending_current_fresh_raw_references')
    return dict(joint=population,marginals=marginals(population),shots=population['shots'],
                native_task_id=task_id,accepted_shape=True)


def analyze_run(directory):
    store=RunStore(directory);s=store.verify();plan=read_json(store.path/'plan.json')
    out=summarize(plan,s['records'],store.path);write_json(store.path/'analysis.json',out)
    from .plotting import render
    render(plan,s['records'],store.path/'plot.png',store.path)
    return out


def execute(directory,backend,project_root,progress=print,*,executor=None):
    if executor is not None:
        from .cz_acquisition_bridge import execute as delegated_execute
        submit=getattr(executor,'submit_point',executor)
        return delegated_execute(directory,backend,project_root,submit_point=submit,progress=progress)
    store=RunStore(directory);s=store.verify()
    plan=read_json(store.path/'plan.json');snap=read_json(store.path/'snapshot.json')
    plans.validate(plan,snap['devices'])
    if (s['status']!='prepared' or s['inflight']
            or any((store.path/'acquisitions').glob('*.native-task.json'))):
        raise ValueError('run is not freshly prepared; inspect saved/uncertain task before any new acquisition')
    backend.authorize(plan)
    if plan['experiment']=='circuit.run' and plan.get('cz'):
        from .cz_acceptance import validate_profile
        validate_profile(project_root,backend.interface['cz_profiles'][plan['profile_name']],snap['devices'])
    root=Path(project_root);guard=root/'runtime/hardware_inflight.json';guard.parent.mkdir(exist_ok=True)
    with HardwareLock(root),HardwareLock(store.path):
        require_idle(root,scan_legacy=True)
        backend.connect()
        if 'analog_calibration' in plan:
            verify_analog=getattr(backend,'verify_analog_calibration',None)
            if not callable(verify_analog):raise ValueError('backend cannot verify declared analog calibration')
            check=verify_analog(plan['analog_calibration'])
            if not isinstance(check,dict) or check.get('verified') is not True:
                raise ValueError('backend did not verify declared analog calibration')
            write_json(store.path/'analog-calibration-check.json',check)
        compiled=[backend.compile_point(p,snap['devices'],snap['wiring'],plan['qubits'],
            plan.get('coupler') or plan.get('context_coupler') or (plan['cz']['coupler'] if plan.get('cz') else None)) for p in plan['points']]
        write_json(store.path/'preview.json',dict(compiled_points=len(compiled),points=[x[2] for x in compiled],hardware_submitted=False))
        import ray
        from lqcs.dataking.run_experiment import run_sequences_remote
        returned=False;index=None;task_id=None;task_receipt=None;task_receipt_persisted=False
        try:
            for point,(seq,reg,preview) in zip(plan['points'],compiled):
                index=point['index']
                returned=False;task_id=None;task_receipt=None;task_receipt_persisted=False
                if (store.path/'STOP_REQUESTED').exists() or (root/'STOP_REQUESTED').exists():
                    store.update(status='stopped',reason='STOP_REQUESTED before next point');return store.read()
                store.reserve_point(index)
                write_json(guard,dict(run=str(store.path),index=index,task_id=None,state='submission_pending',created_at=now()))
                returned=False
                task=run_sequences_remote.options(max_retries=0,retry_exceptions=False).remote(
                    [seq],reg=reg,stats=plan['shots'],correctZ=False,correctX=False)
                task_id=task.hex()
                task_receipt=str(Path('acquisitions')/f'{index:04d}.native-task.json')
                store.append_task_receipt(index,task_id)
                task_receipt_persisted=True
                store.start_task(index,task_id)
                write_json(guard,dict(run=str(store.path),index=index,task_id=task_id,state='submitted',created_at=now()))
                results=ray.get(task,timeout=float(backend.interface.get('point_timeout_s',120)))
                returned=True
                if not isinstance(results,(list,tuple)) or len(results)!=1 or not isinstance(results[0],dict):
                    write_json(store.path/'unexpected_result.json',dict(type=type(results).__name__,description=repr(results)[:2000]))
                    raise ValueError('native result must contain one sequence mapping')
                raw={q:np.asarray(v) for q,v in results[0].items()}
                try:
                    analysis=_native_analysis(raw,plan,snap['devices'],task_id)
                except Exception as exc:
                    analysis=dict(analysis_error=str(exc),native_task_id=task_id,accepted_shape=False)
                    store.commit_point(index,raw,analysis);guard.unlink(missing_ok=True)
                    raise ValueError('raw IQ saved; joint validation failed: '+str(exc)) from exc
                store.commit_point(index,raw,analysis);guard.unlink(missing_ok=True)
                progress(f"{plan['experiment']} {index+1}/{len(compiled)} saved: {store.path}")
            analyze_run(store.path);store.update(status='completed',completed_at=now(),calibration_status='needs_review')
        except BaseException as exc:
            terminal=isinstance(exc,ray.exceptions.RayTaskError)
            persistence_ok=True
            if terminal:
                returned=True
                try:store.update(terminal_task=store.read()['inflight'],inflight=None)
                except OSError as diagnostic:
                    persistence_ok=False;exc.add_note(f'Terminal task persistence failed: {diagnostic}')
            try:
                write_json(store.path/'failure.json',dict(exception_type=type(exc).__name__,
                    terminal_native_task=terminal,message=str(exc),index=index,task_id=task_id,
                    task_receipt=task_receipt,task_receipt_persisted=task_receipt_persisted))
            except OSError as diagnostic:
                persistence_ok=False;exc.add_note(f'Failure diagnostics persistence failed: {diagnostic}')
            try:store.fail(str(exc),uncertain=not returned and store.read()['inflight'] is not None)
            except OSError as diagnostic:
                persistence_ok=False;exc.add_note(f'Run failure state persistence failed: {diagnostic}')
            try:(store.path/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            except OSError as diagnostic:
                persistence_ok=False;exc.add_note(f'Exception traceback persistence failed: {diagnostic}')
            if returned and persistence_ok:guard.unlink(missing_ok=True)
            raise
    return store.read()
