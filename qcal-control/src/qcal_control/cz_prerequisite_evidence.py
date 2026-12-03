"""Hash-bound handoff from measured exchange response to timing diagnostics."""
from pathlib import Path
import hashlib
import math
from .storage import read_json


def exchange_source(root, plan, expected=None):
    from .cz_workflow import verify_run
    root=Path(root).resolve();source=Path(plan['scan']['source_run'])
    if not source.is_absolute():source=root/'data/gate-calibrations'/source
    source=source.resolve()
    if not source.is_relative_to(root/'data/gate-calibrations') or not source.is_dir():
        raise ValueError('exchange source must be an existing native gate session')
    directory,state,source_plan=verify_run(root,source)
    interface=read_json(source/'interface.json')
    from .provenance import acquisition_origin
    if (state['status']!='completed' or source_plan['experiment']!='pair.coupler_exchange' or
        acquisition_origin(source_plan,state,interface)!='real' or
        not state['records'] or any(not r['analysis'].get('native_task_id') or not r['analysis'].get('accepted_shape') for r in state['records'])):
        raise ValueError('timing requires a completed real native exchange source')
    if (not plan.get('workflow_context_id') or source_plan.get('workflow_context_id')!=plan['workflow_context_id'] or
        source_plan.get('coupler')!=plan.get('coupler') or source_plan['qubits']!=plan['qubits'] or
        source_plan.get('compiler_revision')!=plan.get('compiler_revision') or
        source_plan['scan']['edge_ns']!=plan['scan']['edge_ns']):
        raise ValueError('exchange source context, targets or pulse shape differ')
    from .cz_prerequisite_analysis import summarize
    report=summarize(source_plan,state['records'],source)
    scan=plan['scan']
    candidates=[c for c in report.get('metrics',{}).get('exchange_candidates',[]) if
        c.get('target')==scan['target'] and math.isclose(c['amplitude'],scan['amplitude'],abs_tol=1e-12) and
        math.isclose(c['duration_ns'],scan['window_ns'],abs_tol=1e-12) and c.get('identifiable')]
    if not candidates: raise ValueError('exchange source has no identifiable measured response at requested timing point')
    names={'run.json','plan.json','snapshot.json','interface.json'}
    names.update(r['raw'] for r in state['records'])
    names.update(str(Path(r['raw']).with_suffix('.json')) for r in state['records'])
    result=dict(path=str(source),checksums={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in sorted(names)},
                workflow_context_id=plan['workflow_context_id'],candidate=candidates[0])
    if expected is not None and result!=expected: raise ValueError('exchange source bytes or diagnostic evidence changed; reprepare timing')
    return result
