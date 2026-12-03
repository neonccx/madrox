"""Structured optional gate commands; the 33-qubit SQ route remains unchanged."""
import json
from pathlib import Path
from qcal_control.plans import EXPERIMENTS
from qcal_control.plans import PREREQUISITE_EXPERIMENTS
from qcal_control.storage import read_json


def catalog(root):
    root=Path(root)
    interface=read_json(root/'configs/lq-interface.json')
    topology=read_json(root/'configs/lq-topology.json')
    return dict(backend='local_lqcs',experiments=list(EXPERIMENTS),automatic_sq_route=False,
        cz_acquisition_enabled=interface['allow_cz_acquisition'],topology_counts=topology['counts'],
        allow_prerequisite_acquisition=interface.get('allow_prerequisite_acquisition') is True,
        prerequisite_experiments=[dict(experiment=e, requires=['workflow','profile'],
            prepare_action='prepare_prerequisite',run_action='run_prerequisite') for e in PREREQUISITE_EXPERIMENTS],
        command='/gate {"action":"list"}',units=dict(phase='rad',time='ns',amplitude='platform amplitude'),
        note='独立门实验；新前置探针通过 prepare_prerequisite / run_prerequisite 工作流入口运行，需显式 workflow、启用 profile 与独立采集许可。CZ需配置安全脉冲范围和目标器件，不自动插入单比特批量校准。')


def _required_text(request, key):
    value=request.get(key)
    if not isinstance(value,str) or not value.strip() or value.strip().startswith('-'):
        raise ValueError('nonempty '+key+' required; option-like values are not allowed')
    return value.strip()


def _prerequisite_request(request):
    result=dict(action=request['action'],workflow=_required_text(request,'workflow'))
    if result['action']=='run_prerequisite':
        result['session']=_required_text(request,'session')
        return result
    experiment=request.get('experiment')
    if not isinstance(experiment,str) or experiment not in PREREQUISITE_EXPERIMENTS:
        raise ValueError('unknown prerequisite experiment')
    scan,shots=request.get('scan'),request.get('shots',256)
    if not isinstance(scan,dict) or type(shots) is not int or not 256<=shots<=1000:
        raise ValueError('invalid prerequisite scan/shots')
    try:
        scan=json.loads(json.dumps(scan,allow_nan=False))
    except (TypeError,ValueError) as exc:
        raise ValueError('prerequisite scan must contain finite JSON values') from exc
    result.update(experiment=experiment,scan=scan,shots=shots,profile=_required_text(request,'profile'))
    if 'working_point_patch' in request:
        result['working_point_patch']=_required_text(request,'working_point_patch')
    return result


def arguments(request):
    """Old commands return CLI argv; workflow probes return a validated mapping.

    A mapping keeps the scan in memory. It is deliberately not argv for either
    CLI, whose --scan interface expects a saved file rather than inline JSON.
    """
    if not isinstance(request,dict):raise ValueError('gate request must be a JSON object')
    action=request.get('action');allowed={'list':set(),'doctor':{'discover'},
        'prepare':{'experiment','qubits','scan','shots','profile'},
        'prepare_prerequisite':{'workflow','experiment','scan','shots','profile','working_point_patch'},
        'run_prerequisite':{'workflow','session'},
        **{a:{'session'} for a in ('preview','run','analyze','status','stop')}}
    if not isinstance(action,str) or action not in allowed or set(request)-allowed[action]-{'action'}:raise ValueError('unknown gate action or fields')
    if action in ('prepare_prerequisite','run_prerequisite'):
        return _prerequisite_request(request)
    args=[action]
    if action=='doctor':
        if type(request.get('discover',False)) is not bool:raise ValueError('discover must be boolean')
        if request.get('discover'):args.append('--discover')
    elif action=='prepare':
        experiment=request.get('experiment');qubits=request.get('qubits')
        if experiment not in EXPERIMENTS:raise ValueError('unknown native gate experiment')
        if experiment in PREREQUISITE_EXPERIMENTS:
            raise ValueError('use prepare_prerequisite with explicit workflow and profile')
        if not isinstance(qubits,list) or not 1<=len(qubits)<=2 or not all(isinstance(q,str) and q and not q.startswith('-') for q in qubits):raise ValueError('invalid gate targets')
        scan=request.get('scan',{});shots=request.get('shots',256)
        if not isinstance(scan,dict) or type(shots) is not int or not 256<=shots<=1000:raise ValueError('invalid scan/shots')
        args += [experiment,'--qubits',*qubits,'--scan',json.dumps(scan,allow_nan=False),'--shots',str(shots)]
        if request.get('profile'):
            if not isinstance(request['profile'],str) or request['profile'].startswith('-'):raise ValueError('invalid profile')
            args += ['--profile',request['profile']]
    elif action in ('preview','run','analyze','status','stop'):
        path=request.get('session')
        if not isinstance(path,str) or not path or path.startswith('-'):raise ValueError('gate session path required')
        args += ['--session',path]
    return args


def execute(root,request):
    prepared=arguments(request)
    if isinstance(prepared,dict):
        from qcal_control import cz_workflow
        root=Path(root).resolve()
        def confined(value,parent):
            path=Path(value)
            return cz_workflow._confined(root,path if path.is_absolute() else root/path,parent)
        workflow=confined(prepared['workflow'],'data/cz-workflows')
        if prepared['action']=='run_prerequisite':
            session=confined(prepared['session'],'data/gate-calibrations')
            return cz_workflow.execute_run(root,workflow,session)
        patch=confined(prepared['working_point_patch'],'.') if 'working_point_patch' in prepared else None
        return cz_workflow.prepare(root,workflow,prepared['experiment'],prepared['scan'],
            shots=prepared['shots'],profile_name=prepared['profile'],working_point_patch=patch)
    from qcal_control.cli import main
    return main(['--root',str(root),*prepared])
