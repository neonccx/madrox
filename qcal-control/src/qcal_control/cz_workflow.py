"""Explicit, provenance-bound diabatic CZ workflow. No hardware calls on import/check.

Run `python -m qcal_control.cz_workflow --help`. Acquisition reuses the native
runner and its global interlocks; this module never enables hardware policy.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import uuid
from .gates import CZPulse
from .storage import read_json,write_json,now,RunStore,HardwareLock

PREREQUISITES=('single_qubit','joint_readout','gate_f01_f12','timing','phase_convention','interaction_region')
CONTEXT_KEYS=('sample_id','operating_point','readout_revision','waveform_revision',
              'phase_convention_revision','topology_revision','neighbor_context')
WORKING_POINT_FIELDS=frozenset(('f10','f21','fread','fc','fc_read','PiGate.amp','PiHalf.amp','PiHalf.alpha','ReadIn.zpa',
    'PiHalf.virtual_z_correction_rad','operation_guard_ns',
    'PiGate21.amp','PiGate21.length','PiGate21.alpha','timing.z',
    'ReadIn.length','ReadIn.power','ReadIn.ring_power','ReadOut.square.length'))
COUPLER_WORKING_POINT_FIELDS=frozenset(('bias_z','read_zpa','timing.z'))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        allow_nan=False,separators=(',',':')).encode('utf-8')).hexdigest()


def candidate_id(pulse):
    return fingerprint(CZPulse.from_dict(pulse).to_dict()) if pulse else None


def _confined(root,path,parent):
    base=(Path(root)/parent).resolve();path=Path(path).resolve()
    if not path.is_relative_to(base) or path==base:raise ValueError('path must be under '+str(base))
    return path


def _context(context,qubits):
    if not isinstance(context,dict) or any(k not in context for k in CONTEXT_KEYS):
        raise ValueError('context requires '+', '.join(CONTEXT_KEYS))
    if not isinstance(context['operating_point'],dict) or not set(qubits)<=context['operating_point'].keys():
        raise ValueError('context requires both endpoint operating points')
    if any(not isinstance(context[k],str) or not context[k].strip() for k in CONTEXT_KEYS if k not in ('operating_point','neighbor_context')):
        raise ValueError('context revisions must be nonempty strings')
    coupler_point=context.get('coupler_operating_point',{})
    if (not isinstance(coupler_point,dict) or len(coupler_point)>1 or set(coupler_point)&set(qubits) or
        any(not isinstance(k,str) or not k or not isinstance(v,dict) or not v for k,v in coupler_point.items())):
        raise ValueError('coupler operating point must pin one explicit device mapping')
    fingerprint(context)


def _check_operating_point(context,devices,qubits):
    """Accepted settings are never silently replaced by old Registry defaults."""
    import math
    import numpy as np
    from numbers import Real
    def matches(expected,actual):
        if isinstance(expected,np.ndarray) or isinstance(actual,np.ndarray):
            # Compare shapes before normalizing; NumPy broadcasting and empty
            # multidimensional arrays must not conceal a changed discriminator.
            try:
                if np.shape(expected)!=np.shape(actual):return False
            except (TypeError,ValueError):return False
            if isinstance(expected,np.ndarray):expected=expected.tolist()
            if isinstance(actual,np.ndarray):actual=actual.tolist()
        if isinstance(expected,dict):
            return isinstance(actual,dict) and all(k in actual and matches(v,actual[k]) for k,v in expected.items())
        if isinstance(expected,(list,tuple)):
            return isinstance(actual,(list,tuple)) and len(expected)==len(actual) and all(
                matches(e,a) for e,a in zip(expected,actual))
        if isinstance(expected,Real) and not isinstance(expected,bool):
            return isinstance(actual,Real) and math.isclose(float(expected),float(actual),rel_tol=1e-12,abs_tol=1e-12)
        return expected==actual
    expected_points={q:context['operating_point'][q] for q in qubits}
    expected_points.update(context.get('coupler_operating_point',{}))
    for q,expected in expected_points.items():
        if not expected or not matches(expected,devices.get(q,{})):
            raise ValueError(q+': snapshot differs from accepted operating point; explicitly reconcile measured settings before preparation')


def create_workflow(root,qubits,coupler,context,pulse=None,*,round_directory=None):
    if len(qubits)!=2 or len(set(qubits))!=2 or not all(isinstance(q,str) and q for q in qubits):
        raise ValueError('two distinct qubits required')
    _context(context,qubits)
    if not isinstance(coupler,str) or not coupler or coupler in qubits:raise ValueError('explicit coupler required')
    if set(context.get('coupler_operating_point',{}))-{coupler}:raise ValueError('coupler operating point differs from workflow')
    if pulse and (set(CZPulse.from_dict(pulse).qubits)!=set(qubits) or pulse['coupler']!=coupler):
        raise ValueError('pulse pair/coupler differs from workflow')
    identifier='cz-'+uuid.uuid4().hex[:12]
    path=Path(root)/'data/cz-workflows'/identifier/'workflow.json'
    if round_directory is not None:
        folder=_confined(root,round_directory,'data/gate-calibrations')
        if folder.parent!=(Path(root)/'data/gate-calibrations').resolve():
            raise ValueError('round directory must be a direct child of gate-calibrations')
        path=folder/'workflow.json'
    state=dict(schema_version=1,workflow_id=identifier,qubits=list(qubits),coupler=coupler,
        context=context,pulse=pulse,prerequisites={},runs=[],created_at=now(),gate_verified=False,
        calibration_mode='core')
    if round_directory is not None:state['round_directory']=str(folder)
    path.parent.mkdir(parents=True,exist_ok=True)
    with HardwareLock(path.parent):
        if path.exists():raise ValueError('workflow already exists')
        write_json(path,state)
    return path.resolve()


def load_workflow(root,path):
    path=Path(path).resolve()
    legacy=(Path(root)/'data/cz-workflows').resolve()
    if path.is_relative_to(legacy):
        path=_confined(root,path,'data/cz-workflows');state=read_json(path)
    else:
        path=_confined(root,path,'data/gate-calibrations');state=read_json(path)
        if (path.name!='workflow.json' or path.parent.parent!=(Path(root)/'data/gate-calibrations').resolve()
            or Path(state.get('round_directory','')).resolve()!=path.parent):
            raise ValueError('invalid round workflow location')
    if state.get('schema_version')!=1:raise ValueError('unsupported workflow schema')
    if state.get('round_directory') and (
        Path(state['round_directory']).resolve()!=path.parent or
        path.parent.parent!=(Path(root)/'data/gate-calibrations').resolve()):
        raise ValueError('round directory does not match workflow location')
    _context(state['context'],state['qubits'])
    if set(state['context'].get('coupler_operating_point',{}))-{state['coupler']}:raise ValueError('coupler operating point differs from workflow')
    if state.get('pulse'):
        p=CZPulse.from_dict(state['pulse'])
        if set(p.qubits)!=set(state['qubits']) or p.coupler!=state['coupler']:raise ValueError('workflow pulse topology differs')
    return state


def readiness(root):
    root=Path(root);blockers=[]
    try:interface=read_json(root/'configs/lq-interface.json')
    except (OSError,ValueError):interface={};blockers.append('缺少本机 LQCS 接口配置')
    try:profiles=read_json(root/'configs/cz-profiles.json').get('profiles',{})
    except (OSError,ValueError):profiles={}
    valid=[]
    for name,profile in profiles.items():
        try:
            pulse=CZPulse.from_dict(profile['pulse'])
            if profile.get('enabled') and pulse.waveform:valid.append(name)
        except (ValueError,KeyError,TypeError):pass
    if not interface.get('allow_cz_acquisition'):blockers.append('非零 CZ 采集尚未启用（allow_cz_acquisition=false）')
    if not valid:blockers.append('缺少带独立幅度/时长/时格边界和透热波纹形状的启用 profile')
    blockers.append('每个工作流仍需核对两端单比特、联合读出、门窗口 f01/f12、时延及相位约定证据')
    return dict(ready_for_nonzero_cz=bool(valid and interface.get('allow_cz_acquisition')),
        blockers=blockers,profiles=valid,hardware_submitted=False,gate_verified=False,
        protocol='透热 CZ · 徐世波正文50–56页',
        stages=[dict(id=e,title=t) for e,t in [
            ('pair.iqraw','联合读出与前置检查'),('pair.swap','交换与残余 ZZ'),
            ('pair.cz_diabatic_map','耦合器幅度 × 比特门 Z 返回图'),
            ('pair.cz_tomography','四轴相干图'),('pair.cz_phase','条件 Ramsey'),
            ('pair.cz_echo','回波误差放大'),('pair.cz_local_phase','局部相位与虚拟 Z'),
            ('pair.cz_validate','新数据双向补偿复核'),('pair.cz_leakage','三态泄漏'),('pair.cz_xeb','随机线路 XEB')]])


def _prerequisite_valid(root,item,context_id):
    try:
        p=Path(item['path']).resolve()
        basic=(p.is_relative_to(Path(root).resolve()) and p.is_file() and
                item['workflow_context_id']==context_id and item['reviewer'].strip() and
                hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'])
        if not basic:return False
        from .cz_evidence import validate
        return validate(root,p,context_id)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return False


def accept_prerequisite(root,workflow,key,evidence,reviewer,note):
    if key not in (*PREREQUISITES,'qutrit_preparation'):raise ValueError('unknown prerequisite')
    evidence=_confined(root,evidence,'.')
    if not evidence.is_file() or not reviewer.strip() or not note.strip():raise ValueError('evidence file, reviewer and interpretation required')
    path=Path(workflow)
    with HardwareLock(path.parent):
        s=load_workflow(root,path)
        from .cz_evidence import validate
        validate(root,evidence,fingerprint(s['context']),key)
        s['prerequisites'][key]=dict(path=str(evidence),sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
            reviewer=reviewer,note=note,reviewed_at=now(),workflow_context_id=fingerprint(s['context']))
        write_json(path,s)
    return s['prerequisites'][key]


def verify_run(root,directory):
    directory=_confined(root,directory,'data/gate-calibrations')
    run=read_json(directory/'run.json')
    if run.get('kind')!='gate-control':raise ValueError('not a native gate run')
    for r in run['records']:
        raw=(directory/r['raw']).resolve()
        if not raw.is_relative_to(directory/'acquisitions') or raw.suffix!='.npz':raise ValueError('raw path escapes acquisitions')
        sidecar=raw.with_suffix('.json').resolve()
        if not sidecar.is_relative_to(directory/'acquisitions'):raise ValueError('sidecar path escapes acquisitions')
        saved=read_json(sidecar)
        if any(saved.get(k)!=r.get(k) for k in ('index','sha256','analysis')):
            raise ValueError('raw sidecar and recorded analysis disagree')
    run=RunStore(directory).verify();plan=read_json(directory/'plan.json')
    if run['completed_points']!=len(run['records']) or len(run['records'])>len(plan['points']):raise ValueError('point counts inconsistent')
    if any(r.get('index')!=i for i,r in enumerate(run['records'])):raise ValueError('point order inconsistent')
    if run.get('status')=='completed' and (len(run['records'])!=len(plan['points']) or run.get('inflight') is not None):
        raise ValueError('completed status without complete point coverage or with unresolved task')
    return directory,run,plan


def register_run(root,workflow,directory):
    directory,run,plan=verify_run(root,directory);path=Path(workflow)
    with HardwareLock(path.parent):
        s=load_workflow(root,path)
        if plan['qubits']!=s['qubits']:raise ValueError('run qubit order differs from workflow')
        if plan.get('workflow_context_id')!=fingerprint(s['context']):raise ValueError('run lacks matching workflow context')
        value=str(directory)
        if value not in s['runs']:s['runs'].append(value)
        write_json(path,s)
    return value


def _physical_id(pulse):
    d=CZPulse.from_dict(pulse).to_dict()
    d.pop('local_phase_rad',None);d.pop('phase_compensation_verified',None)
    return fingerprint(d)


def _compensation_status(root,state):
    pulse=state.get('pulse')
    if not pulse or not pulse.get('phase_compensation_verified'):return 'not_characterized'
    e=state.get('phase_compensation_evidence',{})
    try:
        source,run,plan=verify_run(root,e['source_session'])
        if e['workflow_context_id']!=fingerprint(state['context']):return 'stale'
        if e['local_phase_rad']!=pulse['local_phase_rad'] or _physical_id(pulse)!=_physical_id(plan['cz']):return 'stale'
        required={'plan.json','snapshot.json','run.json','interface.json'}
        required.update(r['raw'] for r in run['records'])
        required.update(str(Path(r['raw']).with_suffix('.json')) for r in run['records'])
        if not required<=e['source_checksums'].keys():return 'stale'
        for relative,digest in e['source_checksums'].items():
            path=(source/relative).resolve()
            if not path.is_relative_to(source) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:return 'stale'
        if plan['experiment']!='pair.cz_local_phase' or run['status']!='completed':return 'stale'
        return 'current'
    except (OSError,ValueError,KeyError,TypeError):return 'stale'


def workflow_status(root,workflow):
    s=load_workflow(root,workflow);ctx=fingerprint(s['context']);cid=candidate_id(s.get('pulse'));runs=[]
    for directory in s['runs']:
        try:
            path,run,plan=verify_run(root,directory)
            evidence='current'
            if plan.get('workflow_context_id')!=ctx:evidence='stale_context'
            elif plan.get('cz') and (plan.get('candidate_id')!=cid or candidate_id(plan['cz'])!=cid):evidence='stale_candidate'
            if run['status']!='completed' and evidence=='current':evidence='incomplete'
            runs.append(dict(session=path.name,path=str(path),experiment=plan['experiment'],
                status=run['status'],evidence_status=evidence,completed_points=run['completed_points'],
                expected_points=len(plan['points'])))
        except (OSError,ValueError,KeyError) as exc:
            runs.append(dict(path=str(directory),evidence_status='invalid',error=str(exc)))
    missing=[k for k in PREREQUISITES if not _prerequisite_valid(root,s.get('prerequisites',{}).get(k,{}),ctx)]
    mode=s.get('calibration_mode','full')
    return dict(workflow_id=s['workflow_id'],qubits=s['qubits'],coupler=s['coupler'],runs=runs,
        calibration_mode=mode,
        workflow_context_id=ctx,candidate_id=cid,missing_prerequisites=missing,
        phase_compensation_status=_compensation_status(root,s),
        gate_verified=False,readiness=readiness(root),
        next_action='补齐前置证据：'+', '.join(missing) if missing else (
            '核心流程：参数扫描 → 条件与局部相位补偿 → 新数据独立复测；泄漏和 XEB 为可选性能评估。'
            if mode=='core' else '按阶段预览后显式运行；检查新数据的相位、泄漏和随机线路表现'))


def _working_point_file(root,path):
    path=Path(path)
    if not path.is_absolute():path=Path(root)/path
    path=_confined(root,path,'.')
    if not path.is_file():raise ValueError('working point patch/source file is missing: '+str(path))
    return path


def _load_working_point_patch(root,path,qubits,expected=None,coupler=None):
    """Read one human-reviewed patch and bind all of its source bytes to the plan."""
    from .gates import bounded
    path=_working_point_file(root,path);payload=path.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    if expected is not None and digest!=expected.get('sha256'):
        raise ValueError('working point patch checksum changed; reprepare after review')
    body=json.loads(payload.decode('utf-8-sig'))
    required={'schema_version','reviewer','note','sources','changes'}
    if not isinstance(body,dict) or set(body)!=required or type(body['schema_version']) is not int or body['schema_version']!=1:
        raise ValueError('working point patch requires schema_version=1, reviewer, note, sources and changes only')
    if any(not isinstance(body[k],str) or not body[k].strip() for k in ('reviewer','note')):
        raise ValueError('working point patch reviewer and note are required')
    if not isinstance(body['sources'],list) or not body['sources']:
        raise ValueError('working point patch requires source paths and SHA256 checksums')
    sources=[]
    for source in body['sources']:
        if not isinstance(source,dict) or set(source)!={'path','sha256'} or not isinstance(source['path'],str):
            raise ValueError('working point source requires path and sha256 only')
        source_path=_working_point_file(root,source['path']);source_hash=source['sha256']
        if not isinstance(source_hash,str) or len(source_hash)!=64 or any(c not in '0123456789abcdef' for c in source_hash):
            raise ValueError('working point source SHA256 must be 64 lowercase hexadecimal characters')
        if hashlib.sha256(source_path.read_bytes()).hexdigest()!=source_hash:
            raise ValueError('working point source checksum changed: '+str(source_path))
        sources.append(dict(path=str(source_path),sha256=source_hash))
    changes=body['changes']
    targets=set(qubits)|({coupler} if coupler else set())
    if not isinstance(changes,dict) or not changes or not set(changes)<=targets:
        raise ValueError('working point changes must target workflow endpoints or its explicit coupler only')
    normalized={}
    for q,fields in changes.items():
        allowed=COUPLER_WORKING_POINT_FIELDS if q==coupler else WORKING_POINT_FIELDS
        if not isinstance(fields,dict) or not fields or not set(fields)<=allowed:
            raise ValueError('working point patch contains an unsupported scalar field')
        normalized[q]={}
        for key,change in fields.items():
            if not isinstance(change,dict) or set(change)!={'value','bounds'}:
                raise ValueError('each working point scalar requires value and explicit numeric bounds only')
            value=bounded(change['value'],change['bounds'],q+'.'+key)
            if key=='PiHalf.virtual_z_correction_rad':
                import math
                if abs(value)>math.pi:raise ValueError('PiHalf software frame correction must be within [-pi,pi]')
            if key=='operation_guard_ns' and (not 24<=value<=128 or abs(value/8-round(value/8))>1e-9):
                raise ValueError('software operation guard must be an 8 ns grid value within [24,128]')
            if key in ('ReadIn.length','ReadOut.square.length') and value<=0:raise ValueError('positive readout duration required')
            if key in ('fc','fc_read') and value<=0:raise ValueError('positive local oscillator frequency required')
            normalized[q][key]=dict(value=value,bounds=[float(x) for x in change['bounds']])
    if any('operation_guard_ns' in fields for fields in normalized.values()):
        if (not all('operation_guard_ns' in normalized.get(q,{}) for q in qubits)
            or len({normalized[q]['operation_guard_ns']['value'] for q in qubits})!=1):
            raise ValueError('software operation guard needs one explicit joint value for both endpoints')
    for field in ('fc','fc_read'):
        if any(field in fields for fields in normalized.values()) and not all(
                field in normalized.get(q,{}) for q in qubits):
            raise ValueError('local oscillator edits require explicit joint values for both endpoints')
    provenance=dict(path=str(path),sha256=digest,sources=sources,reviewer=body['reviewer'],note=body['note'],
                    schema_version=1,changes=normalized)
    if expected is not None and provenance!=expected:
        raise ValueError('working point patch/source provenance changed; reprepare after review')
    return provenance


def _apply_working_point_patch(devices,patch):
    """Never mutate the Registry objects or invent missing native scalar fields."""
    from copy import deepcopy
    from .gates import finite
    result=deepcopy(devices)
    for q,fields in patch['changes'].items():
        for key,change in fields.items():
            if key=='ReadOut.square.length' and result.get(q,{}).get('ReadOut',{}).get('window_type')!='square':
                raise ValueError('active square readout window required for square integration length')
            target=result.get(q)
            parts=key.split('.')
            for part in parts[:-1]:
                target=target.get(part) if isinstance(target,dict) else None
            # Logical frame and idle-padding annotations stay inside the frozen
            # local context; their defaults are defined by the logical compiler.
            software_annotation=key in ('PiHalf.virtual_z_correction_rad','operation_guard_ns')
            if not isinstance(target,dict) or (parts[-1] not in target and not software_annotation):
                raise ValueError(q+'.'+key+': native scalar field is missing')
            if parts[-1] in target:finite(target[parts[-1]],q+'.'+key+' Registry value')
            target[parts[-1]]=change['value']
    return result


def _check_working_point_preflight(devices,qubits,wiring,coupler):
    from .backend_lqcs import preflight
    check=preflight(devices,qubits,wiring,coupler)
    if not check['ready']:raise ValueError('working point preflight failed: '+'; '.join(check['errors']))


def _align_patched_carriers(devices,patch,qubits,wiring,coupler):
    """Keep native shared-LO contexts consistent after explicit joint LO edits."""
    if not any(set(fields)&{'fc','fc_read'} for fields in patch['changes'].values()):return devices
    from .backend_lqcs import align_joint
    return align_joint(devices,qubits,wiring,coupler)


def prepare(root,workflow,experiment,scan,shots=256,profile_name=None,snapshot=None,purpose='calibration',working_point_patch=None):
    """snapshot is compile-only; an audited patch can override fresh Registry scalars."""
    from . import plans
    from .backend_lqcs import LQCSBackend
    if purpose not in ('calibration','independent_validation'):raise ValueError('unknown experiment purpose')
    s=load_workflow(root,workflow);root=Path(root);interface=read_json(root/'configs/lq-interface.json')
    interface['cz_profiles']=read_json(root/'configs/cz-profiles.json')['profiles']
    from .plans import PREREQUISITE_EXPERIMENTS as probe_experiments
    from .cz_prerequisite_plans import load_profiles
    load_profiles(root,interface)
    probe=experiment in probe_experiments
    uses_cz=not probe and experiment not in ('pair.iqraw','pair.zz','pair.qutrit_iq','pair.phase_verify','pair.pi01_rabi','pair.coherence')
    pulse=s.get('pulse') if uses_cz else None
    if pulse and _compensation_status(root,s)=='stale':raise ValueError('phase compensation evidence is stale; remeasure and review')
    if pulse and not profile_name:raise ValueError('explicit configured profile name required for CZ preparation')
    if profile_name and not probe and pulse:
        profile=interface['cz_profiles'].get(profile_name)
        if not profile or not profile.get('enabled') or candidate_id(profile['pulse'])!=candidate_id(pulse):
            raise ValueError('workflow candidate differs from enabled configured profile')
    backend=LQCSBackend(root,interface);backend.require_enabled_targets(s['qubits'])
    physical_coupler=s['coupler'] if (pulse or s['context'].get('coupler_operating_point') or
        (probe and experiment!='pair.f12_spectroscopy')) else None
    if snapshot is None:
        required=set() if experiment in ('pair.iqraw','pair.phase_verify','pair.pi01_rabi','pair.coherence') or probe else {'single_qubit','phase_convention'}
        if pulse:required.update(PREREQUISITES)
        if experiment in ('pair.qutrit_iq','pair.cz_leakage'):required.add('qutrit_preparation')
        missing=[k for k in required if not _prerequisite_valid(root,s['prerequisites'].get(k,{}),fingerprint(s['context']))]
        if missing:raise ValueError('missing reviewed prerequisites: '+', '.join(sorted(missing)))
        devices,wiring=backend.snapshot(s['qubits'],physical_coupler)
    else:devices,wiring=snapshot['devices'],snapshot['wiring']
    patch=None
    if working_point_patch is not None:
        patch=_load_working_point_patch(root,working_point_patch,s['qubits'],coupler=s['coupler'])
        devices=_apply_working_point_patch(devices,patch)
        devices=_align_patched_carriers(devices,patch,s['qubits'],wiring,physical_coupler)
    _check_operating_point(s['context'],devices,s['qubits'])
    if patch:_check_working_point_preflight(devices,s['qubits'],wiring,physical_coupler)
    plan=plans.build(experiment,s['qubits'],scan,devices,shots,pulse)
    plan.update(workflow_context_id=fingerprint(s['context']),candidate_id=candidate_id(plan.get('cz')),
                profile_name=profile_name,workflow_id=s['workflow_id'],workflow_coupler=s['coupler'],purpose=purpose)
    if 'analog_calibration' in s['context']:
        plan['analog_calibration']=deepcopy(s['context']['analog_calibration'])
    if s['context'].get('coupler_operating_point'):plan['context_coupler']=s['coupler']
    if probe:
        if plan.get('coupler') and plan['coupler']!=s['coupler']:raise ValueError('probe coupler differs from workflow')
        plan['prerequisite_profile_name']=profile_name
        if snapshot is None:
            from .cz_prerequisite_plans import authorize
            # Configuration is checked before saving a native plan. Diagnostic
            # snapshot plans remain preview-only even with an enabled profile.
            authorize(plan,interface)
            if experiment=='pair.coupler_timing':
                from .cz_prerequisite_evidence import exchange_source
                plan['exchange_source']=exchange_source(root,plan)
    if patch:plan['working_point_patch']=patch
    if snapshot is not None:plan.update(compile_only=True,offline_snapshot=True)
    parent=root/'data/gate-calibrations'
    if s.get('round_directory'):
        parent=Path(s['round_directory'])/'stages'/f"{len(s['runs'])+1:02d}-{experiment.replace('.','-')}"
    store=RunStore.create(parent,plan,devices,wiring)
    write_json(store.path/'interface.json',interface);register_run(root,workflow,store.path)
    return dict(session=str(store.path),expected_points=plan['expected_points'],total_shots=plan['total_shots'],
                hardware_submitted=False,compile_only=bool(snapshot is not None))


def execute_run(root,workflow,directory,*,executor=None):
    status=workflow_status(root,workflow)
    row=next((r for r in status['runs'] if Path(r['path']).resolve()==Path(directory).resolve()),None)
    if not row or row['evidence_status'] not in ('current','incomplete'):raise ValueError('run evidence is stale or not in workflow')
    s=load_workflow(root,workflow);_,run,plan=verify_run(root,directory)
    if plan.get('cz') and _compensation_status(root,s)=='stale':raise ValueError('phase compensation evidence is stale; reprepare after review')
    # Recheck prerequisites at execution, not merely when the plan was prepared.
    keys=set(PREREQUISITES) if plan.get('cz') else set()
    if plan.get('readout_levels')==3:keys.add('qutrit_preparation')
    if any(not _prerequisite_valid(root,s['prerequisites'].get(k,{}),fingerprint(s['context'])) for k in keys):
        raise ValueError('prerequisite evidence missing, changed or stale')
    interface=read_json(Path(root)/'configs/lq-interface.json')
    interface['cz_profiles']=read_json(Path(root)/'configs/cz-profiles.json')['profiles']
    from .cz_prerequisite_plans import load_profiles
    load_profiles(root,interface)
    from .backend_lqcs import LQCSBackend
    from .runner import execute
    backend=LQCSBackend(root,interface)
    if plan.get('working_point_patch'):
        if plan.get('compile_only'):raise ValueError('diagnostic plan is compile-only')
        patch=_load_working_point_patch(root,plan['working_point_patch']['path'],s['qubits'],plan['working_point_patch'],coupler=s['coupler'])
        physical_coupler=plan.get('coupler') or plan.get('context_coupler') or (s['coupler'] if plan.get('cz') else None)
        devices,wiring=backend.snapshot(s['qubits'],physical_coupler)
        devices=_apply_working_point_patch(devices,patch)
        devices=_align_patched_carriers(devices,patch,s['qubits'],wiring,physical_coupler)
        _check_operating_point(s['context'],devices,s['qubits'])
        _check_working_point_preflight(devices,s['qubits'],wiring,physical_coupler)
    if executor is not None:return execute(directory,backend,root,executor=executor)
    return execute(directory,backend,root)


def export_candidate(root,workflow):
    s=load_workflow(root,workflow)
    if not s.get('pulse'):raise ValueError('workflow has no bounded pulse candidate')
    if _compensation_status(root,s)=='stale':raise ValueError('stale phase compensation evidence cannot be exported')
    state=workflow_status(root,workflow)
    profile=dict(enabled=False,gate_verified=False,pulse=CZPulse.from_dict(s['pulse']).to_dict(),
        provenance=dict(workflow_id=s['workflow_id'],workflow_context_id=state['workflow_context_id'],
            candidate_id=state['candidate_id'],runs=state['runs'],exported_at=now()),
        acceptance_status='candidate: needs independent physical validation and experimenter acceptance')
    write_json(Path(workflow).parent/'candidate-profile.json',profile)
    return profile


def update_pulse(root,workflow,pulse,reviewer,note):
    if not reviewer.strip() or not note.strip():raise ValueError('reviewer and reason required')
    p=CZPulse.from_dict(pulse);path=Path(workflow)
    with HardwareLock(path.parent):
        s=load_workflow(root,path)
        if set(p.qubits)!=set(s['qubits']) or p.coupler!=s['coupler']:raise ValueError('pulse targets differ')
        old=s.get('pulse');keep_compensation=bool(old and _compensation_status(root,s)=='current' and
            _physical_id(old)==_physical_id(p.to_dict()) and old.get('local_phase_rad')==p.local_phase_rad and p.phase_compensation_verified)
        s.setdefault('candidate_history',[]).append(dict(pulse=s.get('pulse'),changed_at=now(),reviewer=reviewer,note=note,
            phase_compensation_evidence=s.get('phase_compensation_evidence')))
        replacement=p.to_dict()
        if not keep_compensation:
            replacement.update(local_phase_rad={},phase_compensation_verified=False)
            s.pop('phase_compensation_evidence',None)
        s['pulse']=replacement;write_json(path,s)
    return workflow_status(root,path)


def apply_local_phase(root,workflow,directory,reviewer,max_se_rad):
    """Human-reviewed handoff to a candidate compensation, followed by new validation.

    This flag permits a compensated calibration experiment, never digital gate
    acceptance. The candidate export remains disabled and gate_verified=False.
    """
    from .gates import finite
    import math
    limit=finite(max_se_rad,'max_se_rad')
    if limit<=0 or not reviewer.strip():raise ValueError('positive phase uncertainty limit and reviewer required')
    status=workflow_status(root,workflow)
    entry=next((r for r in status['runs'] if Path(r['path']).resolve()==Path(directory).resolve()),None)
    if not entry or entry['evidence_status']!='current':raise ValueError('local phase requires current complete evidence')
    directory,run,plan=verify_run(root,directory)
    if plan['experiment']!='pair.cz_local_phase' or not run['records']:raise ValueError('complete local-phase experiment required')
    interface=read_json(directory/'interface.json')
    from .provenance import acquisition_origin
    if acquisition_origin(plan,run,interface)!='real':
        raise ValueError('real native local-phase evidence required')
    if any(not r['analysis'].get('native_task_id') or not r['analysis'].get('accepted_shape') for r in run['records']):
        raise ValueError('accepted native phase acquisitions required')
    from .cz_analysis import summarize
    report=summarize(plan,run['records'],directory)
    phases=report.get('local_phase',{})
    if not report['complete'] or report['status']!='characterized' or set(phases)!=set(plan['qubits']):
        raise ValueError('both local phases must be identifiable')
    if any(not f['identifiable'] or not math.isfinite(f['phase_se_rad']) or f['phase_se_rad']>limit for f in phases.values()):
        raise ValueError('local phase uncertainty exceeds declared acceptance limit')
    checksums=dict(run['checksums'])
    for record in run['records']:
        checksums[record['raw']]=record['sha256']
        sidecar=Path(record['raw']).with_suffix('.json')
        checksums[str(sidecar)]=hashlib.sha256((directory/sidecar).read_bytes()).hexdigest()
    for name in ('run.json','interface.json','analysis.json'):
        if (directory/name).is_file():checksums[name]=hashlib.sha256((directory/name).read_bytes()).hexdigest()
    path=Path(workflow)
    with HardwareLock(path.parent):
        s=load_workflow(root,path)
        if candidate_id(s['pulse'])!=candidate_id(plan['cz']) or fingerprint(s['context'])!=plan['workflow_context_id']:
            raise ValueError('phase source changed during review')
        s.setdefault('candidate_history',[]).append(dict(pulse=s['pulse'],changed_at=now(),reviewer=reviewer,note='Measured local-phase compensation',
            phase_compensation_evidence=s.get('phase_compensation_evidence')))
        p=CZPulse.from_dict(s['pulse']).to_dict()
        p.update(local_phase_rad={q:f['local_z_phase_rad'] for q,f in phases.items()},phase_compensation_verified=True)
        s['pulse']=CZPulse.from_dict(p).to_dict()
        s['phase_compensation_evidence']=dict(source_session=str(directory),workflow_context_id=fingerprint(s['context']),
            source_checksums=checksums,local_phase_rad=p['local_phase_rad'],reviewer=reviewer,reviewed_at=now(),max_se_rad=limit,
            note='Candidate compensation only; acquire pair.cz_validate on fresh data before acceptance.')
        write_json(path,s)
    return dict(pulse=s['pulse'],phase_compensation_evidence=s['phase_compensation_evidence'],gate_verified=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('readiness')
    p=sub.add_parser('init');p.add_argument('--qubits',nargs=2,required=True);p.add_argument('--coupler',required=True)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--pulse',type=Path)
    for command in ('status','candidate','prepare','run','accept-prerequisite','apply-phase','update-pulse'):
        p=sub.add_parser(command);p.add_argument('--workflow',type=Path,required=True)
        if command=='prepare':
            from .plans import EXPERIMENTS
            p.add_argument('--experiment',choices=[x for x in EXPERIMENTS if x.startswith('pair.')],required=True)
            p.add_argument('--scan',type=Path,required=True);p.add_argument('--shots',type=int,default=256)
            p.add_argument('--profile');p.add_argument('--snapshot',type=Path)
            p.add_argument('--working-point-patch',type=Path)
            p.add_argument('--purpose',choices=['calibration','independent_validation'],default='calibration')
        elif command=='run':p.add_argument('--session',type=Path,required=True)
        elif command=='apply-phase':
            p.add_argument('--session',type=Path,required=True);p.add_argument('--reviewer',required=True)
            p.add_argument('--max-se-rad',type=float,required=True)
        elif command=='update-pulse':
            p.add_argument('--pulse',type=Path,required=True);p.add_argument('--reviewer',required=True);p.add_argument('--note',required=True)
        elif command=='accept-prerequisite':
            p.add_argument('--key',choices=[*PREREQUISITES,'qutrit_preparation'],required=True)
            p.add_argument('--evidence',type=Path,required=True);p.add_argument('--reviewer',required=True);p.add_argument('--note',required=True)
    a=parser.parse_args(argv)
    if a.command=='readiness':out=readiness(a.root)
    elif a.command=='init':out=dict(workflow=str(create_workflow(a.root,a.qubits,a.coupler,read_json(a.context),read_json(a.pulse) if a.pulse else None)))
    elif a.command=='status':out=workflow_status(a.root,a.workflow)
    elif a.command=='candidate':out=export_candidate(a.root,a.workflow)
    elif a.command=='apply-phase':out=apply_local_phase(a.root,a.workflow,a.session,a.reviewer,a.max_se_rad)
    elif a.command=='update-pulse':out=update_pulse(a.root,a.workflow,read_json(a.pulse),a.reviewer,a.note)
    elif a.command=='accept-prerequisite':out=accept_prerequisite(a.root,a.workflow,a.key,a.evidence,a.reviewer,a.note)
    elif a.command=='prepare':out=prepare(a.root,a.workflow,a.experiment,read_json(a.scan),a.shots,a.profile,read_json(a.snapshot) if a.snapshot else None,a.purpose,a.working_point_patch)
    else:out=execute_run(a.root,a.workflow,a.session)
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,OSError) as exc:
        raise SystemExit(str(exc))
