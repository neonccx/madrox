"""Local lqcs Agent: physical schemas, durable evidence, no simulator fallback."""
from __future__ import annotations
from qcal_control.paths import project_file
import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time

from .cloud_contract import validate_cloud_label
from .full_route import RouteState, CLOUD_TOOLS, OPTIONAL_TOOLS
from .storage import SessionLock
from .physical_limits import within_limits


HELP='''本地真机 Agent（lqcs / N36C10）
/gates                        独立虚拟Z/CZ实验目录
/gate JSON                    独立门实验：prepare/preview/run/status/analyze
/status                       当前会话及真实路线
/key                          隐藏输入模型密钥，Windows当前用户加密保存
/new                          新建会话；复用已保存配置与已接受参数，不采集
/plan 工具名 JSON              构造并显示计划，不下发仪器
/run 工具名 JSON               构造计划并执行一次真实采集，保存后等标注
/model                        为待标注实验生成模型提案，不执行或更新参数
/accept-model                 验证并采用提案，保存dataset_model，不冒充人工
/review 标签文件               保存人工标签及dateset
/auto N                       最多执行N次真实实验并由模型决策；模型标签单独保存
/quit                         退出；保留已保存数据
工具可写s21、zpa2d、spectroscopy、iq、rabi、ramsey、s21_df、t1、echo。
首次打开只显示状态，不采集；/run和/auto才会下发仪器。
'''
ALIASES={'zpa2d':'sq.s21_zpa2d','iq':'sq.iqraw','rabi':'sq.piamp',
         'ramsey':'sq.ramsey_df','echo':'sq.t2_echo'}
ZPA2D_BIAS_Z_LIMITS=(-1.5,1.5)


def load_pipeline(root):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    name='_qcal_local_pipeline_'+str(abs(hash(str(root))))
    if name in sys.modules:return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,root/'qcal-agent/src/qmagent/lab_pipeline.py')
    if spec is None or spec.loader is None:raise ValueError('Local measurement pipeline missing')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


class LocalLabAgent:
    def __init__(self,root,*,pipeline=None,config_home=None,session_directory=None,
                 agent_config=None,lab_config=None):
        self.root=Path(root).resolve()
        self.p=pipeline or load_pipeline(self.root)
        self.config=copy.deepcopy(agent_config if agent_config is not None else
            self.p.read(project_file(self.root/'local_agent.json')))
        self.home=Path(config_home or self.root/'qcal-agent'/'.qcal-home')
        self._bound_session=Path(session_directory).resolve() if session_directory is not None else None
        if self.config['backend']!='local_lqcs':raise ValueError('Local Agent requires local_lqcs, no fallback')
        if type(self.config['shots']) is not int or not 256<=self.config['shots']<=1000:
            raise ValueError('Local default shots must be 256..1000')
        lab=copy.deepcopy(lab_config if lab_config is not None else
            self.p.read(project_file(self.root/'lab_config.json')))
        adaptive=lab.get('adaptive_drive_search_limits_hz',{}).get(self.config['qubit_id'])
        if adaptive is not None:
            if len(adaptive)!=2 or not 0<adaptive[0]<adaptive[1]:raise ValueError('Invalid explicitly configured adaptive drive limits')
            self.config['parameter_limits']['drive_frequency_hz']=list(adaptive)
        if (self.config['device_id'],self.config['qubit_id'])!=(lab['device_id'],lab['qubit_id']):
            raise ValueError('Local target does not match confirmed lab target')
        if self.config['sample_path']!=lab['sample_path'] or self.config['sample_path']!=self.p.SAMPLE:
            raise ValueError('Sample path mismatch')
        limits=lab['read_window_zpa_limits']
        if self.config['read_window_zpa_limits']!=limits:raise ValueError('ZPA scope mismatch')
        if self._bound_session is not None:self.current()

    def gate_catalog(self):
        from .gate_bridge import catalog
        return catalog(self.root)

    def gate(self,request):
        from .gate_bridge import execute
        return execute(self.root,request)

    def current(self):
        if getattr(self,'_bound_session',None) is not None:
            path=self._bound_session.resolve()
            if path==self.root/'data' or not path.is_relative_to(self.root/'data'):
                raise ValueError('Session must be inside local data root')
            try:
                state=self.p.read(path/'session.json')
                if state.get('identity')!=[self.config['device_id'],self.config['qubit_id'],path.name]:
                    raise ValueError('Bound session identity does not match local target')
                snapshot=self.p.read(path/'hardware_snapshot.json')
                if snapshot.get('sample_path')!=self.config['sample_path']:
                    raise ValueError('Bound session snapshot sample path mismatch')
                if sum(q.get('__name__')==self.config['qubit_id'] for q in snapshot['registry_snapshot'])!=1:
                    raise ValueError('Bound session snapshot must contain exactly one local target')
                saved_path=path/'agent_config.json'
                if saved_path.is_file():
                    saved=self.p.read(saved_path)
                    if any(saved.get(key)!=self.config[key] for key in
                           ('device_id','qubit_id','backend','sample_path','read_window_zpa_limits')):
                        raise ValueError('Bound session configuration does not match local target')
            except (OSError,KeyError,TypeError,AttributeError) as exc:
                raise ValueError('Bound session evidence is missing or invalid') from exc
            return path
        path=Path(self.p.read(project_file(self.root/'current_session.json'))['session']).resolve()
        if not path.is_relative_to(self.root/'data'):raise ValueError('Session must be inside local data root')
        return path

    def status(self):
        session=self.current();s=self.p.state(session)
        from .local_extensions import pending
        _,extension=pending(self)
        return dict(backend='local_lqcs',synthetic=False,session=str(session),
            device_id=self.config['device_id'],qubit_id=self.config['qubit_id'],
            workflow=RouteState.from_dict(s['route']).context(),attempts=len(s['attempts']),
            pending=[a['index'] for a in s['attempts'] if a['status']=='pending_review']+(['extension:'+extension['id']] if extension else []),
            extension_pending=extension,
            human_records=str(session/'dateset'),model_records=str(session/'dataset_model'),
            training_delivery=str(self.root/'training_data'/session.name))

    def route_plan(self):
        from .full_route import RouteState,LOCAL_WORKFLOW_VERSION,EXTENSIONS,new_local_route
        return dict(active=self.status()['workflow'],recommended=new_local_route().context(),
                    conditional_extensions=list(EXTENSIONS),hardware_submitted=False)

    def experiments(self):
        from .local_experiments import experiment_catalog
        return experiment_catalog(self.status()['workflow'])

    def pending(self):
        session=self.current();s=self.p.state(session)
        items=[a for a in s['attempts'] if a['status']=='pending_review']
        if len(items)!=1:raise ValueError('Exactly one pending experiment is required')
        item=items[0];attempt=session/item['path']
        return session,s,item,attempt,self.p.read(attempt/'observation.json'),self.p.read(attempt/'analysis.json')

    def seed_snapshot(self,session):
        snapshot=copy.deepcopy(self.p.read(session/'hardware_snapshot.json'))
        s=self.p.state(session);updates={}
        for step in s['completed_steps']:
            if step.get('step_index') not in s.get('invalid_context_step_indices',[]):
                updates.update(step['calibrated_parameters'])
        q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
        for key,native,lo in [('readout_frequency_hz','fread','fc_read'),('drive_frequency_hz','f10','fc')]:
            if key in updates:
                if native=='f10' and 'f21' in q:q['f21']+=updates[key]/1e9-q[native]
                side=q[native]-q[lo];q[native]=updates[key]/1e9;q[lo]=q[native]-side
        for key,native in [('pi_amplitude','PiGate'),('pi_over_2_amplitude','PiHalf')]:
            if key in updates:q[native]['amp']=updates[key]
        if 'z_bias' in updates:q['ReadIn']['zpa']=updates['z_bias']
        snapshot.update(seed_session=str(session),seed_parameters=updates,
            source='saved snapshot plus accepted settings; no Registry query')
        from .local_extensions import apply_accepted
        return apply_accepted(self,snapshot)

    def new(self):
        if getattr(self,'_bound_session',None) is not None:
            raise ValueError('A bound local agent cannot switch sessions; create another bound agent')
        source=self.current();old=self.p.state(source)
        from .local_extensions import pending
        if pending(self)[1]:raise ValueError('Review pending extension first')
        if any(a['status']=='pending_review' for a in old['attempts']):raise ValueError('Review current experiment first')
        self.p.require_no_uncertain_tasks(source)
        snapshot=self.seed_snapshot(source)
        sid=f"{self.config['device_id']}-{self.config['qubit_id']}-"+self.p.datetime.now(self.p.TZ).strftime('%Y%m%dT%H%M%S%f')
        session=self.root/'data'/sid
        with SessionLock(self.root):
            session.mkdir(parents=True,exist_ok=False)
            s=self.p.state(session);s['identity']=[self.config['device_id'],self.config['qubit_id'],sid]
            self.p.save(session/'session.json',s)
            self.p.save(session/'hardware_snapshot.json',snapshot)
            from .stage_skills import pin_skills
            pin_skills(self.root,session)
            config=copy.deepcopy(self.config)
            config.setdefault('automatic_plots',False)
            config.setdefault('generate_training',False)
            self.p.save(session/'agent_config.json',config)
            self.p.save(session/'session_origin.json',dict(created_at=self.p.now(),seed_session=str(source),
                backend='local_lqcs',synthetic=False,all_stages_require_new_measurement=True))
            self.p.save(project_file(self.root/'current_session.json'),dict(session=str(session)))
        return session

    def tool(self,value):
        from .local_experiments import STAGE_REQUESTS,deferred_experiment
        from .local_extensions import name
        if name(value):return 'local.'+name(value)
        deferred=deferred_experiment(value)
        if deferred:raise ValueError('该实验待接入本地真机后端：'+deferred['name']+'；'+deferred['reason'])
        if value in STAGE_REQUESTS:return STAGE_REQUESTS[value][0]
        value=ALIASES.get(value,value if value.startswith('sq.') else 'sq.'+value)
        if value not in CLOUD_TOOLS or value in {'sq.xeb','sq.s21_power2d'}:
            raise ValueError('Experiment has no validated local execution mapping')
        return value

    def scan(self,tool,scan):
        defaults=self.config['default_scans'].get(tool,{})
        result=copy.deepcopy(defaults)
        if scan is not None:result.update(scan)
        if tool=='sq.s21_zpa2d':
            result['zpa_center']=0.0
            result['zpa_span']=ZPA2D_BIAS_Z_LIMITS[1]-ZPA2D_BIAS_Z_LIMITS[0]
        return result

    @staticmethod
    def _lock_zpa2d_scan(scan):
        locked=copy.deepcopy(scan) if isinstance(scan,dict) else {}
        locked['zpa_center']=0.0
        locked['zpa_span']=ZPA2D_BIAS_Z_LIMITS[1]-ZPA2D_BIAS_Z_LIMITS[0]
        return locked

    def _effective_zpa_limits(self):
        parameter_limits=self.config.get('parameter_limits',{}).get('z_bias')
        read_window=self.config.get('read_window_zpa_limits')
        if not parameter_limits or not read_window:
            return None
        low=max(float(parameter_limits[0]),float(read_window[0]))
        high=min(float(parameter_limits[1]),float(read_window[1]))
        return [low,high] if low<=high else None

    def _zpa_limit_details(self,scan,limits=None):
        limits=self._effective_zpa_limits() if limits is None else limits
        if limits is None or not isinstance(scan,dict):return None
        try:
            center=float(scan['zpa_center']);span=float(scan['zpa_span'])
        except (KeyError,TypeError,ValueError):return None
        low=center-span/2.;high=center+span/2.
        max_span=max(0.,2.*min(center-limits[0],limits[1]-center)) if limits[0]<=center<=limits[1] else 0.
        return dict(limits=limits,center=center,span=span,low=low,high=high,
            max_span=max_span,invalid=low<limits[0] or high>limits[1])

    def _latest_reviewable_spectroscopy_step(self, state):
        invalid=set(state.get('invalid_context_step_indices',[]))
        for step in reversed(state.get('completed_steps',[])):
            if step.get('experiment')!='sq.spectroscopy' or step.get('step_index') in invalid:
                continue
            index=step.get('step_index')
            if type(index) is int and index>0:
                return index
        return None

    def _normalize_controller_owned_fields(self, label):
        """Canonicalize online-only scan fields before semantic validation.

        The deployed schema includes fields added after the training contract.
        Their presence can select a controller branch, but the branch values
        come from session state or deterministic local defaults.
        """
        if not isinstance(label,dict):
            return label
        tool=label.get('next_experiment')
        scan=label.get('next_experiment_parameters')
        if not isinstance(scan,dict):
            return label
        from .cloud_contract import CONTROLLER_OWNED_SCAN_FIELDS
        owned=set(scan)&set(CONTROLLER_OWNED_SCAN_FIELDS)
        if not owned:
            return label
        normalized=copy.deepcopy(label)
        params=normalized['next_experiment_parameters']
        notes=[]
        if tool=='sq.spectroscopy' and 'reuse_source_step' in params:
            state=self.p.state(self.current())
            source_step=self._latest_reviewable_spectroscopy_step(state)
            if source_step is None:
                params.pop('reuse_source_step',None)
                notes.append('removed reuse_source_step: no reviewed spectroscopy source exists; fresh spectroscopy remains')
            else:
                normalized['next_experiment_parameters']={'reuse_source_step':source_step}
                params=normalized['next_experiment_parameters']
                notes.append(f'fixed reuse_source_step={source_step} from latest reviewed spectroscopy')
        defaults=self.config.get('default_scans',{}).get(tool,{})
        for key in sorted((set(params)&set(CONTROLLER_OWNED_SCAN_FIELDS)) - {'reuse_source_step'}):
            if key in defaults:
                params[key]=copy.deepcopy(defaults[key])
                notes.append(f'fixed {key} from controller default')
            else:
                params.pop(key,None)
                notes.append(f'dropped unsupported controller-only field {key}')
        if notes:
            try:
                _,_,_,attempt,_,_=self.pending()
                self.p.save(attempt/'controller-normalization.json',dict(
                    original_label=label,normalized_label=normalized,notes=notes,
                    controller_owned_fields=sorted(CONTROLLER_OWNED_SCAN_FIELDS)))
            except (ValueError,FileNotFoundError):
                pass
        return normalized

    def _zpa_limit_message(self,scan,reason='Read-window ZPA exceeds confirmed limits'):
        details=self._zpa_limit_details(scan)
        if not details or not details['invalid']:return reason
        limits=json.dumps(details['limits'],ensure_ascii=False)
        return (f'{reason}; z_bias 允许 {limits}；当前 zpa_center={details["center"]}, '
            f'zpa_span={details["span"]} 需要扫描 [{details["low"]}, {details["high"]}]，'
            f'当前 zpa_span={details["span"]} 不可行，请改为 zpa_span <= {details["max_span"]}。')

    def _actionable_rejection_reason(self,exc,label,item):
        reason=str(exc)
        if isinstance(label,dict) and label.get('next_experiment')=='sq.s21_zpa2d':
            params=label.get('next_experiment_parameters')
            if isinstance(params,dict):
                scan=self.scan('sq.s21_zpa2d',params)
                if reason in {'Outside configured local limits: z_bias',
                              'Read-window ZPA exceeds confirmed limits'}:
                    return self._zpa_limit_message(scan,reason)
        if reason=='Outside configured local limits: z_bias':
            limits=self.config.get('parameter_limits',{}).get('z_bias')
            if limits:
                return f'Outside configured local limits: z_bias；z_bias 允许 {json.dumps(limits,ensure_ascii=False)}。'
        return reason

    def _controller_zpa_fallback(self,label,item):
        if not isinstance(label,dict) or label.get('next_experiment')!='sq.s21_zpa2d':return None
        params=label.get('next_experiment_parameters')
        if not isinstance(params,dict):return None
        details=self._zpa_limit_details(self.scan('sq.s21_zpa2d',params))
        if not details or not details['invalid'] or details['max_span']<=0:return None
        adjusted=copy.deepcopy(label)
        # Keep the adjusted edge strictly inside the configured interval so
        # binary floating-point round-off cannot turn a feasible edge into a
        # second rejection (e.g. 0.9000000000000001 > 0.9).
        adjusted['next_experiment_parameters']['zpa_span']=max(
            0., details['max_span'] - max(1e-12, abs(details['max_span'])*1e-12))
        try:
            self.validate(adjusted)
        except ValueError:
            return None
        return adjusted,details

    def _controller_route_fallback(self,label,item):
        """Repeated identical route-order rejections no longer park the target
        for human review: keep the model's calibrated parameters and enforce
        the workflow's required next experiment with controller defaults."""
        if not isinstance(label,dict):return None
        tool=label.get('next_experiment')
        if tool not in CLOUD_TOOLS or tool in OPTIONAL_TOOLS:return None
        try:
            session,s,_,_,obs,_=self.pending()
            route=RouteState.from_dict(s['route'])
            preview=route.after_review(item['stage_id'],
                self.p.measurement_batch_id(obs,self.p.sha256_json(obs)),label,
                obs['current_parameters'],
                reused_measurement=__import__('qmagent.saved_spectrum',fromlist=['is_review']).is_review(obs),
                check_next_stage=False)
            required=preview.context()['next_experiment']
        except (ValueError,KeyError,TypeError):
            return None
        if required==tool or required=='FINISH':return None
        forced=copy.deepcopy(label)
        forced['next_experiment']=required
        forced['next_experiment_parameters']={}
        try:
            self.validate(forced,source='controller',normalize_bounds=False)
        except ValueError:
            return None
        return forced,required

    def _controller_repeat_fallback(self,label,item):
        """Identical-repeat recovery following the skill's backtracking order.

        sq.iqraw: try the strongest measured spectroscopy f10 candidate not yet
        tried; if none remain, scan the uncovered part of the authorized drive
        range. Other stages: re-measure once with controller default scans.
        Returns (label, details) or None; never submits hardware itself."""
        if not isinstance(label,dict):return None
        try:
            session,s,_,_,obs,_=self.pending()
        except (ValueError,KeyError,TypeError):
            return None
        def read_attempt(a,name):
            try:return self.p.read(session/'attempts'/f"{a['index']:04d}"/name)
            except Exception:return None
        def checked(candidate,details):
            try:
                self.validate(candidate,source='controller',normalize_bounds=False)
                return candidate,details
            except ValueError:
                routed=self._controller_route_fallback(candidate,item)
                if routed:
                    return routed[0],dict(details,required_next_experiment=routed[1])
            return None
        lo,hi=self.config['parameter_limits']['drive_frequency_hz']
        if item.get('tool')=='sq.iqraw':
            tried=set();covered=[];candidates=[]
            for a in s['attempts']:
                o=read_attempt(a,'observation.json')
                if o and isinstance(o.get('current_parameters',{}).get('drive_frequency_hz'),(int,float)):
                    tried.add(float(o['current_parameters']['drive_frequency_hz']))
                if a.get('tool')!='sq.spectroscopy':continue
                an=read_attempt(a,'analysis.json') or {}
                for c in an.get('candidates') or []:
                    f=c.get('frequency_hz')
                    if isinstance(f,(int,float)) and math.isfinite(f) and c.get('kind','peak')=='peak':
                        candidates.append((float(c.get('prominence_snr') or 0.),float(f),c.get('candidate_id')))
                if o:
                    xs=[pt.get('frequency_hz') for pt in o.get('cloud_points',[]) if isinstance(pt,dict)]
                    xs=[x for x in xs if isinstance(x,(int,float))]
                    sweep=o.get('sweep') or {}
                    if xs:covered.append((min(xs),max(xs)))
                    elif isinstance(sweep.get('frequency_center_hz'),(int,float)):
                        c0,w=sweep['frequency_center_hz'],sweep.get('frequency_span_hz',0)
                        covered.append((c0-w/2,c0+w/2))
            for step in s.get('completed_steps',[]):
                v=(step.get('calibrated_parameters') or {}).get('drive_frequency_hz')
                if isinstance(v,(int,float)):tried.add(float(v))
            for snr,f,cid in sorted(candidates,reverse=True):
                if not lo<=f<=hi or any(abs(f-t)<=2.5e6 for t in tried):continue
                result=checked(dict(calibration_success=False,calibrated_parameters={'drive_frequency_hz':f},
                    calibration_reason=('控制器回退（skill回退顺序）：模型重复提交相同实验无新信息；改试未测能谱候选%s，'
                                        'f10=%.0f Hz（prominence SNR=%.2f），新采IQ验证。'%(cid,f,snr)),
                    next_action='continue',next_experiment='sq.iqraw',next_experiment_parameters={}),
                    dict(rule='untried_spectroscopy_candidate',candidate_id=cid,frequency_hz=f,
                         prominence_snr=snr,tried_frequencies_hz=sorted(tried)))
                if result:return result
            # No untried peak: look for the widest authorized interval not yet scanned.
            gaps=[];cursor=lo
            for a,b in sorted(covered):
                if a>cursor:gaps.append((cursor,min(a,hi)))
                cursor=max(cursor,b)
            if cursor<hi:gaps.append((cursor,hi))
            gaps=[(a,b) for a,b in gaps if b-a>=20e6]
            if gaps:
                a,b=max(gaps,key=lambda g:g[1]-g[0]);span=min(b-a,1e9);center=(a+b)/2
                result=checked(dict(calibration_success=False,calibrated_parameters={},
                    calibration_reason=('控制器回退（skill回退顺序）：所有已测能谱候选均已试过且IQ无分离；'
                                        '扫描授权范围内未覆盖区间 %.0f-%.0f Hz 寻找新f10候选。'%(center-span/2,center+span/2)),
                    next_action='continue',next_experiment='sq.spectroscopy',
                    next_experiment_parameters=dict(frequency_center_hz=center,frequency_span_hz=span,frequency_points=201)),
                    dict(rule='uncovered_spectroscopy_range',center_hz=center,span_hz=span,covered_hz=sorted(covered)))
                if result:return result
            return None
        tool=label.get('next_experiment')
        if tool not in CLOUD_TOOLS or tool in OPTIONAL_TOOLS:return None
        repeated=self.scan(tool,label.get('next_experiment_parameters') or {})
        options=[({},'controller_default_scan_retry')]
        for key in ('amplitude_points','delay_points','frequency_points'):
            if isinstance(repeated.get(key),int):
                options.append(({key:repeated[key]+2},'controller_point_count_retry'));break
        for params,rule in options:
            if self.scan(tool,params)==repeated:continue
            result=checked(dict(label,next_action='repeat_modified',next_experiment_parameters=params,
                calibration_reason=(str(label.get('calibration_reason') or '')+
                    ' ｜控制器回退：模型重复提交相同参数，改用新的扫描参数重测一次。')[:2000]),
                dict(rule=rule,tool=tool,next_experiment_parameters=params))
            if result:return result
        return None

    @staticmethod
    def _clip_local(value, low, high, fallback):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            value=fallback
        return min(max(float(value), float(low)), float(high))

    @staticmethod
    def _clip_count(value, high, fallback):
        if type(value) is not int:
            value=fallback
        return max(5, min(501, int(high), value))

    def _normalize_local_bounds(self,label,item):
        if not isinstance(label,dict):return label
        normalized=self._normalize_controller_owned_fields(label)
        normalized=copy.deepcopy(normalized)
        notes=[]
        updates=normalized.get('calibrated_parameters',{})
        if isinstance(updates,dict):
            for key,value in list(updates.items()):
                limits=self.config.get('parameter_limits',{}).get(key)
                if limits and isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
                    lower=max(float(limits[0]),1e-12) if key in {'pi_amplitude','pi_over_2_amplitude'} else float(limits[0])
                    clipped=self._clip_local(value,lower,float(limits[1]),lower)
                    if clipped!=value:
                        updates[key]=clipped;notes.append(f'clipped calibrated {key} to [{lower}, {limits[1]}]')
                elif key in {'t1_us','t2_star_us','t2_echo_us'} and isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value<=0:
                    updates[key]=1e-12;notes.append(f'clipped calibrated {key} to positive minimum')
                elif key in {'pi_amplitude','pi_over_2_amplitude'} and isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value<=0:
                    updates[key]=1e-12;notes.append(f'clipped calibrated {key} to positive minimum')

        tool=normalized.get('next_experiment')
        params=normalized.get('next_experiment_parameters')
        if not isinstance(params,dict) or tool not in CLOUD_TOOLS:
            return normalized
        params=normalized['next_experiment_parameters']
        merged=self.scan(tool,params)
        snapshot=self.seed_snapshot(self.current())
        qubit=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
        defaults=self.config.get('default_scans',{}).get(tool,{})
        next_stage_id=item.get('stage_id')
        try:
            route_state=RouteState.from_dict(self.p.state(self.current())['route'])
            next_stage=route_state.next_stage()
            if next_stage is not None and next_stage.tool==tool:
                next_stage_id=next_stage.stage_id
            else:
                candidates=[stage for stage in route_state.route if stage.tool==tool]
                if candidates:next_stage_id=candidates[0].stage_id
        except (KeyError,ValueError):
            pass

        if tool in {'sq.s21','sq.s21_df','sq.s21_zpa2d','sq.spectroscopy'}:
            drive=tool=='sq.spectroscopy'
            key='drive_frequency_hz' if drive else 'readout_frequency_hz'
            limits=self.config['parameter_limits'][key]
            lower=max(1e-6,float(limits[0]));upper=min(20e9-1e-6,float(limits[1]))
            max_span=min(1e9 if drive else 300e6,upper-lower)
            if max_span>0:
                center_default=defaults.get('frequency_center_hz',qubit['f10' if drive else 'fread']*1e9)
                span_default=defaults.get('frequency_span_hz',20e6)
                span=self._clip_local(merged.get('frequency_span_hz'),1e-6,max_span,span_default)
                center_low=lower+span/2.;center_high=upper-span/2.
                center=self._clip_local(merged.get('frequency_center_hz'),center_low,center_high,center_default)
                if {'frequency_center_hz','frequency_span_hz'} & set(params):
                    if params.get('frequency_center_hz')!=center:notes.append(f'clipped frequency_center_hz to [{center_low}, {center_high}]')
                    if params.get('frequency_span_hz')!=span:notes.append(f'clipped frequency_span_hz to [0, {max_span}]')
                    params['frequency_center_hz']=center;params['frequency_span_hz']=span
                count_high=self.config['max_points_per_experiment']
                if tool=='sq.spectroscopy':count_high-=2
                if tool=='sq.s21_df':count_high//=2
                if tool=='sq.s21_zpa2d':count_high//=max(5,int(merged.get('zpa_points',defaults.get('zpa_points',10))))
                if 'frequency_points' in params:
                    clipped=self._clip_count(merged.get('frequency_points'),count_high,defaults.get('frequency_points',101))
                    if clipped!=params['frequency_points']:notes.append(f'clipped frequency_points to 5..{count_high}')
                    params['frequency_points']=clipped

        if tool=='sq.s21_zpa2d':
            locked_center,locked_span=0.0,ZPA2D_BIAS_Z_LIMITS[1]-ZPA2D_BIAS_Z_LIMITS[0]
            if params.get('zpa_center')!=locked_center or params.get('zpa_span')!=locked_span:
                notes.append('locked zpa2d biasz scan to [-1.5, 1.5]')
            params['zpa_center']=locked_center;params['zpa_span']=locked_span
            if 'zpa_points' in params:
                frequency_points=int(params.get('frequency_points',merged.get('frequency_points',21)))
                high=self.config['max_points_per_experiment']//max(5,frequency_points)
                clipped=self._clip_count(merged.get('zpa_points'),high,defaults.get('zpa_points',10))
                if clipped!=params['zpa_points']:notes.append(f'clipped zpa_points to 5..{high}')
                params['zpa_points']=clipped

        if tool=='sq.piamp':
            key='pi_over_2_amplitude' if next_stage_id=='pi_half_calibration' else 'pi_amplitude'
            limits=self.config['parameter_limits'][key]
            lower=max(0.,float(limits[0]));upper=min(3.2,float(limits[1]))
            min_value=self._clip_local(merged.get('amplitude_min'),lower,upper,defaults.get('amplitude_min',lower))
            max_value=self._clip_local(merged.get('amplitude_max'),lower,upper,defaults.get('amplitude_max',upper))
            if max_value<=min_value:
                min_value=lower;max_value=upper
            if {'amplitude_min','amplitude_max'} & set(params):
                if params.get('amplitude_min')!=min_value:notes.append(f'clipped amplitude_min to [{lower}, {upper}]')
                if params.get('amplitude_max')!=max_value:notes.append(f'clipped amplitude_max to [{lower}, {upper}]')
                params['amplitude_min']=min_value;params['amplitude_max']=max_value
            if 'amplitude_points' in params:
                high=self.config['max_points_per_experiment']-2
                clipped=self._clip_count(merged.get('amplitude_points'),high,defaults.get('amplitude_points',41))
                if clipped!=params['amplitude_points']:notes.append(f'clipped amplitude_points to 5..{high}')
                params['amplitude_points']=clipped

        if tool in {'sq.ramsey_df','sq.t1','sq.t2_echo'}:
            delay_low=0.1 if tool=='sq.ramsey_df' and next_stage_id=='drive_refinement' and self.config.get('ramsey_phase_probe') and not (self.current()/'ramsey_phase_convention.json').exists() else 1e-9
            delay_high=1. if delay_low==.1 else 90.
            if next_stage_id=='ramsey_coherence':delay_high=20.
            if 'delay_max_us' in params:
                clipped=self._clip_local(merged.get('delay_max_us'),delay_low,delay_high,defaults.get('delay_max_us',delay_high))
                if clipped!=params['delay_max_us']:notes.append(f'clipped delay_max_us to [{delay_low}, {delay_high}]')
                params['delay_max_us']=clipped
            if 'programmed_detuning_mhz' in params:
                clipped=self._clip_local(merged.get('programmed_detuning_mhz'),.1,2.,defaults.get('programmed_detuning_mhz',.3))
                if clipped!=params['programmed_detuning_mhz']:notes.append('clipped programmed_detuning_mhz to [0.1, 2.0]')
                params['programmed_detuning_mhz']=clipped
            if 'delay_points' in params:
                high=33 if tool=='sq.ramsey_df' and delay_low==.1 else self.config['max_points_per_experiment']
                if tool=='sq.ramsey_df' and delay_low!=.1:high=min(high,self.config['max_points_per_experiment']//4)
                clipped=self._clip_count(merged.get('delay_points'),high,defaults.get('delay_points',17))
                if clipped!=params['delay_points']:notes.append(f'clipped delay_points to 5..{high}')
                params['delay_points']=clipped
                # The sign probe expands to 3 groups x (4 x delay_points + 2
                # references); only the declared 33-point / 402-point contract
                # fits compound_budget. Other explicit counts (e.g. 21 -> 258
                # points) can never be executed, so the controller owns this field.
                if (tool=='sq.ramsey_df' and delay_low==.1 and params['delay_points']!=33
                        and self.config.get('compound_point_budgets',{}).get('drive_refinement')==402):
                    notes.append('set delay_points to 33 for the declared 402-point Ramsey sign-probe contract')
                    params['delay_points']=33

        if notes:
            try:
                _,_,_,attempt,_,_=self.pending()
                self.p.save(attempt/'controller-boundary-clamp.json',dict(
                    original_label=label,normalized_label=normalized,notes=notes,
                    model_retries_before_clamp=2,controller_owned_fields='local bounds'))
            except (ValueError,FileNotFoundError):
                pass
        return normalized

    @staticmethod
    def _is_local_boundary_error(reason):
        return any(token in reason for token in (
            'Outside local parameter limits', 'Outside configured local limits',
            'Frequency scan out of supported range', 'Frequency outside local configured bounds',
            'Read-window ZPA exceeds', 'Amplitude outside', 'Delay must be',
            'Ramsey probe', 'Ramsey drive probe', 'sign-probe',
            'explicit window', 'controls outside supported range',
            'delay_points must', 'exact prospective', 'point budget',
            'Point budget', 'Local point budget', 'π/2幅度超出',
        ))

    @staticmethod
    def _same_model_rejection(first,second):
        if not isinstance(first,dict) or not isinstance(second,dict):return False
        first_label,second_label=first.get('label') or {},second.get('label') or {}
        return (first.get('code',first.get('reason','').split(';',1)[0]) ==
            second.get('code',second.get('reason','').split(';',1)[0]) and
            first_label.get('next_experiment')==second_label.get('next_experiment'))

    def check_plan(self,tool,scan,q):
        from qcal_control.legacy_plan import build
        from .local_extensions import name,build as extension_build
        if name(tool):return extension_build(tool,q,scan,self.config)['points']
        if tool=='sq.s21_zpa2d':
            scan=self._lock_zpa2d_scan(scan)
            details=self._zpa_limit_details(scan,limits=list(ZPA2D_BIAS_Z_LIMITS))
            if details and details['invalid']:
                raise ValueError(self._zpa_limit_message(scan,'Read-window ZPA exceeds confirmed limits'))
        points=build(self.tool(tool),q,scan,self.config['read_window_zpa_limits'])
        if len(points)>self.config['max_points_per_experiment']:raise ValueError('Local point budget exceeded')
        limits=self.config['parameter_limits']
        def check(key,value):
            allowed=ZPA2D_BIAS_Z_LIMITS if key=='z_bias' and tool=='sq.s21_zpa2d' else limits[key]
            if not within_limits(value,allowed):raise ValueError('Outside configured local limits: '+key)
        check('pi_amplitude',q['PiGate']['amp'])
        check('pi_over_2_amplitude',q['PiHalf']['amp'])
        check('z_bias',q['ReadIn']['zpa'])
        for point in points:
            patches=point['patches']
            check('readout_frequency_hz',patches.get('fread',q['fread'])*1e9)
            check('drive_frequency_hz',patches.get('f10',q['f10'])*1e9)
            check('z_bias',patches.get('ReadIn.zpa',q['ReadIn']['zpa']))
            for operation,delay,amp,phase in point['operations']:
                if amp is not None:check('pi_amplitude',amp)
        return points

    def prepare(self,tool,scan=None):
        from .local_experiments import STAGE_REQUESTS
        from .local_extensions import name,prepare as prepare_extension,pending
        if name(tool):return prepare_extension(self,tool,scan)
        if pending(self)[1]:raise ValueError('Review pending extension first')
        requested_experiment=tool
        requested_stage=STAGE_REQUESTS.get(tool,(None,None))[1]
        explicit_scan=scan
        tool=self.tool(tool);scan=self.scan(tool,scan);session=self.current();s=self.p.state(session)
        route=RouteState.from_dict(s['route'])
        if requested_stage and requested_stage not in {stage.stage_id for stage in route.route}:
            raise ValueError('该独立实验已接入新版路线，但当前是旧session；/route查看差异。请先处理待判断实验，再/new进入新版；旧记录会保留。')
        if any(a['status']=='pending_review' for a in s['attempts']):raise ValueError('Review pending acquisition first')
        if RouteState.from_dict(s['route']).next_stage() is None:raise ValueError('Session finished; use /new for a new calibration')
        if len(s['attempts'])>=self.config['max_experiments']:raise ValueError('Session experiment budget exhausted')
        stage=route.stage_for(tool).stage_id
        from .sq_resume import acquisition_call_budget
        calls,call_limit=acquisition_call_budget(s['attempts'],self.config,tool,stage)
        if calls>=call_limit:raise ValueError('Tool budget exhausted')
        snapshot=self.seed_snapshot(session)
        q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
        stage=RouteState.from_dict(s['route']).stage_for(tool).stage_id
        if requested_stage and requested_stage!=stage:
            raise ValueError('所选实验阶段为'+requested_stage+'，当前同工具对应'+stage+'；请按/route完成前置阶段，避免把π/2当π或把T2*当校频。')
        if stage=='pi_half_calibration' and not (explicit_scan and 'amplitude_max' in explicit_scan):
            scan['amplitude_max']=min(self.config['parameter_limits']['pi_over_2_amplitude'][1],2.2*q['PiHalf']['amp'])
        if stage=='ramsey_coherence' and not (explicit_scan and 'delay_max_us' in explicit_scan):
            scan['delay_max_us']=20.
        self.check_plan(tool,scan,q)
        plan=self.p.prepare_plan(session,tool,scan,self.config['qubit_id'],self.config['read_window_zpa_limits'],effective_snapshot=snapshot)
        if tool=='sq.spectroscopy' and self.config.get('spectroscopy_variant')=='gaussian_pi':
            from qcal_control.legacy_plan import pulsed_spectroscopy_plan
            plan=pulsed_spectroscopy_plan(plan)
            self.p.save(session/'prepared_plan.json',plan)
        stage=RouteState.from_dict(s['route']).stage_for(tool).stage_id
        if stage=='pi_half_calibration':
            from qcal_control.legacy_plan import pi_half_plan
            plan=pi_half_plan(plan)
            low,high=self.config['parameter_limits']['pi_over_2_amplitude']
            if any(not low<=point['coordinates']['amplitude']<=high for point in plan['points'] if point['role']=='signal'):
                raise ValueError('π/2幅度超出已配置的独立边界')
            self.p.save(session/'prepared_plan.json',plan)
        if tool=='sq.ramsey_df' and self.config.get('ramsey_phase_probe') and stage!='ramsey_coherence':
            from qcal_control.legacy_plan import ramsey_phase_probe_plan,attach_ramsey_convention
            path=session/'ramsey_phase_convention.json'
            if path.exists():
                convention=self.p.read(path)
                plan=attach_ramsey_convention(plan,convention,self.p.sha256_json(convention))
            else:
                from .full_route import LOCAL_WORKFLOW_VERSION
                controls=(dict(drive_offset_hz=-1e6,phase_detuning_mhz=1.,delay_max_us=.5)
                    if s['route']['workflow_version']==LOCAL_WORKFLOW_VERSION else {})
                # Explicit model scan values must reach the executed probes.
                # Defaults apply only to omitted fields, never overwrite them.
                if explicit_scan and 'delay_max_us' in explicit_scan:
                    value=explicit_scan['delay_max_us']
                    if not .1<=value<=1.:
                        raise ValueError('Ramsey sign-probe delay_max_us supports 0.1..1.0 us; explicit window was not executed')
                    controls['delay_max_us']=value
                if explicit_scan and 'programmed_detuning_mhz' in explicit_scan:
                    controls['phase_detuning_mhz']=explicit_scan['programmed_detuning_mhz']
                plan=ramsey_phase_probe_plan(plan,**controls)
            from .sq_resume import compound_budget
            allowed=compound_budget(plan,self.config,stage)
            plan['execution_budget']=dict(base_points=self.config['max_points_per_experiment'],
                allowed_points=allowed,stage_id=stage,compound_point_budgets=self.config.get('compound_point_budgets',{}))
            limits=self.config['parameter_limits']['drive_frequency_hz']
            if any(not limits[0]<=point['patches'].get('f10',q['f10'])*1e9<=limits[1] for point in plan['points']):
                raise ValueError('Ramsey drive probe exceeds authorized range')
            self.p.save(session/'prepared_plan.json',plan)
        if stage=='ramsey_coherence':
            plan['excitation_variant']='Four-phase Ramsey coherence measurement; no frequency or gate update'
            self.p.save(session/'prepared_plan.json',plan)
        plan['requested_experiment']=requested_experiment
        if self.config.get('runtime_execution_config'):
            plan['runtime_execution_config']=self.config['runtime_execution_config']
        self.p.save(session/'prepared_plan.json',plan)
        return plan

    def run(self,tool,scan=None):
        if self.tool(tool)=='sq.spectroscopy' and scan and 'reuse_source_step' in scan:
            if set(scan)!={'reuse_source_step'}:raise ValueError('Review and hardware scan parameters cannot be mixed')
            from .saved_spectrum import ingest_review
            return ingest_review(self,scan['reuse_source_step'])
        self.prepare(tool,scan)
        return self.p.acquire_plan(self.current(),self.current()/'prepared_plan.json',self.config['shots'])

    def final_iqraw(self):
        session=self.current();state=self.p.state(session)
        if any(a['status']=='pending_review' for a in state['attempts']):
            raise ValueError('Final IQ requires all calibration attempts to be reviewed')
        route=RouteState.from_dict(state['route'])
        if route.next_stage() is not None:
            raise ValueError('Final IQ requires the calibration workflow to be complete')
        existing=session/'final_iq'/'status.json'
        if existing.exists():
            result=self.p.read(existing)
            if result.get('status')=='completed':return result
            raise ValueError('Final IQ record already exists but is incomplete')
        snapshot=self.seed_snapshot(session)
        qubit=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
        scan=self.scan('sq.iqraw',{})
        self.check_plan('sq.iqraw',scan,qubit)
        self.p.prepare_plan(session,'sq.iqraw',scan,self.config['qubit_id'],
                            self.config['read_window_zpa_limits'],effective_snapshot=snapshot,auxiliary=True)
        return self.p.acquire_plan(session,session/'prepared_plan.json',self.config['shots'])

    def context(self):
        from .local_extensions import pending,context
        if pending(self)[1]:return context(self)
        session,s,item,attempt,obs,analysis=self.pending()
        route=RouteState.from_dict(s['route']);workflow=route.context()
        preview=RouteState.from_dict(route.to_dict())
        preview.record_attempt(item['stage_id'],self.p.measurement_batch_id(obs,self.p.sha256_json(obs)),accepted=False,reused_measurement=__import__('qmagent.saved_spectrum',fromlist=['is_review']).is_review(obs))
        workflow['after_current']=preview.context()
        # The preview applies no parameter update, so its next_experiment can
        # contradict the route effect of the model's own change. State the
        # invalidation rule up front; the served model sees after_current only.
        workflow['after_current']['parameter_update_rule']=(
            '该预览未套用本次决策的参数更新：若更新 z_bias、drive_frequency_hz、pi_amplitude 或 pi_over_2_amplitude，'
            '已记录的下游阶段会置为 stale，须先重做其中最早的必做阶段；'
            'drive_refinement 阶段更新 drive_frequency_hz 且 |Δf|≥500000 Hz 时，'
            'pi_calibration 与 pi_half_calibration 均不保留，next_experiment 须先为 sq.piamp。')
        from .input_summary import compact_physical_context
        from .local_calibration_policy import retry_state
        from .stage_skills import select_skills
        if item['tool']=='sq.iqraw':
            from .calibration_progress import add_progress_evidence
            add_progress_evidence(analysis,s,obs['current_parameters'],item['index'])
        selection=select_skills(self.root,session,stage_id=item['stage_id'],analysis=analysis,state=s)
        self.p.save(attempt/'skill_selection.json',{k:v for k,v in selection.items() if k!='text'})
        from .sq_resume import acquisition_call_budget
        calls,call_limit=acquisition_call_budget(s['attempts'],self.config,item['tool'],item['stage_id'])
        return compact_physical_context(dict(completed_steps=s['completed_steps'],experiment=item['tool'],
            context_corrections=s.get('context_corrections',[]),invalid_context_step_indices=s.get('invalid_context_step_indices',[]),
            target=dict(device_id=self.config['device_id'],qubit_id=self.config['qubit_id']),
            calibration_skill=selection['text'],local_retry_policy=retry_state(s,item),
            readout_trial_history=__import__('qmagent.spectral_trials',fromlist=['readout_trials']).readout_trials(s,analysis),
            spectral_trial_history=__import__('qmagent.spectral_trials',fromlist=['spectral_trials']).spectral_trials(s,obs['current_parameters'],item['tool']),
            calibration_before=obs['current_parameters'],scan=obs.get('sweep',{}),acquisition=obs.get('acquisition',{}),
            analysis_tool_output=analysis,workflow=workflow,workflow_version=workflow['workflow_version'],
            current_stage_id=item['stage_id'],parameter_revision=route.parameter_revision,
            acquisition_coverage=analysis.get('acquisition_coverage',{}),
            local_execution_limits=dict(remaining_decisions=self.config['max_experiments']-len(s['attempts']),
                current_tool_call_budget=dict(tool=item['tool'],stage_id=item['stage_id'],
                    used=calls,limit=call_limit,remaining=max(0,call_limit-calls)),
                allowed_scan_keys={k:sorted(v) for k,v in __import__('qmagent.cloud_contract',fromlist=['model_scan_keys']).model_scan_keys().items()},read_window_zpa_limits=self.config['read_window_zpa_limits'],
                zpa_scope='ReadIn.zpa, platform amplitude',max_delay_us=90,
                max_points_per_experiment=self.config.get('compound_point_budgets',{}).get(item['stage_id'],self.config['max_points_per_experiment']),
                base_point_limit=self.config['max_points_per_experiment'],compound_point_budgets=self.config.get('compound_point_budgets',{}),shots=self.config['shots'],
                stage_call_budgets=self.config.get('stage_call_budgets',{}),
                parameter_limits=self.config['parameter_limits'],default_scans=self.config['default_scans'],
                 stage_scan_overrides=dict(
                     pi_half_calibration=dict(amplitude_max_when_omitted=min(self.config['parameter_limits']['pi_over_2_amplitude'][1],2.2*obs['current_parameters'].get('pi_over_2_amplitude',0)) if 'pi_over_2_amplitude' in obs['current_parameters'] else '2.2 * current PiHalf amplitude, capped by authorized limit'),
                     ramsey_coherence=dict(delay_max_us_when_omitted=20.),
                     drive_refinement=dict(sign_probe_when_no_session_convention=bool(self.config.get('ramsey_phase_probe') and not (session/'ramsey_phase_convention.json').exists()),delay_max_us_when_omitted=.5,programmed_detuning_mhz_when_omitted=1.,explicit_sign_probe_delay_max_us_bounds=[.1,1.],delay_points_bounds=[5,33],explicit_values_override_defaults=True)),
                hardware_acquisition_count=sum(a.get('new_measurement',True) for a in s['attempts']),
                saved_review_count=sum(a.get('new_measurement') is False for a in s['attempts']),unsupported_tools=[],extensions_contract='local-extensions-v1; use explicit local extension entrypoints')))

    def validate(self,label,*,source="model",normalize_bounds=True):
        session,s,item,attempt,obs,analysis=self.pending()
        if source=='model':
            label=self._normalize_controller_owned_fields(label)
            if normalize_bounds:
                label=self._normalize_local_bounds(label,item)
        validate_cloud_label(label,item['tool'])
        allowed_updates={'readout_frequency_hz','drive_frequency_hz','pi_amplitude',
            'pi_over_2_amplitude','z_bias','t1_us','t2_star_us','t2_echo_us'}
        if set(label['calibrated_parameters'])-allowed_updates:
            raise ValueError('No local mapping for proposed calibrated parameter')
        if item['stage_id']=='pi_half_calibration' and set(label['calibrated_parameters'])-{'pi_over_2_amplitude'}:
            raise ValueError('π/2阶段只更新pi_over_2_amplitude，不能写π幅度')
        if item['stage_id']=='ramsey_coherence' and set(label['calibrated_parameters'])-{'t2_star_us'}:
            raise ValueError('T2*表征阶段只报告t2_star_us，频率校准需回退独立阶段')
        for key,value in label['calibrated_parameters'].items():
            limits=self.config['parameter_limits'].get(key)
            if limits and not within_limits(value,limits):raise ValueError('Outside local parameter limits: '+key)
            if key in {'t1_us','t2_star_us','t2_echo_us'} and value<=0:raise ValueError('Lifetime must be positive')
            if key in {'pi_amplitude','pi_over_2_amplitude'} and value<=0:raise ValueError('Calibrated pulse amplitude must be positive')
        if not obs.get('acquisition_coverage',{}).get('complete',False):
            raise ValueError('Incomplete acquisition requires explicit manual recovery, no automatic commit')
        if source=='model' and (self.root/'qcal-agent/skills/calibration-provisional-retry/SKILL.md').is_file():
            from .local_calibration_policy import validate_skill_label
            from .sq_resume import acquisition_call_budget
            calls,call_limit=acquisition_call_budget(s['attempts'],self.config,item['tool'],item['stage_id'])
            validate_skill_label(s,item,analysis,label,current_parameters=obs['current_parameters'],
                remaining_decisions=self.config['max_experiments']-len(s['attempts']),
                remaining_tool_calls=max(0,call_limit-calls))
        route=RouteState.from_dict(s['route'])
        route.after_review(item['stage_id'],self.p.measurement_batch_id(obs,self.p.sha256_json(obs)),
                           label,obs['current_parameters'],reused_measurement=__import__('qmagent.saved_spectrum',fromlist=['is_review']).is_review(obs))
        if label['next_experiment'] in CLOUD_TOOLS:
            snapshot=self.seed_snapshot(session)
            q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
            updates=label['calibrated_parameters']
            if 'readout_frequency_hz' in updates:q['fread']=updates['readout_frequency_hz']/1e9
            if 'drive_frequency_hz' in updates:q['f10']=updates['drive_frequency_hz']/1e9
            if 'pi_amplitude' in updates:q['PiGate']['amp']=updates['pi_amplitude']
            if 'pi_over_2_amplitude' in updates:q['PiHalf']['amp']=updates['pi_over_2_amplitude']
            if 'z_bias' in updates:q['ReadIn']['zpa']=updates['z_bias']
            if label['next_experiment']=='sq.spectroscopy' and 'reuse_source_step' in label['next_experiment_parameters']:
                from .saved_spectrum import validate_source
                validate_source(self,label['next_experiment_parameters']['reuse_source_step'],dict(z_bias=q['ReadIn']['zpa'],readout_frequency_hz=q['fread']*1e9))
            else:self.check_plan(label['next_experiment'],self.scan(label['next_experiment'],label['next_experiment_parameters']),q)
        return label

    def policy(self):
        from dataclasses import replace
        from .settings import load_settings
        from .credentials import resolve_api_key
        from .api_policy import ApiPolicy
        settings=load_settings(self.home)
        if settings.policy!='api':raise ValueError('Configure an API model for /model or /auto')
        if settings.api_key_env and not resolve_api_key(settings,self.home):
            raise ValueError('Model API key missing; set '+settings.api_key_env+' in this process')
        # A calibration decision is a short tool call. Keep its output bounded,
        # while honoring the configured transport and request timeout. A short
        # forced deadline can discard valid decisions during gateway delays.
        settings=replace(settings,max_new_tokens=min(settings.max_new_tokens,1024))
        return ApiPolicy(settings,config_home=self.home)

    def propose(self,policy=None):
        from .local_extensions import pending,propose
        if pending(self)[1]:return propose(self,policy)
        owned=policy is None;policy=policy or self.policy()
        try:
            # A resumed saved decision must retain the controller's earlier
            # rejection, otherwise the model can repeat the identical bad route.
            session,s,item,saved_attempt,_,_=self.pending()
            feedback=[json.loads(path.read_text(encoding='utf-8')) for path in
                      sorted(saved_attempt.glob('model_rejected_*.json'))[-3:]]
            retry_rejections=[]
            for retry in range(5):
                context=self.context()
                if feedback:context['controller_validation_feedback']=feedback
                started=time.monotonic()
                request_status=dict(state='requesting',started_at=self.p.now() if hasattr(self.p,'now') else None,
                    request_attempt=retry+1,model=policy.model,automatic_retry=retry>0)
                self.p.save(self.current()/'model_request_status.json',request_status)
                try:
                    label=self.validate(policy.decide_physical(context),normalize_bounds=False)
                    session,s,item,attempt,obs,_=self.pending()
                    self.p.save(attempt/'model_proposal.json',dict(label=label,source='model',model=policy.model,
                        observation_sha256=self.p.sha256_json(obs),route_sha256=self.p.sha256_json(s['route']),
                        generation=policy.last_generation,committed=False,
                        decision_system_prompt=getattr(policy,'last_physical_system_prompt',None)))
                    self.p.save(session/'model_request_status.json',dict(request_status,state='received',
                        seconds=time.monotonic()-started))
                    return label
                except ValueError as exc:
                    _,_,_,attempt,_,_=self.pending()
                    from .api_policy import is_model_transport_error
                    if is_model_transport_error(exc):
                        self.p.save(self.current()/'model_request_status.json',dict(request_status,state='waiting_model',
                            seconds=time.monotonic()-started,error_type=type(exc).__name__,
                            reason=str(exc),decision_received=False,hardware_resubmitted=False))
                        raise
                    model_label=getattr(policy,'last_label',None)
                    reason=self._actionable_rejection_reason(exc,model_label,item)
                    rejected=dict(
                        reason=reason,
                        code=reason.split(';',1)[0],
                        label=model_label,
                        controller_constraints={
                            key: self.config[key]
                            for key in ('parameter_limits', 'read_window_zpa_limits', 'default_scans')
                            if key in self.config
                        },
                    )
                    retry_rejections.append(rejected)
                    feedback.append(rejected)
                    previous=[int(f.stem.rsplit('_',1)[1]) for f in attempt.glob('model_rejected_*.json')]
                    rejection_index=max(previous,default=0)+1
                    self.p.save(attempt/f'model_rejected_{rejection_index:02d}.json',rejected)
                    print('Model proposal rejected: '+reason,flush=True)
                    self.p.save(self.current()/'model_request_status.json',dict(request_status,state='proposal_rejected',
                        seconds=time.monotonic()-started,reason=reason))
                    # Deterministic corrections whose answer is already stated by the
                    # rejection: apply on the first occurrence instead of spending
                    # four more model calls (2026-11-18, 1119 A5 diagnosis).
                    early=None
                    if reason.startswith('下一实验跳过必做阶段'):
                        routed=self._controller_route_fallback(model_label,item)
                        if routed:early=(routed[0],'controller_enforced_required_next_experiment_immediate',
                                         dict(required_next_experiment=routed[1]))
                    elif reason.startswith('同一实验以完全相同参数已提交'):
                        recovered=self._controller_repeat_fallback(model_label,item)
                        if recovered:early=(recovered[0],'controller_identical_repeat_backtrack',recovered[1])
                    if early:
                        forced,rule,extra=early
                        session,s,item,attempt,obs,_=self.pending()
                        record=dict(reason=reason,rejection_count=len(retry_rejections),original_label=model_label,
                            adjusted_label=forced,applied_rule=rule,details=extra,hardware_resubmitted=False)
                        self.p.save(attempt/'controller_fallback.json',record)
                        self.p.save(attempt/'model_proposal.json',dict(label=forced,source='model',
                            model=policy.model,observation_sha256=self.p.sha256_json(obs),
                            route_sha256=self.p.sha256_json(s['route']),generation=policy.last_generation,
                            committed=False,controller_fallback=record,
                            decision_system_prompt=getattr(policy,'last_physical_system_prompt',None)))
                        self.p.save(self.current()/'model_request_status.json',dict(request_status,
                            state='controller_fallback',seconds=time.monotonic()-started,reason=reason,
                            applied_rule=rule,hardware_resubmitted=False))
                        print('CONTROLLER FALLBACK '+rule+' '+json.dumps(forced,ensure_ascii=False),flush=True)
                        return forced
                    if retry==2 and reason.startswith('本批独立IQ最终门限未过'):
                        from .local_calibration_policy import downgrade_failed_iq_success
                        session,s,item,attempt,obs,analysis=self.pending()
                        forced=downgrade_failed_iq_success(analysis,item,model_label)
                        if forced is not None:
                            self.validate(forced,source='controller',normalize_bounds=False)
                            record=dict(reason=reason,rejection_count=3,
                                original_label=model_label,adjusted_label=forced,
                                applied_rule='controller_preserved_failed_iq_and_continued',
                                hardware_resubmitted=False)
                            self.p.save(attempt/'controller_fallback.json',record)
                            self.p.save(attempt/'model_proposal.json',dict(label=forced,source='controller',
                                model=policy.model,observation_sha256=self.p.sha256_json(obs),
                                route_sha256=self.p.sha256_json(s['route']),generation=policy.last_generation,
                                committed=False,controller_fallback=record))
                            self.p.save(self.current()/'model_request_status.json',dict(request_status,
                                state='controller_fallback',seconds=time.monotonic()-started,
                                rejection_count=3,model_retries_before_fallback=2,
                                hardware_resubmitted=False))
                            return forced
                    if retry==2 and self._is_local_boundary_error(reason):
                        forced=self._normalize_local_bounds(model_label,item)
                        if forced!=model_label:
                            try:
                                self.validate(forced,source='controller',normalize_bounds=False)
                            except ValueError:
                                forced=None
                            if forced is not None:
                                fallback_record=dict(
                                    reason=reason,
                                    rejection_count=3,
                                    original_label=model_label,
                                    adjusted_label=forced,
                                    applied_rule='controller_clamp_local_bounds_after_two_model_retries',
                                    hardware_resubmitted=False,
                                )
                                self.p.save(attempt/'controller_fallback.json',fallback_record)
                                session,s,item,attempt,obs,_=self.pending()
                                self.p.save(attempt/'model_proposal.json',dict(
                                    label=forced,source='model',model=policy.model,
                                    observation_sha256=self.p.sha256_json(obs),
                                    route_sha256=self.p.sha256_json(s['route']),
                                    generation=policy.last_generation,committed=False,
                                    controller_fallback=fallback_record,
                                    decision_system_prompt=getattr(policy,'last_physical_system_prompt',None)))
                                self.p.save(attempt/'controller-boundary-clamp.json',dict(
                                    original_label=model_label,normalized_label=forced,
                                    notes=['forced after initial feedback plus two model retries'],
                                    model_retries_before_clamp=2,controller_owned_fields='local bounds'))
                                self.p.save(self.current()/'model_request_status.json',dict(request_status,
                                    state='controller_fallback',seconds=time.monotonic()-started,
                                    rejection_count=3,model_retries_before_clamp=2,
                                    hardware_resubmitted=False))
                                return forced
                    if retry==4:
                        same_rejection=(len(retry_rejections)==5 and all(
                            self._same_model_rejection(retry_rejections[0],item)
                            for item in retry_rejections[1:]))
                        fallback=self._controller_zpa_fallback(model_label,item) if same_rejection else None
                        if fallback:
                            adjusted,details=fallback
                            fallback_record=dict(
                                reason=reason,
                                rejection_count=5,
                                original_label=model_label,
                                adjusted_label=adjusted,
                                applied_rule=dict(parameter='zpa_span',
                                    allowed_zpa_limits=details['limits'],
                                    zpa_center=details['center'],
                                    original_zpa_span=details['span'],
                                    adjusted_zpa_span=adjusted['next_experiment_parameters']['zpa_span']),
                                model_retry_count=5,
                                model_third_request=False,
                            )
                            self.p.save(attempt/'controller_fallback.json',fallback_record)
                            self.p.save(attempt/'model_proposal.json',dict(label=adjusted,source='model',
                                model=policy.model,observation_sha256=self.p.sha256_json(self.p.read(attempt/'observation.json')),
                                route_sha256=self.p.sha256_json(s['route']),
                                generation=policy.last_generation,committed=False,
                                controller_fallback=fallback_record,
                                decision_system_prompt=getattr(policy,'last_physical_system_prompt',None)))
                            self.p.save(self.current()/'model_request_status.json',dict(request_status,state='controller_fallback',
                                seconds=time.monotonic()-started,reason=reason,model_third_request=False,
                                adjusted_zpa_span=adjusted['next_experiment_parameters']['zpa_span']))
                            return adjusted
                        if fallback is None and reason.startswith('下一实验跳过必做阶段'):
                            forced_required=self._controller_route_fallback(model_label,item)
                        else:
                            forced_required=None
                        if forced_required:
                            forced,required=forced_required
                            fallback_record=dict(
                                reason=reason,
                                rejection_count=5,
                                original_label=model_label,
                                adjusted_label=forced,
                                applied_rule='controller_enforced_required_next_experiment',
                                required_next_experiment=required,
                                model_retry_count=5,
                                hardware_resubmitted=False)
                            self.p.save(attempt/'controller_fallback.json',fallback_record)
                            self.p.save(attempt/'model_proposal.json',dict(label=forced,source='model',
                                model=policy.model,
                                observation_sha256=self.p.sha256_json(self.p.read(attempt/'observation.json')),
                                route_sha256=self.p.sha256_json(s['route']),
                                generation=policy.last_generation,committed=False,
                                controller_fallback=fallback_record,
                                decision_system_prompt=getattr(policy,'last_physical_system_prompt',None)))
                            self.p.save(self.current()/'model_request_status.json',dict(request_status,
                                state='controller_fallback',seconds=time.monotonic()-started,reason=reason,
                                adjusted_next_experiment=required))
                            return forced
                        raise
                except Exception as exc:
                    response=getattr(exc,'response',None)
                    self.p.save(self.current()/'model_request_status.json',dict(request_status,state='failed',
                        seconds=time.monotonic()-started,error_type=type(exc).__name__,
                        http_status=getattr(response,'status_code',None)))
                    raise
        finally:
            if owned:policy.close()

    def accept_model(self):
        from .local_extensions import pending,review
        _,extension=pending(self)
        if extension:
            folder=self.current()/extension['path'];proposal=self.p.read(folder/'model_proposal.json')
            if proposal['observation_sha256']!=self.p.sha256_json(self.p.read(folder/'observation.json')):raise ValueError('Stale extension proposal')
            return review(self,proposal['label'],source='model',model=proposal['model'])
        session,s,item,attempt,obs,_=self.pending();proposal=self.p.read(attempt/'model_proposal.json')
        if (proposal['observation_sha256']!=self.p.sha256_json(obs)
                or proposal['route_sha256']!=self.p.sha256_json(s['route'])):
            raise ValueError('Stale model proposal; no decision committed')
        label=self.validate(proposal['label'])
        self.p.review(session,self.write_label(attempt,label),
                      source='model',model=proposal['model'],decision_system_prompt=proposal.get('decision_system_prompt'))
        return label

    def write_label(self,attempt,label):
        path=attempt/'model_proposal_label.json';self.p.save(path,label);return path

    def human_review(self,path):
        from .local_extensions import pending,review
        if pending(self)[1]:return review(self,self.p.read(Path(path)),source='human')
        label=self.p.read(Path(path));self.validate(label,source="human")
        self.p.review(self.current(),Path(path),source='human')
        return label

    def auto(self,count):
        if type(count) is not int or not 1<=count<=self.config['max_experiments']:
            raise ValueError('Invalid bounded experiment count')
        # Resolve credentials before any acquisition can be submitted.
        policy=self.policy()
        try:
            from .api_policy import is_model_transport_error
            from .model_decision_recovery import propose_saved_decision
            def propose_current():
                try:
                    return self.propose(policy)
                except Exception as exc:
                    if not is_model_transport_error(exc):raise
                    return propose_saved_decision(self,policy,max_attempts=5,
                        initial_failure=exc)
            for iteration in range(count):
                from .local_extensions import pending as extension_pending
                if extension_pending(self)[1]:
                    propose_current();label=self.accept_model()
                    print('EXTENSION MODEL DECISION '+json.dumps(label,ensure_ascii=False),flush=True)
                    if label['next_action'] in {'finish','escalate_human','discard_record'} or iteration==count-1:return
                    # Extension validation limits model retries to previously
                    # declared physical bounds; acquisition still runs through
                    # the same durable, no-auto-resubmit hardware path.
                    self.run(label['next_experiment'],label['next_experiment_parameters'])
                    continue
                s=self.p.state(self.current())
                if any(a['status']=='pending_review' for a in s['attempts']):
                    propose_current();label=self.accept_model()
                else:
                    route=RouteState.from_dict(s['route'])
                    if route.next_stage() is None:return
                    last=s['completed_steps'][-1] if s['completed_steps'] else None
                    if last and last['next_experiment'] not in CLOUD_TOOLS:return
                    tool=last['next_experiment'] if last else route.context()['next_experiment']
                    scan=last['next_experiment_parameters'] if last else None
                    self.run(tool,scan);propose_current();label=self.accept_model()
                print('MODEL DECISION '+json.dumps(label,ensure_ascii=False),flush=True)
                if label['next_action'] in {'finish','escalate_human','discard_record'}:return
        finally:
            policy.close()
            from .local_training_export import export_model_session
            export_model_session(self,'workflow_finished' if self.status()['workflow']['workflow_executed'] else 'stopped_or_budget_reached')

    def doctor(self,connect=False,compile_check=False):
        from .settings import load_settings
        from .credentials import resolve_api_key
        settings=load_settings(self.home)
        result=self.status()|dict(model=settings.model,base_url=settings.base_url,
            api_key_present=bool(resolve_api_key(settings,self.home)),acquisition_submitted=False,
            decision_protocol='physical six-field tool_calls',label_sources_separated=True)
        if connect:
            import common,ray
            common.connect()
            result['actors']={name:bool(ray.get_actor(name,namespace='main')) for name in
                ['DataVault','Hardware Manager','Uwave Server','LQ Board Server']}
            result['hardware_lock']=ray.get(ray.get_actor('Hardware Manager',namespace='main').get_lock_status.remote(),timeout=10)
        if compile_check:
            from qcal_control.legacy_plan import build,compile_point
            snapshot=self.seed_snapshot(self.current())
            q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==self.config['qubit_id'])
            points=build('sq.iqraw',q,{})
            for point in points:compile_point(point,snapshot['registry_snapshot'],self.config['qubit_id'],snapshot['wiring'])
            result['compiled_iq_points']=len(points)
            result['native_settings']=dict(fread_ghz=q['fread'],f10_ghz=q['f10'],read_window_zpa=q['ReadIn']['zpa'],pi_amplitude=q['PiGate']['amp'])
            previews={}
            for tool,scan in self.config['default_scans'].items():
                points=self.check_plan(tool,scan,q)
                for index in sorted({0,len(points)//2,len(points)-1}):
                    compile_point(points[index],snapshot['registry_snapshot'],self.config['qubit_id'],snapshot['wiring'])
                previews[tool]=dict(points=len(points),compiled_representative_points=True)
            result['default_plan_previews']=previews
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description='Local real-hardware calibration Agent')
    parser.add_argument('--lab-root',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--config-home',type=Path)
    parser.add_argument('--doctor',action='store_true');parser.add_argument('--connect',action='store_true')
    parser.add_argument('--compile-check',action='store_true')
    args=parser.parse_args(argv)
    agent=LocalLabAgent(args.lab_root,config_home=args.config_home)
    if args.doctor or args.connect or args.compile_check:
        print(json.dumps(agent.doctor(args.connect,args.compile_check),ensure_ascii=False,indent=2));return 0
    print(HELP);print(json.dumps(agent.status(),ensure_ascii=False,indent=2))
    while True:
        try:
            text=input('Local QCal ❯ ').strip();command,_,value=text.partition(' ')
            if command in {'/quit','/exit'}:return 0
            if command=='/help':print(HELP)
            elif command=='/key':
                import getpass,os
                from .settings import load_settings
                key_name=load_settings(agent.home).api_key_env
                if not key_name:raise ValueError('No API key environment variable configured')
                value=getpass.getpass('模型API密钥（隐藏输入）：')
                if not value:raise ValueError('Empty API key')
                from .windows_credentials import save_api_key
                save_api_key(load_settings(agent.home), agent.home, value)
                os.environ[key_name]=value
                print('已使用Windows当前用户加密保存，后续自动读取。')
            elif command=='/status':print(json.dumps(agent.status(),ensure_ascii=False,indent=2))
            elif command=='/new':print(agent.new())
            elif command in {'/run','/plan'}:
                tool,_,scan=value.partition(' ')
                scan=json.loads(scan) if scan.strip() else None
                if command=='/plan':
                    plan=agent.prepare(tool,scan)
                    print(json.dumps({k:plan[k] for k in ['tool','expected_points','scan','current_parameters']},ensure_ascii=False,indent=2))
                else:print(agent.run(tool,scan))
            elif command=='/gates':print(json.dumps(agent.gate_catalog(),ensure_ascii=False,indent=2))
            elif command=='/gate':agent.gate(json.loads(value))
            elif command=='/model':print(json.dumps(agent.propose(),ensure_ascii=False,indent=2))
            elif command=='/accept-model':print(agent.accept_model())
            elif command=='/review':print(agent.human_review(value.strip().strip('"')))
            elif command=='/auto':agent.auto(int(value))
            elif text:print('Unknown command; use /help')
        except EOFError:return 0
        except KeyboardInterrupt:print('Stopped; saved data retained. Check any submitted task before retrying.')
        except Exception as exc:
            # API exceptions may contain credential-bearing request details.
            print('错误：'+str(exc) if isinstance(exc,ValueError) else '错误类型：'+type(exc).__name__+'；已保存数据保留，请检查本地日志。')


if __name__=='__main__':raise SystemExit(main())
