"""Natural-language execution with scoped sessions and durable public explanations."""
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading

from .natural_requests import parse_request, interpret
from .settings import load_settings, set_reasoning_effort
from .storage import atomic_json


def timestamp():return datetime.now(timezone.utc).isoformat()


class CalibrationWorkspace:
    def __init__(self,root,home,discovery,*,generate_training=False,folder=None):
        self.root=Path(root).resolve();self.home=Path(home).resolve();self.discovery=discovery
        self.generate_training=generate_training
        stamp=datetime.now().strftime('%Y%m%dT%H%M%S%f')
        self.folder=Path(folder or self.root/'qcal-agent'/'data'/('interactive-'+stamp)).resolve()
        if not self.folder.is_relative_to(self.root/'qcal-agent'/'data'):raise ValueError('Invalid workspace directory')
        self.folder.mkdir(parents=True,exist_ok=True)
        self.native={};self.simulated={};self.current_qubit=None
        self.events=[];self.listeners=[];self.lock=threading.RLock();self.execution_lock=threading.Lock()
        self.stop_requested=threading.Event();self.busy=False;self.closed=False
        atomic_json(self.folder/'workspace.json',dict(created_at=timestamp(),discovery=discovery,
                    generate_training=generate_training,data_directory=str(self.folder)))
        self.record('status','启动检测完成；尚未提交实验',discovery=discovery)

    def record(self,kind,text,**data):
        event=dict(index=0,time=timestamp(),kind=kind,text=text,qubit=self.current_qubit,**data)
        with self.lock:
            event['index']=len(self.events)+1;self.events.append(event)
            locations=[self.folder]
            session=self.session_directory()
            if session and session!=self.folder:locations.append(session)
            for folder in locations:
                with (folder/'conversation.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            listeners=list(self.listeners)
        for listener in listeners:
            try:listener(event)
            except (OSError,ValueError):pass
        return event

    def session_directory(self):
        if self.current_qubit in self.native:return self.native[self.current_qubit].current()
        if self.current_qubit in self.simulated:return self.simulated[self.current_qubit].directory
        return None

    def snapshot(self):
        with self.lock:
            return dict(discovery=self.discovery,current_qubit=self.current_qubit,busy=self.busy,
                        generate_training=self.generate_training,directory=str(self.folder),
                        session=str(self.session_directory() or ''),events=self.events[-200:],
                        sessions={q:str(a.current()) for q,a in self.native.items()}|
                                 {q:str(s.directory) for q,s in self.simulated.items()})

    def reasoning(self):
        settings = load_settings(self.home)
        return dict(effort=settings.reasoning_effort, configurable=settings.can_set_reasoning_effort)

    def update_reasoning(self, effort):
        with self.lock:
            settings = set_reasoning_effort(self.home, effort)
        return dict(effort=settings.reasoning_effort, configurable=settings.can_set_reasoning_effort)

    def policy(self):
        from .api_policy import ApiPolicy
        from .credentials import resolve_api_key
        settings=load_settings(self.home)
        if settings.policy!='api' or not settings.model:raise ValueError('无模型；请先配置模型。常见明确的单次实验指令仍可直接执行。')
        if settings.api_key_env and not resolve_api_key(settings,self.home):raise ValueError('无模型密钥；请使用 /key 安全保存')
        return ApiPolicy(settings,config_home=self.home)

    def request_stop(self):
        self.stop_requested.set()
        session=self.session_directory()
        for run in (self.folder/'circuits').glob('*/run.json'):
            (run.parent/'STOP_REQUESTED').touch()
        if session:
            # Existing acquisition checks this flag at saved point boundaries.
            for request in (session/'acquisitions').glob('*/request.json'):
                folder=request.parent
                if not (folder/'result.json').exists():(folder/'STOP_REQUESTED').touch()
        self.record('status','已请求停止；正在保存的采集点完成后停止，不自动重交任务')

    def set_training(self,enabled):
        if type(enabled) is not bool:raise ValueError('dataset 开关必须为布尔值')
        if self.busy:raise ValueError('请在当前任务完成后切换训练导出')
        self.generate_training=enabled
        for agent in self.native.values():
            agent.config['generate_training']=enabled
            agent.p.save(agent.current()/'agent_config.json',agent.config)
        self.record('status','训练集导出：'+('开启' if enabled else '关闭'))

    def handle(self,text):
        from .conversation import validate_message
        validate_message(text)
        try:request=parse_request(text)
        except (ValueError,TypeError,KeyError) as exc:
            self.record('user',text)
            self.record('error',str(exc),error_type=type(exc).__name__,automatic_hardware_retry=False)
            raise
        if request and request['action']=='stop':self.request_stop();return self.snapshot()
        if request and request['action']=='status':return self.snapshot()
        if not self.execution_lock.acquire(blocking=False):raise ValueError('当前任务执行中，可查看进度或发送“停止”')
        try:
            self.busy=True;self.stop_requested.clear();self.record('user',text)
            if request is None:
                policy=self.policy()
                try:
                    context=dict(chip=self.discovery['hardware']['chip'],qubits=self.discovery['hardware']['qubits'],
                                 current_qubit=self.current_qubit,synthetic=self.discovery['hardware']['synthetic'],
                                 pairs=self.discovery['hardware']['pairs'])
                    from .input_summary import compact_analysis
                    context['recent_dialogue']=[dict(role=e['kind'],content=e['text'][:2000]) for e in self.events[-20:] if e['kind'] in {'user','assistant','decision'}]
                    context['recent_results']=[dict(qubit=e['qubit'],summary=compact_analysis(e['analysis'])) for e in self.events[-40:] if e['kind']=='result'][-3:]
                    if self.current_qubit in self.native:
                        agent=self.native[self.current_qubit]
                        context['current_parameters']=next(q for q in agent.seed_snapshot(agent.current())['registry_snapshot'] if q['__name__']==self.current_qubit)
                        context['current_parameters']={k:context['current_parameters'][k] for k in ('f10','fread','ReadIn','PiGate','PiHalf') if k in context['current_parameters']}
                    self.record('status','模型正在理解请求')
                    request,explanation=interpret(policy,text,context)
                    self.record('assistant',explanation or '请求已解析',model=policy.model,generation=policy.last_generation)
                    self.show_reasoning(policy.last_generation)
                finally:policy.close()
            if request['action']=='circuit':
                from .circuit_service import execute_circuit
                self.record('plan','数字量子线路',circuit=request['circuit'])
                execute_circuit(self,request['circuit'])
                return self.snapshot()
            if request['action']=='chat':return self.snapshot()
            if request['action']=='status':
                self.record('assistant',json.dumps({k:v for k,v in self.snapshot().items() if k!='events'},ensure_ascii=False));return self.snapshot()
            if request['action']=='stop':self.request_stop();return self.snapshot()
            targets=request['qubits'] or ([self.current_qubit] if self.current_qubit else [])
            if not targets:
                example = self.discovery['hardware']['qubits'][0]
                raise ValueError(f'请指定比特，例如“对{example}做spectroscopy”')
            invalid=set(targets)-set(self.discovery['hardware']['qubits'])
            if invalid:raise ValueError('当前芯片未发现这些比特：'+','.join(sorted(invalid)))
            hardware = self.discovery['hardware']
            if not hardware['synthetic']:
                unauthorized = set(targets) - set(hardware.get('acquisition_qubits', []))
                if unauthorized:
                    raise ValueError('尚未配置采集范围：' + ', '.join(sorted(unauthorized)))
            if request['action']=='calibrate':
                # Resolve model before creating sessions or submitting any measurement.
                check=self.policy();check.close()
            self.record('plan',json.dumps(request,ensure_ascii=False),request=request)
            for qubit in targets:
                if self.stop_requested.is_set():break
                self.current_qubit=qubit
                if self.discovery['hardware']['synthetic']:self.run_simulated(qubit,request)
                else:self.run_native(qubit,request)
            self.record('assistant','已停止；已保存的数据保留' if self.stop_requested.is_set() else '本次请求处理完成，数据已保存',directory=str(self.session_directory() or self.folder))
            return self.snapshot()
        except BaseException as exc:
            self.record('error',str(exc) if isinstance(exc,(ValueError,RuntimeError,KeyError)) else type(exc).__name__,
                        error_type=type(exc).__name__,automatic_hardware_retry=False)
            raise
        finally:
            self.busy=False;self.execution_lock.release()
            if self.closed:self.close()

    def show_reasoning(self,generation):
        if not generation:return
        value=generation.get('reasoning_summary') or generation.get('reasoning_content')
        if value:self.record('reasoning',value,source='模型接口返回的公开解释；不保证是完整内部思考')

    def native_agent(self,qubit):
        from .discovery import require_native_targets
        interface = require_native_targets(self.root, self.discovery['hardware'], [qubit])
        if qubit not in self.native:
            from .interactive_lab import create_native_session
            self.record('status','读取 '+qubit+' 的初始配置，不采集')
            self.native[qubit]=create_native_session(self.root,self.home,self.folder,qubit,self.generate_training,interface=interface)
        return self.native[qubit]

    def run_native(self,qubit,request):
        agent=self.native_agent(qubit)
        if request['parameters']:agent.set_parameters(request['parameters'])
        if request['action']=='set':return
        if 'shots' in request:
            agent.config['shots']=request['shots'];agent.p.save(agent.current()/'agent_config.json',agent.config)
        if request['action']=='measure':
            for experiment in request['experiments']:
                if self.stop_requested.is_set():break
                agent.supersede_pending()
                self.record('execution',qubit+' · '+experiment+' 开始真实采集',synthetic=False)
                agent.run(experiment,request['scan'] or None)
                self.record_native_result(agent)
            return
        if request['action']=='calibrate':
            # Reuse the existing tested policy loop, including conditional extensions.
            agent.on_result=self.record_native_result
            agent.should_stop=self.stop_requested.is_set
            def decision(label,policy):
                self.show_reasoning(getattr(policy,'last_generation',None))
                self.record('decision',label['calibration_reason'],label=label,model=getattr(policy,'model',None))
            agent.on_decision=decision
            try:agent.auto(agent.config['max_experiments'])
            finally:agent.on_result=None;agent.on_decision=None

    def record_native_result(self,agent):
        from .local_extensions import pending
        _,extension=pending(agent)
        if extension:
            item=extension;folder=agent.current()/extension['path'];tool=item.get('tool',item.get('name','extension'))
        else:
            state=agent.p.state(agent.current());item=state['attempts'][-1];folder=agent.current()/item['path'];tool=item['tool']
        from .input_summary import compact_analysis
        analysis=compact_analysis(agent.p.read(folder/'analysis.json'))
        self.record('result',tool+' 采集与分析完成',attempt=str(folder),analysis=analysis,synthetic=False)

    def sim_session(self,qubit):
        if qubit not in self.simulated:
            from .session import CalibrationSession, make_policy
            settings=replace(load_settings(self.home),backend='physical')
            policy=make_policy(settings,config_home=self.home)
            try:
                self.simulated[qubit]=CalibrationSession.create(self.folder/'simulator',settings,policy=policy,qubit_name=qubit)
            except BaseException:
                if hasattr(policy,'close'):policy.close()
                raise
        return self.simulated[qubit]

    def run_simulated(self,qubit,request):
        from .contracts import TOOLS,STATE_LIMITS,bounded
        session=self.sim_session(qubit);runner=session.runner
        bounded(request['parameters'],STATE_LIMITS)
        runner.state.update(request['parameters']);session.save()
        if request['action']=='set':return
        if request['action']=='measure':
            for tool in request['experiments']:
                if self.stop_requested.is_set():break
                if tool not in TOOLS:raise ValueError('现有模拟器尚未实现 '+tool+'，未伪造真机数据')
                scan=dict(request['scan'])
                if request.get('shots'):
                    if tool!='sq.iqraw':raise ValueError('现有模拟器仅IQraw接受显式shots')
                    scan['shots']=request['shots']
                self.record('execution',qubit+' · '+tool+' 模拟采集',synthetic=True)
                event=runner.diagnostic(tool,scan);session.save();self.save_simulated(session,event)
        elif request['action']=='calibrate':
            # /key or model configuration may have changed since a diagnostic.
            policy=self.policy()
            if hasattr(session.policy,'close'):session.policy.close()
            session.policy=policy;runner.policy=policy
            session.settings=replace(load_settings(self.home),backend='physical')
            session.metadata['settings']=session.settings.to_dict()
            atomic_json(session.directory/'session_config.json',session.metadata,replace=True)
            for _ in range(session.settings.max_steps):
                if self.stop_requested.is_set():break
                plan=session.plan()
                if plan is None:break
                self.record('decision',plan.get('reason',''),plan=plan,synthetic=True)
                before=len(runner.events);session.step()
                for event in runner.events[before:]:
                    if event['event']=='experiment':self.save_simulated(session,event)
                if runner.status!='active':break
            if runner.status in {'policy_error','invalid_action','tool_error'}:
                raise RuntimeError('模拟校准失败：'+runner.status+'；'+runner.reason[:2000])
            self.record('status','模拟校准状态：'+runner.status,status=runner.status,reason=runner.reason,synthetic=True)

    def save_simulated(self,session,event):
        observation=event['observation'];index=event['step'];tool=event['tool']
        folder=session.directory/'attempts'/f'{index:04d}_{tool.removeprefix("sq.")}'
        folder.mkdir(parents=True,exist_ok=True)
        analysis=dict(fit_result=observation['fit_result'],quality=observation['quality'],synthetic=True)
        atomic_json(folder/'observation.json',observation);atomic_json(folder/'analysis.json',analysis)
        from .interactive_plots import plot_simulation
        plot_simulation(observation,folder/'plot.png')
        self.record('result',tool+' 模拟采集与分析完成',attempt=str(folder),analysis=analysis,synthetic=True)

    def close(self):
        self.closed=True
        if not self.execution_lock.acquire(blocking=False):
            self.request_stop();return
        try:
            for session in self.simulated.values():session.close()
        finally:self.execution_lock.release()
