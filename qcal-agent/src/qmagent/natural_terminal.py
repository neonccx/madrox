"""Original terminal presentation with automatic discovery and natural execution."""
import json
import sys
import threading
from .terminal import Terminal
from .settings import load_settings

HELP='''自然语言示例：
  选择当前芯片上的比特，例如“对q0做spectroscopy”
  对q7_7把f10设为4.478 GHz，然后做iqraw
  对q1_5做piamp、ramsey、s21_df
  对q1_5做全流程校准
/status  /model  /effort default|low|medium|high  /key  /experiments  /history  /stop  /web
/plan 实验 JSON  /propose  /accept-model  /review 标签文件  /route
/dataset on|off      新会话默认不导出训练集；现有批次保持原设置
/new q1_5           为指定比特开始新会话，原数据保留
/circuit JSON       编译/执行数字线路，例如qubits与gates列表
/quit               保存并退出
明确的实验指令直接执行；启动检测不会采集。biasz 指 ReadIn.zpa 平台幅度。
'''


class WorkspaceService:
    connected=True
    def __init__(self,workspace):self.workspace=workspace
    def info(self):
        from . import __version__
        w=self.workspace;hw=w.discovery['hardware']
        return dict(version=__version__,synthetic=hw['synthetic'],backend=hw['backend'],hardware_provider=hw['backend'],
                    settings=load_settings(w.home).to_dict(),session_id=w.folder.name,directory=str(w.folder),broken=False)
    def cancel(self):self.workspace.request_stop()
    def close(self):self.workspace.close()


class NaturalTerminal(Terminal):
    help_text=HELP
    def __init__(self,workspace,**kwargs):
        self.workspace=workspace;self.job=None;self.server=None
        super().__init__(workspace.home,service=WorkspaceService(workspace),**kwargs)
        self.design = None
        self.prompt_session = None
        workspace.listeners.append(self.show_event)

    def loop(self):
        if self.input is not input or not (sys.stdin.isatty() and sys.stdout.isatty()):
            return super().loop()
        from prompt_toolkit import PromptSession
        from prompt_toolkit.patch_stdout import patch_stdout
        self.prompt_session = PromptSession()
        with patch_stdout():
            return super().loop()

    def read_line(self):
        if self.prompt_session is not None:
            return self.prompt_session.prompt('你 › ')
        return self.input('你 > ')
    def banner(self):
        hw = self.workspace.discovery['hardware']
        model = self.workspace.discovery['model']
        mode = '模拟器' if hw['synthetic'] else '测控已连接'
        self.say(f"Madrox · {mode} {hw['chip']} · {len(hw['qubits'])} 个比特 · {model['label']}")
        self.say('/web 打开界面 · /help 查看命令')

    def show_event(self, event):
        kind = event['kind']
        if kind in {'user', 'plan', 'reasoning'}:
            return
        prefix = {'assistant': 'Madrox', 'decision': '决策', 'execution': '实验',
                  'result': '结果', 'error': '错误', 'status': '状态'}.get(kind)
        if prefix:
            self.say(f"{prefix} · {event['text']}")

    def ask(self,text):
        if self.job and self.job.is_alive():
            from .natural_requests import parse_request
            request=parse_request(text)
            if request and request['action']=='stop':return self.workspace.request_stop()
            raise ValueError('任务执行中；可用/status查看进度，/stop停止')
        def work():
            try:self.workspace.handle(text)
            except Exception as exc:
                # Validation and cross-client busy checks may fail before the workspace logs.
                if not self.workspace.events or self.workspace.events[-1]['kind']!='error':
                    self.say('Error: '+str(exc))
        self.job=threading.Thread(target=work,name='qcal-request',daemon=False);self.job.start()
    def status(self):
        value=self.workspace.snapshot();value.pop('events')
        self.say(json.dumps(value,ensure_ascii=False,indent=2))
    def dispatch(self,line):
        line=line.strip()
        if not line:return
        if not line.startswith('/'):return self.ask(line)
        command,_,value=line.partition(' ');value=value.strip()
        if command in {'/quit','/exit'}:
            if self.workspace.busy:
                self.workspace.request_stop();self.say('正在保存并停止任务，完成后再退出。');return
            self.running=False
        elif command=='/help':self.say(HELP)
        elif command=='/status':self.status()
        elif command in {'/stop','/pause'}:self.workspace.request_stop()
        elif command=='/model':
            model = self.workspace.discovery['model']
            effort = self.workspace.reasoning()['effort']
            self.say(f"{model['label']} · 思考强度 {effort}")
        elif command=='/effort':
            reasoning = self.workspace.update_reasoning(value.lower()) if value else self.workspace.reasoning()
            self.say('思考强度 · ' + reasoning['effort'])
        elif command=='/key':
            import getpass,os
            from .windows_credentials import save_api_key
            from .discovery import model_status
            settings=load_settings(self.home)
            secret=getpass.getpass('Model API key (hidden): ')
            if not secret:raise ValueError('Empty API key')
            save_api_key(settings,self.home,secret)
            if settings.api_key_env:os.environ[settings.api_key_env]=secret
            self.workspace.discovery['model']=model_status(self.home,probe=True)
            self.say('Key saved with Windows current-user encryption; future launches load it automatically.')
        elif command=='/dataset':
            if value not in {'on','off'}:raise ValueError('用法：/dataset on|off')
            self.workspace.set_training(value=='on')
        elif command=='/propose':
            agent=self.workspace.native.get(self.workspace.current_qubit)
            if not agent or self.workspace.busy:raise ValueError('需要空闲的真机会话和待判断实验')
            policy=agent.policy()
            try:
                label=agent.propose(policy);self.workspace.show_reasoning(policy.last_generation)
                self.workspace.record('decision',label['calibration_reason'],label=label,model=policy.model)
            finally:policy.close()
        elif command=='/accept-model':
            agent=self.workspace.native.get(self.workspace.current_qubit)
            if not agent or self.workspace.busy:raise ValueError('需要空闲的真机会话')
            label=agent.accept_model()
            from .local_training_export import export_model_session
            export_model_session(agent,'interactive_reviewed')
            self.workspace.record('decision','已采用模型提案：'+label['calibration_reason'],label=label)
        elif command=='/review':
            agent=self.workspace.native.get(self.workspace.current_qubit)
            if not agent or self.workspace.busy:raise ValueError('需要空闲的真机会话')
            label=agent.human_review(value.strip('"'))
            from .local_training_export import export_saved_session
            export_saved_session(agent.root,agent.current(),'interactive_reviewed')
            self.workspace.record('decision',label['calibration_reason'],label=label)
        elif command=='/route':
            agent=self.workspace.native.get(self.workspace.current_qubit)
            if not agent:raise ValueError('请先选择并测量一个真机比特')
            self.say(json.dumps(agent.route_plan(),ensure_ascii=False,indent=2))
        elif command=='/plan':
            agent=self.workspace.native.get(self.workspace.current_qubit)
            if not agent or self.workspace.busy:raise ValueError('需要空闲的真机会话')
            target,_,scan=value.partition(' ')
            plan=agent.prepare(target,json.loads(scan) if scan else None)
            self.say(json.dumps({k:plan[k] for k in ('tool','expected_points','scan') if k in plan},ensure_ascii=False,indent=2))
        elif command=='/history':
            self.say(json.dumps(self.workspace.events[-50:],ensure_ascii=False,indent=2))
        elif command=='/experiments':
            from .natural_requests import ALIASES
            self.say('\n'.join(ALIASES))
            from qcal_control.circuits import gate_catalog
            self.say(json.dumps(gate_catalog(),ensure_ascii=False,indent=2))
        elif command=='/new':
            if self.workspace.busy:raise ValueError('任务执行中')
            if value not in self.workspace.discovery['hardware']['qubits']:raise ValueError('请指定当前芯片比特')
            self.workspace.native.pop(value,None)
            old=self.workspace.simulated.pop(value,None)
            if old:old.close()
            self.workspace.current_qubit=value
            self.workspace.record('status',value+' 下次实验将新建会话；旧数据保留')
        elif command=='/web':self.open_web()
        elif command=='/circuit':return self.ask(line)
        elif command in {'/run','/auto'}:
            if command=='/auto':
                if value:raise ValueError('/auto 不接受步数；请用自然语言指定比特及全流程校准')
                value='全流程校准'
            if not value:raise ValueError('请指定实验，例如 /run iqraw')
            return self.ask(('对'+self.workspace.current_qubit+'做' if self.workspace.current_qubit else '做')+value)
        elif command=='/theme':return super().dispatch(line)
        else:raise ValueError('未知命令；使用/help，或直接输入自然语言')
    def open_web(self):
        import webbrowser
        if self.server is None:
            from .studio_server import start_server
            self.server=start_server(self.workspace)
        url='http://127.0.0.1:'+str(self.server.server_port)+'/'
        self.say('Madrox：'+url);webbrowser.open(url)


def launch(root,home):
    from .discovery import discover
    from .interactive import CalibrationWorkspace
    print('正在检测真机和模型（只读，约20秒内返回）...',flush=True)
    workspace=CalibrationWorkspace(root,home,discover(root,home))
    ui=NaturalTerminal(workspace)
    from .studio_server import start_server
    try:
        ui.server=start_server(workspace)
        print('Madrox: http://127.0.0.1:'+str(ui.server.server_port)+'/ （/web打开）',flush=True)
    except OSError:
        print('8769端口已使用；CLI可继续，/web可重试。',flush=True)
    try:return ui.loop()
    finally:
        if ui.server:ui.server.shutdown();ui.server.server_close()
