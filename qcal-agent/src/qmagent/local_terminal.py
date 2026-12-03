"""The original Studio terminal backed by the validated local lqcs pipeline."""
from qcal_control.paths import project_file
from contextlib import nullcontext
import json
from pathlib import Path

from . import __version__
from .conversation import ReplyStream, explicit_intent, parse_reply
from .local_lab import LocalLabAgent
from .settings import load_settings
from .terminal import Terminal

HELP = '''/help                Show commands
/theme [amber|cyan|mono] Change the theme
/status              Real session, parameters and unresolved stages
/route               当前与新版路线，以及已接入的条件扩展实验
/gates               独立虚拟Z/CZ原生实验目录
/gate JSON           独立门实验 prepare/preview/run/status/analyze
/experiments         核心与扩展实验目录（扩展扫描需显式范围）
/version             当前本地代码版本及会话路线
/model               Show configured language model
/plan [experiment] [JSON] Preview a real acquisition without executing
/step                Acquire the next experiment, then wait for review
/run                 Choose a supported real experiment
/run <experiment> [JSON] Preview and acquire one experiment
/run <all|count>      Bounded real acquisition/model decision loop
/propose             Model decision for the pending experiment; no commit
/accept-model        Adopt the saved model decision, stored as model-labelled
/review <label.json>  Apply an explicit human label
/key                 Save API key with current-user Windows encryption
/forget-key          Remove the saved key and this process's override
/why                 Latest decision rationale
/history             Saved human/model decisions
/report              Show existing local figures and data paths
/sessions            List local measurement sessions
/new [q1_1]          New session using saved settings; no acquisition
/resume <session-id>  Resume a local measurement session
/clear               Clear conversation only
/pause               Stop chatting; saved data retained
/quit                Save and quit

Real backend: local lqcs / N36C10. Opening and planning submit no acquisition.
After manual acquisition, review the plot and use /review or /propose.
ReadIn.zpa is readout-window amplitude, not continuous bias_z.
'''


class LocalTerminalService:
    """Read/chat surface required by the shared terminal; no simulator runner."""
    connected = True

    def __init__(self, agent):
        self.agent = agent
        self.messages = []

    def info(self):
        return dict(version=__version__, synthetic=False, hardware_provider='local_lqcs',
            backend='local_lqcs', settings=load_settings(self.agent.home).to_dict(),
            session_id=self.agent.current().name, directory=str(self.agent.current()), broken=False)

    def cancel(self):
        # A running lqcs task must never be automatically resubmitted.
        return None

    def close(self):
        self.messages.clear()

    def ask(self, text, on_text=None):
        proposal = explicit_intent(text)
        if proposal:
            return dict(source='controller', message='I will preview the real-hardware operation.',
                warning=None, proposal=proposal)
        policy = self.agent.policy()
        try:
            context = self.agent.status()
            if hasattr(self.agent,'experiments'):
                context['local_experiment_catalog']=self.agent.experiments()
            if context['pending']:
                context['pending_experiment'] = self.agent.context()
            stream = ReplyStream(on_text) if on_text else None
            raw = policy.chat(self.messages + [dict(role='user', content=text)], context,
                              on_text=stream.feed if stream else None)
            message, proposal, warning = parse_reply(raw)
            if stream:
                stream.finish(message)
            self.messages.extend([dict(role='user', content=text), dict(role='assistant', content=message)])
            self.messages = self.messages[-16:]
            return dict(source='model', message=message, warning=warning, proposal=proposal)
        finally:
            policy.close()


class LocalTerminal(Terminal):
    help_text = HELP

    def banner(self):
        super().banner()
        self.say('Local build: extensions-v1 · 七类条件扩展已接入 · /experiments 查看目录 · /route 查看路线')

    def __init__(self, agent, **kwargs):
        self.agent = agent
        super().__init__(agent.home, service=LocalTerminalService(agent), **kwargs)

    def status(self):
        data = self.agent.status()
        workflow = data['workflow']
        self.say(f"REAL HARDWARE · {data['device_id']} / {data['qubit_id']} · {data['attempts']} experiments")
        self.say('Next: ' + str(workflow['next_experiment']) + '; pending review: ' + str(data['pending']))
        self.say('Completed: ' + ', '.join(workflow['completed_stage_ids']))
        self.say('Unresolved: ' + ', '.join(workflow['unresolved_stage_ids']))
        snapshot = self.agent.seed_snapshot(self.agent.current())
        q = next(q for q in snapshot['registry_snapshot'] if q['__name__'] == data['qubit_id'])
        values = dict(fread_GHz=q['fread'], f10_GHz=q['f10'], ReadIn_zpa=q['ReadIn']['zpa'],
                      pi_amplitude=q['PiGate']['amp'], calibration_verified=workflow['calibration_verified'])
        if self.design:
            self.design.section('Local lqcs controller')
            self.design.values(values)
        else:
            self.say(json.dumps(values, ensure_ascii=False, indent=2))
        self.say('Data: ' + str(self.agent.current()))

    def route(self):
        plan=self.agent.route_plan()
        self.say('当前会话：'+plan['active']['workflow_version']+'；已有session不自动迁移')
        self.say('新建本地session：'+plan['recommended']['workflow_version'])
        for stage in plan['recommended']['route']:
            self.say(stage['stage_id']+' · '+stage['description'])
        self.say('条件扩展（已接入；显式范围，/plan预览，/run执行）：')
        for item in plan['conditional_extensions']:self.say(item['name']+'：'+item['trigger']+'；'+item['reason'])

    def next_request(self):
        s = self.agent.p.state(self.agent.current())
        if self.agent.status()['pending']:
            raise ValueError('Review the pending measurement first: /review or /propose')
        tool = self.agent.status()['workflow']['next_experiment']
        if tool == 'FINISH':
            raise ValueError('Session finished; use /new before further acquisition')
        last = s['completed_steps'][-1] if s['completed_steps'] else None
        if last:
            tool = last['next_experiment']
        return self.agent.tool(tool), last.get('next_experiment_parameters') if last else None

    def preview(self, target=None, scan=None):
        if target is None:
            target, scan = self.next_request()
        plan = self.agent.prepare(target, scan)
        display = dict(next_tool=plan['tool'], reason=f"Real acquisition: {plan['expected_points']} points; no task submitted",
                       parameter_action=dict(updates={}, scan=plan['scan']))
        if plan.get('calibration_target'):display['calibration_target']=plan['calibration_target']
        if plan.get('stage_id'):display['stage_id']=plan['stage_id']
        if self.design:
            self.design.plan(display)
        else:
            self.say(json.dumps(display, ensure_ascii=False, indent=2))
        return plan

    def plan(self):
        return self.preview()

    def choose_run(self):
        menu=self.experiments()
        self.say(' A. all (bounded model loop)    0. cancel')
        choice = self.input('Choose experiment: ').strip()
        if choice.lower() in {'', '0', 'cancel'}:
            return
        if choice.lower() in {'a', 'all'}:
            return self.execute(continuous=True)
        if choice.isdigit() and 1 <= int(choice) <= len(menu):
            item=menu[int(choice)-1]
            if not item['backend_ready']:
                return self.say('待接入：'+item['description']+'；'+item['reason']+'。没有提交实验。')
            choice = item['command']
        return self.execute(target=choice)

    def experiments(self):
        rows=self.agent.experiments()
        for i,item in enumerate(rows,1):
            self.say(f'{i:2}. {item["command"]:14} [{item["status"]}] {item["description"]}')
        return rows

    def execute(self, continuous=False, limit=None, target=None, report=False, diagnostic=False, scan=None, authorized=False):
        if continuous:
            if target:
                raise ValueError('Use /run experiment for one measurement, or /run count for the bounded loop')
            count = limit if limit is not None else self.agent.config['max_experiments']
            if type(count) is not int or not 1 <= count <= self.agent.config['max_experiments']:
                raise ValueError('Invalid bounded experiment count')
            # Validate credentials before hardware or approval of an unusable loop.
            policy = self.agent.policy()
            policy.close()
            if not self.agent.status()['pending']:
                self.preview()
            if authorized or self.confirm(f'Run at most {count} experiments with model decisions on REAL HARDWARE?'):
                self.agent.auto(count)
                self.status()
            return
        plan = self.preview(target, scan)
        if not self.confirm(f"Acquire {plan['tool']} ({plan['expected_points']} points) on REAL HARDWARE?"):
            self.say('Cancelled. No experiment was executed.')
            return
        with self.design.waiting('Hardware acquisition running') if self.design else nullcontext():
            result = self.agent.run(plan.get('requested_experiment',plan['tool']), plan['scan'])
        self.say('Acquisition saved: ' + str(result))
        self.say('Review the saved plot; /review label.json or /propose. No label accepted automatically.')

    def dispatch(self, line):
        command, _, value = line.strip().partition(' ')
        if command=='/gates':return self.say(json.dumps(self.agent.gate_catalog(),ensure_ascii=False,indent=2))
        if command=='/gate':return self.agent.gate(json.loads(value))
        if command=='/route':return self.route()
        if command=='/experiments':self.experiments();return
        if command=='/version':
            return self.say('Local build: extensions-v1; active workflow: '+self.agent.status()['workflow']['workflow_version'])
        if command in {'/help', '/帮助'}:
            return self.design.help(HELP) if self.design else self.say(HELP)
        if command in {'/plan', '/run'} and value and value.split(' ', 1)[0] not in {'all', 'a'} and not value.isdigit():
            tool, _, scan = value.partition(' ')
            scan = json.loads(scan) if scan.strip() else None
            return self.preview(tool, scan) if command == '/plan' else self.execute(target=tool, scan=scan)
        if command in {'/new', '/resume'}:
            if command == '/new':
                if value and value.strip() != self.agent.config['qubit_id']:
                    raise ValueError('This local backend is configured for ' + self.agent.config['qubit_id'])
                self.agent.new()
            else:
                path = (self.agent.root/'data'/value.strip()).resolve()
                if path.parent != (self.agent.root/'data').resolve() or not (path/'session.json').is_file():
                    raise ValueError('Unknown local session ID')
                if self.agent.status()['pending']:
                    raise ValueError('Review the pending experiment before switching sessions')
                self.agent.p.require_no_uncertain_tasks(self.agent.current())
                self.agent.p.require_no_uncertain_tasks(path)
                state = self.agent.p.state(path)
                if state['identity'][:2] != [self.agent.config['device_id'], self.agent.config['qubit_id']]:
                    raise ValueError('Session target mismatch')
                from .storage import SessionLock
                with SessionLock(self.agent.root):
                    self.agent.p.save(project_file(self.agent.root/'current_session.json'), dict(session=str(path)))
            self.service.messages.clear()
            return self.banner()
        if command == '/propose':
            return self.say(json.dumps(self.agent.propose(), ensure_ascii=False, indent=2))
        if command == '/accept-model':
            return self.say(json.dumps(self.agent.accept_model(), ensure_ascii=False, indent=2))
        if command == '/review':
            return self.say(json.dumps(self.agent.human_review(value.strip().strip('"')), ensure_ascii=False, indent=2))
        if command == '/key':
            import getpass, os
            settings = load_settings(self.agent.home)
            name = settings.api_key_env
            if not name:
                raise ValueError('No API key environment variable configured')
            key = getpass.getpass('Model API key (hidden): ')
            if not key:
                raise ValueError('Empty API key')
            from .windows_credentials import save_api_key
            save_api_key(settings, self.agent.home, key)
            os.environ[name] = key
            return self.say('Key saved with Windows current-user encryption; future launches load it automatically.')
        if command == '/forget-key':
            import os
            from .windows_credentials import forget_api_key
            settings = load_settings(self.agent.home)
            forget_api_key(settings, self.agent.home)
            if settings.api_key_env:
                os.environ.pop(settings.api_key_env, None)
            return self.say('Saved key and current-process override removed.')
        if command in {'/history', '/why'}:
            steps = self.agent.p.state(self.agent.current())['completed_steps']
            extension_path=self.agent.current()/'extension_state.json'
            extension_steps=(self.agent.p.read(extension_path).get('attempts',[]) if extension_path.exists() else [])
            if command == '/why':
                reviewed=[item for item in extension_steps if item['status']=='reviewed']
                if reviewed:self.say('Latest extension: '+reviewed[-1]['label']['calibration_reason'])
                return self.say(steps[-1]['calibration_reason'] if steps else 'No reviewed measurement yet.')
            from .input_summary import compact_history
            self.say(json.dumps(compact_history(steps), ensure_ascii=False, indent=2))
            if extension_steps:self.say(json.dumps(dict(extension_history=extension_steps),ensure_ascii=False,indent=2))
            return
        if command == '/report':
            self.say('Existing evidence (no new acquisition): ' + str(self.agent.current()))
            for path in sorted((self.agent.current()/'attempts').glob('*/*.png')):
                self.say(str(path))
            for path in sorted((self.agent.current()/'extensions').glob('*/*.png')):
                self.say(str(path))
            return
        if command == '/sessions':
            return self.say('\n'.join(p.parent.name for p in sorted((self.agent.root/'data').glob('*/session.json'))))
        if command in {'/clear', '/pause'}:
            self.service.messages.clear()
            return self.say('Conversation cleared; measurement records retained.')
        if command in {'/goal', '/retry'}:
            raise ValueError('Use /plan, /run experiment or /run count; failed hardware tasks are never automatically retried')
        return super().dispatch(line)


def launch(root, home, start_calibration=None):
    if start_calibration is None:
        from .natural_terminal import launch as launch_natural
        return launch_natural(root,home)
    ui=LocalTerminal(LocalLabAgent(root, config_home=home))
    if start_calibration is not None:
        ui.banner()
        # Explicit CLI flag is the execution request; normal /run keeps its preview/confirmation.
        ui.execute(continuous=True,limit=start_calibration,authorized=True)
    return ui.loop()
