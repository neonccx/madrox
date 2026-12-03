"""Independent coordinator with explicit experiment approval and durable state."""

from concurrent.futures import ThreadPoolExecutor, wait
import json
from pathlib import Path
import threading

from .wb_store import WorkbenchStore


class Workbench:
    def __init__(self, root, home, directory, *, experiments=None, policy_factory=None):
        self.root = Path(root).resolve()
        self.home = Path(home).resolve()
        self.store = WorkbenchStore(directory)
        if experiments is None:
            from .wb_experiments import ExperimentTools
            experiments = ExperimentTools(self.root, self.home)
        self.experiments = experiments
        self.policy_factory = policy_factory or self._policy
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='calibra-workbench')
        self.worker_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='calibra-experiment')
        self.lock = threading.RLock()
        self.futures = []
        self.stops = {}
        self.closed = False

    def _policy(self):
        from .settings import load_settings
        from .api_policy import ApiPolicy
        from .discovery import model_status
        if model_status(self.home, probe=False)['status'] != 'configured':
            raise ValueError('未配置可用模型，请沿用 start-agent 的 /model、/key 配置后重试。')
        return ApiPolicy(load_settings(self.home), config_home=self.home)

    def model_status(self):
        from .discovery import model_status
        return model_status(self.home, probe=False)

    def context(self):
        from .wb_experiments import capabilities
        state = self.store.snapshot()
        summaries = [{key: task.get(key) for key in ('id', 'title', 'kind', 'status', 'spec', 'error', 'result')}
                     for task in state['tasks'][-30:]]
        return dict(external=self.experiments.snapshot(), tasks=summaries, capabilities=capabilities(), saved_catalog=self._catalog())

    def _catalog(self):
        result = {'source': '本地保存配置；不证明硬件连接或校准通过', 'pairs': [], 'profiles': []}
        for name in ('lq-topology.json', 'cz-profiles.json'):
            path = self.root / 'configs' / name
            if not path.is_file() or path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
                continue
            try:
                data = json.loads(path.read_text(encoding='utf-8-sig'))
                if name == 'lq-topology.json':
                    result['pairs'] = [{key: item[key] for key in ('coupler', 'qubits') if key in item}
                                       for item in data.get('pairs', []) if isinstance(item, dict)][:100]
                else:
                    for profile_name, profile in list(data.get('profiles', {}).items())[:100]:
                        if not isinstance(profile, dict):
                            continue
                        pulse = profile.get('pulse', {})
                        if isinstance(pulse, dict):
                            result['profiles'].append(dict(name=profile_name, enabled=profile.get('enabled') is True,
                                qubits=pulse.get('qubits', []), coupler=pulse.get('coupler'),
                                amplitude_limits=pulse.get('amplitude_limits'), duration_limits_ns=pulse.get('duration_limits_ns')))
            except (OSError, ValueError, TypeError, AttributeError):
                result['configuration_error'] = True
        return result

    def state(self):
        from .wb_experiments import capabilities
        state = self.store.snapshot()
        return dict(state, external=self.experiments.snapshot(), model=self.model_status(),
                    capabilities=capabilities(), directory=str(self.store.directory))

    def propose(self, chat_id, kind, spec, title=None):
        from .wb_experiments import validate_spec
        self.store.chat(chat_id)
        validated = validate_spec(kind, spec)
        if title is not None and (not isinstance(title, str) or not 1 <= len(title.strip()) <= 160):
            raise ValueError('任务标题应为 1–160 个字符')
        title = title or {'sq': '单比特实验', 'parallel_sq': '多路单比特校准', 'cz': 'CZ 实验'}[kind]
        return self.store.create_task(chat_id, kind, validated, title)

    def send(self, chat_id, text):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 16000:
            raise ValueError('消息长度应为 1–16000')
        with self.lock:
            if self.closed:
                raise ValueError('工作台已关闭')
            if self.store.chat(chat_id)['busy']:
                self.store.message(chat_id, 'user', text.strip())
                return
            self.store.set_busy(chat_id, True)
            try:
                self.store.message(chat_id, 'user', text.strip())
                self.futures.append(self.pool.submit(self._respond, chat_id))
            except BaseException:
                self.store.set_busy(chat_id, False)
                raise

    def _respond(self, chat_id):
        policy = None
        released = False
        try:
            from .wb_model import run_turn
            policy = self.policy_factory()
            while not self.closed:
                processed = run_turn(self, chat_id, policy)
                with self.lock:
                    latest = next((item['id'] for item in reversed(self.store.chat(chat_id)['messages']) if item['role'] == 'user'), None)
                    if latest == processed:
                        self.store.set_busy(chat_id, False)
                        released = True
                        return
        except Exception as exc:
            self.store.message(chat_id, 'system', '回复失败（' + type(exc).__name__ + '）。历史已保存，未自动重交实验。')
        finally:
            try:
                if policy is not None:
                    policy.close()
            finally:
                with self.lock:
                    if not released:
                        self.store.set_busy(chat_id, False)

    def action(self, task_id, action):
        with self.lock:
            if self.closed:
                raise ValueError('工作台已关闭')
            task = self.store.task(task_id)
            if action == 'stop':
                if task['status'] == 'pending_approval':
                    return self.store.update_task(task_id, status='stopped')
                if task['status'] not in {'queued', 'running', 'stop_requested'} or task_id not in self.stops:
                    raise ValueError('此任务当前不可停止；外部批次不由本工作台接管')
                self.stops[task_id].set()
                return self.store.update_task(task_id, status='stop_requested')
            if action != 'approve' or task['status'] != 'pending_approval':
                raise ValueError('只能确认待确认任务；中断任务不得自动重放')
            active = [item for item in self.store.snapshot()['tasks']
                      if item['status'] in {'queued', 'running', 'stop_requested'}]
            if active:
                raise ValueError('已有本工作台采集任务；多路校准请在同一个并行任务中组织')
            external = self.experiments.snapshot()
            synthetic = task['kind'] == 'sq' and task['spec'].get('simulation') is True
            if external['busy'] and not synthetic:
                raise ValueError('已有外部采集或在途状态，暂不启动：' + '；'.join(external['reasons']))
            self.stops[task_id] = threading.Event()
            self.store.update_task(task_id, status='queued')
            self.futures.append(self.worker_pool.submit(self._execute, task_id))
            return self.store.task(task_id)

    def _execute(self, task_id):
        task = self.store.task(task_id)
        stop = self.stops[task_id]
        dispatched = False
        notice = None

        def emit(text, **values):
            nonlocal dispatched
            dispatched = True
            self.store.event(task_id, text, **values)

        try:
            with self.lock:
                if stop.is_set():
                    self.store.update_task(task_id, status='stopped')
                    return
                self.store.update_task(task_id, status='running')
            result = self.experiments.execute(task, stop, emit)
            with self.lock:
                stopped = bool(stop.is_set() or result.get('stopped'))
                self.store.update_task(task_id, status='stopped' if stopped else 'completed', result=result)
            message = ('任务已停止并保留回执。' if stopped else '任务执行已返回；这不自动代表校准质量通过。')
            notice = ('assistant', task['title'] + '：' + message + '\n回执：' + json.dumps(result, ensure_ascii=False)[:12000])
        except Exception as exc:
            status = 'interrupted' if isinstance(exc, InterruptedError) else 'blocked' if isinstance(exc, ValueError) and not dispatched else 'failed'
            with self.lock:
                receipt = dict(execution_state='requires_review' if dispatched else 'not_confirmed',
                               partial_evidence_saved=dispatched, automatic_retry=False)
                self.store.update_task(task_id, status=status, error=str(exc)[:4000], result=receipt)
            notice = ('system', task['title'] + '：执行受阻，未自动重试。' + str(exc)[:2000])
        if notice is not None:
            try:
                self.store.message(task['chat_id'], notice[0], notice[1])
            except (OSError, ValueError):
                try:
                    self.store.event(task_id, '任务回执已保存；对话通知保存失败，请查看任务卡。', kind='notification_error')
                except (OSError, ValueError):
                    pass

    def _read_file(self, relative, *, result=False, start_line=1, line_count=200):
        if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
            raise ValueError('请使用项目内的相对路径和 / 分隔符')
        value = Path(relative)
        if value.is_absolute() or '..' in value.parts:
            raise ValueError('路径必须位于授权项目内')
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('路径超出项目范围')
        allowed = ('docs/', 'qcal-agent/src/', 'qcal-agent/tests/', 'qcal-control/src/',
                   'qcal-control/tests/', 'qcal-web/frontend/', 'qcal-web/tests/')
        if result:
            allowed = ('data/', 'qcal-agent/data/')
            if path.name not in {'analysis.json', 'session.json', 'batch.json', 'state.json', 'workflow.json',
                                 'parallel-hardware-status.json', 'campaign.log', 'status.json'}:
                raise ValueError('仅允许读取保存的分析、状态和采集日志，不读取原始 IQ 或模型请求')
        if (relative != 'START_HERE.md' and not relative.startswith(allowed)) or path.suffix not in {'.py', '.md', '.json', '.log', '.html', '.js', '.css', '.cjs'}:
            raise ValueError('此路径不属于可读源码、文档或结果目录')
        current = self.root
        for part in value.parts:
            current = current / part
            if current.is_symlink() or (hasattr(current, 'is_junction') and current.is_junction()):
                raise ValueError('不读取符号链接或目录联结')
        if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError('文件不存在或超过读取上限')
        content = path.read_text(encoding='utf-8-sig')
        if result:
            return dict(path=relative, content=content[-32000:], truncated=len(content) > 32000)
        if type(start_line) is not int or start_line < 1 or type(line_count) is not int or not 1 <= line_count <= 300:
            raise ValueError('请提供有效起始行和 1–300 行读取数量')
        lines = content.splitlines(keepends=True)
        excerpt = ''.join(lines[start_line - 1:start_line - 1 + line_count])
        return dict(path=relative, start_line=start_line, total_lines=len(lines), content=excerpt[:32000],
                    truncated=start_line - 1 + line_count < len(lines) or len(excerpt) > 32000)

    def tool(self, chat_id, name, arguments):
        chat = self.store.chat(chat_id)
        from .wb_model import tools_for
        schema = next((item['function']['parameters'] for item in tools_for(chat['mode']) if item['function']['name'] == name), None)
        if schema is None:
            raise ValueError('工具不可用；代码修改需要在界面明确进入维护模式')
        if set(arguments) - set(schema['properties']) or set(schema['required']) - set(arguments):
            raise ValueError('工具参数不符合合同')
        if name == 'get_status':
            return self.context()
        if name == 'read_file':
            return self._read_file(arguments['path'], **{key: arguments[key] for key in ('start_line', 'line_count') if key in arguments})
        if name == 'find_files':
            query = arguments['query']
            if not isinstance(query, str) or not 1 <= len(query) <= 100:
                raise ValueError('文件名关键词长度应为 1–100')
            matches = []
            for prefix in ('docs', 'qcal-agent/src', 'qcal-agent/tests', 'qcal-control/src', 'qcal-control/tests', 'qcal-web/frontend'):
                for path in (self.root / prefix).rglob('*'):
                    if path.is_file() and path.suffix in {'.py', '.md', '.html', '.js', '.css'} and query.lower() in path.name.lower():
                        matches.append(path.relative_to(self.root).as_posix())
                        if len(matches) >= 200:
                            return dict(paths=matches, truncated=True)
            return dict(paths=matches, truncated=False)
        if name == 'read_result':
            if bool(arguments.get('task_id')) == bool(arguments.get('path')):
                raise ValueError('请指定一个 task_id 或 path')
            return self.store.task(arguments['task_id']) if arguments.get('task_id') else self._read_file(arguments['path'], result=True)
        if name == 'propose_experiment':
            return self.propose(chat_id, **arguments)
        if name == 'stop_task':
            return self.action(arguments['task_id'], 'stop')
        if name == 'maintenance':
            from .wb_maintenance import MaintenanceWorkspace
            workspace = MaintenanceWorkspace(self.root, self.store.directory / 'maintenance' / chat_id)
            action = arguments['action']
            if action == 'create':
                return workspace.create()
            if action == 'read':
                return workspace.read(arguments['path'])
            if action == 'write':
                return workspace.write(arguments['path'], arguments['content'])
            if action == 'replace':
                saved = workspace.read(arguments['path'])
                old = arguments.get('old')
                new = arguments.get('new')
                if not saved.get('ok') or saved.get('redacted') or not isinstance(old, str) or not old or not isinstance(new, str):
                    raise ValueError('替换需要可读副本、非空原文和明确新文本')
                if saved['content'].count(old) != 1:
                    raise ValueError('原文必须在副本中精确匹配一次，请重新读取文件核对')
                return workspace.write(arguments['path'], saved['content'].replace(old, new, 1))
            if action == 'diff':
                return workspace.diff()
            if action == 'test':
                return workspace.test(arguments['paths'])
            raise ValueError('未知维护操作')
        raise ValueError('未知工具')

    def wait_idle(self):
        with self.lock:
            futures = list(self.futures)
        wait(futures)

    def close(self):
        with self.lock:
            self.closed = True
            for stop in self.stops.values():
                stop.set()
        self.pool.shutdown(wait=True)
        self.worker_pool.shutdown(wait=True)
        self.store.close()
