"""Durable conversations and receipts for the independent workbench."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import threading
import uuid

from .storage import SessionLock, atomic_json, encoded, read_json


def now():
    return datetime.now().astimezone().isoformat()


class WorkbenchStore:
    MAX_STATE_BYTES = 24 * 1024 * 1024

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.owner = SessionLock(self.directory)
        self.lock = threading.RLock()
        self.path = self.directory / 'state.json'
        try:
            self.data = read_json(self.path) if self.path.exists() else {'version': 1, 'chats': [], 'tasks': []}
            self.committed = deepcopy(self.data)
            if self.data.get('version') != 1:
                raise ValueError('不支持的工作台存储版本')
            interrupted_chats = sum(bool(chat.get('busy')) for chat in self.data['chats'])
            interrupted_tasks = 0
            for chat in self.data['chats']:
                chat['busy'] = False
            for task in self.data['tasks']:
                if task['status'] in {'queued', 'running', 'stop_requested'}:
                    interrupted_tasks += 1
                    task.update(status='interrupted', updated_at=now(), error='工作台中断；请核对原始运行记录，禁止自动重放。')
            if interrupted_chats or interrupted_tasks:
                self.data['recovery'] = dict(time=now(), interrupted_chats=interrupted_chats, interrupted_tasks=interrupted_tasks)
            self._save(recovery=True)
        except BaseException:
            self.owner.close()
            raise

    def _save(self, *, recovery=False):
        try:
            limit = min(32 * 1024 * 1024, self.MAX_STATE_BYTES + 8 * 1024 * 1024) if recovery else self.MAX_STATE_BYTES
            if len(encoded(self.data)) > limit:
                raise ValueError('工作台历史已达容量上限；原记录保留，请使用新历史目录继续，不能覆盖旧历史。')
            atomic_json(self.path, self.data, replace=True)
        except BaseException:
            self.data = deepcopy(self.committed)
            raise
        self.committed = deepcopy(self.data)

    def snapshot(self):
        with self.lock:
            return deepcopy(self.data)

    def _chat(self, identity):
        for chat in self.data['chats']:
            if chat['id'] == identity:
                return chat
        raise ValueError('未找到对话')

    def _task(self, identity):
        for task in self.data['tasks']:
            if task['id'] == identity:
                return task
        raise ValueError('未找到任务')

    def chat(self, identity):
        with self.lock:
            return deepcopy(self._chat(identity))

    def task(self, identity):
        with self.lock:
            return deepcopy(self._task(identity))

    def create_chat(self, title='新实验任务', mode='experiment'):
        if mode not in {'experiment', 'maintenance'}:
            raise ValueError('未知工作模式')
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 120:
            raise ValueError('对话名称长度应为 1–120')
        with self.lock:
            chat = dict(id=uuid.uuid4().hex, title=title.strip(), mode=mode, messages=[], busy=False, created_at=now())
            self.data['chats'].append(chat)
            self._save()
            return deepcopy(chat)

    def set_mode(self, identity, mode):
        if mode not in {'experiment', 'maintenance'}:
            raise ValueError('未知工作模式')
        with self.lock:
            chat = self._chat(identity)
            if chat['busy']:
                raise ValueError('请在本次回复结束后切换模式')
            chat['mode'] = mode
            chat['messages'].append(self._message('system', '已进入维护模式：仅修改独立副本。' if mode == 'maintenance' else '已切换至实验模式。'))
            self._save()
            return deepcopy(chat)

    def set_busy(self, identity, busy):
        with self.lock:
            chat = self._chat(identity)
            if busy and chat['busy']:
                raise ValueError('当前对话正在回复，请等待本次回复结束')
            chat['busy'] = busy
            self._save()

    def _message(self, role, text):
        return dict(id=uuid.uuid4().hex, role=role, text=str(text)[:48000], time=now())

    def message(self, identity, role, text, *, reply_to=None):
        with self.lock:
            message = self._message(role, text)
            if reply_to is not None:
                message['reply_to'] = reply_to
            chat = self._chat(identity)
            if role == 'user' and chat['title'] == '新实验任务' and not any(item['role'] == 'user' for item in chat['messages']):
                chat['title'] = str(text).replace('\n', ' ')[:45]
            chat['messages'].append(message)
            self._save()
            return deepcopy(message)

    def create_task(self, chat_id, kind, spec, title):
        with self.lock:
            self._chat(chat_id)
            task = dict(id=uuid.uuid4().hex, chat_id=chat_id, kind=kind, spec=deepcopy(spec), title=title,
                        status='pending_approval', events=[], result=None, error=None, created_at=now(), updated_at=now())
            self.data['tasks'].append(task)
            self._save()
            return deepcopy(task)

    def update_task(self, identity, **values):
        with self.lock:
            task = self._task(identity)
            task.update(deepcopy(values), updated_at=now())
            self._save()
            return deepcopy(task)

    def event(self, identity, text, **values):
        with self.lock:
            task = self._task(identity)
            task['events'].append(dict(time=now(), text=str(text)[:8000], **values))
            task['events'] = task['events'][-300:]
            task['updated_at'] = now()
            self._save()

    def close(self):
        self.owner.close()
