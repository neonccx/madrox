"""One sequential disconnected preflight child; never a native submitter."""
import hashlib
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PersistentSDK:
    def __init__(self, config, *, log):
        self.config = json.loads(Path(config).read_text(encoding='utf-8'))
        self.snapshot = Path(self.config['snapshot'])
        self.snapshot_sha = sha(self.snapshot)
        self.messages = queue.Queue()
        self.stream = Path(log).open('a', encoding='utf-8')
        self.child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8',
            '-m', 'qmagent.native_sdk_worker', '--config', str(config),
            '--config-sha', sha(config)], cwd='D:/bishe', stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stream, text=True, encoding='utf-8',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.launcher_pid = self.child.pid
        def read_messages():
            try:
                for line in self.child.stdout:
                    self.messages.put(json.loads(line))
            except Exception as exc:
                self.messages.put(dict(ok=False, error=repr(exc)))
            finally:
                self.messages.put(dict(ok=False, error='Offline worker exited; no automatic restart'))
        self.reader = threading.Thread(target=read_messages, daemon=True)
        self.reader.start()
        try:
            ready = self._wait(60)
            if ready.get('event') != 'ready' or not (ready.get('pid') == self.launcher_pid
                    or ready.get('parent_pid') == self.launcher_pid):
                raise RuntimeError('Offline worker identity did not bind')
            self.pid = ready['pid']
        except BaseException:
            self.close()
            raise

    def _wait(self, timeout, tick=None):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if tick:
                tick()
            try:
                result = self.messages.get(timeout=.05)
            except queue.Empty:
                continue
            if not result.get('ok'):
                raise RuntimeError('Offline SDK refused: '+result.get('error', 'unknown error'))
            return result
        raise TimeoutError('Offline SDK timed out; preserve program, no automatic restart')

    def build(self, source, output, *, tick=None):
        if self.child.poll() is not None:
            raise RuntimeError('Offline worker exited; no automatic restart')
        request = dict(input=str(source), input_sha256=sha(source),
            snapshot=str(self.snapshot), snapshot_sha256=self.snapshot_sha, output=str(output))
        self.child.stdin.write(json.dumps(request)+'\n')
        self.child.stdin.flush()
        result = self._wait(60, tick)
        if result.get('input_sha256') != request['input_sha256'] or result.get('output') != str(output):
            raise RuntimeError('Offline response identity differs')
        return result

    def close(self):
        if getattr(self, 'child', None) is not None:
            if self.child.poll() is None:
                try:
                    self.child.stdin.close()
                    self.child.wait(timeout=5)
                except Exception:
                    self.child.terminate()
                    self.child.wait(timeout=5)
            self.child.stdout.close()
        if getattr(self, 'stream', None) is not None:
            self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
