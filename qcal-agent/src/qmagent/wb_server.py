"""Standalone local workbench; starting it never connects to acquisition hardware."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
from urllib.parse import parse_qs, urlsplit


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, workbench):
        if address[0] != '127.0.0.1':
            raise ValueError('工作台仅绑定本机 127.0.0.1')
        super().__init__(address, WorkbenchHandler)
        self.workbench = workbench
        self.token = secrets.token_urlsafe(32)


class WorkbenchHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, value, content_type='application/json; charset=utf-8'):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8') if isinstance(value, (dict, list)) else value
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(body)

    def valid_origin(self):
        host = '127.0.0.1:' + str(self.server.server_port)
        return (self.headers.get('Host') == host
                and self.headers.get('Origin') in {None, 'http://' + host}
                and self.headers.get('Sec-Fetch-Site') not in {'cross-site', 'same-site'})

    def do_GET(self):
        if not self.valid_origin():
            return self.send(403, {'error': '请求来源不匹配'})
        route = urlsplit(self.path)
        workbench = self.server.workbench
        try:
            if route.path == '/api/state':
                return self.send(200, dict(workbench.state(), token=self.server.token))
            if route.path in {'/', '/workbench.html', '/workbench.js', '/workbench.css', '/madrox-icon.png'}:
                name = 'workbench.html' if route.path == '/' else route.path[1:]
                path = workbench.root / 'qcal-web/frontend' / name
                content_type = mimetypes.guess_type(path.name)[0]
                if path.suffix != '.png':
                    content_type += '; charset=utf-8'
                return self.send(200, path.read_bytes(), content_type)
            if route.path == '/api/artifact':
                relative = parse_qs(route.query, strict_parsing=True).get('path', [''])[0]
                path = self.artifact(relative)
                return self.send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0])
            return self.send(404, {'error': '未找到入口'})
        except (ValueError, OSError, KeyError, TypeError):
            return self.send(404, {'error': '资源不存在或不属于允许的结果目录'})

    def artifact(self, relative):
        if not isinstance(relative, str) or not relative.startswith(('data/', 'qcal-agent/data/')) or '\\' in relative or ':' in relative:
            raise ValueError('不支持的结果路径')
        root = self.server.workbench.root
        current = root
        for part in Path(relative).parts:
            if part == '..':
                raise ValueError('不能访问父目录')
            current = current / part
            if current.is_symlink() or (hasattr(current, 'is_junction') and current.is_junction()):
                raise ValueError('不读取链接')
        current = current.resolve()
        if not current.is_relative_to(root) or current.suffix.lower() not in {'.png', '.jpg', '.jpeg'} or current.stat().st_size > 16 * 1024 * 1024:
            raise ValueError('不是允许的结果图')
        return current

    def do_POST(self):
        if not self.valid_origin() or not secrets.compare_digest(self.headers.get('X-Qcal-Token', ''), self.server.token):
            return self.send(403, {'error': '请求来源或令牌无效，请刷新工作台'})
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            return self.send(415, {'error': '需要 JSON 请求'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 96000:
                raise ValueError('请求大小超出限制')
            value = json.loads(self.rfile.read(size))
            if not isinstance(value, dict):
                raise ValueError('请求必须是对象')
            routes = {'/api/chats': ({'title', 'mode'}, set()),
                      '/api/chat': ({'chat_id', 'text'}, {'chat_id', 'text'}),
                      '/api/mode': ({'chat_id', 'mode'}, {'chat_id', 'mode'}),
                      '/api/task-action': ({'task_id', 'action'}, {'task_id', 'action'}),
                      '/api/tasks': ({'chat_id', 'kind', 'spec', 'title'}, {'chat_id', 'kind', 'spec'})}
            if self.path not in routes:
                return self.send(404, {'error': '未找到入口'})
            allowed, required = routes[self.path]
            if set(value) - allowed or required - set(value):
                raise ValueError('请求字段不符合合同')
            workbench = self.server.workbench
            if self.path == '/api/chats':
                return self.send(201, workbench.store.create_chat(**value))
            if self.path == '/api/mode':
                return self.send(200, workbench.store.set_mode(value['chat_id'], value['mode']))
            if self.path == '/api/task-action':
                return self.send(200, workbench.action(value['task_id'], value['action']))
            if self.path == '/api/tasks':
                return self.send(201, workbench.propose(**value))
            workbench.send(value['chat_id'], value['text'])
            return self.send(202, {'accepted': True})
        except (ValueError, TypeError, KeyError) as exc:
            return self.send(400, {'error': str(exc)[:2000]})
        except OSError:
            return self.send(500, {'error': '保存失败，未确认操作完成；请检查本地存储。'})


def main(argv=None):
    from .wb_runtime import Workbench
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--home', type=Path)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--port', type=int, default=8770)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    home = args.home or root / 'qcal-agent/.qcal-home'
    directory = args.directory or root / 'data/agent-workbench'
    workbench = Workbench(root, home, directory)
    server = None
    try:
        server = WorkbenchServer(('127.0.0.1', args.port), workbench)
        print('Madrox 工作台 http://127.0.0.1:' + str(server.server_port) + '/', flush=True)
        print('只读启动；不连接或重启测控服务。历史：' + str(workbench.store.directory), flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
        workbench.close()


if __name__ == '__main__':
    main()
