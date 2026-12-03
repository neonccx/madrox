"""Loopback-only studio sharing the CLI's controller and hardware serialization."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import threading
from urllib.parse import urlsplit, parse_qs


def start_server(workspace,port=8769):
    server=StudioServer(('127.0.0.1',port),workspace)
    threading.Thread(target=server.serve_forever,name='qcal-studio',daemon=True).start()
    return server


class StudioServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,workspace):
        super().__init__(address,StudioHandler)
        self.workspace=workspace;self.token=secrets.token_urlsafe(32)
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='studio-request')
        self.future=None;self.submit_lock=threading.Lock()
    def server_close(self):
        super().server_close()
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,status,value,content_type='application/json; charset=utf-8'):
        body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode() if isinstance(value,(dict,list)) else value
        self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(body)
    def valid_host(self):
        return self.headers.get('Host')=='127.0.0.1:'+str(self.server.server_port)
    def do_GET(self):
        if not self.valid_host():return self.send(403,{'error':'invalid host'})
        route=urlsplit(self.path)
        if route.path=='/':
            page=self.server.workspace.root/'qcal-web/frontend/studio.html'
            return self.send(200,page.read_bytes(),'text/html; charset=utf-8')
        if route.path in {'/studio.css', '/studio.js', '/studio-actions.js', '/studio-console.js'}:
            page = self.server.workspace.root / 'qcal-web/frontend' / route.path[1:]
            content_type = 'text/css' if page.suffix == '.css' else 'application/javascript'
            return self.send(200, page.read_bytes(), content_type + '; charset=utf-8')
        if route.path=='/madrox-icon.png':
            icon=self.server.workspace.root/'qcal-web/frontend/madrox-icon.png'
            return self.send(200,icon.read_bytes(),'image/png')
        if route.path=='/help':
            page=self.server.workspace.root/'qcal-web/frontend/studio-help.html'
            return self.send(200,page.read_bytes(),'text/html; charset=utf-8')
        if route.path=='/api/state':
            state=self.server.workspace.snapshot();state['token']=self.server.token
            state['reasoning']=self.server.workspace.reasoning()
            images=[]
            for event in state['events']:
                if event['kind']=='result':
                    folder=Path(event['attempt'])
                    for name in ('plot.png','iq_report.png','iq.png'):
                        image=folder/name
                        if image.is_file() and image.is_relative_to(self.server.workspace.folder):
                            images.append(dict(step=event['index'],qubit=event['qubit'],title=event['text'],path=image.relative_to(self.server.workspace.folder).as_posix()));break
            state['images']=images[-30:]
            return self.send(200,state)
        if route.path=='/image':
            try:
                value=parse_qs(route.query,strict_parsing=True)['path'][0]
                root=self.server.workspace.folder.resolve();image=(root/value).resolve()
                if not image.is_relative_to(root) or image.suffix.lower() not in {'.png','.jpg','.jpeg'} or not image.is_file():raise ValueError()
                return self.send(200,image.read_bytes(),mimetypes.guess_type(image.name)[0])
            except (ValueError,KeyError,OSError):return self.send(404,{'error':'image not found'})
        return self.send(404,{'error':'not found'})
    def do_POST(self):
        origin='http://127.0.0.1:'+str(self.server.server_port)
        if not self.valid_host() or self.headers.get('Origin') not in {None,origin} or not secrets.compare_digest(self.headers.get('X-Qcal-Token',''),self.server.token):
            return self.send(403,{'error':'invalid request origin/token'})
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send(415,{'error':'JSON required'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=32768:raise ValueError('invalid body size')
            value=json.loads(self.rfile.read(size))
            if not isinstance(value,dict):raise ValueError('object required')
            if self.path=='/api/stop':
                self.server.workspace.request_stop();return self.send(200,{'ok':True})
            if self.path=='/api/reasoning':
                if set(value) != {'effort'}:raise ValueError('expected effort')
                return self.send(200, self.server.workspace.update_reasoning(value['effort']))
            if self.path=='/api/dataset':
                if set(value)!={'enabled'}:raise ValueError('unknown fields')
                self.server.workspace.set_training(value['enabled']);return self.send(200,{'ok':True})
            if self.path!='/api/chat':return self.send(404,{'error':'not found'})
            if 'text' not in value or set(value)-{'text','qubit'}:raise ValueError('unknown fields')
            from .studio_commands import prepare,apply
            mode,payload=prepare(self.server.workspace,value['text'],value.get('qubit'))
            if mode in {'read','stop'}:
                apply(self.server.workspace,mode,payload,value.get('qubit'))
                return self.send(200,{'ok':True})
            with self.server.submit_lock:
                if self.server.workspace.busy or (self.server.future and not self.server.future.done()):
                    return self.send(409,{'error':'任务执行中；请等待或停止'})
                self.server.future=self.server.executor.submit(apply,self.server.workspace,mode,payload,value.get('qubit'))
            return self.send(202,{'accepted':True})
        except (ValueError,TypeError,KeyError) as exc:return self.send(400,{'error':str(exc)})

if __name__=='__main__':
    import argparse
    from .discovery import discover,model_status,simulator_hardware
    from .interactive import CalibrationWorkspace
    parser=argparse.ArgumentParser(description='Madrox')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--home',type=Path)
    parser.add_argument('--port',type=int,default=8769)
    parser.add_argument('--open-browser', action='store_true', help='Open Madrox in the default browser')
    parser.add_argument('--simulate',action='store_true',help='Explicitly use simulator; never probe or acquire native hardware')
    from .settings import app_home
    args=parser.parse_args();root=args.root.resolve();home=app_home(args.home)
    if args.simulate:
        discovery=dict(hardware=simulator_hardware(root),model=model_status(home,probe=False))
    else:discovery=discover(root,home)
    workspace=CalibrationWorkspace(root,home,discovery)
    server=StudioServer(('127.0.0.1',args.port),workspace)
    url = f'http://127.0.0.1:{server.server_port}/'
    print(f'Madrox {url}', flush=True)
    if args.open_browser:
        import webbrowser
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    print('Data: '+str(workspace.folder),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:workspace.request_stop()
    finally:server.server_close();workspace.close()
