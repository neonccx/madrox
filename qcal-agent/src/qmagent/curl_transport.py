"""HTTPX transport using native curl, with private stdin configuration and SSE.

TLS verification stays enabled. There are no redirects, retries, browser
identities, credential files, or command-line request data. Curl's own config
format is used, not a shell; stderr is drained without exposing its contents.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading

import httpx


def _quote(value):
    if any(ord(char)<32 and char not in '\t\n\r\v' for char in value):
        raise httpx.LocalProtocolError('Native curl request contains an unsupported control character')
    return '"'+value.replace('\\','\\\\').replace('"','\\"').replace('\t','\\t').replace('\n','\\n').replace('\r','\\r').replace('\v','\\v')+'"'


def _environment(request):
    allowed={'systemroot','windir','path','pathext','temp','tmp','userprofile','appdata',
        'localappdata','programdata','ssl_cert_file','ssl_cert_dir','curl_ca_bundle',
        'http_proxy','https_proxy','all_proxy','no_proxy'}
    secrets=[]
    for name,value in request.headers.multi_items():
        if name.lower() in {'authorization','proxy-authorization','x-api-key','api-key'}:
            secrets.extend([value,value.removeprefix('Bearer ')])
    return {key:value for key,value in os.environ.items() if key.lower() in allowed
        and not any(secret and secret in value for secret in secrets)}


class _CurlStream(httpx.SyncByteStream):
    def __init__(self,process,request,discard):
        self.process=process;self.request=request;self.discard=discard;self.closed=False
        self.stderr_thread=threading.Thread(target=self._drain_stderr,daemon=True,name='qcal-curl-stderr')
        self.stderr_thread.start()

    def _drain_stderr(self):
        try:
            while self.process.stderr.read(8192):pass
        except (OSError,ValueError):pass

    def _failure(self,code):
        if code==28:return httpx.ReadTimeout('Native curl request timed out',request=self.request)
        if code in {5,6,7,35,51,58,60,77}:
            return httpx.ConnectError('Native curl connection or TLS verification failed',request=self.request)
        return httpx.ReadError('Native curl request failed',request=self.request)

    def finish(self):
        try:
            code=self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.close()
            raise httpx.ReadTimeout('Native curl completion timed out',request=self.request) from None
        finally:
            self.close()
        if code:raise self._failure(code)

    def __iter__(self):
        try:
            while True:
                # read1 returns available pipe bytes, allowing SSE callbacks
                # before the child exits or the complete response is buffered.
                chunk=self.process.stdout.read1(65536)
                if not chunk:break
                yield chunk
            self.finish()
        except (TimeoutError,subprocess.TimeoutExpired):
            raise httpx.ReadTimeout('Native curl response timed out',request=self.request) from None
        except (OSError,ValueError):
            raise httpx.ReadError('Native curl response could not be read',request=self.request) from None
        finally:
            self.close()

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=2)
        except (OSError,subprocess.TimeoutExpired):pass
        finally:
            for pipe in (self.process.stdin,self.process.stdout):
                try:pipe.close()
                except OSError:pass
            self.stderr_thread.join(timeout=2)
            try:self.process.stderr.close()
            except OSError:pass
            self.discard(self)


class CurlTransport(httpx.BaseTransport):
    """Stateless per-request native curl subprocesses, reusable after close()."""
    def __init__(self,*,executable=None,default_timeout=180.):
        self.executable=str(executable or
            (Path('C:/Windows/System32/curl.exe') if os.name=='nt' else shutil.which('curl') or 'curl'))
        self.default_timeout=default_timeout
        self._active=set();self._lock=threading.Lock()

    def _discard(self,stream):
        with self._lock:self._active.discard(stream)

    def _config(self,request):
        if request.url.scheme not in {'http','https'} or request.url.username or request.url.password:
            raise httpx.LocalProtocolError('Native curl requires an HTTP URL without embedded credentials')
        body=request.read()
        try:text=body.decode('utf-8')
        except UnicodeDecodeError:
            raise httpx.LocalProtocolError('Native curl model requests must contain UTF-8 text') from None
        timeout=request.extensions.get('timeout',{}).get('read',self.default_timeout)
        timeout=self.default_timeout if timeout is None else timeout
        connect_timeout=request.extensions.get('timeout',{}).get('connect',min(15.,timeout))
        connect_timeout=min(15.,timeout) if connect_timeout is None else min(connect_timeout,timeout)
        lines=['silent','show-error','no-buffer','include','suppress-connect-headers',
            'proto = "=http,https"','max-time = '+_quote(str(timeout)),
            'connect-timeout = '+_quote(str(connect_timeout)),
            'url = '+_quote(str(request.url)),'request = '+_quote(request.method)]
        for name,value in request.headers.multi_items():
            if name.lower() in {'host','content-length','transfer-encoding'}:continue
            if name.lower()=='user-agent' and value.lower().startswith('python-httpx/'):continue
            if any(char in name+value for char in '\r\n\0'):
                raise httpx.LocalProtocolError('Native curl request header contains a control character')
            lines.append('header = '+_quote(name+': '+value))
        if body:lines.append('data-raw = '+_quote(text))
        return ('\n'.join(lines)+'\n').encode('utf-8')

    def handle_request(self,request):
        config=self._config(request)
        try:
            process=subprocess.Popen([self.executable,'--disable','--config','-'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                bufsize=65536,env=_environment(request),
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except OSError:
            raise httpx.ConnectError('Native curl could not be started',request=request) from None
        stream=_CurlStream(process,request,self._discard)
        with self._lock:self._active.add(stream)
        try:
            try:
                process.stdin.write(config);process.stdin.flush();process.stdin.close()
            except OSError:
                stream.finish()
                raise httpx.WriteError('Native curl request input could not be written',request=request) from None
            total=0
            while True:
                status=process.stdout.readline(65537);total+=len(status)
                if not status:
                    stream.finish()
                    raise httpx.RemoteProtocolError('Native curl returned no HTTP response',request=request)
                parts=status.rstrip(b'\r\n').split(b' ',2)
                if len(parts)<2 or not parts[0].startswith(b'HTTP/'):
                    raise httpx.RemoteProtocolError('Native curl returned invalid HTTP status',request=request)
                try:code=int(parts[1])
                except ValueError:
                    raise httpx.RemoteProtocolError('Native curl returned invalid HTTP status',request=request) from None
                headers=[]
                while True:
                    line=process.stdout.readline(65537);total+=len(line)
                    if total>262144:raise httpx.RemoteProtocolError('Native curl response headers exceed limit',request=request)
                    if line in (b'\r\n',b'\n'):break
                    if not line:stream.finish()
                    if not line or b':' not in line:
                        raise httpx.RemoteProtocolError('Native curl returned incomplete HTTP headers',request=request)
                    name,value=line.rstrip(b'\r\n').split(b':',1)
                    headers.append((name,value.strip()))
                if 100<=code<200:
                    if code==101:raise httpx.RemoteProtocolError('Native curl protocol switching is unsupported',request=request)
                    continue
                return httpx.Response(code,headers=headers,stream=stream,
                    extensions={'http_version':parts[0]},request=request)
        except (TimeoutError,subprocess.TimeoutExpired):
            stream.close()
            raise httpx.ReadTimeout('Native curl response timed out',request=request) from None
        except OSError:
            stream.close()
            raise httpx.ReadError('Native curl response could not be read',request=request) from None
        except BaseException:
            stream.close();raise

    def close(self):
        # ApiPolicy recreates failed clients using the same options. Closing
        # live children must not permanently disable this reusable transport.
        with self._lock:streams=list(self._active)
        for stream in streams:stream.close()
