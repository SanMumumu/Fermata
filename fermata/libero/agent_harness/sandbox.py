"""Run CaPtain's persistent Python worker in a private filesystem and network namespace."""
from fermata.paths import FERMATA_ROOT
import contextlib
import json
import os
from pathlib import Path
import shutil
import socketserver
import tempfile
import threading

from captain_harness.react.python_repl import PythonRepl
from captain_harness.server.episode_launch import build_workspace

ROOT=FERMATA_ROOT
HARNESS=ROOT.parent/'CaPtain/harness'
BASE=ROOT.parent/'envs/captain-python-3.11.16'
STUDENT=ROOT.parent/'envs/captain-student-3.11.16/lib/python3.11/site-packages'
WIRE_LIMIT=2**20

TRANSPORT='''
def _exchange(route,payload):
    import socket
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.connect('/broker/capabilities')
        with sock.makefile('rwb') as stream:
            stream.write(json.dumps([route,payload],default=_plain).encode()+b'\\n')
            stream.flush()
            response=json.loads(stream.readline())
    if 'error' in response:
        raise RuntimeError(response['error'])
    return response['result']

def _post(route,payload,timeout=None):
    return _exchange(route,payload)

def _get(route,timeout=None):
    return _exchange(route,None)
'''


class WorkerSandbox:
    def __init__(self, workspace,broker, harness_root=HARNESS):
        self.harness_root = harness_root
        self.workspace=workspace.resolve()
        self.broker=broker

    def wrap(self,argv,*,cwd):
        cmd=[shutil.which('bwrap') or '/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session',
             '--cap-drop','ALL','--dev','/dev','--tmpfs','/tmp','--dir','/runtime',
             '--ro-bind','/usr/lib/x86_64-linux-gnu','/lib/x86_64-linux-gnu',
             '--ro-bind','/usr/lib64','/lib64','--dir','/usr/lib','--symlink','/lib/x86_64-linux-gnu','/usr/lib/x86_64-linux-gnu',
             '--ro-bind',str(BASE),'/python','--ro-bind',str(STUDENT),'/student',
             '--ro-bind',str(self.broker),'/broker','--tmpfs',str(cwd),
             '--ro-bind',str(cwd/'robot.py'),str(cwd/'robot.py'),
             '--ro-bind',str(cwd/'TASK.md'),str(cwd/'TASK.md'),
             '--ro-bind',str(cwd/'images'),str(cwd/'images'),
             '--ro-bind',str(Path(__file__).with_name('worker_start.py')),'/runtime/start.py',
             '--ro-bind',str(self.harness_root/'src/captain_harness/react/python_worker.py'),'/runtime/python_worker.py',
             '--chdir',str(cwd),'--','/python/bin/python3.11','-I','-u','/runtime/start.py']
        return cmd


@contextlib.contextmanager
def program_session(client, info, episode_dir, *, wall_time=360, max_actions=150, max_calls=600, existing=False, startup=None, harness_root=HARNESS):
    manifest=client.request('/manifest')
    allowed={c['name'] for c in manifest['manifest']['capabilities']}
    workspace=episode_dir/'workspace' if existing else build_workspace(
        episode_dir,info,manifest,wall_time_s=wall_time,max_actions=max_actions,max_tool_calls=max_calls,runtime='python')
    robot=workspace/'robot.py'
    original=robot.read_text()
    if TRANSPORT not in original:
        robot.write_text(original[:original.index('def _post(')]+TRANSPORT+'\n'+original[original.index('_CELL = '):])

    class Broker(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                packet=self.rfile.readline(WIRE_LIMIT+1)
                if len(packet)>WIRE_LIMIT:raise ValueError('Oversized request')
                route,payload=json.loads(packet)
                if route=='/call' and isinstance(payload,dict) and payload.get('name') in allowed:
                    result=client.invoke(payload['name'],payload['arguments'])
                elif route=='/finish' and isinstance(payload,dict):
                    result=client.invoke('finish',{'note':str(payload.get('note',''))[:2000]})
                elif payload is None and (route in ('/manifest','/health') or
                        (isinstance(route,str) and route.partition('?')[0]=='/history')):
                    result=client.request(route)
                else:
                    raise ValueError('Unsupported public simulator operation')
                reply={'result':result}
            except Exception as err:
                reply={'error':str(err)[:512]}
            self.wfile.write(json.dumps(reply).encode()+b'\n')

    with tempfile.TemporaryDirectory(prefix='fermata-sim-',dir='/dev/shm') as tmp:
        broker_dir=Path(tmp)
        with socketserver.UnixStreamServer(str(broker_dir/'capabilities'),Broker) as broker:
            thread=threading.Thread(target=broker.serve_forever,daemon=True);thread.start()
            repl=PythonRepl(sandbox=WorkerSandbox(workspace,broker_dir,harness_root),
                 env={'PATH':'/python/bin','LANG':'C.UTF-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
                 python='/python/bin/python3.11',startup=startup or 'import robot\nfrom robot import *\nimport numpy as np\nimport math, json')
            try:
                repl.start()
                yield repl
            finally:
                repl.close();broker.shutdown();thread.join()
