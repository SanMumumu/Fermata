"""Keep the original CaPtain driver, model-visible contract and budgets in the isolated worker."""
from rua_dualmode.paths import CAPTAIN_ROOT, RUA_ROOT

import importlib.util
import json
import os
from pathlib import Path
import sys
from captain_harness.server import episode_launch
from rua_dualmode.libero.agent_harness.sandbox import program_session
from rua_dualmode.libero.agent_harness.tool import CaptainClient

ROOT=RUA_ROOT
OFFICIAL=CAPTAIN_ROOT / 'harness'


def persistent_session(client, info, out, *, helpers=False, startup=None, **options):
    if helpers:
        from rua_dualmode.libero.agent_harness.cell_view import PREAMBLE
        startup = (startup or "import robot\nfrom robot import *\nimport numpy as np\nimport math, json") + "\n" + PREAMBLE
    return program_session(client, info, out, startup=startup, **options)


class SimulatorRepl:
    def __init__(self,*,sandbox,env,python,startup):
        self.out=sandbox.workspace.parent
        self.startup=startup
        self.live=None
        self.scope=None

    def start(self):
        info=json.loads((self.out/'server.json').read_text())
        self.scope=persistent_session(CaptainClient(info['port']),info,self.out,existing=True,startup=self.startup,
                                      helpers=os.environ.get("CAP_PROGRAM_HELPERS") == "1")
        self.live=self.scope.__enter__()
        SimulatorRepl.current=self

    def run(self,*args,**kwargs):
        return self.live.run(*args,**kwargs)

    def close(self):
        if self.live is not None:
            summary=self.live.close()
            self.scope.__exit__(None,None,None)
            self.live=None
            return summary
        return {'closed':True}

    def __getattr__(self,name):
        return getattr(self.live,name)


if __name__=='__main__':
    tail_spec=os.environ.get('CAP_FORK_RETURN_SPEC')
    mode_spec=os.environ.get('CAP_MODE_CONFIG')
    if mode_spec and json.loads(Path(mode_spec).read_text())['mode']=='selector_tail':
        tail_spec=mode_spec
    if tail_spec:
        import signal
        import subprocess
        return_spec=json.loads(Path(tail_spec).read_text())
        def wait_suffix(process,url):
            if url:
                try:
                    episode_launch.http_json(url+'/shutdown','POST',{},timeout=30)
                except OSError:
                    if process.poll() is None:
                        raise
            try:
                rc=process.wait(timeout=return_spec['max_wall_s']+60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                raise
            if rc:
                raise RuntimeError(f'Continuation simulator exited {rc}')
        episode_launch.stop_server=wait_suffix
    if os.environ.get('CAPTURE_CAUSAL')=='1':
        from rua_dualmode.libero.datasets.capture_wire import install
        install(Path(sys.argv[sys.argv.index('--output-dir')+1]))
    spec=importlib.util.spec_from_file_location('reference_react_episode',OFFICIAL/'scripts/react_episode.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.PythonRepl=SimulatorRepl
    if os.environ.get('CAP_MODE_CONFIG'):
        from rua_dualmode.libero.state_forking.dispatch import install_loop
        install_loop(module,SimulatorRepl,Path(os.environ['CAP_MODE_CONFIG']))
    episode_launch.harness_python=lambda root:ROOT/'scripts/captain_sim.sh'
    raise SystemExit(module.main())
