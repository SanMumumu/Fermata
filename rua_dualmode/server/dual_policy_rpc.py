"""Simulation-side local pipe to the single shared ACT/Agent model."""
from pathlib import Path
import pickle
import subprocess

from rua_dualmode.sim.robotwin.collect import CAMERAS
from rua_dualmode.sim.robotwin.evaluate import POLICY_PYTHON


class DualPolicy:
    def __init__(self,checkpoint,adapter,log_path,proof=None,decoder_policy=None):
        self.log=Path(log_path).open("w")
        command=[POLICY_PYTHON,"-u","-m","rua_dualmode.server.dual_policy_worker","--checkpoint",str(checkpoint),"--adapter",str(adapter)]
        if proof is not None:command += ["--case-manifest",str(proof)]
        if decoder_policy is not None:command += ["--decoder-policy",str(decoder_policy)]
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        try:
            self.audit=pickle.load(self.process.stdout);assert self.audit["ready"]
        except Exception:
            self.close();raise

    def request(self,value):
        pickle.dump(value,self.process.stdin);self.process.stdin.flush()
        return pickle.load(self.process.stdout)

    def predict(self,images,language):
        return self.request({"mode":"act","image":[images[c] for c in CAMERAS],"lang":language})

    def generate(self,images,language,robot,signal):
        return self.request({"mode":"agent","image":[images[c] for c in CAMERAS],"lang":language,"robot":robot,"signal":signal})

    def close(self):
        if self.process.poll() is None:
            self.process.terminate();self.process.wait(timeout=30)
        self.log.close()
