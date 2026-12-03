"""Serve a specific checkpoint for one finite batch under its existing renderer lease."""
from rua_dualmode.paths import POLICY_PYTHON, RUN_DIR, STARVLA_ROOT, VLA_EVAL_ROOT
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from rua_dualmode.libero.benchmark.libero_plus.config import ROOT, policy_identity, require_permit
from rua_dualmode.libero.benchmark.libero_plus.rpc import SCHEMA


def _owner(out):
    study = RUN_DIR / os.environ["RUA_PLUS_STUDY"]
    gpu = int(os.environ["RUA_PLUS_GPU"])
    if not out.resolve().is_relative_to(study.resolve()):
        raise ValueError("Output is outside the active study")
    ancestors = set()
    pid = os.getpid()
    while pid > 1:
        ancestors.add(pid)
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    for path in (study / "services").glob(f"gpu{gpu}*/ready.json"):
        info = json.loads(path.read_text())
        if info["supervisor"] not in ancestors or info["gpu"] != gpu:
            continue
        for claim in (path.parent / "queue").glob("*.active"):
            job = json.loads(claim.read_text())
            if job["kind"] in {"lite_batch", "router"} and Path(job["out"]).resolve() == out.resolve():
                return {"supervisor": info["supervisor"], "gpu": gpu, "job": str(claim)}
    raise RuntimeError("No matching active parent job under the study GPU lease")


@contextmanager
def batch_policy(permit, out, checkpoint=None, full=False):
    if checkpoint is None and not full:
        yield []
        return
    require_permit(permit, "policy")
    owner = _owner(out)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (
        ROOT, STARVLA_ROOT, VLA_EVAL_ROOT)))}
    if full:
        expected = policy_identity("recovery")
        command = ["rua_dualmode.libero.evaluation.serve_libero_plus", "--adapter", "recovery"]
        flag = "--full-rpc-url"
    else:
        from rua_dualmode.libero.evaluation.serve_lite import lite_identity
        expected = lite_identity(checkpoint)
        command = ["rua_dualmode.libero.evaluation.serve_lite", "--checkpoint", str(checkpoint)]
        flag = "--lite-rpc-url"
    raw = [POLICY_PYTHON, "-m", *command, "--permit", str(permit), "--rpc-url", url]
    http = build_opener(ProxyHandler({}))
    started = time.monotonic()
    with (out / "batch-policy.log").open("x") as log:
        proc = subprocess.Popen(raw, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            while True:
                if proc.poll() is not None or time.monotonic() - started > 600:
                    raise RuntimeError("Batch policy failed to become ready")
                try:
                    with http.open(url + "/version", timeout=2) as response:
                        actual = json.load(response)
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(1)
                    continue
                if actual["schema"] != SCHEMA or actual["identity"] != expected:
                    raise RuntimeError("Batch policy identity differs from enrolled checkpoint")
                break
            info = {**owner, "url": url, "identity": expected, "pid": proc.pid,
                    "start_mono_s": started, "ready_mono_s": time.monotonic()}
            (out / "batch-policy.json").write_text(json.dumps(info, indent=2))
            yield [flag, url]
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            (out / "batch-policy-release.json").write_text(json.dumps(
                {**owner, "stopped_mono_s": time.monotonic(), "returncode": proc.returncode}, indent=2))
