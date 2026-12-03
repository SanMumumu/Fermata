"""Run an enrolled Code teacher wave inside a supervisor-held GPU lease using shared OFT."""
from __future__ import annotations
from rua_dualmode.paths import RUN_DIR

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
from rua_dualmode.libero.benchmark.libero_plus.config import ROOT, fingerprint, policy_identity, require_permit, require_prefix
from rua_dualmode.libero.benchmark.libero_plus.rpc import Transport
from rua_dualmode.libero.evaluation.code_skill_teacher import contract
from rua_dualmode.libero.evaluation.code_teacher_bridge import serve_job
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import write_json
from rua_dualmode.libero.recovery import code_teacher as code_teacher


def lease_owner():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu not in tuple(map(str, range(8))) or os.environ.get("MUJOCO_EGL_DEVICE_ID") != gpu:
        raise ValueError("Expected one coordinator-selected CUDA/EGL device")
    lease = ROOT.parent / "runs" / "resource_leases" / f"gpu-{gpu}.lock"
    expected = lease.stat()
    pid = os.getpid()
    while pid > 1:
        proc = Path("/proc") / str(pid)
        for fd in (proc / "fd").iterdir():
            try:
                stat = fd.stat()
                if (stat.st_dev, stat.st_ino) == (expected.st_dev, expected.st_ino):
                    info = (proc/"fdinfo"/fd.name).read_text().splitlines()
                    if any(line.startswith("lock:") and " FLOCK " in line and " WRITE " in line for line in info):
                        return {"device":gpu, "lease":str(lease), "holder_pid":pid}
            except FileNotFoundError:
                continue
        pid = int(next(x.split()[1] for x in (proc/"status").read_text().splitlines() if x.startswith("PPid:")))
    raise PermissionError("The calling supervisor must hold the shared device's write lease")


def native_identity(ready):
    for key in ("pid","supervisor"):
        os.kill(ready[key], 0)
    live = Transport(ready["url"])("/version", None, 5)
    if ready["role"] != "native" or live != ready["hello"] or live["identity"] != policy_identity("native"):
        raise ValueError("Shared native service incarnation or base policy differs")
    return live


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study","shared-study","permit","enrollment","native-ready"):
        p.add_argument("--" + name, type=Path, required=True)
    selection=p.add_mutually_exclusive_group()
    selection.add_argument("--source-model",choices=code_teacher.SOURCE_MODELS,default=code_teacher.SOURCE_MODEL)
    selection.add_argument("--skill-library", type=Path, help="If omitted, collect generation/repair teacher programs")
    selection.add_argument("--guard-repair-registration", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, choices=range(1,4), default=3)
    args = p.parse_args()
    for scope in ("fork","policy","perception"):
        require_permit(args.permit, scope)
    require_prefix("sim")
    lease = lease_owner()
    study, shared = args.study.resolve(strict=True), args.shared_study.resolve(strict=True)
    if (study != (RUN_DIR/"code_recovery").resolve(strict=True) or study == shared
            or not args.native_ready.resolve(strict=True).is_relative_to(shared/"services")
            or Path(args.name).name != args.name or args.name in ("", ".", "..")):
        raise ValueError("Expected the isolated Code study and shared native service")
    ready = json.loads(args.native_ready.read_text())
    identity = native_identity(ready)
    config = None
    guard = None
    source_model = args.source_model
    if args.guard_repair_registration:
        from rua_dualmode.libero.recovery.code_guard_teacher import FAMILY
        path = args.guard_repair_registration.resolve(strict=True)
        if path != args.enrollment.resolve(strict=True):
            raise ValueError("Guard repair requires the identical pre-registered enrollment")
        guard = {"file":str(path), "sha256":file_sha256(path)}
        source_model = FAMILY
    if args.skill_library:
        path = args.skill_library.resolve(strict=True)
        lib = FrozenSkillLibrary.load(path)
        if (not lib.names or any(json.loads((Path(a)/"result.json").read_text())["split"] != "train"
                                for a in json.loads(path.read_text())["arms"])):
            raise ValueError("Wrapper training requires a train-only frozen library")
        config = {"library":str(path), "rule":contract(lib)}
    queue = study / "queues" / args.name
    spool = queue / "public"
    output = study / "teacher" / args.name
    rows, forks = [], set()
    for row in json.loads(args.enrollment.read_text()):
        fork = Path(row["fork"]).resolve(strict=True)
        if not fork.is_relative_to(shared/"capture") or fork in forks:
            raise ValueError("Expected unique shared capture snapshots")
        meta = json.loads((fork/"fork.json").read_text())
        spec = meta["context"]["spec"]
        split = split_for(spec["suite"], spec["original_task"])
        if (meta["context"]["split"] != split or split not in (("train",) if config else ("train","dev"))
                or fingerprint(meta) != (fork/"fork.sha256").read_text()):
            raise ValueError("Invalid or sealed fork")
        rows.append(dict(name=f"{spec['suite']}-{spec['instance_id']}-{meta['step']}", fork=str(fork),
                         args=["--arms","TA","--teacher-room",str(spool),"--perception-mode","physical_fusion",
                               "--option-steps","128","--program-calls","16","--suffix-steps","16"]))
        forks.add(fork)
    if not rows or output.exists():
        raise ValueError("Expected a new output and at least one registered fork")
    spool.mkdir(exist_ok=False, parents=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    cases = queue / "cases.json"
    write_json(cases, rows)
    job = queue / "teacher.job"
    active = job.with_suffix(".active")
    write_json(active, dict(identity=identity, lease=lease, skill_teacher=config,
                            guard_repair=guard, source_model=config["rule"]["version"] if config else source_model,
                            enrollment_sha256=file_sha256(args.enrollment), cases_sha256=file_sha256(cases)))
    command = [sys.executable,"-m","evaluation.lite_batch","--permit",str(args.permit),"--rpc-url",ready["url"],
               "--out",str(output),"--cases",str(cases),"--workers",str(args.workers)]

    def interrupt(signum, _frame):
        raise InterruptedError(signum)

    signal.signal(signal.SIGTERM, interrupt)
    with ThreadPoolExecutor(1) as pool, (queue/"batch.log").open("x") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            bridge = pool.submit(serve_job, spool, output, args.permit, job, config, source_model, guard)
            while proc.poll() is None:
                if bridge.done():
                    bridge.result()
                    raise RuntimeError("Teacher mailbox stopped while simulator was active")
                for scope in ("fork","policy","perception"):
                    require_permit(args.permit, scope)
                lease_owner()
                time.sleep(2)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            active.rename(job.with_suffix(".done" if proc.returncode == 0 else ".failed"))
        bridge.result()
        if proc.returncode:
            raise RuntimeError(f"Simulator returned {proc.returncode}")


if __name__ == "__main__":
    main()
