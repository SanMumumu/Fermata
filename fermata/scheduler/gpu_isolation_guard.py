"""Strict GPU Zero-Conflict & Window B Timing Protection Guard (Pure CPU — Never Imports Torch/CUDA).

Enforces all 3 cluster isolation invariants:
  (a) NEVER touch any GPU occupied by a peer user (e.g., `dhy`, `cfy`, `txc`).
  (b) SUSPEND all Window A GPU work whenever Window B runs ANY `eval` / `sweep` / latency-sensitive process
      to avoid polluting Window B's wall-clock `T_i` benchmark timings.
  (c) ONLY allocate at most 2 completely idle GPUs (`memory.used < 1000 MiB`, 0 compute apps) when
      Window B is idle or in pure teacher-API trajectory collection AND `>= 2` such idle GPUs exist.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import getpass
import subprocess
from typing import Any

LATENCY_SENSITIVE_WINDOW_B_TOKENS: tuple[str, ...] = (
    "step2_1_",
    "plan_a_sweep",
    "eval_plan_a",
    "eval_plan_b",
    "eval_libero",
    "eval_robotwin",
    "eval_dualmode",
    "eval_gate",
    "run_plan_a_round1_pipeline",
    "dual_mode_plan_a_server",
    "stage_f2",
    "test_1000",
    "test1000",
    "dev_400",
    "dev400",
    "benchmark_eval",
    "latency_bench",
    "pareto_eval",
    "_sweep.py",
    "sweep_eval",
)

VLLM_SERVER_TOKENS: tuple[str, ...] = (
    "vllm::worker",
    "vllm.entrypoints",
    "vllm serve",
)

API_COLLECTION_TOKENS: tuple[str, ...] = (
    "step2_2_vault_coordinator",
    "vault_coordinator",
    "collect_rollouts",
    "api_collector",
)


@dataclass(frozen=True)
class GPUIsolationDecision:
    can_use_gpu: bool
    status: str
    reason: str
    allocated_gpus: tuple[int, ...]
    cuda_visible_devices: str
    strictly_idle_gpus: tuple[int, ...]
    peer_occupied_gpus: dict[int, list[str]]
    window_b_eval_active: bool
    window_b_eval_processes: tuple[str, ...]
    window_b_api_collection_active: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["allocated_gpus"] = list(self.allocated_gpus)
        d["strictly_idle_gpus"] = list(self.strictly_idle_gpus)
        d["window_b_eval_processes"] = list(self.window_b_eval_processes)
        return d


def parse_nvidia_smi_gpus(stdout: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "memory_used_mib": int(float(parts[2])),
                "memory_total_mib": int(float(parts[3])),
                "utilization_gpu": int(float(parts[4])),
            }
        )
    return rows


def parse_nvidia_smi_apps(stdout: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[1])
            mem = int(float(parts[3])) if parts[3].replace(".", "", 1).isdigit() else 0
        except ValueError:
            continue
        rows.append(
            {
                "gpu_uuid": parts[0],
                "pid": pid,
                "process_name": parts[2],
                "used_memory_mib": mem,
            }
        )
    return rows


def parse_ps_output(stdout: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        rows.append({"user": parts[0], "pid": pid, "cmd": parts[2]})
    return rows


def evaluate_gpu_isolation(
    gpu_rows: list[dict[str, Any]],
    app_rows: list[dict[str, Any]],
    ps_rows: list[dict[str, Any]],
    *,
    current_user: str | None = None,
    max_gpus: int = 2,
    min_idle_gpus: int = 2,
    idle_mem_mib: int = 1000,
) -> GPUIsolationDecision:
    """Pure deterministic decision engine evaluating peer GPUs, sibling eval sweeps, and idle GPU slots."""
    owner_user = current_user or getpass.getuser()
    pid_to_user: dict[int, str] = {int(r["pid"]): str(r["user"]) for r in ps_rows}
    uuid_to_idx: dict[str, int] = {str(g["uuid"]): int(g["index"]) for g in gpu_rows}

    apps_by_gpu: dict[int, list[dict[str, Any]]] = {int(g["index"]): [] for g in gpu_rows}
    peer_gpus: dict[int, set[str]] = {}
    for app in app_rows:
        gidx = uuid_to_idx.get(str(app["gpu_uuid"]))
        if gidx is None:
            continue
        apps_by_gpu.setdefault(gidx, []).append(app)
        owner = pid_to_user.get(int(app["pid"]), "unknown_peer")
        if owner != owner_user:
            peer_gpus.setdefault(gidx, set()).add(owner)

    eval_procs: list[str] = []
    vllm_procs: list[str] = []
    api_collection_active = False
    for proc in ps_rows:
        if str(proc["user"]) != owner_user:
            continue
        cmd_raw = str(proc["cmd"])
        cmd_low = cmd_raw.lower()
        # Ignore our own standby watcher or static compliance / pytest commands
        if "fermata.scheduler" in cmd_low or "fermata/tests" in cmd_low or "pytest" in cmd_low:
            continue
        if any(tok in cmd_low for tok in API_COLLECTION_TOKENS):
            api_collection_active = True
        if any(tok in cmd_low for tok in LATENCY_SENSITIVE_WINDOW_B_TOKENS):
            eval_procs.append(f"pid={proc['pid']}:{cmd_raw[:120]}")
        elif any(tok in cmd_low for tok in VLLM_SERVER_TOKENS):
            vllm_procs.append(f"pid={proc['pid']}:{cmd_raw[:120]}")

    # If VLLM inference servers are running outside pure teacher-API collection, treat as eval/sweep workload
    if vllm_procs and (eval_procs or not api_collection_active):
        eval_procs.extend(vllm_procs)

    window_b_eval_active = len(eval_procs) > 0

    strictly_idle: list[int] = []
    for g in sorted(gpu_rows, key=lambda x: int(x["index"])):
        idx = int(g["index"])
        mem = int(g["memory_used_mib"])
        if idx in peer_gpus:
            continue
        if len(apps_by_gpu.get(idx, [])) > 0:
            continue
        if mem >= int(idle_mem_mib):
            continue
        strictly_idle.append(idx)

    peer_map_sorted = {k: sorted(v) for k, v in sorted(peer_gpus.items())}

    if window_b_eval_active:
        return GPUIsolationDecision(
            can_use_gpu=False,
            status="SUSPENDED_WINDOW_B_EVAL_ACTIVE",
            reason=f"Detected {len(eval_procs)} latency-sensitive Window B eval/sweep process(es); yielding 100% GPUs.",
            allocated_gpus=(),
            cuda_visible_devices="",
            strictly_idle_gpus=tuple(strictly_idle),
            peer_occupied_gpus=peer_map_sorted,
            window_b_eval_active=True,
            window_b_eval_processes=tuple(eval_procs[:8]),
            window_b_api_collection_active=api_collection_active,
        )

    if len(strictly_idle) < int(min_idle_gpus):
        return GPUIsolationDecision(
            can_use_gpu=False,
            status="SUSPENDED_INSUFFICIENT_IDLE_GPUS",
            reason=f"Only {len(strictly_idle)} strictly idle GPU(s) (< {min_idle_gpus} required, < {idle_mem_mib} MiB).",
            allocated_gpus=(),
            cuda_visible_devices="",
            strictly_idle_gpus=tuple(strictly_idle),
            peer_occupied_gpus=peer_map_sorted,
            window_b_eval_active=False,
            window_b_eval_processes=(),
            window_b_api_collection_active=api_collection_active,
        )

    alloc = tuple(strictly_idle[: int(max_gpus)])
    return GPUIsolationDecision(
        can_use_gpu=True,
        status="CLEARED_LIMITED_GPU",
        reason=f"Zero Window B eval/sweep active; allocated {len(alloc)} strictly idle GPU(s): {list(alloc)}.",
        allocated_gpus=alloc,
        cuda_visible_devices=",".join(str(i) for i in alloc),
        strictly_idle_gpus=tuple(strictly_idle),
        peer_occupied_gpus=peer_map_sorted,
        window_b_eval_active=False,
        window_b_eval_processes=(),
        window_b_api_collection_active=api_collection_active,
    )


class GPUIsolationGuard:
    """Live system probe wrapper around `evaluate_gpu_isolation`."""

    def __init__(
        self,
        *,
        current_user: str | None = None,
        max_gpus: int = 2,
        min_idle_gpus: int = 2,
        idle_mem_mib: int = 1000,
    ) -> None:
        self.current_user = current_user or getpass.getuser()
        self.max_gpus = int(max_gpus)
        self.min_idle_gpus = int(min_idle_gpus)
        self.idle_mem_mib = int(idle_mem_mib)

    @staticmethod
    def _run_cmd(cmd: list[str], timeout_s: float = 10.0) -> str:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return proc.stdout

    def check_live(self) -> GPUIsolationDecision:
        gpu_out = self._run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
        app_out = self._run_cmd(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ]
        )
        ps_out = self._run_cmd(["ps", "-eo", "user:20,pid,cmd", "--no-headers"])
        return evaluate_gpu_isolation(
            parse_nvidia_smi_gpus(gpu_out),
            parse_nvidia_smi_apps(app_out),
            parse_ps_output(ps_out),
            current_user=self.current_user,
            max_gpus=self.max_gpus,
            min_idle_gpus=self.min_idle_gpus,
            idle_mem_mib=self.idle_mem_mib,
        )
