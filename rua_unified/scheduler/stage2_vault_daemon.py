"""Pure-CPU Read-Only Stage 2 Vault Standby Watcher & Zero-Tuning Dataset Stager.

Strictly adheres to multi-process cluster isolation:
  - Read-only on `$RUA_VAULT_DIR` (default `$DATA_DIR/vault`) and frozen manifests.
  - Writes ONLY under `$RUN_DIR/rua_unified_stage2`.
  - Runs strictly on pure CPU (`CUDA_VISIBLE_DEVICES=""`) during polling/staging.
  - Never touches peer GPUs or launches GPU work while another evaluation sweep is active.
  - Prepares blind unseen RoboTwin `test_v2_10k.json` slice `seeds 10..19` (1,000 cases, 0 overlap with 0..9).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from rua_unified import PACKAGE_ROOT
from rua_unified.core.data_renderer import (
    ReadOnlyVaultIngestor,
    ZeroLeakageBlacklist,
    load_robodojo_zero_leakage_blacklist,
    load_robotwin_zero_leakage_blacklist,
    select_unseen_robotwin_test_slice,
)
from rua_unified.embodiment import load_embodiment_config
from rua_unified.paths import run_dir, vault_dir
from rua_unified.scheduler.gpu_isolation_guard import GPUIsolationGuard


def default_vault_queues(root: Path | None = None) -> dict[str, dict[str, Any]]:
    vroot = root if root is not None else vault_dir()
    return {
        "robodojo_plan_ab_shared": {
            "branches_dir": vroot / "robodojo_plan_ab_shared" / "branches",
            "embodiment": "arx_robodojo",
            "min_positive_branches": 20,
        },
        "robotwin_v24_95push": {
            "branches_dir": vroot / "robotwin_v24_95push" / "branches",
            "embodiment": "aloha_robotwin",
            "min_positive_branches": 20,
        },
        "libero_partner_pack": {
            "branches_dir": vroot / "libero_partner_pack" / "branches",
            "embodiment": "franka_libero",
            "min_positive_branches": 20,
        },
    }


VAULT_QUEUES: dict[str, dict[str, Any]] = default_vault_queues()


def _blacklist_for_queue(queue_name: str) -> ZeroLeakageBlacklist:
    if queue_name == "robotwin_v24_95push":
        return load_robotwin_zero_leakage_blacklist()
    if queue_name == "robodojo_plan_ab_shared":
        return load_robodojo_zero_leakage_blacklist()
    # LIBERO-Pro/Plus strictly reserves init_states 0..10 for held-out eval; training uses >= 11
    return ZeroLeakageBlacklist(min_init_state=11)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Stage2VaultWatcher:
    """Read-only watcher over `astra_vault/` queues + GPU isolation status + unseen slice validator."""

    def __init__(
        self,
        *,
        status_path: Path | None = None,
        staged_root: Path | None = None,
        queues: dict[str, dict[str, Any]] | None = None,
        guard: GPUIsolationGuard | None = None,
    ) -> None:
        base_out = run_dir() / "rua_unified_stage2"
        self.status_path = Path(status_path) if status_path is not None else (base_out / "stage2_status.json")
        self.staged_root = Path(staged_root) if staged_root is not None else (base_out / "stage2_artifacts")
        self.queues = queues if queues is not None else default_vault_queues()
        self.guard = guard or GPUIsolationGuard(max_gpus=2, min_idle_gpus=2, idle_mem_mib=1000)

    def scan_queue_readonly(self, queue_name: str, qcfg: dict[str, Any]) -> dict[str, Any]:
        bdir = Path(qcfg["branches_dir"])
        if not bdir.is_dir():
            return {
                "exists": False,
                "branches_total": 0,
                "completed": 0,
                "positive_success": 0,
                "min_threshold": int(qcfg["min_positive_branches"]),
                "ready_for_stage2": False,
            }
        total = 0
        completed = 0
        pos = 0
        for child in sorted(bdir.iterdir()):
            if not child.is_dir():
                continue
            total += 1
            res_p = child / "result.json"
            if not res_p.is_file():
                continue
            try:
                res = json.loads(res_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            completed += 1
            if bool(res.get("official_success") or res.get("pure_success") or res.get("verified_ok")):
                pos += 1
        thr = int(qcfg["min_positive_branches"])
        return {
            "exists": True,
            "branches_total": total,
            "completed": completed,
            "positive_success": pos,
            "min_threshold": thr,
            "ready_for_stage2": pos >= thr,
        }

    def stage_ready_queue_readonly(self, queue_name: str, qcfg: dict[str, Any]) -> dict[str, Any]:
        """Render read-only canonical unified JSONL dataset into `rua_unified/stage2_artifacts/<queue>/`."""
        emb = load_embodiment_config(qcfg["embodiment"])
        bl = _blacklist_for_queue(queue_name)
        ingestor = ReadOnlyVaultIngestor(emb, blacklist=bl)
        samples, stats = ingestor.ingest_vault_branches_dir(Path(qcfg["branches_dir"]))
        out_dir = self.staged_root / queue_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = out_dir / "canonical_unified_sft.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        meta = {"staged_jsonl": str(out_jsonl), **stats}
        _atomic_write_json(out_dir / "ingest_manifest.json", meta)
        return meta

    def check_once(self, *, stage_if_ready: bool = False) -> dict[str, Any]:
        gpu_dec = self.guard.check_live()
        queue_stats: dict[str, Any] = {}
        staged_queues: dict[str, Any] = {}
        for qname, qcfg in self.queues.items():
            qs = self.scan_queue_readonly(qname, qcfg)
            queue_stats[qname] = qs
            if stage_if_ready and qs["ready_for_stage2"]:
                staged_queues[qname] = self.stage_ready_queue_readonly(qname, qcfg)

        try:
            _, unseen_audit = select_unseen_robotwin_test_slice(seed_rank_start=10, seed_rank_end=20)
        except Exception as exc:
            unseen_audit = {"error": str(exc)}

        any_queue_ready = any(q["ready_for_stage2"] for q in queue_stats.values())
        if not gpu_dec.can_use_gpu:
            overall_state = f"STANDBY_PURE_CPU ({gpu_dec.status})"
        elif not any_queue_ready:
            overall_state = "STANDBY_WAITING_FOR_VAULT_TRAJECTORIES"
        else:
            overall_state = "READY_TO_DISPATCH_STAGE2_ON_2_IDLE_GPUS"

        snapshot = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pid": os.getpid(),
            "cuda_visible_devices_env": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "overall_state": overall_state,
            "gpu_isolation": gpu_dec.to_dict(),
            "vault_queues": queue_stats,
            "staged_queues": staged_queues,
            "blind_unseen_robotwin_slice_10_19": unseen_audit,
        }
        _atomic_write_json(self.status_path, snapshot)
        return snapshot

    def watch_loop(self, *, poll_seconds: int = 180, stage_if_ready: bool = True) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        while True:
            snap = self.check_once(stage_if_ready=stage_if_ready)
            print(
                f"[{snap['timestamp_utc']}] state={snap['overall_state']} "
                f"gpu_ok={snap['gpu_isolation']['can_use_gpu']} "
                f"queues=" + ",".join(f"{k}:{v['positive_success']}/{v['min_threshold']}" for k, v in snap["vault_queues"].items()),
                flush=True,
            )
            time.sleep(max(15, int(poll_seconds)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Window A Pure-CPU Read-Only Stage 2 Vault Standby Watcher")
    parser.add_argument("--check-once", action="store_true", help="Run a single read-only check and exit 0.")
    parser.add_argument("--watch", action="store_true", help="Run continuously in pure-CPU standby mode.")
    parser.add_argument("--poll-seconds", type=int, default=180, help="Polling interval in seconds for --watch.")
    parser.add_argument("--stage-if-ready", action="store_true", help="Auto-stage read-only canonical JSONL once queue threshold is met.")
    args = parser.parse_args()

    # Always force pure CPU inside the watcher itself
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    watcher = Stage2VaultWatcher()
    if args.watch:
        watcher.watch_loop(poll_seconds=args.poll_seconds, stage_if_ready=args.stage_if_ready)
        return 0

    snap = watcher.check_once(stage_if_ready=args.stage_if_ready)
    print(json.dumps(snap, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
