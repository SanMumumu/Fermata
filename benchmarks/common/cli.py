"""Shared command line and multi-GPU sharding for every benchmark entry point.

Usage pattern (identical for RoboTwin / LIBERO-Pro / LIBERO-Plus)::

    python -m benchmarks.<sim>.run_counterfactual --num-gpus 4 \\
        --checkpoint $CHECKPOINT_DIR/<release>/checkpoints/<step>.pt \\
        --adapter $CHECKPOINT_DIR/code_lora/adapter --init-states 0:50 --output runs/<name>

With ``--num-gpus N > 1`` the launcher spawns N workers (``CUDA_VISIBLE_DEVICES`` pinned,
``--shard i/N``), each appends JSON lines to ``<output>/shard_<i>.jsonl``; the parent then
merges them into ``<output>/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable


def parse_range(text: str) -> list[int]:
    """``"0:50"`` -> 0..49, ``"3,7,9"`` -> [3,7,9], ``"5"`` -> [5]."""
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if ":" in part:
            a, b = part.split(":", 1)
            out.extend(range(int(a), int(b)))
        elif part:
            out.append(int(part))
    return out


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("compute")
    g.add_argument("--num-gpus", type=int, default=1, help="Number of GPU workers (one process each)")
    g.add_argument("--gpu-ids", default=None, help="Comma separated physical GPU ids (default: 0..num_gpus-1)")
    g.add_argument("--shard", default=None, help=argparse.SUPPRESS)
    m = p.add_argument_group("model")
    m.add_argument("--checkpoint", type=Path, default=os.environ.get("FERMATA_CHECKPOINT"),
                   help="Base VLA checkpoint (ACT mode). Defaults to $FERMATA_CHECKPOINT")
    m.add_argument("--adapter", type=Path, default=os.environ.get("FERMATA_ADAPTER"),
                   help="Code-LoRA adapter directory (Agent mode). Defaults to $FERMATA_ADAPTER")
    m.add_argument("--router", type=Path, default=None, help="State Forking Router head (JSON)")
    m.add_argument("--policy", default=None, help="Override policy factory 'module:callable'")
    e = p.add_argument_group("episodes")
    e.add_argument("--tasks", nargs="*", default=None, help="Task names (default: all tasks of the suite)")
    e.add_argument("--init-states", default="0:50", help="Initial-state range, e.g. 0:50 or 1,4,9")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--agent-budget", type=int, default=400, help="Max control steps per Agent intervention")
    e.add_argument("--agent-rounds", type=int, default=4, help="Max Agent decisions per intervention")
    e.add_argument("--reset-mode", default="table_repaired",
                   choices=("table_repaired", "pregrasp_aligned", "in_hand_lifted"))
    e.add_argument("--monitor-earliest-step", type=int, default=50)
    e.add_argument("--output", type=Path, required=True, help="Output directory (git-ignored)")
    return p


def monitor_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {"earliest_step": args.monitor_earliest_step}


def maybe_launch_shards(args: argparse.Namespace) -> bool:
    """In the parent with --num-gpus > 1: spawn workers, wait, return True. Workers return False."""
    if args.shard is not None or args.num_gpus <= 1:
        return False
    gpus = args.gpu_ids.split(",") if args.gpu_ids else [str(i) for i in range(args.num_gpus)]
    if len(gpus) < args.num_gpus:
        raise SystemExit("--gpu-ids lists fewer GPUs than --num-gpus")
    args.output.mkdir(parents=True, exist_ok=True)
    procs = []
    argv = [a for a in sys.argv[1:]]
    for i in range(args.num_gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i])
        cmd = [sys.executable, "-m", _entry_module(), *argv, "--shard", f"{i}/{args.num_gpus}"]
        log = (args.output / f"shard_{i}.log").open("w")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for proc, log in procs:
        codes.append(proc.wait())
        log.close()
    if any(codes):
        raise SystemExit(f"Shard failures: {codes} (see {args.output}/shard_*.log)")
    return True


def _entry_module() -> str:
    main = sys.modules["__main__"]
    spec = getattr(main, "__spec__", None)
    if spec is None or not spec.name:
        raise SystemExit("Run benchmark entry points with `python -m benchmarks.<sim>.<script>`")
    return spec.name


def my_cases(args: argparse.Namespace, cases: list[tuple[str, int]]) -> tuple[list[tuple[str, int]], Path]:
    if args.shard is None:
        return cases, args.output / "shard_0.jsonl"
    i, n = (int(x) for x in args.shard.split("/"))
    return cases[i::n], args.output / f"shard_{i}.jsonl"


def done_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    return {(r["task"], r["init_state"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def merge(args: argparse.Namespace, summarize: Callable[[list[dict[str, Any]]], dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for f in sorted(args.output.glob("shard_*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary
