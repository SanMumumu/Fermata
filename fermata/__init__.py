"""Fermata: One-Model Dual-Mode Visuomotor Control and Agentic Recovery.

One released VLA backbone, two modes: native ``ACT`` action chunks (adapters disabled, bit-identical
to the release) and an ``AGENT`` mode (same backbone + Code-LoRA) that drives a zero-privilege 3D tool
harness, governed by a calibrated, provably monotone endogenous router. One codebase, multiple
benchmarks (RoboTwin 2.0, RoboDojo, LIBERO / LIBERO-Pro / LIBERO-Plus), zero per-benchmark tuning.

Sub-packages
------------
core       benchmark-agnostic tools, LiteHarness memory, monitor, monotone router and trainers
backbones  zero-drift StarVLA-QwenOFT / StarVLA-QwenPI / Wall-OSS-Qwen3.5-MoT adapters
adapters   thin public-API bridges (RoboTwin, RoboDojo, LIBERO)
harness    zero-privilege 3D tool harness
             (root)    open-vocabulary ground, grasp_3d / nudge_3d, IK fallback, loop guards, hand-off reset
             ext       place_3d + grammar-constrained decoding
             lite      LiteHarness state/feedback/receipt prompt, zoom crops, press_3d, idle-arm guard
             robotwin  RGB-only metric depth, first-round 3D scene table, 4-hook closed-loop guards and
                       home hand-off, 2D-DP monotone endogenous router (Aloha-AgileX / ARX-X5)
             robodojo  Dual ARX-X5 harness, Wall-OSS dual-entry server, blake2b rolling noise
monitor    proprioception-only failure monitors
router     State Forking Router (pre-dispatch Agent-vs-ACT advantage) and RL trigger training
server     single-backbone dual-mode policy (adapter-gated ACT, Code-LoRA Agent), RPC worker
training   Code-LoRA SFT / RFT trainers and dataset contracts
sim        simulator runtime glue (RoboTwin 2.0)
libero     LIBERO-Plus reference stack (agent harness, fork / evaluation services)
audit      pure-CPU static AST compliance auditor
scheduler  GPU isolation guard and read-only vault watcher
"""

from __future__ import annotations

from pathlib import Path

__version__ = "1.0.0"

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_ROOT = PACKAGE_ROOT / "configs"
DEFAULT_HYPERPARAMS_PATH = CONFIGS_ROOT / "default_hyperparams.yaml"
EMBODIMENTS_DIR = CONFIGS_ROOT / "embodiments"

__all__ = [
    "__version__",
    "PACKAGE_ROOT",
    "CONFIGS_ROOT",
    "DEFAULT_HYPERPARAMS_PATH",
    "EMBODIMENTS_DIR",
]
