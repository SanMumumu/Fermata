"""Central path resolution. Nothing machine-specific is hard-coded in this package.

Environment variables
---------------------
RUA_ROOT        Project root holding ``configs/`` and run outputs (default: repository root).
CHECKPOINT_DIR  Directory holding model releases, e.g. ``Qwen3-VL-4B-Instruct/``,
                ``Qwen3-VL-OFT-RoboTwin2-All/`` and ``sam3/sam3.pt`` (default: ``$RUA_ROOT/checkpoints``).
DATA_DIR        Directory holding datasets and generated rollouts (default: ``$RUA_ROOT/data``).
RUN_DIR         Directory for experiment outputs (default: ``$RUA_ROOT/runs``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

RUA_ROOT = Path(os.environ.get("RUA_ROOT", str(_REPO))).expanduser()
CHECKPOINT_DIR = Path(os.environ.get("CHECKPOINT_DIR", str(RUA_ROOT / "checkpoints"))).expanduser()
DATA_DIR = Path(os.environ.get("DATA_DIR", str(RUA_ROOT / "data"))).expanduser()
RUN_DIR = Path(os.environ.get("RUN_DIR", str(RUA_ROOT / "runs"))).expanduser()
CONFIG_DIR = Path(os.environ.get("RUA_CONFIG_DIR", str(RUA_ROOT / "configs"))).expanduser()

# Interpreter that hosts the StarVLA policy (may differ from the simulator interpreter).
POLICY_PYTHON = os.environ.get("RUA_POLICY_PYTHON", sys.executable)
# Root of a RoboTwin 2.0 checkout and of the upstream starVLA code.
ROBOTWIN_ROOT = Path(os.environ.get("ROBOTWIN_ROOT", str(RUA_ROOT / "third_party/RoboTwin"))).expanduser()
STARVLA_ROOT = Path(os.environ.get("STARVLA_ROOT", str(RUA_ROOT / "third_party/starVLA"))).expanduser()
SAM3_CHECKPOINT = Path(os.environ.get("SAM3_CHECKPOINT", str(CHECKPOINT_DIR / "sam3/sam3.pt"))).expanduser()


def resolve(value: str | os.PathLike) -> Path:
    """Expand ``${RUA_ROOT}``, ``${CHECKPOINT_DIR}``, ``${DATA_DIR}``, ``${RUN_DIR}`` and ``~`` in config strings."""
    env = dict(os.environ)
    env.setdefault("RUA_ROOT", str(RUA_ROOT))
    env.setdefault("CHECKPOINT_DIR", str(CHECKPOINT_DIR))
    env.setdefault("DATA_DIR", str(DATA_DIR))
    env.setdefault("RUN_DIR", str(RUN_DIR))
    env.setdefault("ROBOTWIN_ROOT", str(ROBOTWIN_ROOT))
    env.setdefault("STARVLA_ROOT", str(STARVLA_ROOT))
    text = str(value)
    for k, v in env.items():
        text = text.replace("${" + k + "}", v)
    return Path(os.path.expanduser(text))

# CaPtain / LIBERO harness checkout (only needed for the LIBERO-Plus reference stack).
CAPTAIN_ROOT = Path(os.environ.get("CAPTAIN_ROOT", str(RUA_ROOT / "third_party/CaPtain"))).expanduser()
# vla-evaluation-harness ``src`` directory (LIBERO-Plus RPC transport).
VLA_EVAL_ROOT = Path(os.environ.get("VLA_EVAL_ROOT", str(RUA_ROOT / "third_party/vla-evaluation-harness/src"))).expanduser()
PACKAGE_DIR = Path(__file__).resolve().parent
LIBERO_PKG = PACKAGE_DIR / "libero"
# Name of the frozen lite-recovery study directory consumed by the Code-LoRA router.
LITE_RECOVERY_NAME = os.environ.get("RUA_LITE_RECOVERY_NAME", "lite_recovery")
