"""Central environment-variable path resolution for Fermata.

No host-specific path is hard-coded anywhere in the package. Every directory resolves from:

``FERMATA_ROOT``        Project root holding ``configs/`` and run outputs (default: repository root).
                        The legacy ``RUA_ROOT`` variable is still honoured as a fallback.
``CHECKPOINT_DIR``      Model releases, e.g. ``Qwen3-VL-4B-Instruct/``, ``Qwen3-VL-OFT-RoboTwin2-All/``,
                        ``sam3/sam3.pt`` and ``depth_anything_v2_small/`` (default: ``$FERMATA_ROOT/checkpoints``).
``DATA_DIR``            Datasets, protocol manifests and generated rollouts (default: ``$FERMATA_ROOT/data``).
``RUN_DIR``             Experiment outputs (default: ``$FERMATA_ROOT/runs``).
``FERMATA_VAULT_DIR``   Read-only trajectory vault (default: ``$DATA_DIR/vault``).
``ROBOTWIN_ROOT``       RoboTwin 2.0 checkout (default: ``$FERMATA_ROOT/third_party/RoboTwin``).
``ROBODOJO_ROOT``       RoboDojo checkout (default: ``$FERMATA_ROOT/third_party/RoboDojo``).
``STARVLA_ROOT``        starVLA checkout (default: ``$FERMATA_ROOT/third_party/starVLA``).

Every ``FERMATA_*`` variable also accepts its legacy ``RUA_*`` spelling for backward compatibility.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_REPO = REPO_ROOT


def env(name: str, default: str | None = None) -> str | None:
    """Read ``FERMATA_<name>``, falling back to the legacy ``RUA_<name>`` spelling, then ``default``."""
    for key in (f"FERMATA_{name}", f"RUA_{name}"):
        val = os.environ.get(key)
        if val:
            return val
    return default


def _path(value: str | None) -> Path:
    return Path(str(value)).expanduser()


# --------------------------------------------------------------------------------------------
# Functional API (re-evaluated on every call; preferred by the unified core)
# --------------------------------------------------------------------------------------------
def fermata_root() -> Path:
    return _path(env("ROOT", str(REPO_ROOT)))


def checkpoint_dir() -> Path:
    return _path(os.environ.get("CHECKPOINT_DIR", str(fermata_root() / "checkpoints")))


def data_dir() -> Path:
    return _path(os.environ.get("DATA_DIR", str(fermata_root() / "data")))


def run_dir() -> Path:
    return _path(os.environ.get("RUN_DIR", str(fermata_root() / "runs")))


def vault_dir() -> Path:
    return _path(env("VAULT_DIR", str(data_dir() / "vault")))


def robotwin_root() -> Path:
    return _path(os.environ.get("ROBOTWIN_ROOT", str(fermata_root() / "third_party/RoboTwin")))


def robodojo_root() -> Path:
    return _path(os.environ.get("ROBODOJO_ROOT", str(fermata_root() / "third_party/RoboDojo")))


def sam3_checkpoint() -> Path:
    return _path(os.environ.get("SAM3_CHECKPOINT", str(checkpoint_dir() / "sam3/sam3.pt")))


def depth_anything_traced() -> Path:
    return _path(
        os.environ.get(
            "DEPTH_ANYTHING_TRACED",
            str(checkpoint_dir() / "depth_anything_v2_small/depth_anything_v2_small_traced.pt"),
        )
    )


def expand_env_path(value: str | os.PathLike[str]) -> Path:
    """Expand ``${FERMATA_ROOT}``, ``${CHECKPOINT_DIR}``, ``${DATA_DIR}``, ``${RUN_DIR}``,
    ``${FERMATA_VAULT_DIR}`` (and their legacy ``RUA_*`` spellings) plus ``~``."""
    mapping = {
        "FERMATA_ROOT": str(fermata_root()),
        "RUA_ROOT": str(fermata_root()),
        "CHECKPOINT_DIR": str(checkpoint_dir()),
        "DATA_DIR": str(data_dir()),
        "RUN_DIR": str(run_dir()),
        "FERMATA_VAULT_DIR": str(vault_dir()),
        "RUA_VAULT_DIR": str(vault_dir()),
    }
    text = str(value)
    for key, val in mapping.items():
        text = text.replace("${" + key + "}", val)
        text = text.replace("$" + key, val)
    return Path(os.path.expandvars(text)).expanduser()


# --------------------------------------------------------------------------------------------
# Constant API (resolved once at import; used by the reference dual-mode / LIBERO stack)
# --------------------------------------------------------------------------------------------
FERMATA_ROOT = fermata_root()
CHECKPOINT_DIR = checkpoint_dir()
DATA_DIR = data_dir()
RUN_DIR = run_dir()
CONFIG_DIR = _path(env("CONFIG_DIR", str(FERMATA_ROOT / "configs")))

# Interpreter that hosts the StarVLA policy (may differ from the simulator interpreter).
POLICY_PYTHON = env("POLICY_PYTHON", sys.executable)
ROBOTWIN_ROOT = robotwin_root()
ROBODOJO_ROOT = robodojo_root()
STARVLA_ROOT = _path(os.environ.get("STARVLA_ROOT", str(FERMATA_ROOT / "third_party/starVLA")))
SAM3_CHECKPOINT = sam3_checkpoint()
# CaPtain / LIBERO harness checkout (only needed for the LIBERO-Plus reference stack).
CAPTAIN_ROOT = _path(os.environ.get("CAPTAIN_ROOT", str(FERMATA_ROOT / "third_party/CaPtain")))
# vla-evaluation-harness ``src`` directory (LIBERO-Plus RPC transport).
VLA_EVAL_ROOT = _path(os.environ.get("VLA_EVAL_ROOT", str(FERMATA_ROOT / "third_party/vla-evaluation-harness/src")))
PACKAGE_DIR = Path(__file__).resolve().parent
LIBERO_PKG = PACKAGE_DIR / "libero"
# Name of the frozen lite-recovery study directory consumed by the Code-LoRA router.
LITE_RECOVERY_NAME = env("LITE_RECOVERY_NAME", "lite_recovery")


def resolve(value: str | os.PathLike) -> Path:
    """Expand ``${FERMATA_ROOT}``, ``${CHECKPOINT_DIR}``, ``${DATA_DIR}``, ``${RUN_DIR}``,
    ``${ROBOTWIN_ROOT}``, ``${STARVLA_ROOT}`` and ``~`` in config strings."""
    env_map = dict(os.environ)
    env_map.setdefault("FERMATA_ROOT", str(FERMATA_ROOT))
    env_map.setdefault("RUA_ROOT", str(FERMATA_ROOT))
    env_map.setdefault("CHECKPOINT_DIR", str(CHECKPOINT_DIR))
    env_map.setdefault("DATA_DIR", str(DATA_DIR))
    env_map.setdefault("RUN_DIR", str(RUN_DIR))
    env_map.setdefault("ROBOTWIN_ROOT", str(ROBOTWIN_ROOT))
    env_map.setdefault("ROBODOJO_ROOT", str(ROBODOJO_ROOT))
    env_map.setdefault("STARVLA_ROOT", str(STARVLA_ROOT))
    text = str(value)
    for k, v in env_map.items():
        text = text.replace("${" + k + "}", v)
    return Path(os.path.expanduser(text))
