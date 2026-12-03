"""Environment-variable path resolution for `rua_unified`.

Zero host-specific paths are hardcoded anywhere in `rua_unified`. All directories resolve dynamically from:
  - `RUA_ROOT`       (default: repository root)
  - `CHECKPOINT_DIR` (default: `$RUA_ROOT/checkpoints`)
  - `DATA_DIR`       (default: `$RUA_ROOT/data`)
  - `RUN_DIR`        (default: `$RUA_ROOT/runs`)
  - `RUA_VAULT_DIR`  (default: `$DATA_DIR/vault`)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def rua_root() -> Path:
    return Path(os.environ.get("RUA_ROOT", str(REPO_ROOT))).expanduser()


def checkpoint_dir() -> Path:
    return Path(os.environ.get("CHECKPOINT_DIR", str(rua_root() / "checkpoints"))).expanduser()


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", str(rua_root() / "data"))).expanduser()


def run_dir() -> Path:
    return Path(os.environ.get("RUN_DIR", str(rua_root() / "runs"))).expanduser()


def vault_dir() -> Path:
    return Path(os.environ.get("RUA_VAULT_DIR", str(data_dir() / "vault"))).expanduser()


def expand_env_path(value: str | os.PathLike[str]) -> Path:
    """Expand `${RUA_ROOT}`, `${CHECKPOINT_DIR}`, `${DATA_DIR}`, `${RUN_DIR}`, `${RUA_VAULT_DIR}`, and `~`."""
    mapping = {
        "RUA_ROOT": str(rua_root()),
        "CHECKPOINT_DIR": str(checkpoint_dir()),
        "DATA_DIR": str(data_dir()),
        "RUN_DIR": str(run_dir()),
        "RUA_VAULT_DIR": str(vault_dir()),
    }
    text = str(value)
    for key, val in mapping.items():
        text = text.replace("${" + key + "}", val)
        text = text.replace("$" + key, val)
    return Path(os.path.expandvars(text)).expanduser()
