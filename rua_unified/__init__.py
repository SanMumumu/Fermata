"""RUA Unified: One Codebase, Multi-Benchmark, Zero Benchmark-Specific Tuning."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_ROOT = PACKAGE_ROOT / "configs"
DEFAULT_HYPERPARAMS_PATH = CONFIGS_ROOT / "default_hyperparams.yaml"
EMBODIMENTS_DIR = CONFIGS_ROOT / "embodiments"

__all__ = [
    "PACKAGE_ROOT",
    "CONFIGS_ROOT",
    "DEFAULT_HYPERPARAMS_PATH",
    "EMBODIMENTS_DIR",
]
