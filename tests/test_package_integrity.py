"""Every module must at least parse, and the light-weight core must import without simulators."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_all_python_files_parse() -> None:
    files = [p for p in REPO.rglob("*.py") if ".git" not in p.parts]
    for p in files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    assert len(files) > 100


@pytest.mark.parametrize("module", [
    "rua_unified",
    "rua_unified.paths",
    "rua_unified.embodiment",
    "rua_unified.runtime",
    "rua_unified.core.tools",
    "rua_unified.core.memory",
    "rua_unified.core.monitor",
    "rua_unified.core.router",
    "rua_unified.audit.static_compliance",
    "rua_dualmode",
    "rua_dualmode.paths",
    "rua_dualmode.monitor.kinematic",
    "rua_dualmode.server.native_forward",
    "benchmarks.common.cli",
    "benchmarks.common.counterfactual",
    "benchmarks.common.closed_loop",
])
def test_light_imports(module: str) -> None:
    importlib.import_module(module)


def test_paths_respect_environment(monkeypatch, tmp_path) -> None:
    import importlib as il

    monkeypatch.setenv("RUA_ROOT", str(tmp_path))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    import rua_dualmode.paths as paths
    import rua_unified.paths as upaths

    paths = il.reload(paths)
    assert paths.RUA_ROOT == tmp_path and paths.CHECKPOINT_DIR == tmp_path / "ckpt"
    assert paths.DATA_DIR == tmp_path / "data"
    assert paths.resolve("${CHECKPOINT_DIR}/x") == tmp_path / "ckpt/x"
    assert upaths.rua_root() == tmp_path and upaths.checkpoint_dir() == tmp_path / "ckpt"
    assert upaths.data_dir() == tmp_path / "data"
    assert upaths.expand_env_path("${CHECKPOINT_DIR}/x") == tmp_path / "ckpt/x"
