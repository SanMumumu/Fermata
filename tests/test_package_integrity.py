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
    "fermata",
    "fermata.paths",
    "fermata.embodiment",
    "fermata.runtime",
    "fermata.core.tools",
    "fermata.core.memory",
    "fermata.core.monitor",
    "fermata.core.router",
    "fermata.audit.static_compliance",
    "fermata.monitor.kinematic",
    "fermata.harness.robotwin.router",
    "fermata.harness.robotwin.router_calibrated",
    "fermata.harness.robodojo.router",
    "fermata.harness.robodojo.compute_sandbox",
    "fermata.server.native_forward",
    "benchmarks.common.cli",
    "benchmarks.common.counterfactual",
    "benchmarks.common.closed_loop",
])
def test_light_imports(module: str) -> None:
    importlib.import_module(module)


def test_paths_respect_environment(monkeypatch, tmp_path) -> None:
    import importlib as il

    monkeypatch.setenv("FERMATA_ROOT", str(tmp_path))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    import fermata.paths as paths

    paths = il.reload(paths)
    upaths = paths
    assert paths.FERMATA_ROOT == tmp_path and paths.CHECKPOINT_DIR == tmp_path / "ckpt"
    assert paths.DATA_DIR == tmp_path / "data"
    assert paths.resolve("${CHECKPOINT_DIR}/x") == tmp_path / "ckpt/x"
    assert upaths.fermata_root() == tmp_path and upaths.checkpoint_dir() == tmp_path / "ckpt"
    assert upaths.data_dir() == tmp_path / "data"
    assert upaths.expand_env_path("${CHECKPOINT_DIR}/x") == tmp_path / "ckpt/x"


def test_legacy_root_variable_is_honoured(monkeypatch, tmp_path) -> None:
    import importlib as il

    monkeypatch.delenv("FERMATA_ROOT", raising=False)
    monkeypatch.setenv("RUA_ROOT", str(tmp_path))
    import fermata.paths as paths

    paths = il.reload(paths)
    assert paths.fermata_root() == tmp_path and paths.FERMATA_ROOT == tmp_path
    monkeypatch.setenv("FERMATA_ROOT", str(tmp_path / "new"))
    assert paths.fermata_root() == tmp_path / "new"
