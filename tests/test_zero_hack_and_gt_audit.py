"""Pure-CPU Unit Tests: Zero Privileged GT + Zero Task/Benchmark Hacks + Single Hyperparam Lock."""

from __future__ import annotations

from pathlib import Path

import pytest

from fermata.audit.static_compliance import (
    check_source_for_gt_leaks,
    check_source_for_task_hacks,
    run_full_static_compliance_audit,
)
from fermata.embodiment import load_embodiment_config


def test_full_repository_passes_static_compliance_audit() -> None:
    probe_tasks = {
        "synthetic_probe_alpha",
        "synthetic_probe_beta",
        "synthetic_probe_gamma",
        "synthetic_probe_delta",
    }
    report = run_full_static_compliance_audit(extra_forbidden_tasks=probe_tasks)
    assert report["gt_violations_count"] == 0, f"GT violations: {report['gt_violations']}"
    assert report["task_hack_violations_count"] == 0, f"Task hack violations: {report['task_hack_violations']}"
    assert report["hyperparam_and_embodiment_errors"] == [], f"Errors: {report['hyperparam_and_embodiment_errors']}"
    assert report["passed"] is True
    assert report["files_scanned"] >= 15
    assert report["core_files_scanned"] >= 9
    assert report["task_catalog_total"] >= len(probe_tasks)
    assert set(report["loaded_embodiments"]) == {
        "aloha_robotwin",
        "arx_robodojo",
        "franka_libero",
    }
    assert set(report["covered_benchmarks"]) == {
        "robotwin_2_0",
        "robodojo_plan_a",
        "robodojo_plan_b",
        "libero_pro",
        "libero_plus",
    }


def test_ast_auditor_catches_synthetic_privileged_gt_leaks() -> None:
    bad_code = """
def cheat(env, sim):
    if env.check_success():
        return sim.data.body_xpos[1]
    return env.get_actor_pose("mug")
"""
    violations = check_source_for_gt_leaks(bad_code, "synthetic_cheat.py")
    syms = {v["symbol"] for v in violations}
    assert {"check_success", "body_xpos", "get_actor_pose"}.issubset(syms)


def test_ast_auditor_catches_synthetic_task_and_benchmark_hacks() -> None:
    bad_core = """
import sapien
def route(benchmark_name, task_name):
    if benchmark_name == "robodojo":
        return 1
    if task_name == "synthetic_alarm_task":
        return 2
    hint = "special tip for synthetic_mug_task"
    return hint
"""
    violations = check_source_for_task_hacks(
        bad_core,
        "fermata/core/bad_hack.py",
        forbidden_task_names={"synthetic_alarm_task", "synthetic_mug_task"},
        is_core_file=True,
    )
    vtypes = {v["type"] for v in violations}
    assert "core_simulator_import" in vtypes
    assert "core_benchmark_or_task_branch" in vtypes
    assert "hardcoded_task_literal" in vtypes
    assert "embedded_task_name_hint" in vtypes


def test_embodiment_loader_rejects_algorithm_tuning_keys(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_embodiment.yaml"
    bad_yaml.write_text(
        """
embodiment_id: bad_robot
beta_kl: 0.05
task_weights:
  some_task: 3.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Forbidden algorithm/task tuning keys"):
        load_embodiment_config(bad_yaml)


def test_core_path_matching_is_separator_independent() -> None:
    from fermata.audit.static_compliance import is_core_path, is_offline_reference_path

    assert is_core_path("fermata/core/router.py")
    assert is_core_path("fermata\\core\\router.py")  # Windows separators
    assert is_core_path(Path("fermata") / "core" / "monitor.py")
    assert not is_core_path("fermata\\harness\\robotwin\\router.py")
    assert not is_core_path("fermata/corex/router.py")
    assert is_offline_reference_path("fermata\\sim\\robotwin\\collect.py")
    assert not is_offline_reference_path("fermata\\harness\\robodojo\\router.py")


def test_module_entry_point_has_no_runpy_warning() -> None:
    import os
    import subprocess
    import sys

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "fermata.audit.static_compliance", "--no-write"],
        capture_output=True, text=True, env=env, cwd=str(Path(__file__).resolve().parents[1]), timeout=300,
    )
    assert "RuntimeWarning" not in proc.stderr, proc.stderr[-2000:]
    assert proc.returncode == 0, proc.stderr[-2000:]
