"""Pure-CPU Unit Tests: Zero Privileged GT + Zero Task/Benchmark Hacks + Single Hyperparam Lock."""

from __future__ import annotations

from pathlib import Path

import pytest

from rua_unified.audit.static_compliance import (
    check_source_for_gt_leaks,
    check_source_for_task_hacks,
    run_full_static_compliance_audit,
)
from rua_unified.embodiment import load_embodiment_config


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
        "rua_unified/core/bad_hack.py",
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
