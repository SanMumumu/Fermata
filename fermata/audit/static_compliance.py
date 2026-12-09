"""Static AST Compliance Auditor: Zero Privileged GT + Zero Task/Benchmark Hacks + Single Hyperparam Lock.

Runs 100% on pure CPU (`CUDA_VISIBLE_DEVICES=""`) without importing any simulator or GPU runtime.
Dynamically loads benchmark task catalogs from read-only protocol manifests so zero task names
are hardcoded anywhere inside `fermata/`.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

import yaml

from fermata import CONFIGS_ROOT, DEFAULT_HYPERPARAMS_PATH, EMBODIMENTS_DIR, PACKAGE_ROOT
from fermata.embodiment import load_embodiment_config, load_shared_hyperparams
from fermata.paths import data_dir, vault_dir

# Forbidden privileged simulator GT attributes/functions (Gate 0 strict public-API boundary)
FORBIDDEN_GT_SYMBOLS: frozenset[str] = frozenset(
    {
        "check_success",
        "check_early_stop",
        "get_all_actors",
        "get_all_articulations",
        "get_actor_pose",
        "get_object_pose",
        "get_goal_pose",
        "get_target_pose",
        "gt_pose",
        "oracle_pose",
        "body_xpos",
        "body_xmat",
        "obj_dict",
        "get_sim_state_gt",
        "task_env_gt",
        "privileged_state",
    }
)

# Simulator imports strictly forbidden inside benchmark-agnostic `fermata/core/`
FORBIDDEN_CORE_IMPORTS: frozenset[str] = frozenset(
    {
        "sapien",
        "isaacgym",
        "mujoco",
        "mujoco_py",
        "robosuite",
        "libero",
        "envs",
    }
)

# Variable name stems forbidden in `ast.Compare` branches inside `fermata/core/`
FORBIDDEN_CORE_BRANCH_STEMS: tuple[str, ...] = (
    "benchmark",
    "suite",
    "sim_name",
    "simulator",
    "task_name",
    "task_id",
)

# Offline simulator-side reference stacks. They score finished rollouts with the simulator's own
# success oracle (``check_success``), replay registered pilot data-collection catalogs, or build
# offline router labels. None of them is imported by the deployed policy path (core / backbones /
# adapters / harness / monitor / server / training / runtime), so they are excluded from the
# zero-privilege gate and reported separately as ``offline_reference_files``.
OFFLINE_REFERENCE_SCOPES: tuple[str, ...] = (
    "fermata/sim/",
    "fermata/libero/benchmark/",
    "fermata/libero/evaluation/",
    "fermata/libero/state_forking/",
    "fermata/router/common_suffix.py",
    "fermata/router/recovery_budget.py",
)

EXPECTED_EMBODIMENTS: frozenset[str] = frozenset(
    {
        "aloha_robotwin",
        "arx_robodojo",
        "franka_libero",
    }
)

EXPECTED_BENCHMARKS: frozenset[str] = frozenset(
    {
        "robotwin_2_0",
        "robodojo_plan_a",
        "robodojo_plan_b",
        "libero_pro",
        "libero_plus",
    }
)


def is_core_path(rel_path: str | Path) -> bool:
    """True for files under a ``core/`` package, independent of the host path separator."""
    text = str(rel_path).replace("\\", "/")
    return "/core/" in "/" + Path(text).as_posix().lstrip("/")


def is_offline_reference_path(rel_path: str | Path) -> bool:
    text = Path(str(rel_path).replace("\\", "/")).as_posix()
    return any(text.startswith(scope) for scope in OFFLINE_REFERENCE_SCOPES)


def load_dynamic_forbidden_task_catalog(
    *,
    robotwin_dev_manifest: Path | None = None,
    robodojo_inventory: Path | None = None,
    extra_tasks: set[str] | None = None,
) -> tuple[set[str], dict[str, int]]:
    """Load all benchmark task slugs dynamically from read-only protocol manifests."""
    p_rt = robotwin_dev_manifest if robotwin_dev_manifest is not None else (data_dir() / "protocols" / "dev.json")
    p_rd = robodojo_inventory if robodojo_inventory is not None else (vault_dir() / "configs" / "robodojo_42tasks_inventory.json")
    tasks: set[str] = set()
    counts = {"robotwin": 0, "robodojo": 0, "extra": 0}

    if p_rt.is_file():
        data = json.loads(p_rt.read_text(encoding="utf-8"))
        rt_tasks = {str(c["task"]).strip() for c in data.get("cases", []) if c.get("task")}
        counts["robotwin"] = len(rt_tasks)
        tasks.update(rt_tasks)

    if p_rd.is_file():
        inv = json.loads(p_rd.read_text(encoding="utf-8"))
        rd_tasks: set[str] = set()
        for dim_list in (inv.get("dimensions") or {}).values():
            for t in dim_list:
                rd_tasks.add(str(t).strip())
        for t in inv.get("core_26_tasks") or []:
            rd_tasks.add(str(t).strip())
        counts["robodojo"] = len(rd_tasks)
        tasks.update(rd_tasks)

    if extra_tasks:
        cleaned = {str(t).strip() for t in extra_tasks if str(t).strip()}
        counts["extra"] = len(cleaned)
        tasks.update(cleaned)

    return tasks, counts


def check_source_for_gt_leaks(source_code: str, filename: str) -> list[dict[str, Any]]:
    """AST scan verifying zero privileged simulator GT attribute/name/call accesses."""
    tree = ast.parse(source_code, filename=filename)
    violations: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_GT_SYMBOLS:
            violations.append(
                {
                    "type": "privileged_gt_attr",
                    "file": filename,
                    "line": getattr(node, "lineno", 0),
                    "symbol": node.attr,
                }
            )
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_GT_SYMBOLS:
            violations.append(
                {
                    "type": "privileged_gt_name",
                    "file": filename,
                    "line": getattr(node, "lineno", 0),
                    "symbol": node.id,
                }
            )
    return violations


def _extract_var_name(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id.lower()
    if isinstance(expr, ast.Attribute):
        return expr.attr.lower()
    return None


def _is_forbidden_branch_var(name: str | None) -> bool:
    if not name:
        return False
    return any(stem in name for stem in FORBIDDEN_CORE_BRANCH_STEMS) or name == "task"


def check_source_for_task_hacks(
    source_code: str,
    filename: str,
    *,
    forbidden_task_names: set[str],
    is_core_file: bool = False,
) -> list[dict[str, Any]]:
    """AST scan verifying zero task_name literals and zero benchmark/task branching in `core/`."""
    tree = ast.parse(source_code, filename=filename)
    violations: list[dict[str, Any]] = []
    lowered_tasks = {t.lower(): t for t in forbidden_task_names if len(t) >= 4}

    for node in ast.walk(tree):
        # 1. Check string constants for exact or embedded benchmark task names
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            val_low = val.lower()
            if val_low in lowered_tasks:
                violations.append(
                    {
                        "type": "hardcoded_task_literal",
                        "file": filename,
                        "line": getattr(node, "lineno", 0),
                        "value": lowered_tasks[val_low],
                    }
                )
            elif len(val_low) <= 400:
                # Also catch task names embedded inside prompt hints or regex strings
                for tl, orig in lowered_tasks.items():
                    if "_" in tl and tl in val_low:
                        violations.append(
                            {
                                "type": "embedded_task_name_hint",
                                "file": filename,
                                "line": getattr(node, "lineno", 0),
                                "value": orig,
                            }
                        )

        # 2. Inside `core/`, forbid `if benchmark == ...`, `if task_name in ...`, and simulator imports
        if is_core_file:
            if isinstance(node, ast.Compare):
                left_name = _extract_var_name(node.left)
                comp_names = [_extract_var_name(c) for c in node.comparators]
                if _is_forbidden_branch_var(left_name) or any(_is_forbidden_branch_var(cn) for cn in comp_names):
                    violations.append(
                        {
                            "type": "core_benchmark_or_task_branch",
                            "file": filename,
                            "line": getattr(node, "lineno", 0),
                            "var": left_name or next((c for c in comp_names if c), "unknown"),
                        }
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_CORE_IMPORTS:
                        violations.append(
                            {
                                "type": "core_simulator_import",
                                "file": filename,
                                "line": getattr(node, "lineno", 0),
                                "module": alias.name,
                            }
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_CORE_IMPORTS:
                    violations.append(
                        {
                            "type": "core_simulator_import",
                            "file": filename,
                            "line": getattr(node, "lineno", 0),
                            "module": node.module,
                        }
                    )

    return violations


def _scan_yaml_strings(obj: Any, filepath: str, lowered_tasks: dict[str, str], violations: list[dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _scan_yaml_strings(k, filepath, lowered_tasks, violations)
            _scan_yaml_strings(v, filepath, lowered_tasks, violations)
    elif isinstance(obj, list):
        for item in obj:
            _scan_yaml_strings(item, filepath, lowered_tasks, violations)
    elif isinstance(obj, str):
        low = obj.strip().lower()
        if low in lowered_tasks:
            violations.append({"type": "yaml_hardcoded_task", "file": filepath, "value": lowered_tasks[low]})


def run_full_static_compliance_audit(
    package_root: Path | None = None,
    *,
    extra_forbidden_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Execute complete static compliance suite across `fermata/` and `configs/`."""
    root = Path(package_root) if package_root is not None else PACKAGE_ROOT
    src_root = root / "fermata"
    cfg_root = root / "configs" if (root / "configs").is_dir() else CONFIGS_ROOT

    forbidden_tasks, catalog_counts = load_dynamic_forbidden_task_catalog(extra_tasks=extra_forbidden_tasks)
    lowered_tasks = {t.lower(): t for t in forbidden_tasks if len(t) >= 4}

    gt_violations: list[dict[str, Any]] = []
    hack_violations: list[dict[str, Any]] = []
    files_scanned = 0
    core_files_scanned = 0
    yaml_files_scanned = 0
    offline_reference_files: list[str] = []

    for py_file in sorted(src_root.rglob("*.py")):
        rel = Path(py_file.relative_to(root)).as_posix()
        # Exempt the auditor definition file itself from matching its own forbidden-symbol constants
        if rel.endswith("audit/static_compliance.py"):
            continue
        if is_offline_reference_path(rel):
            offline_reference_files.append(rel)
            continue
        files_scanned += 1
        is_core = is_core_path(rel)
        if is_core:
            core_files_scanned += 1
        code = py_file.read_text(encoding="utf-8")
        gt_violations.extend(check_source_for_gt_leaks(code, rel))
        hack_violations.extend(
            check_source_for_task_hacks(
                code,
                rel,
                forbidden_task_names=forbidden_tasks,
                is_core_file=is_core,
            )
        )

    for yml_file in sorted(cfg_root.rglob("*.yaml")):
        yaml_files_scanned += 1
        rel = Path(yml_file.relative_to(root)).as_posix()
        parsed = yaml.safe_load(yml_file.read_text(encoding="utf-8"))
        _scan_yaml_strings(parsed, rel, lowered_tasks, hack_violations)

    # Check 3: Single shared hyperparameter lock + strict hardware-only embodiment configs
    hp_errors: list[str] = []
    hp = load_shared_hyperparams(cfg_root / "default_hyperparams.yaml" if (cfg_root / "default_hyperparams.yaml").is_file() else DEFAULT_HYPERPARAMS_PATH)
    checks = [
        (hp.get("harness", {}).get("recent_window_k") == 3, "harness.recent_window_k must be 3"),
        (abs(float(hp.get("harness", {}).get("zoom_factor", 0.0)) - 1.8) < 1e-6, "harness.zoom_factor must be 1.8"),
        (hp.get("code_lora", {}).get("rank") == 32, "code_lora.rank must be 32"),
        (hp.get("code_lora", {}).get("alpha") == 64, "code_lora.alpha must be 64"),
        (abs(float(hp.get("grpo", {}).get("beta_kl", 0.0)) - 0.02) < 1e-6, "grpo.beta_kl must be 0.02"),
        (hp.get("grpo", {}).get("turn_balance_norm") is True, "grpo.turn_balance_norm must be true"),
        (
            abs(float(hp.get("contact_lora", {}).get("aperture_deriv_threshold", 0.0)) - 0.035) < 1e-6,
            "contact_lora.aperture_deriv_threshold must be 0.035",
        ),
        (hp.get("router", {}).get("monotone_envelope") is True, "router.monotone_envelope must be true"),
    ]
    for ok, msg in checks:
        if not ok:
            hp_errors.append(msg)

    emb_dir = cfg_root / "embodiments" if (cfg_root / "embodiments").is_dir() else EMBODIMENTS_DIR
    loaded_embs: set[str] = set()
    covered_benchmarks: set[str] = set()
    for e_file in sorted(emb_dir.glob("*.yaml")):
        try:
            cfg = load_embodiment_config(e_file)
            loaded_embs.add(cfg.embodiment_id)
            covered_benchmarks.update(cfg.supported_benchmarks)
        except Exception as exc:
            hp_errors.append(f"embodiment_validation_failed:{e_file.name}:{exc}")

    missing_embs = sorted(EXPECTED_EMBODIMENTS - loaded_embs)
    missing_bms = sorted(EXPECTED_BENCHMARKS - covered_benchmarks)
    if missing_embs:
        hp_errors.append(f"missing_embodiments:{missing_embs}")
    if missing_bms:
        hp_errors.append(f"missing_benchmarks:{missing_bms}")

    passed = (len(gt_violations) == 0) and (len(hack_violations) == 0) and (len(hp_errors) == 0)
    return {
        "passed": passed,
        "files_scanned": files_scanned,
        "core_files_scanned": core_files_scanned,
        "yaml_files_scanned": yaml_files_scanned,
        "offline_reference_files_count": len(offline_reference_files),
        "offline_reference_scopes": list(OFFLINE_REFERENCE_SCOPES),
        "task_catalog_counts": catalog_counts,
        "task_catalog_total": len(forbidden_tasks),
        "gt_violations_count": len(gt_violations),
        "gt_violations": gt_violations,
        "task_hack_violations_count": len(hack_violations),
        "task_hack_violations": hack_violations,
        "hyperparam_and_embodiment_errors": hp_errors,
        "loaded_embodiments": sorted(loaded_embs),
        "covered_benchmarks": sorted(covered_benchmarks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Static AST compliance audit for fermata")
    parser.add_argument("--no-write", action="store_true", help="Print report JSON without writing to logs/.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args()

    report = run_full_static_compliance_audit()
    if not args.no_write:
        out_path = args.output or (PACKAGE_ROOT / "logs" / "static_compliance_report.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
