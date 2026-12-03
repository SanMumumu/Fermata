"""Read local source, package and release metadata without importing heavyweight dependencies."""

import argparse
from collections import Counter
from importlib import metadata
import json
from pathlib import Path
import sys

from .config import (
    BASE,
    CFG,
    CHECKOUT,
    CKPT,
    CONFIG,
    HARNESS,
    MATRIX,
    RELEASE,
    ROOT,
    REV,
    require_permit,
    require_prefix,
    revision,
    verify_checkout,
)
from .task_registry import COUNTS, Registry, check_assets


def versions():
    expected = {}
    for file in ("simulator-requirements.txt", "simulator-constraints.txt"):
        for line in (CONFIG / file).read_text().splitlines():
            if "==" in line and not line.startswith("#"):
                package, version = line.split("==")
                expected[package] = version
    return expected


def check_environment():
    require_prefix("sim")
    if sys.version_info[:3] != (3, 10, 13):
        raise ValueError("Plus requires CPython 3.10.13")
    if "include-system-site-packages = false" not in (Path(sys.prefix) / "pyvenv.cfg").read_text().lower():
        raise ValueError("Plus venv inherits external packages")
    import ctypes.util
    import shutil

    if not shutil.which("bwrap") or not ctypes.util.find_library("seccomp"):
        raise RuntimeError("Missing CaPtain Python worker isolation")
    if not any(
        ctypes.util.find_library(name) for name in ("MagickWand-6.Q16", "MagickWand-7.Q16HDRI", "MagickWand")
    ):
        raise RuntimeError("Missing ImageMagick Wand runtime")
    for path in [
        ROOT.parent / "envs/captain-python-3.11.16/bin/python3.11",
        ROOT.parent / "envs/captain-student-3.11.16/lib/python3.11/site-packages",
        HARNESS / "configs/calibration/libero_franka_v3.json",
        HARNESS / "configs/protocols/v12_public_completion_v1.json",
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    for name, expected in versions().items():
        dist = metadata.distribution(name)
        if dist.version != expected or not Path(dist.locate_file("")).resolve().is_relative_to(
            Path(sys.prefix).resolve()
        ):
            raise ValueError(f"Isolated dependency mismatch: {name}=={expected}")


def check_contract():
    tiers = sum(MATRIX["tiers"], [])
    if (
        len(tiers) != 7
        or set(tiers) != set(COUNTS)
        or set(MATRIX["baselines"]) != {f"B{i}" for i in range(5)}
        or MATRIX["trials_per_instance"] != 1
        or MATRIX["init_index"] != 0
        or MATRIX["handoffs"] != 1
        or MATRIX["control_hz"] != 20
        or CFG["default"] != "deny"
        or CFG["max_option_requests"] != 5
    ):
        raise ValueError("Invalid Plus experiment contract")


def release_metadata():
    from rua_dualmode.libero.evaluation.weights import file_sha256

    for name in [CKPT, "config.yaml", "dataset_statistics.json"]:
        p = ROOT / BASE / name
        record = RELEASE["files"][name]
        if p.stat().st_size != record["bytes"] or (name != CKPT and file_sha256(p) != record["sha256"]):
            raise ValueError(f"Native release metadata mismatch: {name}")
    candidates = {}
    for name, (directory, sha) in CFG["adapters"].items():
        folder = ROOT / directory
        retained = json.loads((folder / "retention.json").read_text())
        if (
            not (folder / "adapter_model.safetensors").is_file()
            or retained["adapter_sha256"] != sha
            or retained["backbone"] != "OFT"
            or not retained["exact_match"]
            or retained["act_shape"] != [8, 7]
            or file_sha256(folder / "adapter_config.json") != CFG["adapter_config_sha256"][name]
        ):
            raise ValueError(f"Agent metadata mismatch: {name}")
        candidates[name] = sha
    if revision(HARNESS) != CFG["harness_revision"]:
        raise ValueError("Harness revision mismatch")
    return {
        "base_bytes": RELEASE["files"][CKPT]["bytes"],
        "base_sha256_record": RELEASE["files"][CKPT]["sha256"],
        "adapter_sha256_records": candidates,
        "tensor_loads": 0,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--environment", action="store_true")
    p.add_argument("--assets", action="store_true")
    p.add_argument("--archive", type=Path)
    p.add_argument("--checkout", type=Path, default=CHECKOUT)
    p.add_argument("--permit", type=Path)
    args = p.parse_args(argv)
    if args.archive and not args.assets:
        p.error("--archive requires --assets")
    if args.assets:
        if args.dry_run:
            p.error("--dry-run is source-only")
        require_permit(args.permit, "assets")
    check_contract()
    verify_checkout(args.checkout)
    registry = Registry(args.checkout)
    specs = list(registry.select())
    from rua_dualmode.libero.state_forking.libero_plus import split_for

    groups = {(s.suite, s.original_task) for s in specs}
    report = {
        "revision": REV,
        "instances": len(specs),
        "by_category": registry.counts,
        "original_tasks": len(groups),
        "unreported_difficulty": sum(s.difficulty is None for s in specs),
        "subtype": dict(Counter(s.subtype for s in specs)),
        "base_task_split": dict(Counter(split_for(*g) for g in groups)),
        "release_metadata": release_metadata(),
        "assets": "PENDING_EXECUTION_AUTHORIZATION",
        "isolated_environment": "PENDING_EXECUTION_AUTHORIZATION",
    }
    if args.environment:
        check_environment()
        report["isolated_environment"] = "verified"
    if args.assets:
        report["assets"] = check_assets(args.checkout, specs, args.archive)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
