"""Read-only run contracts and the explicit, external launch permit."""

from __future__ import annotations
from fermata.paths import FERMATA_ROOT, resolve as _resolve_path

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = FERMATA_ROOT
CONFIG = ROOT / "configs/libero_plus"
CFG = json.loads((CONFIG / "code_only.yaml").read_text())
MATRIX = json.loads((CONFIG / "matrix.json").read_text())
REV = CFG["libero_revision"]
CHECKOUT = _resolve_path(CFG["source_checkout"])
HARNESS = (ROOT / CFG["harness"]).resolve()
BASE = "models/Qwen3-VL-OFT-LIBERO-4in1"
RELEASE = json.loads((ROOT / "configs/OFT_release.json").read_text())
CKPT = "checkpoints/steps_50000_pytorch_model.pt"
ACTIONS = {"policy", "evaluate", "assets", "fork", "fit", "perception", "legacy"}


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def require_permit(path, action):
    # No environment toggle, magic phrase, auto-creation or permit in the repository.
    if CFG["default"] != "deny" or action not in ACTIONS or path is None:
        raise PermissionError("PENDING_EXECUTION_AUTHORIZATION")
    path = Path(path).resolve(strict=True)
    if ROOT in path.parents or not path.is_file():
        raise PermissionError("Expected an external operator permit")
    permit = json.loads(path.read_text())
    scope = "StarVLA-DualMode/legacy" if action == "legacy" else CFG["permit_scope"]
    actions = permit.get("actions")
    if (
        not isinstance(actions, list)
        or not all(isinstance(a, str) and a in ACTIONS for a in actions)
        or permit.get("scope") != scope
        or permit.get("revision") != REV
        or action not in actions
        or not isinstance(permit.get("approval_id"), str)
        or not permit["approval_id"].strip()
        or not time.time() < float(permit["expires_unix"]) < float("inf")
    ):
        raise PermissionError("Permit scope, revision, action or expiry mismatch")


def require_legacy():
    require_permit(os.environ.get("FERMATA_LEGACY_PERMIT_FILE"), "legacy")


def require_prefix(role):
    expected = (ROOT / CFG[role + "_prefix"]).resolve()
    if Path(sys.prefix).resolve() != expected or sys.prefix == sys.base_prefix:
        raise RuntimeError(f"Use the isolated {role} interpreter at {expected}")


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def agent_wire():
    value = os.environ.get("PLUS_AGENT_WIRE", "plus-live-frame-v1")
    if value not in {"plus-live-frame-v1", "captain-measured-cells-v2"}:
        raise ValueError("Unknown Agent conversation contract")
    return value


def harness_variant():
    value = os.environ.get("PLUS_HARNESS_VARIANT", "H0")
    if value not in {"H0","H1","H2"} or (value != "H0" and agent_wire() != "captain-measured-cells-v2"):
        raise ValueError("Unknown or incompatible public Harness variant")
    return value


def policy_identity(adapter):
    folder, sha = (None, None) if adapter == "native" else CFG["adapters"][adapter]
    return {
        **({"adapter_harness": harness_variant()} if adapter != "native" and harness_variant()!="H0" else {}),
        **({"adapter_wire": agent_wire()} if adapter != "native" and agent_wire() != "plus-live-frame-v1" else {}),
        "base": f"{BASE}/{CKPT}",
        "base_revision": RELEASE["revision"],
        "base_sha256": RELEASE["files"][CKPT]["sha256"],
        "adapter": folder,
        "adapter_sha256": sha,
        "adapter_config_sha256": CFG["adapter_config_sha256"].get(adapter),
        "dataset_statistics_sha256": RELEASE["files"]["dataset_statistics.json"]["sha256"],
        "action_contract": CFG["action_contract"],
        "observation_contract": CFG["observation_contract"],
    }


def comparison_contract(plan):
    common = {
        k: v
        for k, v in plan.items()
        if k not in {"baseline", "selector_version", "rpc_url", "split", "setting"}
    }
    common["policy"] = {k: v for k, v in plan["policy"].items() if not k.startswith("adapter")}
    return fingerprint(common)


def manifest(adapter, baseline, setting, selector=None):
    from urllib.parse import urlparse

    modes = {**MATRIX["baselines"], **MATRIX["diagnostics"], "T284":"temporal_raw_advantage"}
    if baseline not in modes or setting not in MATRIX["settings"]:
        raise ValueError("Unknown baseline or setting")
    if (baseline == "B0") != (adapter == "native"):
        raise ValueError("B0 requires the original release; agent modes require a frozen LoRA")
    for url in [CFG["rpc_url"], *CFG["perception"].values()]:
        if urlparse(url).hostname != "127.0.0.1":
            raise ValueError("Expected a loopback service")
    return {
        "policy": policy_identity(adapter),
        "benchmark_revision": REV,
        "code_revision": revision(ROOT),
        "reference_revision": CFG["vlact_reference"],
        "assets_revision": CFG["assets_revision"],
        "perception_models": {"point": "allenai/Molmo2-8B", "segment": "SAM3"},
        "perception_launch_sha256": CFG["perception_launch_sha256"],
        "harness_revision": CFG["harness_revision"],
        "harness": str(HARNESS),
        "harness_config": "S3/coding_control/OSC_POSE/current-RGBD/isolated-python",
        "perception": CFG["perception"],
        "matrix": MATRIX,
        "baseline": baseline,
        "setting": setting,
        "selector_version": selector or modes[baseline],
        "wall_s": CFG["wall_budget_s"],
        "option_requests": CFG["max_option_requests"],
    }


def verify_checkout(checkout):
    if revision(checkout) != REV:
        raise ValueError("LIBERO-Plus checkout revision mismatch")
    for file, key in [
        ("task_classification.json", "task_classification_sha256"),
        ("libero_suite_task_map.py", "suite_map_sha256"),
    ]:
        data = (checkout / "libero/libero/benchmark" / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != CFG[key]:
            raise ValueError(f"Modified official registry: {file}")


def configure_sim(checkout, episode_dir):
    """Configure only this worker; never write ~/.libero or the old LIBERO config."""
    require_prefix("sim")
    pkg = checkout.resolve() / "libero/libero"
    paths = {
        "benchmark_root": pkg,
        "init_states": pkg / "init_files",
        "bddl_files": pkg / "bddl_files",
        "assets": pkg / "assets",
        "datasets": pkg.parent / "datasets",
    }
    package = sys.modules.get("libero.libero")
    if package is None:
        config_dir = episode_dir.resolve() / "libero-config"
        config_dir.mkdir()
        (config_dir / "config.yaml").write_text(json.dumps({k: str(v) for k, v in paths.items()}))
        os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(checkout.resolve()))
        import libero.libero as package
    if Path(package.__file__).resolve().parent != pkg or any(
        Path(package.get_libero_path(k)).resolve() != v for k, v in paths.items()
    ):
        raise RuntimeError("Wrong LIBERO package or resource paths")
