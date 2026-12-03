"""Read-Only Multi-Simulator `astra_vault/` Trajectory Renderer & Unseen Split Selector.

Strictly READ-ONLY on `astra_vault/` and frozen evaluation manifests:
  - Reads multi-sim trajectories (`controls.h5` + `rounds.json` + `result.json` + `round_*/` PNGs)
  - Enforces cryptographic/seed zero-leakage blacklists
  - Deterministically maps legacy tool calls into the 8 canonical tools & renders identical LiteHarness h_t=[S_t;F_t;R_t]
  - Provides deterministic unseen slice extraction (e.g., `test_v2_10k.json` blind slice `seeds 10..19` disjoint from `0..9`)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from rua_unified.core.memory import HierarchicalMemoryState, format_unified_lite_harness
from rua_unified.core.tools import canonicalize_legacy_tool_call
from rua_unified.embodiment import EmbodimentConfig, load_shared_hyperparams
from rua_unified.paths import data_dir, vault_dir


@dataclass
class ZeroLeakageBlacklist:
    forbidden_seeds: frozenset[int] = frozenset()
    forbidden_layout_sha256: frozenset[str] = frozenset()
    min_train_seed: int | None = None
    min_init_state: int | None = None

    def is_leaked(self, meta: dict[str, Any]) -> tuple[bool, str | None]:
        seed = meta.get("seed")
        if seed is not None:
            s_int = int(seed)
            if s_int in self.forbidden_seeds:
                return True, f"forbidden_seed:{s_int}"
            if self.min_train_seed is not None and s_int < self.min_train_seed:
                return True, f"seed_below_train_min:{s_int}<{self.min_train_seed}"
        init_state = meta.get("init_state")
        if init_state is not None and self.min_init_state is not None:
            if int(init_state) < self.min_init_state:
                return True, f"heldout_init_state:{init_state}<{self.min_init_state}"
        for sha_k in ("physical_sha256", "layout_sha256"):
            val = meta.get(sha_k)
            if val and str(val) in self.forbidden_layout_sha256:
                return True, f"forbidden_{sha_k}:{str(val)[:12]}"
        return False, None


def load_robotwin_zero_leakage_blacklist(
    dev_protocol_path: Path | None = None,
    test_protocol_path: Path | None = None,
) -> ZeroLeakageBlacklist:
    p_dev = dev_protocol_path if dev_protocol_path is not None else (data_dir() / "protocols" / "dev_v2.json")
    p_test = test_protocol_path if test_protocol_path is not None else (data_dir() / "protocols" / "test_v2_10k.json")
    seeds: set[int] = set()
    shas: set[str] = set()
    for p in (p_dev, p_test):
        if p.is_file():
            for c in json.loads(p.read_text(encoding="utf-8")).get("cases", []):
                seeds.add(int(c["seed"]))
                if c.get("physical_sha256"):
                    shas.add(str(c["physical_sha256"]))
    return ZeroLeakageBlacklist(forbidden_seeds=frozenset(seeds), forbidden_layout_sha256=frozenset(shas))


def load_robodojo_zero_leakage_blacklist(
    manifest_path: Path | None = None,
    sha_blacklist_path: Path | None = None,
) -> ZeroLeakageBlacklist:
    p_man = manifest_path if manifest_path is not None else (vault_dir() / "configs" / "zero_leakage_manifest.json")
    p_sha = sha_blacklist_path if sha_blacklist_path is not None else (vault_dir() / "configs" / "frozen_layout_sha256_blacklist.json")
    shas: set[str] = set()
    min_seed = 100
    if p_man.is_file():
        m = json.loads(p_man.read_text(encoding="utf-8"))
        min_seed = int(m.get("train_astra_min_seed", 100))
        shas.update(str(v) for v in (m.get("frozen_dev_seed3_sha256") or {}).values())
    if p_sha.is_file():
        b = json.loads(p_sha.read_text(encoding="utf-8"))
        if isinstance(b, list):
            shas.update(str(x) for x in b)
        elif isinstance(b, dict):
            for v in b.values():
                if isinstance(v, list):
                    shas.update(str(x) for x in v)
                elif isinstance(v, str):
                    shas.add(v)
    return ZeroLeakageBlacklist(
        forbidden_seeds=frozenset({0, 1, 2, 3}),
        forbidden_layout_sha256=frozenset(shas),
        min_train_seed=min_seed,
    )


def select_unseen_robotwin_test_slice(
    test_protocol_path: Path | None = None,
    *,
    seed_rank_start: int = 10,
    seed_rank_end: int = 20,
    dev_protocol_path: Path | None = None,
    train_protocol_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically extract a blind unseen slice (e.g. ranks 10..19) from read-only test_v2_10k.json."""
    p_test = test_protocol_path if test_protocol_path is not None else (data_dir() / "protocols" / "test_v2_10k.json")
    p_dev = dev_protocol_path if dev_protocol_path is not None else (data_dir() / "protocols" / "dev_v2.json")
    p_train = train_protocol_path if train_protocol_path is not None else (data_dir() / "protocols" / "train_v2.json")
    if not p_test.is_file():
        raise FileNotFoundError(f"Missing frozen test protocol: {p_test}")
    raw = json.loads(p_test.read_text(encoding="utf-8"))
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in raw["cases"]:
        by_cell[(str(c["task"]), str(c["setting"]))].append(c)

    selected: list[dict[str, Any]] = []
    prior_slice_seeds: set[int] = set()
    for cell_key in sorted(by_cell.keys()):
        ordered = sorted(by_cell[cell_key], key=lambda x: int(x["seed"]))
        prior_slice_seeds.update(int(x["seed"]) for x in ordered[:seed_rank_start])
        selected.extend(ordered[seed_rank_start:seed_rank_end])

    forb_seeds: set[int] = set()
    for p in (p_train, p_dev):
        if p.is_file():
            for c in json.loads(p.read_text(encoding="utf-8")).get("cases", []):
                forb_seeds.add(int(c["seed"]))

    sel_seeds = {int(c["seed"]) for c in selected}
    audit = {
        "slice": f"rank_{seed_rank_start}_to_{seed_rank_end - 1}",
        "total_cases": len(selected),
        "unique_cells": len(by_cell),
        "train_dev_overlap": len(sel_seeds & forb_seeds),
        "prior_test_slice_overlap": len(sel_seeds & prior_slice_seeds),
    }
    if audit["train_dev_overlap"] != 0 or audit["prior_test_slice_overlap"] != 0:
        raise RuntimeError(f"Unseen slice isolation failed: {audit}")
    return selected, audit


def _normalize_robot_state_from_round(rd: dict[str, Any], embodiment: EmbodimentConfig) -> dict[str, Any]:
    raw_rb = dict(rd.get("robot_before") or rd.get("robot_state") or {})
    out: dict[str, Any] = {}
    for arm in embodiment.arms:
        if f"{arm}_gripper_norm" in raw_rb:
            ap = float(raw_rb[f"{arm}_gripper_norm"])
        elif f"{arm}_gripper" in raw_rb:
            ap = float(raw_rb[f"{arm}_gripper"])
            if ap > 1.05 or embodiment.gripper.raw_open < 0.2:
                ap = embodiment.gripper.normalize(ap) if ap <= embodiment.gripper.raw_open + 0.02 else float(np.clip(ap, 0.0, 1.0))
        elif "gripper" in raw_rb and len(embodiment.arms) == 1:
            ap = embodiment.gripper.normalize(float(raw_rb["gripper"]))
        else:
            ap = 1.0
        out[f"{arm}_gripper_norm"] = round(float(np.clip(ap, 0.0, 1.0)), 4)

        for key_cand in (f"{arm}_ee_xyz_mm", f"{arm}_tcp_mm", f"{arm}_xyz_mm", "eef_pos_mm"):
            if key_cand in raw_rb and raw_rb[key_cand] is not None:
                out[f"{arm}_ee_xyz_mm"] = [round(float(v), 1) for v in raw_rb[key_cand][:3]]
                break
    return out


class ReadOnlyVaultIngestor:
    """Strictly read-only multi-simulator `astra_vault/` trajectory ingestor & canonical LiteHarness renderer."""

    def __init__(
        self,
        embodiment: EmbodimentConfig,
        *,
        blacklist: ZeroLeakageBlacklist | None = None,
        hyperparams: dict[str, Any] | None = None,
    ) -> None:
        self.embodiment = embodiment
        self.blacklist = blacklist or ZeroLeakageBlacklist()
        self.hp = hyperparams or load_shared_hyperparams()

    def _load_round_images(self, branch_dir: Path, round_idx: int) -> dict[str, np.ndarray]:
        from PIL import Image

        r_dir = branch_dir / f"round_{round_idx:03d}"
        imgs: dict[str, np.ndarray] = {}
        if not r_dir.is_dir():
            return imgs
        for cam in self.embodiment.cameras.ordered_camera_names:
            for cand in (r_dir / f"{cam}.png", r_dir / f"{cam}.jpg"):
                if cand.is_file():
                    imgs[cam] = np.asarray(Image.open(cand).convert("RGB"), dtype=np.uint8)
                    break
        if not imgs:
            pngs = sorted(r_dir.glob("*.png"))
            for cam, p in zip(self.embodiment.cameras.ordered_camera_names, pngs):
                imgs[cam] = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        return imgs

    def ingest_branch(self, branch_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Read one completed branch bundle (result.json + rounds.json + optional round_*/ PNGs) strictly read-only."""
        res_p = branch_dir / "result.json"
        rds_p = branch_dir / "rounds.json"
        if not res_p.is_file():
            return [], {"status": "skipped_incomplete", "branch": branch_dir.name}
        res = json.loads(res_p.read_text(encoding="utf-8"))
        leaked, reason = self.blacklist.is_leaked(res)
        if leaked:
            return [], {"status": "rejected_leakage", "reason": reason, "branch": branch_dir.name}

        rounds = json.loads(rds_p.read_text(encoding="utf-8")) if rds_p.is_file() else (res.get("rounds_summary") or [])
        instruction = str(res.get("instruction") or "complete manipulation objective")
        success = bool(res.get("official_success") or res.get("pure_success") or res.get("verified_ok"))
        s1_baseline_success = bool(res.get("source_s1_success", False))

        k_win = int(self.hp["harness"]["recent_window_k"])
        max_z = int(self.hp["harness"]["max_zoom_crops"])
        mem = HierarchicalMemoryState(recent_window_k=k_win, max_zoom_crops=max_z)

        samples: list[dict[str, Any]] = []
        primary_cam = self.embodiment.cameras.global_cameras[0]

        for idx, rd in enumerate(rounds):
            if not rd.get("parse_ok", True):
                mem.add_failure(f"r{idx}:parse_error")
                continue
            raw_calls = rd.get("calls") or []
            canon_calls: list[dict[str, Any]] = []
            for rc in raw_calls:
                try:
                    canon_calls.extend(canonicalize_legacy_tool_call(rc, self.embodiment))
                except ValueError:
                    continue
            if not canon_calls:
                continue
            canon_calls = canon_calls[:2]

            receipts = rd.get("receipts") or [{"status": st} for st in (rd.get("statuses") or [])]
            has_reject = any(
                str(r.get("status", "")).startswith("rejected_") or str(r.get("status", "")) in ("tool_error", "error")
                for r in receipts
            )
            robot_state = _normalize_robot_state_from_round(rd, self.embodiment)
            live_imgs = self._load_round_images(branch_dir, int(rd.get("round", idx)))

            sys_p, ordered_imgs, user_p = format_unified_lite_harness(
                instruction,
                self.embodiment,
                robot_state,
                live_imgs,
                mem,
                allow_handoff=True,
                round_index=idx,
                remaining_steps=int(rd.get("remaining_controls") or rd.get("remaining_steps") or 150),
                remaining_decisions=max(1, int(self.hp["harness"]["max_decisions"]) - idx),
            )
            target_obj = {
                "reasoning": str(rd.get("reasoning") or "Execute recovery action.").strip()[:240],
                "memory_note": str(rd.get("memory_note") or "").strip()[:240],
                "calls": canon_calls,
            }
            samples.append(
                {
                    "sample_id": f"{branch_dir.name}__r{idx:03d}",
                    "episode_id": branch_dir.name,
                    "embodiment_id": self.embodiment.embodiment_id,
                    "round_index": idx,
                    "episode_num_turns": 0,  # populated after loop
                    "branch_success": success,
                    "s1_baseline_success": s1_baseline_success,
                    "counterfactual_gain": (1.0 if success else 0.0) - (1.0 if s1_baseline_success else 0.0),
                    "round_rejected": has_reject,
                    "system_prompt": sys_p,
                    "user_prompt": user_p,
                    "target_json": json.dumps(target_obj, separators=(",", ":"), ensure_ascii=False),
                    "target_tools": [c["tool"] for c in canon_calls],
                    "num_images": len(ordered_imgs),
                    "controls_h5": str(branch_dir / "controls.h5") if (branch_dir / "controls.h5").is_file() else None,
                }
            )
            if has_reject:
                mem.add_failure(f"r{idx}:rejected:{[c['tool'] for c in canon_calls]}")
            mem.record_round(
                idx,
                canon_calls,
                receipts or [{"status": "ok"}],
                memory_note=target_obj["memory_note"],
                global_rgb=live_imgs.get(primary_cam),
            )

        valid_turns = sum(1 for s in samples if not s["round_rejected"])
        for s in samples:
            s["episode_num_turns"] = max(1, valid_turns)
        return samples, {"status": "ok", "branch": branch_dir.name, "samples": len(samples), "success": success}

    def ingest_vault_branches_dir(self, branches_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Read all completed branches under a vault `branches/` directory strictly read-only."""
        if not branches_root.is_dir():
            return [], {"branches_scanned": 0, "branches_ok": 0, "leaked_rejected": 0, "samples_total": 0}
        all_samples: list[dict[str, Any]] = []
        ok_b, leak_b, scanned = 0, 0, 0
        for bdir in sorted(branches_root.iterdir()):
            if not bdir.is_dir():
                continue
            scanned += 1
            samps, meta = self.ingest_branch(bdir)
            if meta["status"] == "ok":
                ok_b += 1
                all_samples.extend(samps)
            elif meta["status"] == "rejected_leakage":
                leak_b += 1
        return all_samples, {
            "branches_scanned": scanned,
            "branches_ok": ok_b,
            "leaked_rejected": leak_b,
            "samples_total": len(all_samples),
        }
