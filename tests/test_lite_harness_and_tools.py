"""Pure-CPU Unit Tests: Unified LiteHarness Memory, 8 Canonical Tools, Compute Sandbox, & All 3 Bridges."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from rua_unified.adapters import LiberoPublicBridge, RoboDojoPublicBridge, RoboTwinPublicBridge
from rua_unified.core.compute_sandbox import run_safe_compute
from rua_unified.core.executor import UniversalLiteHarnessExecutor
from rua_unified.core.memory import HierarchicalMemoryState, crop_zoom_1p8x, format_unified_lite_harness
from rua_unified.core.tools import (
    CANONICAL_TOOLS,
    canonicalize_legacy_tool_call,
    parse_and_validate_unified_decision,
    unified_decision_schema,
)
from rua_unified.embodiment import load_embodiment_config


class _RecordingMotionController:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def move_pose(self, **kw: Any) -> dict[str, Any]:
        self.events.append({"op": "move_pose", **kw})
        return {"status": "ok", "arm": kw["arm"], "xyz_mm": kw.get("xyz_mm")}

    def grasp_3d(self, **kw: Any) -> dict[str, Any]:
        self.events.append({"op": "grasp_3d", **kw})
        return {"status": "ok", "arm": kw["arm"]}

    def place_3d(self, **kw: Any) -> dict[str, Any]:
        self.events.append({"op": "place_3d", **kw})
        return {"status": "ok", "arm": kw["arm"]}

    def set_gripper(self, **kw: Any) -> dict[str, Any]:
        self.events.append({"op": "set_gripper", **kw})
        return {"status": "ok", "arm": kw["arm"], "state": kw["state"]}

    def move_home(self, **kw: Any) -> dict[str, Any]:
        self.events.append({"op": "move_home", **kw})
        return {"status": "ok", "arms": kw["arms"]}


class _MockRoboTwinEnv:
    def __init__(self, left_g: float = 0.020, right_g: float = 0.001, step_taken: int = 100, step_lim: int = 400) -> None:
        self.left_g = left_g
        self.right_g = right_g
        self.take_action_cnt = step_taken
        self.step_lim = step_lim

    def get_obs(self) -> dict[str, Any]:
        q = [0.0] * 14
        q[6] = self.left_g
        q[13] = self.right_g
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        return {
            "observation": {
                "head_camera": {"rgb": img},
                "left_camera": {"rgb": img},
                "right_camera": {"rgb": img},
            },
            "joint_action": {"vector": q},
            "endpose": {"left_ee_pose": [-0.1, 0.0, 0.9], "right_ee_pose": [0.1, 0.0, 0.9]},
        }


class _MockRoboDojoEnv:
    def __init__(self, left_g: float = 1.0, right_g: float = 0.0) -> None:
        self.left_g = left_g
        self.right_g = right_g
        self.step_count = 100
        self.max_steps = 600

    def get_public_obs(self) -> dict[str, Any]:
        q = [0.0] * 14
        q[6] = self.left_g
        q[13] = self.right_g
        img = np.full((64, 64, 3), 90, dtype=np.uint8)
        return {
            "images": {"cam_head": img, "cam_left_wrist": img, "cam_right_wrist": img},
            "qpos": q,
            "left_ee_xyz_m": [0.2, 0.1, 0.3],
            "right_ee_xyz_m": [0.2, -0.1, 0.3],
        }


class _MockLiberoEnv:
    def __init__(self, gripper_open_m: float = 0.08) -> None:
        self.gripper_open_m = gripper_open_m
        self.step_count = 50
        self.max_steps = 300

    def get_public_obs(self) -> dict[str, Any]:
        img = np.full((64, 64, 3), 60, dtype=np.uint8)
        return {
            "agentview_image": img,
            "robot0_eye_in_hand_image": img,
            "robot0_gripper_qpos": [self.gripper_open_m, -self.gripper_open_m],
            "robot0_eef_pos": [0.05, 0.02, 0.92],
        }


def test_compute_sandbox_allows_se3_math_and_blocks_unsafe_code() -> None:
    ok = run_safe_compute(
        "d = round(vec_norm([30.0, 40.0, 0.0]), 2)\n"
        "p = rot_z_deg([10.0, 0.0, 5.0], 90.0)\n"
        "result = {'dist': d, 'rot': p}"
    )
    assert ok["status"] == "ok"
    assert ok["result"]["dist"] == 50.0
    assert ok["result"]["rot"] == [0.0, 10.0, 5.0]

    blocked_imp = run_safe_compute("import os; result = os.listdir('.')")
    assert blocked_imp["status"] == "rejected_unsafe_code"

    blocked_dunder = run_safe_compute("x = ().__class__.__bases__; result = str(x)")
    assert blocked_dunder["status"] == "rejected_unsafe_code"


def test_eight_canonical_tools_and_legacy_canonicalizer() -> None:
    aloha = load_embodiment_config("aloha_robotwin")
    schema = unified_decision_schema(aloha, allow_handoff=True)
    assert tuple(schema["properties"]["calls"]["items"]["properties"]["tool"]["enum"]) == CANONICAL_TOOLS

    raw = json.dumps(
        {
            "reasoning": "Locate target then press gently.",
            "memory_note": "Testing contact move.",
            "calls": [
                {"tool": "ground", "queries": ["button"]},
                {"tool": "move_pose", "arm": "right", "mode": "contact", "xyz_mm": [50.0, 10.0, 820.0], "press_depth_mm": 15.0},
            ],
        }
    )
    dec = parse_and_validate_unified_decision(raw, aloha)
    assert [c["tool"] for c in dec["calls"]] == ["ground", "move_pose"]

    # Two physical tools in one round must be rejected
    bad_two_phys = json.dumps(
        {
            "reasoning": "illegal",
            "memory_note": "",
            "calls": [
                {"tool": "set_gripper", "arm": "left", "state": "open"},
                {"tool": "handoff", "mode": "in_place_burst"},
            ],
        }
    )
    with pytest.raises(ValueError, match="At most 1 physical tool"):
        parse_and_validate_unified_decision(bad_two_phys, aloha)

    # Lossless legacy mapping across all legacy primitives
    legacy_batch = [
        {"tool": "observe"},
        {"tool": "inspect_closeup", "arm": "left", "target_xyz_mm": [0, 0, 800], "queries": ["dial"]},
        {"tool": "move", "arm": "right", "delta_mm": [10, 0, 0]},
        {"tool": "press_3d", "arm": "right", "xyz_mm": [0, 0, 800], "press_depth_mm": 20},
        {"tool": "nudge_3d", "arm": "left", "start_xyz_mm": [0, 0, 800], "delta_mm": [20, 0, 0]},
        {"tool": "gripper", "arm": "left", "state": "open"},
        {"tool": "recover_home"},
        {"tool": "return_act", "handoff_mode": "pregrasp_stage", "burst_steps": 50},
        {"tool": "clear_and_center", "arm": "right", "target_xyz_mm": [0, 0, 800], "handoff_after": True},
    ]
    mapped = []
    for lc in legacy_batch:
        mapped.extend(canonicalize_legacy_tool_call(lc, aloha))
    assert all(c["tool"] in CANONICAL_TOOLS for c in mapped)
    assert any(c["tool"] == "inspect_wrist" for c in mapped)
    assert any(c["tool"] == "handoff" and c["mode"] == "in_place_burst" for c in mapped)


def test_memory_k3_zoom_crop_and_universal_harness_guards() -> None:
    aloha = load_embodiment_config("aloha_robotwin")
    ctrl = _RecordingMotionController()
    # Left arm holds object (0.020m -> norm 0.444), right arm is idle & stuck closed (0.001m -> norm 0.022)!
    env = _MockRoboTwinEnv(left_g=0.020, right_g=0.001, step_taken=100, step_lim=400)
    grounder = lambda imgs, qs, z: [{"label": qs[0], "xyz_mm": [20.0, 10.0, 820.0], "camera": "head_camera", "center_uv": [32.0, 32.0]}]
    bridge = RoboTwinPublicBridge(env, embodiment=aloha, grounder_fn=grounder, motion_controller=ctrl)
    mem = HierarchicalMemoryState(recent_window_k=3, max_zoom_crops=2)
    execu = UniversalLiteHarnessExecutor(bridge, mem)

    # 1. Occupied-Arm Guard rejects opening holding left arm
    rc1, ho1 = execu.execute_round(0, {"reasoning": "test", "memory_note": "n0", "calls": [{"tool": "set_gripper", "arm": "left", "state": "open"}]})
    assert ho1 is None and rc1[0]["status"] == "rejected_occupied_arm"
    assert len(mem.failure_ledger) == 1

    # 2. Ground produces 1.8x zoom crop + cyan crosshair
    rc2, _ = execu.execute_round(1, {"reasoning": "ground", "memory_note": "n1", "calls": [{"tool": "ground", "queries": ["target"]}]})
    assert rc2[0]["status"] == "ok" and len(mem.recent_zoom_crops) == 1
    assert mem.recent_zoom_crops[0]["image"].shape == (64, 64, 3)

    # 3. Handoff(in_place_burst) auto-opens idle closed RIGHT arm while protecting holding LEFT arm!
    rc3, ho3 = execu.execute_round(2, {"reasoning": "handoff", "memory_note": "n2", "calls": [{"tool": "handoff", "mode": "in_place_burst", "burst_steps": 50}]})
    assert ho3 is not None
    assert ho3["auto_opened_idle_arms"] == ["right"]
    assert ho3["effective_mode"] == "in_place_burst"
    assert any(e["op"] == "set_gripper" and e["arm"] == "right" and e["state"] == "open" for e in ctrl.events)
    assert not any(e["op"] == "set_gripper" and e["arm"] == "left" for e in ctrl.events)

    # 4. Short-budget skip-home guard downgrades canonical_home -> in_place_burst when rem < 80
    env.take_action_cnt = 350  # rem = 50 < 80
    ctrl.events.clear()
    _, ho4 = execu.execute_round(3, {"reasoning": "short", "memory_note": "n3", "calls": [{"tool": "handoff", "mode": "canonical_home", "burst_steps": 50}]})
    assert ho4 is not None and ho4["skipped_home_short_budget"] is True
    assert ho4["effective_mode"] == "in_place_burst"
    assert not any(e["op"] == "move_home" for e in ctrl.events)

    # 5. Sliding window K=3 keeps last 3 rounds in R_t and compacts older rounds into S_t
    assert len(mem.build_r_t()) == 3
    assert len(mem.build_s_t()["compacted_history"]) == 1
    imgs, rstate = bridge.observe_public()
    sys_p, ordered_imgs, user_p = format_unified_lite_harness("align objects", aloha, rstate, imgs, mem, round_index=4)
    assert "Unified LiteHarness" in sys_p and '"S_t"' in user_p and '"F_t"' in user_p and '"R_t"' in user_p
    assert len(ordered_imgs) >= 4  # 3 live cameras + history/zoom crops


def test_robodojo_and_libero_bridges_inspect_wrist_stereo() -> None:
    # RoboDojo ARX-X5 bimanual bridge
    rd_ctrl = _RecordingMotionController()
    rd_env = _MockRoboDojoEnv(left_g=1.0, right_g=0.0)
    rd_bridge = RoboDojoPublicBridge(
        rd_env,
        grounder_fn=lambda imgs, qs, z: [{"label": qs[0], "xyz_mm": [200.0, 0.0, 820.0], "camera": "cam_left_wrist", "center_uv": [30.0, 30.0]}],
        motion_controller=rd_ctrl,
    )
    rd_exec = UniversalLiteHarnessExecutor(rd_bridge, HierarchicalMemoryState())
    rc_rd, _ = rd_exec.execute_round(
        0,
        {"reasoning": "stereo", "memory_note": "", "calls": [{"tool": "inspect_wrist", "arm": "left", "target_xyz_mm": [200.0, 0.0, 820.0], "hover_dist_mm": 120.0, "queries": ["hole"]}]},
    )
    assert rc_rd[0]["status"] == "ok" and rc_rd[0]["wrist_camera"] == "cam_left_wrist"
    assert sum(1 for e in rd_ctrl.events if e["op"] == "move_pose") == 2

    # LIBERO Franka single-arm bridge
    lb_ctrl = _RecordingMotionController()
    lb_env = _MockLiberoEnv(gripper_open_m=0.08)
    lb_bridge = LiberoPublicBridge(
        lb_env,
        grounder_fn=lambda imgs, qs, z: [{"label": qs[0], "xyz_mm": [50.0, 20.0, 910.0], "camera": "robot0_eye_in_hand_image", "center_uv": [32.0, 32.0]}],
        motion_controller=lb_ctrl,
    )
    lb_exec = UniversalLiteHarnessExecutor(lb_bridge, HierarchicalMemoryState())
    rc_lb, _ = lb_exec.execute_round(
        0,
        {"reasoning": "stereo", "memory_note": "", "calls": [{"tool": "inspect_wrist", "arm": "single", "target_xyz_mm": [50.0, 20.0, 910.0], "hover_dist_mm": 120.0, "queries": ["handle"]}]},
    )
    assert rc_lb[0]["status"] == "ok" and rc_lb[0]["wrist_camera"] == "robot0_eye_in_hand_image"
    assert sum(1 for e in lb_ctrl.events if e["op"] == "move_pose") == 2

    # Direct zoom crop check
    zimg = crop_zoom_1p8x(np.zeros((80, 100, 3), dtype=np.uint8), (50.0, 40.0))
    assert zimg.shape == (80, 100, 3) and int(zimg[40, 50, 1]) == 255  # cyan crosshair pixel
