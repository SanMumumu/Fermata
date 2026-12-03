"""Universal Benchmark-Agnostic Tool Executor & EmbodimentEnvBridge Contract.

Dispatches the 8 canonical tools through any public EmbodimentEnvBridge, enforcing:
  1. Occupied-Arm Guard (prevents dropping held objects or double-grasping)
  2. Universal Bimanual/Single-Arm Non-Holding Idle Gripper Auto-Open Guard before handoff
  3. Short-Budget Skip-Home Guard (auto-downgrades `canonical_home` -> `in_place_burst` when remaining steps < threshold)
  4. Automatic wrist-camera dual-viewpoint stereo geometry from EmbodimentConfig
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from rua_unified.core.compute_sandbox import run_safe_compute
from rua_unified.core.memory import HierarchicalMemoryState, crop_zoom_1p8x
from rua_unified.embodiment import EmbodimentConfig


class EmbodimentEnvBridge(ABC):
    """Thin hardware/simulator I/O interface using ONLY public cameras & robot proprioception/actuation."""

    def __init__(self, embodiment: EmbodimentConfig) -> None:
        self.embodiment = embodiment

    @abstractmethod
    def observe_public(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Return (camera_rgb_dict, robot_state_dict with `{arm}_ee_xyz_mm` and `{arm}_gripper_norm`)."""

    @abstractmethod
    def remaining_steps(self) -> int:
        """Return remaining control steps in the episode budget."""

    @abstractmethod
    def ground_3d(self, queries: list[str], *, plane_z_mm: float | None = None) -> list[dict[str, Any]]:
        """Run open-vocab SAM3 + multi-view 3D localization; each hit has label, xyz_mm, camera, center_uv."""

    @abstractmethod
    def move_arm_pose(
        self,
        arm: str,
        *,
        mode: str,
        xyz_mm: list[float] | None = None,
        delta_mm: list[float] | None = None,
        rpy_deg: list[float] | None = None,
        press_depth_mm: float | None = None,
    ) -> dict[str, Any]:
        """Execute 6-DoF free or guarded contact motion and return receipt."""

    @abstractmethod
    def execute_grasp_3d(
        self,
        arm: str,
        *,
        xyz_mm: list[float],
        approach: str,
        yaw_deg: float | None,
        lift_mm: float,
    ) -> dict[str, Any]:
        """Execute 3D grasp primitive."""

    @abstractmethod
    def execute_place_3d(
        self,
        arm: str,
        *,
        dest_xyz_mm: list[float],
        clearance_mm: float,
        approach: str,
        yaw_deg: float | None,
        release: bool,
    ) -> dict[str, Any]:
        """Execute 3D lift-transit-place primitive."""

    @abstractmethod
    def actuate_gripper(self, arm: str, state: str) -> dict[str, Any]:
        """Open or close gripper on `arm`."""

    @abstractmethod
    def move_arms_canonical_home(self, arms: list[str]) -> dict[str, Any]:
        """Retract specified non-holding arm(s) to EmbodimentConfig.home_qpos."""


class UniversalLiteHarnessExecutor:
    """Executes canonical 8-tool rounds identically across all embodiments & benchmarks."""

    def __init__(
        self,
        bridge: EmbodimentEnvBridge,
        memory: HierarchicalMemoryState,
        *,
        zoom_factor: float = 1.8,
        compute_timeout_s: float = 2.0,
    ) -> None:
        self.bridge = bridge
        self.embodiment = bridge.embodiment
        self.memory = memory
        self.zoom_factor = float(zoom_factor)
        self.compute_timeout_s = float(compute_timeout_s)

    def _occupied_arms(self, robot_state: dict[str, Any]) -> dict[str, bool]:
        return {
            arm: self.embodiment.gripper.is_holding(float(robot_state.get(f"{arm}_gripper_norm", 1.0)))
            for arm in self.embodiment.arms
        }

    def execute_round(
        self,
        round_idx: int,
        decision: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Execute validated canonical calls for one round. Returns (receipts, handoff_spec_or_none)."""
        live_imgs, robot_state = self.bridge.observe_public()
        occupied = self._occupied_arms(robot_state)
        receipts: list[dict[str, Any]] = []
        handoff_spec: dict[str, Any] | None = None
        last_zoom: dict[str, Any] | None = None

        for call in decision["calls"]:
            tool = call["tool"]

            if tool == "compute":
                res = run_safe_compute(call["code"], timeout_s=self.compute_timeout_s)
                receipts.append({"tool": "compute", **res})
                if res.get("status") != "ok":
                    self.memory.add_failure(f"r{round_idx}:compute:{res.get('status')}")

            elif tool == "ground":
                hits = self.bridge.ground_3d(call["queries"], plane_z_mm=call.get("plane_z_mm"))
                if hits:
                    h0 = hits[0]
                    cam = h0.get("camera")
                    uv = h0.get("center_uv")
                    if cam in live_imgs and uv is not None:
                        crop = crop_zoom_1p8x(live_imgs[cam], (float(uv[0]), float(uv[1])), zoom_factor=self.zoom_factor)
                        last_zoom = {"label": str(h0.get("label", "target")), "image": crop, "xyz_mm": h0.get("xyz_mm")}
                receipts.append({"tool": "ground", "status": "ok" if hits else "no_detections", "hits": hits})
                if not hits:
                    self.memory.add_failure(f"r{round_idx}:ground_empty:{call['queries']}")

            elif tool == "inspect_wrist":
                arm = call["arm"]
                if occupied.get(arm, False):
                    rc = {"tool": "inspect_wrist", "arm": arm, "status": "rejected_occupied_arm"}
                    receipts.append(rc)
                    self.memory.add_failure(f"r{round_idx}:inspect_wrist_occupied:{arm}")
                    continue
                wspec = self.embodiment.wrist_camera_for_arm(arm)
                tgt = np.asarray(call["target_xyz_mm"], dtype=float)
                hdist = float(call["hover_dist_mm"])
                b = float(wspec.stereo_baseline_mm)
                p_left = self.embodiment.workspace.clamp_xyz_mm(tgt + np.array([-b, 0.0, hdist]))
                p_right = self.embodiment.workspace.clamp_xyz_mm(tgt + np.array([+b, 0.0, hdist]))
                views_hits: list[dict[str, Any]] = []
                for vp in (p_left, p_right):
                    self.bridge.move_arm_pose(arm, mode="free", xyz_mm=vp)
                    v_imgs, _ = self.bridge.observe_public()
                    vh = self.bridge.ground_3d(call["queries"], plane_z_mm=float(tgt[2]))
                    if vh:
                        views_hits.extend(vh)
                        if wspec.name in v_imgs and vh[0].get("center_uv") is not None:
                            uv = vh[0]["center_uv"]
                            last_zoom = {
                                "label": f"{wspec.name}:{vh[0].get('label', 'part')}",
                                "image": crop_zoom_1p8x(v_imgs[wspec.name], (uv[0], uv[1]), zoom_factor=self.zoom_factor),
                                "xyz_mm": vh[0].get("xyz_mm"),
                            }
                fused_xyz = None
                if views_hits:
                    pts = np.asarray([h["xyz_mm"] for h in views_hits if h.get("xyz_mm") is not None], dtype=float)
                    if len(pts) > 0:
                        fused_xyz = [round(float(x), 1) for x in pts.mean(axis=0)]
                receipts.append(
                    {
                        "tool": "inspect_wrist",
                        "arm": arm,
                        "wrist_camera": wspec.name,
                        "baseline_mm": b,
                        "status": "ok" if fused_xyz is not None else "no_detections",
                        "stereo_xyz_mm": fused_xyz,
                        "num_views_detected": len(views_hits),
                    }
                )
                if fused_xyz is None:
                    self.memory.add_failure(f"r{round_idx}:inspect_wrist_empty:{arm}")

            elif tool == "move_pose":
                arm = call["arm"]
                mode = call["mode"]
                if mode == "contact" and occupied.get(arm, False):
                    receipts.append({"tool": "move_pose", "arm": arm, "mode": mode, "status": "rejected_occupied_arm"})
                    self.memory.add_failure(f"r{round_idx}:move_pose_contact_occupied:{arm}")
                    continue
                rc = self.bridge.move_arm_pose(
                    arm,
                    mode=mode,
                    xyz_mm=call.get("xyz_mm"),
                    delta_mm=call.get("delta_mm"),
                    rpy_deg=call.get("rpy_deg"),
                    press_depth_mm=call.get("press_depth_mm"),
                )
                receipts.append({"tool": "move_pose", "arm": arm, "mode": mode, **rc})
                if rc.get("status") != "ok":
                    self.memory.add_failure(f"r{round_idx}:move_pose_{rc.get('status')}:{arm}")

            elif tool == "grasp_3d":
                arm = call["arm"]
                if occupied.get(arm, False):
                    receipts.append({"tool": "grasp_3d", "arm": arm, "status": "rejected_occupied_arm"})
                    self.memory.add_failure(f"r{round_idx}:grasp_occupied:{arm}")
                    continue
                rc = self.bridge.execute_grasp_3d(
                    arm,
                    xyz_mm=call["xyz_mm"],
                    approach=call["approach"],
                    yaw_deg=call.get("yaw_deg"),
                    lift_mm=call["lift_mm"],
                )
                receipts.append({"tool": "grasp_3d", "arm": arm, **rc})
                if rc.get("status") != "ok":
                    self.memory.add_failure(f"r{round_idx}:grasp_{rc.get('status')}:{arm}")

            elif tool == "place_3d":
                arm = call["arm"]
                rc = self.bridge.execute_place_3d(
                    arm,
                    dest_xyz_mm=call["dest_xyz_mm"],
                    clearance_mm=call["clearance_mm"],
                    approach=call["approach"],
                    yaw_deg=call.get("yaw_deg"),
                    release=call["release"],
                )
                receipts.append({"tool": "place_3d", "arm": arm, **rc})
                if rc.get("status") != "ok":
                    self.memory.add_failure(f"r{round_idx}:place_{rc.get('status')}:{arm}")

            elif tool == "set_gripper":
                arm = call["arm"]
                state = call["state"]
                if state == "open" and occupied.get(arm, False):
                    receipts.append({"tool": "set_gripper", "arm": arm, "state": state, "status": "rejected_occupied_arm"})
                    self.memory.add_failure(f"r{round_idx}:open_occupied_arm:{arm}")
                    continue
                rc = self.bridge.actuate_gripper(arm, state)
                receipts.append({"tool": "set_gripper", "arm": arm, "state": state, **rc})

            elif tool == "handoff":
                req_mode = call["mode"]
                burst_steps = int(call["burst_steps"])
                rem = int(self.bridge.remaining_steps())

                # Refresh state right before handoff
                _, latest_state = self.bridge.observe_public()
                latest_occ = self._occupied_arms(latest_state)

                # Universal Non-Holding Idle Gripper Auto-Open Guard (applies to in_place_burst & canonical_home)
                auto_opened_arms: list[str] = []
                if req_mode != "direct_keep":
                    for arm in self.embodiment.arms:
                        ap = float(latest_state.get(f"{arm}_gripper_norm", 1.0))
                        if self.embodiment.gripper.needs_idle_auto_open(ap):
                            self.bridge.actuate_gripper(arm, "open")
                            auto_opened_arms.append(arm)

                eff_mode = req_mode
                home_arms_moved: list[str] = []
                skipped_home_short_budget = False
                if req_mode == "canonical_home":
                    if rem < int(self.embodiment.short_budget_skip_home_steps):
                        eff_mode = "in_place_burst"
                        skipped_home_short_budget = True
                    else:
                        free_arms = [a for a in self.embodiment.arms if not latest_occ.get(a, False)]
                        if free_arms:
                            self.bridge.move_arms_canonical_home(free_arms)
                            home_arms_moved = free_arms

                handoff_spec = {
                    "requested_mode": req_mode,
                    "effective_mode": eff_mode,
                    "burst_steps": burst_steps,
                    "auto_opened_idle_arms": auto_opened_arms,
                    "home_arms_moved": home_arms_moved,
                    "skipped_home_short_budget": skipped_home_short_budget,
                    "allow_reentry": eff_mode != "direct_keep",
                }
                receipts.append({"tool": "handoff", "status": "ok", **handoff_spec})
                break

        post_imgs, _ = self.bridge.observe_public()
        primary_cam = self.embodiment.cameras.global_cameras[0]
        self.memory.record_round(
            round_idx,
            decision["calls"],
            receipts,
            memory_note=decision.get("memory_note", ""),
            global_rgb=post_imgs.get(primary_cam),
            zoom_crop=last_zoom,
        )
        return receipts, handoff_spec
