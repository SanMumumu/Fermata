"""Thin public-API bridge for LIBERO-Pro / LIBERO-Plus (Franka Panda 7-DoF + gripper).

Strictly uses public RGB cameras (`agentview_image`, `robot0_eye_in_hand_image`),
public robot proprioception (`robot0_eef_pos`, `robot0_gripper_qpos`), and public
OSC pose controller stepping. Zero privileged simulator reads and zero task branches.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from rua_unified.core.executor import EmbodimentEnvBridge
from rua_unified.embodiment import EmbodimentConfig, load_embodiment_config


class LiberoPublicBridge(EmbodimentEnvBridge):
    """Public-observation / public-actuation wrapper for LIBERO environments."""

    def __init__(
        self,
        env: Any,
        *,
        embodiment: EmbodimentConfig | None = None,
        grounder_fn: Callable[[dict[str, np.ndarray], list[str], float | None], list[dict[str, Any]]] | None = None,
        motion_controller: Any | None = None,
        max_steps: int = 300,
    ) -> None:
        cfg = embodiment or load_embodiment_config("franka_libero")
        super().__init__(cfg)
        self.env = env
        self.grounder_fn = grounder_fn
        self.motion_controller = motion_controller
        self.max_steps = int(max_steps)

    def observe_public(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs = self.env.get_public_obs() if hasattr(self.env, "get_public_obs") else self.env.get_obs()
        imgs: dict[str, np.ndarray] = {}
        for cam_name in self.embodiment.cameras.ordered_camera_names:
            if cam_name in obs:
                imgs[cam_name] = np.asarray(obs[cam_name], dtype=np.uint8)

        arm = self.embodiment.arms[0]
        gq = obs.get("robot0_gripper_qpos")
        if gq is not None and len(gq) >= 1:
            raw_g = float(abs(gq[0]))
            ap = self.embodiment.gripper.normalize(raw_g)
        else:
            ap = 1.0
        state: dict[str, Any] = {f"{arm}_gripper_norm": round(ap, 4)}
        eef = obs.get("robot0_eef_pos")
        if eef is not None and len(eef) >= 3:
            state[f"{arm}_ee_xyz_mm"] = [round(float(v * 1000.0), 1) for v in eef[:3]]
        return imgs, state

    def remaining_steps(self) -> int:
        step_taken = int(getattr(self.env, "step_count", 0))
        step_lim = int(getattr(self.env, "max_steps", self.max_steps))
        return max(0, step_lim - step_taken)

    def ground_3d(self, queries: list[str], *, plane_z_mm: float | None = None) -> list[dict[str, Any]]:
        if self.grounder_fn is None:
            return []
        imgs, _ = self.observe_public()
        return list(self.grounder_fn(imgs, queries, plane_z_mm))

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
        resolved = self.embodiment.resolve_arm(arm)
        clamped = self.embodiment.workspace.clamp_xyz_mm(xyz_mm) if xyz_mm is not None else None
        if self.motion_controller is not None:
            return dict(
                self.motion_controller.move_pose(
                    arm=resolved,
                    mode=mode,
                    xyz_mm=clamped,
                    delta_mm=delta_mm,
                    rpy_deg=rpy_deg,
                    press_depth_mm=press_depth_mm,
                )
            )
        return {"status": "ok", "arm": resolved, "mode": mode, "xyz_mm": clamped}

    def execute_grasp_3d(
        self,
        arm: str,
        *,
        xyz_mm: list[float],
        approach: str,
        yaw_deg: float | None,
        lift_mm: float,
    ) -> dict[str, Any]:
        resolved = self.embodiment.resolve_arm(arm)
        clamped = self.embodiment.workspace.clamp_xyz_mm(xyz_mm)
        if self.motion_controller is not None:
            return dict(
                self.motion_controller.grasp_3d(
                    arm=resolved,
                    xyz_mm=clamped,
                    approach=approach,
                    yaw_deg=yaw_deg,
                    lift_mm=float(lift_mm),
                )
            )
        return {"status": "ok", "arm": resolved, "xyz_mm": clamped}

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
        resolved = self.embodiment.resolve_arm(arm)
        clamped = self.embodiment.workspace.clamp_xyz_mm(dest_xyz_mm)
        if self.motion_controller is not None:
            return dict(
                self.motion_controller.place_3d(
                    arm=resolved,
                    dest_xyz_mm=clamped,
                    clearance_mm=float(clearance_mm),
                    approach=approach,
                    yaw_deg=yaw_deg,
                    release=bool(release),
                )
            )
        return {"status": "ok", "arm": resolved, "dest_xyz_mm": clamped, "release": bool(release)}

    def actuate_gripper(self, arm: str, state: str) -> dict[str, Any]:
        resolved = self.embodiment.resolve_arm(arm)
        val = self.embodiment.gripper.action_open_val if state == "open" else self.embodiment.gripper.action_close_val
        if self.motion_controller is not None:
            return dict(self.motion_controller.set_gripper(arm=resolved, target_val=val, state=state))
        return {"status": "ok", "arm": resolved, "state": state, "action_val": val}

    def move_arms_canonical_home(self, arms: list[str]) -> dict[str, Any]:
        resolved = [self.embodiment.resolve_arm(a) for a in arms]
        if self.motion_controller is not None:
            return dict(self.motion_controller.move_home(arms=resolved, home_qpos=list(self.embodiment.home_qpos)))
        return {"status": "ok", "arms": resolved, "home_qpos": list(self.embodiment.home_qpos)}
