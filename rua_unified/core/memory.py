"""Universal LiteHarness Deterministic Hierarchical Memory h_t = [S_t; F_t; R_t] (K=3).

Identical prompt template and memory compression rules shared 100% across ALL benchmarks and embodiments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

import numpy as np

from rua_unified.core.tools import allowed_canonical_tools
from rua_unified.embodiment import EmbodimentConfig


def crop_zoom_1p8x(
    rgb: np.ndarray,
    center_uv: tuple[float, float],
    *,
    zoom_factor: float = 1.8,
    draw_crosshair: bool = True,
) -> np.ndarray:
    """Create a deterministic 1.8x zoomed local crop centered on (u, v) with a cyan '+' target crosshair."""
    from PIL import Image

    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    u, v = float(center_uv[0]), float(center_uv[1])
    zf = max(1.0, float(zoom_factor))
    cw = max(16, int(round(w / zf)))
    ch = max(16, int(round(h / zf)))

    x0 = int(np.clip(round(u - cw / 2.0), 0, max(0, w - cw)))
    y0 = int(np.clip(round(v - ch / 2.0), 0, max(0, h - ch)))
    crop = arr[y0 : y0 + ch, x0 : x0 + cw].copy()
    resized = np.array(Image.fromarray(crop).resize((w, h), resample=Image.BILINEAR), dtype=np.uint8, copy=True)

    if draw_crosshair:
        cu = int(np.clip(round((u - x0) * (w / max(1, cw))), 0, w - 1))
        cv = int(np.clip(round((v - y0) * (h / max(1, ch))), 0, h - 1))
        arm = max(4, min(h, w) // 28)
        cyan = np.array([0, 255, 255], dtype=np.uint8)
        resized[max(0, cv - 1) : min(h, cv + 2), max(0, cu - arm) : min(w, cu + arm + 1)] = cyan
        resized[max(0, cv - arm) : min(h, cv + arm + 1), max(0, cu - 1) : min(w, cu + 2)] = cyan
    return resized


@dataclass
class HierarchicalMemoryState:
    """Deterministic [S_t; F_t; R_t] state across multi-turn System 2 closed-loop rounds."""

    recent_window_k: int = 3
    max_zoom_crops: int = 2
    memory_notes: list[str] = field(default_factory=list)
    failure_ledger: list[str] = field(default_factory=list)
    round_records: list[dict[str, Any]] = field(default_factory=list)
    recent_global_frames: list[tuple[int, np.ndarray]] = field(default_factory=list)
    recent_zoom_crops: list[dict[str, Any]] = field(default_factory=list)

    def add_memory_note(self, note: str) -> None:
        clean = str(note or "").strip()[:240]
        if clean and clean not in self.memory_notes:
            self.memory_notes.append(clean)

    def add_failure(self, entry: str) -> None:
        clean = str(entry or "").strip()[:200]
        if clean and clean not in self.failure_ledger:
            self.failure_ledger.append(clean)

    def record_round(
        self,
        round_idx: int,
        calls: list[dict[str, Any]],
        receipts: list[dict[str, Any]],
        *,
        memory_note: str = "",
        global_rgb: np.ndarray | None = None,
        zoom_crop: dict[str, Any] | None = None,
    ) -> None:
        if memory_note:
            self.add_memory_note(memory_note)
        self.round_records.append(
            {
                "round": int(round_idx),
                "calls": calls,
                "receipts": receipts,
            }
        )
        if global_rgb is not None:
            self.recent_global_frames.append((int(round_idx), np.asarray(global_rgb, dtype=np.uint8).copy()))
            self.recent_global_frames = self.recent_global_frames[-self.recent_window_k :]
        if zoom_crop is not None:
            self.recent_zoom_crops.append(zoom_crop)
            self.recent_zoom_crops = self.recent_zoom_crops[-self.max_zoom_crops :]

    def build_s_t(self) -> dict[str, Any]:
        """S_t: Compacted summary of rounds older than the K-step recent window + persistent memory notes."""
        older = self.round_records[: max(0, len(self.round_records) - self.recent_window_k)]
        compacted: list[str] = []
        for rd in older:
            tools = [str(c.get("tool", "?")) for c in rd.get("calls") or []]
            statuses = [str(r.get("status", "?")) for r in rd.get("receipts") or []]
            compacted.append(f"r{rd['round']}:{','.join(tools)}->{','.join(statuses)}")
        return {
            "compacted_history": compacted[-12:],
            "persistent_notes": list(self.memory_notes[-8:]),
        }

    def build_f_t(self) -> list[str]:
        """F_t: Failure ledger of rejected calls, planning failures, and zero-progress actions."""
        return list(self.failure_ledger[-10:])

    def build_r_t(self) -> list[dict[str, Any]]:
        """R_t: Full structured receipts for the most recent K rounds."""
        return list(self.round_records[-self.recent_window_k :])


def unified_system_prompt(embodiment: EmbodimentConfig, *, allow_handoff: bool = True) -> str:
    """Identical System 2 prompt template across ALL benchmarks (parameterized only by EmbodimentConfig hardware)."""
    arms_str = "|".join(embodiment.arms)
    cams_str = ", ".join(embodiment.cameras.ordered_camera_names)
    ws = embodiment.workspace
    gs = embodiment.gripper
    handoff_line = (
        "- handoff(mode='in_place_burst'|'canonical_home'|'direct_keep', burst_steps=N): "
        "Return control to System 1 continuous VLA; idle non-holding grippers are auto-opened safely.\n"
        if allow_handoff
        else ""
    )
    return (
        f"You are a precision robot agent operating under Unified LiteHarness h_t = [S_t; F_t; R_t] (K=3).\n"
        f"Embodiment: {embodiment.embodiment_id} | Arms: [{arms_str}] | Cameras: [{cams_str}] | "
        f"Workspace mm: x={list(ws.x_min_max)}, y={list(ws.y_min_max)}, z={list(ws.z_min_max)}, table_z={ws.table_z_mm}mm.\n"
        f"Normalized gripper holding band: ({gs.holding_norm_min:.2f}, {gs.holding_norm_max:.2f}).\n\n"
        "UNIVERSAL OPERATING RULES:\n"
        "1. Use `ground` or `inspect_wrist` before precision contact to measure exact 3D coordinates (mm) and inspect 1.8x zoom crops.\n"
        "2. Record persistent pre-occlusion facts, object layouts, or sequences in `memory_note` so they remain in S_t.\n"
        "3. Use `compute` for exact arithmetic, sorting, logic, or 3D offset geometry before moving.\n"
        "4. OCCUPIED-ARM GUARD: Never grasp or open an arm whose normalized gripper is in the holding band unless executing `place_3d`.\n"
        "5. FAILURE LEDGER F_t: Never repeat a failed, rejected, or zero-progress call listed in F_t; change coordinates, arm, mode, or tool.\n"
        "6. Output STRICT JSON with keys `reasoning`, `memory_note`, and `calls` (1-2 calls; at most 1 physical tool per round).\n\n"
        f"Allowed tools ({', '.join(allowed_canonical_tools(allow_handoff=allow_handoff))}):\n"
        "- ground(queries=[...], plane_z_mm=null): SAM3 multi-view 3D localization + 1.8x local zoom crop.\n"
        f"- inspect_wrist(arm='{arms_str}|auto', target_xyz_mm=[x,y,z], hover_dist_mm=null, queries=[...]): dual-viewpoint wrist stereo.\n"
        "- compute(code='...'): safe math/pose/logic evaluator returning `result`.\n"
        f"- move_pose(arm='{arms_str}|auto', mode='free'|'contact', xyz_mm=[x,y,z]|null, delta_mm=[dx,dy,dz]|null, rpy_deg=[r,p,y]|null, press_depth_mm=null)\n"
        f"- grasp_3d(arm='{arms_str}|auto', xyz_mm=[x,y,z], approach='top'|'front'|'tilted', yaw_deg=null, lift_mm=70)\n"
        f"- place_3d(arm='{arms_str}|auto', dest_xyz_mm=[x,y,z], clearance_mm=110, approach='top'|'front'|'tilted', yaw_deg=null, release=true)\n"
        f"- set_gripper(arm='{arms_str}|auto', state='open'|'close')\n"
        f"{handoff_line}"
    )


def format_unified_lite_harness(
    instruction: str,
    embodiment: EmbodimentConfig,
    robot_state: dict[str, Any],
    live_images: dict[str, np.ndarray],
    memory: HierarchicalMemoryState,
    *,
    allow_handoff: bool = True,
    round_index: int = 0,
    remaining_steps: int = 200,
    remaining_decisions: int = 20,
    reentries_used: int = 0,
    max_reentries: int = 2,
) -> tuple[str, list[np.ndarray], str]:
    """Render identical (system_prompt, ordered_images, user_prompt) payload for ANY embodiment/benchmark."""
    sys_prompt = unified_system_prompt(embodiment, allow_handoff=allow_handoff)

    images: list[np.ndarray] = []
    image_labels: list[str] = []

    # 1. Live embodiment cameras in canonical YAML order
    for cam_name in embodiment.cameras.ordered_camera_names:
        if cam_name in live_images:
            images.append(np.asarray(live_images[cam_name], dtype=np.uint8))
            image_labels.append(f"live:{cam_name}")

    # 2. Historical global frames from R_t window (excluding current round)
    for hist_r, hist_img in memory.recent_global_frames[-(memory.recent_window_k - 1) :]:
        if hist_r < round_index:
            images.append(np.asarray(hist_img, dtype=np.uint8))
            image_labels.append(f"history_r{hist_r}")

    # 3. Up to max_zoom_crops 1.8x grounded zoom crops
    for zc in memory.recent_zoom_crops[-memory.max_zoom_crops :]:
        if "image" in zc:
            images.append(np.asarray(zc["image"], dtype=np.uint8))
            image_labels.append(f"zoom_1.8x:{zc.get('label', 'target')}")

    # Compute occupied-arm flags purely from EmbodimentConfig normalized gripper band
    occupied: dict[str, bool] = {}
    for arm in embodiment.arms:
        ap = float(robot_state.get(f"{arm}_gripper_norm", 1.0))
        occupied[arm] = embodiment.gripper.is_holding(ap)

    payload = {
        "instruction": str(instruction),
        "round": int(round_index),
        "budget": {
            "remaining_steps": int(remaining_steps),
            "remaining_decisions": int(remaining_decisions),
            "reentries_used": int(reentries_used),
            "max_reentries": int(max_reentries),
        },
        "images_order": image_labels,
        "robot_state": robot_state,
        "occupied_arms": occupied,
        "memory": {
            "S_t": memory.build_s_t(),
            "F_t": memory.build_f_t(),
            "R_t": memory.build_r_t(),
        },
    }
    user_prompt = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return sys_prompt, images, user_prompt
