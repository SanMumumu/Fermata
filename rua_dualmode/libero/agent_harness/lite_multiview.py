"""A second public measurement for sparse primary-view geometry."""
from pathlib import Path

import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import CAMERA, LiteRecovery


WRIST = "robot0_eye_in_hand"


def agreement(primary, wrist_xyz, calibration, depth):
    """Check that the second surface agrees with geometry already measured by the first sensor."""
    low = primary.get("surface_bounds_min_m")
    high = primary.get("surface_bounds_max_m")
    if low is None or high is None:
        return None
    point = np.asarray(wrist_xyz, dtype=float)
    lower, upper = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (point, lower, upper)) or np.any(lower > upper):
        return None
    outside = float(np.linalg.norm(np.maximum(np.maximum(lower-point, point-upper), 0)))
    transform = np.asarray(calibration["camera_to_robot_base_4x4"]).reshape(4, 4)
    intrinsics = np.asarray(calibration["intrinsics_3x3"]).reshape(3, 3)
    optical = transform[:3, :3].T @ (point-transform[:3, 3])
    if optical[2] <= 0:
        return None
    pixel = intrinsics @ optical
    x, y = np.rint(pixel[:2] / pixel[2]).astype(int)
    height, width = depth.shape
    if not (0 <= x < width and 0 <= y < height):
        return None
    z = float(depth[y, x])
    if not np.isfinite(z) or z <= 0:
        return None
    residual = float(z-optical[2])
    return {"primary_pixel_xy":[int(x), int(y)], "primary_depth_residual_m":residual,
            "outside_primary_bounds_m":outside,
            "consistent":outside <= .010 and abs(residual) <= .015}


class CrossViewLiteRecovery(LiteRecovery):
    """Retain the original safety checks; pass only a contemporaneous selected detection to them."""

    def _locate(self, name, observation, camera=CAMERA):
        first = super()._locate(name, observation, camera)
        if (camera != CAMERA or not first.public["valid"] or first.detection is None
                or "sparse_geometry" not in first.public["quality_flags"]):
            return first
        second = super()._locate(name, observation, WRIST)
        if (not second.public["valid"] or second.detection is None
                or any(f in second.public["quality_flags"] for f in ("sparse_geometry", "depth_discontinuity",
                                                                     "no_mask_at_selected_pixel"))):
            return first
        exported = next(im for im in observation["images"] if im["camera"] == CAMERA)
        rgb = self.backend.images / Path(exported["path"]).name
        if rgb.resolve() not in self.backend.public_images:
            return first
        depth = np.load(rgb.with_name(rgb.stem + "_depth.npy"), allow_pickle=False).squeeze()
        proof = agreement(first.public, second.public["position_m"], exported["calibration"], depth)
        if proof is None or not proof["consistent"]:
            return first
        second.public.update(cross_view=proof, position_source="verified_secondary_rgbd")
        return second
