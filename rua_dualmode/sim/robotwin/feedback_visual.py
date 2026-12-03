"""Task landmark grounding and verification from synchronized public RGB."""

from itertools import combinations
import json
from time import perf_counter

import cv2
import numpy as np

from rua_dualmode.sim.robotwin.code_agent import public_robot_context
from rua_dualmode.sim.robotwin.collect import CAMERAS
from rua_dualmode.sim.robotwin.public_observation import camera_projection
from rua_dualmode.sim.robotwin.return_reentry import camera_rgb

def observe(env):
    tick = perf_counter()
    obs = env.get_obs()
    images = camera_rgb(obs)
    native_images = {camera: obs["observation"][camera]["rgb"] for camera in CAMERAS}
    projections = {camera: camera_projection(obs["observation"][camera], image) for camera, image in images.items()}
    public = public_robot_context(env.robot)
    robot = {name: np.asarray(value).round(5).tolist() for name, value in public.items()}
    return {"counter": env.take_action_cnt, "images": images, "native_images": native_images, "robot": robot,
            "projection": projections, "observation_seconds": perf_counter() - tick}


def camera_center(projection):
    return np.linalg.solve(projection[:, :3], -projection[:, 3])


def project(projection, point):
    homogeneous = projection @ np.r_[point, 1.0]
    if homogeneous[2] <= 0:
        return None
    return homogeneous[:2] / homogeneous[2]


def triangulate(points, matrices):
    if len(points) < 2:
        return None
    best = None
    for left, right in combinations(points, 2):
        p, q = matrices[left], matrices[right]
        xyz_h = cv2.triangulatePoints(p, q, points[left].reshape(2, 1), points[right].reshape(2, 1)).reshape(4)
        if abs(xyz_h[3]) < 1e-8:
            continue
        xyz = xyz_h[:3] / xyz_h[3]
        delta = [xyz - camera_center(matrices[camera]) for camera in (left, right)]
        lengths = [np.linalg.norm(x) for x in delta]
        if min(lengths) < 0.03 or max(lengths) > 2.0:
            continue
        angle = float(np.degrees(np.arccos(np.clip(np.dot(*delta) / np.prod(lengths), -1, 1))))
        if angle < 10:
            continue
        reprojections = [project(matrices[camera], xyz) for camera in points]
        if any(point is None for point in reprojections):
            continue
        error = max(float(np.linalg.norm(point - points[camera]))
                    for camera, point in zip(points, reprojections))
        if error <= 7 and (best is None or error < best["reprojection_max_px"]):
            best = {"world_xyz_m": xyz.round(4).tolist(), "reprojection_max_px": round(error, 3),
                    "ray_angle_deg": round(angle, 2), "pair": [left, right]}
    return best


def decode_grounding(raw, snapshot, targets, semantic_masks=None):
    text = raw.strip()
    if text.startswith("\x60\x60\x60") and text.endswith("\x60\x60\x60"):
        _, _, text = text.partition("\n")
        text = text[:-3]
    try:
        predictions = json.loads(text)
    except (TypeError, ValueError):
        start, end = text.find("{"), text.rfind("}")
        try:
            predictions = json.loads(text[start:end + 1]) if 0 <= start < end else {}
        except ValueError:
            predictions = {}
    if not isinstance(predictions, dict):
        predictions = {}
    results = {}
    masks = semantic_masks or {}
    for target in targets:
        entry = predictions.get(target)
        pixels = {}
        rejected_views = {}
        if isinstance(entry, dict):
            for camera in CAMERAS:
                value = entry.get(camera)
                if (isinstance(value, list) and len(value) == 2
                        and all(type(x) in (float, int) and 0 <= x <= 1000 for x in value)):
                    if target in ("mug_handle", "hanging_point"):
                        detail = masks.get(target, {}).get(camera) or {}
                        box = detail.get("bbox_xyxy")
                        if box:
                            height, width = snapshot["native_images"][camera].shape[:2]
                            if box[0] <= 0 or box[1] <= 0 or box[2] >= width - 1 or box[3] >= height - 1:
                                rejected_views[camera] = "precise_part_clipped_by_image_boundary"
                                continue
                        if (target == "hanging_point" and detail.get("text_prompt") == "peg on a mug stand"
                                and not (masks.get("rack", {}).get(camera) or {}).get("point_normalized_xy")):
                            rejected_views[camera] = "broad_peg_mask_without_confirmed_rack"
                            continue
                    size = np.array(snapshot["images"][camera].shape[:2][::-1]) - 1
                    pixels[camera] = (np.asarray(value, float) * size / 1000).round(2)
        multi = triangulate(pixels, snapshot["projection"])
        result = {
            "confidence": "cross_view_consistent" if multi else "single_view_or_unconfirmed" if pixels else "unknown",
            "pixel_xy": {camera: point.tolist() for camera, point in pixels.items()},
            "triangulation": multi,
            "rejected_views": rejected_views,
        }
        if multi:
            result["relative_to_ee_m"] = {
                side: (np.asarray(multi["world_xyz_m"]) - snapshot["robot"][side + "_ee_pose"][:3]).round(4).tolist()
                for side in ("left", "right")
            }
        results[target] = result
    return results


def mug_image_alignment(snapshot, handle, peg):
    """Estimate a small world-frame move parallel to the head image plane."""
    robot = snapshot["robot"]
    if (handle is None or peg is None or robot["commanded_joint_vector"][13] >= .2
            or robot["actual_gripper_normalized"][1] < .23):
        return None
    size = np.array(snapshot["images"]["head_camera"].shape[:2][::-1])
    points = np.asarray([handle, peg], dtype=float)
    if not np.isfinite(points).all() or np.any(points < 5) or np.any(points >= size - 5):
        return None
    projection = snapshot["projection"]["head_camera"]
    depth = float(projection[2] @ np.r_[robot["right_ee_pose"][:3], 1])
    if not .1 <= depth <= 2:
        return None
    displacement_px = points[1] - points[0]
    try:
        delta = depth * np.linalg.solve(projection[:, :3], np.r_[displacement_px, 0.0])
    except np.linalg.LinAlgError:
        return None
    distance = float(np.linalg.norm(delta))
    if not np.isfinite(distance):
        return None
    if distance > .02:
        delta *= .02 / distance
    return {"handle_to_peg_px": displacement_px.round(2).tolist(),
            "estimated_world_delta_m": delta.round(5).tolist(),
            "source": "public head projection at measured right-gripper depth",
            "maximum_hint_translation_m": .02}


def _patch_track(source, current, point):
    x, y = np.rint(point).astype(int)
    radius = 7
    height, width = source.shape[:2]
    if not (radius <= x < width - radius and radius <= y < height - radius):
        return None
    template = source[y - radius:y + radius + 1, x - radius:x + radius + 1]
    if float(template.reshape(-1, 3).std(axis=0).max()) < 9:
        return None
    max_motion = 56
    lo_x, hi_x = max(0, x - max_motion), min(width, x + max_motion + 1)
    lo_y, hi_y = max(0, y - max_motion), min(height, y + max_motion + 1)
    surface = cv2.matchTemplate(current[lo_y:hi_y, lo_x:hi_x], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(surface)
    # Repeated edges and identical surfaces cannot identify an individual landmark.
    surface[max(0, v - 5):v + 6, max(0, u - 5):u + 6] = -1
    if score < 0.78 or score - float(surface.max()) < 0.035:
        return None
    return np.array([lo_x + u + radius, lo_y + v + radius]), float(score)


def mug_grasp_change(before, after):
    old, new = (robot["actual_gripper_normalized"][1] for robot in (before, after))
    closed = all(robot["commanded_joint_vector"][13] < .2 for robot in (before, after))
    return {"before_aperture": old, "after_aperture": new, "closed_command_preserved": closed,
            "suspected_lost_grasp": bool(closed and old >= .23 and new < .2)}


def verification(task, anchor, landmarks, current, current_landmarks=None):
    robot = current["robot"]
    result = {"counter": current["counter"], "actual_gripper_opening": robot["actual_gripper_normalized"],
              "task_evidence": "unknown", "ready_to_return_act": "unknown"}
    result["closed_command_measured_gap"] = {
        side: {"closed": robot["commanded_joint_vector"][offset] < .2,
               "measured_opening": robot["actual_gripper_normalized"][index]}
        for index, (side, offset) in enumerate((("left", 6), ("right", 13)))
    }
    if anchor is None:
        result["reason"] = "No grounded RGB anchor yet"
        return result
    if current_landmarks:
        visible = {name: item for name, item in current_landmarks.items() if item["pixel_xy"]}
        if visible:
            result["redetected_landmarks"] = visible
        previous_head = {name for name, item in landmarks.items() if "head_camera" in item["pixel_xy"]}
        current_head = {name for name, item in visible.items() if "head_camera" in item["pixel_xy"]}
        if previous_head < current_head:
            result["new_grounding_anchor_counter"] = current["counter"]
    if task == "hanging_mug" and current["counter"] - anchor["counter"] >= 4:
        change = mug_grasp_change(anchor["robot"], robot)
        result["right_grasp_change"] = change
        if change["suspected_lost_grasp"]:
            result["task_evidence"] = {"kind": "closed_gripper_opening_fell_to_empty_range", **change}
    camera = "head_camera"
    before, after = anchor["images"][camera], current["images"][camera]
    if not np.allclose(anchor["projection"][camera], current["projection"][camera], atol=1e-4, rtol=0):
        result["reason"] = "Head viewpoint changed"
        return result
    evidence = {}
    for name, item in landmarks.items():
        point = item["pixel_xy"].get(camera)
        if point is None:
            continue
        if name == "hanging_point" and item.get("confidence") == "initial_rgb_static_shape":
            evidence[name] = {"before_px": point, "now_px": point, "match": "initial_rgb_static_shape"}
            continue
        tracked = _patch_track(before, after, point)
        if tracked is not None:
            end, score = tracked
            reverse = _patch_track(after, before, end)
            if reverse and np.linalg.norm(reverse[0] - point) <= 3:
                evidence[name] = {"before_px": point, "now_px": end.tolist(), "match": round(score, 3)}
                continue
        if current_landmarks is not None and name in current_landmarks:
            current_point = current_landmarks[name]["pixel_xy"].get(camera)
            if current_point is not None:
                evidence[name] = {"before_px": point, "now_px": current_point,
                                  "match": "public_semantic_redetection"}
    result.update(anchor_counter=anchor["counter"], tracked_landmarks=evidence)
    if task == "hanging_mug":
        if result.get("right_grasp_change", {}).get("suspected_lost_grasp"):
            return result
        result["mug_right_arm_motion"] = "unknown"
        if "mug" in evidence:
            ee_old = project(anchor["projection"][camera], anchor["robot"]["right_ee_pose"][:3])
            ee_new = project(current["projection"][camera], robot["right_ee_pose"][:3])
            if ee_old is not None and ee_new is not None:
                mug = evidence["mug"]
                dm = np.subtract(mug["now_px"], mug["before_px"])
                de = ee_new - ee_old
                if np.linalg.norm(de) >= 5:
                    mismatch = float(np.linalg.norm(dm - de))
                    grip = robot["commanded_joint_vector"][13] < .2 and robot["actual_gripper_normalized"][1] > .2
                    result["mug_right_arm_motion"] = {
                        "classification": "consistent_with_grasp" if mismatch <= 7 and grip else "no_clear_co_motion",
                        "projected_motion_residual_px": round(mismatch, 2), "closed_with_measured_gap": bool(grip),
                    }
                    if mismatch <= 7 and grip:
                        result["task_evidence"] = {"kind": "mug_moves_with_closed_right_gripper",
                                                   "co_motion_error_px": round(mismatch, 2)}
        if {"mug_handle", "hanging_point"} <= evidence.keys():
            handle = evidence["mug_handle"]
            peg = evidence["hanging_point"]
            old_distance = float(np.linalg.norm(np.subtract(handle["before_px"], peg["before_px"])))
            distance = float(np.linalg.norm(np.subtract(handle["now_px"], peg["now_px"])))
            result["task_evidence"] = {"kind": "head_image_handle_to_peg", "before_px": round(old_distance, 2),
                                       "after_px": round(distance, 2),
                                       "improved_in_view": old_distance - distance >= 4}
            result["image_alignment"] = mug_image_alignment(current, handle["now_px"], peg["now_px"])
            if distance <= 9 and old_distance - distance >= 4:
                result["ready_to_return_act"] = ("closer_in_head_view_with_initial_reference"
                                                  if peg["match"] == "initial_rgb_static_shape"
                                                  else "visually_closer_in_head_view")
    elif {"door_edge", "microwave_body"} <= evidence.keys():
        edge, body = evidence["door_edge"], evidence["microwave_body"]
        cabinet_drift = float(np.linalg.norm(np.subtract(body["now_px"], body["before_px"])))
        if cabinet_drift > 3:
            result["reason"] = "Could not confirm a stable cabinet reference"
            return result
        previous = np.subtract(edge["before_px"], body["before_px"])
        now = np.subtract(edge["now_px"], body["now_px"])
        motion = float(np.linalg.norm(now - previous))
        result["task_evidence"] = {"kind": "head_image_door_edge_relative_to_cabinet",
                                   "relative_change_px": round(motion, 2), "visible_movement": motion >= 5}
        if motion >= 5:
            result["ready_to_return_act"] = "door_movement_visible"
    return result
