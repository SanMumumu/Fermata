"""Embodiment configuration and pure-NumPy URDF + Collision-Sphere Forward Kinematics (Fermata harness).

Strictly public-observation compliant: consumes ONLY public URDF geometry, collision-sphere YAML,
and public joint positions (qpos). Designed to be directly reusable across ALOHA and ARX embodiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

from fermata.paths import resolve


@dataclass(frozen=True)
class EmbodimentConfig:
    """Hardware-only embodiment parameters (zero benchmark/task specifics)."""

    name: str
    urdf_path: str
    collision_yml_paths: tuple[str, ...]
    root_link: str
    base_pos_m: tuple[float, float, float]
    base_quat_wxyz: tuple[float, float, float, float]
    left_arm_joints: tuple[str, ...]
    right_arm_joints: tuple[str, ...]
    left_gripper_joints: tuple[tuple[str, float, float], ...]
    right_gripper_joints: tuple[tuple[str, float, float], ...]
    gripper_scale: tuple[float, float]
    ee_links: tuple[str, str]
    tcp_offset_m: float
    nominal_table_z_m: float
    table_z_range_m: tuple[float, float]
    tabletop_xy_bounds_m: tuple[tuple[float, float], tuple[float, float]]
    workspace_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


ALOHA_ROBOTWIN = EmbodimentConfig(
    name="aloha_dual_arm",
    urdf_path="${ROBOTWIN_ROOT}/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf",
    collision_yml_paths=(
        "${ROBOTWIN_ROOT}/assets/embodiments/aloha-agilex/collision_aloha_left.yml",
    ),
    root_link="footprint",
    base_pos_m=(0.0, -0.65, 0.0),
    base_quat_wxyz=(0.7071067811865476, 0.0, 0.0, 0.7071067811865476),
    left_arm_joints=("fl_joint1", "fl_joint2", "fl_joint3", "fl_joint4", "fl_joint5", "fl_joint6"),
    right_arm_joints=("fr_joint1", "fr_joint2", "fr_joint3", "fr_joint4", "fr_joint5", "fr_joint6"),
    left_gripper_joints=(("fl_joint7", 1.0, 0.0), ("fl_joint8", 1.0, 0.0)),
    right_gripper_joints=(("fr_joint7", 1.0, 0.0), ("fr_joint8", 1.0, 0.0)),
    gripper_scale=(-0.01, 0.045),
    ee_links=("fl_link6", "fr_link6"),
    tcp_offset_m=0.12,
    nominal_table_z_m=0.740,
    table_z_range_m=(0.600, 0.760),
    tabletop_xy_bounds_m=((-0.52, 0.52), (-0.34, 0.34)),
    workspace_bounds_m=((-0.65, 0.65), (-0.55, 0.55), (0.58, 1.35)),
)


ARX_ROBODOJO = EmbodimentConfig(
    name="arx_x5_dual_arm",
    urdf_path="${ROBOTWIN_ROOT}/assets/embodiments/ARX-X5/X5A.urdf",
    collision_yml_paths=(
        "${ROBOTWIN_ROOT}/assets/embodiments/ARX-X5/collision_X5A.yml",
    ),
    root_link="base_link",
    base_pos_m=(0.0, -0.65, 0.0),
    base_quat_wxyz=(0.7071067811865476, 0.0, 0.0, 0.7071067811865476),
    left_arm_joints=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
    right_arm_joints=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
    left_gripper_joints=(("joint7", 1.0, 0.0), ("joint8", 1.0, 0.0)),
    right_gripper_joints=(("joint7", 1.0, 0.0), ("joint8", 1.0, 0.0)),
    gripper_scale=(0.0, 0.044),
    ee_links=("link6", "link6"),
    tcp_offset_m=0.12,
    nominal_table_z_m=0.740,
    table_z_range_m=(0.680, 0.780),
    tabletop_xy_bounds_m=((-0.52, 0.52), (-0.34, 0.34)),
    workspace_bounds_m=((-0.65, 0.65), (-0.55, 0.55), (0.66, 1.35)),
)


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    ax = axis / norm
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    oc = 1.0 - c
    return np.array(
        [
            [c + x * x * oc, x * y * oc - z * s, x * z * oc + y * s],
            [y * x * oc + z * s, c + y * y * oc, y * z * oc - x * s],
            [z * x * oc - y * s, z * y * oc + x * s, c + z * z * oc],
        ],
        dtype=np.float64,
    )


def _make_tf(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class _URDFJoint:
    __slots__ = ("name", "jtype", "parent", "child", "origin_tf", "axis", "mimic_joint", "mimic_mult", "mimic_offset")

    def __init__(
        self,
        name: str,
        jtype: str,
        parent: str,
        child: str,
        origin_tf: np.ndarray,
        axis: np.ndarray,
        mimic_joint: str | None = None,
        mimic_mult: float = 1.0,
        mimic_offset: float = 0.0,
    ) -> None:
        self.name = name
        self.jtype = jtype
        self.parent = parent
        self.child = child
        self.origin_tf = origin_tf
        self.axis = axis
        self.mimic_joint = mimic_joint
        self.mimic_mult = mimic_mult
        self.mimic_offset = mimic_offset


class URDFSphereFK:
    """Fast pure-NumPy URDF Forward Kinematics + Collision Sphere Projector.

    Computes world poses of all robot links and collision spheres from public 14D qpos,
    providing zero-privileged metric depth anchors and a Z-buffered robot arm self-occlusion mask.
    """

    def __init__(self, cfg: EmbodimentConfig = ALOHA_ROBOTWIN) -> None:
        self.cfg = cfg
        self.base_tf = _make_tf(
            _quat_wxyz_to_matrix(cfg.base_quat_wxyz),
            np.asarray(cfg.base_pos_m, dtype=np.float64),
        )
        self.joints_topo: list[_URDFJoint] = []
        self.link_spheres: dict[str, list[tuple[np.ndarray, float]]] = {}
        self._load_urdf(resolve(cfg.urdf_path))
        self._load_spheres([resolve(p) for p in cfg.collision_yml_paths])
        # Retain only topological joints that lead to EE links or sphere links
        self._active_sphere_links = set(self.link_spheres.keys())

    def _load_urdf(self, urdf_path: Path) -> None:
        tree = ET.parse(str(urdf_path))
        root = tree.getroot()
        children_by_parent: dict[str, list[_URDFJoint]] = {}
        child_links: set[str] = set()
        all_parents: set[str] = set()

        for jel in root.findall("joint"):
            name = jel.attrib["name"]
            jtype = jel.attrib.get("type", "fixed")
            parent_el = jel.find("parent")
            child_el = jel.find("child")
            if parent_el is None or child_el is None:
                continue
            parent = parent_el.attrib["link"]
            child = child_el.attrib["link"]
            orig_el = jel.find("origin")
            xyz = np.zeros(3, dtype=np.float64)
            rpy = (0.0, 0.0, 0.0)
            if orig_el is not None:
                if "xyz" in orig_el.attrib:
                    xyz = np.fromstring(orig_el.attrib["xyz"], sep=" ", dtype=np.float64)
                if "rpy" in orig_el.attrib:
                    parts = [float(v) for v in orig_el.attrib["rpy"].split()]
                    rpy = (parts[0], parts[1], parts[2])
            axis_el = jel.find("axis")
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if axis_el is not None and "xyz" in axis_el.attrib:
                ax = np.fromstring(axis_el.attrib["xyz"], sep=" ", dtype=np.float64)
                if np.linalg.norm(ax) > 1e-9:
                    axis = ax / np.linalg.norm(ax)
            mimic_el = jel.find("mimic")
            mimic_joint = None
            mimic_mult = 1.0
            mimic_offset = 0.0
            if mimic_el is not None and "joint" in mimic_el.attrib:
                mimic_joint = mimic_el.attrib["joint"]
                mimic_mult = float(mimic_el.attrib.get("multiplier", "1.0"))
                mimic_offset = float(mimic_el.attrib.get("offset", "0.0"))

            j = _URDFJoint(
                name=name,
                jtype=jtype,
                parent=parent,
                child=child,
                origin_tf=_make_tf(_rpy_to_matrix(rpy), xyz),
                axis=axis,
                mimic_joint=mimic_joint,
                mimic_mult=mimic_mult,
                mimic_offset=mimic_offset,
            )
            children_by_parent.setdefault(parent, []).append(j)
            child_links.add(child)
            all_parents.add(parent)

        root_link = self.cfg.root_link
        if root_link not in children_by_parent:
            roots = sorted(all_parents - child_links)
            root_link = roots[0] if roots else self.cfg.root_link
        self.root_link = root_link

        # BFS topological order from root_link
        queue = [self.root_link]
        seen = {self.root_link}
        while queue:
            link = queue.pop(0)
            for j in children_by_parent.get(link, []):
                self.joints_topo.append(j)
                if j.child not in seen:
                    seen.add(j.child)
                    queue.append(j.child)

    def _load_spheres(self, paths: list[Path]) -> None:
        for path in paths:
            if not path.is_file():
                continue
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            col = data.get("collision_spheres") or {}
            for link_name, slist in col.items():
                if not isinstance(slist, list):
                    continue
                entries: list[tuple[np.ndarray, float]] = []
                for item in slist:
                    c = np.asarray(item["center"], dtype=np.float64).reshape(3)
                    r = float(item["radius"])
                    entries.append((c, r))
                if entries:
                    self.link_spheres[str(link_name)] = entries

    def _qpos_to_joint_map(self, qpos_14: np.ndarray) -> dict[str, float]:
        q = np.asarray(qpos_14, dtype=np.float64).reshape(-1)
        jmap: dict[str, float] = {}
        for i, jn in enumerate(self.cfg.left_arm_joints):
            if i < len(q):
                jmap[jn] = float(q[i])
        for i, jn in enumerate(self.cfg.right_arm_joints):
            idx = 7 + i
            if idx < len(q):
                jmap[jn] = float(q[idx])
        low, high = self.cfg.gripper_scale
        if len(q) >= 7:
            g_left_raw = low + float(np.clip(q[6], 0.0, 1.0)) * (high - low)
            for jn, mult, off in self.cfg.left_gripper_joints:
                jmap[jn] = g_left_raw * mult + off
        if len(q) >= 14:
            g_right_raw = low + float(np.clip(q[13], 0.0, 1.0)) * (high - low)
            for jn, mult, off in self.cfg.right_gripper_joints:
                jmap[jn] = g_right_raw * mult + off
        return jmap

    def forward_link_poses(
        self,
        qpos_14: np.ndarray,
        *,
        base_tf: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Return world 4x4 homogeneous transform for every link in the URDF tree."""
        jmap = self._qpos_to_joint_map(qpos_14)
        poses: dict[str, np.ndarray] = {self.root_link: self.base_tf if base_tf is None else np.asarray(base_tf, dtype=np.float64)}
        for j in self.joints_topo:
            parent_tf = poses.get(j.parent)
            if parent_tf is None:
                continue
            tf_child = parent_tf @ j.origin_tf
            if j.jtype in ("revolute", "continuous"):
                val = jmap.get(j.name)
                if val is None and j.mimic_joint is not None and j.mimic_joint in jmap:
                    val = jmap[j.mimic_joint] * j.mimic_mult + j.mimic_offset
                if val is not None and abs(val) > 1e-12:
                    R_j = _axis_angle_to_matrix(j.axis, val)
                    tf_child = tf_child @ _make_tf(R_j, np.zeros(3, dtype=np.float64))
            elif j.jtype == "prismatic":
                val = jmap.get(j.name)
                if val is None and j.mimic_joint is not None and j.mimic_joint in jmap:
                    val = jmap[j.mimic_joint] * j.mimic_mult + j.mimic_offset
                if val is not None and abs(val) > 1e-12:
                    tf_child = tf_child @ _make_tf(np.eye(3, dtype=np.float64), j.axis * val)
            poses[j.child] = tf_child
        return poses

    def ee_xyz_pair(self, qpos_14: np.ndarray, *, base_tf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (left_ee_xyz_m, right_ee_xyz_m) matching robot end-effector links."""
        poses = self.forward_link_poses(qpos_14, base_tf=base_tf)
        l_pose = poses[self.cfg.ee_links[0]]
        r_pose = poses[self.cfg.ee_links[1]]
        return l_pose[:3, 3].astype(np.float64), r_pose[:3, 3].astype(np.float64)

    def ee_and_tcp_world_points(
        self,
        qpos_14: np.ndarray,
        *,
        base_tf: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        poses = self.forward_link_poses(qpos_14, base_tf=base_tf)
        l_tf = poses[self.cfg.ee_links[0]]
        r_tf = poses[self.cfg.ee_links[1]]
        off = np.array([self.cfg.tcp_offset_m, 0.0, 0.0], dtype=np.float64)
        return {
            "left_ee": l_tf[:3, 3].copy(),
            "right_ee": r_tf[:3, 3].copy(),
            "left_tcp": (l_tf[:3, :3] @ off + l_tf[:3, 3]).copy(),
            "right_tcp": (r_tf[:3, :3] @ off + r_tf[:3, 3]).copy(),
        }

    def collision_spheres_world(
        self,
        qpos_14: np.ndarray,
        *,
        base_tf: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, float, str]]:
        """Return list of (center_world_m, radius_m, link_name) for all arm/gripper collision spheres."""
        poses = self.forward_link_poses(qpos_14, base_tf=base_tf)
        out: list[tuple[np.ndarray, float, str]] = []
        for link_name, spheres in self.link_spheres.items():
            tf = poses.get(link_name)
            if tf is None:
                continue
            R = tf[:3, :3]
            t = tf[:3, 3]
            for local_c, rad in spheres:
                out.append((R @ local_c + t, rad, link_name))
        return out

    def fk_anchors_and_arm_mask(
        self,
        qpos_14: np.ndarray,
        K: np.ndarray,
        T_w2c: np.ndarray,
        *,
        img_shape: tuple[int, int] = (224, 224),
        mask_dilate_px: int = 5,
        anchor_min_depth_m: float = 0.20,
        anchor_max_depth_m: float = 2.00,
        base_tf: np.ndarray | None = None,
    ) -> tuple[list[tuple[int, int, float, str]], np.ndarray]:
        """Project collision spheres into camera -> (front-surface FK anchors, dilated arm self-occlusion mask).

        Uses a per-pixel Z-buffer so occluded rear links do NOT emit erroneous depth anchors,
        and subtracts sphere radius along the optical axis for accurate front-surface depth.
        """
        h, w = int(img_shape[0]), int(img_shape[1])
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        E = np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
        R_c, t_c = E[:, :3], E[:, 3]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        f_mean = 0.5 * (fx + fy)

        spheres = self.collision_spheres_world(qpos_14, base_tf=base_tf)
        zbuf = np.full((h, w), np.inf, dtype=np.float64)
        raw_mask = np.zeros((h, w), dtype=np.uint8)
        candidates: list[tuple[int, int, float, float, str]] = []

        for center_w, rad, link_name in spheres:
            p_cam = R_c @ center_w + t_c
            zc = float(p_cam[2])
            if zc <= max(0.08, rad + 0.03):
                continue
            u = fx * p_cam[0] / zc + cx
            v = fy * p_cam[1] / zc + cy
            rad_px = max(1, int(np.ceil(f_mean * rad / zc)))
            ui, vi = int(round(u)), int(round(v))
            if ui + rad_px < 0 or ui - rad_px >= w or vi + rad_px < 0 or vi - rad_px >= h:
                continue

            # Rasterize sphere disc into Z-buffer (approximate spherical cap front surface)
            # Collision spheres pad actual link cylinder radii by ~35% for planner clearance;
            # use 0.65 * rad for accurate visible front-surface depth while keeping full rad for arm occlusion mask.
            z_front = zc - 0.65 * rad
            r0 = max(0, vi - rad_px)
            r1 = min(h, vi + rad_px + 1)
            c0 = max(0, ui - rad_px)
            c1 = min(w, ui + rad_px + 1)
            yy, xx = np.ogrid[r0:r1, c0:c1]
            dist2 = (xx - u) ** 2 + (yy - v) ** 2
            inside = dist2 <= (rad_px + 0.5) ** 2
            if np.any(inside):
                raw_mask[r0:r1, c0:c1][inside] = 1
                sub_z = zbuf[r0:r1, c0:c1]
                z_approx = zc - 0.65 * rad * np.sqrt(np.clip(1.0 - dist2 / max(1.0, float(rad_px * rad_px)), 0.0, 1.0))
                closer = inside & (z_approx < sub_z)
                sub_z[closer] = z_approx[closer]

            # Keep ONLY thick solid arm/wrist links (rad >= 25mm -> >= 10px diameter in 224x224) as metric anchors;
            # thin 10mm fingers (link7/link8) are narrower than a single ViT patch and bleed into tabletop depth!
            if (
                6 <= vi < h - 6
                and 6 <= ui < w - 6
                and anchor_min_depth_m <= z_front <= anchor_max_depth_m
                and rad >= 0.025
                and rad_px >= 4
            ):
                candidates.append((vi, ui, z_front, rad, link_name))

        # Keep only unoccluded front-most anchors (within 15mm of Z-buffer at that pixel)
        # and deduplicate on a 6px spatial grid to avoid overweighting densely packed spheres.
        grid_best: dict[tuple[int, int], tuple[int, int, float, str]] = {}
        for vi, ui, z_front, rad, link_name in candidates:
            zb = float(zbuf[vi, ui])
            if not np.isfinite(zb) or abs(z_front - zb) > 0.018:
                continue
            cell = (vi // 6, ui // 6)
            prev = grid_best.get(cell)
            # Prefer larger solid link spheres (less sensitive to 1-2px edge misalignment) and closer surface
            if prev is None or z_front < prev[2]:
                grid_best[cell] = (vi, ui, float(zb), link_name)

        anchors = list(grid_best.values())
        if mask_dilate_px > 0:
            k = 2 * int(mask_dilate_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            arm_mask = cv2.dilate(raw_mask, kernel)
        else:
            arm_mask = raw_mask
        return anchors, arm_mask


_DEFAULT_FK_CACHE: dict[str, URDFSphereFK] = {}


def get_urdf_fk(cfg: EmbodimentConfig = ALOHA_ROBOTWIN) -> URDFSphereFK:
    fk = _DEFAULT_FK_CACHE.get(cfg.name)
    if fk is None:
        fk = URDFSphereFK(cfg)
        _DEFAULT_FK_CACHE[cfg.name] = fk
    return fk


__all__ = [
    "ALOHA_ROBOTWIN",
    "ARX_ROBODOJO",
    "EmbodimentConfig",
    "URDFSphereFK",
    "get_urdf_fk",
]
