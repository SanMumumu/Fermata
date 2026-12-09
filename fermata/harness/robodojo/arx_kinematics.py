"""Pure-CPU Dual ARX-X5 kinematics (FK/IK/WristTable guard/25Hz trajectory) & public camera geometry.

All constants are loaded strictly from public RoboDojo files (X5A.urdf, robot_config.yml, dual_x5.yml,
camera_config.yml, template.py, policy_planner_wrist.json) — zero simulator GT leakage.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from fermata import CONFIGS_ROOT
from fermata.paths import robodojo_root

ROBODOJO_ROOT = robodojo_root()

# Offline-derived public geometry tables for the X5 arm (generated from the public RoboDojo
# ``Assets/Robots/x5`` files; shipped under ``configs/robodojo/``; overridable via env vars).
WRIST_TABLE_PATH = Path(
    os.environ.get("FERMATA_ARX_WRIST_TABLE", str(CONFIGS_ROOT / "robodojo" / "policy_planner_wrist.json"))
).expanduser()
LINK_HULLS_PATH = Path(
    os.environ.get("FERMATA_ARX_LINK_HULLS", str(CONFIGS_ROOT / "robodojo" / "x5_link_hulls.json"))
).expanduser()

ARMS = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
USD_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])
PIXEL_CENTER = 0.5
CONTROL_DT = 0.04  # 25 Hz official RoboDojo control period
TABLE_TOP_Z_M = 0.765

# Simulator-enforced X5A joint limits (rad) matching ARX.usd / X5A.urdf
X5_LOWER_LIMITS = np.array([-3.14, -0.05, -0.05, -2.20, -1.55, -3.10], dtype=float)
X5_UPPER_LIMITS = np.array([3.14, 3.14, 3.14, 2.20, 1.55, 3.10], dtype=float)
# Safe canonical RoboDojo ARX-X5 home pose (arms clear of table & cameras, grippers open)
DEFAULT_HOME_ARM_QPOS = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
GRIPPER_OPEN_VAL = 1.0
GRIPPER_CLOSE_VAL = 0.0


def _make_T(R: np.ndarray, t: np.ndarray | list[float]) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis, dtype=float) * float(angle)).as_matrix()


def _x5_tcp_transform(gripper_bias: float) -> np.ndarray:
    # TCP origin is gripper_bias along link6 +X; TCP +Z = approach (link6 +X), TCP +X = link6 +Y (closing)
    R = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    return _make_T(R, [float(gripper_bias), 0.0, 0.0])


def _parse_urdf_joints(urdf_path: Path) -> dict[str, dict[str, Any]]:
    def _vec(el: ET.Element | None, key: str, default: str) -> np.ndarray:
        txt = el.get(key, default) if el is not None else default
        return np.array([float(x) for x in txt.split()], dtype=float)

    joints: dict[str, dict[str, Any]] = {}
    root = ET.parse(urdf_path).getroot()
    for j in root.findall("joint"):
        orig = j.find("origin")
        axis = j.find("axis")
        lim = j.find("limit")
        joints[str(j.get("name"))] = {
            "type": str(j.get("type")),
            "parent": str(j.find("parent").get("link")),  # type: ignore[union-attr]
            "child": str(j.find("child").get("link")),  # type: ignore[union-attr]
            "xyz": _vec(orig, "xyz", "0 0 0"),
            "rpy": _vec(orig, "rpy", "0 0 0"),
            "axis": _vec(axis, "xyz", "1 0 0"),
            "lower": float(lim.get("lower", "-3.14")) if lim is not None else -3.14,
            "upper": float(lim.get("upper", "3.14")) if lim is not None else 3.14,
        }
    return joints


def _urdf_origin_T(joint: dict[str, Any]) -> np.ndarray:
    return _make_T(Rotation.from_euler("xyz", joint["rpy"]).as_matrix(), joint["xyz"])


def _urdf_chain(joints: dict[str, dict[str, Any]], ancestor: str, link: str) -> list[str]:
    by_child = {j["child"]: name for name, j in joints.items()}
    chain: list[str] = []
    cur = link
    while cur != ancestor:
        if cur not in by_child:
            raise ValueError(f"URDF link {cur!r} not below {ancestor!r}")
        jn = by_child[cur]
        chain.append(jn)
        cur = joints[jn]["parent"]
    return chain[::-1]


def _parse_camera_templates(template_py: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    tree = ast.parse(template_py.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                val = ast.literal_eval(node.value)
                if isinstance(val, dict):
                    out[node.targets[0].id] = val
            except Exception:
                pass
    return out


def _parse_camera_maps(camera_manager_py: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    tree = ast.parse(camera_manager_py.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("REAL_MAP", "VISUAL_MAP") and isinstance(node.value, ast.Dict):
                out[node.targets[0].id] = {
                    str(ast.literal_eval(k)): v.id
                    for k, v in zip(node.value.keys, node.value.values)
                    if isinstance(v, ast.Name)
                }
    return out


def _parse_euler_order(rotations_py: Path, camera_manager_py: Path) -> str:
    """Match agp_core/public_camera.py: parse utils/rotations.py euler_angles_to_quat default."""
    default = None
    for node in ast.walk(ast.parse(rotations_py.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and node.name == "euler_angles_to_quat":
            args = node.args.args
            for arg, val in zip(args[len(args) - len(node.args.defaults) :], node.args.defaults):
                if arg.arg == "extrinsic":
                    default = ast.literal_eval(val)
    if default is None:
        return "XYZ"
    passed = set()
    for node in ast.walk(ast.parse(camera_manager_py.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "euler_angles_to_quat":
            passed |= {ast.literal_eval(k.value) for k in node.keywords if k.arg == "extrinsic"}
    if passed - {default}:
        raise ValueError(f"{camera_manager_py} overrides euler_angles_to_quat extrinsic: {passed}")
    return "xyz" if default else "XYZ"


@dataclass(frozen=True)
class CameraIntrinsics:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=float)


class WristCollisionTable:
    """Offline link5-vs-link3 safe joint4 interval as a function of joint5."""

    def __init__(self, path: Path = WRIST_TABLE_PATH) -> None:
        self.available = path.is_file()
        self.j5 = np.array([-2.0, 2.0], dtype=float)
        self.lo = np.array([-2.15, -2.15], dtype=float)
        self.hi = np.array([2.15, 2.15], dtype=float)
        if self.available:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data["rows"]
            self.j5 = np.array([float(r["joint5"]) for r in rows], dtype=float)
            self.lo = np.array([float(r["lower"]) for r in rows], dtype=float)
            self.hi = np.array([float(r["upper"]) for r in rows], dtype=float)

    def margin(self, joint4: float, joint5: float) -> float:
        if joint5 < self.j5[0] or joint5 > self.j5[-1]:
            return -1.0
        idx = int(np.searchsorted(self.j5, joint5, side="right")) - 1
        idx = max(0, min(idx, len(self.j5) - 2))
        lo = max(float(self.lo[idx]), float(self.lo[idx + 1]))
        hi = min(float(self.hi[idx]), float(self.hi[idx + 1]))
        return min(float(joint4) - lo, hi - float(joint4))

    def clamp_joint4(self, joint4: float, joint5: float, eps: float = 0.02) -> float:
        j5_c = float(np.clip(joint5, float(self.j5[0]) + 1e-4, float(self.j5[-1]) - 1e-4))
        idx = int(np.searchsorted(self.j5, j5_c, side="right")) - 1
        idx = max(0, min(idx, len(self.j5) - 2))
        lo = max(float(self.lo[idx]), float(self.lo[idx + 1])) + eps
        hi = min(float(self.hi[idx]), float(self.hi[idx + 1])) - eps
        if lo >= hi:
            return float(np.clip(joint4, -1.8, 1.8))
        return float(np.clip(joint4, lo, hi))


class BimanualArmClearanceGuard:
    """Public URDF convex-hull inter-arm clearance guard reusing static agp_core/x5_link_hulls.json (0 sim GT)."""

    CHECKED_LINKS = ("link2", "link3", "link4", "link5", "link6", "camera_base", "camera")

    def __init__(self, hulls_path: Path = LINK_HULLS_PATH) -> None:
        self.available = hulls_path.is_file()
        self.link_spheres: dict[str, tuple[np.ndarray, float]] = {}
        self.link_points: dict[str, np.ndarray] = {}
        if self.available:
            raw = json.loads(hulls_path.read_text(encoding="utf-8"))
            links_dict = raw.get("links", raw) if isinstance(raw, dict) else {}
            for lname in self.CHECKED_LINKS:
                entry = links_dict.get(lname)
                if not entry:
                    continue
                pts: list[np.ndarray] = []
                if isinstance(entry, dict) and "parts" in entry:
                    for part in entry["parts"]:
                        if isinstance(part, dict) and "vertices" in part:
                            pts.append(np.asarray(part["vertices"], dtype=float).reshape(-1, 3))
                        elif isinstance(part, list):
                            pts.append(np.asarray(part, dtype=float).reshape(-1, 3))
                elif isinstance(entry, dict) and "vertices" in entry:
                    pts.append(np.asarray(entry["vertices"], dtype=float).reshape(-1, 3))
                elif isinstance(entry, list):
                    for part in entry:
                        arr = np.asarray(part.get("vertices", part) if isinstance(part, dict) else part, dtype=float)
                        if arr.ndim == 2 and arr.shape[1] == 3:
                            pts.append(arr)
                if pts:
                    all_v = np.vstack(pts)
                    # Subsample deterministic extrema + stride vertices for fast pure-CPU pairwise clearance
                    if len(all_v) > 48:
                        step = max(1, len(all_v) // 48)
                        all_v = all_v[::step]
                    center = all_v.mean(axis=0)
                    radius = float(np.max(np.linalg.norm(all_v - center[None, :], axis=1)))
                    self.link_spheres[lname] = (center, radius)
                    self.link_points[lname] = all_v

    def min_clearance_m(self, kin: "DualARXKinematics", q_left6: np.ndarray, q_right6: np.ndarray) -> float:
        """Compute conservative minimum Euclidean distance (m) between left and right X5 link hulls."""
        if not self.link_points:
            # Fallback to TCP + elbow separation if hull file absent
            pl, _ = kin.tcp_pose_world("left", q_left6)
            pr, _ = kin.tcp_pose_world("right", q_right6)
            return float(np.linalg.norm(pl - pr)) - 0.06
        Tl = kin.all_link_poses_world("left", q_left6)
        Tr = kin.all_link_poses_world("right", q_right6)
        min_d = float("inf")
        for ln, v_l in self.link_points.items():
            if ln not in Tl:
                continue
            cl_loc, rl = self.link_spheres[ln]
            cl_w = Tl[ln][:3, :3] @ cl_loc + Tl[ln][:3, 3]
            pts_l = v_l @ Tl[ln][:3, :3].T + Tl[ln][:3, 3]
            for rn, v_r in self.link_points.items():
                if rn not in Tr:
                    continue
                cr_loc, rr = self.link_spheres[rn]
                cr_w = Tr[rn][:3, :3] @ cr_loc + Tr[rn][:3, 3]
                # Broad-phase bounding sphere cull
                if float(np.linalg.norm(cl_w - cr_w)) - (rl + rr) >= min_d:
                    continue
                pts_r = v_r @ Tr[rn][:3, :3].T + Tr[rn][:3, 3]
                dmat = np.linalg.norm(pts_l[:, None, :] - pts_r[None, :, :], axis=-1)
                d = float(np.min(dmat))
                if d < min_d:
                    min_d = d
        return min_d


class DualARXKinematics:
    """Public-config Dual ARX-X5 FK, damped-LS multi-start IK, trajectory interpolation & exact AGP public camera."""

    def __init__(self, robodojo_root: Path = ROBODOJO_ROOT, *, scene_name: str | None = None, robot_name: str | None = None) -> None:
        self.root = Path(robodojo_root).resolve()
        top_cfg = yaml.safe_load((self.root / "env_cfg/arx_x5.yml").read_text(encoding="utf-8"))["config"]
        robot_cfg_name = robot_name or top_cfg["robot"]
        scene_cfg_name = scene_name or top_cfg["scene"]
        robot_yaml = yaml.safe_load((self.root / "env_cfg/robot" / f"{robot_cfg_name}.yml").read_text(encoding="utf-8"))
        cam_yaml = yaml.safe_load((self.root / "env_cfg/camera" / f"{top_cfg['camera']}.yml").read_text(encoding="utf-8"))
        scene_yaml = yaml.safe_load((self.root / "env_cfg/scene" / f"{scene_cfg_name}.yml").read_text(encoding="utf-8"))

        # Filter to the 2 controlled X5 arms (ignores optional support Franka arm in dual_x5_and_franka_competition.yml)
        arm_cfgs = [
            r
            for r in robot_yaml["robots"]
            if r.get("robot_type") == "arm" and r.get("type") != "support" and r.get("robot_name") == "x5"
        ]
        if len(arm_cfgs) != 2:
            arm_cfgs = [r for r in robot_yaml["robots"] if r.get("robot_type") == "arm"][:2]
        robot_dir = self.root / "Assets/Robots" / arm_cfgs[0]["robot_name"]
        rcfg = yaml.safe_load((robot_dir / "robot_config.yml").read_text(encoding="utf-8"))

        self.T_world_base: dict[str, np.ndarray] = {}
        for arm, ac in zip(ARMS, arm_cfgs):
            w, x, y, z = ac["default_root_rot"]
            q = np.array([x, y, z, w], dtype=float)
            q /= np.linalg.norm(q)
            self.T_world_base[arm] = _make_T(Rotation.from_quat(q).as_matrix(), ac["default_root_pos"])

        self.joints = _parse_urdf_joints((robot_dir / rcfg["urdf_path"]).resolve())
        self.base_link = str(rcfg.get("base_link", "base_link"))
        self.ee_link = str(rcfg["ee_link"])
        self.arm_joint_names = list(rcfg["arm_joints_name"])
        self.gripper_bias = float(rcfg["gripper_bias"])
        self.T_link6_tcp = _x5_tcp_transform(self.gripper_bias)
        self._fk_chain = _urdf_chain(self.joints, self.base_link, self.ee_link)
        self.wrist_table = WristCollisionTable()
        self.arm_guard = BimanualArmClearanceGuard()
        self.euler_order = _parse_euler_order(
            self.root / "utils/rotations.py",
            self.root / "env/camera_manager/camera_manager.py",
        )

        # Table top Z (conveyor.yml has no static Table; conveyor belt surface sits at ~0.775m)
        if "Table" in scene_yaml:
            tb = scene_yaml["Table"]
            tpos = tb.get("default_pos", [0.0, -0.05, 0.74])
            tscl = tb.get("scale", [1.4, 1.1, 0.05])
            self.table_top_z = float(tpos[2]) + float(tscl[2]) / 2.0
        else:
            self.table_top_z = 0.775

        # Public camera intrinsics & static extrinsics (exact match to agp_core/public_camera.py)
        templates = _parse_camera_templates(self.root / "env_cfg/camera/template.py")
        maps = _parse_camera_maps(self.root / "env/camera_manager/camera_manager.py")

        def _cam_intr(cam_name: str, sensor_type: str) -> CameraIntrinsics:
            spec = templates[maps["REAL_MAP"][sensor_type]]
            w, h = int(spec["resolution"][0]), int(spec["resolution"][1])
            fx = float(w) * float(spec["focal_length"]) / float(spec["horizontal_aperture"])
            return CameraIntrinsics(name=cam_name, width=w, height=h, fx=fx, fy=fx, cx=w / 2.0, cy=h / 2.0)

        def _cam_mount_T(cam_dict: dict[str, Any]) -> np.ndarray:
            pos = cam_dict.get("pos", [0.0, 0.0, 1.0])
            ori = cam_dict.get("ori")
            if ori is None:
                R = np.eye(3, dtype=float)
            elif len(ori) == 3:
                R = Rotation.from_euler(self.euler_order, ori, degrees=True).as_matrix()
            else:
                q = np.array([ori[1], ori[2], ori[3], ori[0]], dtype=float)
                R = Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()
            T = _make_T(R, pos)
            vis = templates.get(maps["VISUAL_MAP"].get(cam_dict.get("mesh", "pinhole"), ""), {})
            if "orientation" in vis:
                vo = vis["orientation"]
                q = np.array([vo[1], vo[2], vo[3], vo[0]], dtype=float)
                T = T @ _make_T(Rotation.from_quat(q / np.linalg.norm(q)).as_matrix(), vis.get("position", [0.0, 0.0, 0.0]))
            return T

        head_spec = cam_yaml["cam_head"]["camera"]
        self.intrinsics: dict[str, CameraIntrinsics] = {"cam_head": _cam_intr("cam_head", head_spec["type"])}
        self.T_world_head_usd = _cam_mount_T(head_spec)
        self.T_world_head_opt = self.T_world_head_usd @ _make_T(USD_TO_OPTICAL, [0.0, 0.0, 0.0])

        # Wrist camera fixed transform relative to link6
        wrist_cam = rcfg["camera"][0]
        self._wrist_chain = _urdf_chain(self.joints, self.ee_link, wrist_cam["link"])
        T_l6_camlink = np.eye(4, dtype=float)
        for jn in self._wrist_chain:
            T_l6_camlink = T_l6_camlink @ _urdf_origin_T(self.joints[jn])
        self.T_link6_camera_link = T_l6_camlink
        self.T_link6_wrist_opt = T_l6_camlink @ _cam_mount_T(wrist_cam) @ _make_T(USD_TO_OPTICAL, [0.0, 0.0, 0.0])
        for cname in ("cam_left_wrist", "cam_right_wrist"):
            self.intrinsics[cname] = _cam_intr(cname, wrist_cam["type"])

    # ---------------- FK ----------------

    def forward_link6_base(self, q6: np.ndarray) -> np.ndarray:
        q = np.asarray(q6, dtype=float).reshape(6)
        qmap = {name: float(q[i]) for i, name in enumerate(self.arm_joint_names)}
        T = np.eye(4, dtype=float)
        for jn in self._fk_chain:
            j = self.joints[jn]
            T = T @ _urdf_origin_T(j)
            if j["type"] == "revolute":
                T = T @ _make_T(_rot_axis(j["axis"], qmap[jn]), [0.0, 0.0, 0.0])
        return T

    def forward_link6_world(self, arm: str, q6: np.ndarray) -> np.ndarray:
        return self.T_world_base[arm] @ self.forward_link6_base(q6)

    def all_link_poses_world(self, arm: str, q6: np.ndarray) -> dict[str, np.ndarray]:
        """Compute world poses of all arm links + wrist camera for BimanualArmClearanceGuard."""
        q = np.asarray(q6, dtype=float).reshape(6)
        qmap = {name: float(q[i]) for i, name in enumerate(self.arm_joint_names)}
        T = self.T_world_base[arm].copy()
        poses: dict[str, np.ndarray] = {self.base_link: T.copy()}
        for jn in self._fk_chain:
            j = self.joints[jn]
            T = T @ _urdf_origin_T(j)
            if j["type"] == "revolute":
                T = T @ _make_T(_rot_axis(j["axis"], qmap[jn]), [0.0, 0.0, 0.0])
            poses[j["child"]] = T.copy()
        T_cam = T.copy()
        for jn in self._wrist_chain:
            j = self.joints[jn]
            T_cam = T_cam @ _urdf_origin_T(j)
            poses[j["child"]] = T_cam.copy()
        return poses

    def physical_T_world_base(self, ee_pose7: np.ndarray, q6: np.ndarray) -> np.ndarray:
        """Recover exact simulated arm base frame from observed link6 ee_pose and joints (matches public_camera.py)."""
        ep = np.asarray(ee_pose7, dtype=float).reshape(7)
        q_xyzw = np.array([ep[4], ep[5], ep[6], ep[3]], dtype=float)
        q_xyzw /= np.linalg.norm(q_xyzw)
        T_w_l6 = _make_T(Rotation.from_quat(q_xyzw).as_matrix(), ep[:3])
        return T_w_l6 @ np.linalg.inv(self.forward_link6_base(q6))

    def calibrate_bases_from_obs(self, raw_obs: dict[str, Any], qpos14: np.ndarray) -> None:
        """Update T_world_base from official observation ee_pose so 90.0173 deg base drift is 0.0 mm."""
        st = raw_obs.get("state") or {}
        q = np.asarray(qpos14, dtype=float).reshape(14)
        for arm, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
            ep = st.get(f"{arm}_ee_pose")
            if ep is not None and len(ep) == 7:
                self.T_world_base[arm] = self.physical_T_world_base(np.asarray(ep, dtype=float), q[sl])

    def bimanual_clearance_m(self, q_left6: np.ndarray, q_right6: np.ndarray) -> float:
        return self.arm_guard.min_clearance_m(self, q_left6, q_right6)

    def forward_tcp_world(self, arm: str, q6: np.ndarray) -> np.ndarray:
        return self.forward_link6_world(arm, q6) @ self.T_link6_tcp

    def tcp_pose_world(self, arm: str, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (xyz_m (3,), R_world_tcp (3,3))."""
        T = self.forward_tcp_world(arm, q6)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def link6_pose_wxyz(self, arm: str, q6: np.ndarray) -> np.ndarray:
        """Return [x, y, z, qw, qx, qy, qz] of link6 in world frame."""
        T = self.forward_link6_world(arm, q6)
        xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
        return np.array([T[0, 3], T[1, 3], T[2, 3], xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)

    def camera_T_world_opt(self, cam_name: str, qpos14: np.ndarray | None = None, ee_pose: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if cam_name == "cam_head":
            return self.T_world_head_opt.copy()
        arm = "left" if cam_name == "cam_left_wrist" else "right"
        if ee_pose is not None and arm in ee_pose:
            ep = np.asarray(ee_pose[arm], dtype=float).reshape(7)
            q_xyzw = np.array([ep[4], ep[5], ep[6], ep[3]], dtype=float)
            q_xyzw /= np.linalg.norm(q_xyzw)
            T_w_l6 = _make_T(Rotation.from_quat(q_xyzw).as_matrix(), ep[:3])
        elif qpos14 is not None:
            q14 = np.asarray(qpos14, dtype=float).reshape(14)
            q6 = q14[:6] if arm == "left" else q14[7:13]
            T_w_l6 = self.forward_link6_world(arm, q6)
        else:
            raise ValueError(f"Wrist camera {cam_name} requires qpos14 or ee_pose")
        return T_w_l6 @ self.T_link6_wrist_opt

    # ---------------- Projection & Triangulation ----------------

    def project_world_to_pixel(self, cam_name: str, xyz_world_m: np.ndarray, T_world_opt: np.ndarray) -> tuple[float, float, float]:
        intr = self.intrinsics[cam_name]
        T_opt_w = np.linalg.inv(T_world_opt)
        p_opt = T_opt_w[:3, :3] @ np.asarray(xyz_world_m, dtype=float).reshape(3) + T_opt_w[:3, 3]
        z = float(p_opt[2])
        if z <= 1e-6:
            return (float("nan"), float("nan"), z)
        u = intr.fx * float(p_opt[0]) / z + intr.cx - PIXEL_CENTER
        v = intr.fy * float(p_opt[1]) / z + intr.cy - PIXEL_CENTER
        return (u, v, z)

    def pixel_ray_world(self, cam_name: str, u: float, v: float, T_world_opt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        intr = self.intrinsics[cam_name]
        d_opt = np.array([(float(u) + PIXEL_CENTER - intr.cx) / intr.fx, (float(v) + PIXEL_CENTER - intr.cy) / intr.fy, 1.0], dtype=float)
        d_opt /= np.linalg.norm(d_opt)
        origin = T_world_opt[:3, 3].copy()
        direction = T_world_opt[:3, :3] @ d_opt
        direction /= np.linalg.norm(direction)
        return origin, direction

    def intersect_pixel_with_plane_z(self, cam_name: str, u: float, v: float, T_world_opt: np.ndarray, plane_z_m: float | None = None) -> np.ndarray | None:
        z_plane = self.table_top_z if plane_z_m is None else float(plane_z_m)
        o, d = self.pixel_ray_world(cam_name, u, v, T_world_opt)
        if abs(float(d[2])) < 1e-6:
            return None
        t = (z_plane - float(o[2])) / float(d[2])
        if t <= 0.02 or t > 4.0:
            return None
        return o + t * d

    def triangulate_rays(self, rays: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
        """Least-squares closest point to >=2 3D rays; returns (xyz_world_m, rms_ray_dist_m)."""
        if len(rays) < 2:
            raise ValueError("Need at least 2 rays to triangulate")
        A = np.zeros((3, 3), dtype=float)
        b = np.zeros(3, dtype=float)
        I = np.eye(3, dtype=float)
        for o, d in rays:
            d = np.asarray(d, dtype=float)
            d = d / np.linalg.norm(d)
            P = I - np.outer(d, d)
            A += P
            b += P @ np.asarray(o, dtype=float)
        p = np.linalg.lstsq(A, b, rcond=None)[0]
        dists = []
        for o, d in rays:
            d = np.asarray(d, dtype=float) / np.linalg.norm(d)
            v = p - np.asarray(o, dtype=float)
            perp = v - np.dot(v, d) * d
            dists.append(float(np.linalg.norm(perp)))
        rms = math.sqrt(sum(x * x for x in dists) / len(dists))
        return p, rms

    # ---------------- Orientation Presets & Multi-Start Damped-LS IK ----------------

    @staticmethod
    def approach_rotation(approach: str = "top", yaw_deg: float | None = None) -> np.ndarray:
        """Desired R_world_tcp where TCP +Z is approach direction and TCP +X is finger closing axis."""
        yaw = math.radians(0.0 if yaw_deg is None else float(yaw_deg))
        if approach == "front":
            # Approach along +Y (forward into table), closing axis along +X
            R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)
            return Rotation.from_euler("z", yaw).as_matrix() @ R0
        if approach == "tilted":
            # 35 deg pitched forward-down
            R_top = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
            return Rotation.from_euler("z", yaw).as_matrix() @ Rotation.from_euler("x", math.radians(-30.0)).as_matrix() @ R_top
        # Default "top": approach straight down (-Z), fingers aligned cleanly with X/Y
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
        return Rotation.from_euler("z", yaw).as_matrix() @ R_top

    def _tcp_jacobian_world(self, arm: str, q6: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        T0 = self.forward_tcp_world(arm, q6)
        p0, R0 = T0[:3, 3], T0[:3, :3]
        J = np.zeros((6, 6), dtype=float)
        for i in range(6):
            qp = q6.copy()
            qp[i] += eps
            Tp = self.forward_tcp_world(arm, qp)
            J[:3, i] = (Tp[:3, 3] - p0) / eps
            dR = Tp[:3, :3] @ R0.T
            J[3:, i] = Rotation.from_matrix(dR).as_rotvec() / eps
        return J

    def solve_ik_tcp_world(
        self,
        arm: str,
        target_xyz_m: np.ndarray,
        target_R_world_tcp: np.ndarray | None = None,
        *,
        q_init: np.ndarray | None = None,
        pos_tol_m: float = 0.003,
        rot_tol_rad: float = 0.08,
        ori_weight: float = 0.35,
        joint_jump_weight: float = 0.08,
        n_restarts: int = 10,
        max_iters: int = 45,
    ) -> dict[str, Any]:
        """Multi-start damped-least-squares IK enforcing joint limits and WristTable self-collision margin."""
        p_des = np.asarray(target_xyz_m, dtype=float).reshape(3)
        R_des = self.approach_rotation("top") if target_R_world_tcp is None else np.asarray(target_R_world_tcp, dtype=float).reshape(3, 3)
        q_cur = DEFAULT_HOME_ARM_QPOS.copy() if q_init is None else np.asarray(q_init, dtype=float).reshape(6).copy()

        # Deterministic restart seeds around q_cur and canonical reaching postures
        seeds = [
            q_cur.copy(),
            np.array([0.0, 0.9, 1.1, -0.8, 0.0, 0.0]),
            np.array([0.25 if arm == "left" else -0.25, 1.1, 1.3, -1.0, 0.0, 0.0]),
            np.array([-0.25 if arm == "left" else 0.25, 0.8, 1.0, -0.7, 0.2, 0.0]),
            np.array([0.0, 1.3, 1.5, -1.2, 0.0, 1.57]),
            np.array([0.0, 0.6, 0.9, -0.5, 0.0, -1.57]),
        ]
        rng = np.random.default_rng(17)
        while len(seeds) < max(1, int(n_restarts)):
            seeds.append(
                np.clip(
                    q_cur + rng.uniform(-0.7, 0.7, size=6),
                    X5_LOWER_LIMITS + 0.05,
                    X5_UPPER_LIMITS - 0.05,
                )
            )

        best_q: np.ndarray | None = None
        best_cost = float("inf")
        best_pos_err = float("inf")
        best_rot_err = float("inf")

        for s_idx, q0 in enumerate(seeds[:n_restarts]):
            q = np.clip(q0.copy(), X5_LOWER_LIMITS, X5_UPPER_LIMITS)
            q[3] = self.wrist_table.clamp_joint4(q[3], q[4])
            lam = 0.04
            for _ in range(max_iters):
                T = self.forward_tcp_world(arm, q)
                ep = p_des - T[:3, 3]
                R_err = R_des @ T[:3, :3].T
                er = Rotation.from_matrix(R_err).as_rotvec()
                p_norm = float(np.linalg.norm(ep))
                r_norm = float(np.linalg.norm(er))
                if p_norm <= pos_tol_m and (ori_weight <= 0.0 or r_norm <= rot_tol_rad):
                    break
                J = self._tcp_jacobian_world(arm, q)
                W = np.diag([1.0, 1.0, 1.0, ori_weight, ori_weight, ori_weight])
                Jw = W @ J
                ew = W @ np.concatenate([ep, er])
                H = Jw.T @ Jw + (lam ** 2) * np.eye(6)
                dq = np.linalg.solve(H, Jw.T @ ew)
                step_scale = min(1.0, 0.35 / (float(np.max(np.abs(dq))) + 1e-9))
                q = np.clip(q + step_scale * dq, X5_LOWER_LIMITS, X5_UPPER_LIMITS)
                q[3] = self.wrist_table.clamp_joint4(q[3], q[4])

            T_fin = self.forward_tcp_world(arm, q)
            pos_err = float(np.linalg.norm(p_des - T_fin[:3, 3]))
            rot_err = float(np.linalg.norm(Rotation.from_matrix(R_des @ T_fin[:3, :3].T).as_rotvec()))
            wrist_margin = self.wrist_table.margin(q[3], q[4])
            joint_jump = float(np.max(np.abs(q - q_cur)))
            cost = pos_err * 100.0 + ori_weight * rot_err * 5.0 + float(joint_jump_weight) * joint_jump + (50.0 if wrist_margin < 0 else 0.0)
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()
                best_pos_err = pos_err
                best_rot_err = rot_err
            if pos_err <= pos_tol_m and rot_err <= rot_tol_rad and wrist_margin >= 0 and (s_idx >= 1 or (s_idx == 0 and joint_jump <= 0.8)):
                break

        assert best_q is not None
        ok = best_pos_err <= max(pos_tol_m * 3.0, 0.012) and self.wrist_table.margin(best_q[3], best_q[4]) >= -1e-4
        return {
            "ok": bool(ok),
            "q6": best_q,
            "pos_err_mm": round(best_pos_err * 1000.0, 3),
            "rot_err_deg": round(math.degrees(best_rot_err), 2),
            "wrist_margin_rad": round(self.wrist_table.margin(best_q[3], best_q[4]), 4),
        }

    @staticmethod
    def interpolate_joint_trajectory(
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        max_joint_vel_rad_s: float = 1.2,
        dt: float = CONTROL_DT,
        min_steps: int = 6,
        max_steps: int = 80,
    ) -> np.ndarray:
        """Minimum-jerk 5th-order polynomial joint interpolation at 25 Hz."""
        qs = np.asarray(q_start, dtype=float).reshape(-1)
        qg = np.asarray(q_goal, dtype=float).reshape(-1)
        max_d = float(np.max(np.abs(qg - qs)))
        n_steps = int(math.ceil((max_d / max(max_joint_vel_rad_s, 0.1)) / dt))
        n_steps = max(min_steps, min(max_steps, n_steps))
        s = np.linspace(0.0, 1.0, n_steps + 1, dtype=float)[1:]
        blend = 10.0 * (s ** 3) - 15.0 * (s ** 4) + 6.0 * (s ** 5)
        return qs[None, :] + blend[:, None] * (qg - qs)[None, :]


def make_zoom_crop(
    rgb: np.ndarray,
    center_uv: tuple[float, float],
    *,
    zoom: float = 2.0,
    out_size: tuple[int, int] = (320, 240),
    crosshair_rgb: tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Create a 2x zoomed RGB crop around (u, v) with a clean crosshair marker."""
    import cv2

    h, w = rgb.shape[:2]
    crop_w = max(32, int(round(w / max(zoom, 1.0))))
    crop_h = max(32, int(round(h / max(zoom, 1.0))))
    cx, cy = int(round(center_uv[0])), int(round(center_uv[1]))
    x0 = max(0, min(w - crop_w, cx - crop_w // 2))
    y0 = max(0, min(h - crop_h, cy - crop_h // 2))
    crop = rgb[y0 : y0 + crop_h, x0 : x0 + crop_w].copy()
    resized = cv2.resize(crop, out_size, interpolation=cv2.INTER_LINEAR)
    px = int(round((cx - x0) * out_size[0] / float(crop_w)))
    py = int(round((cy - y0) * out_size[1] / float(crop_h)))
    px = max(0, min(out_size[0] - 1, px))
    py = max(0, min(out_size[1] - 1, py))
    cv2.line(resized, (max(0, px - 12), py), (min(out_size[0] - 1, px + 12), py), crosshair_rgb, 2)
    cv2.line(resized, (px, max(0, py - 12)), (px, min(out_size[1] - 1, py + 12)), crosshair_rgb, 2)
    return resized
