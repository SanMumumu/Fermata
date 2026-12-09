"""Objective robot embodiment configuration loader & hardware normalization utilities.

Strictly isolates physical robot & public sensor I/O (DoFs, joint names, cameras, calibration reader,
workspace envelope, gripper normalization, canonical home_qpos, and System 1 backbone wrappers).
Rejects any per-task or per-benchmark hyperparameter keys at load time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from fermata import DEFAULT_HYPERPARAMS_PATH, EMBODIMENTS_DIR
from fermata.paths import expand_env_path

ALLOWED_EMBODIMENT_TOP_KEYS = frozenset(
    {
        "embodiment_id",
        "supported_benchmarks",
        "arms",
        "dof_total",
        "action_dim",
        "action_chunk_size",
        "control_hz",
        "joint_names",
        "joint_indices",
        "cameras",
        "workspace_bounds_mm",
        "gripper",
        "home_qpos",
        "short_budget_skip_home_steps",
        "default_burst_steps",
        "system1_backbones",
    }
)

FORBIDDEN_EMBODIMENT_TUNING_KEYS = frozenset(
    {
        "sft_lr",
        "grpo_lr",
        "beta_kl",
        "lora_rank",
        "lora_alpha",
        "task_weights",
        "task_prompts",
        "task_hints",
        "custom_primitives",
        "headline_lambda",
    }
)


@dataclass(frozen=True)
class WristCameraSpec:
    arm: str
    name: str
    stereo_baseline_mm: float
    default_hover_dist_mm: float


@dataclass(frozen=True)
class CameraSpec:
    global_cameras: tuple[str, ...]
    wrist_cameras: dict[str, WristCameraSpec]
    image_size_hw: tuple[int, int]
    calibration_reader: str

    @property
    def ordered_camera_names(self) -> tuple[str, ...]:
        names = list(self.global_cameras)
        for arm in sorted(self.wrist_cameras.keys()):
            names.append(self.wrist_cameras[arm].name)
        return tuple(names)


@dataclass(frozen=True)
class WorkspaceEnvelope:
    x_min_max: tuple[float, float]
    y_min_max: tuple[float, float]
    z_min_max: tuple[float, float]
    table_z_mm: float
    safe_center_xy_mm: tuple[float, float]

    def clamp_xyz_mm(self, xyz_mm: list[float] | np.ndarray) -> list[float]:
        arr = np.asarray(xyz_mm, dtype=float).reshape(3)
        return [
            round(float(np.clip(arr[0], self.x_min_max[0], self.x_min_max[1])), 1),
            round(float(np.clip(arr[1], self.y_min_max[0], self.y_min_max[1])), 1),
            round(float(np.clip(arr[2], self.z_min_max[0], self.z_min_max[1])), 1),
        ]

    def contains_xyz_mm(self, xyz_mm: list[float] | np.ndarray, margin_mm: float = 0.0) -> bool:
        x, y, z = [float(v) for v in np.asarray(xyz_mm, dtype=float).reshape(3)]
        return (
            (self.x_min_max[0] - margin_mm <= x <= self.x_min_max[1] + margin_mm)
            and (self.y_min_max[0] - margin_mm <= y <= self.y_min_max[1] + margin_mm)
            and (self.z_min_max[0] - margin_mm <= z <= self.z_min_max[1] + margin_mm)
        )


@dataclass(frozen=True)
class GripperSpec:
    raw_open: float
    raw_close: float
    holding_norm_min: float
    holding_norm_max: float
    idle_open_threshold: float
    action_open_val: float
    action_close_val: float

    def normalize(self, raw_val: float) -> float:
        span = float(self.raw_open - self.raw_close)
        if abs(span) < 1e-9:
            return float(np.clip(raw_val, 0.0, 1.0))
        return float(np.clip((float(raw_val) - self.raw_close) / span, 0.0, 1.0))

    def is_holding(self, norm_aperture: float) -> bool:
        ap = float(norm_aperture)
        return bool(self.holding_norm_min < ap < self.holding_norm_max)

    def needs_idle_auto_open(self, norm_aperture: float) -> bool:
        """True if arm is NOT holding an object yet its gripper is closed/partially shut (< idle_open_threshold)."""
        ap = float(norm_aperture)
        return (not self.is_holding(ap)) and (ap < self.idle_open_threshold)


@dataclass(frozen=True)
class BackboneBinding:
    key: str
    family: str
    checkpoint_path: str
    unnorm_key: str
    hidden_dim: int
    query_tokens: int
    checkpoint_sha256: str | None = None
    #: flow-matching heads (PI) must draw their initial noise from the blake2b rolling-noise scope
    rolling_noise: bool = False
    #: (H, W) the release was trained / officially evaluated at; images are resized before inference
    image_size: tuple[int, int] | None = None
    #: whether the release consumes a proprioceptive ``state`` input (official LIBERO clients send none)
    pass_state: bool = True


@dataclass(frozen=True)
class EmbodimentConfig:
    embodiment_id: str
    supported_benchmarks: tuple[str, ...]
    arms: tuple[str, ...]
    dof_total: int
    action_dim: int
    action_chunk_size: int
    control_hz: float
    joint_names: dict[str, tuple[str, ...]]
    joint_indices: dict[str, Any]
    cameras: CameraSpec
    workspace: WorkspaceEnvelope
    gripper: GripperSpec
    home_qpos: tuple[float, ...]
    short_budget_skip_home_steps: int
    default_burst_steps: int
    default_backbone_key: str
    backbone_bindings: dict[str, BackboneBinding]

    @property
    def is_bimanual(self) -> bool:
        return len(self.arms) >= 2

    def resolve_arm(self, arm: str | None) -> str:
        if arm is None or arm == "auto":
            return self.arms[0]
        if arm in self.arms:
            return arm
        if len(self.arms) == 1 and arm in ("left", "right", "single"):
            return self.arms[0]
        raise ValueError(f"Unsupported arm {arm!r} for embodiment {self.embodiment_id!r} (valid={self.arms})")

    def wrist_camera_for_arm(self, arm: str) -> WristCameraSpec:
        resolved = self.resolve_arm(arm)
        if resolved not in self.cameras.wrist_cameras:
            raise KeyError(f"No wrist camera configured for arm {resolved!r} in {self.embodiment_id!r}")
        return self.cameras.wrist_cameras[resolved]

    def get_backbone_binding(self, key: str | None = None) -> BackboneBinding:
        use_key = self.default_backbone_key if key is None else key
        if use_key not in self.backbone_bindings:
            raise KeyError(f"Backbone {use_key!r} not configured for {self.embodiment_id!r}")
        return self.backbone_bindings[use_key]

    def gripper_joint_indices(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for arm in self.arms:
            k = f"{arm}_gripper"
            if k in self.joint_indices:
                out[arm] = int(self.joint_indices[k])
        return out


def load_shared_hyperparams(path: Path | str = DEFAULT_HYPERPARAMS_PATH) -> dict[str, Any]:
    """Load the single global hyperparameter file shared identically across ALL benchmarks."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid hyperparams YAML at {p}")
    return data


def load_embodiment_config(name_or_path: str | Path) -> EmbodimentConfig:
    """Load and strictly validate a hardware-only embodiment YAML config."""
    p = Path(name_or_path)
    if not p.is_file():
        cand = EMBODIMENTS_DIR / (str(name_or_path) if str(name_or_path).endswith(".yaml") else f"{name_or_path}.yaml")
        if cand.is_file():
            p = cand
        else:
            raise FileNotFoundError(f"Embodiment config not found: {name_or_path}")

    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Embodiment YAML must be a mapping: {p}")

    # Enforce zero per-benchmark hyperparameter / per-task hack contract on YAML keys
    bad_tuning = set(raw.keys()) & FORBIDDEN_EMBODIMENT_TUNING_KEYS
    if bad_tuning:
        raise ValueError(f"Forbidden algorithm/task tuning keys in embodiment YAML {p}: {sorted(bad_tuning)}")
    unknown = set(raw.keys()) - ALLOWED_EMBODIMENT_TOP_KEYS
    if unknown:
        raise ValueError(f"Unexpected non-hardware keys in embodiment YAML {p}: {sorted(unknown)}")

    arms = tuple(str(a) for a in raw["arms"])
    cam_raw = raw["cameras"]
    wrist_map: dict[str, WristCameraSpec] = {}
    for arm, wcfg in cam_raw["wrist_cameras"].items():
        wrist_map[str(arm)] = WristCameraSpec(
            arm=str(arm),
            name=str(wcfg["name"]),
            stereo_baseline_mm=float(wcfg["stereo_baseline_mm"]),
            default_hover_dist_mm=float(wcfg["default_hover_dist_mm"]),
        )
    cam_spec = CameraSpec(
        global_cameras=tuple(str(c) for c in cam_raw["global_cameras"]),
        wrist_cameras=wrist_map,
        image_size_hw=(int(cam_raw["image_size_hw"][0]), int(cam_raw["image_size_hw"][1])),
        calibration_reader=str(cam_raw["calibration_reader"]),
    )

    ws_raw = raw["workspace_bounds_mm"]
    workspace = WorkspaceEnvelope(
        x_min_max=(float(ws_raw["x_min_max"][0]), float(ws_raw["x_min_max"][1])),
        y_min_max=(float(ws_raw["y_min_max"][0]), float(ws_raw["y_min_max"][1])),
        z_min_max=(float(ws_raw["z_min_max"][0]), float(ws_raw["z_min_max"][1])),
        table_z_mm=float(ws_raw["table_z_mm"]),
        safe_center_xy_mm=(float(ws_raw["safe_center_xy_mm"][0]), float(ws_raw["safe_center_xy_mm"][1])),
    )

    g_raw = raw["gripper"]
    gripper = GripperSpec(
        raw_open=float(g_raw["raw_open"]),
        raw_close=float(g_raw["raw_close"]),
        holding_norm_min=float(g_raw["holding_norm_min"]),
        holding_norm_max=float(g_raw["holding_norm_max"]),
        idle_open_threshold=float(g_raw["idle_open_threshold"]),
        action_open_val=float(g_raw["action_open_val"]),
        action_close_val=float(g_raw["action_close_val"]),
    )

    bb_raw = raw["system1_backbones"]
    bindings: dict[str, BackboneBinding] = {}
    for k, bcfg in bb_raw["bindings"].items():
        bindings[str(k)] = BackboneBinding(
            key=str(k),
            family=str(bcfg["family"]),
            checkpoint_path=str(expand_env_path(bcfg["checkpoint_path"])),
            unnorm_key=str(bcfg["unnorm_key"]),
            hidden_dim=int(bcfg["hidden_dim"]),
            query_tokens=int(bcfg["query_tokens"]),
            checkpoint_sha256=bcfg.get("checkpoint_sha256"),
            rolling_noise=bool(bcfg.get("rolling_noise", False)),
            image_size=tuple(int(v) for v in bcfg["image_size"]) if bcfg.get("image_size") else None,
            pass_state=bool(bcfg.get("pass_state", True)),
        )

    home_q = tuple(float(x) for x in raw["home_qpos"])
    dof_total = int(raw["dof_total"])
    if len(home_q) != dof_total:
        raise ValueError(f"home_qpos length ({len(home_q)}) != dof_total ({dof_total}) in {p}")

    return EmbodimentConfig(
        embodiment_id=str(raw["embodiment_id"]),
        supported_benchmarks=tuple(str(b) for b in raw["supported_benchmarks"]),
        arms=arms,
        dof_total=dof_total,
        action_dim=int(raw["action_dim"]),
        action_chunk_size=int(raw["action_chunk_size"]),
        control_hz=float(raw["control_hz"]),
        joint_names={str(k): tuple(str(j) for j in v) for k, v in raw["joint_names"].items()},
        joint_indices=dict(raw["joint_indices"]),
        cameras=cam_spec,
        workspace=workspace,
        gripper=gripper,
        home_qpos=home_q,
        short_budget_skip_home_steps=int(raw["short_budget_skip_home_steps"]),
        default_burst_steps=int(raw["default_burst_steps"]),
        default_backbone_key=str(bb_raw["default"]),
        backbone_bindings=bindings,
    )


def list_embodiment_configs() -> dict[str, EmbodimentConfig]:
    """Load all embodiment YAMLs under configs/embodiments/."""
    out: dict[str, EmbodimentConfig] = {}
    for p in sorted(EMBODIMENTS_DIR.glob("*.yaml")):
        cfg = load_embodiment_config(p)
        out[cfg.embodiment_id] = cfg
    return out
