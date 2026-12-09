"""Public controller/observation wire format. The host owns raw simulator dictionaries."""

from dataclasses import dataclass
import base64

import numpy as np

SHAPE = (256, 256, 3)


def rgb(value):
    a = np.asarray(value)
    if a.shape != SHAPE or a.dtype != np.uint8:
        raise ValueError("Expected uint8 256x256 RGB from the Plus wrapper")
    return np.ascontiguousarray(a)


def wire_image(view):
    return base64.b64encode(rgb(view)).decode("ascii")


def decode_image(encoded):
    if not isinstance(encoded, str) or len(encoded) != 256 * 256 * 4:
        raise ValueError("Invalid RGB payload length")
    return np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8).reshape(SHAPE)


def native_chunk(value):
    values = np.asarray(value)
    if values.dtype.kind not in "iuf":
        raise ValueError("Expected numeric native actions")
    chunk = values.astype(np.float32, copy=False)
    if chunk.shape != (8, 7) or not np.isfinite(chunk).all() or not np.isin(chunk[:, 6], [-1, 1]).all():
        raise ValueError("Expected finite native 8x7 OSC_POSE actions with a signed gripper")
    return chunk


@dataclass(frozen=True)
class Observation:
    agentview: np.ndarray
    wrist: np.ndarray
    proprio: np.ndarray
    instruction: str

    def __post_init__(self):
        rgb(self.agentview)
        rgb(self.wrist)
        if np.shape(self.proprio) != (8,) or not np.isfinite(self.proprio).all():
            raise ValueError("Expected measured 8D proprioception")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("Missing current task instruction")

    @classmethod
    def from_raw(cls, raw, instruction):
        q = np.asarray(raw["robot0_eef_quat"], dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all():
            raise ValueError("Invalid EEF quaternion")
        w = np.clip(q[3], -1, 1)
        den = np.sqrt(1 - w * w)
        aa = np.zeros(3) if np.isclose(den, 0) else q[:3] * 2 * np.arccos(w) / den
        state = np.concatenate([raw["robot0_eef_pos"], aa, raw["robot0_gripper_qpos"]])
        return cls(
            *(rgb(raw[name][::-1, ::-1]) for name in ("agentview_image", "robot0_eye_in_hand_image")),
            state,
            instruction,
        )

    def public(self):
        return {"agentview": self.agentview, "wrist": self.wrist, "proprio": self.proprio}

    def wire(self):
        return {
            "rgb": [wire_image(a) for a in (self.agentview, self.wrist)],
            "proprio": self.proprio.tolist(),
            "instruction": self.instruction,
        }

    @classmethod
    def from_wire(cls, data):
        if set(data) != {"rgb", "proprio", "instruction"} or len(data["rgb"]) != 2:
            raise ValueError("Invalid public observation fields")
        views = [decode_image(s) for s in data["rgb"]]
        return cls(*views, np.asarray(data["proprio"], dtype=float), data["instruction"])

    def policy_obs(self):
        return {
            "images": {"agentview": self.agentview, "wrist": self.wrist},
            "task_description": self.instruction,
        }

    def tool_views(self):
        # CaPtain projects calibrated pixels into top-left RGB-D, a horizontal flip of the OFT view.
        return [np.ascontiguousarray(a[:, ::-1]) for a in (self.agentview, self.wrist)]
