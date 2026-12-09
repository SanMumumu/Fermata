"""Exact released architecture and training-time action normalization."""
from fermata.paths import CHECKPOINT_DIR, FERMATA_ROOT
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = FERMATA_ROOT
RELEASE = CHECKPOINT_DIR / "Qwen3-VL-OFT-RoboTwin2-All"
CKPT = RELEASE / "checkpoints/steps_140000_pytorch_model.pt"


class ActionCodec:
    def __init__(self, directory=RELEASE):
        from starVLA.dataloader.gr00t_lerobot.transform.state_action import Normalizer
        stats = json.loads((Path(directory) / "dataset_statistics.json").read_text())["new_embodiment"]["action"]
        self.joints = Normalizer("min_max", {k: stats[k][:12] for k in ("min", "max")})
        self.grippers = Normalizer("binary", {}, binary_threshold=0.49)

    def normalize(self, action):
        action = torch.as_tensor(action, dtype=torch.float32)
        return torch.cat([self.joints.forward(action[..., :12]), self.grippers.forward(action[..., 12:])], -1).numpy()

    def unnormalize(self, action):
        action = torch.as_tensor(action, dtype=torch.float32)
        return torch.cat([self.joints.inverse(action[..., :12]), self.grippers.inverse(action[..., 12:])], -1).numpy()


def load_model(checkpoint=CKPT, device="cuda"):
    from starVLA.model.framework.VLM4A.QwenOFT import Qwenvl_OFT
    from starVLA.model.framework.share_tools import apply_config_compat
    checkpoint = Path(checkpoint)
    config = OmegaConf.load(checkpoint.parent.parent / "config.yaml")
    config.framework.qwenvl.base_vlm = str(CHECKPOINT_DIR / "Qwen3-VL-4B-Instruct")
    config.framework.qwenvl.attn_implementation = "sdpa"
    config = apply_config_compat(config, strict=True)
    assert config.framework.name == "QwenOFT"
    assert config.framework.action_model.action_dim == 14
    assert config.framework.action_model.action_horizon == 50
    assert config.datasets.vla_data.action_mode == "abs"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    assert state["action_model.model.fc1.weight"].shape == (5120, 2560)
    assert state["action_model.model.fc2.weight"].shape == (14, 5120)
    model = Qwenvl_OFT(config)
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    model.to(device)
    model.eval()
    # The released head is FP32 while the Qwen backbone runs BF16. Preserve
    # both stored dtypes and cast at their interface (no head architecture change).
    predict = model.action_model.predict_action
    model.action_model.predict_action = lambda q: predict(q.to(next(model.action_model.parameters()).dtype))
    model.norm_stats = json.loads((checkpoint.parent.parent / "dataset_statistics.json").read_text())
    return model, {"checkpoint": str(checkpoint), "strict_load": True,
                   "parameter_count": sum(p.numel() for p in model.parameters()),
                   "head_parameter_count": sum(p.numel() for p in model.action_model.parameters()),
                   "head_class": type(model.action_model).__name__, "action_horizon": 50,
                   "action_dim": 14, "backbone_dtype": str(next(model.qwen_vl_interface.parameters()).dtype),
                   "head_dtype": str(next(model.action_model.parameters()).dtype)}
