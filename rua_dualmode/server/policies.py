"""Policy factories used by ``benchmarks`` (``--policy module:factory``).

Every factory returns an object with ``act(obs)``, ``agent(obs, signal)`` and ``close()``
operating on :class:`benchmarks.common.adapter.PublicObservation`.  Both modes share **one**
backbone instance: ACT runs inside ``disable_adapter()`` (bit-identical to the released VLA,
verified by Gate 0), Agent mode runs with the Code LoRA enabled.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class RoboTwinDualPolicy:
    """Out-of-process server (``rua_dualmode.server.dual_policy_worker``) for RoboTwin 2.0."""

    def __init__(self, checkpoint: str | Path, adapter: str | Path, log_path: str | Path | None = None,
                 harness_version: str = "v2_3") -> None:
        from rua_dualmode.server.dual_policy_rpc import DualPolicy

        log_path = log_path or Path(tempfile.mkdtemp(prefix="rua_policy_")) / "policy.log"
        self.client = DualPolicy(checkpoint, adapter, log_path)
        self.harness_version = harness_version

    def act(self, obs) -> np.ndarray:
        return np.asarray(self.client.predict(obs.images, obs.instruction)["actions"], dtype=np.float32)

    def agent(self, obs, signal: dict[str, Any]) -> dict[str, Any]:
        robot = obs.extra.get("harness_snapshot", {}).get("robot") or {"qpos": np.asarray(obs.qpos).tolist()}
        result = self.client.generate(obs.images, obs.instruction, robot, signal)
        if isinstance(result, dict) and "calls" in result:
            return result
        text = result.get("text") if isinstance(result, dict) else str(result)
        return {"raw": text or ""}

    def close(self) -> None:
        self.client.close()


def robotwin_dual_policy(checkpoint=None, adapter=None, **kw) -> RoboTwinDualPolicy:
    if checkpoint is None or adapter is None:
        raise SystemExit("RoboTwin dual-mode policy needs --checkpoint and --adapter")
    return RoboTwinDualPolicy(checkpoint, adapter, **kw)


class LiberoDualPolicy:
    """In-process StarVLA (Qwen-VL + action head) with a PEFT Code LoRA for single-arm LIBERO suites.

    ``checkpoint`` is a StarVLA LIBERO release ``.../checkpoints/steps_<N>_pytorch_model.pt``;
    ``base_vlm`` defaults to ``$CHECKPOINT_DIR/Qwen3-VL-4B-Instruct``.
    """

    TOOLS = ("move", "move_to", "gripper", "grasp_3d", "place_3d", "nudge_3d", "observe", "verify", "return_act")

    def __init__(self, checkpoint: str | Path, adapter: str | Path | None, base_vlm: str | Path | None = None,
                 max_new_tokens: int = 256) -> None:
        import torch
        from deployment.model_server.policy_wrapper import PolicyServerWrapper
        from peft import PeftModel

        from rua_dualmode.paths import CHECKPOINT_DIR

        base_vlm = base_vlm or os.environ.get("RUA_BASE_VLM", str(CHECKPOINT_DIR / "Qwen3-VL-4B-Instruct"))
        self.native = PolicyServerWrapper(str(checkpoint), use_bf16=True,
                                          config_overrides=[f"framework.qwenvl.base_vlm={base_vlm}"])
        self.framework = self.native._framework
        self.vlm = self.framework.qwen_vl_interface
        self.framework.requires_grad_(False)
        self.has_adapter = adapter is not None
        if self.has_adapter:
            self.vlm.model = PeftModel.from_pretrained(self.vlm.model, str(adapter), is_trainable=False)
        self.max_new_tokens = max_new_tokens
        self.torch = torch

    def _example(self, obs) -> dict[str, Any]:
        from PIL import Image

        imgs = [Image.fromarray(np.asarray(v, dtype=np.uint8)) for v in obs.images.values()]
        return {"image": imgs, "lang": obs.instruction, "state": np.asarray(obs.qpos, dtype=np.float32)}

    def act(self, obs) -> np.ndarray:
        from contextlib import nullcontext

        gate = self.vlm.model.disable_adapter() if self.has_adapter else nullcontext()
        with self.torch.inference_mode(), gate:
            out = self.native.predict_action(examples=[self._example(obs)], do_sample=False,
                                             use_ddim=True, num_ddim_steps=10)["actions"]
        return np.asarray(out[0], dtype=np.float32)

    def agent(self, obs, signal: dict[str, Any]) -> dict[str, Any]:
        from PIL import Image

        system = ("You are a single-arm manipulation recovery agent. Respond with JSON "
                  "{\"reasoning\": str, \"calls\": [...]} using tools " + ", ".join(self.TOOLS) +
                  ". Coordinates are world millimetres. Call return_act when ACT can resume.")
        content = [{"type": "image", "image": Image.fromarray(np.asarray(v, dtype=np.uint8)).convert("RGB")}
                   for v in obs.images.values()]
        state = {"qpos": np.asarray(obs.qpos).round(4).tolist(),
                 "ee_xyz_mm": {k: (np.asarray(v) * 1000).round(1).tolist() for k, v in obs.ee_xyz_m.items()},
                 "gripper": obs.gripper, "monitor": signal.get("reason")}
        content.append({"type": "text", "text": "Measured robot state: " + json.dumps(state)})
        content.append({"type": "text", "text": obs.instruction})
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
        proc = self.vlm.processor
        feats = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt").to(self.vlm.model.device)
        with self.torch.inference_mode():
            out = self.vlm.model.generate(**feats, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = proc.batch_decode(out[:, feats.input_ids.shape[-1]:], skip_special_tokens=True)[0]
        try:
            start, end = text.index("{"), text.rindex("}") + 1
            decision = json.loads(text[start:end])
            decision["calls"] = [c for c in decision.get("calls", []) if c.get("tool") in self.TOOLS][:3]
            decision["raw"] = text
            return decision
        except (ValueError, json.JSONDecodeError):
            return {"raw": text, "calls": [], "parse_error": True}

    def close(self) -> None:
        pass


def libero_dual_policy(checkpoint=None, adapter=None, **kw) -> LiberoDualPolicy:
    if checkpoint is None:
        raise SystemExit("LIBERO dual-mode policy needs --checkpoint (adapter optional for ACT-only)")
    return LiberoDualPolicy(checkpoint, adapter, **kw)
