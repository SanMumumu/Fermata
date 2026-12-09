"""Unified Dual-Mode Runtime Policy Factories for `fermata`.

Provides zero per-benchmark tuning policy factories consumed by `benchmarks/libero_pro`,
`benchmarks/libero_plus`, `benchmarks/robotwin`, and RoboDojo runners:
  - `libero_unified_policy`   (`configs/embodiments/franka_libero.yaml`)
  - `robotwin_unified_policy` (`configs/embodiments/aloha_robotwin.yaml`)
  - `robodojo_unified_policy` (`configs/embodiments/arx_robodojo.yaml`)

All policies share ONE backbone, ONE `configs/default_hyperparams.yaml`, ONE 8-tool schema,
and ONE `HierarchicalMemoryState` h_t = [S_t; F_t; R_t] (K=3), while enforcing bit-exact 0.0
zero-drift `disable_adapter()` gating in System 1 ACT mode.
"""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
from typing import Any

import numpy as np

from fermata.backbones import create_backbone_adapter
from fermata.core.memory import HierarchicalMemoryState, format_unified_lite_harness
from fermata.core.tools import parse_and_validate_unified_decision
from fermata.core.rolling_noise import rolling_noise_scope
from fermata.embodiment import EmbodimentConfig, load_embodiment_config, load_shared_hyperparams
from fermata.paths import checkpoint_dir


def resolve_unnorm_key(preferred: str | None, available: list[str]) -> str | None:
    """Pick the dataset-statistics key used to un-normalize actions.

    ``preferred`` (from the embodiment binding) wins when the checkpoint has it; a single-key checkpoint
    falls back to its only key (what the official StarVLA clients do); otherwise fail loudly.
    """
    if not available:
        return preferred
    if preferred in available:
        return preferred
    if len(available) == 1:
        return available[0]
    raise ValueError(f"unnorm_key {preferred!r} not in checkpoint statistics {available}; fix the embodiment binding")


def resolve_checkpoint_file(path: str | Path) -> str:
    """A release directory resolves to its newest ``checkpoints/steps_*_pytorch_model.pt``."""
    p = Path(str(path)).expanduser()
    if not p.is_dir():
        return str(p)
    cands = sorted(
        list(p.glob("checkpoints/steps_*_pytorch_model.pt")) + list(p.glob("steps_*_pytorch_model.pt")),
        key=lambda c: int("".join(ch for ch in c.name.split("_")[1] if ch.isdigit()) or 0),
    )
    if not cands:
        raise FileNotFoundError(f"No steps_*_pytorch_model.pt checkpoint found under {p}")
    return str(cands[-1])


class UnifiedDualModePolicy:
    """Single-backbone dual-mode policy driven exclusively by EmbodimentConfig + default_hyperparams.yaml."""

    def __init__(
        self,
        *,
        embodiment: str | EmbodimentConfig = "franka_libero",
        backbone_key: str | None = None,
        checkpoint: str | Path | None = None,
        adapter: str | Path | None = None,
        base_vlm: str | Path | None = None,
        max_new_tokens: int = 320,
    ) -> None:
        import torch
        from deployment.model_server.policy_wrapper import PolicyServerWrapper
        from peft import PeftModel

        self.embodiment = embodiment if isinstance(embodiment, EmbodimentConfig) else load_embodiment_config(embodiment)
        self.hyperparams = load_shared_hyperparams()
        self.binding = self.embodiment.get_backbone_binding(backbone_key)
        self.backbone_adapter = create_backbone_adapter(self.binding)

        ckpt_path = resolve_checkpoint_file(checkpoint if checkpoint is not None else self.binding.checkpoint_path)
        vlm_path = str(base_vlm) if base_vlm is not None else os.environ.get(
            "FERMATA_BASE_VLM", str(checkpoint_dir() / "Qwen3-VL-4B-Instruct")
        )
        self.native = PolicyServerWrapper(
            ckpt_path,
            use_bf16=True,
            config_overrides=[f"framework.qwenvl.base_vlm={vlm_path}"],
        )
        self.unnorm_key = resolve_unnorm_key(
            self.binding.unnorm_key, list(getattr(self.native, "_available_unnorm_keys", []) or [])
        )
        self.framework = self.native._framework
        self.vlm = self.framework.qwen_vl_interface
        self.framework.requires_grad_(False)
        self.has_adapter = adapter is not None
        if self.has_adapter:
            self.vlm.model = PeftModel.from_pretrained(self.vlm.model, str(adapter), is_trainable=False)

        self.max_new_tokens = int(max_new_tokens)
        self.torch = torch
        self._round_idx = 0
        self._last_episode_step = -1
        self.memory = HierarchicalMemoryState(
            recent_window_k=int(self.hyperparams["harness"]["recent_window_k"]),
            max_zoom_crops=int(self.hyperparams["harness"]["max_zoom_crops"]),
        )

    def reset_memory(self) -> None:
        self._round_idx = 0
        self.memory = HierarchicalMemoryState(
            recent_window_k=int(self.hyperparams["harness"]["recent_window_k"]),
            max_zoom_crops=int(self.hyperparams["harness"]["max_zoom_crops"]),
        )

    def _obs_to_example(self, obs: Any) -> dict[str, Any]:
        from PIL import Image

        ordered = [
            Image.fromarray(np.asarray(obs.images[c], dtype=np.uint8))
            for c in self.embodiment.cameras.ordered_camera_names
            if c in obs.images
        ]
        if not ordered:
            ordered = [Image.fromarray(np.asarray(v, dtype=np.uint8)) for v in obs.images.values()]
        if self.binding.image_size is not None:
            h, w = self.binding.image_size
            ordered = [im if im.size == (w, h) else im.resize((w, h), Image.BILINEAR) for im in ordered]
        example: dict[str, Any] = {"image": ordered, "lang": obs.instruction}
        if self.binding.pass_state:
            example["state"] = np.asarray(obs.qpos, dtype=np.float32)
        return example

    def _obs_to_robot_state(self, obs: Any) -> dict[str, Any]:
        state: dict[str, Any] = {}
        ee_map = getattr(obs, "ee_xyz_m", {}) or {}
        grip_map = getattr(obs, "gripper", {}) or {}
        for arm in self.embodiment.arms:
            g_val = grip_map.get(arm, grip_map.get("arm", 1.0))
            state[f"{arm}_gripper_norm"] = round(float(np.clip(g_val, 0.0, 1.0)), 4)
            ee_val = ee_map.get(arm, ee_map.get("arm"))
            if ee_val is not None:
                state[f"{arm}_ee_xyz_mm"] = [round(float(v * 1000.0), 1) for v in np.asarray(ee_val)[:3]]
        return state

    def act(self, obs: Any) -> np.ndarray:
        """System 1 ACT mode: strictly disables LoRA adapters for exact 0.0 drift."""
        step_now = int(getattr(obs, "step", 0))
        if step_now < self._last_episode_step:
            self.reset_memory()
        self._last_episode_step = step_now

        gate = self.backbone_adapter.act_mode(self.vlm.model) if self.has_adapter else nullcontext()
        noise = nullcontext()
        if self.binding.rolling_noise:
            extra = getattr(obs, "extra", None) or {}
            episode_key = str(extra.get("episode_key") or getattr(obs, "instruction", ""))
            noise = rolling_noise_scope(episode_key, 0, step_now)
        with self.torch.inference_mode(), gate, noise:
            out = self.native.predict_action(
                examples=[self._obs_to_example(obs)],
                unnorm_key=self.unnorm_key,
                do_sample=False,
                use_ddim=True,
                num_ddim_steps=10,
            )["actions"]
        return np.asarray(out[0], dtype=np.float32)

    def agent(self, obs: Any, signal: dict[str, Any]) -> dict[str, Any]:
        """System 2 Agent mode: unified LiteHarness h_t=[S_t;F_t;R_t] (K=3) + strict 8-tool JSON output."""
        from PIL import Image

        robot_state = self._obs_to_robot_state(obs)
        live_imgs = {k: np.asarray(v, dtype=np.uint8) for k, v in (obs.images or {}).items()}
        sys_prompt, ordered_imgs, user_prompt = format_unified_lite_harness(
            obs.instruction,
            self.embodiment,
            robot_state,
            live_imgs,
            self.memory,
            allow_handoff=True,
            round_index=self._round_idx,
            remaining_steps=int(signal.get("remaining_steps", 150)),
            remaining_decisions=max(1, int(self.hyperparams["harness"]["max_decisions"]) - self._round_idx),
        )
        content: list[dict[str, Any]] = [
            {"type": "image", "image": Image.fromarray(img).convert("RGB")} for img in ordered_imgs
        ]
        content.append({"type": "text", "text": user_prompt})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {"role": "user", "content": content},
        ]
        proc = self.vlm.processor
        feats = proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.vlm.model.device)
        with self.torch.inference_mode():
            out = self.vlm.model.generate(**feats, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = proc.batch_decode(out[:, feats.input_ids.shape[-1] :], skip_special_tokens=True)[0]
        try:
            decision = parse_and_validate_unified_decision(text, self.embodiment, allow_handoff=True)
            decision["raw"] = text
            self.memory.record_round(
                self._round_idx,
                decision["calls"],
                [{"status": "dispatched"}],
                memory_note=decision.get("memory_note", ""),
                global_rgb=live_imgs.get(self.embodiment.cameras.global_cameras[0]),
            )
            self._round_idx += 1
            return decision
        except Exception as exc:
            self.memory.add_failure(f"r{self._round_idx}:parse_error:{type(exc).__name__}")
            self._round_idx += 1
            return {"raw": text, "calls": [], "parse_error": True}

    def close(self) -> None:
        pass


def libero_unified_policy(
    checkpoint: str | Path | None = None,
    adapter: str | Path | None = None,
    **kw: Any,
) -> UnifiedDualModePolicy:
    """Unified zero-tuning policy entry point for LIBERO-Pro and LIBERO-Plus (`franka_libero.yaml`)."""
    return UnifiedDualModePolicy(
        embodiment="franka_libero",
        checkpoint=checkpoint,
        adapter=adapter,
        **kw,
    )


def robotwin_unified_policy(
    checkpoint: str | Path | None = None,
    adapter: str | Path | None = None,
    **kw: Any,
) -> UnifiedDualModePolicy:
    """Unified zero-tuning policy entry point for RoboTwin 2.0 (`aloha_robotwin.yaml`)."""
    return UnifiedDualModePolicy(
        embodiment="aloha_robotwin",
        checkpoint=checkpoint,
        adapter=adapter,
        **kw,
    )


def robodojo_unified_policy(
    checkpoint: str | Path | None = None,
    adapter: str | Path | None = None,
    backbone_key: str | None = None,
    **kw: Any,
) -> UnifiedDualModePolicy:
    """Unified zero-tuning policy entry point for RoboDojo Plan A/B (`arx_robodojo.yaml`)."""
    return UnifiedDualModePolicy(
        embodiment="arx_robodojo",
        backbone_key=backbone_key,
        checkpoint=checkpoint,
        adapter=adapter,
        **kw,
    )
