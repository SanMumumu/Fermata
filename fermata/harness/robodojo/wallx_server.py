"""Plan B DualModeWallXServer Skeleton: Single-Checkpoint Dual-Mode (ACT Flow + Code LoRA) for RoboDojo.

Architecture:
- Loads `$CHECKPOINT_DIR/robodojo/plan_b_wall_oss/checkpoint` (or `$WALLX_CHECKPOINT`) ONCE via
  `wall_x.serving.robodojo` (`WallXRoboDojoPolicy` or `KeyframeMemoryRoboDojoPolicy`).
- Attaches VLM-only `code_lora` adapter onto the underlying `Qwen3_5ForConditionalGeneration` (excluding all
  `*_action*`, `*action_expert*`, `*action_preprocessor*`, and `*refiner*` modules).
- System 1 ACT WebSocket (`--ws-port`, default 21400): wraps `update_obs`/`get_action` in `wallx_act_mode()`
  (`disable_adapter()`) so 32-step EE-pose Flow-Matching + 4-loop Residual Refiner + KeyframeMemory runs with
  strict 0.0 numerical drift vs the SOTA 63.65% base checkpoint.
- System 2 Code HTTP (`--http-port`, default 21410, `GET /health` & `POST /decide_code`): enters `wallx_code_mode()`
  and runs `vlm.generate(do_sample=False, max_new_tokens=384)` over native 640x480 / 448x448 RGB + LiteHarness
  `[S_t; F_t; R_t]` JSON prompts, validating output against `parse_and_validate_decision`.

Ready to launch immediately in `wallx_robodojo` virtualenv after Plan A evaluation completes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from PIL import Image

from fermata.paths import checkpoint_dir

from fermata.harness.robodojo.lora_targets import (
    attach_or_load_code_lora,
    wallx_act_mode,
    wallx_code_mode,
)
from fermata.harness.robodojo.protocol_base import parse_and_validate_decision

DEFAULT_WALLX_CKPT = Path(os.environ.get("WALLX_CHECKPOINT", str(checkpoint_dir() / "robodojo/plan_b_wall_oss/checkpoint"))).expanduser()
DEFAULT_WALLX_PROCESSOR = Path(os.environ.get("WALLX_PROCESSOR", str(checkpoint_dir() / "robodojo/plan_b_wall_oss/assets/processor"))).expanduser()


def _unwrap_wallx_base_vlm(vlm_model: Any) -> Any:
    """Return underlying Qwen3_5_VLAForConditionalGeneration while keeping PEFT adapters active inside submodules."""
    cur = vlm_model
    for _ in range(6):
        if hasattr(cur, "module"):
            cur = cur.module
            continue
        if hasattr(cur, "get_base_model"):
            nxt = cur.get_base_model()
            if nxt is not cur:
                cur = nxt
                continue
        if (
            hasattr(cur, "lm_head")
            and hasattr(cur, "model")
            and hasattr(cur.model, "language_model")
            and hasattr(cur.model, "visual")
        ):
            return cur
        if hasattr(cur, "base_model") and hasattr(cur.base_model, "model") and cur.base_model.model is not cur:
            cur = cur.base_model.model
            continue
        break
    return cur


def _json_object_balanced(text: str) -> bool:
    """Return True as soon as a top-level `{...}` JSON object closes (ignoring braces inside quoted strings)."""
    depth = 0
    started = False
    in_str = False
    esc = False
    for ch in text:
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
            started = True
        elif ch == "}":
            depth -= 1
            if started and depth == 0:
                return True
    return False


def fast_greedy_generate_wallx(
    vlm_model: Any,
    inputs: dict[str, Any],
    *,
    max_new_tokens: int = 384,
    eos_token_id: int | list[int] | None = None,
    tokenizer: Any = None,
    stop_on_json: bool = False,
) -> Any:
    """O(1)-per-token cached greedy decoder for Wall-OSS Qwen3.5 VLA (System 2 Code mode ONLY).

    Eliminates three bottlenecks in HF `vlm.generate()` on `Qwen3_5_VLAForConditionalGeneration`:
    1. Explicitly constructs `Qwen3_5DynamicCache(config.text_config)` so all 24 GatedDeltaNet layers
       enter `use_precomputed_states=True` (`fused_recurrent_gated_delta_rule` Triton kernel) and all
       8 full-attention layers use cached K/V.
    2. Calls `language_model(...)` directly on decode steps `1..T` (bypassing FSDP dummy 24-block ViT
       and `compute_loss`, while preserving 100% of active PEFT `code_lora` layers inside `language_model`).
    3. Optionally halts immediately once a top-level JSON object `{...}` closes.
    Produces token-for-token identical greedy output to `vlm.generate(do_sample=False)` with 0.0 effect on System 1.
    """
    import torch
    from wall_x.model.qact.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

    vlm_base = _unwrap_wallx_base_vlm(vlm_model)
    input_ids = inputs["input_ids"]
    batch_size, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    device = input_ids.device

    eos_ids: set[int] = set()
    if isinstance(eos_token_id, int):
        eos_ids.add(eos_token_id)
    elif isinstance(eos_token_id, (list, tuple, set)):
        eos_ids.update(int(x) for x in eos_token_id if x is not None)
    cfg_eos = getattr(vlm_base.config, "eos_token_id", None)
    if cfg_eos is None:
        cfg_eos = getattr(getattr(vlm_base.config, "text_config", None), "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in cfg_eos if x is not None)

    attn_mask = inputs.get("attention_mask")
    if attn_mask is None:
        attn_mask = torch.ones((batch_size, prompt_len), dtype=torch.long, device=device)

    cache = Qwen3_5DynamicCache(config=vlm_base.config.text_config)
    vlm_base.model.rope_deltas = None

    # Step 0 (Prefill): run vision tower ONCE (if images present) + full prompt through language_model, skipping compute_loss
    prefill_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "past_key_values": cache,
        "use_cache": True,
    }
    for opt_k in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids"):
        if inputs.get(opt_k) is not None:
            prefill_kwargs[opt_k] = inputs[opt_k]

    prefill_out = vlm_base.model(**prefill_kwargs)
    last_hidden = prefill_out.last_hidden_state[:, -1:, :]
    logits = vlm_base.lm_head(last_hidden)
    next_tok = logits.argmax(dim=-1)  # [B, 1]

    generated: list[torch.Tensor] = [next_tok]
    rope_deltas = vlm_base.model.rope_deltas
    if rope_deltas is None:
        rope_deltas = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
    else:
        rope_deltas = rope_deltas.to(device=device, dtype=torch.long)

    max_toks = max(1, int(max_new_tokens))
    for step_idx in range(1, max_toks):
        if batch_size == 1:
            tok_val = int(next_tok[0, 0].item())
            if tok_val in eos_ids:
                break
            if stop_on_json and tokenizer is not None and step_idx >= 6:
                decoded_so_far = tokenizer.decode(
                    torch.cat(generated, dim=1)[0], skip_special_tokens=True
                )
                if _json_object_balanced(decoded_so_far):
                    break

        past_len = int(cache.get_seq_length())
        cache_pos = torch.tensor([past_len], device=device, dtype=torch.long)
        text_pos = cache_pos.view(1, 1).expand(batch_size, 1)  # [B, 1]
        vision_pos = (text_pos + rope_deltas).unsqueeze(0).expand(3, batch_size, 1)  # [3, B, 1]
        pos_ids = torch.cat([text_pos.unsqueeze(0), vision_pos], dim=0)  # [4, B, 1]
        attn_mask = torch.cat([attn_mask, attn_mask.new_ones((batch_size, 1))], dim=1)

        dec_out = vlm_base.model.language_model(
            input_ids=next_tok,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_pos,
        )
        logits = vlm_base.lm_head(dec_out.last_hidden_state)
        next_tok = logits.argmax(dim=-1)
        generated.append(next_tok)

    return torch.cat([input_ids, *generated], dim=1)


@dataclass
class DualModeWallXConfig:
    checkpoint_path: Path = DEFAULT_WALLX_CKPT
    processor_path: Path = DEFAULT_WALLX_PROCESSOR
    code_lora_path: Path | None = None
    router_pkl_path: Path | None = None
    norm_key: str = "ex_normal"
    model_device: str = "cuda"
    replan_steps: int = 16
    num_inference_timesteps: int = 10
    image_resize: str = "training"
    enable_keyframe_memory: bool = True
    max_new_tokens: int = 384


def compute_future_needed_frames(
    ring_plan: dict[str, Any] | None,
    now: int,
    last_sel_frame: int,
    replan_steps: int = 16,
) -> list[int]:
    """Compute exact union of future frames in `(now, now + replan_steps]` needed by `KeyframeMemoryRoboDojoPolicy`."""
    if not ring_plan:
        return [int(now) + int(replan_steps)]
    from wall_x.serving.keyframe_memory.state import needed_ring_frames

    span = int(ring_plan.get("span", 60))
    sel_stride = int(ring_plan.get("select_stride", 48))
    use_sel = bool(ring_plan.get("selection", True))
    max_ahead = int(now) + span + int(replan_steps)
    needed: set[int] = {int(now) + int(replan_steps)}
    sim_last_sel = int(last_sel_frame)
    m = 1
    while int(now) + m * int(replan_steps) <= max_ahead:
        f_now = int(now) + m * int(replan_steps)
        for fr in needed_ring_frames(ring_plan, f_now, sim_last_sel):
            if int(now) < int(fr) <= int(now) + int(replan_steps):
                needed.add(int(fr))
        if use_sel and (f_now - sim_last_sel >= sel_stride):
            sim_last_sel = f_now
        m += 1
    return sorted(needed)


def make_single_step_kfmem_obs(
    obs: dict[str, Any],
    *,
    task_id: str,
    init_kfmem_state: dict[str, Any],
    context_key: str = "probe_ep",
    sim_frame: int = 0,
) -> dict[str, Any]:
    """Attach a valid `sim_frame=0` `kfmem_client_state_v1` envelope onto a raw RoboDojo obs dict."""
    head_rgb = obs["vision"]["cam_head"]["color"]
    enriched = dict(obs)
    enriched["task_id"] = str(task_id or "unknown_task")
    enriched["sim_frame"] = int(sim_frame)
    enriched["kfmem_history"] = []
    enriched["kfmem_client_state_v1"] = {
        "version": int(init_kfmem_state.get("version", 1)),
        "context_key": str(context_key),
        "prev_sim_frame": init_kfmem_state.get("prev_sim_frame", None),
        "ring": [{"sim_frame": int(sim_frame), "face_view": head_rgb}],
        "mem": [],
        "last_sel_frame": int(init_kfmem_state.get("last_sel_frame", 0)),
        "consec_skip": int(init_kfmem_state.get("consec_skip", 0)),
        "dump_count": int(init_kfmem_state.get("dump_count", 0)),
        "rng_state": init_kfmem_state.get("rng_state"),
        "ring_sparse": False,
    }
    return enriched


def compute_wallx_ee_chunk_kinematics_8d(actions: list[dict[str, Any]], obs_state: dict[str, Any]) -> Any:
    """Compute canonical 8D normalized predicted-chunk kinematics directly from Wall-OSS EE-pose chunk."""
    import numpy as np

    if not actions:
        return np.zeros(8, dtype=np.float32)
    l0 = np.asarray(obs_state["left_ee_pose"], dtype=np.float32).reshape(7)[:3]
    r0 = np.asarray(obs_state["right_ee_pose"], dtype=np.float32).reshape(7)[:3]
    lg0 = float(np.asarray(obs_state["left_ee_joint_state"], dtype=np.float32).reshape(-1)[0])
    rg0 = float(np.asarray(obs_state["right_ee_joint_state"], dtype=np.float32).reshape(-1)[0])

    lp = np.stack([np.asarray(a["left_ee_pose"], dtype=np.float32).reshape(7)[:3] for a in actions], axis=0)
    rp = np.stack([np.asarray(a["right_ee_pose"], dtype=np.float32).reshape(7)[:3] for a in actions], axis=0)
    lg = np.asarray([float(np.asarray(a["left_ee_joint_state"]).reshape(-1)[0]) for a in actions], dtype=np.float32)
    rg = np.asarray([float(np.asarray(a["right_ee_joint_state"]).reshape(-1)[0]) for a in actions], dtype=np.float32)

    ld0 = np.linalg.norm(lp - l0[None, :], axis=1)
    rd0 = np.linalg.norm(rp - r0[None, :], axis=1)
    lstep = np.linalg.norm(np.diff(lp, axis=0), axis=1) if len(lp) > 1 else np.zeros(1, dtype=np.float32)
    rstep = np.linalg.norm(np.diff(rp, axis=0), axis=1) if len(rp) > 1 else np.zeros(1, dtype=np.float32)

    return np.asarray(
        [
            float(np.mean(ld0)) / 0.15,
            float(np.mean(rd0)) / 0.15,
            float(np.max(ld0)) / 0.25,
            float(np.max(rd0)) / 0.25,
            float(np.sum(lstep)) / 0.30,
            float(np.sum(rstep)) / 0.30,
            float(np.max(np.abs(lg - lg0))),
            float(np.max(np.abs(rg - rg0))),
        ],
        dtype=np.float32,
    )


class DualModeWallXEngine:
    """Thread-safe single-model dual-mode engine wrapping WallXRoboDojoPolicy + VLM-only Code LoRA."""

    def __init__(self, cfg: DualModeWallXConfig) -> None:
        self.cfg = cfg
        self._lock = threading.RLock()
        self.policy: Any = None
        self.vlm_model: Any = None
        self.processor: Any = None
        self.code_lora_loaded: bool = False
        self.router: Any = None
        self.endogenous_tap: dict[str, Any] = {"latest": None, "hook_handle": None}
        self._loaded: bool = False

    def load(self) -> None:
        """Load Wall-OSS checkpoint + KeyframeMemory wrapper + optional VLM-only Code LoRA."""
        import importlib.util

        if importlib.util.find_spec("fla") is not None and importlib.util.find_spec("fla.modules") is None:
            import transformers.utils.import_utils as _hf_iu

            _hf_iu._fla_available = False

        _has_fa2 = importlib.util.find_spec("flash_attn") is not None
        from wall_x.model.core.attention.selector import AttentionsSelectorMixin

        if not getattr(AttentionsSelectorMixin, "_fermata_kw_patched", False):
            _orig_check = AttentionsSelectorMixin._check_and_adjust_attn_implementation

            def _compat_check(self_m, attn_implementation, is_init_check=False, *args, **kwargs):
                if attn_implementation is None or (not _has_fa2 and "flash_attention" in str(attn_implementation)):
                    attn_implementation = "sdpa"
                return _orig_check(self_m, attn_implementation, is_init_check=is_init_check)

            _orig_autoset = AttentionsSelectorMixin._autoset_attn_implementation.__func__

            @classmethod
            def _compat_autoset(
                cls_m,
                config,
                use_flash_attention_2=False,
                torch_dtype=None,
                device_map=None,
                check_device_map=True,
                *args,
                **kwargs,
            ):
                if not _has_fa2:
                    use_flash_attention_2 = False
                    if "flash_attention" in str(getattr(config, "_attn_implementation", "")):
                        config._attn_implementation = "sdpa"
                    if "flash_attention" in str(getattr(config, "_attn_implementation_internal", "")):
                        config._attn_implementation_internal = "sdpa"
                return _orig_autoset(
                    cls_m,
                    config,
                    use_flash_attention_2=use_flash_attention_2,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    check_device_map=check_device_map,
                )

            AttentionsSelectorMixin._check_and_adjust_attn_implementation = _compat_check
            AttentionsSelectorMixin._autoset_attn_implementation = _compat_autoset
            AttentionsSelectorMixin._fermata_kw_patched = True

        from transformers import AutoProcessor
        from wall_x.serving.robodojo.memory_policy import KeyframeMemoryRoboDojoPolicy
        from wall_x.serving.robodojo.policy import (
            RoboDojoPolicyConfig,
            WallXRoboDojoPolicy,
            build_infer_config,
        )
        from wall_x.serving.robodojo.serve import trained_with_keyframe_memory

        with self._lock:
            if self._loaded:
                return
            p_cfg = RoboDojoPolicyConfig(
                checkpoint_path=str(self.cfg.checkpoint_path),
                train_config_path=str(self.cfg.checkpoint_path / "config.yml"),
                norm_key=self.cfg.norm_key,
                model_device=self.cfg.model_device,
                replan_steps=int(self.cfg.replan_steps),
                num_inference_timesteps=int(self.cfg.num_inference_timesteps),
                image_resize=self.cfg.image_resize,
            )
            infer_cfg = build_infer_config(p_cfg)
            if self.cfg.enable_keyframe_memory and trained_with_keyframe_memory(infer_cfg):
                self.policy = KeyframeMemoryRoboDojoPolicy(p_cfg, infer_cfg)
            else:
                self.policy = WallXRoboDojoPolicy(p_cfg, infer_cfg)

            # Locate underlying Qwen3_5ForConditionalGeneration inside WallXModelWrapper
            inner_wrapper = getattr(self.policy, "model", None)
            base_vlm = getattr(inner_wrapper, "model", inner_wrapper)
            if not _has_fa2:
                for _sub in base_vlm.modules():
                    _scfg = getattr(_sub, "config", None)
                    if _scfg is not None and "flash_attention" in str(getattr(_scfg, "_attn_implementation", "")):
                        _scfg._attn_implementation = "sdpa"
            if self.cfg.code_lora_path is not None and Path(self.cfg.code_lora_path).is_dir():
                peft_vlm = attach_or_load_code_lora(
                    base_vlm,
                    adapter_path=Path(self.cfg.code_lora_path),
                    adapter_name="code_lora",
                )
                if inner_wrapper is not None and hasattr(inner_wrapper, "model"):
                    inner_wrapper.model = peft_vlm
                self.vlm_model = peft_vlm
                self.code_lora_loaded = True
            else:
                self.vlm_model = base_vlm
                self.code_lora_loaded = False

            proc_dir = self.cfg.processor_path if self.cfg.processor_path.is_dir() else self.cfg.checkpoint_path
            self.processor = AutoProcessor.from_pretrained(str(proc_dir), trust_remote_code=True)
            self._install_endogenous_tap()
            if self.cfg.router_pkl_path is not None and Path(self.cfg.router_pkl_path).is_file():
                from fermata.harness.robodojo.router import load_router_pickle

                self.router = load_router_pickle(Path(self.cfg.router_pkl_path))
            self._loaded = True

    def _install_endogenous_tap(self) -> None:
        """Hook `language_model.norm` to capture zero-re-encoding VLM prefix hidden states during flow inference."""
        import torch

        if self.endogenous_tap.get("hook_handle") is not None:
            try:
                self.endogenous_tap["hook_handle"].remove()
            except Exception:
                pass
        vlm_base = _unwrap_wallx_base_vlm(self.vlm_model)
        norm_mod = getattr(getattr(getattr(vlm_base, "model", None), "language_model", None), "norm", None)
        if norm_mod is None:
            return
        tap = self.endogenous_tap

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            if not torch.is_tensor(t) or t.ndim != 3:
                return
            # Multimodal VLM prefix pass has seq_len > action_horizon (32); skip 32-token flow denoising & 1-token decode
            if int(t.shape[1]) <= 32:
                return
            h = t[0].detach().float()
            tail = h[-min(32, int(h.shape[0])) :]
            tap["latest"] = {
                "h_first": h[-1].cpu().numpy(),
                "h_mean": tail.mean(dim=0).cpu().numpy(),
                "h_std_norm": float(tail.std(dim=0, unbiased=False).norm().item()),
            }

        tap["hook_handle"] = norm_mod.register_forward_hook(_hook)

    # ---------------- System 1: Continuous Flow-Matching ACT (0.0 Drift) ----------------

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock, wallx_act_mode(self.vlm_model):
            return self.policy.reset(*args, **kwargs)

    def update_obs(self, obs: dict[str, Any]) -> Any:
        with self._lock, wallx_act_mode(self.vlm_model):
            return self.policy.update_obs(obs)

    def get_action(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock, wallx_act_mode(self.vlm_model):
            self.endogenous_tap["latest"] = None
            return self.policy.get_action(*args, **kwargs)

    def get_action_with_tap(
        self,
        obs: dict[str, Any],
        *,
        kin_19: Any = None,
        trig_3: Any = None,
        lam: float | None = None,
    ) -> dict[str, Any]:
        """Run System 1 flow action (0.0 drift) and return actions + kfmem_state + endogenous hidden/router info."""
        import numpy as np

        with self._lock, wallx_act_mode(self.vlm_model):
            self.endogenous_tap["latest"] = None
            self.policy.update_obs(obs)
            raw_out = self.policy.get_action()
            hid = self.endogenous_tap["latest"]

        if isinstance(raw_out, dict) and "actions" in raw_out:
            actions = raw_out["actions"]
            kfmem_state = raw_out.get("kfmem_state")
        else:
            actions = raw_out
            kfmem_state = None

        route_info = None
        if self.router is not None and hid is not None:
            k19 = np.asarray(kin_19 if kin_19 is not None else np.zeros(19, dtype=np.float32), dtype=np.float32).reshape(19)
            t3 = np.asarray(trig_3 if trig_3 is not None else np.zeros(3, dtype=np.float32), dtype=np.float32).reshape(3)
            c8 = compute_wallx_ee_chunk_kinematics_8d(actions, obs.get("state", obs))
            route_info = self.router.score_single(
                h_first=hid["h_first"],
                h_mean=hid["h_mean"],
                h_std_norm=float(hid["h_std_norm"]),
                kin_19=k19,
                trig_3=t3,
                chunk_8=c8,
                lam=lam,
            )
        return {
            "actions": actions,
            "kfmem_state": kfmem_state,
            "hidden": hid,
            "router": route_info,
        }

    def update_obs_batch(self, observations: list[dict[str, Any]]) -> Any:
        with self._lock, wallx_act_mode(self.vlm_model):
            return self.policy.update_obs_batch(observations)

    def get_action_batch(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock, wallx_act_mode(self.vlm_model):
            return self.policy.get_action_batch(*args, **kwargs)

    # ---------------- System 2: LiteHarness Code LoRA Autoregressive Decoding ----------------

    def decide_code(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images_rgb: list[Image.Image],
        allow_return_act: bool = True,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        import torch

        if not self._loaded:
            raise RuntimeError("DualModeWallXEngine.load() must be called before decide_code()")
        t0 = time.monotonic()
        # Resize native 640x480 frames to 448x448 bicubic matching Wall-OSS visual training distribution
        resized_imgs = [
            img.resize((448, 448), Image.BICUBIC) if img.size != (448, 448) else img
            for img in images_rgb
        ]
        user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in resized_imgs]
        user_content.append({"type": "text", "text": user_prompt})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        with (
            self._lock,
            wallx_code_mode(self.vlm_model, adapter_name="code_lora"),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            inputs = self.processor(
                text=[prompt_text],
                images=resized_imgs if resized_imgs else None,
                return_tensors="pt",
                padding=True,
            )
            device = next(self.vlm_model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            gen_ids = fast_greedy_generate_wallx(
                self.vlm_model,
                inputs,
                max_new_tokens=int(max_new_tokens or self.cfg.max_new_tokens),
                eos_token_id=getattr(getattr(self.processor, "tokenizer", None), "eos_token_id", None),
                tokenizer=getattr(self.processor, "tokenizer", None),
                stop_on_json=True,
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            raw_text = self.processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)[0]

        parsed: dict[str, Any] | None = None
        parse_error: str | None = None
        try:
            parsed = parse_and_validate_decision(raw_text, allow_return_act=allow_return_act)
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"

        return {
            "status": "ok" if parsed is not None else "parse_error",
            "raw_text": raw_text,
            "decision": parsed,
            "parse_error": parse_error,
            "code_lora_loaded": self.code_lora_loaded,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }


def start_code_http_thread(engine: DualModeWallXEngine, host: str, http_port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "server": "DualModeWallXServer",
                        "checkpoint": str(engine.cfg.checkpoint_path),
                        "code_lora_loaded": engine.code_lora_loaded,
                        "action_type": "ee",
                        "image_resolution": [448, 448],
                    },
                )
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/decide_code":
                self._send(404, {"error": "not_found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                imgs = [
                    Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    for b64 in (req.get("images_b64") or [])
                ]
                out = engine.decide_code(
                    system_prompt=str(req["system_prompt"]),
                    user_prompt=str(req["user_prompt"]),
                    images_rgb=imgs,
                    allow_return_act=bool(req.get("allow_return_act", True)),
                    max_new_tokens=req.get("max_new_tokens"),
                )
                self._send(200, out)
            except Exception as exc:
                self._send(500, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((host, http_port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-path", type=Path, default=DEFAULT_WALLX_CKPT)
    p.add_argument("--processor-path", type=Path, default=DEFAULT_WALLX_PROCESSOR)
    p.add_argument("--code-lora", type=Path, default=None)
    p.add_argument("--norm-key", default="ex_normal")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--ws-port", type=int, default=21400)
    p.add_argument("--http-port", type=int, default=21410)
    p.add_argument("--replan-steps", type=int, default=16)
    p.add_argument("--model-device", default="cuda")
    args = p.parse_args()

    from wall_x.serving.robodojo.server import PolicyServer, PolicyServerConfig

    cfg = DualModeWallXConfig(
        checkpoint_path=args.checkpoint_path,
        processor_path=args.processor_path,
        code_lora_path=args.code_lora,
        norm_key=args.norm_key,
        model_device=args.model_device,
        replan_steps=args.replan_steps,
    )
    engine = DualModeWallXEngine(cfg)
    engine.load()
    start_code_http_thread(engine, args.host, args.http_port)
    print(
        f"DUAL_MODE_WALLX_READY ws://{args.host}:{args.ws_port} http://{args.host}:{args.http_port} "
        f"code_lora={engine.code_lora_loaded}",
        flush=True,
    )
    ws_server = PolicyServer(engine, PolicyServerConfig(host=args.host, port=args.ws_port))
    asyncio.run(ws_server.serve_forever())


if __name__ == "__main__":
    main()
