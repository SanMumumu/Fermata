"""DualModeWallXServer: Single-Checkpoint Plan B Server (blake2b Rolling Noise + Dual-Entry Tap + Fast Code Decode).

Upgrades over the base Wall-X dual-mode server (`wallx_server.py`):
1. **Concurrency-Safe blake2b Rolling Noise (`rolling_noise.py`)**: Every System 1 flow pass draws isolated
   deterministic initial noise from `(task_name, episode_seed, replan_idx)` with ZERO global CUDA RNG mutation
   and Gate 0 `disable_adapter() == 0.0`!
2. **Lossless `direct_keep` Preservation**: Session holds `kfmem_state`, `replan_idx`, and `in_flight_chunk`;
   `probe_only=True` NEVER mutates any session state, so Turn-0 `direct_keep` resumes the exact in-flight
   16-step chunk & `KeyframeMemory` with 0.0 drift!
3. **`/probe_turn0` Endpoint**: Non-mutating `step=0` endogenous tap extracting `(h_first, h_mean, h_std_norm,
   flow_disp_6, chunk_8)` via K=3 batched blake2b flow sampling + optional `ModeRouterDojo` scoring.
4. **Fast Cached Code Decode (`Qwen3_5DynamicCache + sdpa + stop_on_json`)**: Supports greedy (`temperature=0`)
   AND stochastic top-p/temperature sampling (`temperature > 0` for `Pass@8` exploration on `seed >= 100`)!
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pickle
import sys
import threading
import time
from typing import Any

import msgpack
import msgpack_numpy as m
import numpy as np
from PIL import Image
import torch

m.patch()

from fermata.harness.robodojo.wallx_server import (
    DEFAULT_WALLX_CKPT,
    DEFAULT_WALLX_PROCESSOR,
    DualModeWallXConfig,
    DualModeWallXEngine,
    _json_object_balanced,
    _unwrap_wallx_base_vlm,
    compute_future_needed_frames,
    compute_wallx_ee_chunk_kinematics_8d,
    make_single_step_kfmem_obs,
)
from fermata.harness.robodojo.lora_targets import wallx_act_mode, wallx_code_mode
from fermata.harness.robodojo.router import load_router_pickle
from fermata.harness.robodojo.protocol import parse_and_validate_decision
from fermata.harness.robodojo.rolling_noise import (
    infer_policy_multi_noise_dispersion,
    infer_policy_with_rolling_noise,
    sample_rolling_flow_noise,
)
import queue


def fast_generate_wallx(
    vlm_model: Any,
    inputs: dict[str, Any],
    *,
    max_new_tokens: int = 240,
    eos_token_id: int | list[int] | None = None,
    tokenizer: Any = None,
    stop_on_json: bool = True,
    temperature: float = 0.0,
    top_p: float = 0.92,
    sample_seed: int | None = None,
) -> torch.Tensor:
    """O(1)-per-token cached decoder (`Qwen3_5DynamicCache + sdpa + stop_on_json`), greedy or sampled."""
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

    gen_rng: torch.Generator | None = None
    if float(temperature) > 1e-4:
        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(int(sample_seed if sample_seed is not None else (time.time_ns() & 0x7FFFFFFF)))

    def _pick_next(logits_step: torch.Tensor) -> torch.Tensor:
        if gen_rng is None or float(temperature) <= 1e-4:
            return logits_step.argmax(dim=-1)
        scaled = logits_step[:, -1, :].float() / float(temperature)
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < float(top_p) < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_p, dim=-1)
            cut = cum > float(top_p)
            cut[..., 0] = False
            sorted_p = sorted_p.masked_fill(cut, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            picked = torch.multinomial(sorted_p, num_samples=1, generator=gen_rng)
            return sorted_idx.gather(-1, picked)
        return torch.multinomial(probs, num_samples=1, generator=gen_rng)

    cache = Qwen3_5DynamicCache(config=vlm_base.config.text_config)
    vlm_base.model.rope_deltas = None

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
    next_tok = _pick_next(vlm_base.lm_head(last_hidden))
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
                decoded = tokenizer.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True)
                if _json_object_balanced(decoded):
                    break

        past_len = int(cache.get_seq_length())
        cache_pos = torch.tensor([past_len], device=device, dtype=torch.long)
        text_pos = cache_pos.view(1, 1).expand(batch_size, 1)
        vision_pos = (text_pos + rope_deltas).unsqueeze(0).expand(3, batch_size, 1)
        pos_ids = torch.cat([text_pos.unsqueeze(0), vision_pos], dim=0)
        attn_mask = torch.cat([attn_mask, attn_mask.new_ones((batch_size, 1))], dim=1)

        dec_out = vlm_base.model.language_model(
            input_ids=next_tok,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_pos,
        )
        next_tok = _pick_next(vlm_base.lm_head(dec_out.last_hidden_state))
        generated.append(next_tok)

    return torch.cat([input_ids, *generated], dim=1)


def _expand_qwen35_cache_for_batch(cache: Any, batch_size: int) -> None:
    """Expand single-prefill Qwen3_5DynamicCache (attention KV + linear-attn conv/recurrent states) to B."""
    for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
        lst = getattr(cache, attr, None)
        if isinstance(lst, list):
            for li in range(len(lst)):
                if lst[li] is not None and torch.is_tensor(lst[li]):
                    lst[li] = lst[li].repeat_interleave(batch_size, dim=0).contiguous()


def fast_generate_wallx_batch_from_single_prefill(
    vlm_model: Any,
    inputs: dict[str, Any],
    *,
    num_samples: int = 8,
    max_new_tokens: int = 240,
    eos_token_id: int | list[int] | None = None,
    tokenizer: Any = None,
    stop_on_json: bool = True,
    temperature: float = 0.70,
    top_p: float = 0.92,
    base_seed: int = 42,
) -> list[str]:
    """Single visual+text prefill (B=1) -> parallel B=8 GPU decode (row 0 greedy, rows 1..B-1 top-p sampled)."""
    from wall_x.model.qact.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

    vlm_base = _unwrap_wallx_base_vlm(vlm_model)
    input_ids = inputs["input_ids"]
    prompt_len = int(input_ids.shape[1])
    device = input_ids.device
    B = max(1, int(num_samples))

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
    pad_eos_id = next(iter(eos_ids)) if eos_ids else 0

    attn_mask = inputs.get("attention_mask")
    if attn_mask is None:
        attn_mask = torch.ones((1, prompt_len), dtype=torch.long, device=device)

    row_gens: list[torch.Generator | None] = [None]
    for b in range(1, B):
        g = torch.Generator(device=device)
        g.manual_seed(int(base_seed) + b * 1009)
        row_gens.append(g)

    def _sample_batch(logits_b: torch.Tensor) -> torch.Tensor:
        # logits_b: (B, 1, V)
        picked_rows: list[torch.Tensor] = []
        for b in range(B):
            row_l = logits_b[b, -1, :].float()
            if b == 0 or row_gens[b] is None or float(temperature) <= 1e-4:
                picked_rows.append(row_l.argmax(dim=-1, keepdim=True))
            else:
                probs = torch.softmax(row_l / float(temperature), dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sp, si = torch.sort(probs, descending=True, dim=-1)
                    cut = torch.cumsum(sp, dim=-1) > float(top_p)
                    cut[0] = False
                    sp = sp.masked_fill(cut, 0.0)
                    sp = sp / sp.sum().clamp_min(1e-12)
                    p_i = torch.multinomial(sp, num_samples=1, generator=row_gens[b])
                    picked_rows.append(si.gather(-1, p_i))
                else:
                    picked_rows.append(torch.multinomial(probs, num_samples=1, generator=row_gens[b]))
        return torch.stack(picked_rows, dim=0)  # (B, 1)

    # 1. Single B=1 visual+text prefill
    cache = Qwen3_5DynamicCache(config=vlm_base.config.text_config)
    vlm_base.model.rope_deltas = None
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
    logits0 = vlm_base.lm_head(prefill_out.last_hidden_state[:, -1:, :])  # (1, 1, V)

    # 2. Expand single-prefill cache & masks to batch size B
    if B > 1:
        _expand_qwen35_cache_for_batch(cache, B)
        attn_mask = attn_mask.repeat_interleave(B, dim=0).contiguous()
        logits0 = logits0.expand(B, -1, -1).contiguous()

    rope_deltas = vlm_base.model.rope_deltas
    if rope_deltas is None:
        rope_deltas = torch.zeros((B, 1), dtype=torch.long, device=device)
    else:
        rope_deltas = rope_deltas.to(device=device, dtype=torch.long)
        if rope_deltas.shape[0] == 1 and B > 1:
            rope_deltas = rope_deltas.repeat_interleave(B, dim=0).contiguous()

    next_tok = _sample_batch(logits0)  # (B, 1)
    per_row_toks: list[list[int]] = [[int(next_tok[b, 0].item())] for b in range(B)]
    finished: list[bool] = [int(next_tok[b, 0].item()) in eos_ids for b in range(B)]

    max_toks = max(1, int(max_new_tokens))
    for step_idx in range(1, max_toks):
        if all(finished):
            break
        past_len = int(cache.get_seq_length())
        cache_pos = torch.tensor([past_len], device=device, dtype=torch.long)
        text_pos = cache_pos.view(1, 1).expand(B, 1)
        vision_pos = (text_pos + rope_deltas).unsqueeze(0).expand(3, B, 1)
        pos_ids = torch.cat([text_pos.unsqueeze(0), vision_pos], dim=0)
        attn_mask = torch.cat([attn_mask, attn_mask.new_ones((B, 1))], dim=1)

        feed_tok = next_tok.clone()
        for b in range(B):
            if finished[b]:
                feed_tok[b, 0] = pad_eos_id

        dec_out = vlm_base.model.language_model(
            input_ids=feed_tok,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_pos,
        )
        next_tok = _sample_batch(vlm_base.lm_head(dec_out.last_hidden_state))
        for b in range(B):
            if finished[b]:
                continue
            tv = int(next_tok[b, 0].item())
            per_row_toks[b].append(tv)
            if tv in eos_ids:
                finished[b] = True
            elif stop_on_json and tokenizer is not None and step_idx >= 6:
                dec_s = tokenizer.decode(per_row_toks[b], skip_special_tokens=True)
                if _json_object_balanced(dec_s):
                    finished[b] = True

    if tokenizer is None:
        return ["" for _ in range(B)]
    return [tokenizer.decode(toks, skip_special_tokens=True) for toks in per_row_toks]


def filter_and_deduplicate_candidates(
    raw_texts: list[str],
    *,
    allow_return_act: bool,
    robot_state: dict[str, Any] | None = None,
    est_table_z_mm: float = 765.0,
    max_unique_keep: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Static 4-Hook physical guard pre-filter + canonical deduplication for B=8 Pass@K GPU candidates."""
    from fermata.harness.robodojo.protocol import detect_occupied_arms_arx

    occ = detect_occupied_arms_arx(robot_state) if robot_state else None
    seen_sigs: set[tuple[Any, ...]] = set()
    kept: list[dict[str, Any]] = []
    stats = {"total": len(raw_texts), "parse_rejected": 0, "guard_rejected": 0, "dup_skipped": 0, "kept": 0}

    for idx, raw in enumerate(raw_texts):
        try:
            dec = parse_and_validate_decision(raw, allow_return_act=allow_return_act)
        except Exception:
            stats["parse_rejected"] += 1
            continue

        # Static 4-Hook Guardrail check (zero task name logic; pure ARX-X5 kinematics & occupancy)
        guard_bad = False
        sig_parts: list[Any] = []
        for c in dec.get("calls") or []:
            tool = str(c.get("tool") or "")
            arm = str(c.get("arm") or "")
            if occ is not None and tool in ("grasp_3d", "press_3d") and arm in occ and occ[arm]:
                guard_bad = True
                break
            if occ is not None and tool == "place_3d" and arm in occ and (not occ[arm]):
                guard_bad = True
                break
            xyz = c.get("xyz_mm") or c.get("dest_xyz_mm")
            if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
                x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
                if z < float(est_table_z_mm) - 25.0 or z > 1350.0 or (x * x + y * y) > (780.0 * 780.0):
                    guard_bad = True
                    break
                sig_parts.append((tool, arm, str(c.get("approach") or ""), round(x / 15.0), round(y / 15.0), round(z / 15.0)))
            elif tool == "return_act":
                sig_parts.append((tool, str(c.get("handoff_mode") or "")))
            elif tool == "ground":
                qs = tuple(sorted(str(q).lower().strip() for q in (c.get("queries") or [])))
                sig_parts.append((tool, qs))
            else:
                sig_parts.append((tool, arm, str(c.get("arms") or ""), str(c.get("state") or "")))

        if guard_bad:
            stats["guard_rejected"] += 1
            continue

        sig = tuple(sig_parts)
        if sig in seen_sigs:
            stats["dup_skipped"] += 1
            continue
        seen_sigs.add(sig)
        kept.append({"candidate_idx": idx, "is_greedy": (idx == 0), "raw_text": raw, "decision": dec})
        if len(kept) >= max(1, int(max_unique_keep)):
            break

    stats["kept"] = len(kept)
    return kept, stats


class PlanBMsgPackBackend:
    """Plan B MsgPack Server Backend with blake2b Rolling Noise, Turn-0 Tap, and Fast Code LoRA."""

    def __init__(
        self,
        checkpoint_path: Path,
        processor_path: Path,
        adapter_path: Path | None = None,
        router_pkl: Path | None = None,
        *,
        device: str = "cuda:0",
        replan_steps: int = 16,
        micro_batch_size: int = 1,
        micro_batch_wait_ms: float = 12.0,
    ) -> None:
        cfg = DualModeWallXConfig(
            checkpoint_path=checkpoint_path,
            processor_path=processor_path,
            code_lora_path=adapter_path,
            router_pkl_path=None,  # load router cleanly via load_router_pickle
            model_device=device,
            replan_steps=int(replan_steps),
            enable_keyframe_memory=True,
        )
        self.engine = DualModeWallXEngine(cfg)
        self.engine.load()
        self.router = load_router_pickle(router_pkl)
        self._replan_steps = int(replan_steps)
        self._sessions: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._sessions_lock = threading.Lock()
        self._micro_batch_size = max(1, int(micro_batch_size))
        self._micro_batch_wait_s = max(0.001, float(micro_batch_wait_ms) / 1000.0)
        self._mb_queue: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._mb_thread: threading.Thread | None = None
        if self._micro_batch_size > 1:
            self._mb_thread = threading.Thread(target=self._micro_batch_loop, daemon=True)
            self._mb_thread.start()

    def _micro_batch_loop(self) -> None:
        """10-12ms async dynamic micro-batching for normal advancing /predict_s1 (Gate 0 disable_adapter()==0.0)."""
        policy = self.engine.policy
        has_mem_batch = (
            hasattr(policy, "_parse")
            and hasattr(policy, "_attach_boxes")
            and hasattr(policy.model, "infer_with_memory_batch")
        )
        while True:
            first = self._mb_queue.get()
            batch = [first]
            deadline = time.monotonic() + self._micro_batch_wait_s
            while len(batch) < self._micro_batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    batch.append(self._mb_queue.get(timeout=rem))
                except queue.Empty:
                    break

            try:
                icfg = policy.infer_config
                if has_mem_batch and len(batch) > 1:
                    items, reqs, boxes_list, noises = [], [], [], []
                    for entry in batch:
                        obs_i, instr_i, tid_i, req_i = policy._parse(entry["obs_in"])
                        bx_i = policy._attach_boxes(tid_i, req_i)
                        items.append((obs_i, instr_i, tid_i, req_i.state))
                        reqs.append(req_i)
                        boxes_list.append(bx_i)
                        noises.append(
                            sample_rolling_flow_noise(
                                (1, int(icfg.action_horizon), int(icfg.action_dim)),
                                device=icfg.model_device,
                                dtype=torch.float32,
                                task_name=entry["task_id"],
                                episode_seed=entry["ep_seed"],
                                replan_idx=entry["replan_idx"],
                            )
                        )
                    with self.engine._lock, wallx_act_mode(self.engine.vlm_model):
                        outs, reps = policy.model.infer_with_memory_batch(items, init_noises=noises)
                    for idx, entry in enumerate(batch):
                        entry["result"] = policy._respond(reqs[idx], outs[idx], reps[idx], reqs[idx].rng_state, boxes_list[idx])
                        entry["event"].set()
                else:
                    for entry in batch:
                        with self.engine._lock, wallx_act_mode(self.engine.vlm_model):
                            entry["result"] = infer_policy_with_rolling_noise(
                                policy,
                                entry["obs_in"],
                                task_name=entry["task_id"],
                                episode_seed=entry["ep_seed"],
                                replan_idx=entry["replan_idx"],
                            )
                        entry["event"].set()
            except BaseException as exc:
                for entry in batch:
                    if not entry["event"].is_set():
                        entry["error"] = exc
                        entry["event"].set()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "server": "DualModeWallXServer",
            "backbone": "plan_b",
            "zero_drift_act_mode": True,
            "rolling_noise": "blake2b_64bit_per_step_generator",
            "micro_batch_size": self._micro_batch_size,
            "code_lora_loaded": self.engine.code_lora_loaded,
            "router_loaded": self.router is not None,
            "checkpoint": str(self.engine.cfg.checkpoint_path),
            "replan_steps": self._replan_steps,
        }

    def reset_episode(
        self,
        episode_id: str,
        task_id: str,
        *,
        episode_seed: int | str = 0,
    ) -> dict[str, Any]:
        with self.engine._lock:
            init_kf = self.engine.reset()
        ring_plan = None
        if hasattr(self.engine.policy, "memory_config"):
            ring_plan = self.engine.policy.memory_config.ring_plan(str(task_id))
        sess = {
            "task_id": str(task_id),
            "episode_seed": episode_seed,
            "replan_idx": 0,
            "kfmem_state": init_kf,
            "ring_plan": ring_plan,
            "frames": {},
            "last_step_cache": None,
        }
        with self._sessions_lock:
            self._sessions[episode_id] = sess
            self._sessions.move_to_end(episode_id)
            while len(self._sessions) > 96:
                self._sessions.popitem(last=False)
        needed = compute_future_needed_frames(ring_plan, 0, 0, self._replan_steps)
        return {"status": "ok", "episode_id": episode_id, "needed_future_frames": needed}

    def _build_obs_in(
        self,
        req: dict[str, Any],
        sess: dict[str, Any],
        *,
        is_probe_only: bool,
    ) -> tuple[dict[str, Any], int]:
        from wall_x.serving.keyframe_memory.state import needed_ring_frames

        ep_id = str(req["episode_id"])
        task_id = str(req["task_id"])
        sim_frame = int(req.get("sim_frame", 0))
        obs_vision = req["vision"]
        obs_state = req["state"]
        instruction = str(req["instruction"])
        head_now = np.asarray(obs_vision["cam_head"]["color"], dtype=np.uint8)

        obs_in: dict[str, Any] = {
            "instruction": instruction,
            "vision": {
                "cam_head": {"color": head_now},
                "cam_left_wrist": {"color": np.asarray(obs_vision["cam_left_wrist"]["color"], dtype=np.uint8)},
                "cam_right_wrist": {"color": np.asarray(obs_vision["cam_right_wrist"]["color"], dtype=np.uint8)},
            },
            "state": {
                "left_ee_pose": np.asarray(obs_state["left_ee_pose"], dtype=np.float32).reshape(7),
                "left_ee_joint_state": np.asarray(obs_state["left_ee_joint_state"], dtype=np.float32).reshape(1),
                "right_ee_pose": np.asarray(obs_state["right_ee_pose"], dtype=np.float32).reshape(7),
                "right_ee_joint_state": np.asarray(obs_state["right_ee_joint_state"], dtype=np.float32).reshape(1),
            },
        }
        kf = sess["kfmem_state"]
        is_kfmem = isinstance(kf, dict) and "version" in kf
        if not is_kfmem:
            return obs_in, sim_frame

        prev_f = kf.get("prev_sim_frame")
        rplan = kf.get("ring_plan") or sess.get("ring_plan")
        span_val = int((rplan or {}).get("span", 60))

        if is_probe_only:
            if prev_f is not None and 0 < (sim_frame - int(prev_f)) <= self._replan_steps:
                last_sel = int(kf.get("last_sel_frame", 0))
                oldest = max(0, sim_frame - span_val)
                raw_ids = set(needed_ring_frames(rplan, sim_frame, last_sel)) if rplan else {sim_frame}
                raw_ids.add(sim_frame)
                req_ring_ids = sorted(int(x) for x in raw_ids if oldest <= int(x) <= sim_frame)
                ring_entries = []
                for fid in req_ring_ids:
                    if fid in sess["frames"]:
                        fimg = sess["frames"][fid]
                    elif sess["frames"]:
                        nearest_k = min(sess["frames"].keys(), key=lambda x: abs(x - fid))
                        fimg = sess["frames"][nearest_k]
                    else:
                        fimg = head_now
                    ring_entries.append({"sim_frame": int(fid), "face_view": fimg})
                mem_ids = [int(m_id) for m_id in (kf.get("mem_frame_ids") or []) if int(m_id) <= sim_frame]
                mem_entries = [{"sim_frame": mid, "face_view": sess["frames"].get(mid, head_now)} for mid in mem_ids]
                client_st = {
                    "version": int(kf.get("version", 1)),
                    "context_key": ep_id[:120].replace("/", "_").replace(":", "_"),
                    "prev_sim_frame": int(prev_f),
                    "ring": ring_entries,
                    "mem": mem_entries,
                    "last_sel_frame": last_sel,
                    "consec_skip": int(kf.get("consec_skip", 0)),
                    "dump_count": int(kf.get("dump_count", 0)),
                    "rng_state": kf.get("rng_state"),
                    "ring_sparse": True,
                }
                if kf.get("mem_boxes") is not None:
                    client_st["mem_boxes"] = kf["mem_boxes"]
                obs_in["task_id"] = task_id
                obs_in["sim_frame"] = sim_frame
                obs_in["kfmem_client_state_v1"] = client_st
            else:
                rng_init = getattr(getattr(self.engine.policy, "_rng", None), "initial", None)
                temp_kf = {
                    "version": int(kf.get("version", 1)),
                    "prev_sim_frame": None,
                    "last_sel_frame": 0,
                    "consec_skip": 0,
                    "dump_count": 0,
                    "rng_state": rng_init,
                }
                obs_in = make_single_step_kfmem_obs(
                    obs_in,
                    task_id=task_id,
                    init_kfmem_state=temp_kf,
                    context_key="probe_only",
                    sim_frame=0,
                )
            return obs_in, sim_frame

        # Normal advancing S1 call
        if prev_f is not None and (sim_frame <= int(prev_f) or (sim_frame - int(prev_f)) > self._replan_steps):
            prev_f = None
            kf = self.engine.reset()
            sess["kfmem_state"] = kf
            sim_frame_eff = 0
            sess["frames"][0] = head_now
        else:
            sim_frame_eff = sim_frame

        if prev_f is None:
            ring_entries = [{"sim_frame": idx_f, "face_view": sess["frames"].get(idx_f, head_now)} for idx_f in range(0, sim_frame_eff + 1)]
            hist_entries = [{"sim_frame": idx_f, "face_view": sess["frames"].get(idx_f, head_now)} for idx_f in range(1, sim_frame_eff + 1)]
            client_st = {
                "version": int(kf.get("version", 1)),
                "context_key": ep_id[:120].replace("/", "_").replace(":", "_"),
                "prev_sim_frame": None,
                "ring": ring_entries,
                "mem": [],
                "last_sel_frame": 0,
                "consec_skip": 0,
                "dump_count": int(kf.get("dump_count", 0)),
                "rng_state": kf.get("rng_state"),
                "ring_sparse": False,
            }
            obs_in["kfmem_history"] = hist_entries
        else:
            last_sel = int(kf.get("last_sel_frame", 0))
            oldest = max(0, sim_frame_eff - span_val)
            raw_ids = set(needed_ring_frames(rplan, sim_frame_eff, last_sel)) if rplan else {sim_frame_eff}
            raw_ids.add(sim_frame_eff)
            req_ring_ids = sorted(int(x) for x in raw_ids if oldest <= int(x) <= sim_frame_eff)
            ring_entries = []
            for fid in req_ring_ids:
                if fid in sess["frames"]:
                    fimg = sess["frames"][fid]
                else:
                    nearest_k = min(sess["frames"].keys(), key=lambda x: abs(x - fid))
                    fimg = sess["frames"][nearest_k]
                ring_entries.append({"sim_frame": int(fid), "face_view": fimg})
            mem_ids = [int(m_id) for m_id in (kf.get("mem_frame_ids") or []) if int(m_id) <= sim_frame_eff]
            mem_entries = [{"sim_frame": mid, "face_view": sess["frames"].get(mid, head_now)} for mid in mem_ids]
            client_st = {
                "version": int(kf.get("version", 1)),
                "context_key": ep_id[:120].replace("/", "_").replace(":", "_"),
                "prev_sim_frame": int(prev_f),
                "ring": ring_entries,
                "mem": mem_entries,
                "last_sel_frame": last_sel,
                "consec_skip": int(kf.get("consec_skip", 0)),
                "dump_count": int(kf.get("dump_count", 0)),
                "rng_state": kf.get("rng_state"),
                "ring_sparse": True,
            }
            if kf.get("mem_boxes") is not None:
                client_st["mem_boxes"] = kf["mem_boxes"]
        obs_in["task_id"] = task_id
        obs_in["sim_frame"] = sim_frame_eff
        obs_in["kfmem_client_state_v1"] = client_st
        return obs_in, sim_frame_eff

    @staticmethod
    def _pack_actions(actions: list[dict[str, Any]], replan_n: int) -> list[dict[str, np.ndarray]]:
        return [
            {
                "left_ee_pose": np.asarray(a["left_ee_pose"], dtype=np.float32).reshape(7),
                "left_ee_joint_state": np.asarray(a["left_ee_joint_state"], dtype=np.float32).reshape(1),
                "right_ee_pose": np.asarray(a["right_ee_pose"], dtype=np.float32).reshape(7),
                "right_ee_joint_state": np.asarray(a["right_ee_joint_state"], dtype=np.float32).reshape(1),
            }
            for a in (actions or [])[:replan_n]
        ]

    def _score_mid_router(self, req: dict[str, Any], hid: dict[str, Any] | None, actions: list[dict[str, Any]], obs_state: dict[str, Any]) -> dict[str, Any] | None:
        if self.router is None or hid is None or not req.get("score_router", False):
            return None
        k19 = np.asarray(req.get("kin_19") if req.get("kin_19") is not None else np.zeros(19, dtype=np.float32), dtype=np.float32).reshape(19)
        t3 = np.asarray(req.get("trig_3") if req.get("trig_3") is not None else np.zeros(3, dtype=np.float32), dtype=np.float32).reshape(3)
        em3 = np.asarray(req.get("ext_motion_3") if req.get("ext_motion_3") is not None else np.zeros(3, dtype=np.float32), dtype=np.float32).reshape(3)
        c8 = compute_wallx_ee_chunk_kinematics_8d(actions, obs_state)
        if hasattr(self.router, "score_mid_single"):
            return self.router.score_mid_single(
                h_first=hid["h_first"],
                h_mean=hid["h_mean"],
                h_std_norm=float(hid["h_std_norm"]),
                kin_19=k19,
                trig_3=t3,
                chunk_8=c8,
                ext_motion_3=em3,
                lam=req.get("lam"),
            )
        return self.router.score_single(
            h_first=hid["h_first"],
            h_mean=hid["h_mean"],
            h_std_norm=float(hid["h_std_norm"]),
            kin_19=k19,
            trig_3=t3,
            chunk_8=c8,
            lam=req.get("lam"),
        )

    def predict_s1(self, req: dict[str, Any]) -> dict[str, Any]:
        ep_id = str(req["episode_id"])
        task_id = str(req["task_id"])
        sim_frame = int(req.get("sim_frame", 0))
        replan_n = int(req.get("replan_steps", self._replan_steps))
        is_probe_only = bool(req.get("probe_only", False))
        return_features = bool(req.get("return_features", False))

        with self._sessions_lock:
            sess = self._sessions.get(ep_id)
        if sess is None:
            self.reset_episode(ep_id, task_id, episode_seed=req.get("episode_seed", 0))
            with self._sessions_lock:
                sess = self._sessions[ep_id]

        head_now = np.asarray(req["vision"]["cam_head"]["color"], dtype=np.uint8)
        if not is_probe_only:
            sess["frames"][sim_frame] = head_now
            for k_step, f_img in (req.get("extra_head_frames") or {}).items():
                sess["frames"][int(k_step)] = np.asarray(f_img, dtype=np.uint8)

        # Zero-mutation cache hit if probe_only lands on the exact current sim_frame
        cached = sess.get("last_step_cache")
        if is_probe_only and cached is not None and int(cached.get("sim_frame", -1)) == sim_frame:
            cached_acts = cached.get("actions") or []
            hid = cached.get("hidden")
            obs_st_c = cached.get("obs_state") or req["state"]
            route_info = self._score_mid_router(req, hid, cached_acts, obs_st_c)
            out: dict[str, Any] = {
                "status": "ok",
                "actions": self._pack_actions(cached_acts, replan_n),
                "router": route_info,
                "needed_future_frames": [],
            }
            if return_features and hid is not None:
                out["features"] = {
                    "h_first": np.asarray(hid["h_first"], dtype=np.float32),
                    "h_mean": np.asarray(hid["h_mean"], dtype=np.float32),
                    "h_std_norm": float(hid["h_std_norm"]),
                    "chunk_8": compute_wallx_ee_chunk_kinematics_8d(cached_acts, obs_st_c),
                }
            return out

        obs_in, _ = self._build_obs_in(req, sess, is_probe_only=is_probe_only)
        ep_seed = req.get("episode_seed", sess.get("episode_seed", 0))
        replan_idx = int(req.get("replan_idx", sess["replan_idx"]))

        need_single_tap = bool(is_probe_only or return_features or req.get("score_router", False))
        if self._micro_batch_size > 1 and not need_single_tap:
            ev = threading.Event()
            item: dict[str, Any] = {
                "obs_in": obs_in,
                "task_id": task_id,
                "ep_seed": ep_seed,
                "replan_idx": replan_idx,
                "event": ev,
                "result": None,
                "error": None,
            }
            self._mb_queue.put(item)
            ev.wait()
            if item["error"] is not None:
                raise item["error"]
            raw_out = item["result"]
            hid = None
        else:
            with self.engine._lock, wallx_act_mode(self.engine.vlm_model):
                self.engine.endogenous_tap["latest"] = None
                raw_out = infer_policy_with_rolling_noise(
                    self.engine.policy,
                    obs_in,
                    task_name=task_id,
                    episode_seed=ep_seed,
                    replan_idx=replan_idx,
                )
                hid = self.engine.endogenous_tap["latest"]

        actions = raw_out["actions"] if isinstance(raw_out, dict) and "actions" in raw_out else raw_out
        new_kf = raw_out.get("kfmem_state") if isinstance(raw_out, dict) else None
        route_info = self._score_mid_router(req, hid, actions, obs_in["state"])

        if not is_probe_only:
            sess["replan_idx"] = replan_idx + 1
            sess["last_step_cache"] = {
                "sim_frame": sim_frame,
                "actions": actions or [],
                "hidden": hid,
                "obs_state": obs_in["state"],
            }
            if new_kf is not None:
                sess["kfmem_state"] = new_kf
                if new_kf.get("ring_plan") is not None:
                    sess["ring_plan"] = new_kf["ring_plan"]
                keep_ids = set(int(x) for x in (new_kf.get("mem_frame_ids") or []))
                min_keep = max(0, sim_frame - int((sess.get("ring_plan") or {}).get("span", 60)) - 20)
                for old_f in list(sess["frames"].keys()):
                    if old_f < min_keep and old_f not in keep_ids:
                        sess["frames"].pop(old_f, None)
            rplan_cur = (new_kf or {}).get("ring_plan") or sess.get("ring_plan")
            last_sel_cur = int((new_kf or {}).get("last_sel_frame", 0))
            needed_future = compute_future_needed_frames(rplan_cur, sim_frame, last_sel_cur, replan_n)
        else:
            needed_future = []

        resp: dict[str, Any] = {
            "status": "ok",
            "actions": self._pack_actions(actions, replan_n),
            "router": route_info,
            "needed_future_frames": needed_future,
            "replan_idx_used": replan_idx,
        }
        if return_features and hid is not None:
            resp["features"] = {
                "h_first": np.asarray(hid["h_first"], dtype=np.float32),
                "h_mean": np.asarray(hid["h_mean"], dtype=np.float32),
                "h_std_norm": float(hid["h_std_norm"]),
                "chunk_8": compute_wallx_ee_chunk_kinematics_8d(actions, obs_in["state"]),
            }
        return resp

    def probe_turn0(self, req: dict[str, Any]) -> dict[str, Any]:
        """Non-mutating step=0 endogenous cognitive probe (K=3 blake2b flow dispersion + h_0 + Turn-0 Router)."""
        ep_id = str(req["episode_id"])
        task_id = str(req["task_id"])
        ep_seed = req.get("episode_seed", 0)
        num_samples = int(req.get("num_samples", 3))
        qpos_14 = np.asarray(req.get("qpos_14") if req.get("qpos_14") is not None else np.zeros(14, dtype=np.float32), dtype=np.float32).reshape(14)

        with self._sessions_lock:
            sess = self._sessions.get(ep_id)
        if sess is None:
            self.reset_episode(ep_id, task_id, episode_seed=ep_seed)
            with self._sessions_lock:
                sess = self._sessions[ep_id]

        obs_in, _ = self._build_obs_in({**req, "sim_frame": 0}, sess, is_probe_only=True)
        with self.engine._lock, wallx_act_mode(self.engine.vlm_model):
            self.engine.endogenous_tap["latest"] = None
            disp_out = infer_policy_multi_noise_dispersion(
                self.engine.policy,
                obs_in,
                task_name=task_id,
                episode_seed=ep_seed,
                replan_idx=0,
                num_samples=num_samples,
            )
            hid = self.engine.endogenous_tap["latest"]

        assert hid is not None, "Endogenous tap failed during /probe_turn0"
        c8 = compute_wallx_ee_chunk_kinematics_8d(disp_out["actions_primary"], obs_in["state"])
        fdisp = np.asarray(disp_out["flow_disp_6"], dtype=np.float32).reshape(6)

        route_info = None
        if self.router is not None and hasattr(self.router, "score_turn0_single") and req.get("score_router", True):
            route_info = self.router.score_turn0_single(
                h_first=hid["h_first"],
                h_mean=hid["h_mean"],
                h_std_norm=float(hid["h_std_norm"]),
                flow_disp_6=fdisp,
                chunk_8=c8,
                qpos_14=qpos_14,
                lam=req.get("lam"),
            )

        out: dict[str, Any] = {
            "status": "ok",
            "router": route_info,
        }
        if bool(req.get("return_features", False)):
            out["features"] = {
                "h_first": np.asarray(hid["h_first"], dtype=np.float32),
                "h_mean": np.asarray(hid["h_mean"], dtype=np.float32),
                "h_std_norm": float(hid["h_std_norm"]),
                "flow_disp_6": fdisp,
                "chunk_8": c8,
                "qpos_14": qpos_14,
            }
        return out

    def decide_code(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        imgs = [Image.fromarray(np.asarray(im, dtype=np.uint8)).convert("RGB") for im in (req.get("images_rgb") or [])]
        resized_imgs = [im.resize((448, 448), Image.BICUBIC) if im.size != (448, 448) else im for im in imgs]
        user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in resized_imgs]
        user_content.append({"type": "text", "text": str(req["user_prompt"])})
        messages = [
            {"role": "system", "content": str(req["system_prompt"])},
            {"role": "user", "content": user_content},
        ]
        prompt_text = self.engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        allow_ret = bool(req.get("allow_return_act", True))
        max_toks = int(req.get("max_new_tokens", 240))
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.92))
        sample_seed = req.get("sample_seed")

        with (
            self.engine._lock,
            wallx_code_mode(self.engine.vlm_model, adapter_name="code_lora"),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            inputs = self.engine.processor(
                text=[prompt_text],
                images=resized_imgs if resized_imgs else None,
                return_tensors="pt",
                padding=True,
            )
            device = next(self.engine.vlm_model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            gen_ids = fast_generate_wallx(
                self.engine.vlm_model,
                inputs,
                max_new_tokens=max_toks,
                eos_token_id=getattr(getattr(self.engine.processor, "tokenizer", None), "eos_token_id", None),
                tokenizer=getattr(self.engine.processor, "tokenizer", None),
                stop_on_json=True,
                temperature=temperature,
                top_p=top_p,
                sample_seed=sample_seed,
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            raw_text = self.engine.processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)[0]

        parsed: dict[str, Any] | None = None
        parse_error: str | None = None
        try:
            parsed = parse_and_validate_decision(raw_text, allow_return_act=allow_ret)
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"

        if parsed is None and (not allow_ret):
            b_req = dict(req)
            b_req["allow_return_act"] = False
            b_req["num_candidates"] = 8
            b_req["max_unique_keep"] = 1
            b_req["temperature"] = 0.55
            b_req["top_p"] = 0.92
            b_req["sample_seed"] = int(sample_seed if sample_seed is not None else 20261208)
            b_resp = self.decide_code_batch(b_req)
            cands = b_resp.get("candidates") or []
            if cands:
                parsed = cands[0]["decision"]
                raw_text = str(cands[0].get("raw_text") or raw_text)
                parse_error = None

        return {
            "status": "ok" if parsed is not None else "parse_error",
            "raw_text": raw_text,
            "decision": parsed,
            "parse_error": parse_error,
            "code_lora_loaded": self.engine.code_lora_loaded,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def decide_code_batch(self, req: dict[str, Any]) -> dict[str, Any]:
        """Single-prefill B=8 GPU candidate decode + static 4-Hook guard & deduplication pre-filter."""
        t0 = time.monotonic()
        imgs = [Image.fromarray(np.asarray(im, dtype=np.uint8)).convert("RGB") for im in (req.get("images_rgb") or [])]
        resized_imgs = [im.resize((448, 448), Image.BICUBIC) if im.size != (448, 448) else im for im in imgs]
        user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in resized_imgs]
        user_content.append({"type": "text", "text": str(req["user_prompt"])})
        messages = [
            {"role": "system", "content": str(req["system_prompt"])},
            {"role": "user", "content": user_content},
        ]
        prompt_text = self.engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        allow_ret = bool(req.get("allow_return_act", True))
        max_toks = int(req.get("max_new_tokens", 240))
        num_cands = max(1, min(12, int(req.get("num_candidates", 8))))
        max_keep = max(1, min(num_cands, int(req.get("max_unique_keep", 3))))
        temperature = float(req.get("temperature", 0.70))
        top_p = float(req.get("top_p", 0.92))
        base_seed = int(req.get("sample_seed") or 42)

        with (
            self.engine._lock,
            wallx_code_mode(self.engine.vlm_model, adapter_name="code_lora"),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            inputs = self.engine.processor(
                text=[prompt_text],
                images=resized_imgs if resized_imgs else None,
                return_tensors="pt",
                padding=True,
            )
            device = next(self.engine.vlm_model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            raw_texts = fast_generate_wallx_batch_from_single_prefill(
                self.engine.vlm_model,
                inputs,
                num_samples=num_cands,
                max_new_tokens=max_toks,
                eos_token_id=getattr(getattr(self.engine.processor, "tokenizer", None), "eos_token_id", None),
                tokenizer=getattr(self.engine.processor, "tokenizer", None),
                stop_on_json=True,
                temperature=temperature,
                top_p=top_p,
                base_seed=base_seed,
            )

        kept, stats = filter_and_deduplicate_candidates(
            raw_texts,
            allow_return_act=allow_ret,
            robot_state=req.get("robot_state"),
            est_table_z_mm=float(req.get("est_table_z_mm", 765.0)),
            max_unique_keep=max_keep,
        )
        return {
            "status": "ok",
            "candidates": kept,
            "filter_stats": stats,
            "code_lora_loaded": self.engine.code_lora_loaded,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }


def serve_msgpack(backend: PlanBMsgPackBackend, host: str, port: int) -> None:
    class KeepAliveHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_mp(self, code: int, obj: dict[str, Any]) -> None:
            raw = msgpack.packb(obj, use_bin_type=True)
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/x-msgpack")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_mp(200, backend.health())
            else:
                self._send_mp(404, {"status": "error", "error": "not_found"})

        def do_POST(self) -> None:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b""
                req = msgpack.unpackb(raw, raw=False, strict_map_key=False) if raw else {}
                route = self.path.rstrip("/")
                if route == "/reset_episode":
                    out = backend.reset_episode(
                        str(req["episode_id"]),
                        str(req["task_id"]),
                        episode_seed=req.get("episode_seed", req.get("seed_int", 0)),
                    )
                    self._send_mp(200, out)
                elif route == "/predict_s1":
                    self._send_mp(200, backend.predict_s1(req))
                elif route == "/probe_turn0":
                    self._send_mp(200, backend.probe_turn0(req))
                elif route == "/decide_code":
                    self._send_mp(200, backend.decide_code(req))
                elif route == "/decide_code_batch":
                    self._send_mp(200, backend.decide_code_batch(req))
                else:
                    self._send_mp(404, {"status": "error", "error": f"unknown route {route}"})
            except Exception as exc:
                self._send_mp(500, {"status": "error", "error": f"{type(exc).__name__}: {exc}"})

    srv = KeepAliveHTTPServer((host, int(port)), Handler)
    print(f"DUAL_WALLX_SERVER_READY http://{host}:{port}", flush=True)
    srv.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_WALLX_CKPT)
    p.add_argument("--processor", type=Path, default=DEFAULT_WALLX_PROCESSOR)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--router-pkl", type=Path, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--replan-steps", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--micro-batch-wait-ms", type=float, default=12.0)
    args = p.parse_args()

    t0 = time.monotonic()
    backend = PlanBMsgPackBackend(
        args.checkpoint,
        args.processor,
        adapter_path=args.adapter,
        router_pkl=args.router_pkl,
        device="cuda:0",
        replan_steps=args.replan_steps,
        micro_batch_size=args.micro_batch_size,
        micro_batch_wait_ms=args.micro_batch_wait_ms,
    )
    print(f"[DualWallXServer] Loaded in {time.monotonic() - t0:.1f}s (port={args.port})", flush=True)
    serve_msgpack(backend, args.host, args.port)


if __name__ == "__main__":
    main()
