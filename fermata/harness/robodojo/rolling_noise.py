"""Concurrency-safe deterministic blake2b 64-bit per-step rolling flow noise (Plan B WALL-OSS).

Matches the frozen 8xRTX 3090 golden-cache noise contract:
- Derives a non-negative 63-bit integer seed deterministically from `(task_name, episode_seed, replan_idx)`
  via `hashlib.blake2b(..., digest_size=8)` (little-endian).
- Draws initial flow noise using an isolated `torch.Generator(device=device)` without ever reading
  or mutating global PyTorch/CUDA RNG state, guaranteeing 0.0 drift under concurrent multi-worker serving.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch


def derive_rolling_seed(
    task_name: str,
    episode_seed: int | str,
    replan_idx: int,
    *,
    salt: str = "plan_b_wallx_v1",
) -> int:
    """Deterministic 63-bit unsigned integer seed via blake2b (8-byte little-endian)."""
    key = f"{salt}|{str(task_name)}|{str(episode_seed)}|{int(replan_idx)}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)
    return int(val)


def sample_rolling_flow_noise(
    shape: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    task_name: str,
    episode_seed: int | str,
    replan_idx: int,
    salt: str = "plan_b_wallx_v1",
) -> torch.Tensor:
    """Sample initial Gaussian flow noise with an isolated per-request Generator (zero global RNG mutation)."""
    seed = derive_rolling_seed(task_name, episode_seed, replan_idx, salt=salt)
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    return torch.randn(tuple(int(d) for d in shape), generator=gen, device=dev, dtype=dtype)


def infer_policy_with_rolling_noise(
    policy: Any,
    obs: dict[str, Any],
    *,
    task_name: str,
    episode_seed: int | str,
    replan_idx: int,
    salt: str = "plan_b_wallx_v1",
) -> dict[str, Any]:
    """Run KeyframeMemoryRoboDojoPolicy / WallXRoboDojoPolicy with isolated blake2b rolling flow noise.

    Does not touch global CUDA RNG state and returns the exact response dict (`actions`, `kfmem_state`).
    """
    infer_cfg = policy.infer_config
    noise = sample_rolling_flow_noise(
        (1, int(infer_cfg.action_horizon), int(infer_cfg.action_dim)),
        device=infer_cfg.model_device,
        dtype=torch.float32,
        task_name=task_name,
        episode_seed=episode_seed,
        replan_idx=replan_idx,
        salt=salt,
    )
    if hasattr(policy, "_parse") and hasattr(policy, "_attach_boxes") and hasattr(policy.model, "infer_with_memory_batch"):
        observation, instruction, task_id, request = policy._parse(obs)
        boxes = policy._attach_boxes(task_id, request)
        outputs, reports = policy.model.infer_with_memory_batch(
            [(observation, instruction, task_id, request.state)],
            init_noises=[noise],
        )
        return policy._respond(request, outputs[0], reports[0], request.rng_state, boxes)

    # Plain WallXRoboDojoPolicy fallback
    policy.update_obs(obs)
    if hasattr(policy.model, "infer_flow_action_batch"):
        observation, instruction = policy._convert(obs)
        outs = policy.model.infer_flow_action_batch([observation], [instruction], init_noises=[noise])
        return {"actions": policy._actions(outs[0]["robot_state_action_data"]), "kfmem_state": None}
    return {"actions": policy.get_action(), "kfmem_state": None}


def infer_policy_multi_noise_dispersion(
    policy: Any,
    obs: dict[str, Any],
    *,
    task_name: str,
    episode_seed: int | str,
    replan_idx: int = 0,
    num_samples: int = 3,
    salt: str = "plan_b_wallx_v1",
) -> dict[str, Any]:
    """Run a non-mutating K-sample batched flow pass (same prefix, K blake2b seeds) for Turn-0 uncertainty features.

    Sample 0 uses the exact `(replan_idx)` seed; samples 1..K-1 use probe offsets `replan_idx + 100000 * k`.
    Never modifies caller session state.
    """
    import copy
    import numpy as np

    infer_cfg = policy.infer_config
    k_cnt = max(2, int(num_samples))
    noises = [
        sample_rolling_flow_noise(
            (1, int(infer_cfg.action_horizon), int(infer_cfg.action_dim)),
            device=infer_cfg.model_device,
            dtype=torch.float32,
            task_name=task_name,
            episode_seed=episode_seed,
            replan_idx=int(replan_idx) + (0 if k == 0 else 100000 * k),
            salt=salt,
        )
        for k in range(k_cnt)
    ]

    if hasattr(policy, "_parse") and hasattr(policy, "_attach_boxes") and hasattr(policy.model, "infer_with_memory_batch"):
        observation, instruction, task_id, request = policy._parse(obs)
        policy._attach_boxes(task_id, request)
        # Prepare memory ONCE on a deep copy so probe never mutates caller state
        st_copy = copy.deepcopy(request.state)
        memory, _ = policy.model.prepare_memory(instruction, task_id, st_copy)
        obs_with_mem = {**observation, "keyframe_memory": memory}
        obs_list = [copy.deepcopy(obs_with_mem) for _ in range(k_cnt)]
        outs = policy.model.infer_flow_action_batch(obs_list, [instruction] * k_cnt, init_noises=noises)
        action_lists = [policy._actions(o["robot_state_action_data"]) for o in outs]
    else:
        observation, instruction = policy._convert(obs)
        obs_list = [copy.deepcopy(observation) for _ in range(k_cnt)]
        outs = policy.model.infer_flow_action_batch(obs_list, [instruction] * k_cnt, init_noises=noises)
        action_lists = [policy._actions(o["robot_state_action_data"]) for o in outs]

    # Compute 6D flow dispersion summary across the K sampled chunks (positions + grippers)
    l_xyz = np.stack(
        [[np.asarray(a["left_ee_pose"], dtype=np.float32).reshape(7)[:3] for a in al] for al in action_lists],
        axis=0,
    )  # (K, H, 3)
    r_xyz = np.stack(
        [[np.asarray(a["right_ee_pose"], dtype=np.float32).reshape(7)[:3] for a in al] for al in action_lists],
        axis=0,
    )
    l_g = np.stack(
        [[float(np.asarray(a["left_ee_joint_state"]).reshape(-1)[0]) for a in al] for al in action_lists],
        axis=0,
    )  # (K, H)
    r_g = np.stack(
        [[float(np.asarray(a["right_ee_joint_state"]).reshape(-1)[0]) for a in al] for al in action_lists],
        axis=0,
    )

    l_std_step = np.linalg.norm(np.std(l_xyz, axis=0), axis=-1)  # (H,)
    r_std_step = np.linalg.norm(np.std(r_xyz, axis=0), axis=-1)
    disp_6 = np.asarray(
        [
            float(np.mean(l_std_step)) / 0.05,
            float(np.mean(r_std_step)) / 0.05,
            float(np.max(l_std_step)) / 0.10,
            float(np.max(r_std_step)) / 0.10,
            float(np.mean(np.std(l_g, axis=0))),
            float(np.mean(np.std(r_g, axis=0))),
        ],
        dtype=np.float32,
    )
    return {
        "actions_primary": action_lists[0],
        "flow_disp_6": disp_6,
    }


__all__ = [
    "derive_rolling_seed",
    "infer_policy_multi_noise_dispersion",
    "infer_policy_with_rolling_noise",
    "sample_rolling_flow_noise",
]
