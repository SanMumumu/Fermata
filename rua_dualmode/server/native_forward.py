"""Adapter gating shared by the released action path and its CPU contract test."""

from contextlib import nullcontext


def native_forward(policy, observations, prepare):
    with policy.mode_lock:
        gate = policy.vlm.model.disable_adapter() if policy.has_adapter else nullcontext()
        with gate:
            return policy.native.predict_action(
                examples=prepare(observations), do_sample=False, use_ddim=True, num_ddim_steps=10
            )["actions"]


def native_actions(chunks, batch_size):
    import numpy as np
    from vla_eval.model_servers.starvla_local import libero_actions

    if chunks.shape != (batch_size, 8, 7) or not np.isfinite(chunks).all():
        raise ValueError(f"Invalid action chunk {chunks.shape}")
    return libero_actions(chunks)
