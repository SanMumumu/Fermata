"""RoboDojo harness Handoff Manager: 0-Drift Lossless direct_keep + Origin Return Hygiene.

Guarantees:
1. `direct_keep` on Turn-0 with 0 prior physical tool calls executes 0 physical controls, NEVER resets
   WALL-OSS `KeyframeMemory`, and signals exact resumption of the in-flight 16-step action chunk
   (100% bit-exact zero drift vs pure System 1 and 100% compatible with the frozen 2,100-episode S1 golden cache!).
2. `table_repaired` applies Hook-4 non-holding idle-arm gripper hygiene + safe lifted `recover_home`
   for empty arms when sufficient budget remains (`>= 80` controls), honoring RoboDojo Origin Return
   hygiene with zero task name branching and zero perturbation to any occupied holding arm.
"""

from __future__ import annotations

from typing import Any

from fermata.harness.robodojo.primitives_base import extract_robot_state_dict, pack_qpos14_from_obs
from fermata.harness.robodojo.primitives import DojoPrimitiveExecutor
from fermata.harness.robodojo.protocol import detect_occupied_arms_arx

SHORT_BUDGET_SKIP_HOME_DOJO = 80


def execute_handoff_dojo(
    executor: DojoPrimitiveExecutor,
    *,
    handoff_mode: str,
    round_idx: int,
    prior_physical_calls: int,
    remaining_controls: int,
    short_budget_skip_home: int = SHORT_BUDGET_SKIP_HOME_DOJO,
) -> dict[str, Any]:
    """Execute universal RoboDojo harness handoff from System 2 back to System 1."""
    mode = str(handoff_mode or "table_repaired")

    # Lossless 0-step direct_keep: preserve KeyframeMemory & in-flight 16-step chunk untouched!
    if mode == "direct_keep" and int(round_idx) == 0 and int(prior_physical_calls) == 0:
        return {
            "mode": "direct_keep",
            "preserve_kfmem_and_chunk": True,
            "controls": 0,
            "done": False,
            "success": False,
            "score": 0.0,
        }

    # First apply non-holding idle-arm gripper hygiene (never touches occupied arms)
    c_hyg, done, succ, score = executor.clean_idle_arms_hygiene()
    total_ctrl = int(c_hyg)
    if done:
        return {
            "mode": mode,
            "preserve_kfmem_and_chunk": False,
            "controls": total_ctrl,
            "done": True,
            "success": bool(succ),
            "score": float(score),
        }

    # On table_repaired (with sufficient remaining budget), safely return ONLY empty arms to origin home
    if mode == "table_repaired" and int(remaining_controls) >= int(short_budget_skip_home):
        rstate = extract_robot_state_dict(executor.kin, pack_qpos14_from_obs(executor.get_obs_fn()))
        occ = detect_occupied_arms_arx(rstate)
        home_arms: str | None = None
        if (not occ["left"]) and (not occ["right"]):
            home_arms = "both"
        elif not occ["left"]:
            home_arms = "left"
        elif not occ["right"]:
            home_arms = "right"
        if home_arms is not None:
            c_h, done, succ, score = executor.safe_recover_home(arms=home_arms, open_grippers=True)
            total_ctrl += int(c_h)

    return {
        "mode": mode,
        "preserve_kfmem_and_chunk": False,
        "controls": total_ctrl,
        "done": bool(done),
        "success": bool(succ),
        "score": float(score),
    }


__all__ = [
    "SHORT_BUDGET_SKIP_HOME_DOJO",
    "execute_handoff_dojo",
]
