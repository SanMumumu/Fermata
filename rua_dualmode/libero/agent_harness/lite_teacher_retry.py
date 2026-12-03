"""Test one shorter step when a long lateral correction was rejected without motion."""
import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import command, finish, geometry_call as original


def geometry_call(observation, executed_actions, turns):
    if not turns:
        return original(observation, executed_actions, turns)
    last = turns[-1]
    receipt = last["receipt"]
    if receipt["call"] == "correct" and not receipt["executed"]:
        _, args = parse_call(last["program"])
        if (args["operation"] == "delta" and args["target"] is not None
                and str(receipt["error"]).startswith("Motion check:")
                and receipt["remaining_steps"] >= 16):
            delta = np.asarray(args["parameters"]["xyz"], dtype=float)
            length = float(np.linalg.norm(delta))
            if length > .035:
                return command(delta * (.022/length), args["target"], min(receipt["remaining_steps"],32))
        return original(observation, executed_actions, turns)
    if receipt["call"] == "verify" and len(turns) >= 3:
        before = turns[-3]["receipt"]
        if before["call"] == "correct" and not before["executed"]:
            return finish("short correction checked")
    return original(observation, executed_actions, turns)
