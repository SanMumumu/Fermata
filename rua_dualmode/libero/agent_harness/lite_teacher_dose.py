"""Short Cartesian waypoints with the same target, direction, tools and program budget."""
import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import command, geometry_call as geometry


def geometry_call(observation, executed_actions, turns):
    program = geometry(observation, executed_actions, turns)
    operation, kw = parse_call(program)
    if operation == "correct" and kw["operation"] == "delta":
        delta = np.asarray(kw["parameters"]["xyz"], dtype=float)
        distance = float(np.linalg.norm(delta))
        if distance > .022:
            return command(delta * (.022 / distance), kw["target"], kw["max_steps"])
    return program
