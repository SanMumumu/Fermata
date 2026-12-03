"""One public vertical clearance request after the standard teacher's lateral path is blocked."""

import math

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import finish, geometry_call as base_call


def geometry_call(observation, executed_actions, turns):
    if not turns:
        return base_call(observation, executed_actions, turns)
    last = turns[-1]
    receipt = last["receipt"]
    if receipt["call"] == "verify" and receipt["value"].get("expected_effect") == "vertical clearance":
        return finish("clearance checked; return to native control")
    if receipt["call"] != "correct":
        return base_call(observation, executed_actions, turns)
    _, args = parse_call(last["program"])
    if args["operation"] != "delta":
        return base_call(observation, executed_actions, turns)
    dx, dy, dz = args["parameters"]["xyz"]
    if [dx, dy, dz] == [0, 0, .03]:
        if receipt["executed"]:
            return f"verify({args['target']!r}, expected_effect='vertical clearance')"
        return finish("vertical clearance blocked")
    value = receipt["value"]
    force = value.get("robot", {}).get("wrist_force_n")
    obstruction = (receipt.get("error") or "").startswith("Motion check: requested_cartesian_path_obstructed")
    if (not receipt["executed"] and obstruction and args["target"] is not None
            and math.hypot(dx, dy) >= .025 and force is not None and math.isfinite(force)
            and 0 <= force <= 10 and receipt["remaining_steps"] >= 12):
        # The public controller repeats collision, reachability, speed and contact checks
        # for this different path. The reject receipt consumed no physical time.
        return f"correct('delta', target={args['target']!r}, parameters={{'xyz':[0,0,0.03]}}, max_steps=24)"
    return base_call(observation, executed_actions, turns)
