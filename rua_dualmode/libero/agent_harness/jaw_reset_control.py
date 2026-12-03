"""Open-loop jaw-reset comparators on the standard guarded Lite tool interface."""
from rua_dualmode.libero.agent_harness.lite_teacher import command, finish, subject


def _fixed(observation, turns, kind):
    target = subject(observation.instruction)
    if not turns:
        return f"inspect({target!r})"
    prior = [t["receipt"] for t in turns if t["receipt"]["call"] == "correct"]
    if not prior and kind != "delta_only":
        return f"correct('gripper', target={target!r}, parameters={{'command':'open'}}, max_steps=16)"
    if len(prior) == int(kind != "delta_only"):
        if kind in {"fixed_sequence", "delta_only"}:
            return command([.001, .001, -.002], target, 32)
        if kind == "open_hold":
            # A second bounded open keeps the jaw command fixed for at most ten more ticks.
            return f"correct('gripper', target={target!r}, parameters={{'command':'open'}}, max_steps=10)"
    return finish("fixed intervention completed")


def comparator(kind):
    if kind not in {"open_only", "open_hold", "fixed_sequence", "delta_only"}:
        raise ValueError(kind)
    return lambda observation, executed_actions, turns: _fixed(observation, turns, kind)
