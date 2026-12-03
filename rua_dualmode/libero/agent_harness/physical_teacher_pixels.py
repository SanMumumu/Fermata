"""Request measured pixel candidates when the grasped task object and semantic views disagree."""
from rua_dualmode.libero.agent_harness.physical_pixels import parse_pixel_call
from rua_dualmode.libero.agent_harness.physical_teacher_reground import t3_reground_call


def _recipe_history(turns):
    history=[]
    for turn in turns:
        name,params=parse_pixel_call(turn["program"])
        if name=="inspect" and "points" in params:
            # Collapse the optional mark syntax for the previous teacher's state machine.
            # The complete causal public receipt and actually executed program remain archived.
            program=f"inspect({params['target']!r}, goal={params['goal']!r})"
            history.append({"program":program,"receipt":turn["receipt"]})
        else:
            history.append(turn)
    return history


def t3_pixel_call(observation,executed_actions,turns):
    canonical=_recipe_history(turns)
    if not turns:
        return t3_reground_call(observation,executed_actions,canonical)
    last=turns[-1]
    name,params=parse_pixel_call(last["program"])
    r=last["receipt"]
    v=r.get("value") or {}
    if name=="inspect" and "points" not in params and r.get("remaining_calls",0)>=3:
        source=(v.get("pixel_candidates") or {}).get("target")
        target=v.get("target") or {}
        goal=v.get("goal") or {}
        window=v.get("release_window") or {}
        uncertain=(not target.get("valid") or window.get("status")=="unknown"
                   or target.get("center_m") is None or bool(target.get("quality_flags")))
        if source and uncertain:
            points={k:source[k] for k in ("front","wrist")}
            gp=(v.get("pixel_candidates") or {}).get("goal")
            if gp and params["goal"] and (not goal.get("valid") or window.get("goal_views")=="contradicted"):
                points.update({"goal_front":gp["front"],"goal_wrist":gp["wrist"]})
            return f"inspect({params['target']!r}, goal={params['goal']!r}, points={points!r})"
    # Opening for a short first measured interval keeps the just-released surface observable.
    decision=t3_reground_call(observation,executed_actions,canonical)
    op,p=parse_pixel_call(decision)
    if (op=="correct" and p["operation"]=="gripper" and p["parameters"].get("command")=="open"
            and (v.get("release_window") or {}).get("status")=="aligned" and r["remaining_calls"]>=3):
        return f"correct('gripper', target={p['target']!r}, parameters={{'command':'open'}}, max_steps={min(10,r['remaining_steps'])})"
    return decision
