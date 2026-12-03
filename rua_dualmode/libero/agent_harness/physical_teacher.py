"""Two deterministic teachers for bounded public grasp, lift, transfer and release options."""
from __future__ import annotations

import re

import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import command, finish, subject


def task_targets(instruction):
    text = re.split(r"\s+(?:view|initstate|moved|level\s*\d+|sample\s*\d+)\b",
                    instruction.lower().replace("_", " "))[0].strip(" .")
    if text.startswith("open "):
        return [subject(text)], None
    if text.startswith("turn on"):
        return [subject(text)], None
    if text.startswith("put both "):
        match = re.match(r"put both (?:the )?(.+?) and (?:the )?(.+?) (?:in|on|into) (?:the )?(.+)$", text)
        if match:
            return [match[1], match[2]], match[3]
    # Use the first clause of a two-placement instruction for this local option.
    text = text.split(" and put the ")[0] if " and put the " in text and " and place" not in text else text
    stations = re.findall(r"(?:place it|put it|(?:^put|^push) .+?) (?:in|into|on top of|on|to the front of) (?:the )?(.+?)(?: and |$)", text)
    return [subject(text)], stations[-1].strip() if stations else None


def point(item):
    if not item or not item.get("valid"):
        return None
    for key in ("center_m","position_m"):
        raw = item.get(key)
        if raw is not None:
            p = np.asarray(raw,dtype=float)
            if p.shape == (3,) and np.isfinite(p).all():
                return p
    return None


def close_candidate(robot, xyz):
    """A candidate for a lift probe, not a possession label."""
    if xyz is None:
        return False
    eef=np.asarray(robot["eef_position_m"])
    delta=xyz-eef
    command_open=robot.get("commanded_open_fraction")
    return (command_open is not None and command_open < .25 and .085 <= robot["gripper_open_fraction"] <= .9
            and np.linalg.norm(delta[:2]) <= .075 and abs(delta[2]) <= .085)


def _inspect(name, goal):
    return f"inspect({name!r}, goal={goal!r})" if goal else f"inspect({name!r})"


def _jaws(name, state, remaining):
    # The existing driver may take forty ticks for an ordinary explicit close/open.
    limit=min(44,remaining)
    return f"correct('gripper', target={name!r}, parameters={{'command':{state!r}}}, max_steps={limit})"


def _move(delta,name,left,span=.028):
    delta=np.asarray(delta,dtype=float)
    length=np.linalg.norm(delta)
    step=delta*(min(1.,span/length) if length else 0.)
    return command(step,name,min(left,36))


def _latest_goal(turns):
    for turn in reversed(turns):
        v=turn["receipt"].get("value",{})
        if "goal" in v:
            return v.get("goal")
    return None


def _progress(value, level):
    return value.get("physical_progress",{}).get("levels",{}).get(level,{}).get("status")


def _place_zone(obj, goal):
    """Release only when the visible source/object geometry is close to the goal in XY and height."""
    center=point(goal)
    if center is None:
        return False
    distance=np.linalg.norm((obj-center)[:2])
    ceiling=goal.get("top_z_m")
    ceiling=float(ceiling) if isinstance(ceiling,(float,int)) and np.isfinite(ceiling) else center[2]
    return bool(distance <= .045 and -.018 <= obj[2]-ceiling <= .095)


def _grasp_point(target, eef, adaptive):
    pos=point(target)
    if not adaptive:
        return pos
    name=target["name"].lower()
    low,high=target.get("surface_bounds_min_m"),target.get("surface_bounds_max_m")
    if ("bowl" not in name and "plate" not in name) or low is None or high is None:
        return pos
    low, high=np.asarray(low), np.asarray(high)
    width=high[:2]-low[:2]
    if np.any(width<.045) or np.any(width>.19) or target.get("center_m") is None:
        return pos
    # An observed hollow vessel needs the fingers to straddle the rim. Use only fitted
    # public bounds and approach from the measured EEF side of that vessel.
    toward=eef[:2]-pos[:2]
    dist=np.linalg.norm(toward)
    if dist <= .006:
        return pos
    rim=pos.copy()
    rim[:2]+=toward/dist * np.min(width)*.38
    return rim


def _delta_for_grasp(target, robot, adaptive):
    eef=np.asarray(robot["eef_position_m"])
    pos=_grasp_point(target,eef,adaptive)
    delta=pos-eef
    if np.linalg.norm(delta[:2])>.027:
        delta[2]=np.clip(delta[2]+.025, -.009,.028)
    else:
        delta[2]=np.clip(delta[2]+.003,-.027,.025)
    return delta


def _decide(observation, executed_actions, turns, adaptive):
    names,goal_name=task_targets(observation.instruction)
    if not turns:
        return _inspect(names[0],goal_name)
    last=turns[-1]["receipt"]
    value=last.get("value") or {}
    programs=[parse_call(t["program"]) for t in turns]
    name=next(params["target"] for op,params in reversed(programs) if op=="inspect")
    last_op,params=programs[-1]
    if last_op=="correct":
        if last["executed"]:
            effect={"gripper":"jaw contact or release","delta":"object follows or separates from jaws",
                    "pose":"align gripper to target"}[params["operation"]]
            return f"verify({name!r}, expected_effect={effect!r})"
        if adaptive and sum(op=="inspect" for op,_ in programs)<2 and last["remaining_calls"]>=4:
            return _inspect(name,goal_name)
        return finish("guard rejected local correction")
    if last["remaining_steps"]<4 or last["remaining_calls"]<2:
        return finish("reserve native continuation")
    if last_op not in {"verify","inspect"}:
        return finish("return to native control")
    target=value.get("target")
    xyz=point(target)
    robot=value.get("robot")
    checks=sum(op=="inspect" for op,_ in programs)
    if xyz is None or not robot:
        if adaptive and checks<2 and last["remaining_calls"]>=4:
            return _inspect(name,goal_name)
        return finish("local target measurement unavailable")
    left=last["remaining_steps"]
    eef=np.asarray(robot["eef_position_m"])
    jaws=robot["gripper_open_fraction"]
    force=robot.get("wrist_force_n")
    if force is None or not np.isfinite(force) or force>=18.:
        return finish("no ordinary motion under unmeasured or high wrist load")
    corrected=[(p,t["receipt"]) for (op,p),t in zip(programs,turns) if op=="correct"]
    last_command=corrected[-1][0] if corrected else None
    if last_command and last_command["operation"]=="gripper" and last_command["parameters"]["command"]=="open":
        if _place_zone(xyz,_latest_goal(turns)):
            return finish("release verified; resume native control")
        if not adaptive or len(corrected)>1 or jaws<.65:
            return finish("jaw opening checked")
    if len(corrected)>=4:
        return finish("bounded local option complete")
    goal=_latest_goal(turns)
    inside=_place_zone(xyz,goal)
    if adaptive and not corrected and len(names)>1 and inside and name==names[0] and jaws>.7:
        return _inspect(names[1],goal_name)
    holding=close_candidate(robot,xyz)
    if _progress(value,"L2")=="supported" or _progress(value,"L3")=="supported" and holding:
        holding=True
    fixture="handle" in name or name=="stove knob"
    proximity=xyz-eef
    if holding:
        if fixture:
            if corrected and last_command["operation"]=="delta":
                return finish("local fixture motion checked")
            # The commanded outward side is chosen from the public robot approach,
            # not from a BDDL joint axis or the state of the drawer.
            toward=eef[:2]-xyz[:2]
            if np.linalg.norm(toward)<.008:
                toward=-xyz[:2]
            toward=.027*toward/max(.001,np.linalg.norm(toward))
            return _move([*toward,.003],name,left)
        if inside and goal_name:
            return _jaws(name,"open",left)
        previous_lift=any(p["operation"]=="delta" and
                          p["parameters"]["xyz"][2]>.015 and r["executed"] for p,r in corrected)
        if not previous_lift:
            return _move([0,0,.032],name,left,span=.032)
        if not adaptive:
            return finish("lift probe verified")
        displacement=value.get("physical_progress",{}).get("object_displacement_m")
        coupled=(value.get("physical_progress") or {}).get("co_motion")
        trustworthy=_progress(value,"L2")=="supported" or (_progress(value,"L3")=="supported"
                       and displacement is not None and coupled not in (None,False,"unknown","contradicted"))
        if trustworthy and point(goal) is not None:
            travel=point(goal)-xyz
            travel[2]=np.clip(travel[2]+.038,0.,.022)
            return _move(travel,name,left,span=.032)
        return finish("retention uncertain after lift")
    if adaptive and last_op=="verify" and _progress(value,"L3")=="contradicted" and checks<2:
        return _inspect(name,goal_name)
    if jaws<.23 and np.linalg.norm(proximity)>.055:
        if adaptive:
            return _jaws(name,"open",left)
        return finish("no visible target in closed jaws")
    delta=_delta_for_grasp(target,robot,adaptive)
    if np.linalg.norm(delta[:2])<.029 and abs(delta[2])<.035:
        if jaws>.53:
            return _jaws(name,"close",left)
        # For an already-closing hand a small guarded lift tests, rather than assumes,
        # contact. Open or neutral command over a small aperture is not a grasp.
        if robot.get("commanded_open_fraction") is not None and robot["commanded_open_fraction"]<.25:
            return _move([0,0,.026],name,left)
        return finish("gripper state ambiguous")
    if corrected and last_command["operation"]=="gripper" and not adaptive:
        return finish("contact attempt checked")
    return _move(delta,name,left,span=.022 if adaptive else .028)


def t1_call(observation, executed_actions, turns):
    return _decide(observation,executed_actions,turns,adaptive=False)


def t3_call(observation, executed_actions, turns):
    return _decide(observation,executed_actions,turns,adaptive=True)
