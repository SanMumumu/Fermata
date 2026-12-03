"""Feedback-conditioned alternative paths and release checks through unchanged physical guards."""
from __future__ import annotations

import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import command, finish
from rua_dualmode.libero.agent_harness.physical_teacher import close_candidate, point, t3_call


def landmarks(turns):
    target=goal=None
    window=None
    for turn in reversed(turns):
        value=turn["receipt"]["value"] or {}
        if target is None and value.get("target"):
            target=value["target"]
        if goal is None and value.get("goal"):
            goal=value["goal"]
        if window is None and "release_window" in value:
            window=value["release_window"]
    return target,goal,window or {}


def clearance_paths(obj, goal, eef, carried):
    toward=(goal-obj)[:2] if carried and goal is not None else (obj-eef)[:2]
    norm=np.linalg.norm(toward)
    if norm<=.005:
        return [[0.,0.,.018]]
    u=toward/norm
    # The second choice combines lift with a task directed component. Each choice
    # is sent to the original, separately guarded controller as a new literal request.
    return [[.020*u[0],.020*u[1],0.],[.012*u[0],.012*u[1],.012],[0.,0.,.018]]


def _new_direction(vector,used):
    v=np.asarray(vector,float)
    for before in used:
        b=np.asarray(before,float)
        if np.linalg.norm(b)>1e-6 and np.dot(b,v)/(np.linalg.norm(b)*np.linalg.norm(v))>.94:
            return False
    return True


def _semantic_retry(name):
    if "moka pot" in name:
        return "the single moka pot closest to the robot fingers"
    if any(x in name for x in ("sauce","juice","milk","dressing","cream cheese","pudding","butter","soup")):
        return f"the container or package labeled {name}"
    if "bowl" in name:
        return f"the visible rim of the {name}"
    return None


def t3_feedback_call(observation,executed_actions,turns):
    if not turns:
        return t3_call(observation,executed_actions,turns)
    calls=[parse_call(t["program"]) for t in turns]
    current_args=calls[-1][1]
    last=turns[-1]["receipt"]
    name=next(a["target"] for op,a in reversed(calls) if op=="inspect")
    goal_name=next(a.get("goal") for op,a in reversed(calls) if op=="inspect")
    target,goal,window=landmarks(turns)
    obj=point(target)
    dest=point(goal)
    robot=last["value"].get("robot",{})
    left=last["remaining_steps"]
    previous=[(a,t["receipt"]) for (op,a),t in zip(calls,turns) if op=="correct"]
    opened=any(a["operation"]=="gripper" and a["parameters"]["command"]=="open" and r["executed"]
               for a,r in previous)
    if last["call"]=="correct" and last["executed"]:
        expected="check released object and visible support" if opened else "check contact and tracked object motion"
        return f"verify({name!r}, expected_effect={expected!r})"
    if left<6 or last["remaining_calls"]<2:
        return finish("reserve native suffix")
    if (last["call"]=="inspect" and obj is None and sum(op=="inspect" for op,_ in calls)==1):
        alternative=_semantic_retry(name)
        if alternative and alternative!=name:
            return f"inspect({alternative!r}, goal={goal_name!r})"
    if "eef_position_m" not in robot or obj is None:
        return finish("uncertain identity after re-localization")
    eef=np.asarray(robot["eef_position_m"])
    force=robot.get("wrist_force_n")
    loaded=close_candidate(robot,obj)
    jaws=robot["gripper_open_fraction"]
    if force is None or not np.isfinite(force) or force>=18:
        return finish("preserve guarded handoff under uncertain load")
    aligned=window.get("status")=="aligned"
    if last["call"]=="verify" and opened:
        if last["value"].get("physical_progress",{}).get("levels",{}).get("L4",{}).get("status")=="supported":
            return finish("visible placement verified")
        # After an actual opening at the destination, uncover the view once.
        if previous[-1][0]["operation"]=="gripper" and jaws>.6 and aligned:
            return command([0,0,.022],name,min(24,left))
        return finish("release effects checked")
    if last["call"]=="correct":
        if current_args["operation"]=="gripper":
            return finish("jaw request rejected")
        error=str(last["error"])
        if "unsafe_initial_geometry" in error or "self_collision" in error:
            return finish("starting geometry unsafe")
        if "requested_cartesian_path_obstructed" not in error and "Carried-surface sweep" not in error:
            return finish("controller rejected local request")
        # When over the measured destination, opening in place is an independent
        # decision. It is still subject to fixed-pose, force and jaw protections.
        if loaded and aligned and not opened:
            return f"correct('gripper', target={name!r}, parameters={{'command':'open'}}, max_steps={min(44,left)})"
        blocked=[]
        for a,r in reversed(previous):
            if r["executed"] or a["operation"]!="delta":
                break
            blocked.append(a["parameters"]["xyz"])
        if len(blocked)<3 and left>=12:
            for vec in clearance_paths(obj,dest,eef,loaded):
                if _new_direction(vec,blocked):
                    return command(vec,name,min(26,left))
        return finish("guard blocked distinct local paths")
    if loaded and aligned and not opened:
        return f"correct('gripper', target={name!r}, parameters={{'command':'open'}}, max_steps={min(44,left)})"
    if last["call"]=="verify" and loaded and dest is not None and not aligned:
        proof=last["value"].get("physical_progress") or {}
        co=proof.get("co_motion") or {}
        # Fresh metric motion alone cannot establish attachment.
        if proof.get("levels",{}).get("L2",{}).get("status")=="supported" and co.get("closed_with_measured_aperture"):
            return command(clearance_paths(obj,dest,eef,True)[0],name,min(32,left))
    base=t3_call(observation,executed_actions,turns)
    op,args=parse_call(base)
    if op=="correct" and args["operation"]=="gripper" and args["parameters"]["command"]=="open":
        signed=[float(a[-1]) for a in executed_actions[-8:]]
        if loaded and not aligned:
            return finish("no visible release region")
        if signed and signed[-1]<0 and not aligned:
            return finish("native jaw opening already in progress")
    return base
