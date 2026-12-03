"""Re-select one of the named task objects when a closed gripper and the first detection disagree."""
from __future__ import annotations

import re
from types import SimpleNamespace
import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import finish
from rua_dualmode.libero.agent_harness.physical_teacher import point, task_targets
from rua_dualmode.libero.agent_harness.physical_teacher_feedback import t3_feedback_call


def _held_query(name):
    item = "moka pot" if name == "moka pots" else name
    return f"the {item} directly between the two robot fingers"


def t3_reground_call(observation,executed_actions,turns):
    # Released official strings append scene edits; they are not object descriptions.
    semantic=re.split(r"\s+(?:add(?:ed)?|remove(?:d)?|sample|level)\s*[_-]?\s*\d+\b",
                      observation.instruction.lower().replace("_"," "),maxsplit=1)[0]
    wanted,goal=task_targets(semantic)
    text=SimpleNamespace(instruction=semantic)
    if not turns:
        return t3_feedback_call(text,executed_actions,turns)
    last=turns[-1]["receipt"]
    if last["call"]=="inspect" and last["remaining_calls"]>=3:
        value=last["value"]
        robot=value.get("robot") or {}
        eef=robot.get("eef_position_m")
        frac=robot.get("gripper_open_fraction",0.)
        recent=np.asarray(executed_actions,dtype=float)
        closing=bool(recent.ndim==2 and len(recent) and recent.shape[1]==7 and
                     recent[-1,-1]>.75 and np.mean(recent[-8:,-1]>.75)>=.75)
        active=closing and robot.get("commanded_open_fraction") is not None and robot["commanded_open_fraction"]<.25
        if active and .075<frac<.97 and eef is not None:
            source=point(value.get("target"))
            distant=source is None or np.linalg.norm(np.subtract(source,eef))>.105
            window=value.get("release_window") or {}
            ambiguous=(window.get("reason")=="inconsistent_or_occluded_identity" and
                       window.get("source_views") in {"unknown","contradicted"})
            if distant or ambiguous:
                already={params["target"] for op,params in map(lambda t:parse_call(t["program"]),turns)
                         if op=="inspect"}
                probes=[_held_query(n) for n in wanted]
                new=next((n for n in probes if n not in already),None)
                if new:
                    return f"inspect({new!r}, goal={goal!r})"
                return finish("task object cannot be identified in closing jaws")
    decision=t3_feedback_call(text,executed_actions,turns)
    # A resolved object motion can still disagree with the gripper trajectory.
    # Require the named object's supported grasp label before a further planar transfer.
    if last["call"]=="verify":
        earlier=[(parse_call(t["program"]),t["receipt"]) for t in turns]
        probed=any(op=="correct" and a["operation"]=="delta" and a["parameters"]["xyz"][2]>.015
                   and r["executed"] for (op,a),r in earlier)
        op,args=parse_call(decision)
        proof=last["value"].get("physical_progress") or {}
        if (probed and op=="correct" and args["operation"]=="delta"
                and np.linalg.norm(args["parameters"]["xyz"][:2])>.006
                and proof.get("levels",{}).get("L2",{}).get("status")!="supported"):
            return finish("held target identity after lift is unconfirmed")
    return decision
