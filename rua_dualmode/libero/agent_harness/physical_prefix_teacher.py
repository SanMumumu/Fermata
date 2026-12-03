"""One conservative release after confirmed pre-handoff transport, then re-observe the outcome."""
from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_teacher import command, finish
from rua_dualmode.libero.agent_harness.physical_native_prefix import task_names
from rua_dualmode.libero.agent_harness.physical_teacher_reground import t3_reground_call


def prefix_release_call(observation, executed_actions, turns):
    if not turns:
        return t3_reground_call(observation,executed_actions,turns)
    calls=[parse_call(turn["program"]) for turn in turns]
    rec=turns[-1]["receipt"]
    val=rec.get("value") or {}
    name=next((a["target"] for n,a in reversed(calls) if n=="inspect"),None)
    last=calls[-1]
    actions=[(par,t["receipt"]) for (op,par),t in zip(calls,turns) if op=="correct"]
    open_sent=any(a["operation"]=="gripper" and a["parameters"]["command"]=="open" for a,_ in actions)
    if open_sent:
        if last[0]=="correct" and rec["executed"]:
            return f"verify({name!r}, expected_effect='object and support after opening')"
        if last[0]=="verify" and rec["remaining_steps"]>=18 and len(actions)==1:
            robot=val.get("robot") or {}
            if (robot.get("gripper_open_fraction",0)>.75 and robot.get("wrist_force_n",100)<14
                    and val.get("target",{}).get("valid")):
                return command([0,0,.020],name,min(26,rec["remaining_steps"]))
        return finish("measured release and visible support checked")
    if rec["call"]!="inspect":
        return finish("resume native control")
    proof=val.get("native_grasp") or {}
    window=val.get("release_window") or {}
    if (proof.get("status")=="supported" and window.get("status")=="aligned"
            and proof.get("target")==name and window.get("target")==name):
        return f"correct('gripper',target={name!r},parameters={{'command':'open'}},max_steps={min(44,rec['remaining_steps'])})"
    names,goal=task_names(observation.instruction)
    visited={a["target"] for op,a in calls if op=="inspect"}
    next_name=next((n for n in names if n not in visited),None)
    if proof.get("status")!="supported" and next_name and rec["remaining_calls"]>=3:
        return f"inspect({next_name!r},goal={goal!r})"
    return finish("preserve native grasp until source and release region are supported")
