"""Local geometry demonstrator. Its entire input is also available at student inference."""
import re

import numpy as np


def subject(task):
    """Select the locally manipulated object from the published language instruction."""
    text = re.split(r"\s+(?:view|initstate|moved|level\s*\d+|sample\s*\d+)\b", task.lower().replace("_"," "))[0]
    if re.match(r"open (?:the )?(middle|top|bottom) drawer", text):
        return re.search(r"(middle|top|bottom) drawer",text).group(0) + " handle"
    if text.startswith("turn on the stove"):
        return "stove knob"
    argument = re.sub(r"^(pick up|put|push|place|take|move|grab|lift)\s+(?:both\s+)?(?:the\s+)?", "", text)
    # Preserve a spatial qualifier when the instruction disambiguates multiple bowls.
    if "black bowl" in argument and (" and place" in argument or " and put" in argument):
        return re.split(r" and (?:place|put)", argument, maxsplit=1)[0][:130]
    name = re.split(r"\s+(?:and|in|into|on|to|onto|from|inside|at)\s+",argument,maxsplit=1)[0].strip(" .")
    return (name or "target object")[:130]


def command(delta, target, steps):
    v=np.asarray(delta,dtype=float)
    v*=min(1.0,.105/max(1e-9,float(np.linalg.norm(v))))
    xyz=[round(float(x),3) for x in v]
    return f"correct('delta', target={target!r}, parameters={{'xyz':{xyz!r}}}, max_steps={steps})"


def jaws(name, target):
    return f"correct('gripper', target={target!r}, parameters={{'command':{name!r}}}, max_steps=14)"


def finish(reason):
    return f"return_act({reason!r})"


def geometry_call(observation, executed_actions, turns):
    """Attempt one local alignment or grasp repair; hand transport and placement back to OFT."""
    name=subject(observation.instruction)
    if not turns:
        return f"inspect({name!r})"
    receipt=turns[-1]["receipt"]
    value=receipt["value"]
    kind=receipt["call"]
    left=receipt["remaining_steps"]
    attempts=sum(t["receipt"]["call"]=="correct" for t in turns)
    if kind=="correct":
        if receipt["executed"]:
            return f"verify({name!r}, expected_effect='local correction')"
        failed_open = "'command':'open'" in turns[-1]["program"]
        loaded = float(value.get("robot",{}).get("wrist_force_n") or 0.) > 10.
        if failed_open and loaded and "contact_force" in str(receipt["error"]):
            return f"correct('gripper', target={name!r}, parameters={{'command':'release'}}, max_steps=10)"
        return finish("guard rejected correction")
    if kind=="inspect" and not value.get("target",{}).get("valid"):
        # Abstain on missing depth or an occluded region; never substitute a simulator pose.
        return finish("target not localized")
    if kind not in {"inspect","verify"} or left<4 or attempts>=3:
        return finish("return to native control")
    target=value.get("target") or {}
    if not target.get("valid"):
        return finish("target measurement unavailable")
    if kind=="verify":
        effect=value.get("target_delta_m")
        if value.get("correspondence")=="supported" and effect is not None and effect[2]>.012:
            return finish("measured object lift")
    p=target.get("center_m")
    uncertainty=target.get("center_uncertainty_m")
    if p is None or (isinstance(uncertainty,(float,int)) and uncertainty>.035):
        p=target["position_m"]
    robot=value["robot"]
    eef=np.asarray(robot["eef_position_m"])
    xyz=np.asarray(p)
    if xyz.shape!=(3,) or not np.isfinite(xyz).all():
        return finish("invalid geometry")
    d=xyz-eef
    xy=float(np.linalg.norm(d[:2]))
    aperture=float(robot["gripper_open_fraction"])
    closed_command=len(executed_actions)>0 and executed_actions[-1][-1]>0
    specialized=name.endswith("handle") or name=="stove knob"
    if closed_command and .12<aperture<.83 and xy<.043 and abs(d[2])<.075:
        if attempts:
            return finish("grip near target")
        # A brief local lift tests an apparent grip. Only later tracking establishes object movement.
        return command([0,0,.04],name,min(24,left))
    if kind=="verify" and (value.get("operation_steps",0)==0 or np.linalg.norm(value["eef_delta_m"])<.002
                            and abs(value.get("gripper_open_delta",0))<.05):
        return finish("no measured response")
    if closed_command and aperture<.15 and (xy>.035 or abs(d[2])>.06):
        return jaws("open",name)
    if specialized and xy<.025 and abs(d[2])<.04:
        return finish("act at contact fixture")
    if xy<.022 and abs(d[2])<.032 and aperture>.55:
        return jaws("close",name)
    if attempts and xy<.024 and abs(d[2])<.035:
        return finish("local alignment reached")
    if xy>.040:
        # Clear the object/table during lateral approach. Only measured height is used.
        dz=np.clip(d[2]+.045,-.018,.045)
    else:
        dz=np.clip(d[2],-.055,.04)
    return command([d[0],d[1],dz],name,min(32,left))
