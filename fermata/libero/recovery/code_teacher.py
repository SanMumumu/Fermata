"""Deterministic program teacher. Inputs are public instruction and current proprioception."""
from __future__ import annotations

from textwrap import dedent, indent

from fermata.libero.agent_harness.physical_teacher import task_targets

SOURCE_MODEL = "deterministic_public_geometry_v1"
SOURCE_MODEL_REGROUND = "deterministic_public_geometry_v2"
SOURCE_MODELS = (SOURCE_MODEL, SOURCE_MODEL_REGROUND)


def _require_model(source_model):
    if source_model not in SOURCE_MODELS:
        raise ValueError(f"Unknown deterministic program teacher: {source_model}")


def _inspect(query="target"):
    return f"""sample = inspect({query})
if not sample['ok']:
    return
robot = sample['value']['robot']
force = robot['wrist_force_n']
if force is None or force >= 18:
    return_act('wrist load unavailable or high')
    return"""


# A completed verification request can return unknown correspondence. Distinguish
# observed end-effector response from object motion in both the code and the log.
def _verify(query="target"):
    return f"""if action['steps'] == 0:
    return
check = verify({query}, expected_effect='local correction')
if not check['ok']:
    return
effect = check['value']
travel = effect['eef_delta_m']
if effect['correspondence'] == 'supported' and effect['target_delta_m'] is not None:
    return_act('target displacement measured')
elif max(abs(travel[0]),abs(travel[1]),abs(travel[2])) >= 0.003:
    return_act('end effector moved')
elif abs(effect['gripper_open_delta']) >= 0.08:
    return_act('jaw aperture changed')
else:
    return"""


def _function(*blocks):
    return "def recover(target):\n" + indent("\n".join(blocks), "    ") + "\n"


def _alignment(limit=22, query="target"):
    return dedent(f"""\
        pos = sample['value']['target']['position_m']
        hand = robot['eef_position_m']
        dx = (pos[0] - hand[0]) * 1000
        dy = (pos[1] - hand[1]) * 1000
        dz = (pos[2] - hand[2]) * 1000
        scale = max(1, abs(dx)/{limit}, abs(dy)/{limit}, abs(dz)/{limit})
        step = [dx / scale, dy / scale, dz / scale]
        action = correct('delta_mm', target={query}, parameters={{'xyz':step}}, max_steps=32)""")


def _release():
    # Resume the existing opening register only when the independent measured
    # aperture still lags it. A change in measured jaw angle is recorded as such.
    return _function(_inspect(), """command = robot['commanded_open_fraction']
if command is None or command <= 0.8 or robot['gripper_open_fraction'] >= 0.35:
    return
action = correct('gripper', target=target, parameters={'command':'open'}, max_steps=44)
if action['steps'] == 0:
    return
check = verify(target, expected_effect='jaw contact or release')
if check['ok'] and check['value']['gripper_open_delta'] >= 0.08:
    return_act('measured jaw opening')
else:
    return""")


def generate_program(instruction, proprio=None, executed_actions=None, *, source_model=SOURCE_MODEL):
    """Choose release continuation, fixture alignment or approach from predecision inputs."""
    _require_model(source_model)
    names, goal = task_targets(instruction)
    target = names[0]
    # The public OFT state stores left and right finger positions in meters.
    # This coarse proposal is checked again against the actual controller register.
    narrow = proprio is not None and len(proprio) == 8 and abs(proprio[6] - proprio[7]) < 0.025
    if goal and narrow and not target.endswith(("handle", "knob")):
        return _release(), target
    if target.endswith(("handle", "knob")):
        return _function(_inspect(), _alignment(limit=14), _verify()), target
    decision = """pos = sample['value']['target']['position_m']
hand = robot['eef_position_m']
if max(abs(pos[0]-hand[0]),abs(pos[1]-hand[1])) < 0.018 and abs(pos[2]-hand[2]) < 0.025 and robot['gripper_open_fraction'] > 0.55:
    action = correct('gripper', target=target, parameters={'command':'close'}, max_steps=44)
else:\n""" + indent(_alignment(), "    ")
    return _function(_inspect(), decision, _verify()), target


def revise_program(instruction, source, turns, *, source_model=SOURCE_MODEL):
    """Resolve an observed failure. A safe exit is tagged separately by admissions."""
    _require_model(source_model)
    if not turns:
        return None
    last = turns[-1]["receipt"]
    target = task_targets(instruction)[0][0]
    reground = False
    if last["call"] == "inspect":
        if not last["ok"]:
            reground = True
        elif source != _release():
            return None
        # A narrow aperture alone proposed the release program. When the measured
        # register rules it out, switch to a short geometry-based alignment.
    elif last["call"] == "correct" and last["steps"] == 0:
        failure = (last.get("error") or "").lower()
        if "requested_cartesian_path_obstructed" not in failure:
            return _function("return_act('guard rejected the starting motion')"), target
    elif last["call"] == "verify":
        if not last["ok"] or not last["value"].get("operation_steps"):
            return _function("return_act('physical check inconclusive')"), target
        # Localize anew after a measured action with insufficient follow-through.
        reground = True
    else:
        return None
    if reground and source_model == SOURCE_MODEL_REGROUND:
        if len("the visible " + target) > 160:
            return _function("return_act('refined target exceeds localization budget')"), target
        query = "query = 'the visible ' + target"
        return _function(query, _inspect("query"), _alignment(9, "query"), _verify("query")), target
    inspection = _inspect()
    if reground:
        # Ground the same named object with a tighter public phrase, then use the
        # same name for correct/verify for the Lite current-tick binding contract.
        inspection = f"target = {('the visible ' + target)[:150]!r}\n" + inspection
    return _function(inspection, _alignment(limit=9), _verify()), target
