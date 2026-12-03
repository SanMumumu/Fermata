"""Versioned view of public pre-handoff grasp and release observations for a feedback student."""
from functools import lru_cache
import hashlib
from pathlib import Path

from rua_dualmode.libero.agent_harness import physical_wire as original
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint

PHYSICAL_VARIANTS=(*original.PHYSICAL_VARIANTS,"S7P")
MM_VARIANTS=(*original.MM_VARIANTS,"S7P")


def instructions(variant):
    if variant!="S7P":return original.instructions(variant)
    return original.instructions("S7")+(
        " native_grasp describes the earlier native action prefix, not a recovery success. "
        "release_window is the visible destination footprint and estimated opening height. "
        "Check its evidence age and confirm the target is still held before opening. "
        "opening_track covers only the actual jaw-opening interval.")


def supervision(variant,program):
    return original.supervision("S7" if variant=="S7P" else variant,program)


@lru_cache(maxsize=16)
def contract_digest(variant):
    if variant!="S7P":return original.contract_digest(variant)
    return fingerprint({"variant":variant,"parent_input":original.contract_digest("S7"),
                        "instructions":instructions(variant),"source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def scene(variant,task,turns,compact):
    if variant!="S7P":return original.scene(variant,task,turns,compact)
    state=original.scene("S7",task,turns,compact)
    fields={
        "release_window":("status","reason","target","goal","contained_fraction","estimated_drop_m","source_views","goal_views"),
        "native_grasp":("status","source","target","goal","before_tick","after_tick","object_displacement_m"),
        "opening_track":("target","intervals","L3","ticks","source","supported_interval"),
        "control_feedback":("requested_gripper","jaw_command_before","jaw_command_after","started_with_aperture",
                            "control_allowance","used_full_allowance","gripper_target_source"),
    }
    expected=(state.get("target") or {}).get("name")
    age=0
    for turn in reversed(turns):
        r=turn["receipt"]
        value=r.get("value") or {}
        for name,keys in fields.items():
            value_field=value.get(name)
            if not isinstance(value_field,dict) or name in state:continue
            if value_field.get("target") not in (None,expected):continue
            state[name]={k:value_field[k] for k in keys if k in value_field}
            state[name]["steps_since_measurement"]=age
        age+=r.get("steps",0)
    return state
