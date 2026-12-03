"""Physical student prompts and checkpoint identities layered on the immutable S5 output codec."""
import hashlib
from functools import lru_cache
from pathlib import Path

from rua_dualmode.libero.agent_harness import lite_units as lite_units
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint

PHYSICAL_VARIANTS = ("S6", "S7", "S8")
MM_VARIANTS = ("S5", *PHYSICAL_VARIANTS)
GUIDE = (
    "Inspect the relevant object and its destination when necessary. Read calibrated surface measurements in robot_base. "
    "A supported L2 means a visually associated object stayed with the closed gripper. L3 means measured object movement. "
    "L4 means a verified placement relation change. Unknown or occluded objects need re-observation. "
    "Choose one bounded local correction or return_act when the current native approach is appropriate."
)


def instructions(variant):
    if variant in PHYSICAL_VARIANTS:
        return lite_units.instructions("S5") + "\n" + GUIDE
    return lite_units.instructions(variant)


def supervision(variant, program):
    return lite_units.supervision("S5" if variant in PHYSICAL_VARIANTS else variant, program)


@lru_cache(maxsize=8)
def contract_digest(variant):
    if variant not in PHYSICAL_VARIANTS:
        return lite_units.contract_digest(variant)
    return fingerprint({"physical_version":"physical-v2-public-calls-v1", "input":"measurement_only" if variant=="S6" else "feedback",
                        "codec":lite_units.contract_digest("S5"),"instructions":instructions(variant),
                        "wire_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def scene(variant, task, turns, compact):
    """Select only causal public fields. Full object/evaluator proof files stay outside the prompt."""
    latest=compact(turns)
    if variant=="S6":
        # Names synchronize the tool round. No previous receipt status, action/effect, request arguments
        # or action history is available in this observation-only ablation.
        state={k:latest[k] for k in ("target","goal","robot") if k in latest}
        for k,v in state.items():
            state[k]={key:value for key,value in v.items() if key!="steps_since_measurement"}
        return {"task":task,**state,"last_operation":turns[-1]["receipt"]["call"] if turns else None}
    data={"task":task,**latest}
    physical=[]
    for turn in turns:
        value=turn["receipt"].get("value") or {}
        progress=value.get("physical_progress")
        if not progress:continue
        physical.append({k:progress[k] for k in ("target","goal","association","levels","object_displacement_m",
                                                  "resolution_m","co_motion","before_tick","after_tick") if k in progress})
    if physical:data["recent_verified_effects"]=physical[-3:]
    return data
