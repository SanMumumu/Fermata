"""Versioned physical SFT wire with the same four tools, real-valued millimetres and optional current-view marks."""
import ast
from functools import lru_cache
from pathlib import Path
import hashlib
from rua_dualmode.libero.agent_harness import physical_prefix_wire as parent
from rua_dualmode.libero.agent_harness import lite_units as lite_units
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint

PIXEL_VARIANTS={"S6PX":"S6","S7PX":"S7","S8PX":"S8"}
PHYSICAL_VARIANTS=(*parent.PHYSICAL_VARIANTS,*PIXEL_VARIANTS)
MM_VARIANTS=(*parent.MM_VARIANTS,*PIXEL_VARIANTS)

def validation(variant,program):
    if variant in PIXEL_VARIANTS:
        from rua_dualmode.libero.agent_harness.physical_pixels import parse_pixel_call
        return parse_pixel_call(program)
    from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
    return parse_call(program)


def marked_inspect(program):
    try:
        node=ast.parse(program.strip(),mode="eval").body
    except (ValueError,SyntaxError,RecursionError,AttributeError):
        return False
    return isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="inspect" and any(k.arg=="points" for k in node.keywords)


def decode_for(variant, raw):
    if variant in PIXEL_VARIANTS and marked_inspect(raw):
        validation(variant,raw)
        return raw
    return lite_units.decode_program(raw)


def supervision(variant, program):
    if variant in PIXEL_VARIANTS:
        validation(variant,program)
        if marked_inspect(program):return program
        return lite_units.supervision("S5",program)
    return parent.supervision(variant,program)


def instructions(variant):
    if variant not in PIXEL_VARIANTS:return parent.instructions(variant)
    from rua_dualmode.libero.agent_harness.physical_pixels import GUIDE
    return parent.instructions("S7P") + "\n" + GUIDE


@lru_cache(maxsize=20)
def contract_digest(variant):
    if variant not in PIXEL_VARIANTS:return parent.contract_digest(variant)
    return fingerprint({"semantic_version":"physical-pixels-v2","variant":variant,"instructions":instructions(variant),
                        "source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "previous_wire":parent.contract_digest("S7P"),"action_units":lite_units.contract_digest("S5")})


def scene(variant,instruction,turns,compact):
    if variant not in PIXEL_VARIANTS:return parent.scene(variant,instruction,turns,compact)
    arm=PIXEL_VARIANTS[variant]
    result=parent.scene("S6" if arm=="S6" else "S7P",instruction,turns,compact)
    # All arms receive current read-only geometry. Only the feedback arms see effects, prior corrections
    # or state carried across an intervening physical action. Drop file paths and all audit identifiers.
    elapsed=0
    for turn in reversed(turns):
        receipt=turn["receipt"];v=receipt.get("value") or {}
        if elapsed>0 and arm=="S6":break
        window=v.get("release_window")
        if window and "release_window" not in result:
            result["release_window"]={k:window[k] for k in ("status","target","goal","estimated_drop_m","contained_fraction","reason") if k in window}
        candidates=v.get("pixel_candidates")
        if candidates and "current_pixels" not in result and elapsed==0:
            keep={}
            for label,record in candidates.items():
                if isinstance(record,dict):
                    keep[label]={k:record[k] for k in ("front","wrist","points","distance_to_eef_m","reason") if k in record}
            result["current_pixels"]=keep
        elapsed+=receipt.get("steps",0)
    return result
