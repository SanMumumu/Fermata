"""Public Lite decisions. Offline and live use the same two views and prompt."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


WIRE = "libero-plus-lite-calls-v1"
VARIANTS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S7P", "S6PX", "S7PX", "S8PX")
MAX_TURNS = 16
RECEIPT_KEYS = {"call", "ok", "executed", "steps", "remaining_steps", "remaining_calls", "finished", "value", "error"}


def public_context(executed_actions, turns):
    actions = np.asarray(executed_actions, dtype=np.float64)
    if actions.size and (actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all()):
        raise ValueError("Expected measured action history as rows of seven values")
    recent = []
    for item in turns[-MAX_TURNS:]:
        if set(item) != {"program", "receipt"} or not isinstance(item["program"], str):
            raise ValueError("Expected a completed Lite program and its public receipt")
        receipt = item["receipt"]
        if not isinstance(receipt, dict) or set(receipt) - RECEIPT_KEYS or "ok" not in receipt:
            raise ValueError("Non-Lite receipt in public history")
        recent.append({"program": item["program"], "receipt": receipt})
    value = {"executed_actions": actions[-24:].tolist(), "turns": recent}
    json.dumps(value, allow_nan=False)
    return value


def record_decision(arm_dir, index, observation, executed_actions, turns, program):
    """Write decision-time data before the action executes. Outcomes live elsewhere."""
    directory = Path(arm_dir)
    folder = directory / "public"
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for name, view in zip(("agentview", "wrist"), observation.tool_views()):
        path = folder / f"decision-{index:03d}-{name}.png"
        if path.exists():
            raise FileExistsError(path)
        Image.fromarray(view).save(path)
        images.append(str(path.relative_to(directory)))
    row = {"turn": index, "instruction": observation.instruction, "images": images,
           "proprio": observation.proprio.tolist(), **public_context(executed_actions, turns),
           "program": program}
    with (directory / "lite_decisions.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def compact_history(turns):
    """Keep the current public measurements and correction state without replaying old scenes."""
    count = 0
    elapsed = 0
    scene = {}
    measurements = {}
    for turn in turns:
        receipt = turn["receipt"]
        elapsed += receipt.get("steps", 0)
        value = receipt.get("value") or {}
        call = receipt.get("call")
        if call == "correct":
            count += 1
        # Preserve the latest observation even when it was invalid; do not revive an older valid target.
        for field in ("target","goal"):
            measured = value.get(field)
            if measured is None:
                if field == "goal" and call == "inspect":
                    measurements.pop(field, None)
                continue
            public = {k:measured[k] for k in (
                "name","valid","position_m","center_m","center_uncertainty_m","camera",
                "quality_flags","occlusion","grounding_status","coordinate_frame",
                "top_z_m","bottom_z_m") if k in measured}
            measurements[field] = elapsed, public
        if value.get("robot"):
            measurements["robot"] = elapsed, dict(value["robot"])
        feedback = {k:receipt[k] for k in (
            "call","ok","executed","steps","remaining_steps","remaining_calls","finished","error")
            if k in receipt}
        feedback.update({k:value[k] for k in (
            "operation","reached","stop","controller_call","expected_effect","operation_ok","operation_steps",
            "eef_delta_m","gripper_open_delta","target_delta_m","correspondence","tracking_status",
            "object_motion_resolution_m","effect","motion_check") if k in value})
        latest = {"program":turn["program"],"feedback":feedback}
        scene["last_call"] = latest
        if call == "correct":
            scene["last_correction"] = latest
            if not receipt.get("ok") and receipt.get("error"):
                scene["last_refused_or_stopped_correction"] = latest
    if scene.get("last_refused_or_stopped_correction") is not None and scene.get("last_refused_or_stopped_correction") is scene.get("last_correction"):
        del scene["last_refused_or_stopped_correction"]
    # The most recent call already contains the most recent correction in this case.
    if scene.get("last_correction") and scene["last_call"] is scene["last_correction"]:
        del scene["last_correction"]
    for name,(at,measured) in measurements.items():
        scene[name] = {**measured,"steps_since_measurement":elapsed-at}
    scene["correction_count"] = count
    return scene


def build_chat(variant, instruction, images, proprio, context):
    from rua_dualmode.libero.agent_harness.physical_pixel_wire import instructions, PHYSICAL_VARIANTS, scene as physical_scene

    if variant not in VARIANTS or len(images) != 2 or not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Expected a Lite training variant, public task and current head/wrist RGB")
    context = public_context(context["executed_actions"], context["turns"])
    history = context["turns"][-(MAX_TURNS if variant == "S3" else 1):]
    # S1 archives expose calibrated robot-base pose via the tool receipt. Raw
    # Plus world-frame proprio and previous OSC actions are additional S3 inputs.
    scene = {"task": instruction, "previous_calls": history}
    if variant in {"S4","S5"}:
        scene = {"task":instruction, **compact_history(context["turns"])}
    if variant in PHYSICAL_VARIANTS:
        scene=physical_scene(variant,instruction,context["turns"],compact_history)
    if variant in {"S3","S4","S5",*PHYSICAL_VARIANTS}:
        state = np.asarray(proprio, dtype=float)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected the 8D measured Plus proprio vector")
        scene["proprio_xyz_rotvec_fingers"] = state.round(5).tolist()
        if variant not in ("S6","S6PX"):
            scene["executed_actions"] = np.asarray(context["executed_actions"][-8:]).round(4).tolist()
    content = []
    for im in images:
        if not isinstance(im, Image.Image):
            im = Image.fromarray(im)
        content.append({"type": "image", "image": im.convert("RGB").resize((224, 224))})
    content.append({"type": "text", "text": json.dumps(scene, sort_keys=True, separators=(",", ":"), allow_nan=False)})
    return [
        {"role": "system", "content": [{"type": "text", "text": instructions(variant) + "\nReturn exactly one call, with no prose."}]},
        {"role": "user", "content": content},
    ]


def row_chat(row, variant):
    # The rollout record contains outcome-free public inputs and a separate label.
    images = []
    for name in row["images"]:
        with Image.open(name) as im:
            images.append(im.convert("RGB"))
    return build_chat(variant, row["instruction"], images, row.get("proprio"), row)
