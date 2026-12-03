"""Identical public prompts, template expansion and skill selection at fit and deployment."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from rua_dualmode.libero.agent_harness.lite_units import decode_program
from rua_dualmode.libero.agent_harness.lite_wire import compact_history, public_context
from rua_dualmode.libero.agent_harness.physical_teacher import task_targets
from rua_dualmode.libero.agent_harness.physical_wire import scene as physical_scene
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint

WIRE = "libero-plus-code-recovery-v1"
VARIANTS = ("Code-C1-Template", "Code-C1", "Code-C2", "Code-C3")
REPAIR = {"Code-C2", "Code-C3"}
TEMPLATE = """def recover(target):
    measurement = inspect(target)
    if not measurement['ok']:
        return_act('target not localized')
        return
    correct({operation!r}, target=target, parameters={parameters!r}, max_steps={max_steps})
    verify(target)
    return_act('handoff after measurement')"""
TEMPLATE_INSTRUCTIONS = (
    "Predict only one JSON object with keys operation, parameters and max_steps. "
    "operation is delta_mm (parameters: xyz, millimeters) or gripper "
    "(parameters: command, open/close/release). max_steps is a positive integer at most 128. "
    "The host will execute this fixed template:\n" + TEMPLATE
)
GENERATE = "Write one complete recovery function. Output its raw source without Markdown or commentary."
REVISE = "Revise the preceding source using the available validation and tool feedback. " + GENERATE


def template_program(params):
    if not isinstance(params, dict) or set(params) != {"operation", "parameters", "max_steps"}:
        raise ValueError("Template requires operation, parameters and max_steps")
    if params["operation"] not in ("delta_mm", "gripper") or type(params["max_steps"]) is not int:
        raise ValueError("Invalid template operation or max_steps")
    # The very same Lite signature, units codec and motion limit apply to the projection.
    decode_program("correct(%r, parameters=%r, max_steps=%r)" %
                   (params["operation"], params["parameters"], params["max_steps"]))
    return TEMPLATE.format(**params)


def select_fixed_skill(instruction, rules, library):
    """Ordered literal task phrases are fixed at freeze time; no observations or outcome labels."""
    names = {entry["name"]: entry for entry in library.catalog()}
    for rule in rules:
        if (set(rule) != {"contains", "name"} or rule["name"] not in names
                or not isinstance(rule["contains"], str) or not rule["contains"].strip()):
            raise ValueError("Invalid frozen skill rule")
    text = instruction.casefold()
    for rule in rules:
        if rule["contains"].casefold() in text:
            entry = names[rule["name"]]
            args = "target" if library.program(entry["name"]).parameter is not None else ""
            return f"def recover(target):\n    return {entry['name']}({args})"
    return "def recover(target):\n    return_act('no skill rule matched')"


def context(actions, turns, program_history):
    if not isinstance(program_history, list) or not all(
        isinstance(source, str) and len(source) <= 16000 for source in program_history
    ):
        raise ValueError("Expected completed recovery program sources")
    return {**public_context(actions, turns), "program_history": list(program_history)}


def contract_digest(variant, library=None):
    from rua_dualmode.libero.agent_harness.code_recovery.wire import contract_digest as language_digest

    if variant not in VARIANTS or (variant == "Code-C3") != (library is not None):
        raise ValueError("Only Code-C3 uses a frozen validated skill library")
    return fingerprint({"wire": WIRE, "variant": variant, "language": language_digest(),
                        "prompt_code": fingerprint(Path(__file__).read_text()),
                        "library": library.digest if library is not None else None})


def build_chat(variant, instruction, images, proprio, history, library=None):
    from rua_dualmode.libero.agent_harness.code_recovery.wire import INSTRUCTIONS

    if variant not in VARIANTS or (variant == "Code-C3") != (library is not None):
        raise ValueError("Missing or incompatible Code-Recovery variant/library")
    if set(history) != {"executed_actions", "turns", "program_history"}:
        raise ValueError("Expected public code-recovery history only")
    state = np.asarray(proprio, dtype=float)
    if len(images) != 2 or state.shape != (8,) or not np.isfinite(state).all() or not instruction.strip():
        raise ValueError("Expected two measured RGB views, 8D proprio and a task")
    h = context(history["executed_actions"], history["turns"], history["program_history"])
    if h["program_history"] and variant not in REPAIR:
        raise ValueError("This ablation permits a single generation")
    task = {
        "task": instruction,
        "target": task_targets(instruction)[0][0],
        "proprio_xyz_rotvec_fingers": state.round(5).tolist(),
        "executed_actions": np.asarray(h["executed_actions"]).round(5).tolist(),
        "program_history": h["program_history"],
        "latest_measurements": physical_scene("S7", instruction, h["turns"], compact_history),
        "tool_feedback": [compact_history([turn])["last_call"] for turn in h["turns"]],
    }
    task["latest_measurements"].pop("task")
    if h["program_history"]:
        from rua_dualmode.libero.agent_harness.code_recovery.validator import ProgramError, validate_program
        try:
            validate_program(h["program_history"][-1], skills=library)
        except ProgramError as exc:
            task["previous_static_error"] = str(exc)

    instructions = INSTRUCTIONS + "\n" + (REVISE if h["program_history"] else GENERATE)
    if variant == "Code-C1-Template":
        instructions = TEMPLATE_INSTRUCTIONS
    if library is not None:
        task["validated_skills"] = library.catalog()
    content = []
    for im in images:
        if not isinstance(im, Image.Image):
            im = Image.fromarray(im)
        content.append({"type": "image", "image": im.convert("RGB").resize((224, 224))})
    content.append({"type": "text", "text": json.dumps(task, allow_nan=False, sort_keys=True, separators=(",", ":"))})
    return [{"role": "system", "content": [{"type": "text", "text": instructions}]},
            {"role": "user", "content": content}]


def row_chat(row, variant, library=None):
    images = []
    for name in row["images"]:
        with Image.open(name) as im:
            images.append(im.convert("RGB"))
    history = context(row["executed_actions"], row["turns"], row["program_history"])
    return build_chat(variant, row["instruction"], images, row["proprio"], history, library)
