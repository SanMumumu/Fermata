"""Read physically admitted program examples and select the preregistered supervision."""

import ast
from collections import Counter
import hashlib
import json

from rua_dualmode.libero.benchmark.libero_plus.task_registry import ORIGINALS
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.training.code_recovery_contract import REPAIR, context, template_program


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def choose(row, variant, matched):
    kind = row["sample_kind"]
    if kind not in ("generation", "repair", "skill"):
        raise ValueError("Unknown code supervision kind")
    if kind == "repair":
        if not row["turns"] or not row["program_history"] or row["program"] == row["program_history"][-1]:
            raise ValueError("Repair requires earlier executed source, changed code and measured feedback")
        if variant not in REPAIR:
            return None
    if kind == "generation" and row["program_history"]:
        raise ValueError("Generation row contains a previous function")
    if kind == "skill" and variant != "Code-C3":
        return None
    if variant == "Code-C1-Template" or matched:
        params = row.get("template_parameters")
        if params is None:
            return None
        template_program(params)
        if variant == "Code-C1-Template":
            return json.dumps(params, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return row["program"]


def load_release(directory, variant, library=None, *, template_matched=False):
    from rua_dualmode.libero.agent_harness.code_recovery.validator import validate_program

    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != "code-recovery-dataset-v1":
        raise ValueError("Expected a published Code-Recovery physical release")
    if template_matched and variant != "Code-C1":
        raise ValueError("Template matching restricts the free-form Code-C1 comparison")
    for name in ("train.jsonl", "dev.jsonl", "sources.jsonl"):
        if file_sha256(directory / name) != manifest["files"][name]:
            raise ValueError(f"Release digest mismatch: {name}")
    sources = {}
    for s in records(directory / "sources.jsonl"):
        key = (s["split"], s["row_index"])
        if key in sources:
            raise ValueError("Duplicate source binding")
        sources[key] = s
    data, counts = {}, {}
    for part in ("train", "dev"):
        data[part] = []
        n = Counter()
        for index, row in enumerate(records(directory / f"{part}.jsonl")):
            source = sources.pop((part, index))
            if (row["split"] != part or row["original_task"] not in ORIGINALS[row["suite"]]
                    or split_for(row["suite"], row["original_task"]) != part):
                raise ValueError("Original task crossed a training/development boundary")
            if (any(source[k] != row[k] for k in ("state_id", "turn", "sample_kind"))
                    or hashlib.sha256(row["program"].encode()).hexdigest() != source["program_sha256"]
                    or not source["source"] or not source["source_model"] or not source["raw_sha256"]):
                raise ValueError("Program is not bound to its admitted teacher evidence")
            if len(row["images"]) != 2 or [file_sha256(p) for p in row["images"]] != source["images_sha256"]:
                raise ValueError("Decision-time camera images changed")
            context(row["executed_actions"], row["turns"], row["program_history"])
            label = choose(row, variant, template_matched)
            n["release_rows"] += 1
            if label is None:
                continue
            program = validate_program(row["program"], skills=library)
            if row["sample_kind"] == "skill" and not any(
                isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in library.names
                for node in ast.walk(program.function)
            ):
                raise ValueError("Skill supervision did not call a validated skill")
            if variant == "Code-C1-Template":
                validate_program(template_program(json.loads(label)))
            n[row["sample_kind"]] += 1
            data[part].append({**row, "label": label})
        counts[part] = dict(n)
    if sources:
        raise ValueError("Unmatched provenance rows")
    required = {"generation"}
    if variant in REPAIR:
        required.add("repair")
    if variant == "Code-C3":
        required.add("skill")
    if not required.issubset({r["sample_kind"] for r in data["train"]}):
        raise ValueError(f"{variant} lacks admitted training examples for {sorted(required)}")
    return data["train"], data["dev"], counts
