"""Admit physically verified functions, replay their primitive calls, and pin a frozen catalog."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import statistics
from types import MappingProxyType

from rua_dualmode.libero.agent_harness.code_recovery.interpreter import ProgramSession
from rua_dualmode.libero.agent_harness.code_recovery.validator import ProgramError, validate_program
from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint
from rua_dualmode.libero.evaluation.weights import file_sha256

VERSION = "code-recovery-frozen-local-effects-v1"
PRECONDITIONS = {
    "approach_visible_surface": "The current task requests local alignment to a measured visible target.",
    "open_jaws": "The current task requires a bounded jaw opening.",
    "close_jaws": "The current task requires a bounded jaw closure.",
    "complete_task": "The current task and visible state match the source's checked conditions.",
}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _effects(events):
    """Measure a local controller postcondition using an explicit verify in the same attempt."""
    effects = set()
    measurement = motion = None
    for event in events:
        r = event["receipt"]
        value = r["value"] or {}
        call = r["call"]
        if call == "inspect":
            measurement = (event["after_tick"], value) if r["ok"] else None
        elif call == "correct":
            motion = event if r["ok"] and r["executed"] else None
        elif call == "verify" and motion and r["ok"] and value.get("operation_ok"):
            if (event["tick"] != motion["after_tick"]
                    or value["operation_steps"] != motion["receipt"]["steps"]):
                continue
            name, params = parse_call(motion["program"])
            if name != "correct":
                continue
            op = params["operation"]
            if op == "gripper":
                command = params["parameters"]["command"]
                jaw_change = value["gripper_open_delta"]
                if command in ("open", "release") and jaw_change >= .08:
                    effects.add("open_jaws")
                if command == "close" and jaw_change <= -.08:
                    effects.add("close_jaws")
            elif (op in ("pose", "delta") and measurement and measurement[0] == motion["tick"]
                  and measurement[1]["target"]["valid"]):
                measured = measurement[1]["target"]
                if params.get("target") not in (None, measured["name"]):
                    continue
                point = measured["position_m"]
                before = measurement[1]["robot"]["eef_position_m"]
                after = value["robot"]["eef_position_m"]
                if math.dist(before, point) - math.dist(after, point) >= .005:
                    effects.add("approach_visible_surface")
    return effects


def _read_attempts(arm, events):
    # Two transports. One calls Lite directly, one uses the session-teacher or model lane.
    path = arm / "code_attempts.jsonl"
    if path.is_file():
        return lines(path), path
    path = arm / "program_attempts.jsonl"
    rows = lines(path)
    first = 0
    for row in rows:
        tools = row["tools"]
        row["first_turn"], row["last_turn"] = first, first + len(tools) - 1
        for i, t in enumerate(tools, first):
            require(i < len(events) and t["receipt"] == events[i]["receipt"]
                    and t["native_program"] == events[i]["program"], "Runtime receipt differs from official branch")
        first += len(tools)
    return rows, path


def _recordings(arm):
    from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
    from rua_dualmode.libero.state_forking.libero_plus import split_for

    result_file = arm / "result.json"
    identity = json.loads(result_file.read_text())
    # Filter before reading any program, frames or evaluator measurements in a sealed group.
    require(split_for(identity["suite"], identity["original_task"]) == identity["split"]
            and identity["split"] in ("train", "dev"), "Library admission requires a training/development task")
    result = audit_arm(result_file)
    events = lines(arm / "option_events.jsonl")
    traces, tracefile = _read_attempts(arm, events)
    audit_paths = (result_file, arm / "episode.mp4", arm / "tool_calls.jsonl", arm / "lite_calls.jsonl",
                   arm / "option_events.jsonl", arm / "executed_actions.npy", tracefile)
    artifacts = {p.name: file_sha256(p) for p in audit_paths if p.exists()}
    if events:
        require("tool_calls.jsonl" in artifacts and "lite_calls.jsonl" in artifacts, "Missing raw tool receipts")
    code_calls = {c["id"]: c for c in result["policy_calls"] if c["mode"] == "CODE" and c["ok"]}
    cursor = 0
    for i, row in enumerate(traces):
        require(row["attempt"] == i and row["revision_of"] == (i-1 if i else None)
                and row["first_turn"] == cursor and cursor <= row["last_turn"] + 1 <= len(events),
                "Attempt does not own a contiguous interval")
        first, cursor = cursor, row["last_turn"] + 1
        assigned = events[first:cursor]
        source = row["source"]
        if result["arm"] == "A4":
            # Template expansion and fixed selection are controls, not generated sources.
            request = code_calls.get(row.get("request_id"))
            require(request is not None and request["raw_program"] == source
                    and row["source_model"] == result["policy"]["adapter_sha256"]
                    and result["policy"]["adapter_variant"] in ("Code-C1", "Code-C2", "Code-C3"),
                    "Source does not match a verified free-form model response")
        file = arm / row["source_file"]
        require(file.resolve().is_relative_to((arm / "code_sources").resolve())
                and file.read_bytes() == source.encode() and row["code_sha256"] == file_sha256(file)
                and isinstance(row["source_model"], str) and row["source_model"].strip(), "Unbound generated source")
        try:
            session = ProgramSession(source, target=row["target"])
        except ProgramError:
            # Invalid or non-standalone functions cannot enter the library.
            if not row["validation"]["ok"]:
                require(not assigned, "Invalid source emitted a tool")
            continue
        require(row["validation"]["ok"], "Validation disagrees with the current DSL")
        receipt = None
        for event in assigned:
            native = session.next_call(receipt)
            require(native == event["program"], "Generated source did not emit the recorded literal")
            receipt = event["receipt"]
        # A revision or handoff may not silently discard a pending instruction.
        if assigned and not receipt["finished"] and (i < len(traces)-1 or cursor < len(events)):
            try:
                next_call = session.next_call(receipt)
            except ProgramError as exc:
                require(str(exc) == (row.get("execution_error") or row.get("error")), "Unrecorded interpreter error")
            else:
                require(next_call is None, "Attempt ended with a pending physical instruction")
        ended_cleanly = not (row.get("execution_error") or row.get("error"))
        effects = _effects(assigned) if ended_cleanly else set()
        if (ended_cleanly and assigned and assigned[-1]["after_tick"] == result["handoff"]["tick"]
                and result["handoff"]["done"] and result["official_final_success"]
                and any(e["receipt"]["executed"] for e in assigned)):
            effects.add("complete_task")
        elapsed = sum(e["end_mono_s"] - e["start_mono_s"] for e in assigned)
        require(math.isfinite(elapsed) and elapsed >= 0, "Invalid execution time")
        yield source, row["source_model"], {
            "arm": str(arm), "attempt": i, "first_turn": first, "last_turn": cursor - 1,
            "original_task": result["original_task"], "suite": result["suite"], "split": result["split"],
            "perturbation": result["perturbation"], "state_hash": result["state_hash"],
            "official_task_success": result["official_final_success"], "effects": sorted(effects),
            "executed_steps": sum(e["receipt"]["steps"] for e in assigned), "execution_s": elapsed,
            "artifacts_sha256": artifacts,
        }
    require(not events[cursor:] or (
        len(events[cursor:]) == 1 and events[cursor]["receipt"]["call"] == "return_act"
        and not events[cursor]["receipt"]["executed"]
    ), "Unattributed calls outside generated programs")


def _manifest(arms):
    if len(arms) != len(set(arms)):
        raise ValueError("Duplicate branch in skill cohort")
    groups = defaultdict(list)
    for arm in arms:
        for source, model, evidence in _recordings(Path(arm)):
            groups[source, model].append(evidence)
    skills = []
    for (source, model), attempts in sorted(groups.items()):
        effects = sorted({v for e in attempts for v in e["effects"]})
        if not effects:
            continue
        prog = validate_program(source)
        for effect in effects:
            successful = sum(effect in r["effects"] for r in attempts)
            identity = fingerprint([prog.sha256, model, effect])
            skills.append({
                "name": f"{effect}_{identity[:8]}", "skill_id": identity, "code_sha256": prog.sha256,
                "source": source, "source_model": model, "tools": list(prog.tools),
                "preconditions": PRECONDITIONS[effect], "validated_effect": effect,
                "input_schema": ({prog.parameter: "public target string"} if prog.parameter else {}),
                "output_schema": {"return": "public DSL value or null", "handoff": "return_act ends option"},
                "valid_count": successful, "failed_count": len(attempts) - successful,
                "mean_execution_s": statistics.mean(a["execution_s"] for a in attempts),
                "evidence": attempts,
            })
    return {"version": VERSION, "arms": arms, "skills": sorted(skills, key=lambda s: s["name"])}


def freeze_library(arms, destination):
    """Build a new version from all completed arms in an enrolled development cohort."""
    roots = sorted(str(Path(p).resolve(strict=True)) for p in arms)
    manifest = _manifest(roots)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return fingerprint(manifest)


class FrozenSkillLibrary:
    """Only restorable, replay-verified source enters the callable namespace."""

    @classmethod
    def load(cls, path, *, expected_digest=None):
        manifest = json.loads(Path(path).read_text())
        digest = fingerprint(manifest)
        if expected_digest is not None and digest != expected_digest:
            raise ValueError("Frozen skill library digest differs from the deployment protocol")
        require(manifest["version"] == VERSION and manifest == _manifest(manifest["arms"]),
                "Frozen library differs from independently replayed evidence")
        library = cls()
        library.digest = digest
        library._programs = MappingProxyType({s["name"]: validate_program(s["source"]) for s in manifest["skills"]})
        library.names = tuple(library._programs)
        library._catalog = [{k: v for k, v in s.items() if k not in {
            "source", "evidence", "mean_execution_s", "valid_count", "failed_count"
        }} for s in manifest["skills"]]
        return library

    def program(self, name):
        return self._programs[name]

    def catalog(self):
        return deepcopy(self._catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=Path, required=True, help="JSON list of enrolled arm directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze_library(json.loads(args.arms.read_text()), args.out))


if __name__ == "__main__":
    main()
