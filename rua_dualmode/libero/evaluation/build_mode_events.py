"""Join a strictly verified fork to its real native prefix and source-referenced clock events."""

import argparse
import ast
import difflib
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.router.array_digest import digest

MODES = {"A0": "ACT", "A1": "HOLD", "A2": "REPLAN", "A3": "GEOMETRY", "A4": "AGENT", "A5": "FULL", "TA": "TEACHER"}
COLORS = {
    "ACT": "#2563EB",
    "AGENT": "#F59E0B",
    "HOLD": "#697687",
    "REPLAN": "#647891",
    "GEOMETRY": "#576F68",
    "TEACHER": "#716484",
    "FULL": "#806C79",
}


def read(file):
    return json.loads(file.read_text())


def rows(file):
    with file.open() as f:
        return [(i, json.loads(l)) for i, l in enumerate(f, 1)]


def save(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def save_bundle(path, bundle):
    save(path, bundle)
    export_events(path, bundle)
    code = [event for event in bundle["events"] if event["event_type"] == "code_generation"]
    if code:
        folder = path.with_suffix(".sources")
        folder.mkdir(exist_ok=False)
        for e in code:
            data = Path(e["source_file"]["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != e["code_sha256"]:
                raise ValueError("Original function changed after the timeline was built")
            with (folder / f"v{e['version']}-{e['code_sha256']}.py").open("xb") as stream:
                stream.write(data)
        for alias,source in bundle.get("student_skill_sources",{}).items():
            original=Path(source["source_file"])
            if file_sha256(original)!=source["code_sha256"]:
                raise ValueError("Frozen student callee changed")
            with (folder/f"{alias}-{source['code_sha256']}.py").open("xb") as stream:
                stream.write(original.read_bytes())


def export_events(path, bundle):
    jsonl = path.with_suffix(".events.jsonl")
    data = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in bundle["events"])
    if jsonl.exists():
        if jsonl.read_text() != data:
            raise ValueError("Event JSONL does not match its source bundle")
    else:
        with jsonl.open("x") as out:
            out.write(data)
    return jsonl


def program_log(branch):
    path = branch / "code_attempts.jsonl"
    if path.is_file():
        return path
    mailbox = branch / "session_teacher.jsonl"
    if mailbox.is_file():
        rooms = {Path(v["request"]).resolve().parents[1] for _, v in rows(mailbox)}
        if len(rooms) == 1:
            room, = rooms
            path = room / "code_attempts.jsonl"
            if path.is_file():
                return path
    return None


def program_origins(branch, path, result, opts, ref):
    """Bind declared replay/repair labels to a public input, an original response and fresh receipts."""
    if path is None:
        return {}
    attempts = [a for _, a in rows(path)]
    if not any("program_origin" in a for a in attempts):
        return {}
    from rua_dualmode.libero.recovery import code_guard_teacher as guard
    from rua_dualmode.libero.recovery.code_admissions import audit_guard_binding

    room = path.resolve().parent
    evidence = read(room / "guard_replay.json")
    if result["arm"] == "TA":
        decisions = [d for _, d in rows(branch/"lite_decisions.jsonl")]
        binding = audit_guard_binding(branch, room, room.parent, result, decisions, attempts)
        revision_origin = guard.REPAIR
        if len(attempts) == 2:
            v1, v2 = attempts
            feedback = [{"program":e["program"], "receipt":e["receipt"]} for _,e in opts[:v2["first_turn"]]]
            repaired = guard.repair(v1["source"],v1["target"],feedback)
            if repaired != (v2["source"],v2["target"]) or v2["source_model"] != guard.REPAIR:
                raise ValueError("Teacher revision differs from the live guard-conditioned repair")
    else:
        from rua_dualmode.libero.evaluation.code_guard_probe import LIVE, audit
        binding = evidence["binding"]
        audit(branch,binding)
        revision_origin = LIVE
    if not binding or not 1 <= len(attempts) <= 2:
        raise ValueError("No unique archived-response origin")
    seed = attempts[0]
    if not (seed["program_origin"] == seed["source_model"] == guard.REPLAY and seed["fresh_model_generation"] is False
            and seed["request_id"] is None and seed["archived_request_id"] == binding["origin_request_id"]
            and seed["archived_checkpoint_sha256"] == binding["origin_model"]
            and seed["source"] == guard.read_source(binding)):
        raise ValueError("Original frozen C1 response and replay differ")
    origin = {0: {"program_origin":guard.REPLAY, "fresh_model_generation":False,
                  "original_request_id":binding["origin_request_id"],"original_checkpoint_sha256":binding["origin_model"],
                  "public_input_sha256":binding["request_sha256"],"original_source_file":ref(binding["source_file"]),
                  "replay_binding":ref(room/"guard_replay.json")}}
    if len(attempts) == 2:
        a = attempts[1]
        is_model = result["arm"] != "TA"
        if a["program_origin"] != revision_origin or a["fresh_model_generation"] is not is_model:
            raise ValueError("Revision provider changed")
        origin[1] = {"program_origin":revision_origin,"fresh_model_generation":is_model}
        if is_model:
            call, = (c for c in result["policy_calls"] if c["id"]==a["request_id"])
            ck=Path(result["policy"]["adapter"])
            if (not call["ok"] or call["mode"]!="CODE" or call["raw_program"]!=a["source"]
                    or call["model_instance"]!=result["policy_instance"]
                    or file_sha256(ck/"adapter_model.safetensors")!=a["source_model"]
                    or a["source_model"]!=result["policy"]["adapter_sha256"]):
                raise ValueError("Controlled repair differs from the frozen C2 response")
            origin[1].update(checkpoint_name=ck.parent.name,checkpoint_sha256=a["source_model"],
                             model_instance=call["model_instance"],inference_s=call["inference_s"],
                             rpc_s=call["rpc_s"],tokens=call["tokens"])
    return origin


def bind_code(path, opts, branch_tick, requests, bindings, ref, add, mode, origins=None):
    """Bind one whole function to all actual tool turns and its original source file."""
    if path is None:
        return {}
    per_turn = {}
    cursor = 0
    previous = ""
    for line, attempt in rows(path):
        i = line - 1
        source = attempt["source"]
        file = path.parent / attempt["source_file"]
        digest = hashlib.sha256(source.encode()).hexdigest()
        if not file.is_file() and path.is_symlink():
            file = path.resolve().parent / attempt["source_file"]
        if (attempt["attempt"] != i or attempt["revision_of"] != (i-1 if i else None)
                or attempt["code_sha256"] != digest or file_sha256(file) != digest
                or attempt["first_turn"] != cursor or not cursor <= attempt["last_turn"]+1 <= len(opts)):
            raise ValueError("A recovery function has ambiguous turn boundaries or altered source")
        try:
            root = ast.parse(source)
        except (ValueError, SyntaxError, RecursionError):
            root = None
        function = (root.body[0].name if root and len(root.body) == 1 and isinstance(root.body[0], ast.FunctionDef)
                    else None)
        tick = branch_tick if cursor == 0 else opts[cursor-1][1]["after_tick"]
        rid = attempt["request_id"]
        if rid is not None:
            _, request = requests[rid]
            if (request["mode"] != "CODE" or request.get("canonical_program", request["raw_program"]) != source
                    or rid in bindings):
                raise ValueError("Generated source lacks its unique frozen-model request")
            bindings[rid] = (tick, mode, None)
        elif mode == "AGENT" and attempt["source_model"] != "fixed_library_rule" and i not in (origins or {}):
            raise ValueError("Generated student function lacks its source RPC")
        info = dict(function=function, version=i+1, code_sha256=digest, source_model=attempt["source_model"],
                    target=attempt["target"], request_id=rid, **(origins or {}).get(i,{}))
        add("fork", "code_generation", mode, tick, tick, attempt["start_mono_s"], attempt["end_mono_s"],
            ref(path, line), **info, model_program=source, previous_sha256=(
                hashlib.sha256(previous.encode()).hexdigest() if i else None),
            changes=list(difflib.unified_diff(previous.splitlines(), source.splitlines(), lineterm="")) if i else [],
            source_file=ref(file), validation=attempt["validation"])
        skill_for = {r["turn"]:r["skill"] for r in attempt["skill_calls"]}
        for turn in range(cursor, attempt["last_turn"] + 1):
            per_turn[turn] = {**info, "skill": skill_for.get(turn)}
        previous = source
        cursor = attempt["last_turn"] + 1
    if cursor != len(opts):
        if cursor + 1 != len(opts) or opts[-1][1].get("program") != "return_act('program ended')":
            raise ValueError("Unbound physical call after generated source")
    return per_turn


def build(branch, *, legacy=False):
    branch = Path(branch).resolve()
    result = audit_arm(branch / "result.json")
    fork = Path(result["fork"])
    capture = fork.parent.parent
    if fork.parent.name != "live-forks":
        raise ValueError("An online native capture directory is required for the full episode")
    b0, task, meta = read(capture / "result.json"), read(capture / "task.json"), read(fork / "fork.json")
    k = result["tick"]
    n = k + result["ticks"]
    if (
        b0["instance"] != result["instance"]
        or b0["baseline"] != "B0"
        or b0["live_boundary_archive"].get(str(k)) != "saved"
    ):
        raise ValueError("The source is not the complete originating native rollout")
    prefix_log = rows(capture / "episode.jsonl")
    prefix_ticks = [(i, r) for i, r in prefix_log if "action" in r and r["tick"] <= k]
    actions = np.asarray([r["action"] for _, r in prefix_ticks], dtype=np.float32).reshape(-1, 7)
    if (
        [r["tick"] for _, r in prefix_ticks] != list(range(1, k + 1))
        or not np.array_equal(actions, np.load(fork / "actions_before_boundary.npy", allow_pickle=False))
        or digest(actions) != meta["causal_history_sha256"]
    ):
        raise ValueError("Executed prefix differs from the measured snapshot")
    boundaries = [r for _, r in prefix_log if r.get("event_type") == "snapshot_boundary" and r.get("tick") == k]
    exact = bool(
        boundaries
        and "episode_start_mono_s" in b0
        and "episode_start_mono_s" in result
        and "scorer_mono_s" in result
    )
    if not exact and not legacy:
        raise ValueError(
            "Original absolute execution timestamps are unavailable; select a new capture or --legacy"
        )
    if exact and len(boundaries) != 1:
        raise ValueError("Ambiguous archived boundary timestamp")
    prefix_start = b0.get("episode_start_mono_s")
    arm_start = result.get("episode_start_mono_s")
    offset = boundaries[0]["mono_s"] - prefix_start if exact else None
    arm = result["arm"]
    mode = MODES[arm]
    files = {}
    events = []

    def ref(file, line=None, field=None):
        file = Path(file).resolve()
        name = str(file)
        if name not in files:
            files[name] = {"path": name, "sha256": file_sha256(file)}
        return {"path": name, "line": line, "field": field}

    def add(phase, kind, source, t0, t1, clock0, clock1, reference, **data):
        if not (0 <= t0 <= t1 <= n):
            raise ValueError(f"Impossible control interval {t0}..{t1}")
        if exact:
            if (
                clock0 is None
                or clock1 is None
                or not all(math.isfinite(v) for v in (clock0, clock1))
                or clock0 > clock1
            ):
                raise ValueError(f"Missing or invalid measured clock for {kind} {reference}")
            origin = prefix_start if phase == "prefix" else arm_start
            shift = 0.0 if phase == "prefix" else offset
            wall0 = clock0 - origin + shift
            wall1 = clock1 - origin + shift
            if wall0 < -1e-6 or phase == "prefix" and wall1 > offset + 1e-6:
                raise ValueError("Event outside its recorded segment")
        else:
            wall0 = wall1 = None
        events.append(
            {
                "event_id": f"e{len(events):05d}",
                "episode_id": result["instance"],
                "segment": phase,
                "mode": source,
                "event_type": kind,
                "control_tick_start": t0,
                "control_tick_end": t1,
                "wall_start_s": wall0,
                "wall_end_s": wall1,
                "source": reference,
                **data,
            }
        )

    def rpc(phase, log_path, run, record, tick, source, proposal=None, index=None):
        body = {
            "request_id": record.get("id"),
            "rpc_mode": record["mode"],
            "rpc_s": record["rpc_s"],
            "inference_s": record.get("inference_s"),
            "model_instance": record.get("model_instance", run.get("policy_instance")),
            "model_program": record.get("raw_program"),
            "proposal": proposal,
        }
        if record.get("server_start_mono_s") is not None:
            for key in ("server_start_mono_s", "server_end_mono_s"):
                body[key] = record[key]
        add(
            phase,
            "model_request",
            source,
            tick,
            tick,
            record.get("start_mono_s"),
            record.get("end_mono_s"),
            ref(log_path, field=f"policy_calls[{index}]"),
            **body,
        )

    prefix_calls = b0["policy_calls"]
    prefix_props = [(i, r) for i, r in prefix_log if "native_proposal" in r and r["tick"] < k]
    for ix, (ln, r) in enumerate(prefix_props):
        c = prefix_calls[ix]
        if c["mode"] != "ACT" or (exact and r.get("request_id") != c["id"]):
            raise ValueError("Prefix proposal has a different model request")
        rpc("prefix", capture / "result.json", b0, c, r["tick"], "ACT", r["native_proposal"], ix)
    controls = rows(branch / "ticks.jsonl")
    for phase, entries, file in (
        ("prefix", prefix_ticks, capture / "episode.jsonl"),
        ("fork", controls, branch / "ticks.jsonl"),
    ):
        for ln, r in entries:
            t = r["tick"]
            fallback = "ACT" if phase == "prefix" or t > k + result["option_ticks"] else mode
            actual = r.get("mode", fallback)
            if exact and ("mode" not in r or actual != fallback):
                raise ValueError(f"Unknown or contradictory recorded control source at {t}")
            body = {
                "request_id": r.get("request_id"),
                "turn": r.get("turn"),
                "action": r["action"],
                "proprio": r["proprio"],
            }
            add(
                phase,
                "physical_tick",
                actual,
                t - 1,
                t,
                r.get("start_mono_s"),
                r.get("end_mono_s"),
                ref(file, ln),
                **body,
            )
    opts = rows(branch / "option_events.jsonl")
    suffix = rows(branch / "suffix_events.jsonl")
    # Arbitrate all calls at their actual execution points, including an unused A0 proposal for a forced arm.
    requests = result["policy_calls"]
    req_by_id = {r["id"]: (ix, r) for ix, r in enumerate(requests)}
    bindings = {
        result["first_proposal_request"]["id"]: (
            k,
            "ACT",
            np.load(branch / "native_start.npy", allow_pickle=False).tolist(),
        )
    }
    native_rows = [r for _, r in opts if "native_proposal" in r] + [r for _, r in suffix if "native_proposal" in r]
    native_requests = [r for r in requests if r["mode"] == "ACT"]
    if not exact and native_rows and native_rows[0]["tick"] == k and arm in {"A0", "A2"}:
        legacy_native = native_requests
    else:
        legacy_native = native_requests[1:]
    for idx, r in enumerate(native_rows):
        rid = r.get("request_id") or (legacy_native[idx]["id"] if idx < len(legacy_native) else None)
        if rid not in req_by_id or req_by_id[rid][1]["mode"] != "ACT":
            raise ValueError("Native proposal lacks a corresponding request")
        if rid not in bindings:
            bindings[rid] = (
                r["tick"],
                "REPLAN" if arm == "A2" and r["tick"] < k + result["option_ticks"] else "ACT",
                r["native_proposal"],
            )
    if arm != "A0":
        add(
            "fork",
            "handoff",
            mode,
            k,
            k,
            result.get("option_start_mono_s"),
            result.get("option_start_mono_s"),
            ref(branch / "result.json", field="first_proposal_request"),
            from_mode="ACT",
        )
    option_req = [r for r in requests if r["mode"] in {"AGENT", "LITE"}]
    lite = rows(branch / "lite_calls.jsonl") if (branch / "lite_calls.jsonl").is_file() else []
    if mode in {"AGENT", "GEOMETRY", "TEACHER"} and len(lite) != len(opts):
        raise ValueError("Missing primary Lite tool-call receipt")
    programs = program_log(branch)
    from rua_dualmode.libero.evaluation.code_student_skill_video import bindings as skill_bindings
    student_skills=skill_bindings(branch,programs) if (branch/"skill_teacher_rule.json").is_file() else {}
    origins = program_origins(branch, programs, result, opts, ref)
    code_turns = bind_code(programs, opts, k, req_by_id, bindings, ref, add, mode, origins)
    if programs is None and any(r["mode"] == "CODE" for r in requests):
        raise ValueError("Missing original Code-Recovery program ledger")
    for i, (ln, e) in enumerate(opts):
        if "program" not in e:
            continue
        before, after = e["tick"], e["after_tick"]
        raw = e.get("model_program", e["program"])
        rid = e.get("request_id")
        if programs is not None:
            code = code_turns.get(i)
            rid = code["request_id"] if code else None
            raw = e["program"]
        elif mode in {"AGENT", "FULL"}:
            rid = rid or option_req[i]["id"]
            if rid not in req_by_id:
                raise ValueError("Program missing source model request")
            r = req_by_id[rid][1]
            raw = r.get("raw_program", raw)
            if r.get("canonical_program") and r["canonical_program"] != e["program"]:
                raise ValueError("Canonical program differs from its actual execution")
            bindings[rid] = (before, mode, None)
        else:
            add(
                "fork",
                "teacher_decision",
                mode,
                before,
                before,
                e.get("decision_start_mono_s"),
                e.get("decision_end_mono_s"),
                ref(branch / "option_events.jsonl", ln),
                turn=i,
                model_program=raw,
                teacher=result.get("teacher"),
            )
        receipt = e.get("receipt")
        if receipt is None:
            feedback = e.get("feedback") or ""
            failed = (
                "Traceback (most recent call last)" in feedback
                or " failed " in feedback.split("\n", 1)[0]
                or feedback.startswith("error")
            )
            receipt = {
                "feedback": feedback,
                "finished": e.get("finished"),
                "ok": not failed,
                "steps": after - before,
                "executed": after > before,
                "error": feedback.splitlines()[0] if failed else None,
            }
        if lite:
            _, live = lite[i]
            if (
                live["program"] != e["program"]
                or live["before_tick"] != before
                or live["after_tick"] != after
                or any(live[key] != v for key, v in receipt.items())
            ):
                raise ValueError("Tool call differs from its original execution receipt")
        try:
            op, params = parse_call(e["program"])
        except ValueError:
            op, params = ("python" if mode == "FULL" else "invalid_call"), {}
        add(
            "fork",
            "tool_execution",
            mode,
            before,
            after,
            e.get("start_mono_s"),
            e.get("end_mono_s"),
            ref(branch / "option_events.jsonl", ln),
            request_id=rid,
            turn=i,
            model_program=raw,
            program=e["program"],
            tool_name=op,
            arguments=params,
            receipt=receipt,
            **({"code": code_turns.get(i)} if programs is not None else {}),
            physical_effect={
                q: (receipt.get("value") or {}).get(q)
                for q in (
                    "eef_delta_m",
                    "target_delta_m",
                    "correspondence",
                    "gripper_open_delta",
                    "wrist_force_n",
                    "effect",
                )
            },
        )
    for i, r in enumerate(requests):
        if r["id"] not in bindings:
            if not r.get("ok") and exact:
                tick = max([k] + [s["tick"] for _, s in controls if s["end_mono_s"] <= r["start_mono_s"]])
                bindings[r["id"]] = (tick, mode if r["mode"] != "ACT" else "ACT", None)
            else:
                raise ValueError("Unaccounted model request " + r["id"])
        t, source, prop = bindings[r["id"]]
        rpc("fork", branch / "result.json", result, r, t, source, prop, i)
    if arm != "A0":
        t = k + result["option_ticks"]
        add(
            "fork",
            "return_to_act",
            "ACT",
            t,
            t,
            result.get("option_end_mono_s"),
            result.get("option_end_mono_s"),
            ref(branch / "result.json", field="handoff"),
            from_mode=mode,
        )
    tools = branch / "tool_calls.jsonl"
    if tools.exists():
        for ln, e in rows(tools):
            add(
                "fork",
                "backend_tool",
                mode,
                e["before_tick"],
                e["after_tick"],
                e.get("start_mono_s"),
                e.get("end_mono_s"),
                ref(tools, ln),
                request_id=e.get("request_id"),
                turn=e.get("turn"),
                tool_name=e["name"],
                arguments=e.get("arguments"),
                ok=e.get("success"),
                message=e.get("message") or e.get("error"),
            )
    add(
        "fork",
        "official_score",
        "ACT",
        n,
        n,
        result.get("scorer_mono_s"),
        result.get("scorer_mono_s"),
        ref(branch / "result.json", field="official_final_success"),
        success=result["official_final_success"],
    )
    if exact:
        events.sort(key=lambda e: (e["wall_start_s"], e["wall_end_s"], e["event_id"]))
    inv = read(branch.parent / "invocation.json")
    cap_manifest = capture.parents[1] / "manifest.json"
    return {
        "schema": "dual-mode-timeline-v1",
        "branch": str(branch),
        "capture": str(capture),
        "fork": str(fork),
        "instance": result["instance"],
        "instruction": task["instruction"],
        "task": task["original_task"],
        "perturbation": task["category"],
        "difficulty": task["difficulty"],
        "official_success": result["official_final_success"],
        "arm": arm,
        "option_mode": mode,
        **({"code_variant": inv.get("variant") or (
            "Program-Teacher" if arm == "TA" else result["policy"].get("adapter_variant"))} if programs else {}),
        **({"replayed_c1_response": True} if origins else {}),
        **({"student_skill_sources":student_skills} if student_skills else {}),
        "handoff_tick": k,
        "return_tick": k + result["option_ticks"],
        "final_tick": n,
        "physical_horizon": meta["context"]["spec"]["max_ticks"],
        "elapsed_wall_s": (offset + result["scorer_mono_s"] - arm_start) if exact else None,
        "prefix_wall_s": offset,
        "fork_policy_wall_s": result["wall_s"],
        "clock": "stitched-monotonic" if exact else "legacy-unavailable",
        "mode_colors": COLORS,
        "source_policy": meta["context"]["source_policy"],
        "policy": result["policy"],
        "teacher": result.get("teacher"),
        "code_revision": inv["code_revision"],
        "prefix_code_revision": read(cap_manifest).get("code_revision") if cap_manifest.exists() else None,
        "source_versions": inv.get("source_sha256"),
        "state_hash": result["state_hash"],
        "design_sha256": result["design_sha256"],
        "first_proposal_sha256": result["first_proposal_sha256"],
        "videos": {"prefix": ref(capture / "episode.mp4"), "fork": ref(branch / "episode.mp4")},
        "sources": list(files.values()),
        "events": events,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy", action="store_true")
    args = p.parse_args()
    bundle = build(args.branch, legacy=args.legacy)
    save_bundle(args.out, bundle)
    print(json.dumps({"events": len(bundle["events"]), "clock": bundle["clock"], "ticks": bundle["final_tick"]}))


if __name__ == "__main__":
    main()
