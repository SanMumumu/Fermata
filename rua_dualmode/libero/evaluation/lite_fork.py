"""Execute selected real local controls from a verified LIBERO-Plus snapshot."""
from rua_dualmode.paths import LIBERO_PKG

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, CHECKOUT, agent_wire, harness_variant, policy_identity, require_permit, require_prefix, revision, ROOT, verify_checkout
from rua_dualmode.libero.benchmark.libero_plus.rpc import Client, Transport
from rua_dualmode.libero.benchmark.libero_plus.task_registry import Registry
from rua_dualmode.libero.evaluation.fork_libero_plus import fork_video
from rua_dualmode.libero.state_forking.lite import ARMS, evaluate_arm, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fork", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", choices=ARMS, nargs="+", required=True)
    p.add_argument("--permit", type=Path, required=True)
    p.add_argument("--checkout", type=Path, default=CHECKOUT)
    p.add_argument("--rpc-url", default=CFG["rpc_url"])
    p.add_argument("--act-checkpoint", type=Path, help="Run the default ACT path of one shared Lite server in A0")
    p.add_argument("--lite-rpc-url")
    p.add_argument("--lite-checkpoint", type=Path)
    p.add_argument("--full-rpc-url")
    p.add_argument("--full-adapter", choices=CFG["adapters"], default="recovery")
    p.add_argument("--option-steps", type=int, choices=(32, 64, 128), default=32)
    p.add_argument("--teacher-room", type=Path, help="Public request/answer spool for the session teacher")
    p.add_argument("--teacher", choices=("geometry", "clearance", "short", "retry", "physical_t1", "physical_t3", "physical_t3_feedback", "physical_t3_reground","physical_t3_prefix","physical_t3_pixels"), default="geometry")
    p.add_argument("--perception-mode", choices=("primary","crossview","physical","physical_payload","physical_release","physical_prefix","physical_pixels","physical_prefix_patch","physical_fusion"), default="primary")
    p.add_argument("--program-calls", type=int, default=8)
    p.add_argument("--suffix-steps", type=int, default=8)
    p.add_argument("--hold-steps", type=int, help="Match a shorter measured correction duration in A1")
    p.add_argument("--replan-steps", type=int, default=2)
    p.add_argument("--replan-duration", type=int, help="Duration-matched A2 execution; stride stays fixed")
    p.add_argument("--exact-glass", action="store_true")
    args = p.parse_args(argv)
    if len(args.arms) != len(set(args.arms)):
        p.error("Duplicate arm within an execution")
    if "A4" in args.arms and args.lite_checkpoint is None:
        p.error("A4 requires its frozen Recovery LoRA directory")
    if args.replan_duration is not None and "A2" not in args.arms:
        p.error("--replan-duration applies to A2")
    if args.hold_steps is not None and "A1" not in args.arms:
        p.error("--hold-steps applies to A1")
    if "TA" in args.arms and (not args.teacher_room or "A3" in args.arms):
        p.error("TA requires a public teacher room and its own teacher execution")
    require_permit(args.permit, "fork")
    require_prefix("sim")
    from rua_dualmode.libero.benchmark.libero_plus.preflight import check_environment
    from rua_dualmode.libero.benchmark.libero_plus.reset_adapter import PlusWorld

    check_environment()
    verify_checkout(args.checkout)
    if args.exact_glass:
        os.environ["PLUS_EXACT_GLASS"] = "1"
    ctx = json.loads((args.fork / "fork.json").read_text())["context"]["spec"]
    spec, = Registry(args.checkout).select([f"{ctx['suite']}/{ctx['instance_id']}"])
    base = Client(policy_identity("native"), Transport(args.rpc_url))
    clients = {arm: base for arm in args.arms}
    if args.act_checkpoint:
        if args.arms != ["A0"]:
            p.error("--act-checkpoint requires the default native-only A0 arm")
        from rua_dualmode.libero.evaluation.serve_lite import lite_identity
        clients["A0"] = Client(lite_identity(args.act_checkpoint), Transport(args.rpc_url))
    make_lite = make_full = decide = record = teacher_id = None
    if {"A3", "A4", "TA"} & set(args.arms):
        from rua_dualmode.libero.agent_harness.lite_recovery import LiteRecovery
        from rua_dualmode.libero.agent_harness.lite_wire import record_decision
        lite_class = LiteRecovery
        if args.perception_mode == "crossview":
            from rua_dualmode.libero.agent_harness.lite_multiview import CrossViewLiteRecovery
            lite_class = CrossViewLiteRecovery

        if args.perception_mode == "physical":
            from rua_dualmode.libero.agent_harness.physical_progress import PhysicalProgressLiteRecovery
            lite_class = PhysicalProgressLiteRecovery
        if args.perception_mode == "physical_payload":
            from rua_dualmode.libero.agent_harness.physical_progress import PhysicalPayloadRecovery
            lite_class = PhysicalPayloadRecovery
        if args.perception_mode == "physical_release":
            from rua_dualmode.libero.agent_harness.physical_progress import PhysicalReleaseRecovery
            lite_class = PhysicalReleaseRecovery

        if args.perception_mode=="physical_pixels":
            from rua_dualmode.libero.agent_harness.physical_bundle import PhysicalPixels
            lite_class=PhysicalPixels
        if args.perception_mode in {"physical_prefix","physical_prefix_patch"}:
            from rua_dualmode.libero.agent_harness.physical_native_prefix import NativePrefixRecovery, NativePrefixPatchRecovery
            lite_class=NativePrefixPatchRecovery if args.perception_mode=="physical_prefix_patch" else NativePrefixRecovery
        if args.perception_mode=="physical_fusion":
            from rua_dualmode.libero.agent_harness.physical_bundle import PhysicalFusionRecovery
            lite_class=PhysicalFusionRecovery
        record = record_decision
        def make_lite(world, branch, protocol):
            return lite_class(
                world, branch, args.permit, scope="fork", control_steps=protocol["option_steps"],
                program_calls=protocol["program_calls"], suffix_steps=protocol["suffix_steps"],
            )
    if "A3" in args.arms:
        from rua_dualmode.libero.agent_harness import lite_teacher as lite_teacher

        module = lite_teacher
        if args.teacher == "clearance":
            from rua_dualmode.libero.agent_harness import lite_teacher_clearance as module
        if args.teacher == "short":
            from rua_dualmode.libero.agent_harness import lite_teacher_dose as module
        if args.teacher == "retry":
            from rua_dualmode.libero.agent_harness import lite_teacher_retry as module
        if args.teacher=="physical_t3_pixels":
            if args.perception_mode not in {"physical_pixels","physical_fusion"}:
                p.error("Pixel teacher requires the registered public point interface")
            from rua_dualmode.libero.agent_harness import physical_teacher_pixels as module
            decide=module.t3_pixel_call
        elif args.teacher=="physical_t3_prefix":
            if args.perception_mode not in {"physical_prefix","physical_prefix_patch","physical_fusion"}:
                p.error("The pre-handoff release teacher needs authenticated native sensor history")
            from rua_dualmode.libero.agent_harness import physical_prefix_teacher as module
            decide=module.prefix_release_call
        elif args.teacher=="physical_t3_reground":
            from rua_dualmode.libero.agent_harness import physical_teacher_reground as module
            decide=module.t3_reground_call
        elif args.teacher=="physical_t3_feedback":
            from rua_dualmode.libero.agent_harness import physical_teacher_feedback as module
            decide=module.t3_feedback_call
        elif args.teacher in {"physical_t1", "physical_t3"}:
            from rua_dualmode.libero.agent_harness import physical_teacher as module
            decide = module.t1_call if args.teacher == "physical_t1" else module.t3_call
        else:
            decide = module.geometry_call
        teacher_id = {
            "kind": "verified_geometry", "variant": args.teacher, "module": module.__name__,
            "sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            "base_teacher_sha256": hashlib.sha256(Path(lite_teacher.__file__).read_bytes()).hexdigest(),
        }
    if "TA" in args.arms:
        from rua_dualmode.libero.agent_harness import lite_session_teacher as session
        guide=""
        if args.perception_mode in {"physical_pixels","physical_fusion"}:
            from rua_dualmode.libero.agent_harness.physical_pixels import GUIDE
            guide=GUIDE
        decide = session.SessionTeacher(args.teacher_room,extra_guide=guide)
        teacher_id = {"kind":"interactive_codex", "module":session.__name__,
                      "sha256":hashlib.sha256(Path(session.__file__).read_bytes()).hexdigest()}
    if "A4" in args.arms:
        from rua_dualmode.libero.evaluation.serve_lite import lite_identity

        clients["A4"] = Client(lite_identity(args.lite_checkpoint), Transport(args.lite_rpc_url or args.rpc_url))
    if "A5" in args.arms:
        from rua_dualmode.libero.agent_harness.libero_plus import LiveHarness

        os.environ.setdefault("PLUS_AGENT_WIRE", "captain-measured-cells-v2")
        if harness_variant() != "H0" or agent_wire() != "captain-measured-cells-v2":
            p.error("A5 compares the measured Full CaPtain H0 interface")
        clients["A5"] = Client(policy_identity(args.full_adapter), Transport(args.full_rpc_url or args.rpc_url))
        def make_full(world, branch):
            return LiveHarness(world, branch, args.permit, "fork")
    physical_sources = {}
    if args.perception_mode in {"physical","physical_payload","physical_release","physical_prefix","physical_pixels","physical_prefix_patch","physical_fusion"}:
        for rel in ("agent_harness/physical_progress.py","agent_harness/physical_control.py","agent_harness/physical_teacher.py","agent_harness/physical_payload.py","recovery/object_progress.py","agent_harness/physical_release.py","agent_harness/physical_teacher_feedback.py","agent_harness/physical_teacher_reground.py"):
            path = ROOT / rel
            if path.is_file():
                physical_sources[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.perception_mode in {"physical_pixels","physical_fusion"}:
        for rel in ("agent_harness/physical_pixels.py","agent_harness/physical_teacher_pixels.py","agent_harness/physical_bundle.py"):
            physical_sources[rel]=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
    if args.perception_mode in {"physical_prefix","physical_prefix_patch","physical_fusion"}:
        for rel in ("agent_harness/physical_native_prefix.py","agent_harness/physical_prefix_teacher.py","recovery/prefix_tracks.py"):
            physical_sources[rel]=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "invocation.json", {
        "arguments": sys.argv[1:] if argv is None else argv,
        "fork": str(args.fork.resolve()), "arms": args.arms, "instance": spec.key,
        "code_revision": revision(ROOT),
        "source_sha256": {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in (
            "state_forking/lite.py", "agent_harness/lite_wire.py", "agent_harness/lite_recovery.py",
            "agent_harness/libero_plus.py", "agent_harness/lite_teacher.py", "evaluation/lite_fork.py")},
        "teacher": teacher_id, "perception_mode": args.perception_mode, "physical_sources":physical_sources,
        "crossview_sha256": (hashlib.sha256((LIBERO_PKG / "agent_harness/lite_multiview.py").read_bytes()).hexdigest()
                             if args.perception_mode=="crossview" else None),
        "server_by_arm": {arm: client.transport.url for arm, client in clients.items()},
    })
    def factory(s,d):
        w=PlusWorld.open(s,args.checkout,d,args.permit,scope="fork")
        if args.perception_mode in {"physical_prefix","physical_prefix_patch","physical_fusion"} and set(args.arms)&{"A3","A4","TA"}:
            from rua_dualmode.libero.agent_harness.physical_native_prefix import attach_native_sensors
            try:return attach_native_sensors(w,args.fork,d,args.permit)
            except BaseException:
                w.close()
                raise
        return w

    failures = []
    for arm in args.arms:
        try:
            require_permit(args.permit, "fork")
            row = evaluate_arm(
                args.fork, args.out / arm, spec, arm, clients[arm],
                factory,
                option_steps=args.option_steps, program_calls=args.program_calls,
                suffix_steps=args.suffix_steps, replan_steps=args.replan_steps, hold_steps=args.hold_steps, replan_duration=args.replan_duration,
                record_world=fork_video, make_lite=make_lite, teacher=decide,
                teacher_identity=teacher_id, record_decision=record, make_full=make_full,
            )
        except Exception as exc:
            failures.append({"arm": arm, "error": repr(exc)})
            print(f"{arm} interrupted: {exc!r}", file=sys.stderr, flush=True)
        else:
            print(json.dumps({k: row[k] for k in ("instance", "tick", "arm", "success",
                                                  "option_ticks", "suffix_ticks", "wall_s")}), flush=True)
    if failures:
        write_json(args.out / "interruptions.json", failures)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
