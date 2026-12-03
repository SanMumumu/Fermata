"""Score two real forced options from a verified Plus native boundary after authorization."""

from contextlib import contextmanager
import argparse
import json
from pathlib import Path

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, CHECKOUT, policy_identity, require_permit, require_prefix, verify_checkout
from rua_dualmode.libero.benchmark.libero_plus.rpc import Client, Transport
from rua_dualmode.libero.benchmark.libero_plus.task_registry import Registry
from rua_dualmode.libero.state_forking.libero_plus import inspect_fork, paired, protocol


@contextmanager
def fork_video(world, branch):
    import imageio.v2 as imageio
    import numpy as np

    with imageio.get_writer(branch / "episode.mp4", fps=20) as video, (branch/"ticks.jsonl").open("x") as ticks:
        def frame(w):
            view=w.observation()
            video.append_data(np.hstack((view.agentview,view.wrist)))
            return view

        def record(w, action):
            view=frame(w)
            ticks.write(json.dumps({"tick":len(w.history), "action":action.tolist(), "proprio":view.proprio.tolist(),
                                    **getattr(w,"last_control_interval",{}), **getattr(w,"control_source",{})})+"\n")

        frame(world)
        previous=world.on_tick
        world.on_tick=record
        try:
            yield
        finally:
            world.on_tick=previous


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fork", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--checkout", type=Path, default=CHECKOUT)
    p.add_argument("--adapter", choices=CFG["adapters"], default="normal")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--permit", type=Path)
    p.add_argument("--rpc-url", default=CFG["rpc_url"])
    p.add_argument("--option-tick-cap", type=int, help="Diagnostic recovery control-step limit; reserves one OFT chunk")
    args = p.parse_args(argv)
    transport = Transport(args.rpc_url)
    identity = policy_identity(args.adapter)
    if not args.dry_run:
        require_permit(args.permit, "fork")
        require_prefix("sim")
        from rua_dualmode.libero.benchmark.libero_plus.preflight import check_environment

        check_environment()
        if not (args.fork and args.out):
            p.error("Specify a fork and a new output directory")
    if args.fork:
        verify_checkout(args.checkout)
        ctx = json.loads((args.fork / "fork.json").read_text())["context"]["spec"]
        (spec,) = Registry(args.checkout).select([f"{ctx['suite']}/{ctx['instance_id']}"])
        inspect_fork(args.fork, spec)
    if args.dry_run:
        print(json.dumps(protocol(identity, option_tick_cap=args.option_tick_cap)))
        return
    from rua_dualmode.libero.benchmark.libero_plus.reset_adapter import PlusWorld
    from rua_dualmode.libero.agent_harness.libero_plus import LiveHarness

    client = Client(identity, transport)
    paired(
        args.fork,
        args.out,
        spec,
        client,
        lambda s, d, m: PlusWorld.open(s, args.checkout, d, args.permit, scope="fork"),
        lambda w, d: LiveHarness(w, d, args.permit, "fork"),
        record_world=fork_video,
        option_tick_cap=args.option_tick_cap,
    )


if __name__ == "__main__":
    main()
