"""Experiment 2 on RoboTwin 2.0: single-model dual-mode end-to-end closed-loop evaluation (use --mode act_only for the baseline).

Example::

    python -m benchmarks.robotwin.run_closed_loop --num-gpus 4 \\
        --checkpoint $CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt \\
        --adapter $CHECKPOINT_DIR/code_lora_robotwin/adapter --mode dual --max-switches 2 \\
        --tasks hanging_mug open_microwave --init-states 0:100 --output runs/robotwin_closed_loop
"""

from benchmarks.common.runner import closed_loop_main
from benchmarks.robotwin.adapter import RoboTwinAdapter


def add_args(parser) -> None:
    g = parser.add_argument_group("RoboTwin 2.0")
    g.add_argument("--setting", default="demo_randomized", choices=("demo_clean", "demo_randomized"))
    g.add_argument("--num-init-states", type=int, default=100, help="Registered initial states per task")
    g.add_argument("--seed-offset", type=int, default=100000, help="Simulator seed = offset + init_state + --seed")
    g.add_argument("--step-limit", type=int, default=None)
    g.add_argument("--harness-version", default="lite", choices=("core", "lite", "full"),
                   help="full = RGB metric depth + pre-grounded 3D scene + 4-hook tool bank "
                        "(experimental: needs a perception client wired into the adapter and a policy "
                        "trained on the full-harness protocol)")


def make_env(args) -> RoboTwinAdapter:
    return RoboTwinAdapter(args.tasks, setting=args.setting, num_init_states=args.num_init_states,
                           seed_offset=args.seed_offset, step_limit=args.step_limit,
                           harness_version=args.harness_version)


if __name__ == "__main__":
    closed_loop_main(__doc__, make_env, "fermata.server.policies:robotwin_dual_policy", add_args)
