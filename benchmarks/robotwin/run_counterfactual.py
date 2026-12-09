"""Experiment 1 on RoboTwin 2.0: same-state failure-cut five-branch counterfactual evaluation.

Example::

    python -m benchmarks.robotwin.run_counterfactual --num-gpus 4 \\
        --checkpoint $CHECKPOINT_DIR/Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt \\
        --adapter $CHECKPOINT_DIR/code_lora_robotwin/adapter --branches act_continue reset_act fixed_program agent_act router --router configs/router_head.json \\
        --tasks hanging_mug open_microwave --init-states 0:100 --output runs/robotwin_counterfactual
"""

from benchmarks.common.runner import counterfactual_main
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
    counterfactual_main(__doc__, make_env, "fermata.server.policies:robotwin_dual_policy", add_args)
