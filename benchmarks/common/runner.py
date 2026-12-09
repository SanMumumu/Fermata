"""Generic drivers turning an adapter factory + policy factory into the two standard experiments."""

from __future__ import annotations

from typing import Any, Callable

from benchmarks.common import cli, closed_loop, counterfactual
from benchmarks.common.adapter import SimEnvAdapter
from benchmarks.common.policy import LinearStateForkingRouter, load_policy


def _cases(env: SimEnvAdapter, args) -> list[tuple[str, int]]:
    tasks = args.tasks or env.task_names()
    wanted = cli.parse_range(args.init_states)
    return [(t, i) for t in tasks for i in wanted if i < env.num_init_states(t)]


def _policy(args, default_policy: str):
    kwargs = {"checkpoint": args.checkpoint, "adapter": args.adapter}
    if getattr(args, "backbone", None):
        kwargs["backbone_key"] = args.backbone
    return load_policy(args.policy or default_policy, **kwargs)


def counterfactual_main(description: str, make_env: Callable[[Any], SimEnvAdapter], default_policy: str,
                        add_args: Callable | None = None) -> None:
    p = cli.base_parser(description)
    p.add_argument("--branches", nargs="+", default=list(counterfactual.BRANCHES), choices=counterfactual.BRANCHES)
    p.add_argument("--cut-step", type=int, default=None,
                   help="Fixed failure cut (control steps). Default: first monitor trigger")
    if add_args:
        add_args(p)
    args = p.parse_args()
    if cli.maybe_launch_shards(args):
        cli.merge(args, counterfactual.summarize)
        return
    env = make_env(args)
    policy = _policy(args, default_policy)
    router = LinearStateForkingRouter.load(args.router)
    cases, out = cli.my_cases(args, _cases(env, args))
    done = cli.done_keys(out)
    try:
        for task, idx in cases:
            if (task, idx) in done:
                continue
            row = counterfactual.evaluate_case(
                env, policy, task, idx, branches=tuple(args.branches), router=router, cut_step=args.cut_step,
                seed=args.seed, agent_budget=args.agent_budget, agent_rounds=args.agent_rounds,
                reset_mode=args.reset_mode, monitor_kwargs=cli.monitor_kwargs(args))
            counterfactual.write_row(out, row)
    finally:
        policy.close()
        env.close()
    if args.shard is None:
        cli.merge(args, counterfactual.summarize)


def closed_loop_main(description: str, make_env: Callable[[Any], SimEnvAdapter], default_policy: str,
                     add_args: Callable | None = None) -> None:
    p = cli.base_parser(description)
    p.add_argument("--mode", choices=("dual", "act_only"), default="dual")
    p.add_argument("--max-switches", type=int, default=2, help="Max ACT->Agent switches per episode")
    if add_args:
        add_args(p)
    args = p.parse_args()
    if cli.maybe_launch_shards(args):
        cli.merge(args, closed_loop.summarize)
        return
    env = make_env(args)
    policy = _policy(args, default_policy)
    router = LinearStateForkingRouter.load(args.router)
    cases, out = cli.my_cases(args, _cases(env, args))
    done = cli.done_keys(out)
    try:
        for task, idx in cases:
            if (task, idx) in done:
                continue
            row = closed_loop.run_episode(
                env, policy, task, idx, seed=args.seed, mode=args.mode, router=router,
                max_switches=args.max_switches, agent_budget=args.agent_budget, agent_rounds=args.agent_rounds,
                reset_mode=args.reset_mode, monitor_kwargs=cli.monitor_kwargs(args))
            counterfactual.write_row(out, row)
    finally:
        policy.close()
        env.close()
    if args.shard is None:
        cli.merge(args, closed_loop.summarize)
