"""LIBERO-Pro adapter: single-arm Franka (``franka_libero``) in MuJoCo, built on :class:`LiberoMujocoAdapter`.

Protocol: zero-shot under 5 perturbation families. Locked base ``StarVLA/Qwen3-VL-OFT-LIBERO-4in1``
(``--track main``); optional ``--track pi_ablation`` (``StarVLA/Qwen3-VL-PI-LIBERO-4in1`` + blake2b rolling
noise). Any LIBERO-Plus fine-tuned base is rejected.

The LIBERO-Pro checkout is isolated from any other ``libero`` package via ``--libero-root`` (or
``$LIBERO_PRO_ROOT``) on ``PYTHONPATH`` and a private ``--libero-config-path`` / ``LIBERO_CONFIG_PATH``;
no ``pip install -e`` of the fork is needed. Pass the suites with ``--suites`` (names exactly as
registered in the fork's ``benchmark.get_benchmark_dict()``).
"""

from __future__ import annotations

from benchmarks.common.libero_mujoco import LiberoMujocoAdapter, resolve_libero_module
from benchmarks.common.libero_protocol import add_libero_args, apply_split, apply_track_defaults, isolate_libero_checkout

BENCHMARK = "libero_pro"
TRACKS = ("main", "pi_ablation")
DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


class LiberoProAdapter(LiberoMujocoAdapter):
    benchmark = BENCHMARK


def add_args(parser) -> None:
    g = parser.add_argument_group("LIBERO-Pro")
    g.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES), help="Registered suite names")
    g.add_argument("--resolution", type=int, default=256)
    g.add_argument("--num-steps-wait", type=int, default=10)
    add_libero_args(parser, BENCHMARK, TRACKS)


def make_env(args) -> LiberoProAdapter:
    apply_track_defaults(args, BENCHMARK)
    apply_split(args, BENCHMARK)
    module = resolve_libero_module(getattr(args, "libero_module", None))
    isolate_libero_checkout(BENCHMARK, libero_root=getattr(args, "libero_root", None),
                            config_path=getattr(args, "libero_config_path", None), module=module)
    return LiberoProAdapter(args.suites, resolution=args.resolution, num_steps_wait=args.num_steps_wait, libero_module=module)
