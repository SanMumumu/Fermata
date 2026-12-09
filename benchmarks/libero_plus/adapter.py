"""LIBERO-Plus adapter: single-arm Franka in MuJoCo, built on :class:`LiberoMujocoAdapter`.

LIBERO-Plus ships as a drop-in fork of the ``libero`` package, so the base adapter works unchanged;
only suite enumeration differs.  Pass the perturbation suites you want with ``--suites``
(names exactly as registered in the installed fork's ``benchmark.get_benchmark_dict()``).
Override :meth:`make_env` here if your perturbation needs extra constructor arguments.
"""

from __future__ import annotations

import os

from benchmarks.common.libero_mujoco import LiberoMujocoAdapter

DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


class LiberoPlusAdapter(LiberoMujocoAdapter):
    libero_module = os.environ.get("FERMATA_LIBERO_MODULE", "libero.libero")


def add_args(parser) -> None:
    g = parser.add_argument_group("LIBERO-Plus")
    g.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES), help="Registered suite names")
    g.add_argument("--resolution", type=int, default=256)
    g.add_argument("--num-steps-wait", type=int, default=10)


def make_env(args) -> LiberoPlusAdapter:
    return LiberoPlusAdapter(args.suites, resolution=args.resolution, num_steps_wait=args.num_steps_wait)
