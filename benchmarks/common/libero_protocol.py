"""LIBERO-family protocol guard and checkout isolation (shared by LIBERO-Pro and LIBERO-Plus launchers).

Two concerns live here:

1. **Locked evaluation bases.** ``configs/libero_checkpoints.yaml`` fixes which StarVLA release may be
   used on which benchmark / track. :func:`resolve_track` fills ``--backbone`` / ``--checkpoint``
   defaults from it and :func:`check_protocol` refuses forbidden combinations (for example any
   LIBERO-Plus fine-tuned base on LIBERO-Pro).
2. **Checkout isolation.** LIBERO-PRO and LIBERO-plus both ship a top-level ``libero`` package, and
   LIBERO-plus' ``setup.py`` (``find_packages()``) does not install it correctly. Instead of
   ``pip install -e``, each launcher puts *its own* checkout first on ``sys.path`` / ``PYTHONPATH`` and
   points ``LIBERO_CONFIG_PATH`` to a private config directory, so the two never shadow each other.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from fermata import CONFIGS_ROOT
from fermata.paths import expand_env_path

LIBERO_CHECKPOINTS_PATH = CONFIGS_ROOT / "libero_checkpoints.yaml"
ROOT_ENV = {"libero_pro": "LIBERO_PRO_ROOT", "libero_plus": "LIBERO_PLUS_ROOT"}


def load_checkpoint_matrix(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or LIBERO_CHECKPOINTS_PATH).read_text(encoding="utf-8"))


def resolve_track(benchmark: str, track: str | None = None, *, matrix: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the locked ``{backbone, checkpoint, hf_repo, rolling_noise}`` entry of a benchmark track."""
    m = (matrix or load_checkpoint_matrix())[benchmark]
    name = track or m["default_track"]
    if name not in m["tracks"]:
        raise ValueError(f"{benchmark}: unknown track {name!r}; choose from {sorted(m['tracks'])}")
    entry = dict(m["tracks"][name])
    entry["track"] = name
    entry["checkpoint"] = str(expand_env_path(entry["checkpoint"]))
    return entry


def check_protocol(benchmark: str, checkpoint: str | os.PathLike | None, *, matrix: dict[str, Any] | None = None) -> None:
    """Raise if ``checkpoint`` violates the benchmark's protocol red lines."""
    if checkpoint is None:
        return
    m = (matrix or load_checkpoint_matrix())[benchmark]
    text = str(checkpoint)
    for bad in m.get("forbidden_checkpoint_substrings") or []:
        if bad and bad in text:
            raise ValueError(
                f"Protocol violation: {benchmark} must not be evaluated with {text!r} "
                f"(matches forbidden base {bad!r}; it was fine-tuned on perturbed data)."
            )


def apply_track_defaults(args: Any, benchmark: str) -> dict[str, Any]:
    """Fill ``args.backbone`` / ``args.checkpoint`` from the locked track and enforce the protocol."""
    entry = resolve_track(benchmark, getattr(args, "track", None))
    if getattr(args, "backbone", None) in (None, ""):
        args.backbone = entry["backbone"]
    if getattr(args, "checkpoint", None) in (None, ""):
        args.checkpoint = Path(entry["checkpoint"])
    check_protocol(benchmark, args.checkpoint)
    return entry


#: Official / protocol splits. ``init_states`` uses the runner syntax (``"0:10"`` = 0..9).
SPLITS: dict[str, dict[str, dict[str, Any]]] = {
    # LIBERO-Pro: Train 15..49, Dev 10..14, official blind Eval 0..9 (seed 7 as in the official client).
    "libero_pro": {
        "train": {"init_states": "15:50", "seed": 7},
        "dev": {"init_states": "10:15", "seed": 7},
        "eval": {"init_states": "0:10", "seed": 7},
    },
    # LIBERO-Plus official protocol: every instance once, init index 0, seed 7 (configs/libero_plus/matrix.json).
    # Training uses physically disjoint init indices and seeds >= 100.
    "libero_plus": {
        "train": {"init_states": "1:50", "seed": 100},
        "eval": {"init_states": "0", "seed": 7},
    },
}


def apply_split(args: Any, benchmark: str) -> None:
    """Expand ``--split`` into ``--init-states`` / ``--seed`` (explicit values must not contradict it)."""
    split = getattr(args, "split", None)
    if not split:
        if getattr(args, "init_states", None) is None:  # no flags at all -> the official eval protocol
            args.init_states = SPLITS[benchmark]["eval"]["init_states"]
        return
    spec = SPLITS[benchmark][split]
    for key, val in spec.items():
        cur = getattr(args, key, None)
        if cur is None or cur == getattr(args, f"_default_{key}", None):
            setattr(args, key, val)
        elif str(cur) != str(val) and not (key == "seed" and split == "train" and int(cur) >= 100):
            raise ValueError(f"--split {split} fixes --{key.replace('_', '-')}={val}, got {cur}")


def write_libero_config(config_dir: Path, libero_root: Path, module: str = "libero.libero") -> Path:
    """Write ``<config_dir>/config.yaml`` pointing at ``libero_root`` (atomic; rewritten if it points elsewhere)."""
    config_dir = Path(config_dir).expanduser()
    cfg = config_dir / "config.yaml"
    pkg = Path(libero_root).expanduser().joinpath(*module.split("."))
    content = {
        "benchmark_root": str(pkg),
        "bddl_files": str(pkg / "bddl_files"),
        "init_states": str(pkg / "init_files"),
        "datasets": str(Path(libero_root).expanduser() / "datasets"),
        "assets": str(pkg / "assets"),
    }
    if cfg.is_file():
        try:
            if (yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("benchmark_root") == content["benchmark_root"]:
                return cfg
        except yaml.YAMLError:
            pass
    config_dir.mkdir(parents=True, exist_ok=True)
    tmp = config_dir / f".config.yaml.{os.getpid()}.tmp"
    tmp.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    os.replace(tmp, cfg)  # atomic: concurrent shard workers never see a partial file
    return cfg


def isolate_libero_checkout(
    benchmark: str,
    *,
    libero_root: str | os.PathLike | None = None,
    config_path: str | os.PathLike | None = None,
    module: str = "libero.libero",
) -> dict[str, str | None]:
    """Put the benchmark's own LIBERO checkout first on the import path and give it a private config dir.

    Must run before the first ``import libero``. Exported variables propagate to sharded workers.
    """
    root = libero_root or os.environ.get(ROOT_ENV.get(benchmark, ""), "")
    info: dict[str, str | None] = {"benchmark": benchmark, "libero_root": None, "libero_config_path": None}
    if root:
        root_p = Path(root).expanduser().resolve()
        if str(root_p) not in sys.path:
            sys.path.insert(0, str(root_p))
        pp = os.environ.get("PYTHONPATH", "")
        if str(root_p) not in pp.split(os.pathsep):
            os.environ["PYTHONPATH"] = os.pathsep.join([str(root_p)] + ([pp] if pp else []))
        info["libero_root"] = str(root_p)
    cfg = config_path or os.environ.get("LIBERO_CONFIG_PATH")
    if cfg:
        cfg_p = Path(cfg).expanduser()
        os.environ["LIBERO_CONFIG_PATH"] = str(cfg_p)
        if info["libero_root"]:
            write_libero_config(cfg_p, Path(info["libero_root"]), module)
        info["libero_config_path"] = str(cfg_p)
    return info


def assert_module_from_checkout(module: str, libero_root: str | None) -> str:
    """Import ``module`` and verify it comes from ``libero_root`` (detects a shadowing ``libero`` package)."""
    mod = importlib.import_module(module)
    origin = str(Path(getattr(mod, "__file__", "") or "").resolve())
    if libero_root and not origin.startswith(str(Path(libero_root).resolve())):
        raise ImportError(f"{module} was imported from {origin}, not from the isolated checkout {libero_root}")
    return origin


def add_libero_args(parser: Any, benchmark: str, tracks: tuple[str, ...]) -> None:
    g = parser.add_argument_group(f"{benchmark} protocol / isolation")
    g.add_argument("--track", default=None, choices=tracks,
                   help="Locked evaluation base from configs/libero_checkpoints.yaml (default: benchmark default)")
    g.add_argument("--backbone", default=None,
                   help="Backbone binding key in configs/embodiments/franka_libero.yaml (default: from --track)")
    g.add_argument("--libero-module", default=None,
                   help="LIBERO python module (default: $FERMATA_LIBERO_MODULE / $RUA_LIBERO_MODULE / libero.libero)")
    g.add_argument("--libero-root", default=None,
                   help=f"Checkout put first on PYTHONPATH (default: ${ROOT_ENV[benchmark]})")
    g.add_argument("--libero-config-path", default=None,
                   help="Private LIBERO_CONFIG_PATH directory (default: $LIBERO_CONFIG_PATH)")
    g.add_argument("--split", default=None, choices=tuple(SPLITS[benchmark]),
                   help="Protocol split; sets --init-states/--seed: " +
                        "; ".join(f"{k}={v['init_states']}@seed{v['seed']}" for k, v in SPLITS[benchmark].items()))
    # LIBERO clients (official StarVLA eval) seed the env with 7; remember defaults to detect explicit overrides.
    # --init-states defaults to None here: without --split / --init-states the official eval split is used.
    parser.set_defaults(seed=7, _default_seed=7, init_states=None, _default_init_states=None)
