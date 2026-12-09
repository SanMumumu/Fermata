"""Experiment 2 on LIBERO-Plus via unified `fermata` zero-tuning runtime (`franka_libero.yaml`).

Example::

    python -m benchmarks.libero_plus.run_closed_loop --num-gpus 8 --mode dual \\
        --track A \\
        --adapter $CHECKPOINT_DIR/code_lora_libero/adapter --init-states 0:50 --output runs/libero_plus_closed_loop

Use ``--mode act_only`` (same command) for the ACT-only baseline.

``--checkpoint`` / ``--backbone`` default to the locked base of ``--track`` (configs/libero_checkpoints.yaml).
Launch through ``scripts/run_libero_plus.sh`` to isolate the checkout via PYTHONPATH + LIBERO_CONFIG_PATH.
"""

from benchmarks.common.runner import closed_loop_main
from benchmarks.libero_plus.adapter import add_args, make_env

if __name__ == "__main__":
    closed_loop_main(__doc__, make_env, "fermata.runtime:libero_unified_policy", add_args)
