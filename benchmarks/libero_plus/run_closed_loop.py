"""Experiment 2 on LIBERO-Plus via unified `rua_unified` zero-tuning runtime (`franka_libero.yaml`).

Example::

    python -m benchmarks.libero_plus.run_closed_loop --num-gpus 8 --mode dual \\
        --checkpoint $CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt \\
        --adapter $CHECKPOINT_DIR/code_lora_libero/adapter --init-states 0:50 --output runs/libero_plus_closed_loop

Use ``--mode act_only`` (same command) for the ACT-only baseline.
"""

from benchmarks.common.runner import closed_loop_main
from benchmarks.libero_plus.adapter import add_args, make_env

if __name__ == "__main__":
    closed_loop_main(__doc__, make_env, "rua_unified.runtime:libero_unified_policy", add_args)
