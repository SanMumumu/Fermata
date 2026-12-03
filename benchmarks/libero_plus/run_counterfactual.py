"""Experiment 1 on LIBERO-Plus via unified `rua_unified` zero-tuning runtime (`franka_libero.yaml`).

Example::

    python -m benchmarks.libero_plus.run_counterfactual --num-gpus 4 \\
        --checkpoint $CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt \\
        --adapter $CHECKPOINT_DIR/code_lora_libero/adapter --router configs/router_head.example.json \\
        --suites libero_spatial libero_goal --init-states 0:50 --output runs/libero_plus_counterfactual
"""

from benchmarks.common.runner import counterfactual_main
from benchmarks.libero_plus.adapter import add_args, make_env

if __name__ == "__main__":
    counterfactual_main(__doc__, make_env, "rua_unified.runtime:libero_unified_policy", add_args)
