"""Serve the single-checkpoint Wall-OSS dual-mode policy for RoboDojo (Dual ARX-X5).

The server exposes System 1 ``ACT`` (adapters disabled, blake2b rolling flow noise) and System 2 ``AGENT``
(Code-LoRA) through one msgpack endpoint, plus the non-mutating Turn-0 probe consumed by the dual-entry
monotone router. The RoboDojo evaluation client connects to ``--host:--port``.

Example::

    python -m benchmarks.robodojo.serve_policy --port 21400 \\
        --checkpoint $CHECKPOINT_DIR/robodojo/plan_b_wall_oss/checkpoint \\
        --processor  $CHECKPOINT_DIR/robodojo/plan_b_wall_oss/assets/processor \\
        --adapter    $CHECKPOINT_DIR/code_lora_robodojo/adapter \\
        --router-pkl $CHECKPOINT_DIR/router_robodojo/mode_router_dojo.pkl
"""

from fermata.harness.robodojo.dual_server import main

if __name__ == "__main__":
    main()
