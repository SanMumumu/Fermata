"""Serve RGB-only SAM3 grounding + calibrated metric depth for the RoboDojo harness (one process per GPU).

Example::

    python -m benchmarks.robodojo.serve_perception --port 22200 \\
        --sam3-weights $CHECKPOINT_DIR/sam3/sam3.pt \\
        --depth-traced $CHECKPOINT_DIR/depth_anything_v2_small/depth_anything_v2_small_traced.pt
"""

from fermata.harness.robodojo.perception_server import main

if __name__ == "__main__":
    main()
