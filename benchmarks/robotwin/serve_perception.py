"""Serve RGB-only SAM3 grounding + geometrically calibrated metric depth for the RoboTwin 2.0 full harness.

Example::

    python -m benchmarks.robotwin.serve_perception --port 20250 --device cuda:0
"""

from fermata.harness.robotwin.perception_server import main

if __name__ == "__main__":
    main()
