"""RUA-DualMode: one VLA backbone, two modes (ACT action chunks / Agent code programs).

Sub-packages
------------
server    single-backbone dual-mode policy (adapter-gated ACT, Code-LoRA Agent), RPC worker
harness   zero-privilege 3D tool harness (ground / grasp_3d / place_3d / nudge_3d, IK fallback,
          canonical hand-off reset)
monitor   proprioception-only failure monitors (kinematic monitor v2.1)
router    State Forking Router (pre-dispatch Agent-vs-ACT advantage) and RL trigger training
training  Code-LoRA SFT / RFT trainers and dataset contracts
sim       simulator runtime glue (RoboTwin 2.0)
libero    LIBERO-Plus reference stack (agent harness, fork/evaluation services)
"""

__version__ = "0.1.0"
