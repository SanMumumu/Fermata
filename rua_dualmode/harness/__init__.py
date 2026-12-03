"""Zero-privilege Agent-mode harness.

* ``rua_dualmode.harness`` (v2.1 core): open-vocabulary multi-view ``ground`` (visual hull),
  ``grasp_3d`` / ``nudge_3d`` with multi-candidate IK fallback (``plan_with_ik_fallback``),
  loop guards, and ``canonical_handoff_reset`` (manifold return before ACT resumes).
* ``rua_dualmode.harness.v2_2``: adds ``place_3d`` and grammar-constrained decoding.
* ``rua_dualmode.harness.v2_3`` (latest): LiteHarness state/feedback/receipt prompt, zoom crops,
  ``press_3d``, idle-arm guard and re-entrant ACT<->Agent hand-off.

Only RGB, language and proprioception are consumed; simulator object truth is never read.
Heavy simulator imports (sapien, open3d, sam3) are deferred to the modules that need them.
"""
