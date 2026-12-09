"""Zero-privilege Agent-mode harness.

* ``fermata.harness`` (core core): open-vocabulary multi-view ``ground`` (visual hull),
  ``grasp_3d`` / ``nudge_3d`` with multi-candidate IK fallback (``plan_with_ik_fallback``),
  loop guards, and ``canonical_handoff_reset`` (manifold return before ACT resumes).
* ``fermata.harness.ext``: adds ``place_3d`` and grammar-constrained decoding.
* ``fermata.harness.lite`` (latest): LiteHarness state/feedback/receipt prompt, zoom crops,
  ``press_3d``, idle-arm guard and re-entrant ACT<->Agent hand-off.

Only RGB, language and proprioception are consumed; simulator object truth is never read.
Heavy simulator imports (sapien, open3d, sam3) are deferred to the modules that need them.
"""
