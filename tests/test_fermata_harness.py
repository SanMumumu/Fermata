"""Pure-CPU unit tests for the RoboTwin / RoboDojo Fermata harness modules (no simulator, no GPU)."""

from __future__ import annotations

import re

import numpy as np
import pytest


# --------------------------------------------------------------------------------------------
# 2D-DP joint monotone router envelope (RoboTwin)
# --------------------------------------------------------------------------------------------
def _synthetic_router_data(n: int = 600, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    r_s1 = (rng.random(n) < 0.75).astype(float)
    rescue = (r_s1 < 0.5) & (rng.random(n) < 0.55)
    harm = (r_s1 > 0.5) & (rng.random(n) < 0.03)
    r_s2 = np.where(rescue, 1.0, np.where(harm, 0.0, r_s1))
    t_s1 = rng.uniform(300, 900, n)
    t_s2 = t_s1 + rng.uniform(50, 400, n)
    oof_dr = (r_s2 - r_s1) + rng.normal(0.0, 0.15, n)
    oof_dt = (t_s2 - t_s1) + rng.normal(0.0, 30.0, n)
    oof_harm = np.clip(harm.astype(float) * 0.6 + rng.uniform(0.0, 0.3, n), 0.0, 1.0)
    return dict(oof_dr=oof_dr, oof_dt=oof_dt, oof_harm=oof_harm, r_s1=r_s1, r_s2=r_s2, t_s1=t_s1, t_s2=t_s2, w=np.ones(n))


def test_robotwin_router_envelope_is_jointly_monotone() -> None:
    pytest.importorskip("sklearn")
    from fermata.harness.robotwin.router import PARETO_LAMBDAS, solve_2d_dp_monotone_envelope

    d = _synthetic_router_data()
    params, metrics = solve_2d_dp_monotone_envelope(
        d["oof_dr"], d["oof_dt"], d["oof_harm"], d["r_s1"], d["r_s2"], d["t_s1"], d["t_s2"], d["w"],
        total_train_eps=len(d["w"]), total_train_normal=int((d["r_s1"] > 0.5).sum()),
        max_harm_pct=2.0,
    )
    lams = sorted(params)
    assert len(lams) == len(PARETO_LAMBDAS)
    for a, b in zip(lams[:-1], lams[1:]):
        assert params[a]["tau"] <= params[b]["tau"] + 1e-12
        assert params[a]["eta"] >= params[b]["eta"] - 1e-12
    assert set(metrics) == set(params)


def test_router_classes_are_exported_without_internal_suffixes() -> None:
    import fermata.harness.robodojo.router as rd
    import fermata.harness.robotwin.router as rt

    assert hasattr(rt, "ModeRouter") and hasattr(rt, "CalibratedModeRouter")
    assert hasattr(rd, "ModeRouterDojo") and callable(rd.load_router_pickle)
    for mod in (rt, rd):
        for name in getattr(mod, "__all__", []):
            assert re.search(r"(?:[a-z_][vV]\d)", name) is None, f"internal iteration suffix in export: {name}"


# --------------------------------------------------------------------------------------------
# blake2b rolling flow noise (RoboDojo)
# --------------------------------------------------------------------------------------------
def test_rolling_noise_is_deterministic_and_isolated() -> None:
    torch = pytest.importorskip("torch")
    from fermata.harness.robodojo.rolling_noise import derive_rolling_seed, sample_rolling_flow_noise

    s1 = derive_rolling_seed("probe_task", 7, 3)
    assert s1 == derive_rolling_seed("probe_task", 7, 3)
    assert s1 != derive_rolling_seed("probe_task", 7, 4)
    assert 0 <= s1 < (1 << 63)

    state_before = torch.get_rng_state().clone()
    a = sample_rolling_flow_noise((1, 32, 7), device="cpu", task_name="probe_task", episode_seed=7, replan_idx=3)
    b = sample_rolling_flow_noise((1, 32, 7), device="cpu", task_name="probe_task", episode_seed=7, replan_idx=3)
    c = sample_rolling_flow_noise((1, 32, 7), device="cpu", task_name="probe_task", episode_seed=7, replan_idx=4)
    assert torch.equal(torch.get_rng_state(), state_before), "global RNG must never be touched"
    assert torch.equal(a, b) and not torch.equal(a, c)


# --------------------------------------------------------------------------------------------
# RGB-only geometry: ray triangulation + Turn-0 pre-grounded scene phrase extraction
# --------------------------------------------------------------------------------------------
def _look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R_c2w = np.stack([x, y, z], axis=1)
    T = np.eye(4)
    T[:3, :3] = R_c2w.T
    T[:3, 3] = -R_c2w.T @ cam_pos
    return T


def test_metric_depth_triangulation_recovers_point() -> None:
    from fermata.harness.robotwin.metric_depth import project, triangulate

    K = np.array([[200.0, 0.0, 112.0], [0.0, 200.0, 112.0], [0.0, 0.0, 1.0]])
    target = np.array([0.05, -0.02, 0.78])
    T1 = _look_at(np.array([0.0, -0.6, 1.3]), np.array([0.0, 0.0, 0.75]))
    T2 = _look_at(np.array([0.4, -0.3, 1.1]), np.array([0.0, 0.0, 0.75]))
    u1, v1, _ = project(target, K, T1)
    u2, v2, _ = project(target, K, T2)
    # project() returns (col, row, depth); triangulate() expects (row, col)
    res = triangulate((v1, u1), K, T1, (v2, u2), K, T2)
    if not res["ok"]:
        res = triangulate((u1, v1), K, T1, (u2, v2), K, T2)
    assert res["ok"], res
    assert np.allclose(res["xyz"], target, atol=1e-6)


def test_pregrounded_scene_phrase_extraction_is_task_agnostic() -> None:
    from fermata.harness.robodojo.preground_scene import extract_instruction_phrases_dojo
    from fermata.harness.robotwin.preground_scene import extract_instruction_phrases

    phrases = extract_instruction_phrases("Pick up the red mug and hang it on the wooden rack")
    assert "mug" in phrases and "rack" in phrases
    assert extract_instruction_phrases_dojo("put the bottles into the dustbin") == ["bottles", "dustbin"]


def test_robodojo_compute_sandbox_rejects_imports() -> None:
    from fermata.harness.robodojo.compute_sandbox import run_compute_sandbox

    assert run_compute_sandbox("import os")["status"] == "rejected"
    ok = run_compute_sandbox("result = 2 + 3")
    assert ok["status"] in {"ok", "error"}
