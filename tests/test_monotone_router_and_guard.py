"""Pure-CPU Unit Tests: Universal 19D Monitor, Provably Monotone Router Envelope, & GPU Isolation Guard."""

from __future__ import annotations

import numpy as np

from rua_unified.core.monitor import (
    UniversalKinematicMonitor,
    compute_normalized_chunk_kinematics_8d,
)
from rua_unified.core.router import EndogenousStateForkingRouter
from rua_unified.embodiment import load_embodiment_config
from rua_unified.scheduler.gpu_isolation_guard import evaluate_gpu_isolation


def test_universal_kinematic_monitor_bimanual_and_single_arm() -> None:
    for emb_name in ("aloha_robotwin", "franka_libero"):
        emb = load_embodiment_config(emb_name)
        mon = UniversalKinematicMonitor(emb, step_limit=300)
        q = np.zeros(emb.dof_total, dtype=np.float32)
        chunk = np.zeros((16, emb.dof_total), dtype=np.float32)
        c8 = compute_normalized_chunk_kinematics_8d(chunk, q, emb)
        assert c8.shape == (8,)

        # Feed 60 quasi-static steps -> must trigger `kinematic_quasi_static_stall` at earliest_step=50
        triggered_reason = None
        for _ in range(60):
            ee = {a: np.array([0.1, 0.0, 0.9], dtype=np.float32) for a in emb.arms}
            ap = {a: 1.0 for a in emb.arms}
            out = mon.update(q, ee, ap, new_chunk=chunk)
            assert out["feature_vector"].shape == (19,)
            if out["triggered"] and triggered_reason is None:
                triggered_reason = out["reason"]
        assert triggered_reason == "kinematic_quasi_static_stall"


def test_monotone_router_envelope_eliminates_high_lambda_intervention_spikes() -> None:
    rng = np.random.default_rng(123)
    n_tr, n_te = 240, 200

    def _make_split(n: int) -> dict[str, np.ndarray]:
        # 40% failed S1 episodes (rescuable), 60% normal S1 episodes (risk of harm if intervened)
        is_fail = (rng.random(n) < 0.40).astype(np.float32)
        h_first = rng.normal(0.0, 1.0, size=(n, 32)).astype(np.float32)
        h_mean = rng.normal(0.0, 1.0, size=(n, 32)).astype(np.float32)
        h_first[:, 0] += 2.2 * is_fail
        h_mean[:, 1] += 1.8 * is_fail
        h_std = (0.4 + 0.3 * is_fail + rng.normal(0.0, 0.05, size=n)).astype(np.float32)
        kin = rng.normal(0.0, 1.0, size=(n, 19)).astype(np.float32)
        kin[:, 0] += 1.5 * is_fail
        trig = np.eye(3, dtype=np.float32)[rng.integers(0, 3, size=n)]
        chunk = rng.normal(0.0, 1.0, size=(n, 8)).astype(np.float32)

        r_s1 = (1.0 - is_fail).astype(np.float32)
        # S2 rescues 70% of failures and harms 15% of normal states if wrongly intervened
        r_s2 = np.where(is_fail > 0.5, (rng.random(n) < 0.70).astype(np.float32), (rng.random(n) > 0.15).astype(np.float32))
        t_s1 = (120.0 + 30.0 * is_fail + rng.normal(0.0, 8.0, size=n)).astype(np.float32)
        t_s2 = (t_s1 + 25.0 + 40.0 * (1.0 - is_fail) + rng.normal(0.0, 10.0, size=n)).astype(np.float32)
        return {
            "h_first": h_first,
            "h_mean": h_mean,
            "h_std_norm": h_std,
            "kin_19": kin,
            "trig_3": trig,
            "chunk_8": chunk,
            "r_s1": r_s1,
            "r_s2": r_s2,
            "t_s1": t_s1,
            "t_s2": t_s2,
            "sample_weight": np.ones(n, dtype=np.float64),
        }

    tr = _make_split(n_tr)
    te = _make_split(n_te)
    router = EndogenousStateForkingRouter.fit_from_dataset(tr, total_episodes=400, total_normal=350, use_hidden=True)

    dense_lambdas = [0.0, 0.0001, 0.0003, 0.0007, 0.001, 0.0015, 0.002, 0.003, 0.005]
    prev_tau = -1e9
    prev_eta = 1e9
    prev_sw: np.ndarray | None = None
    prev_cnt = n_te + 1
    prev_harm = n_te + 1

    for lam in dense_lambdas:
        tau, eta = router.params_for_lambda(lam)
        assert tau >= prev_tau - 1e-9, f"tau decreased at lambda={lam}: {tau} < {prev_tau}"
        assert eta <= prev_eta + 1e-9, f"eta increased at lambda={lam}: {eta} > {prev_eta}"
        prev_tau, prev_eta = tau, eta

        sw, _, _, _ = router.decide_batch(te, lam=lam)
        if prev_sw is not None:
            # Strict nested subset property: Switch(s; lam_hi) => Switch(s; lam_lo) for EVERY sample s!
            assert np.all(sw <= prev_sw), f"Non-monotone switch spike detected at lambda={lam}!"
        cnt = int(sw.sum())
        harm = int(np.sum(sw & (te["r_s1"] > 0.5) & (te["r_s2"] < 0.5)))
        assert cnt <= prev_cnt and harm <= prev_harm
        prev_sw, prev_cnt, prev_harm = sw, cnt, harm


def test_gpu_isolation_guard_blocks_peer_gpus_and_window_b_sweeps() -> None:
    gpus = [{"index": i, "uuid": f"GPU-{i}", "memory_used_mib": 0, "memory_total_mib": 81920, "utilization_gpu": 0} for i in range(8)]

    # Case 1: Window B running step2_1_plan_a_sweep on GPUs 0..3 + peer `cfy` on GPUs 4,6,7
    gpus_c1 = [dict(g) for g in gpus]
    for i in (0, 1, 2, 3, 4, 6, 7):
        gpus_c1[i]["memory_used_mib"] = 50000
    apps_c1 = [
        {"gpu_uuid": "GPU-0", "pid": 1001, "process_name": "VLLM::Worker", "used_memory_mib": 50000},
        {"gpu_uuid": "GPU-4", "pid": 2001, "process_name": "python", "used_memory_mib": 40000},
        {"gpu_uuid": "GPU-6", "pid": 2002, "process_name": "python", "used_memory_mib": 40000},
    ]
    ps_c1 = [
        {"user": "researcher", "pid": 1001, "cmd": "python step2_1_plan_a_sweep.py --gpus 0,1,2,3"},
        {"user": "peer_a", "pid": 2001, "cmd": "python train.py"},
        {"user": "peer_a", "pid": 2002, "cmd": "python train.py"},
    ]
    d1 = evaluate_gpu_isolation(gpus_c1, apps_c1, ps_c1, current_user="researcher")
    assert d1.can_use_gpu is False
    assert d1.status == "SUSPENDED_WINDOW_B_EVAL_ACTIVE"
    assert d1.cuda_visible_devices == ""
    assert d1.peer_occupied_gpus == {4: ["peer_a"], 6: ["peer_a"]}

    # Case 2: Sibling process in pure API rollout collection on GPUs 0,1; peer_b on GPUs 2,4; GPUs 3,5,6,7 idle
    gpus_c2 = [dict(g) for g in gpus]
    for i in (0, 1, 2, 4):
        gpus_c2[i]["memory_used_mib"] = 18000
    apps_c2 = [
        {"gpu_uuid": "GPU-0", "pid": 3001, "process_name": "python", "used_memory_mib": 18000},
        {"gpu_uuid": "GPU-1", "pid": 3002, "process_name": "python", "used_memory_mib": 18000},
        {"gpu_uuid": "GPU-2", "pid": 4001, "process_name": "python", "used_memory_mib": 18000},
        {"gpu_uuid": "GPU-4", "pid": 4002, "process_name": "python", "used_memory_mib": 18000},
    ]
    ps_c2 = [
        {"user": "researcher", "pid": 3001, "cmd": "python /opt/rua/daemon/vault_coordinator.py"},
        {"user": "researcher", "pid": 3002, "cmd": "python api_collector.py"},
        {"user": "peer_b", "pid": 4001, "cmd": "python exp.py"},
        {"user": "peer_b", "pid": 4002, "cmd": "python exp.py"},
    ]
    d2 = evaluate_gpu_isolation(gpus_c2, apps_c2, ps_c2, current_user="researcher", max_gpus=2, min_idle_gpus=2)
    assert d2.can_use_gpu is True
    assert d2.status == "CLEARED_LIMITED_GPU"
    assert d2.allocated_gpus == (3, 5)
    assert d2.cuda_visible_devices == "3,5"
    assert 2 not in d2.allocated_gpus and 4 not in d2.allocated_gpus

    # Case 3: Only 1 idle GPU available -> must stay suspended
    gpus_c3 = [dict(g, memory_used_mib=(0 if g["index"] == 5 else 20000)) for g in gpus]
    d3 = evaluate_gpu_isolation(gpus_c3, [], [], current_user="researcher", max_gpus=2, min_idle_gpus=2)
    assert d3.can_use_gpu is False
    assert d3.status == "SUSPENDED_INSUFFICIENT_IDLE_GPUS"
