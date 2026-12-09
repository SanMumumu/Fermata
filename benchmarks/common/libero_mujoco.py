"""Single-arm LIBERO-family (robosuite / MuJoCo, Franka Panda) base adapter.

Shared by :mod:`benchmarks.libero_pro` and :mod:`benchmarks.libero_plus`.  Subclasses only
choose how suites/tasks are enumerated (``benchmark_module`` / ``suite_names``) and may
override :meth:`make_env` for benchmark-specific perturbations.

* Embodiment: always the single-arm ``franka_libero`` config (7 public joint positions + one normalized
  gripper aperture). The monitor, executor and router features bind to it explicitly; nothing ever falls
  back to a bimanual embodiment or duplicates the single arm into left/right slots.
* The LIBERO package is imported lazily and dynamically from ``libero_module`` (``--libero-module`` /
  ``$FERMATA_LIBERO_MODULE``, legacy ``$RUA_LIBERO_MODULE``), so LIBERO-Pro and LIBERO-Plus checkouts can
  be isolated through ``PYTHONPATH`` + ``LIBERO_CONFIG_PATH`` (see :mod:`benchmarks.common.libero_protocol`).
* Snapshot / restore uses ``sim.get_state().flatten()`` -> ``set_state_from_flattened`` (bit-exact).
* Agent mode executes the harness tool vocabulary (``move``/``move_to``/``gripper``/``grasp_3d``/
  ``place_3d``/``nudge_3d``/``return_act``) with OSC_POSE delta control from public
  proprioception only.  Visual grounding (``ground``) is delegated to :attr:`grounder` if set.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Callable

import numpy as np

from benchmarks.common.adapter import PublicObservation, SimEnvAdapter
from fermata.core.compute_sandbox import run_safe_compute
from fermata.core.tools import canonicalize_legacy_tool_call
from fermata.embodiment import load_embodiment_config, load_shared_hyperparams
from fermata.paths import env as fermata_env

DEFAULT_LIBERO_MODULE = "libero.libero"
LIBERO_EMBODIMENT_ID = "franka_libero"
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


class LiberoMujocoAdapter(SimEnvAdapter):
    arms = ("arm",)
    chunk_steps = 8
    #: single-arm Franka embodiment shared by LIBERO, LIBERO-Pro and LIBERO-Plus
    embodiment_id = LIBERO_EMBODIMENT_ID
    #: python module exposing ``benchmark`` + ``envs`` + ``get_libero_path`` (LIBERO API); ``None`` means
    #: ``$FERMATA_LIBERO_MODULE`` (legacy ``$RUA_LIBERO_MODULE``) or ``libero.libero``
    libero_module: str | None = None
    #: OSC_POSE delta scale: one unit of action moves ~ this many metres per control step
    osc_pos_scale_m = 0.015
    camera_names = ("agentview_image", "robot0_eye_in_hand_image")

    def __init__(self, suites: list[str], resolution: int = 256, num_steps_wait: int = 10,
                 grounder: Callable[[PublicObservation, list[str]], dict[str, Any]] | None = None,
                 libero_module: str | None = None) -> None:
        self.embodiment = load_embodiment_config(self.embodiment_id)
        if len(self.embodiment.arms) != 1:
            raise ValueError(f"LIBERO adapters require a single-arm embodiment, got {self.embodiment.embodiment_id}")
        self.hyperparams = load_shared_hyperparams()
        self.libero_module = resolve_libero_module(libero_module or type(self).libero_module)
        self.lib = None
        self.bench = None
        self.suites = list(suites)
        self.resolution = resolution
        self.num_steps_wait = num_steps_wait
        self.grounder = grounder
        self._tasks: dict[str, tuple[str, int]] = {}
        self._suite_objs: dict[str, Any] = {}
        self.env = None
        self.obs = None
        self.t = 0
        self.task = None
        self.instruction = ""
        self.home_eef = None

    def execute_horizon(self) -> int:
        """Steps executed per policy query (default 8; ``$FERMATA_LIBERO_EXECUTE_HORIZON`` overrides)."""
        return int(os.environ.get("FERMATA_LIBERO_EXECUTE_HORIZON", self.chunk_steps))

    # ---------------- lazy LIBERO loading ----------------
    def _ensure_loaded(self) -> None:
        if self.bench is not None:
            return
        self.lib = importlib.import_module(self.libero_module)
        self.bench = importlib.import_module(self.libero_module + ".benchmark")
        for suite in self.suites:
            s = self.bench.get_benchmark_dict()[suite]()
            self._suite_objs[suite] = s
            for tid in range(s.n_tasks):
                self._tasks[f"{suite}/{tid}"] = (suite, tid)

    # ---------------- episode control ----------------
    def task_names(self) -> list[str]:
        self._ensure_loaded()
        return list(self._tasks)

    def num_init_states(self, task: str) -> int:
        self._ensure_loaded()
        suite, tid = self._tasks[task]
        return len(self._suite_objs[suite].get_task_init_states(tid))

    def max_steps(self, task: str) -> int:
        self._ensure_loaded()
        suite = self._tasks[task][0]
        for prefix, n in MAX_STEPS.items():
            if suite.startswith(prefix):
                return n
        return int(os.environ.get("FERMATA_LIBERO_MAX_STEPS", 400))

    def make_env(self, suite: str, tid: int, seed: int):
        self._ensure_loaded()
        envs_mod = importlib.import_module(self.libero_module + ".envs")
        OffScreenRenderEnv = getattr(envs_mod, "OffScreenRenderEnv")

        task = self._suite_objs[suite].get_task(tid)
        bddl = os.path.join(self.lib.get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.resolution, camera_widths=self.resolution)
        env.seed(seed)
        return env, task.language

    def reset(self, task: str, init_state: int, seed: int = 0) -> PublicObservation:
        self._ensure_loaded()
        suite, tid = self._tasks[task]
        self.episode_key = f"{task}/{int(init_state)}/{int(seed)}"
        if self.env is None or self.task != task:
            if self.env is not None:
                self.env.close()
            self.env, self.instruction = self.make_env(suite, tid, seed)
        self.task = task
        self.env.reset()
        states = self._suite_objs[suite].get_task_init_states(tid)
        self.obs = self.env.set_init_state(states[init_state])
        self.t = 0
        for _ in range(self.num_steps_wait):  # let objects settle, as in the official evaluation
            self.obs, _, _, _ = self.env.step([0, 0, 0, 0, 0, 0, -1])
        self.home_eef = np.asarray(self.obs["robot0_eef_pos"], dtype=float).copy()
        self._done = False
        return self.public_observation()

    def _public(self, raw: dict[str, Any]) -> tuple:
        q = np.asarray(raw["robot0_joint_pos"], dtype=np.float32)
        g = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
        aperture = float(np.clip((g[0] - g[1]) / 0.08, 0.0, 1.0))
        return np.r_[q, aperture].astype(np.float32), {"arm": np.asarray(raw["robot0_eef_pos"], dtype=float)}, {"arm": aperture}

    def public_observation(self, substeps: list | None = None) -> PublicObservation:
        images = {c: np.ascontiguousarray(self.obs[c][::-1, ::-1]) for c in self.camera_names if c in self.obs}
        qpos, ee, grip = self._public(self.obs)
        extra = {"eef_quat": np.asarray(self.obs["robot0_eef_quat"], dtype=float),
                 "episode_key": getattr(self, "episode_key", None)}
        if substeps:
            extra["substeps"] = substeps
        return PublicObservation(images=images, instruction=self.instruction, qpos=qpos, ee_xyz_m=ee,
                                 gripper=grip, step=self.t, extra=extra)

    def _step(self, action) -> None:
        self.obs, _, done, _ = self.env.step(np.asarray(action, dtype=float).tolist())
        self._done = self._done or bool(done)
        self.t += 1

    def step_action_chunk(self, chunk: np.ndarray) -> PublicObservation:
        """Execute a **policy-space** action chunk (StarVLA convention, see :func:`policy_chunk_to_env`)."""
        subs = []
        horizon = self.max_steps(self.task)
        for a in policy_chunk_to_env(chunk, execute_horizon=self.execute_horizon()):
            if self._done or self.t >= horizon:
                break
            self._step(a)
            subs.append(self._public(self.obs))
        return self.public_observation(subs)

    def success(self) -> bool:
        return bool(self._done or self.env.check_success())

    # ---------------- state forking ----------------
    def snapshot(self) -> Any:
        return {"sim": self.env.sim.get_state().flatten().copy(), "t": self.t, "obs": dict(self.obs),
                "done": self._done, "home": self.home_eef.copy()}

    def restore(self, state: Any) -> PublicObservation:
        self.env.sim.set_state_from_flattened(state["sim"])
        self.env.sim.forward()
        self.t, self._done, self.home_eef = state["t"], state["done"], state["home"].copy()
        try:
            self.obs = self.env.env._get_observations(force_update=True)
        except Exception:
            self.obs = dict(state["obs"])
        return self.public_observation()

    # ---------------- agent mode ----------------
    def _move_to(self, target_m: np.ndarray, grip: float, budget: int, tol_m: float = 0.004) -> int:
        used = 0
        while used < budget and not self._done:
            err = np.asarray(target_m, dtype=float) - np.asarray(self.obs["robot0_eef_pos"], dtype=float)
            if np.linalg.norm(err) < tol_m:
                break
            step = np.clip(err / self.osc_pos_scale_m, -1.0, 1.0)
            self._step([*step, 0.0, 0.0, 0.0, grip])
            used += 1
        return used

    def _gripper(self, close: bool, budget: int, steps: int = 12) -> int:
        n = min(steps, budget)
        for _ in range(n):
            self._step([0, 0, 0, 0, 0, 0, 1.0 if close else -1.0])
        return n

    def _grip_cmd(self) -> float:
        return 1.0 if self._public(self.obs)[2]["arm"] < 0.5 else -1.0

    def execute_agent_decision(self, decision: dict[str, Any], budget_steps: int) -> dict[str, Any]:
        """Execute canonical 8-tool `fermata` decisions (with lossless legacy canonicalization)."""
        emb = self.embodiment
        used, receipts, ret = 0, [], False
        handoff_mode = "canonical_home"
        canon_calls: list[dict[str, Any]] = []
        for raw_call in decision.get("calls", [])[:3]:
            try:
                canon_calls.extend(canonicalize_legacy_tool_call(raw_call, emb))
            except ValueError:
                canon_calls.append(raw_call)

        for call in canon_calls[:3]:
            tool, left = call.get("tool"), budget_steps - used
            if left <= 0 or self._done:
                break
            eef = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
            ap = float(self._public(self.obs)[2]["arm"])
            holding = emb.gripper.is_holding(ap)
            n, status = 0, "ok"
            try:
                if tool == "compute":
                    res = run_safe_compute(str(call.get("code") or ""))
                    receipts.append({"tool": "compute", **res})
                    continue
                elif tool == "ground":
                    if self.grounder is not None:
                        receipts.append({"tool": "ground", **self.grounder(self.public_observation(), call.get("queries") or [])})
                    else:
                        receipts.append({"tool": "ground", "status": "no_grounder"})
                    continue
                elif tool == "inspect_wrist":
                    if holding:
                        status = "rejected_occupied_arm"
                    else:
                        wspec = emb.wrist_camera_for_arm("single")
                        tgt = np.asarray(call.get("target_xyz_mm") or (eef * 1000.0), float) / 1000.0
                        h_m = float(call.get("hover_dist_mm") or wspec.default_hover_dist_mm) / 1000.0
                        b_m = float(wspec.stereo_baseline_mm) / 1000.0
                        n += self._move_to(tgt + np.array([-b_m, 0.0, h_m]), self._grip_cmd(), left // 2)
                        n += self._move_to(tgt + np.array([+b_m, 0.0, h_m]), self._grip_cmd(), left - n)
                elif tool == "move_pose":
                    mode = str(call.get("mode") or "free").lower()
                    if mode == "contact" and holding:
                        status = "rejected_occupied_arm"
                    else:
                        if call.get("xyz_mm") is not None:
                            tgt = np.asarray(call["xyz_mm"], float) / 1000.0
                        else:
                            tgt = eef + np.asarray(call["delta_mm"], float) / 1000.0
                        if mode == "contact" and call.get("press_depth_mm"):
                            tgt = tgt - np.array([0.0, 0.0, float(call["press_depth_mm"]) / 1000.0])
                        n = self._move_to(tgt, self._grip_cmd(), left)
                        if mode == "contact" and call.get("delta_mm") is not None and call.get("xyz_mm") is not None:
                            n += self._move_to(tgt + np.asarray(call["delta_mm"], float) / 1000.0, self._grip_cmd(), left - n)
                elif tool == "set_gripper":
                    st = str(call.get("state") or "open").lower()
                    if st == "open" and holding:
                        status = "rejected_occupied_arm"
                    else:
                        n = self._gripper(st == "close", left)
                elif tool == "grasp_3d":
                    if holding:
                        status = "rejected_occupied_arm"
                    else:
                        xyz = np.asarray(call["xyz_mm"], float) / 1000.0
                        lift = float(call.get("lift_mm") or 70.0) / 1000.0
                        n += self._gripper(False, left)
                        n += self._move_to(xyz + [0, 0, 0.08], -1.0, left - n)
                        n += self._move_to(xyz, -1.0, left - n)
                        n += self._gripper(True, left - n)
                        n += self._move_to(xyz + [0, 0, lift], 1.0, left - n)
                        status = "grasped" if emb.gripper.is_holding(self._public(self.obs)[2]["arm"]) else "empty_grasp"
                elif tool == "place_3d":
                    xyz = np.asarray(call.get("dest_xyz_mm") or call["xyz_mm"], float) / 1000.0
                    clr = float(call.get("clearance_mm") or 80.0) / 1000.0
                    n += self._move_to(xyz + [0, 0, clr], 1.0, left)
                    n += self._move_to(xyz, 1.0, left - n)
                    if call.get("release", True):
                        n += self._gripper(False, left - n)
                        n += self._move_to(xyz + [0, 0, clr], -1.0, left - n)
                elif tool == "handoff":
                    req_mode = str(call.get("mode") or "in_place_burst").lower()
                    if req_mode != "direct_keep" and emb.gripper.needs_idle_auto_open(ap):
                        n += self._gripper(False, left)
                    rem_ep = max(0, self.max_steps(self.task) - self.t) if self.task else left
                    if req_mode == "canonical_home" and rem_ep < int(emb.short_budget_skip_home_steps):
                        handoff_mode = "in_place_burst"
                    else:
                        handoff_mode = req_mode
                    ret = True
                else:
                    status = "unsupported_tool"
            except (KeyError, TypeError, ValueError) as exc:
                status = f"invalid_call: {exc}"
            used += n
            receipts.append({"tool": tool, "status": status, "controls": n,
                             "eef_mm": (np.asarray(self.obs["robot0_eef_pos"]) * 1000).round(1).tolist()})
            if ret:
                break
        return {"controls": used, "return_act": ret, "handoff_mode": handoff_mode, "receipts": receipts}

    def canonical_reset(self, mode: str = "table_repaired") -> dict[str, Any]:
        """Lift, then return the end effector to its post-settle home; gripper open unless holding."""
        holding = mode == "in_hand_lifted"
        grip = 1.0 if holding else -1.0
        eef = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
        n = self._move_to(np.r_[eef[:2], max(eef[2], self.home_eef[2]) + 0.05], grip, 60)
        n += self._move_to(self.home_eef + [0, 0, 0.05 if holding else 0.0], grip, 120)
        if not holding:
            n += self._gripper(False, 12)
        return {"mode": mode, "controls": n}

    def close(self) -> None:
        if self.env is not None:
            self.env.close()


def resolve_libero_module(explicit: str | None = None) -> str:
    """``explicit`` > ``$FERMATA_LIBERO_MODULE`` > legacy ``$RUA_LIBERO_MODULE`` > ``libero.libero``."""
    return str(explicit or fermata_env("LIBERO_MODULE", DEFAULT_LIBERO_MODULE) or DEFAULT_LIBERO_MODULE)


def policy_chunk_to_env(chunk: np.ndarray, *, execute_horizon: int | None = None) -> np.ndarray:
    """Map a StarVLA LIBERO action chunk to LIBERO env actions (same as the official StarVLA client).

    Policy space: ``[dx, dy, dz, droll, dpitch, dyaw, open_gripper]`` already un-normalized, with
    ``open_gripper`` in ``[0, 1]`` (1 = open). LIBERO expects the gripper as ``-1`` (open) / ``+1`` (close),
    hence ``g_env = 1 - 2 * (open_gripper > 0.5)``. Only the first ``execute_horizon`` steps are kept.
    """
    arr = np.array(chunk, dtype=np.float64, copy=True)
    if arr.ndim == 1:
        arr = arr[None]
    if arr.shape[-1] != 7:
        raise ValueError(f"LIBERO expects 7-D actions (6 deltas + gripper), got shape {arr.shape}")
    if execute_horizon is not None and execute_horizon > 0:
        arr = arr[: int(execute_horizon)]
    arr[:, 6] = 1.0 - 2.0 * (arr[:, 6] > 0.5)
    return arr
