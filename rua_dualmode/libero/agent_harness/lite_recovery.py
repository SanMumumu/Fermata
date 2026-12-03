"""One bounded public tool call per shared-model recovery turn."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect as signatures
import json
import math
from pathlib import Path
import time

import numpy as np

from rua_dualmode.libero.agent_harness.libero_plus import PublicCapabilities

LITE_INSTRUCTIONS = """Use one short Python call per turn with literal arguments. Wait for its public receipt.
inspect(target, goal=None) localizes a named object (or 'robot') in calibrated RGB-D. Read value.robot, value.target and optional value.goal. position_m is a measured surface point. center_m is an optional fitted center.
correct('delta', target=None, parameters={'xyz':[dx,dy,dz]}, max_steps=32) moves the end effector by a relative translation in robot-base meters.
correct('pose', target=None, parameters={'xyz':[x,y,z], 'quaternion':[w,x,y,z]}, max_steps=32) sets an absolute nearby pose. Omit quaternion to keep orientation.
correct('gripper', target=None, parameters={'command':'open'}, max_steps=16) operates the jaws. Use 'open' or 'close' for normal jaw motion. Use 'release' for a bounded partial opening to unload measured wrist force.
A named correction target requires a valid inspection at the current tick. Single translations are at most 0.12 m. max_steps is an integer 1–128 and is limited by the remaining physical budget.
verify(target=None, expected_effect=None) measures the latest correction. Unknown cross-frame correspondence gives target_delta_m=null. Aperture, force and tool execution alone do not establish object motion.
return_act(reason='') ends this local correction and returns to native OFT. Return immediately if no correction is indicated."""

CAPABILITIES = frozenset({
    "observe", "point", "get_robot_state", "gripper_state", "measure_object_geometry",
    "compare_object_observations", "check_motion", "move_to", "release",
})
OPERATIONS = {"inspect", "correct", "verify", "return_act"}
POSITION_STEP_M = 0.12
CAMERA = "agentview"


def _string(text, field, *, optional=False, empty=False):
    if optional and text is None:
        return
    if not isinstance(text, str) or len(text) > 160 or (not empty and not text.strip()):
        raise ValueError(f"{field} requires a short plain string")


def _vector(value, size, field):
    if (not isinstance(value, list) or len(value) != size
            or not all(type(x) in (float, int) and abs(x) < 100 and math.isfinite(x) for x in value)):
        raise ValueError(f"{field} requires {size} finite numbers")
    return np.asarray(value, dtype=float)


def literal_call(program):
    """Bind a single literal call without evaluating model code."""
    if not isinstance(program, str) or not 0 < len(program) <= 1200:
        raise ValueError("Send one short call")
    try:
        tree = ast.parse(program.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        raise ValueError("Send one call with literal arguments") from None
    call = tree.body
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.func.id not in OPERATIONS or sum(1 for _ in ast.walk(tree)) > 80):
        raise ValueError("Use inspect, correct, verify or return_act")
    name = call.func.id
    names = [kw.arg for kw in call.keywords]
    if None in names or len(set(names)) != len(names):
        raise ValueError("Use each named argument once")
    try:
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        bound = signatures.signature(getattr(LiteRecovery, "_" + name)).bind(None, *args, **kwargs)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        raise ValueError(f"Check the {name} signature and use only literals") from None
    bound.apply_defaults()
    params = dict(bound.arguments)
    params.pop("self")
    return name, params, call


def parse_call(program):
    """Parse and fully validate a literal single call, with no Python evaluation."""
    name, params, _ = literal_call(program)
    if "target" in params:
        _string(params["target"], "target", optional=name != "inspect")
    if name == "inspect":
        _string(params["goal"], "goal", optional=True)
    if name == "return_act":
        _string(params["reason"], "reason", empty=True)
    if name == "verify":
        _string(params["expected_effect"], "expected_effect", optional=True)
    if name == "correct":
        op, p, steps = params["operation"], params["parameters"], params["max_steps"]
        if not isinstance(op, str) or op not in {"delta", "pose", "gripper"} or not isinstance(p, dict):
            raise ValueError("Use delta/pose with xyz or gripper with command")
        if steps is not None and (type(steps) is not int or not 1 <= steps <= 128):
            raise ValueError("max_steps must be an integer from 1 to 128")
        if op == "gripper":
            if set(p) != {"command"} or p["command"] not in ("open", "close", "release"):
                raise ValueError("gripper parameters require open, close or release")
        else:
            if set(p) != {"xyz"} and not (op == "pose" and set(p) == {"xyz", "quaternion"}):
                raise ValueError("Use xyz; only pose accepts quaternion")
            xyz = _vector(p["xyz"], 3, "xyz")
            if op == "delta" and np.linalg.norm(xyz) > POSITION_STEP_M + 1e-8:
                raise ValueError("delta exceeds 0.12 m")
            if "quaternion" in p and abs(np.linalg.norm(_vector(p["quaternion"], 4, "quaternion")) - 1) > .005:
                raise ValueError("Use a unit wxyz quaternion")
    return name, params


@dataclass
class Measurement:
    tick: int
    public: dict
    detection: str | None = None


def _dump_line(path, fields):
    with path.open("a", encoding="utf8") as out:
        out.write(json.dumps(fields, ensure_ascii=False, allow_nan=False) + "\n")


def _finite_xyz(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False
    return all(type(x) in (float, int) and math.isfinite(x) for x in value)


class LiteRecovery:
    """Trusted host session. Only validated literal operations reach the host."""

    capabilities = CAPABILITIES
    parse_program = staticmethod(parse_call)

    def __init__(self, world, directory, permit, scope="fork", *, control_steps=64,
                 program_calls=8, suffix_steps=8):
        if (type(control_steps) is not int or not 1 <= control_steps <= 128
                or type(program_calls) is not int or not 1 <= program_calls <= 64
                or type(suffix_steps) is not int or suffix_steps < 1):
            raise ValueError("Expected positive bounded recovery and OFT suffix budgets")
        self.world = world
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.backend = PublicCapabilities(world, self.directory, permit, scope, capabilities=self.capabilities)
        self.calls_left = program_calls
        self.end_tick = max(self.tick, min(self.tick + control_steps, world.tick_limit - suffix_steps))
        self.completed = False
        self.closed = False
        self.current = {}
        self.active_target = None
        self.last_correction = None
        self.last_static = None
        self.static_repeats = 0
        self.receipts = []

    @property
    def tick(self):
        return len(self.world.history)

    @property
    def remaining_steps(self):
        return max(0, self.end_tick - self.tick)

    @property
    def tool_time_s(self):
        return self.backend.tool_time_s

    @property
    def perception_s(self):
        return self.backend.perception_s

    def _tool(self, name, args=None):
        if name not in self.capabilities:
            raise ValueError("Unsupported Lite capability")
        args = args or {}
        start, tick = time.monotonic(), self.tick
        try:
            r = self.backend._dispatch(name, args, allow_terminal_read=name not in {"move_to", "release"})
        except Exception as exc:
            _dump_line(self.directory / "tool_calls.jsonl", {
                "name": name, "arguments": args, "before_tick": tick, "after_tick": self.tick,
                "wall_s": time.monotonic() - start, "start_mono_s": start, "end_mono_s": time.monotonic(),
                **getattr(self.world,"control_source",{}), "error": repr(exc), "success": False,
            })
            raise
        _dump_line(self.directory / "tool_calls.jsonl", {
            "name": name, "arguments": args, "before_tick": tick, "after_tick": self.tick,
            "wall_s": time.monotonic() - start, "start_mono_s": start, "end_mono_s": time.monotonic(),
            **getattr(self.world,"control_source",{}), **r,
        })
        return r

    def _robot(self):
        result = self._tool("get_robot_state")
        r = result.get("value") or {}
        if not result.get("success") or not _finite_xyz(r.get("end_effector_position_m")):
            raise RuntimeError("Measured EEF state unavailable")
        jaws_receipt = self._tool("gripper_state")
        jaws = jaws_receipt.get("value") or {}
        return {
            "eef_position_m": r["end_effector_position_m"],
            "eef_quaternion_wxyz": r["end_effector_quaternion_wxyz"],
            "gripper_open_fraction": r["gripper_open_fraction"],
            "commanded_open_fraction": jaws.get("commanded_open_fraction"),
            "wrist_force_n": jaws.get("wrist_force_norm_n"),
        }

    def _locate(self, name, observation, camera=CAMERA):
        public = {"name": name, "valid": False, "position_m": None, "camera": camera,
                  "quality_flags": [], "center_m": None, "center_uncertainty_m": None,
                  "occlusion": "unknown", "coordinate_frame": "robot_base"}
        handle = observation.get("observation_handle")
        if not handle:
            public["quality_flags"] = ["missing_observation"]
            return Measurement(self.tick, public)
        r = self._tool("point", {"prompt": name, "observation_handle": handle, "camera_name": camera})
        value = r.get("value") or {}
        flags = list(value.get("quality_flags") or [])
        pos = value.get("position_m")
        detection = value.get("detection_id")
        if not r.get("success") or not _finite_xyz(pos):
            flags.append(value.get("reason") or r.get("failure_category") or "invalid_depth")
            public.update(quality_flags=flags, occlusion="possible")
            return Measurement(self.tick, public)
        public.update(position_m=pos, valid=True, quality_flags=flags, camera=value.get("camera_name", camera),
                      pixel_xy=value.get("pixel_xy"), mask_score=value.get("segmentation_score"),
                      depth_continuity=value.get("depth_continuity"), surface_centroid_m=value.get("point_centroid_m"),
                      surface_bounds_min_m=value.get("point_bounds_min_m"),
                      surface_bounds_max_m=value.get("point_bounds_max_m"),
                      grounding_status=value.get("grounding_status"), identity="visual_hypothesis")
        if detection and value.get("detection_selected"):
            geometry = self._tool("measure_object_geometry", {"target_detection_id": detection})
            fitted = (geometry.get("value") or {}).get("object") or {}
            if geometry.get("success") and _finite_xyz(fitted.get("center_m")):
                public.update(center_m=fitted["center_m"], center_uncertainty_m=fitted.get("center_uncertainty_m"),
                              top_z_m=fitted.get("top_z_m"), bottom_z_m=fitted.get("bottom_z_m"),
                              geometry_quality=fitted.get("quality"), fit_quality_flags=fitted.get("quality_reasons"))
            else:
                public["quality_flags"] = [*flags, "center_unavailable"]
        else:
            public["quality_flags"] = [*flags, "unsegmented_point"]
        return Measurement(self.tick, public, detection)

    def _inspect(self, target, goal=None):
        frame = self._tool("observe")
        robot = self._robot()
        value = frame.get("value") or {}
        for name in dict.fromkeys(n for n in (target, goal) if n is not None):
            if name.casefold() == "robot":
                item = Measurement(self.tick, {"name": name, "valid": True,
                    "position_m": robot["eef_position_m"], "camera": None, "quality_flags": [],
                    "coordinate_frame": "robot_base", "position_source": "proprioception"})
            else:
                item = self._locate(name, value)
            self.current[name] = item
        self.active_target = target
        t = self.current[target].public
        g = self.current[goal].public if goal is not None else None
        ok = bool(frame.get("success") and t["valid"] and (g is None or g["valid"]))
        return ok, {"robot": robot, "target": t, "goal": g, "sample_tick": self.tick}, (
            None if ok else "Localization unavailable. Revise the target description or return_act.")

    def _assess_path(self, goal, quat, selected):
        # The requested path is held fixed across these strictly read-only checks.
        args = {"position": goal.tolist(), "quaternion": quat}
        if selected is not None and selected.detection:
            args["target_detection_id"] = selected.detection
        proof = self._tool("check_motion", args)
        if ("target_detection_id" in args and not proof.get("success")
                and "selected_public_geometry_unavailable: insufficient" in str(proof.get("message"))):
            # No reliable mask to grant target-specific contact. Treat it as an obstacle.
            args = {k: v for k, v in args.items() if k != "target_detection_id"}
            proof = self._tool("check_motion", args)
        value = proof.get("value") or {}
        hit = (value.get("assessment") or {}).get("collision") or {}
        if (value.get("assessment_message") == "observed_start_collision"
                and hit.get("observed_collisions") and not hit.get("self_collisions")):
            # The pinned separation checker rejects hardware penetration, new collisions,
            # increased existing overlap and re-entry. It neither chooses nor retries a motion.
            proof = self._tool("check_motion", {**args, "separate_from_contact": True})
            value = proof.get("value") or {}
        if proof.get("success") and value.get("geometry_check_passed"):
            return None
        detail = value.get("assessment_message") or proof.get("message") or "unassessed"
        collision = (value.get("assessment") or {}).get("collision") or {}
        separation = (collision.get("separation") or {}).get("status")
        return str(detail)[:120] + (" (" + str(separation)[:48] + ")" if separation else "")

    def _correct(self, operation, target=None, parameters=None, max_steps=None):
        before = self._robot()
        attempt = {"before": before, "target": None, "tick": self.tick, "ok": False, "steps": 0}
        self.last_correction = attempt
        if target is not None:
            selected = self.current.get(target)
            if selected is None or selected.tick != self.tick or not selected.public["valid"]:
                return False, {"robot": before}, "Inspect the named target at the current tick"
        else:
            selected = self.current.get(self.active_target)
            if selected is not None and selected.tick != self.tick:
                selected = None
        attempt["target"] = selected
        allowance = min(self.remaining_steps, max_steps or (16 if operation == "gripper" else 32))
        if allowance == 0:
            return False, {"robot": before}, "Physical budget exhausted. Verify or return_act."
        motion = "move_to"
        if operation == "gripper":
            if parameters["command"] == "release":
                motion = "release"
                # This public primitive keeps the pose fixed and measures unloading.
                arguments = {"max_duration_s": min(.5, allowance / 20), "max_open_fraction_increase": .25}
            else:
                arguments = {"gripper": parameters["command"]}
        else:
            start = np.asarray(before["eef_position_m"])
            xyz = np.asarray(parameters["xyz"], dtype=float)
            goal = start + xyz if operation == "delta" else xyz
            if np.linalg.norm(goal - start) > POSITION_STEP_M + 1e-8 or np.linalg.norm(goal) > 1.05:
                return False, {"robot": before}, "Pose exceeds the local displacement or robot workspace"
            quat = parameters.get("quaternion", before["eef_quaternion_wxyz"])
            refusal = self._assess_path(goal, quat, selected)
            if refusal:
                return False, {"robot": before, "motion_check": refusal}, "Motion check: " + refusal
            arguments = {"position": goal.tolist(), "quaternion": quat, "max_speed_m_s": .08,
                         "max_angular_speed_rad_s": .8, "max_duration_s": max(.1, allowance / 20),
                         "contact_mode": "guarded"}
        before_tick, original_limit = self.tick, self.world.tick_limit
        self.world.tick_limit = min(original_limit, self.tick + allowance)
        try:
            result = self._tool(motion, arguments)
        finally:
            self.world.tick_limit = original_limit
        fields = result.get("value") or {}
        ok = bool(result.get("success"))
        attempt.update(ok=ok, steps=self.tick - before_tick)
        after = self._robot()
        reason = fields.get("stopped_reason") or result.get("message") or ""
        public = {"robot": after, "eef_delta_m": (np.asarray(after["eef_position_m"])
                  - before["eef_position_m"]).tolist(), "operation": operation,
                  "stop": str(reason)[:160], "reached": fields.get("endpoint_reached"),
                  "target_motion": "unverified", "controller_call": motion}
        return ok, public, None if ok else (str(reason)[:160] or "Check the measured motion and verify")

    def _verify(self, target=None, expected_effect=None):
        entry = self.last_correction
        now = self._robot()
        if entry is None:
            return False, {"robot": now}, "No executed motion request to verify"
        before, ref = entry["before"], entry["target"]
        value = {"robot": now, "expected_effect": expected_effect,
                 "operation_ok": entry["ok"], "operation_steps": entry["steps"],
                 "eef_delta_m": (np.asarray(now["eef_position_m"]) - before["eef_position_m"]).tolist(),
                 "gripper_open_delta": now["gripper_open_fraction"] - before["gripper_open_fraction"],
                 "wrist_force_n": now["wrist_force_n"], "target_delta_m": None, "correspondence": "unknown",
                 "object_motion_resolution_m": None, "effect": "unknown"}
        if target is not None and (ref is None or ref.public["name"] != target):
            return False, value, "No pre-action measurement of this target"
        if ref is not None and ref.detection and entry["steps"] > 0:
            frame = self._tool("observe").get("value") or {}
            new = self._locate(ref.public["name"], frame, ref.public["camera"])
            self.current[ref.public["name"]] = new
            value["target"] = new.public
            if new.detection:
                compare = self._tool("compare_object_observations", {
                    "before_detection_id": ref.detection, "after_detection_id": new.detection})
                detail = compare.get("value") or {}
                delta = detail.get("measured_object_displacement_m")
                tracking = detail.get("tracking") or {}
                if (compare.get("success") and _finite_xyz(delta) and tracking.get("status") == "supported"
                        and tracking.get("association_status") == "supported"):
                    value.update(target_delta_m=delta, correspondence="supported",
                                 object_motion_resolution_m=detail.get("object_motion_resolution_m"),
                                 effect=detail.get("effect"))
                else:
                    value["tracking_status"] = tracking.get("status", "unavailable")
        return True, value, None

    def _return_act(self, reason=""):
        self.completed = True
        return True, {"reason": reason, "handoff_tick": self.tick}, None

    def step(self, program, *, representation_error=None):
        tick, start = self.tick, time.monotonic()
        name, ok, value, error = None, False, {}, None
        if self.closed or self.completed:
            error = "Option has ended"
        else:
            self.calls_left -= 1
            try:
                if representation_error is not None:
                    raise ValueError(representation_error)
                name, args = self.parse_program(program)
            except ValueError as exc:
                error = str(exc)
            else:
                key = (tick, name, json.dumps(args, sort_keys=True))
                if key == self.last_static and self.static_repeats >= 2:
                    self.completed = True
                    error = "Repeated unchanged call. Returning to ACT."
                else:
                    ok, value, error = getattr(self, "_" + name)(**args)
                    self.static_repeats = self.static_repeats + 1 if key == self.last_static else 1
                    self.last_static = key if self.tick == tick else None
            self.completed |= self.calls_left == 0
        receipt = {"call": name, "ok": ok, "executed": self.tick > tick, "steps": self.tick - tick,
                   "remaining_steps": self.remaining_steps, "remaining_calls": self.calls_left,
                   "finished": self.completed or self.closed, "value": value, "error": error}
        self.receipts.append(receipt)
        _dump_line(self.directory / "lite_calls.jsonl", {
            "program": program, "before_tick": tick, "after_tick": self.tick,
            "wall_s": time.monotonic() - start, "start_mono_s": start, "end_mono_s": time.monotonic(),
            **getattr(self.world,"control_source",{}), **receipt,
        })
        return receipt

    def execute(self, program, deadline):
        real_deadline = self.world.deadline
        self.world.deadline = min(real_deadline, deadline)
        try:
            r = self.step(program)
        finally:
            self.world.deadline = real_deadline
        return json.dumps(r, ensure_ascii=False, allow_nan=False), r["finished"]

    def close(self):
        if not self.closed:
            self.backend.close()
            self.closed = True
