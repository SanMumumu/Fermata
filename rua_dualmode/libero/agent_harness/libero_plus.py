"""Attach the pinned CaPtain public tool stack to an already-running Plus world."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from queue import Empty, Queue
import sys
import time
import uuid

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, HARNESS, ROOT, agent_wire, harness_variant, require_permit, revision


def public_images(observation, tick):
    """Validate the calibrated sensor receipt before issuing image paths to Python."""
    if observation.step != tick or {c.camera for c in observation.images} != {
        "agentview",
        "robot0_eye_in_hand",
    }:
        raise ValueError("Stale or incomplete public camera observation")
    images = []
    for c in observation.images:
        calibration = c.measurement_metadata
        K = np.asarray(calibration["intrinsics_3x3"]).reshape(3, 3)
        T = np.asarray(calibration["camera_to_robot_base_4x4"]).reshape(4, 4)
        if (
            not c.depth_path
            or calibration["depth_units"] != "meter"
            or calibration["pixel_origin"] != "top_left"
            or not np.isclose(calibration["sample_time_s"], tick / 20)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))
        ):
            raise ValueError("Invalid current public RGB-D calibration")
        images.append(
            {"camera": c.camera, "path": "images/" + Path(c.rgb_path).name, "calibration": calibration}
        )
    return images


class PublicCapabilities:
    """Owner-thread access to the pinned calibrated sensors and guarded controller."""

    def __init__(self, world, directory, permit, scope, *, capabilities):
        require_permit(permit, scope)
        if scope not in {"fork", "evaluate"} or revision(HARNESS) != CFG["harness_revision"]:
            raise ValueError("Incorrect Harness contract")
        if str(HARNESS / "src") not in sys.path:
            sys.path.insert(0, str(HARNESS / "src"))
        from captain_harness.adapters.capx import CapXHttpToolServices, CapXServiceEndpoints, ToolApiLevel
        from captain_harness.adapters.capx.artifacts import EpisodeArtifactRegistry
        from captain_harness.adapters.capx.backend import ToolCapabilityBackend
        from captain_harness.adapters.capx.direct_programming import DirectProgramming, direct_manifest
        from captain_harness.adapters.capx.manifest import build_capx_tool_manifest
        from captain_harness.adapters.capx.protocol import load_public_completion_protocol
        from captain_harness.adapters.capx.runtime_manifest import runtime_manifest
        from captain_harness.adapters.libero.calibration import load_calibration_profile
        from captain_harness.adapters.libero.recorded_backend import ClosingMonitoredPossessionActionBackend
        from captain_harness.ports.broker import ValidatedCapabilityBroker
        from captain_harness.server.env_server import _json_safe
        from robosuite.utils.camera_utils import get_real_depth_map

        self.world = world
        self.directory = directory
        self.completed = False
        self.finish_at_goal = False
        self.history = []
        self.counts = {"motion": 0, "tool": 0}
        self.queue = Queue()
        self.observation_ticks = {}
        self.public_images = set()
        self.feedback_images = []
        self.tool_time_s = 0.0
        self.perception_s = 0.0
        self.images = directory / "workspace/images"
        env = world.bench._env
        calibration = load_calibration_profile(HARNESS / "configs/calibration/libero_franka_v3.json")
        self.robot = ClosingMonitoredPossessionActionBackend(
            env,
            initial_observation=world.obs,
            observation_dir=self.images,
            horizon=world.tick_limit,
            controller="OSC_POSE",
            control_frequency=20,
            image_size=(256, 256),
            guarded_cartesian_motion=True,
            calibration_profile=calibration,
            depth_converter=lambda depth: get_real_depth_map(env.sim, depth),
        )
        self.robot._sim_steps = len(world.history)
        last_gripper = world.history[-1][-1] if world.history else -1.0
        self.robot._gripper_command_fraction = float((1.0 - last_gripper) / 2.0)
        self.robot._motion_guard = lambda: (
            not world.done and len(world.history) < world.tick_limit and time.monotonic() < world.deadline
        )
        self.artifacts = EpisodeArtifactRegistry(
            uuid.uuid4().hex, ttl_s=None, storage_root=directory / "handles"
        )
        services = CapXHttpToolServices(CapXServiceEndpoints(**CFG["perception"]), attempts=1, timeout_s=45.0)
        protocol = load_public_completion_protocol(
            HARNESS / "configs/protocols/v12_public_completion_v1.json"
        )
        self.tools = ToolCapabilityBackend(
            robot=self.robot,
            services=services,
            registry=self.artifacts,
            tcp_offset_local_m=calibration.tcp_offset_local_m,
            gripper_profile=calibration.gripper,
            default_approach_frame="world",
            dehardcoded=True,
            v15_protocol=True,
            motion_tools=True,
            completion_protocol=protocol,
            graspnet_to_eef_transform=calibration.graspnet_to_eef_transform,
        )
        manifest = build_capx_tool_manifest(
            ToolApiLevel("S3"),
            joint_count=len(world.obs["robot0_joint_pos"]),
            service_aligned=True,
            dehardcoded=True,
            v15_protocol=True,
            completion_evidence=protocol.evidence_only,
            completion_confidence=protocol.confidence_repair,
        )
        manifest = direct_manifest(runtime_manifest(manifest, controller="OSC_POSE", motion_tools=True))
        self.manifest = replace(
            manifest, capabilities=tuple(s for s in manifest.capabilities if s.name in capabilities)
        )
        self.broker = ValidatedCapabilityBroker(self.manifest, DirectProgramming(self.tools).invoke)
        self.payload = {
            "manifest": _json_safe(self.manifest),
            "python_interface": self.manifest.render_python_interface(),
        }
    def _dispatch(self, name, args, *, allow_terminal_read=False):
        if self.completed or time.monotonic() >= self.world.deadline:
            raise ValueError("Option ended")
        if name == "finish":
            self.completed = True
            self.finish_at_goal = bool(self.world.done)
            return {"finished": True}
        if self.world.done and not allow_terminal_read:
            raise ValueError("Option ended")
        kind = "motion" if name in {"move_to", "release", "hold", "recover"} else "tool"
        if self.counts[kind] >= {"motion": 150, "tool": 600}[kind]:
            self.completed = True
            raise ValueError("Tool budget exhausted")
        self.counts[kind] += 1
        tick = len(self.world.history)
        if name in {"point", "segment", "track_target", "mark_point"}:
            if self.observation_ticks.get(args.get("observation_handle")) != tick:
                return {
                    "success": False,
                    "executed": False,
                    "message": "Observe again for a current RGB-D handle",
                }
        from captain_harness.ports.deadline import deadline_scope
        from captain_harness.server.env_server import _json_safe

        start = time.monotonic()
        with deadline_scope("episode", expires_s=self.world.deadline):
            result = self.broker.invoke(name, args)
        if len(self.world.history) > tick and kind == "motion":
            self.tools._last_configuration_motion_time_s = self.robot.time_s
        elapsed = time.monotonic() - start
        self.tool_time_s += elapsed
        if name in {"point", "segment"}:
            self.perception_s += elapsed
        payload = {
            k: v
            for k, v in _json_safe(result).items()
            if k in {"success", "executed", "value", "failure_category", "message"}
        }
        if name == "observe" and payload["success"]:
            value = payload["value"]
            self.observation_ticks[value["observation_handle"]] = len(self.world.history)
            stored = self.tools._public_observation_history[value["observation_handle"]]
            self.public_images.update(Path(c.rgb_path).resolve() for c in stored.images)
            value["images"] = public_images(stored, len(self.world.history))
        if agent_wire() == "captain-measured-cells-v2":
            from captain_harness.server.env_server import call_receipt
            payload["receipt"] = call_receipt(name, payload, kind == "motion")
        self.history.append(
            {"name": name, "arguments": args, "success": result.success, "elapsed_s": elapsed}
        )
        return payload

    def close(self):
        self.artifacts.close()


class LiveHarness(PublicCapabilities):
    def __init__(self, world, directory, permit, scope):
        from rua_dualmode.libero.agent_harness.plus_variants import public_catalog, ASSIST_STARTUP

        variant = harness_variant()
        catalog = {line.split("(")[0] for line in public_catalog(variant)}
        super().__init__(world, directory, permit, scope, capabilities=catalog)
        from rua_dualmode.libero.evaluation.reference_driver import persistent_session

        info = {
            "url": "unix:/broker/capabilities",
            "task": world.spec.registry_instruction,
            "initial_images": [],
        }
        startup = None
        if agent_wire() == "captain-measured-cells-v2":
            from captain_harness.server.python_session import STARTUP
            startup = STARTUP + "\nimport numpy as np\nimport math, json"
            if variant == "H2":
                startup += "\n" + ASSIST_STARTUP
        self.scope = persistent_session(
            self,
            info,
            directory,
            helpers=True,
            startup=startup,
            wall_time=CFG["wall_budget_s"],
            max_actions=150,
            max_calls=600,
            harness_root=HARNESS,
        )
        self.repl = self.scope.__enter__()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def request(self, route):
        if route == "/manifest":
            return self.payload
        if route == "/health":
            return {
                "finished": self.completed,
                "wall_remaining_s": max(0.0, self.world.deadline - time.monotonic()),
                "remaining_control_ticks": max(0,self.world.tick_limit-len(self.world.history)),
                "control_hz": 20,
            }
        if route.partition("?")[0] == "/history":
            return {"history": self.history[-64:]}
        raise ValueError("Unknown public route")

    def invoke(self, name, args):
        # program_session's Unix broker has its own thread. Only the simulator owner
        # may enter MuJoCo, call the perception tools or use the EGL context.
        response = Future()
        self.queue.put((name, args, response))
        return response.result(timeout=max(0.1, self.world.deadline - time.monotonic()))

    def execute(self, program, deadline):
        work = self.worker.submit(
            self.repl.run, program, timeout_s=max(0.01, min(120.0, deadline - time.monotonic()))
        )
        while not work.done():
            try:
                name, args, future = self.queue.get(timeout=0.025)
            except Empty:
                continue
            try:
                tick = len(self.world.history)
                started = time.monotonic()
                payload = self._dispatch(name, args)
                future.set_result(payload)
                audit = {"success": payload.get("success", payload.get("finished", False)),
                         "executed": payload.get("executed"), "message": payload.get("message"),
                         "failure_category": payload.get("failure_category"), "value": payload.get("value")}
            except Exception as exc:
                future.set_exception(exc)
                audit = {"success": False, "error": repr(exc)}
            with (self.directory / "tool_calls.jsonl").open("a") as f:
                f.write(json.dumps({"name": name, "arguments": args, "before_tick": tick,
                                     "after_tick": len(self.world.history), "wall_s": time.monotonic()-started,
                                     "start_mono_s":started, "end_mono_s":time.monotonic(), **getattr(self.world,"control_source",{}),
                                     **audit}, allow_nan=False) + "\n")
        result = work.result()
        if result.status in {"unavailable", "restarted"}:
            raise RuntimeError("Persistent Python worker lost its state")
        if agent_wire() == "captain-measured-cells-v2":
            from captain_harness.react.python_repl import render_cell
            # The pinned renderer supplies status/output/changes and measured receipts.
            # Image attachments remain on our public RGB-D export allowlist below.
            feedback = render_cell(replace(result, images=[]), router=None, workspace=self.images.parent)[0]["text"]
        else:
            feedback = "\n".join(
                str(v)
                for v in (result.status, result.output, result.display, result.epilogue, result.exception)
                if v
            )
        from PIL import Image
        from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import wire_image

        self.feedback_images = []
        for item in result.images[-2:]:
            requested = (self.images.parent / item["path"]).resolve()
            if requested not in self.public_images or not requested.is_relative_to(self.images.resolve()):
                feedback += "\nImage path is outside the exported public observations"
                continue
            with Image.open(requested) as im:
                self.feedback_images.append(wire_image(np.asarray(im.convert("RGB"))))
        if harness_variant() == "H2":
            remaining=max(0,self.world.tick_limit-len(self.world.history))
            feedback += f"\nMeasured budget: {remaining} controller ticks ({remaining/20:.2f} simulated seconds)."
            if getattr(self.world,"agent_has_native_suffix",False):
                feedback += " Finishing this local option hands the current state back to the native controller."
        return feedback, self.completed

    def close(self):
        try:
            self.scope.__exit__(None, None, None)
        finally:
            self.worker.shutdown()
            self.artifacts.close()
