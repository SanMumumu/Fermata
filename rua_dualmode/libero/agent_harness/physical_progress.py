"""Capture and verify public camera evidence for one real local recovery option."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from rua_dualmode.libero.agent_harness.lite_recovery import CAMERA, LiteRecovery
from rua_dualmode.libero.recovery.object_progress import CAMERAS, evidence


def _save(path, value):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


class PhysicalProgressMixin:
    """Mixin for LiteRecovery or its load-aware controller; does not change motor operation semantics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frames = {}
        self.public_observations = {}
        self._measurement_cache = {}
        self._index_written = {}
        self.progress_history = []
        self.previous_physical_frame = None
        self.physical_goal = None
        self._verified = {}

    def _frame_dir(self):
        return self.directory/"physical_frames"/f"t{self.tick:06d}"

    def _tool(self, name, args=None):
        if name=="observe" and self.tick in self.public_observations:
            return self.public_observations[self.tick]
        result=super()._tool(name,args)
        if name!="observe" or not result.get("success"):
            return result
        self.public_observations[self.tick]=result
        raw=result["value"]
        state=raw["robot_state"]
        robot={"eef_position_m":state["end_effector_position_m"],
               "eef_quaternion_wxyz":state["end_effector_quaternion_wxyz"],
               "gripper_open_fraction":state["gripper_open_fraction"],
               "joint_positions_rad":state["joint_positions_rad"]}
        jaws=super()._tool("gripper_state").get("value") or {}
        robot["wrist_force_n"]=jaws.get("wrist_force_norm_n")
        robot["commanded_open_fraction"]=jaws.get("commanded_open_fraction")
        cameras={}
        for view in raw["images"]:
            rgb=self.backend.images / Path(view["path"]).name
            if rgb.resolve() not in self.backend.public_images:
                raise ValueError("Observation image was not exported by the public capability")
            depth=rgb.with_name(rgb.stem+"_depth.npy")
            if not depth.is_file():raise ValueError("Missing current calibrated depth image")
            cameras[view["camera"]]={"rgb":str(rgb.relative_to(self.directory)),
                                    "depth":str(depth.relative_to(self.directory)),"calibration":view["calibration"]}
        if set(cameras)!=set(CAMERAS):raise ValueError("Missing a calibrated camera")
        frame={"tick":self.tick,"observation_handle":raw["observation_handle"],"time_s":raw["time_s"],
               "robot":robot,"cameras":cameras,"selections":{},"active_target":self.active_target,
               "last_gripper_command":float(self.world.history[-1][-1]) if self.world.history else None}
        self._frame_dir().mkdir(parents=True,exist_ok=True)
        self.frames[self.tick]=frame
        _save(self._frame_dir()/"frame.json",frame)
        return result

    def capture_decision(self, index):
        self._tool("observe")
        if self.tick not in self.frames:
            raise ValueError("Public RGB-D acquisition failed before the decision")
        ref={"decision":int(index),"tick":self.tick,"frame":str((self._frame_dir()/"frame.json").relative_to(self.directory))}
        if index not in self._index_written:
            with (self.directory/"physical_decisions.jsonl").open("a") as f:
                f.write(json.dumps(ref)+"\n")
            self._index_written[index]=ref
        elif self._index_written[index]!=ref:
            raise ValueError("Duplicate decision index at a different tick")
        return ref

    def _locate_view(self, name, observation, camera):
        key=(self.tick,name,camera)
        if key in self._measurement_cache:
            return self._measurement_cache[key]
        measured=super()._locate(name,observation,camera)
        self._measurement_cache[key]=measured
        frame=self.frames[self.tick]
        if observation.get("observation_handle")!=frame["observation_handle"]:
            raise ValueError("Physical selection detached from its camera snapshot")
        row={"public":measured.public,"mask":None,"detection_id":measured.detection}
        if measured.detection:
            item=self.backend.artifacts.get(measured.detection,expected_kind="detection")
            if item.observation_handle!=frame["observation_handle"] or item.camera_name!=camera:
                raise ValueError("Detection and source observation differ")
            mask=np.asarray(item.mask,dtype=bool)
            if mask.shape!=(256,256):raise ValueError("Unregistered target mask shape")
            filename=hashlib.sha256(name.encode()).hexdigest()[:20]+"-"+camera+"-mask.png"
            output=self._frame_dir()/filename
            Image.fromarray(mask.astype("uint8")*255).save(output)
            row["mask"]=str(output.relative_to(self.directory))
            row["mask_px"]=int(mask.sum())
        frame["selections"].setdefault(name,{})[camera]=row
        _save(self._frame_dir()/"frame.json",frame)
        return measured

    def _locate(self,name,observation,camera=CAMERA):
        first=self._locate_view(name,observation,camera)
        for view in CAMERAS:
            if view!=camera:self._locate_view(name,observation,view)
        # Keep primary actuation target semantics identical across physical modes. The other
        # camera independently corroborates or contradicts public identity/visible motion.
        return first

    def _inspect(self,target,goal=None):
        result=super()._inspect(target,goal)
        self.physical_goal=goal
        self.frames[self.tick]["active_target"]=target
        _save(self._frame_dir()/"frame.json",self.frames[self.tick])
        return result

    def _correct(self,operation,target=None,parameters=None,max_steps=None):
        self._tool("observe")
        self.previous_physical_frame=self.frames[self.tick]
        return super()._correct(operation,target,parameters,max_steps)

    def _public_evidence(self,before,current,name,goal=None,history=()):
        return evidence(self.directory,before,current,name,goal,history)

    def _verify(self,target=None,expected_effect=None):
        ok,value,error=super()._verify(target,expected_effect)
        before=self.previous_physical_frame
        entry=self.last_correction or {}
        ref=entry.get("target")
        name=target or (ref.public["name"] if ref else None)
        if not ok or before is None or not name or not entry.get("steps"):
            return ok,value,error
        stamp=(before["tick"],self.tick,name,self.physical_goal)
        if stamp in self._verified:
            value.update(deepcopy(self._verified[stamp]))
            return ok,value,error
        frame=self._tool("observe")["value"]
        measured=self._locate(name,frame)
        self.current[name]=measured
        value["target"]=measured.public
        goal=self.physical_goal
        if goal:
            g=self._locate(goal,frame)
            value["goal"]=g.public
            self.current[goal]=g
        current=self.frames[self.tick]
        current["active_target"]=name
        _save(self._frame_dir()/"frame.json",current)
        proof=self._public_evidence(before,current,name,goal,self.progress_history)
        score=proof["levels"]
        prior_grasp=False
        for past in reversed(self.progress_history):
            if past["target"] != name or past["opened"] or past.get("grasp_contradicted"):break
            if past.get("before_L2"):
                prior_grasp=True
                break
        opened=(before["last_gripper_command"] is not None and before["last_gripper_command"]>0
                and current["last_gripper_command"] is not None and current["last_gripper_command"]<0
                and current["robot"]["gripper_open_fraction"]>before["robot"]["gripper_open_fraction"]+.10)
        self.progress_history.append({"target":name,"goal":goal,"before_tick":before["tick"],"after_tick":self.tick,
                                     "before_L2":score["L2"]["status"]=="supported" or (opened and prior_grasp),
                                     "opened":bool(opened),"grasp_contradicted":score["L2"]["status"]=="contradicted",
                                     "relation_transition":bool(proof.get("relation_evidence",{}).get("relation_transition"))})
        path=self._frame_dir()/f"verify-from-{before['tick']:06d}.json"
        _save(path,proof)
        # Keep the structured model-facing receipt compact. Full per-camera feature and
        # geometry diagnostics remain in the causal evidence file.
        compact={k:proof[k] for k in ("version","before_tick","after_tick","association","levels","object_displacement_m",
                                       "resolution_m","co_motion","target","goal")}
        compact["evidence_file"]=str(path.relative_to(self.directory))
        additions={"physical_progress":compact}
        if goal:additions["goal"]=value["goal"]
        self._verified[stamp]=deepcopy(additions)
        value.update(additions)
        return ok,value,error

    def step(self, program, **kwargs):
        if not self.completed and not self.closed:
            self.capture_decision(len(self.receipts))
        r=super().step(program,**kwargs)
        if r["steps"] and self.tick not in self.frames:
            # The last motor tick can finish the task; public terminal reads are still permitted.
            self._tool("observe")
        if r["steps"] and (self.world.done or self.completed) and self.last_correction:
            # A scorer can stop immediately on contact or release. Sample the public terminal
            # sensors while the original world is alive. This is an observer, never a teacher
            # or student verify request, and cannot enter any subsequent policy input.
            before=self.tick
            target=self.last_correction.get("target")
            name=target.public["name"] if target is not None else None
            ok,value,error=self._verify(name,"post-option public measurement")
            if self.tick!=before:
                raise RuntimeError("Post-option observation advanced the physical world")
            self.directory.joinpath("terminal_public_measurement.json").write_text(json.dumps({
                "source":"host_readonly_after_last_physical_step","tick":before,"decision_turn":len(self.receipts)-1,
                "public_verification":value, "ok":ok,"error":error,"physical_steps":0
            },allow_nan=False))
        return r


from rua_dualmode.libero.agent_harness.physical_control import LoadAwareRecovery


class PhysicalProgressLiteRecovery(PhysicalProgressMixin, LoadAwareRecovery):
    """Instantiate the evidence-enabled interface with the original controller."""


from rua_dualmode.libero.agent_harness.physical_payload import CrossViewLoadAwareRecovery


class PhysicalPayloadRecovery(PhysicalProgressMixin, CrossViewLoadAwareRecovery):
    """Repeat a sparse carried-object sweep only with a corroborated contemporaneous wrist mask."""


from rua_dualmode.libero.agent_harness.physical_release import ReleaseGeometryMixin


class PhysicalReleaseRecovery(ReleaseGeometryMixin, PhysicalProgressMixin, CrossViewLoadAwareRecovery):
    """Public support geometry with unchanged guarded contacts, jaw control and target verification."""
