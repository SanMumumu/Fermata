"""Retain the signed native jaw target and check possible payloads for local Cartesian motion."""
from __future__ import annotations

import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import LiteRecovery
from rua_dualmode.libero.agent_harness.physical_teacher import close_candidate, point


class LoadAwareRecovery(LiteRecovery):
    """Use the public carried-surface path checker when the selected body could be held."""

    def _assess_path(self, goal, quat, selected):
        before=self.last_correction["before"]
        if selected is None or selected.public["name"].endswith(("handle","knob")):
            return super()._assess_path(goal,quat,selected)
        if not close_candidate(before,point(selected.public)):
            return super()._assess_path(goal,quat,selected)
        if not selected.detection:
            return "Possible payload has no public geometry; inspect again"
        # The controller models the moving cloud as a *hypothesis*. It requires a
        # nonempty surface outside the robot, checks the payload sweep, arm and
        # self geometry, then retains the existing force and tracking guards.
        args={"position":np.asarray(goal).tolist(),"quaternion":quat,
              "carrying_detection_id":selected.detection,"separate_from_contact":True}
        proof=self._tool("check_motion",args)
        v=proof.get("value") or {}
        if proof.get("success") and v.get("geometry_check_passed"):
            return None
        reason=v.get("assessment_message") or proof.get("message") or "unassessed"
        return "Carried-surface sweep: "+str(reason)[:130]

    def _correct(self, operation, target=None, parameters=None, max_steps=None):
        available=self.remaining_steps
        ok,value,error=super()._correct(operation,target,parameters,max_steps)
        action=self.last_correction or {}
        before=action.get("before",{})
        after=value.get("robot",{})
        requested=min(available,max_steps or (16 if operation=="gripper" else 32))
        # A partial trajectory reaching the external cap is useful evidence; a
        # controller rejection/hard stop remains visible under its original code.
        value["control_feedback"]={
            "requested_gripper":(parameters or {}).get("command") if operation=="gripper" else None,
            "jaw_command_before":before.get("commanded_open_fraction"),
            "jaw_command_after":after.get("commanded_open_fraction"),
            "started_with_aperture":before.get("gripper_open_fraction"),
            "control_allowance":requested,
            "used_full_allowance":bool(requested and action.get("steps")==requested),
            "gripper_target_source":"public driver register",
        }
        return ok,value,error
