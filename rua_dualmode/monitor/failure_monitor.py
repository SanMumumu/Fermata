"""Conservative anomaly signals from RGB, measured joints and action history only.

These are observable risk hypotheses, not privileged task state classifications.
No simulator object, contact, reward, task stage or success field is accepted.
"""
from collections import deque
import time

import cv2
import numpy as np


class PublicFailureMonitor:
    def __init__(self, task, config):
        assert task in ("hanging_mug", "open_microwave")
        self.task, self.config = task, {**config, **config.get("task_overrides", {}).get(task, {})}
        self.history = deque(maxlen=self.config["window_controls"] + 1)
        self.closed_age = np.zeros(2, dtype=int)
        self.loaded = np.zeros(2, dtype=bool)
        self.ever_closed = np.zeros(2, dtype=bool)
        self.streaks = {}
        self.previous_gripper_command = np.ones(2)
        self.last_trigger = -10**9
        self.recurrence_config = self.config.get("recurrence")
        self.recurrence_history = deque()
        self.recurrence_match = None

    @staticmethod
    def visual_signature(image):
        assert image.ndim == 3 and image.shape[-1] == 3
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        return gray-gray.mean()  # Suppress global lighting offsets, retain spatial change.

    def update(self, *, images, actual_joint_vector, commanded_joint_vector, step):
        started = time.perf_counter()
        q = np.asarray(actual_joint_vector, dtype=float)
        command = np.asarray(commanded_joint_vector, dtype=float)
        assert q.shape == command.shape == (14,) and np.isfinite(q).all() and np.isfinite(command).all()
        cameras = ("head_camera", "left_camera", "right_camera")
        visual = np.stack([self.visual_signature(images[c]) for c in cameras])
        cfg = self.config
        grips, grip_commands = q[[6, 13]], command[[6, 13]]
        closing = (grip_commands < cfg["closed_command"]) & (self.previous_gripper_command >= cfg["open_command"])
        self.closed_age = np.where(grip_commands < cfg["closed_command"], self.closed_age + 1, 0)
        self.ever_closed |= self.closed_age > cfg["settle_controls"]
        settled = self.closed_age > cfg["settle_controls"]
        self.loaded &= grip_commands < cfg["closed_command"]
        self.loaded |= settled & (grips > cfg["loaded_aperture"])
        self.previous_gripper_command = grip_commands.copy()
        arm_indices = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        tracking_error = float(np.abs(q[arm_indices]-command[arm_indices]).max())
        self.history.append((q.copy(), command.copy(), visual))
        reasons = []
        head_change = float("nan")
        arm_motion = np.zeros(2)
        if len(self.history) == self.history.maxlen:
            old_q, old_command, old_visual = self.history[0]
            head_change = float(np.abs(visual[0]-old_visual[0]).mean())
            wrist_change = [float(np.abs(visual[i+1]-old_visual[i+1]).mean()) for i in range(2)]
            arm_motion = np.asarray([np.abs(q[:6]-old_q[:6]).max(), np.abs(q[7:13]-old_q[7:13]).max()])
            command_motion = float(np.abs(command[arm_indices]-old_command[arm_indices]).max())
            for side in range(2):
                if self.task == "open_microwave" and side == 1:
                    continue
                empty = settled[side] and grips[side] < cfg["empty_aperture"]
                lost = empty and self.loaded[side] and wrist_change[side] > cfg["wrist_change_min"]
                missed = empty and arm_motion[side] > cfg["moving_arm_rad"]
                if self.task == "hanging_mug":
                    if lost or missed:
                        reasons.append("missed_grasp_suspected" if side == 0 else "handover_contact_lost_suspected")
                elif (lost or missed) and (head_change < cfg["head_still_change"] or (lost and not cfg.get("contact_loss_requires_still_head", False))):
                    reasons.extend(["handle_contact_lost_suspected", "regrasp_needed_suspected"])
            stagnant = (head_change < cfg["head_still_change"] and float(arm_motion.max()) < cfg["still_arm_rad"]
                        and command_motion < cfg["still_arm_rad"])
            if stagnant and bool(self.ever_closed[1 if self.task == "hanging_mug" else 0]):
                reasons.append("cup_rack_alignment_stalled_suspected" if self.task == "hanging_mug" else "door_progress_stalled_suspected")
        if tracking_error > cfg["tracking_error_rad"]:
            reasons.append("joint_tracking_stalled_suspected")
        recurrence = self.recurrence_config
        if recurrence and step % recurrence["sample_every_controls"] == 0:
            while self.recurrence_history and step-self.recurrence_history[0][0] > recurrence["maximum_lag_controls"]:
                self.recurrence_history.popleft()
            prior = [x for x in self.recurrence_history if step-x[0] >= recurrence["minimum_lag_controls"]]
            self.recurrence_match = None
            if prior:
                joint = np.max(np.abs(np.stack([x[1] for x in prior])-q[:6]), axis=1)
                appearance = np.mean(np.abs(np.stack([x[2] for x in prior])-visual[0]), axis=(1,2))
                eligible = (joint < recurrence["joint_max_rad"]) & (appearance < recurrence["head_change"])
                if eligible.any():
                    cost = joint/recurrence["joint_max_rad"] + appearance/recurrence["head_change"]
                    index = int(np.argmin(np.where(eligible,cost,np.inf)))
                    self.recurrence_match = {"lag_controls":int(step-prior[index][0]),
                        "joint_max_rad":float(joint[index]),"head_change":float(appearance[index])}
            self.recurrence_history.append((int(step),q[:6].copy(),visual[0].copy()))
        if self.recurrence_match is not None:
            reasons.append("repeated_motion_without_visible_progress_suspected")
        for reason in set(self.streaks) | set(reasons):
            self.streaks[reason] = self.streaks.get(reason, 0)+1 if reason in reasons else 0
        confirmed = sorted(r for r in reasons if self.streaks[r] >= cfg["persistence_controls"])
        horizon = 10 if confirmed else 25 if bool(closing.any()) else 50
        trigger = bool(confirmed) and step-self.last_trigger >= cfg["trigger_cooldown_controls"]
        if trigger:
            self.last_trigger = step
        return {"step": int(step), "risk_hypotheses": confirmed, "request_replan": trigger,
                "suggested_horizon": horizon, "closing_transition": bool(closing.any()),
                "tracking_error_rad": tracking_error, "head_temporal_change": head_change if np.isfinite(head_change) else None,
                "arm_motion_rad": arm_motion.tolist(), "measured_gripper": grips.tolist(),
                "recurrence_match": self.recurrence_match,
                "monitor_seconds": time.perf_counter()-started}
