"""Public robot measurements for monitors/tools; no task object truth access."""
import numpy as np


def camera_projection(observation, resized_image):
    height, width = observation["rgb"].shape[:2]
    resized_height, resized_width = resized_image.shape[:2]
    scale = np.diag([resized_width / width, resized_height / height, 1.0])
    return scale @ observation["intrinsic_cv"] @ observation["extrinsic_cv"][:3, :4]


def robot_measurements(robot):
    arms, gaps, raw_gaps = [], [], []
    for side in ("left", "right"):
        entity = getattr(robot, side + "_entity")
        active = entity.get_active_joints()
        qpos = entity.get_qpos()
        arm = [qpos[active.index(j)] for j in getattr(robot, side + "_arm_joints")]
        base_gripper = getattr(robot, side + "_gripper")[0][0]
        actual_gap = float(qpos[active.index(base_gripper)])
        low, high = getattr(robot, side + "_gripper_scale")
        normalized = float(np.clip((actual_gap-low)/(high-low), 0, 1))
        arms.append(arm)
        raw_gaps.append(actual_gap)
        gaps.append(normalized)
    actual = np.asarray(arms[0] + [gaps[0]] + arms[1] + [gaps[1]], dtype=np.float32)
    command = np.asarray(robot.get_left_arm_jointState()+robot.get_right_arm_jointState(), dtype=np.float32)
    return {"actual_joint_vector": actual, "commanded_joint_vector": command,
            "actual_gripper_qpos": np.asarray(raw_gaps), "actual_gripper_normalized": np.asarray(gaps)}
