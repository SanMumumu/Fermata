"""Registered public API subsets for matched Plus harness ablations."""
from fermata.paths import FERMATA_ROOT
import json
from pathlib import Path

CORE = {"observe","point","segment","robot_geometry","get_robot_state","gripper_state",
        "move_to","preview_motion","hold","release","recover","finish"}
ASSIST = {"check_motion","compare_object_observations","measure_object_geometry","transform_pose"}

def public_catalog(variant):
    catalog=json.loads((FERMATA_ROOT/"configs/public_tools.json").read_text())
    if variant=="H0":
        return catalog
    names=CORE if variant=="H1" else CORE|ASSIST
    return [line for line in catalog if line.split("(")[0] in names]

HINT = ("Tool returns have success, message and value. need(receipt) returns value. "
        "observe value: observation_handle, images, robot_state. point value: position_m "
        "(observed surface in robot_base), detection_id, quality_flags. Use measurements and uncertainty. "
        "Read the remaining control ticks and frequency with robot.status(). A successful tool return does not establish task completion.")

ASSIST_HELP = ("grasp_candidates(point_value, yaw=0., z_offset=0., clearance=.06) returns up to three "
               "top-down EEF pose options around your selected measured surface, with public path checks "
               "and timing previews. Each also has a bounded intermediate waypoint computed from the measured EEF and remaining ticks. It does not move. verify_motion(before_detection_id, after_detection_id) "
               "returns measured cross-frame object motion and gripper state; correspondence may be unknown.")

# Runs in the same unprivileged Python session and calls only published robot methods.
ASSIST_STARTUP = '''
def grasp_candidates(point_value, yaw=0., z_offset=0., clearance=.06):
    p=np.asarray(point_value["position_m"],float).reshape(3).copy()
    handle=point_value["detection_id"]
    if not np.isfinite(p).all() or not isinstance(handle,str) or not np.isfinite([yaw,z_offset,clearance]).all():
        raise ValueError("finite public point and a measured detection required")
    if abs(z_offset)>.04 or not .02<=clearance<=.12:
        raise ValueError("z_offset in [-.04,.04] m and clearance in [.02,.12] m")
    pad=np.asarray(need(robot.robot_geometry())["eef_to_pad_center_local_m"],float)
    p[2]+=z_offset
    status=robot.status()
    available_s=max(0.,float(status["remaining_control_ticks"])/status["control_hz"])
    eef=np.asarray(need(robot.get_robot_state())["end_effector_position_m"],float)
    candidates=[]
    for y in (yaw,yaw+math.pi/4,yaw-math.pi/4):
        q=downq(y)
        v=np.asarray(q[1:])
        offset=2*np.dot(v,pad)*v + (q[0]**2-np.dot(v,v))*pad + 2*q[0]*np.cross(v,pad)
        pos=(p-offset).tolist()
        pre=[pos[0],pos[1],pos[2]+clearance]
        delta=np.asarray(pre)-eef
        distance=float(np.linalg.norm(delta))
        reach_this_turn=min(.08,.08*available_s*.4)
        waypoint=(eef+delta*min(1.,reach_this_turn/max(distance,1e-9))).tolist()
        args={"position":waypoint,"quaternion":q,"max_speed_m_s":.08}
        timing=robot.preview_motion("move_to",args)
        reach=robot.check_motion(position=pos,quaternion=q,target_detection_id=handle)
        candidates.append({"position":pos,"approach":pre,"waypoint":waypoint,"available_control_s":available_s,"quaternion":q,"preview":timing,
                           "public_motion_check":reach,"quality_flags":point_value.get("quality_flags",[])})
    return candidates

def verify_motion(before_detection_id, after_detection_id):
    return {"correspondence":robot.compare_object_observations(before_detection_id,after_detection_id),
            "measured_gripper":robot.gripper_state()}
'''
