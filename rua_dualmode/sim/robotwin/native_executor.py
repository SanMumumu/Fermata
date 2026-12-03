"""Execute robot poses/gripper commands through counted native 14D controls.

The executor reads robot kinematics only. Task object targets may be supplied by
an offline teacher; they must not be exposed as public online observations.
"""
import time
import numpy as np

from rua_dualmode.sim.robotwin.public_observation import robot_measurements


class PlanningFailure(RuntimeError):
    pass


class TaskCompleted(Exception):
    """Terminate an offline teacher immediately at the official native success."""


class NativeExecutor:
    def __init__(self, env, after_control=None, stride=15, maximum_controls=None):
        self.env, self.after_control, self.stride = env, after_control, stride
        self.maximum_controls = env.step_lim-env.take_action_cnt if maximum_controls is None else maximum_controls
        self.actions, self.events = [], []
        self.planning_seconds = self.control_seconds = 0.0
        self.bounds = np.asarray([j.get_limits()[0] for side in ("left", "right") for j in getattr(env.robot, side+"_arm_joints")])
        self.arm_indices = [0,1,2,3,4,5,7,8,9,10,11,12]

    def held_robot_target(self):
        public = robot_measurements(self.env.robot)
        target = public["actual_joint_vector"].astype(float)
        target[[6,13]] = public["commanded_joint_vector"][[6,13]]
        return target

    def control(self, target):
        assert not self.env.eval_success, "No extra controls after official success"
        assert len(self.actions) < self.maximum_controls and self.env.take_action_cnt < self.env.step_lim, "Native correction budget exhausted"
        target = np.asarray(target,dtype=float).copy()
        assert target.shape==(14,) and np.isfinite(target).all()
        q=target[self.arm_indices]
        assert np.all(q>=self.bounds[:,0]-.005) and np.all(q<=self.bounds[:,1]+.005),"Joint target exceeds limits"
        target[self.arm_indices]=np.clip(q,self.bounds[:,0],self.bounds[:,1])
        assert np.all((target[[6,13]]>=0)&(target[[6,13]]<=1))
        self.env.get_obs()
        self.actions.append(target.copy())
        tick=time.perf_counter()
        try:
            self.env.take_action(target)
        finally:
            self.control_seconds+=time.perf_counter()-tick
            if self.after_control:self.after_control()
        if self.env.eval_success:
            if self.events and self.events[-1].get("status")=="started":
                self.events[-1].update(after_counter=self.env.take_action_cnt,status="official_completion")
            raise TaskCompleted()

    def primitive(self, primitive):
        arm,actions=primitive
        assert str(arm) in ("left","right") and actions
        for action in actions:
            if self.env.eval_success:return True
            side=str(action.arm_tag)
            target=self.held_robot_target()
            event={"arm":side,"kind":action.action,"before_counter":self.env.take_action_cnt,"status":"started"}
            self.events.append(event)
            if action.action=="gripper":
                if self.actions:target=self.actions[-1].copy()
                target[6 if side=="left" else 13]=float(action.target_gripper_pos)
                self.control(target)
                # A blocked aperture can be a valid grasp. Wait for measured
                # aperture stability, not for an impossible fully-closed gap.
                previous=robot_measurements(self.env.robot)["actual_gripper_normalized"][0 if side=="left" else 1]
                stable=0;settle_controls=0
                for _ in range(12):
                    self.control(target);settle_controls+=1
                    current=robot_measurements(self.env.robot)["actual_gripper_normalized"][0 if side=="left" else 1]
                    stable=stable+1 if abs(current-previous)<.005 else 0
                    previous=current
                    if stable>=3:break
                event["settle_controls"]=settle_controls
            else:
                tick=time.perf_counter()
                plan=getattr(self.env.robot,side+"_plan_path")(action.target_pose,constraint_pose=action.args.get("constraint_pose"))
                self.planning_seconds+=time.perf_counter()-tick
                if plan["status"]!="Success":
                    event.update(status="planning_failed",after_counter=self.env.take_action_cnt)
                    raise PlanningFailure(f"{side} plan status {plan['status']}")
                positions=np.asarray(plan["position"])
                assert positions.ndim==2 and positions.shape[1]==6 and len(positions)>0
                indices=list(range(self.stride,len(positions),self.stride))
                if not indices or indices[-1]!=len(positions)-1:indices.append(len(positions)-1)
                event.update(target_pose=list(map(float,action.target_pose)),planned_points=len(positions),sampled_points=len(indices))
                for index in indices:
                    target[slice(0,6) if side=="left" else slice(7,13)]=positions[index]
                    self.control(target)
                    if self.env.eval_success:break
            event["after_counter"]=self.env.take_action_cnt
            event["status"]="completed"
        return True

    def expert_move_adapter(self,*primitives,**kwargs):
        if not self.env.plan_success:return False
        try:
            for primitive in primitives:
                if primitive is not None:self.primitive(primitive)
                if self.env.eval_success:break
            return True
        except PlanningFailure as exc:
            self.env.plan_success=False
            self.events.append({"planning_failure":str(exc),"counter":self.env.take_action_cnt})
            return False
