"""Use a corroborated wrist surface for the same bounded payload sweep when the head cloud is sparse."""
from __future__ import annotations

import json

import numpy as np

from rua_dualmode.libero.agent_harness.physical_control import LoadAwareRecovery


def screen_center(public):
    center=public.get("center_m")
    low=public.get("surface_bounds_min_m")
    high=public.get("surface_bounds_max_m")
    if center is None or low is None or high is None:
        return
    center,lo,hi=(np.asarray(v,dtype=float) for v in (center,low,high))
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (center,lo,hi)):
        return
    gap=float(np.linalg.norm(np.maximum(np.maximum(lo-center,center-hi),0.)))
    if gap>.080 or (public.get("geometry_quality")=="low_confidence" and gap>.025):
        public.update(center_m=None,center_uncertainty_m=None,
                      center_rejection={"reason":"fitted_center_outside_visible_support","outside_bounds_m":gap})
        public["quality_flags"]=[*public.get("quality_flags",[]),"center_outside_measured_extent"]


def public_wrist_candidate(directory, frame, primary_id):
    from rua_dualmode.libero.recovery.object_progress import CAMERAS, camera_sample, same_object_views, selection

    for name,pair in frame["selections"].items():
        head=pair.get("agentview") or {}
        if not primary_id or primary_id!=head.get("detection_id"):
            continue
        wrist=pair.get("robot0_eye_in_hand") or {}
        wrist_id=wrist.get("detection_id")
        info={"target":name,"primary_id":primary_id,"wrist_id":wrist_id,"tick":frame["tick"]}
        if not wrist_id or not wrist.get("mask") or not head.get("mask") or not wrist["public"].get("valid"):
            return None,{**info,"reason":"missing_same_tick_segment"}
        views={c:camera_sample(directory,frame,c) for c in CAMERAS}
        masks={c:selection(directory,frame,name,c) for c in CAMERAS}
        same=same_object_views(views,masks)
        if same["status"]!="supported":
            return None,{**info,"agreement":same,"reason":"cross_view_identity_unconfirmed"}
        # Each view must supply visible points in the other mask for control. Unknown,
        # mutually occluded or contradicted regions retain the original refusal.
        votes=same["projections"]
        if len(votes)!=2 or any(v["visible"]<8 or v["same_mask"]<8 or v["fraction"]<.70 for v in votes):
            return None,{**info,"agreement":same,"reason":"two_way_observation_required"}
        if wrist.get("mask_px",0)<=head.get("mask_px",0):
            return None,{**info,"agreement":same,"reason":"wrist_not_denser"}
        return wrist_id,{**info,"agreement":same,"reason":"same_surface_denser_wrist"}
    return None,{"tick":frame["tick"],"reason":"primary_handle_not_current"}


class CrossViewLoadAwareRecovery(LoadAwareRecovery):
    """All payload and robot guards run on the new view; no gripper commands are changed."""

    def _locate(self,name,observation,camera="agentview"):
        result=super()._locate(name,observation,camera)
        screen_center(result.public)
        return result

    def _tool(self,name,args=None):
        result=super()._tool(name,args)
        if name!="check_motion" or not args or "carrying_detection_id" not in args:
            return result
        # A geometrically blocked path, self contact or unsafe starting state is final.
        error=str(result.get("message",""))
        if result.get("success") or "selected_public_geometry_unavailable: insufficient filtered target samples" not in error:
            return result
        frame=getattr(self,"frames",{}).get(self.tick)
        if not frame:
            return result
        wrist,audit=public_wrist_candidate(self.directory,frame,args["carrying_detection_id"])
        if wrist:
            result=super()._tool(name,{**args,"carrying_detection_id":wrist})
            value=result.get("value") or {}
            audit.update(wrist_geometry_accepted=bool(result.get("success") and value.get("geometry_check_passed")),
                         wrist_result=value.get("assessment_message") or result.get("message"))
        with (self.directory/"payload_sweep.jsonl").open("a") as f:
            f.write(json.dumps(audit,allow_nan=False)+"\n")
        return result
