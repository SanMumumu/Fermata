"""Observe the geometry below a loaded gripper from registered camera masks before opening it."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from rua_dualmode.libero.recovery.object_progress import CAMERAS, camera_points, camera_sample, same_object_views, selection


def release_geometry(directory,frame,target,goal):
    unknown={"status":"unknown","target":target,"goal":goal}
    if not target or not goal or target==goal:
        return {**unknown,"reason":"distinct_source_and_destination_required"}
    views={c:camera_sample(directory,frame,c) for c in CAMERAS}
    tm={c:selection(directory,frame,target,c) for c in CAMERAS}
    gm={c:selection(directory,frame,goal,c) for c in CAMERAS}
    if tm["agentview"] is None or gm["agentview"] is None:
        return {**unknown,"reason":"missing_external_source_or_goal_mask"}
    source_link=same_object_views(views,tm)
    goal_link=same_object_views(views,gm)
    if source_link["status"]!="supported" or goal_link["status"]=="contradicted":
        return {**unknown,"reason":"inconsistent_or_occluded_identity","source_views":source_link["status"],
                "goal_views":goal_link["status"]}
    target_cloud=camera_points(views["agentview"],tm["agentview"])
    goal_cloud=camera_points(views["agentview"],gm["agentview"])
    if len(target_cloud)<16 or len(goal_cloud)<48:
        return {**unknown,"reason":"not_enough_visible_surface"}
    mid=np.median(goal_cloud,axis=0)
    radii=np.linalg.norm(goal_cloud[:,:2]-mid[:2],axis=1)
    goal_cloud=goal_cloud[radii<=np.percentile(radii,93)]
    surface=target_cloud[np.linalg.norm(target_cloud[:,:2]-np.median(target_cloud[:,:2],axis=0),axis=1)
                         <=np.percentile(np.linalg.norm(target_cloud[:,:2]-np.median(target_cloud[:,:2],axis=0),axis=1),90)]
    if np.any(np.ptp(goal_cloud[:,:2],axis=0)<.025):
        return {**unknown,"reason":"degenerate_goal_footprint"}
    try:
        hull=ConvexHull(goal_cloud[:,:2])
    except QhullError:
        return {**unknown,"reason":"degenerate_goal_outline"}
    signed=surface[:,:2]@hull.equations[:,:2].T+hull.equations[:,2]
    fraction=float(np.mean(signed.max(axis=1)<-.003))
    bottom=float(np.percentile(surface[:,2],10))
    rim=float(np.percentile(goal_cloud[:,2],90))
    supported=fraction>=.72 and -.035<=bottom-rim<=.085
    return {"status":"aligned" if supported else "outside","contained_fraction":fraction,
            "estimated_drop_m":bottom-rim,"source_views":source_link["status"],"goal_views":goal_link["status"],
            "target":target,"goal":goal,"scope":"public pre-opening geometry only"}


class ReleaseGeometryMixin:
    """Mixin before PhysicalProgressMixin for the same observation on every teacher/student arm."""

    def _add_release_window(self,result):
        ok,value,error=result
        frame=self.frames.get(self.tick)
        if frame and self.active_target and self.physical_goal:
            value["release_window"]=release_geometry(self.directory,frame,self.active_target,self.physical_goal)
        return ok,value,error

    def _inspect(self,target,goal=None):
        return self._add_release_window(super()._inspect(target,goal))

    def _verify(self,target=None,expected_effect=None):
        return self._add_release_window(super()._verify(target,expected_effect))
