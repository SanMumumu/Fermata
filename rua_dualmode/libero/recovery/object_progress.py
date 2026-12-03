"""Conservative metric motion of a selected visible surface; inputs are public RGB-D sensor exports."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image


CAMERAS = ("agentview", "robot0_eye_in_hand")


def camera_sample(directory, capture, name):
    row = capture["cameras"][name]
    image = np.asarray(Image.open(directory / row["rgb"]).convert("RGB"))
    depth = np.load(directory / row["depth"], allow_pickle=False).squeeze()
    calibration = row["calibration"]
    return SimpleNamespace(image=image, depth=depth,
                           intrinsics=np.asarray(calibration["intrinsics_3x3"], float).reshape(3, 3),
                           extrinsics=np.asarray(calibration["camera_to_robot_base_4x4"], float).reshape(4, 4))


def camera_points(camera, mask):
    ys, xs = np.nonzero(mask & np.isfinite(camera.depth) & (camera.depth > 0))
    rays = np.linalg.solve(camera.intrinsics, np.stack((xs, ys, np.ones_like(xs)))).T
    return (rays * camera.depth[ys, xs, None]) @ camera.extrinsics[:3, :3].T + camera.extrinsics[:3, 3]


def selection(directory, frame, name, view):
    row = frame.get("selections", {}).get(name, {}).get(view)
    if row is None or not row.get("mask"):
        return None
    return np.asarray(Image.open(directory / row["mask"])) > 0


def surface_track(first, latest, old_mask, new_mask):
    """Check visible features in two independently selected masks, with camera motion compensated."""
    from captain_harness.adapters.capx.visual_tracking import track_rgbd

    if old_mask is None or new_mask is None:
        return {"status": "unknown", "reason": "missing_current_or_previous_selection"}
    # Thin out border pixels; features on the gripper or background edge cannot vote for the object.
    host = track_rgbd(first, latest, old_mask, target_mask=new_mask)
    pairs = host.get("matched_public_features", ())
    if host.get("association_status") != "supported" or host.get("status") != "supported" or len(pairs) < 6:
        return {"status":"unknown","reason":host.get("reason","mask_association_insufficient"),
                "tracked_points":host.get("feature_count",0), "association":host.get("association_status","unknown")}
    xy = np.asarray([p["current_pixel_xy"] for p in pairs])
    pixel = np.rint(xy).astype(int)
    inside = new_mask[pixel[:,1],pixel[:,0]]
    if inside.mean() < .8 or inside.sum() < 6:
        return {"status":"unknown","reason":"ambiguous_selected_surface","tracked_points":int(inside.sum())}
    aa = np.asarray([p["source_robot_base_m"] for p in pairs])[inside]
    bb = np.asarray([p["current_robot_base_m"] for p in pairs])[inside]
    motion = bb - aa
    delta = np.median(motion,axis=0)
    spread = float(np.median(np.linalg.norm(motion-delta,axis=1)))
    first_uv = np.asarray([p["source_pixel_xy"] for p in pairs])[inside]
    second_uv = xy[inside]
    area = min(float(cv2.contourArea(cv2.convexHull(points.astype("float32")))) for points in (first_uv,second_uv))
    if area < 15 or spread > .010:
        return {"status":"unknown","reason":"insufficient_spatial_support","spread_m":spread,"feature_area_px2":area}
    # Point translation and fitted shape need not have the same apparent centroid under occlusion.
    # Use calibrated pixel footprints and real geometric dispersion as the metric resolution.
    footprints = [float(np.median(cam.depth[mask])) / cam.intrinsics[0,0]
                  for cam,mask in ((first,old_mask),(latest,new_mask))]
    resolution = max(.006, 2.5*max(footprints), 3.0*spread)
    return {"status":"supported","reason":"forward_backward_rgbd_with_reassociated_mask",
            "delta_m":delta.tolist(),"resolution_m":resolution,"tracked_points":len(aa),
            "feature_area_px2":area,"spread_m":spread,"ratio_in_new_mask":float(inside.mean()),
            "old_feature_center_m":np.median(aa,axis=0).tolist(),"new_feature_center_m":np.median(bb,axis=0).tolist()}


def same_object_views(cameras, masks):
    """Exact-visibility projection of selected depth samples across simultaneously calibrated views."""
    fits = []
    for earlier, later in ((CAMERAS[0],CAMERAS[1]),(CAMERAS[1],CAMERAS[0])):
        if masks[earlier] is None or masks[later] is None:continue
        points = camera_points(cameras[earlier],masks[earlier])
        other = cameras[later]
        optical = (points - other.extrinsics[:3,3]) @ other.extrinsics[:3,:3]
        optical = optical[optical[:,2] > .002]
        proj = optical @ other.intrinsics.T
        pixels = np.rint(proj[:,:2]/optical[:,2,None]).astype(int)
        h,w = other.depth.shape
        valid = (pixels[:,0]>=0)&(pixels[:,0]<w)&(pixels[:,1]>=0)&(pixels[:,1]<h)
        x,y = pixels[valid].T
        depth = other.depth[y,x]
        sees = np.isfinite(depth)&(np.abs(depth-optical[valid,2]) <= .008)
        # Repeated projecting pixels should not multiply independent support.
        uv = np.unique(np.column_stack((x[sees],y[sees])),axis=0)
        in_target = int(np.count_nonzero(masks[later][uv[:,1],uv[:,0]])) if len(uv) else 0
        fits.append({"from":earlier,"visible":len(uv),"same_mask":in_target,
                     "fraction":(in_target/len(uv) if len(uv) else None)})
    contradiction = any(f["visible"] >= 12 and f["fraction"] < .30 for f in fits)
    supported = any(f["visible"] >= 8 and f["same_mask"]>=8 and f["fraction"] >= .70 for f in fits)
    return {"status":"contradicted" if contradiction else "supported" if supported else "unknown",
            "projections":fits}


def classified(status, reason):
    return {"status":status,"reason":reason}


def evidence(directory, old, new, target, goal=None, history=(), *, tracks=None, track=surface_track):
    """Verify an action interval from the two causal observations only. Unresolved evidence is explicit."""
    d=Path(directory)
    levels={k:classified("unknown","valid_identity_and_motion_required") for k in ("L2","L3","L4")}
    result={"version":"public-object-progress-v2.1","levels":levels,"association":"unknown",
            "object_displacement_m":None,"resolution_m":None,"co_motion":None,
            "before_tick":old["tick"],"after_tick":new["tick"],"target":target,"goal":goal}
    if not target or old["tick"]>=new["tick"]:
        return result
    frames=[{c:camera_sample(d,f,c) for c in CAMERAS} for f in (old,new)]
    masks=[{c:selection(d,f,target,c) for c in CAMERAS} for f in (old,new)]
    links = [same_object_views(f,m) for f,m in zip(frames,masks)]
    measured = (tracks if tracks is not None else
                {c:track(frames[0][c],frames[1][c],masks[0][c],masks[1][c]) for c in CAMERAS})
    result.update(cross_view_identity=links, per_view=measured)
    tracks=[v for v in measured.values() if v["status"]=="supported"]
    if not tracks or any(l["status"]=="contradicted" for l in links):
        return result
    primary = measured["agentview"]
    # A single external track can be reported as a local hypothesis. L2–L4 require independently
    # supported cross-view identity or concordant 3D tracks in BOTH cameras along the interval.
    agree_both = len(tracks)==2 and np.linalg.norm(np.subtract(tracks[0]["delta_m"],tracks[1]["delta_m"])) <= max(
        .012,max(t["resolution_m"] for t in tracks))
    if len(tracks)==2 and not agree_both:
        result["association"]="contradicted"
        return result
    identities_match = all(l["status"]=="supported" for l in links)
    if not identities_match:
        result["single_view_hypothesis_m"]=(primary if primary["status"]=="supported" else tracks[0])["delta_m"]
        return result
    delta=np.median([v["delta_m"] for v in tracks],axis=0)
    resolution=max(v["resolution_m"] for v in tracks)
    eef0=np.asarray(old["robot"]["eef_position_m"]); eef1=np.asarray(new["robot"]["eef_position_m"])
    travel=eef1-eef0
    err=float(np.linalg.norm(travel-delta))
    magnitude=float(np.linalg.norm(delta))
    closes=all(s["last_gripper_command"] is not None and s["last_gripper_command"]>0 and
               .06<float(s["robot"]["gripper_open_fraction"])<.90 for s in (old,new))
    source_surfaces=camera_points(frames[0]["agentview"],masks[0]["agentview"])
    dest_surfaces=camera_points(frames[1]["agentview"],masks[1]["agentview"])
    near=float(max(np.percentile(np.linalg.norm(surface-eef,axis=1),5)
                   for surface,eef in ((source_surfaces,eef0),(dest_surfaces,eef1))))
    result.update(association="supported",object_displacement_m=delta.tolist(),resolution_m=resolution,
                  co_motion={"eef_delta_m":travel.tolist(),"object_minus_eef_error_m":err,
                             "surface_to_eef_m":near,"closed_with_measured_aperture":closes})
    moved=magnitude > max(.012,2*resolution)
    if moved:
        levels["L3"]=classified("supported","resolved_metric_motion_of_named_visible_surface")
    elif float(np.linalg.norm(travel))>.015:
        levels["L3"]=classified("contradicted","eef_moved_without_resolved_target_motion")
    if (closes and agree_both and moved and near<=.045 and float(np.linalg.norm(travel))>.015
            and err<=max(.008,.30*magnitude) and new["tick"]-old["tick"]>=4):
        levels["L2"]=classified("supported","persistent_closed_contact_and_two_view_object_co_motion")
    elif closes and near<=.045 and np.linalg.norm(travel)>.020 and err>.75*np.linalg.norm(travel):
        levels["L2"]=classified("contradicted","identified_object_did_not_follow_closed_gripper")
    if not goal:
        return result
    goal_masks=[{c:selection(d,f,goal,c) for c in CAMERAS} for f in (old,new)]
    if any(same_object_views(f,m)["status"]!="supported" for f,m in zip(frames,goal_masks)):
        return result
    relation = relation_change(frames,masks,goal_masks,old,new,goal,history,float(np.linalg.norm(delta)),resolution)
    result["relation_evidence"]=relation
    if relation["supported"]:
        levels["L4"]=classified("supported","new_release_and_stable_visible_support_relation")
    return result


def relation_change(frames,targets,goals,old,new,goal,history,object_motion,resolution):
    """Visible support/rim relation at release and after retreat; final public geometry alone cannot prove placement."""
    from scipy.spatial import ConvexHull, QhullError
    regions=[]
    for fr,ta,ga in zip(frames,targets,goals):
        t=camera_points(fr["agentview"],ta["agentview"])
        g=camera_points(fr["agentview"],ga["agentview"])
        if min(len(t),len(g))<18:return {"supported":False,"reason":"limited_visible_surface"}
        # Discard edge outliers and require the bulk of the target footprint to lie inside the support.
        gc=np.median(g[:,:2],axis=0)
        use=g[np.linalg.norm(g[:,:2]-gc,axis=1)<=np.percentile(np.linalg.norm(g[:,:2]-gc,axis=1),96)]
        try:hull=ConvexHull(use[:,:2])
        except QhullError:return {"supported":False,"reason":"degenerate_goal_footprint"}
        dist=t[:,:2]@hull.equations[:,:2].T+hull.equations[:,2]
        inside=float(np.mean(np.max(dist,axis=1)<-.003))
        bottom=float(np.percentile(t[:,2],5)); rim=float(np.percentile(g[:,2],90))
        lower=float(np.percentile(g[:,2],5)); height=float(np.percentile(t[:,2],95)-bottom)
        container=any(k in goal.casefold() for k in ("basket","bowl","box","bin","drawer","caddy"))
        z_ok=(lower-.008<=bottom<=rim-.005 and height>.006) if container else abs(bottom-rim)<=.012
        regions.append({"inside_fraction":inside,"target_low_z":bottom,"goal_top_z":rim,"inside":inside>=.85 and z_ok})
    recently_released=any(h.get("opened") and h.get("before_L2") and h.get("goal")==goal and h.get("target")==old.get("active_target") for h in history)
    prior_transition=any(h.get("relation_transition") and h.get("goal")==goal and h.get("target")==old.get("active_target") for h in history)
    opened=old["last_gripper_command"] is not None and old["last_gripper_command"]<0 and new["last_gripper_command"] is not None and new["last_gripper_command"]<0
    dist=np.linalg.norm(np.subtract(new["robot"]["eef_position_m"],old["robot"]["eef_position_m"]))
    return {"supported":bool(opened and recently_released and prior_transition and all(r["inside"] for r in regions)
                              and dist>=.015 and object_motion<=max(.006,resolution) and new["tick"]-old["tick"]>=4),
            "before":regions[0],"after":regions[1],"relation_transition":not regions[0]["inside"] and regions[1]["inside"]}
