"""A mask centred optical-flow search for long native transport; metric observations stay unmodified."""
from types import SimpleNamespace

import cv2
import numpy as np

from rua_dualmode.libero.recovery.object_progress import surface_track


def geometry_shift(sample, mask, offset):
    """Shift actual pixels by an integer and shift the optical principal point by the same amount."""
    h,w=mask.shape
    dx,dy=(int(v) for v in offset)
    matrix=np.float32([[1,0,dx],[0,1,dy]])
    kk=sample.intrinsics.copy()
    kk[:2,2]+=np.array([dx,dy])
    def shift(image):
        return cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    return SimpleNamespace(image=shift(sample.image),depth=shift(sample.depth),intrinsics=kk,extrinsics=sample.extrinsics),shift(mask.astype(np.uint8)).astype(bool)


def measured_patches(first,latest,pairs,old_mask,new_mask):
    scores=[]
    for row in pairs:
        source=np.rint(row["source_pixel_xy"]).astype(int)
        dest=np.rint(row["current_pixel_xy"]).astype(int)
        if any(np.any(pt<3) or np.any(pt>=np.array(old_mask.shape[::-1])-3) for pt in (source,dest)):continue
        def patch(x,point):
            col,row=point
            return x[row-3:row+4,col-3:col+4]
        good=patch(old_mask,source)&patch(new_mask,dest)
        if not good[3,3] or good.sum()<23:continue
        a,b=patch(first.image,source)[good].astype(float),patch(latest.image,dest)[good].astype(float)
        # Remove a constant lighting offset per channel. Distinct edges must remain in BOTH patches.
        a-=np.mean(a,axis=0);b-=np.mean(b,axis=0)
        scale=np.linalg.norm(a)*np.linalg.norm(b)
        if min(np.sqrt(np.mean(a*a)),np.sqrt(np.mean(b*b)))<4 or scale<=1e-5:continue
        scores.append(float(np.sum(a*b)/scale))
    return scores


def mask_center_track(first, latest, old_mask, new_mask):
    regular=surface_track(first,latest,old_mask,new_mask)
    if (regular["status"]=="supported" or regular.get("association")=="contradicted"
            or old_mask is None or new_mask is None or min(old_mask.sum(),new_mask.sum())<36):
        return regular
    def center(m):
        y,x=np.nonzero(m)
        return np.rint([np.median(x),np.median(y)]).astype(int)
    offset=center(old_mask)-center(new_mask)
    if np.linalg.norm(offset)<4:return regular
    shifted,mask=geometry_shift(latest,new_mask,offset)
    forward=surface_track(first,shifted,old_mask,mask)
    if forward["status"]!="supported":return regular
    reverse=surface_track(shifted,first,mask,old_mask)
    if reverse["status"]!="supported" or np.linalg.norm(np.add(forward["delta_m"],reverse["delta_m"]))>min(forward["resolution_m"],reverse["resolution_m"]):
        return regular
    from captain_harness.adapters.capx.visual_tracking import track_rgbd
    raw=track_rgbd(first,shifted,old_mask,target_mask=mask)
    scores=measured_patches(first,shifted,raw.get("matched_public_features",()),old_mask,mask)
    good=sum(s>=.75 for s in scores)
    if good<6 or good<.75*len(scores):
        return {**regular,"template_candidate":"rejected_by_local_texture","texture_matches":good,
                "template_offset_px":offset.tolist(),"available_texture_patches":len(scores)}
    return {**forward,"reason":"independent_named_masks_seeded_bidirectional_flow_and_color_patch_check",
            "template_offset_px":offset.tolist(),"reverse_delta_m":reverse["delta_m"],
            "texture_matches":good,"available_texture_patches":len(scores),
            "median_patch_correlation":float(np.median(scores))}


def _patches(frame,mask):
    """Fully interior 5x5 RGB descriptors; exclude silhouette and gripper/background transitions."""
    from numpy.lib.stride_tricks import sliding_window_view
    m=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    m[:2]=m[-2:]=False
    m[:,:2]=m[:,-2:]=False
    y,x=np.nonzero(m)
    if not len(x):return None
    if len(x)>3500:
        picks=np.linspace(0,len(x)-1,3500,dtype=int)
        y,x=y[picks],x[picks]
    h=sliding_window_view(frame.image,(5,5),axis=(0,1))[y-2,x-2].reshape(-1,3,25).astype(np.float32)
    mean=h.mean(axis=2)
    centered=(h-mean[:,:,None]).reshape(-1,75)
    norm=np.linalg.norm(centered,axis=1)
    use=norm>=np.sqrt(75)*4
    if np.sum(use)<6:return None
    return np.stack([x[use],y[use]],axis=1), centered[use]/norm[use,None],mean[use]


def distinctive_patches(first,latest,old_mask,new_mask):
    a=_patches(first,old_mask)
    b=_patches(latest,new_mask)
    if a is None or b is None:return None
    source,ad,ac=a
    dest,bd,bc=b
    ncc=ad@bd.T
    # Reject color-inconsistent pairs before mutual nearest neighbor matching.
    for c in range(3):
        ncc[np.abs(ac[:,c,None]-bc[None,:,c])>24.]=-2.
    ib=ncc.argmax(axis=1)
    ia=ncc.argmax(axis=0)
    strengths=ncc[np.arange(len(source)),ib]
    pairs=[]
    for i in np.argsort(strengths)[::-1]:
        j=ib[i]
        if strengths[i]<.82:break
        if ia[j]!=i:continue
        if any(min(np.linalg.norm(source[i]-source[p]),np.linalg.norm(dest[j]-dest[q]))<4 for p,q in pairs):continue
        distant_b=np.linalg.norm(dest-dest[j],axis=1)>=4
        distant_a=np.linalg.norm(source-source[i],axis=1)>=4
        if not distant_a.any() or not distant_b.any():continue
        if strengths[i]-max(ncc[i,distant_b].max(),ncc[distant_a,j].max())<.075:continue
        pairs.append((i,j))
        if len(pairs)>=80:break
    if len(pairs)<6:return None
    return source[[p for p,q in pairs]], dest[[q for p,q in pairs]], [float(strengths[p]) for p,q in pairs]


def metric_patch_track(first,latest,old_mask,new_mask):
    regular=mask_center_track(first,latest,old_mask,new_mask)
    if (regular["status"]=="supported" or regular.get("association")=="contradicted"
            or old_mask is None or new_mask is None):return regular
    measured=distinctive_patches(first,latest,old_mask,new_mask)
    if measured is None:return regular
    p,q,ncc=measured
    def lift(cam,xy):
        z=cam.depth[xy[:,1],xy[:,0]]
        ray=np.linalg.solve(cam.intrinsics,np.c_[xy,np.ones(len(xy))].T).T
        return (ray*z[:,None]) @ cam.extrinsics[:3,:3].T+cam.extrinsics[:3,3]
    orig,now=lift(first,p),lift(latest,q)
    finite=np.isfinite(orig).all(axis=1)&np.isfinite(now).all(axis=1)
    vectors=now-orig
    if finite.sum()<6:return regular
    delta=np.median(vectors[finite],axis=0)
    deviation=np.linalg.norm(vectors-delta,axis=1)
    spread=float(np.median(deviation[finite]))
    use=finite&(deviation<=max(.003,3.0*spread))
    area=min(float(cv2.contourArea(cv2.convexHull(x[use].astype(np.float32)))) for x in (p,q)) if use.sum()>=3 else 0.
    if use.sum()<6 or use.mean()<.8 or spread>.010 or area<15:return regular
    delta=np.median(vectors[use],axis=0)
    footprints=[float(np.median(cam.depth[xy[use,1],xy[use,0]]))/cam.intrinsics[0,0] for cam,xy in ((first,p),(latest,q))]
    return {"status":"supported","reason":"mutually_unique_interior_rgb_patches_and_metric_depth",
            "tracked_points":int(use.sum()),"delta_m":delta.tolist(),"spread_m":spread,
            "resolution_m":max(.006,2.5*max(footprints),3*spread),"feature_area_px2":area,
            "ratio_in_new_mask":1.,"old_feature_center_m":np.median(orig[use],axis=0).tolist(),
            "new_feature_center_m":np.median(now[use],axis=0).tolist(),"old_pixel_xy":p[use].tolist(),
            "new_pixel_xy":q[use].tolist(),"patch_ncc":[s for s,ok in zip(ncc,use) if ok]}
