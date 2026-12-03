"""Versioned optional public pixel selection for the four-call Lite interface."""
from __future__ import annotations

import ast
import hashlib
import json
from copy import deepcopy

import cv2
import numpy as np
from PIL import Image

from rua_dualmode.libero.agent_harness.lite_recovery import CAPABILITIES, Measurement, parse_call
from rua_dualmode.libero.recovery.object_progress import CAMERAS, camera_sample, same_object_views, selection


GUIDE=("inspect(target, goal=None, points={'front':[x,y],'wrist':[x,y]}) optionally marks the target in the "
       "current 256x256 public tool views; integers 0..255, x right, y down. Use optional goal_front or "
       "goal_wrist for the named destination. Unspecified views use public semantic localization. "
       "A point is a proposed identity; the tool reports same-tick mask and depth agreement.")
VIEWS={"front":"agentview","wrist":"robot0_eye_in_hand"}


def parse_pixel_call(program):
    if not isinstance(program,str) or not 0<len(program)<=1200:
        raise ValueError("Send one short call")
    try:
        tree=ast.parse(program.strip(),mode="eval")
    except (SyntaxError,ValueError,RecursionError):
        raise ValueError("Send one literal call") from None
    call=tree.body
    if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=="inspect"):
        return parse_call(program)
    marked=[kw for kw in call.keywords if kw.arg=="points"]
    if not marked:
        return parse_call(program)
    if len(marked)!=1 or sum(1 for _ in ast.walk(tree))>85 or not isinstance(marked[0].value,ast.Dict):
        raise ValueError("points requires one literal camera mapping")
    keys=marked[0].value.keys
    if not keys or len(keys)>4 or not all(isinstance(k,ast.Constant) and isinstance(k.value,str) for k in keys):
        raise ValueError("Choose front, wrist, goal_front or goal_wrist")
    names=[k.value for k in keys]
    if len(set(names))!=len(names) or not set(names)<={"front","wrist","goal_front","goal_wrist"}:
        raise ValueError("Use each allowed camera field once")
    try:
        points=ast.literal_eval(marked[0].value)
    except (ValueError,TypeError,SyntaxError,RecursionError):
        raise ValueError("Points must be literal integer pairs") from None
    if not all(isinstance(xy,list) and len(xy)==2 and all(type(n) is int and 0<=n<=255 for n in xy)
               for xy in points.values()):
        raise ValueError("Use integer pixel pairs in [0,255]")
    call.keywords.remove(marked[0])
    name,args=parse_call(ast.unparse(tree))
    if any(k.startswith("goal_") for k in names) and not args["goal"]:
        raise ValueError("Goal pixels require a named goal")
    if args["goal"]==args["target"]:
        raise ValueError("Select distinct source and goal")
    args["points"]=points
    return name,args


def automatic_points(directory,frame,name, *,near_jaws):
    """Transfer an interior measured source-mask pixel to a second simultaneously visible surface.

    This only proposes where to ask SAM again; it never labels an object or a physical effect.
    """
    views={c:camera_sample(directory,frame,c) for c in CAMERAS}
    masks={c:selection(directory,frame,name,c) for c in CAMERAS}
    hand=np.asarray(frame["robot"]["eef_position_m"])
    candidates=[]
    for c,another in ((CAMERAS[0],CAMERAS[1]),(CAMERAS[1],CAMERAS[0])):
        if masks[c] is None:
            continue
        cam=views[c];other=views[another]
        interior=cv2.distanceTransform(masks[c].astype("uint8"),cv2.DIST_L2,3)
        y,x=np.nonzero((interior>=2.)&np.isfinite(cam.depth)&(cam.depth>0.))
        if len(x)<8:
            continue
        rays=np.linalg.solve(cam.intrinsics,np.stack((x,y,np.ones_like(x)))).T
        xyz=(rays*cam.depth[y,x,None])@cam.extrinsics[:3,:3].T+cam.extrinsics[:3,3]
        q=(xyz-other.extrinsics[:3,3])@other.extrinsics[:3,:3]
        projected=q@other.intrinsics.T
        uv=np.rint(projected[:,:2]/np.maximum(.001,q[:,2,None])).astype(int)
        eligible=(q[:,2]>.002)&np.all((uv>=1)&(uv<255),axis=1)
        ids=np.flatnonzero(eligible)
        if not len(ids):
            continue
        xx,yy=uv[ids].T
        metric=np.abs(other.depth[yy,xx]-q[ids,2])
        good=np.isfinite(metric)&(metric<=.008)
        distance=np.linalg.norm(xyz[ids]-hand,axis=1)
        if near_jaws:
            good &= distance<=.075
        ids=ids[good]
        if len(ids)<8:
            continue
        # Prefer inner support with close range/low depth disagreement; no task ID or
        # manually specified location, color, simulation geometry or reward is used.
        scores=interior[y[ids],x[ids]].clip(0,14)-250*metric[good]
        if near_jaws:
            scores-=100*distance[good]
        j=int(np.argmax(scores));k=ids[j]
        points={c:[int(x[k]),int(y[k])],another:[int(uv[k,0]),int(uv[k,1])]}
        candidates.append((float(scores[j]),{
            "front":points["agentview"],"wrist":points["robot0_eye_in_hand"],
            "source_camera":c,"paired_visible_pixels":len(ids),"eef_distance_m":float(np.linalg.norm(xyz[k]-hand)),
            "depth_residual_m":float(metric[good][j]),"basis":"visible_current_semantic_mask_cross_projection"}))
    return max(candidates,key=lambda x:x[0])[1] if candidates else None


def _tracked_pixel(branch,old,current,name,camera):
    """Pose-independent, forward/backward checked sparse RGB feature proposal for a fresh SAM call."""
    mask=selection(branch,old,name,camera)
    if mask is None or not mask.any():
        return None
    gray=[]
    for frame in (old,current):
        im=np.asarray(Image.open(branch/frame["cameras"][camera]["rgb"]).convert("L"))
        gray.append(im)
    inner=cv2.erode(mask.astype("uint8"),np.ones((3,3),np.uint8))
    src=cv2.goodFeaturesToTrack(gray[0],maxCorners=48,qualityLevel=.012,minDistance=3,mask=inner)
    if src is None or len(src)<5:
        return None
    nxt,s1,_=cv2.calcOpticalFlowPyrLK(gray[0],gray[1],src,None,winSize=(17,17),maxLevel=3)
    if nxt is None:return None
    rev,s0,_=cv2.calcOpticalFlowPyrLK(gray[1],gray[0],nxt,None,winSize=(17,17),maxLevel=3)
    if rev is None:return None
    a,b,r=(v.reshape(-1,2) for v in (src,nxt,rev))
    good=s1.ravel().astype(bool)&s0.ravel().astype(bool)&(np.linalg.norm(a-r,axis=1)<.9)
    good &= np.all((b>=1)&(b<=254),axis=1)
    if good.sum()<5:return None
    delta=b[good]-a[good]
    center=np.median(delta,axis=0)
    stable=np.linalg.norm(delta-center,axis=1)<3.
    if stable.sum()<5:return None
    points=b[good][stable]
    median=np.median(points,axis=0)
    return np.rint(points[np.argmin(np.linalg.norm(points-median,axis=1))]).astype(int).tolist()


def _freeze(branch,frame,filename):
    """Copy the selected mask content-addressably; later same-tick choices must not rewrite a proof."""
    doc=deepcopy(frame)
    for parts in doc["selections"].values():
        for selected in parts.values():
            if selected.get("mask"):
                blob=(branch/selected["mask"]).read_bytes()
                dest=branch/"pixel_masks"/(hashlib.sha256(blob).hexdigest()+".png")
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():dest.write_bytes(blob)
                selected["mask"]=str(dest.relative_to(branch))
    filename.parent.mkdir(parents=True,exist_ok=True)
    with filename.open("x") as f:json.dump(doc,f,allow_nan=False)
    return doc


class PhysicalPixelMixin:
    capabilities=CAPABILITIES|{"mark_point"}
    parse_program=staticmethod(parse_pixel_call)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._explicit={}
        self._point_tracks={}
        self._pixel_before=None
        self._pixel_after={}

    def _evidence_path(self,tag):
        return self.directory/"pixel_selections"/f"decision-{len(self.receipts):03d}-{tag}.json"

    def capture_decision(self,index):
        ref=super().capture_decision(index)
        path=self.directory/"pixel_selections"/f"decision-{index:03d}-before.json"
        if not path.exists():
            _freeze(self.directory,self.frames[self.tick],path)
        return ref

    def _correct(self,operation,target=None,parameters=None,max_steps=None):
        self._tool("observe")
        path=self._evidence_path("motion-start")
        frozen=_freeze(self.directory,self.frames[self.tick],path)
        result=super()._correct(operation,target,parameters,max_steps)
        self.previous_physical_frame=frozen
        self._pixel_before=path
        return result

    def _inspect(self,target,goal=None,points=None):
        marks={}
        names=set()
        for key,xy in (points or {}).items():
            is_goal=key.startswith("goal_")
            camera=VIEWS[key.removeprefix("goal_")]
            label=goal if is_goal else target
            names.add(label)
            marks[label,camera]=xy
            self._measurement_cache.pop((self.tick,label,camera),None)
        self._explicit=marks
        try:
            ok,value,error=super()._inspect(target,goal)
        finally:
            self._explicit={}
        frame=self.frames[self.tick]
        closed=frame["last_gripper_command"] is not None and frame["last_gripper_command"]>0
        value["pixel_candidates"]={key:candidate for key,label in (("target",target),("goal",goal))
                                  if label and (candidate:=automatic_points(self.directory,frame,label,
                                                                            near_jaws=closed and key=="target"))}
        if marks:
            _freeze(self.directory,frame,self._evidence_path("inspection"))
        return ok,value,error

    def _tool(self,name,args=None):
        if name=="point" and args:
            prompt=args.get("prompt")
            camera=args.get("camera_name")
            xy=self._explicit.get((prompt,camera))
            if xy is None and prompt in self._point_tracks:
                old=self._point_tracks[prompt]
                if old["tick"]<self.tick:
                    xy=_tracked_pixel(self.directory,old,self.frames[self.tick],prompt,camera)
            if xy is not None:
                request={"observation_handle":args["observation_handle"],"camera_name":camera,
                         "x_norm":xy[0]/255,"y_norm":xy[1]/255,"label":prompt,"granularity":"object"}
                return super()._tool("mark_point",request)
        return super()._tool(name,args)

    def _locate(self,name,observation,camera="agentview"):
        first=super()._locate(name,observation,camera)
        if not any(label==name for label,_ in self._explicit) and name not in self._point_tracks:
            return first
        frame=self.frames[self.tick]
        views={c:camera_sample(self.directory,frame,c) for c in CAMERAS}
        masks={c:selection(self.directory,frame,name,c) for c in CAMERAS}
        proof=same_object_views(views,masks)
        available=[self._measurement_cache.get((self.tick,name,c)) for c in CAMERAS]
        eligible=[m for m in available if m is not None and m.detection and m.public.get("valid") and
                  "no_mask_at_selected_pixel" not in m.public.get("quality_flags",[])]
        if len(eligible)!=2 or proof["status"]!="supported":
            return Measurement(self.tick,{**first.public,"valid":False,"position_m":None,"center_m":None,
                        "quality_flags":[*first.public.get("quality_flags",[]),"pixel_identity_unconfirmed"],
                        "pixel_agreement":proof,"identity":"unverified_clicked_region"})
        best=max(eligible,key=lambda m:int(masks[m.public["camera"]].sum()))
        public={**best.public,"identity":"dual_view_region_hypothesis","pixel_agreement":proof,
                "selection_mode":"public_pixel","source_tick":self.tick}
        self._point_tracks[name]=frame
        return Measurement(self.tick,public,best.detection)

    def _verify(self,target=None,expected_effect=None):
        ok,value,error=super()._verify(target,expected_effect)
        compact=value.get("physical_progress")
        if compact and self._pixel_before:
            path=self.directory/compact["evidence_file"]
            data=json.loads(path.read_text())
            if "immutable_frames" not in data:
                current=self._evidence_path("motion-end")
                _freeze(self.directory,self.frames[self.tick],current)
                data["immutable_frames"]={"before":str(self._pixel_before.relative_to(self.directory)),
                                          "after":str(current.relative_to(self.directory))}
                path.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
        return ok,value,error
