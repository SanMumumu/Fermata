"""Bind blinded target regions on public frames to an exact physical interval for SFT admission."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from rua_dualmode.libero.recovery.object_progress import CAMERAS
from rua_dualmode.libero.recovery.physical_evidence import load_record, sensor_frames


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(mask,xy):
    x,y=xy
    if not (0<=x<mask.shape[1] and 0<=y<mask.shape[0]):return False
    return bool(mask[y,x])


def judge(frame_dir, rows, checks, name):
    """Review images independently, before revealing the detector masks or final outcomes."""
    seen_views=set()
    phases=set()
    for c in checks:
        phase,camera=c["phase"],c["camera"]
        if phase not in ("before","after") or camera not in CAMERAS:raise ValueError("Invalid review phase or view")
        fr=rows[phase]
        rgb=frame_dir/fr["cameras"][camera]["rgb"]
        if c["sha256"]!=sha(rgb):raise ValueError("Blinded annotation image digest mismatch")
        if c.get("ambiguous"):continue
        region=c.get("box_xyxy")
        mark=c.get("inside_click")
        if (not isinstance(region,list) or len(region)!=4 or not isinstance(mark,list) or len(mark)!=2
            or not all(type(x)is int and 0<=x<256 for x in region+mark)
            or not region[0]<=mark[0]<=region[2] or not region[1]<=mark[1]<=region[3]):
            raise ValueError("Review requires a visible box and an independent interior point")
        selected=fr["selections"].get(name,{}).get(camera,{})
        if not selected.get("mask"):continue
        mask=np.asarray(Image.open(frame_dir/selected["mask"]))>0
        crop=mask[region[1]:region[3]+1,region[0]:region[2]+1]
        fraction=float(crop.sum()/max(1,mask.sum()))
        if not inside(mask,mark) and fraction<.15:return "contradicted"
        if not inside(mask,mark) or fraction<.75:continue
        seen_views.add(camera)
        phases.add(phase)
    return "supported" if len(phases)==2 and "agentview" in seen_views else "unknown"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",type=Path,required=True)
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--index",type=int,help="Zero-based row of an actual release-track-from JSON proof list")
    p.add_argument("--annotations",type=Path)
    args=p.parse_args()
    arm=args.arm.resolve(); proof=args.proof.resolve()
    if arm not in proof.parents:raise ValueError("Expected a proof inside this arm")
    info,identity=load_record(proof,args.index)
    fs,endpoints=sensor_frames(arm,info,proof,args.index)
    binding={} if args.index is None else {"source_file_sha256":sha(proof),"source_index":args.index,"endpoint_files":endpoints}
    if not args.annotations:
        args.out.mkdir(exist_ok=False,parents=True)
        sheet=Image.new("RGB",(512,552),"white")
        pen=ImageDraw.Draw(sheet);template=[]
        for i,phase in enumerate(("before","after")):
            for j,cam in enumerate(CAMERAS):
                path=arm/fs[phase]["cameras"][cam]["rgb"]
                sheet.paste(Image.open(path),(j*256,i*276+20))
                pen.text((j*256+4,i*276),phase+" "+cam+" | "+str(info["target"]),fill="black")
                template.append({"phase":phase,"camera":cam,"sha256":sha(path),"ambiguous":True})
        sheet.save(args.out/"unmarked.png")
        with (arm/"lite_decisions.jsonl").open() as decisions:
            instruction=json.loads(next(decisions))["instruction"]
        # Only the real public task, unmarked camera images and selected name enter this template.
        # The recipient supplies an independent role judgment and marks ambiguous views explicitly.
        (args.out/"template.json").write_text(json.dumps({"reviewer":None,"instruction":instruction,
             "target":info["target"],"goal":info.get("goal"),"proof_sha256":identity,**binding,
             "task_relevance":"unknown","rationale":"","checks":template,
             "goal_checks":list(template) if info.get("goal") else []},indent=2))
        return
    note=json.loads(args.annotations.read_text())
    if not note.get("reviewer") or note["target"]!=info["target"] or note["proof_sha256"]!=identity or any(note.get(k)!=v for k,v in binding.items()):
        raise ValueError("Unbound identity annotation")
    verdict=judge(arm,fs,note["checks"],info["target"])
    goal_verdict=judge(arm,fs,note.get("goal_checks",[]),info["goal"]) if info.get("goal") else "unknown"
    eligible=[k for k,v in info["levels"].items() if v["status"]=="supported"
              and verdict=="supported" and (k!="L4" or goal_verdict=="supported")]
    with args.out.open("x") as f:json.dump({"proof_sha256":identity,**binding,"annotation_sha256":sha(args.annotations),
        "reviewer":note["reviewer"],"semantic_target":verdict,"semantic_goal":goal_verdict,"eligible_levels":eligible},
        f,indent=2)


if __name__=="__main__":main()
