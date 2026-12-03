"""Enroll contact/transport/release landmarks from the existing native corpus before physical-v2 interventions."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rua_dualmode.libero.state_forking.libero_plus import split_for

SEED = "physical-recovery-v2-20261121"
PRIORITY = ("Camera","Robot","Layout","Sensor Noise")


def rank(*parts):
    return hashlib.sha256(json.dumps([SEED,*parts],separators=(",",":")).encode()).hexdigest()


def write(path, data):
    with path.open("x") as out:
        json.dump(data,out,indent=2,allow_nan=False)


def landmarks(row):
    with (Path(row["directory"])/"episode.jsonl").open() as f:
        actions = [r for line in f if "action" in (r:=json.loads(line))]
    if len(actions)!=int(row["ticks"]):raise ValueError("Incomplete recorded episode")
    q=np.array([r["proprio"] for r in actions])
    u=np.array([r["action"] for r in actions])
    width=np.abs(q[:,6]-q[:,7])
    first=min(8, len(actions)-1)
    # Discrepancies are scheduling proxies. Target identity, actual possession or dropping
    # is only labelled by independent RGB-D evidence at the resulting live state.
    options=[]
    for t in range(16,len(actions)-9,8):
        previous=u[t-9:t-1,6]
        tail=u[t-8:t,6]
        past=q[t-9,:3]; xyz=q[t-1,:3]
        dz=float(xyz[2]-past[2])
        lateral=float(np.linalg.norm(xyz[:2]-past[:2]))
        aperture=float(width[t-1])
        near_close=np.any(np.diff(u[max(0,t-17):t,6])>1)
        close=float(np.mean(tail>0))
        holds=close>=.75 and .007<aperture<.065
        retry=close>=.75 and aperture<=.012
        opening=np.any(np.diff(u[t-9:t,6])<-1)
        # Measured arm transport while the measured aperture remains nonempty is
        # an opportunity to test grasp, not evidence that any named object moved.
        stages=[]
        if near_close:stages.append(("contact_grasp","close_transition",float(.06-abs(aperture-.027))))
        if holds:stages.append(("transport","loaded_lift_candidate",min(.08,max(0.,dz))+min(.06,lateral)+.015))
        if retry:stages.append(("contact_grasp","empty_close_candidate",min(.05,abs(dz))+.012-aperture))
        if opening:stages.append(("placement","release_transition",lateral+.04))
        for stage,reason,score in stages:
            options.append(dict(tick=t,stage=stage,proposal=reason,score=round(score,8),width_m=aperture,
                                eef_dz_8_m=dz,eef_lateral_8_m=lateral,closed_command_fraction=close))
    chosen=[]
    def pick(reason):
        part=sorted([v for v in options if v["proposal"]==reason],
                    key=lambda v:(-v["score"],rank(row["instance"],reason,v["tick"])))
        for v in part:
            if all(abs(v["tick"]-old["tick"])>=16 for old in chosen):
                chosen.append(v);return
    for name in ("loaded_lift_candidate","close_transition","release_transition","empty_close_candidate"):pick(name)
    if not chosen and len(actions)>24:
        t=8*(min(64,max(8,len(actions)//3))//8)
        chosen.append(dict(tick=t,stage="recovery_boundary",proposal="no_distinct_gripper_transition",
                           width_m=float(width[t-1]),eef_dz_8_m=float(q[t-1,2]-q[max(0,t-9),2])))
    return chosen


def select_rows(rows,split):
    groups=defaultdict(list)
    for r in rows:
        if r["split"]==split:groups[(r["suite"],r["base_task"])].append(r)
    result=[]
    for key,pool in sorted(groups.items()):
        # Primarily failure-enriched; successful native starts measure interference.
        for i,want_success in enumerate([False,False,True] if split=="train" else [False,False,True,False]):
            cat=PRIORITY[(i+int(rank(key)[:8],16))%4]
            eligible=[r for r in pool if (r["success"]=="True")==want_success]
            if not eligible:continue
            def ordering(r):
                high=r['difficulty'] in {'4','5'}
                return (not (r['category']==cat and high),r["category"]!=cat,not (r['category'] in PRIORITY and high),
                        rank("dev-train",i,r["instance"]))
            r=min(eligible,key=ordering);pool.remove(r)
            result.append((i,r))
    return result


def public_row(row):
    return {k:row[k] for k in ("instance","suite","base_task","category","subtype","difficulty","split","directory")}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prior-study",type=Path,required=True)
    args=p.parse_args(); root=args.out
    with args.index.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==len({r["instance"] for r in rows})==10030 and sum(r["success"]=="False" for r in rows)==2465
    assert all(split_for(r["suite"],r["base_task"])==r["split"] for r in rows)
    # Read identities only from prior rosters, so no held-out candidate scores enter selection.
    excluded={"libero_10/967"}
    for f in [args.prior_study/"cohort.json",args.prior_study/"approach/cohort.json"]:
        excluded.update(r["instance"] for r in json.loads(f.read_text())["selected"])
    prior=json.loads((args.prior_study/"sealed-test.json").read_text())
    for key in ("natural_from_reset","failure_enriched"):excluded.update(r["instance"] for r in prior[key])
    fresh=[r for r in rows if r["instance"] not in excluded]
    natural=sorted([r for r in fresh if r["split"]=="test"],key=lambda r:rank("natural",r["instance"]))[:40]
    used={r["instance"] for r in natural}
    hard=sorted([r for r in fresh if r["split"]=="test" and r["success"]=="False" and r['difficulty'] in {'4','5'}
                 and r["category"] in PRIORITY and r["instance"] not in used],key=lambda r:rank("hard",r["instance"]))[:40]
    test={"natural":[public_row(r) for r in natural],"enriched":[public_row(r) for r in hard],
          "boundary_rule":"natural uses one of 32,64,96 selected by independent hash modulo three; enriched uses the first eligible held-contact landmark in landmarks(), otherwise the first eligible boundary. Terminal-before-landmark is retained."}
    write(root/"sealed-roster.json",test)
    enrolled=[]
    for i,r in select_rows(fresh,"train")+select_rows(fresh,"dev"):
        marks=landmarks(r)[:3]
        enrolled.append({**public_row(r),"round":i,"b0_success":r["success"]=="True","boundaries":marks})
    write(root/"study-cohort.json",{"seed":SEED,"b0_index_sha256":hashlib.sha256(args.index.read_bytes()).hexdigest(),"split_rule":"-".join(("plus", "base", "task", "v1")),
         "excluded_previous_episode_ids":len(excluded),"sealed_roster_sha256":hashlib.sha256((root/"sealed-roster.json").read_bytes()).hexdigest(),"selected":enrolled})
    write(root/"capture-boundaries.json",{r["instance"]:[{"tick":b["tick"],"stage":b["stage"]} for b in r["boundaries"]] for r in enrolled})
    # Fixed development panel: two independent instances per task (hard/normal), plus one train instance per original.
    panel=[]
    for r in enrolled:
        if r["boundaries"] and ((r["split"]=="dev" and r["round"] in (0,2)) or (r["split"]=="train" and r["round"]==0)):
            panel.append({**public_row(r),"boundary":r["boundaries"][0]})
    write(root/"development-panel.json",{"seed":SEED,"cases":panel,"unit":"one independent episode per selected original-task/round"})
    print("enrolled episodes",Counter(r["split"] for r in enrolled),"physical opportunities",Counter(b['proposal'] for r in enrolled for b in r['boundaries']),"panel",len(panel))

if __name__=="__main__":main()
