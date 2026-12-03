"""Public evidence of an ACT-held object, acquired before a recovery decision."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from rua_dualmode.libero.agent_harness.physical_progress import PhysicalReleaseRecovery, _save
from rua_dualmode.libero.agent_harness.physical_teacher import task_targets
from rua_dualmode.libero.agent_harness.physical_teacher_reground import _held_query
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint
from rua_dualmode.libero.recovery.object_progress import evidence
from rua_dualmode.router.array_digest import digest
from rua_dualmode.libero.state_forking.libero_plus import preserved_rng


def task_names(instruction):
    semantic=re.split(r"\s+(?:add(?:ed)?|remove(?:d)?|sample|level)\s*[_-]?\s*\d+\b",
                      instruction.lower().replace("_"," "),maxsplit=1)[0]
    names,goal=task_targets(semantic)
    return list(dict.fromkeys(names+[_held_query(n) for n in names]))[:4],goal


def candidates(fork):
    tick=int(fork.name)
    available=sorted(int(p.name) for p in fork.parent.iterdir() if p.is_dir() and p.name.isdigit()
                     and 8<=tick-int(p.name)<=64 and (p/"fork.sha256").is_file())
    if not available:return []
    # Short spacing helps texture correspondences; a second, older registration
    # supplies motion when the robot was nearly still over the most recent chunk.
    return sorted({available[-1], min(available,key=lambda t:abs(t-(tick-24))) })


def measured_frame(world,directory,permit,names,goal):
    """Capture a separate read-only sensor session at the current control boundary."""
    if not names:return None
    current=len(world.history)
    session=PhysicalReleaseRecovery(world,directory,permit,scope="fork",control_steps=32,program_calls=8,suffix_steps=8)
    try:
        frame=session._tool("observe")
        if not frame.get("success"):return None
        handle=frame["value"]
        for name in dict.fromkeys(n for n in [*names,goal] if n):
            session._locate(name,handle)
        result=deepcopy(session.frames[current])
        _save(session._frame_dir()/"frame.json",result)
        if len(world.history)!=current:
            raise RuntimeError("Public prefix sensor changed the native control history")
        return result
    finally:
        session.close()


def relative_frame(frame, source, branch):
    result=deepcopy(frame)
    prefix=source.relative_to(branch)
    for camera in result["cameras"].values():
        for field in ("rgb","depth"):
            camera[field]=str(prefix/camera[field])
    for named in result["selections"].values():
        for s in named.values():
            if s["mask"]:s["mask"]=str(prefix/s["mask"])
    return result


def check_anchor(world,anchor):
    """Authenticate the entire earlier archived host, public history, RNG and actions."""
    meta=json.loads((anchor/"fork.json").read_text())
    if fingerprint(meta)!=(anchor/"fork.sha256").read_text() or meta["step"]!=len(world.history):
        raise ValueError("Unverified native prefix snapshot")
    if (meta["context"]["identity"]!=world.spec.identity
            or digest(np.asarray(world.history,dtype=np.float32).reshape(-1,7))!=meta["causal_history_sha256"]
            or hashlib.sha256(world.model_xml()).hexdigest()!=meta["model_xml_sha256"]):
        raise ValueError("Native prefix dynamics or generator state differs")
    allowed={"env/_obs_cache/agentview_image","env/_obs_cache/robot0_eye_in_hand_image",
             "observable/agentview_image/_current_observed_value","observable/robot0_eye_in_hand_image/_current_observed_value"}
    differences={}
    groups=[(world.host(),"host.npz","host_signatures",allowed),(world.public(),"public.npz","public_signatures",{"agentview","wrist"}),
            (world.public_history(),"prior_decision_views.npz","past_view_signatures",{"agentview","wrist"})]
    for values,file,field,allow in groups:
        if set(values)!=set(meta[field]):
            raise ValueError("Different native prefix field set")
        with np.load(anchor/file,allow_pickle=False) as stored:
            if set(stored.files)!=set(values):
                raise ValueError("Damaged native prefix inventory")
            for key,val in values.items():
                old=stored[key]
                if digest(old)!=meta[field][key] or old.shape!=val.shape or old.dtype!=val.dtype:
                    raise ValueError("Damaged native prefix array or type: "+key)
                if np.array_equal(old,val):continue
                if key not in allow or old.dtype!=np.uint8:
                    raise ValueError("Different native prefix field: "+key)
                lsb=int(np.max(np.abs(old.astype(np.int16)-val.astype(np.int16))))
                if lsb>1:raise ValueError("Native prefix RGB exceeds audited renderer tolerance")
                differences[field+"/"+key]=lsb
    return {"archive":str(anchor.resolve()),"digest":fingerprint(meta),"tick":meta["step"],
            "host_and_rng_exact":True,"renderer_differences":differences}


def attach_native_sensors(world, fork, branch, permit):
    anchors=candidates(fork)
    world.native_source_frames=[]
    if not anchors:return world
    trace={}
    with (fork.parents[1]/"episode.jsonl").open() as f:
        for line in f:
            # Record only the already-observed boundary hashes before the fork.
            if '"boundary_tick"' not in line:continue
            r=json.loads(line)
            if r["boundary_tick"]>int(fork.name):break
            trace[r["boundary_tick"]]=r["physics_key"]
    original=world.on_tick
    entry=int(fork.name)
    names,goal=task_names(world.observation().instruction)
    state={"verified_physics_boundaries":[],"samples":[]}
    output=branch/"native-prefix"
    output.mkdir()
    def observe(w,action):
        if original:original(w,action)
        t=len(w.history)
        if t in trace:
            if trace[t]!=w.physics_key():
                raise ValueError("Native prefix physics hash differs at "+str(t))
            state["verified_physics_boundaries"].append(t)
        if t in anchors:
            info=check_anchor(w,fork.parent/str(t))
            start=time.monotonic()
            d=output/f"t{t:06d}"
            d.mkdir()
            before=w.deadline
            try:
                w.deadline=min(before,start+240)
                with preserved_rng():
                    fr=measured_frame(w,d,permit,names,goal)
            finally:
                w.deadline=before
            info["sensor_wall_s"]=time.monotonic()-start
            info["source"]="actual_native_controls_before_handoff"
            if fr is not None:
                world.native_source_frames.append(relative_frame(fr,d,branch))
            info["observed"]=fr is not None
            state["samples"].append(info)
        if t==entry:
            w.on_tick=original
            if not all(t in state["verified_physics_boundaries"] for t in range(8,entry+1,8)):
                raise ValueError("Missing original prefix boundary hash")
            _save(output/"replay.json",state)
    world.on_tick=observe
    return world


class NativePrefixRecovery(PhysicalReleaseRecovery):
    """Expose verified native history and sample the first few ticks of actual jaw opening."""
    def __init__(self,world,directory,permit,scope="fork",**kwargs):
        super().__init__(world,directory,permit,scope=scope,**kwargs)
        self._prefix_permit=permit
        self.entry_tick=self.tick
        self.native_proofs={}
        self.release_samples=[]
        self.released_target=None

    def _inspect(self,target,goal=None):
        ok,value,error=super()._inspect(target,goal)
        if self.tick!=self.entry_tick:return ok,value,error
        if target not in self.native_proofs:
            current=self.frames[self.tick]
            proofs=[]
            for before in getattr(self.world,"native_source_frames",[]):
                first=before["tick"]
                prior=np.asarray(self.world.history[first:self.tick])
                continuous=bool(len(prior) and np.all(prior[:,-1]>0))
                test=self._public_evidence(before,current,target,goal)
                test.update(source="native_ACT_before_handoff",continuous_closed_command=continuous)
                if not continuous:
                    test["levels"]["L2"]={"status":"unknown","reason":"native_jaw_command_not_continuously_closed"}
                proofs.append(test)
            _save(self._frame_dir()/("native-before-"+hashlib.sha256(target.encode()).hexdigest()[:20]+".json"),proofs)
            selected=next((x for x in reversed(proofs) if x["levels"]["L2"]["status"]=="supported"),None)
            self.native_proofs[target]={
                "source":"native_ACT_before_handoff","target":target,"goal":goal,
                "status":"supported" if selected else "unknown","before_tick":selected["before_tick"] if selected else None,
                "after_tick":self.tick,"object_displacement_m":selected["object_displacement_m"] if selected else None}
            if selected:
                self.progress_history.append({"source":"native_ACT_before_handoff","target":target,"goal":goal,
                      "before_L2":True,"opened":False,"relation_transition":False,"grasp_contradicted":False,
                      "before_tick":selected["before_tick"],"after_tick":self.tick})
        value["native_grasp"]=self.native_proofs[target]
        return ok,value,error

    def _correct(self,operation,target=None,parameters=None,max_steps=None):
        name=target or self.active_target
        if operation!="gripper" or (parameters or {}).get("command")!="open" or not name:
            return super()._correct(operation,target,parameters,max_steps)
        start=self.tick
        self.release_samples=[]
        self.released_target=name
        original=self.world.on_tick
        # Select a semantic object before release. The same name remains the referent
        # as the jaws open; no pose, host label or eventual outcome is consulted.
        semantic=re.sub(r"^the (.+) directly between the two robot fingers$",r"\1",name)
        probes=list(dict.fromkeys([name,semantic]))
        current_obs=self._tool("observe")["value"]
        for n in probes:self._locate(n,current_obs)
        def capture(w,action):
            if original:original(w,action)
            if self.tick-start not in (4,8,12,20,32):return
            d=self.directory/"release-samples"/f"t{self.tick:06d}"
            d.mkdir(parents=True,exist_ok=True)
            with preserved_rng():
                fr=measured_frame(w,d,self._prefix_permit,probes,self.physical_goal)
            if fr is not None:
                self.release_samples.append(relative_frame(fr,d,self.directory))
        self.world.on_tick=capture
        try:return super()._correct(operation,target,parameters,max_steps)
        finally:self.world.on_tick=original

    def _verify(self,target=None,expected_effect=None):
        ok,value,error=super()._verify(target,expected_effect)
        if not self.release_samples or not self.previous_physical_frame or self.released_target!=target:
            return ok,value,error
        if not ok:return ok,value,error
        before=self.previous_physical_frame
        if not all(before["tick"]<f["tick"]<=self.tick for f in self.release_samples):
            return ok,value,error
        semantic=re.sub(r"^the (.+) directly between the two robot fingers$",r"\1",target)
        probes=list(dict.fromkeys([target,semantic]))
        handle=self._tool("observe")["value"]
        for n in probes:self._locate(n,handle)
        chain=[before,*[f for f in self.release_samples if f["tick"]<self.tick],self.frames[self.tick]]
        records=[]
        for name in probes:
            for prev,latest in zip(chain,chain[1:]):
                test=self._public_evidence(prev,latest,name,self.physical_goal,self.progress_history)
                test.update(source="real_opening_interval",name_source="semantic" if name==semantic else "relational")
                records.append(test)
        path=self._frame_dir()/f"release-track-from-{before['tick']:06d}.json"
        _save(path,records)
        # Only the originally selected name can certify an option label. A renamed
        # object carries its own evidence and is kept as a diagnostic hypothesis.
        verified=[e for e in records if e["target"]==target and e["levels"]["L3"]["status"]=="supported"]
        value["opening_track"]={"target":target,"intervals":len(chain)-1,"L3":"supported" if verified else "unknown",
                    "source":"actual_opening_steps","ticks":[f["tick"] for f in chain],"evidence_file":str(path.relative_to(self.directory))}
        transitions=[r for r in records if r["target"]==target and r.get("relation_evidence",{}).get("relation_transition")]
        if transitions and self.progress_history and self.progress_history[-1]["opened"] and self.progress_history[-1]["before_L2"]:
            self.progress_history[-1]["relation_transition"]=True
            self.progress_history[-1]["transition_evidence_file"]=str(path.relative_to(self.directory))
        if verified:
            value["opening_track"]["supported_interval"]=[verified[0]["before_tick"],verified[0]["after_tick"]]
        return ok,value,error



class NativePrefixPatchRecovery(NativePrefixRecovery):
    """Independently match distinctive object-interior texture in both calibrated RGB-D cameras."""

    def _public_evidence(self,before,current,name,goal=None,history=()):
        from rua_dualmode.libero.recovery.prefix_tracks import metric_patch_track
        proof=evidence(self.directory,before,current,name,goal,history,track=metric_patch_track)
        proof["tracker"]="metric-interior-bidirectional-patches-v1"
        return proof
