"""Identify recorded before/after sensors without substituting mutable same-tick selections."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_record(path, index=None):
    path=Path(path)
    payload=json.loads(path.read_text())
    if index is None:
        if not isinstance(payload,dict):
            raise ValueError("Specify --index for an ordered proof list")
        return payload,sha(path)
    if not path.name.startswith("release-track-from-") or not isinstance(payload,list) or not 0<=index<len(payload):
        raise ValueError("Expected an indexed real opening interval")
    row=payload[index]
    if row.get("source")!="real_opening_interval":
        raise ValueError("Only the executed opening is eligible")
    line=json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    h=hashlib.sha256(line).hexdigest()
    return row,h


def sensor_frames(arm, proof, source, index=None):
    arm=Path(arm).resolve();source=Path(source).resolve()
    if not source.is_relative_to(arm):
        raise ValueError("Unbound source proof")
    refs=proof.get("immutable_frames",{})
    # Intermediate captures have a different observation namespace from the arm.
    # Their relative RGB, depth and mask paths are anchored to the capture directory.
    out={};paths={}
    for phase in ("before","after"):
        tick=proof[phase+"_tick"]
        if phase in refs:
            frame=(arm/refs[phase]).resolve()
            base=arm
        elif index is not None and int(source.stem.rsplit("-",1)[-1])<tick<int(source.parent.name[1:]):
            base=arm/"release-samples"/f"t{tick:06d}"
            frame=base/"physical_frames"/f"t{tick:06d}"/"frame.json"
        else:
            base=arm
            frame=base/"physical_frames"/f"t{tick:06d}"/"frame.json"
        if not frame.resolve().is_relative_to(arm):
            raise ValueError("Unbound endpoint")
        data=json.loads(frame.read_text())
        if data["tick"]!=tick:
            raise ValueError("Mismatched recorded sensor tick")
        for v in data["cameras"].values():
            for k in ("rgb","depth"):
                p=(base/v[k]).resolve();v[k]=str(p.relative_to(arm))
                if not p.is_file():raise ValueError("Missing real endpoint sensor")
        for selections in data["selections"].values():
            for v in selections.values():
                if v.get("mask"):
                    v["mask"]=str((base/v["mask"]).resolve().relative_to(arm))
        paths[phase]={"path":str(frame.resolve().relative_to(arm)),"sha256":sha(frame)}
        out[phase]=data
    return out,paths
