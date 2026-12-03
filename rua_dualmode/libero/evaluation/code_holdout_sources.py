"""Reconstruct a hash-locked pretest sample; select Code-owned or already registered physical jobs."""
from rua_dualmode.paths import LITE_RECOVERY_NAME
import csv
import hashlib
import json
from pathlib import Path

from rua_dualmode.libero.evaluation.causal_physical_recovery import read, require, save
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery import mine_physical_states as mining
from rua_dualmode.libero.state_forking.libero_plus import split_for


def frozen_roster_inputs(physical, b0_index):
    """Bind the archive and the previous, already published Lite enrollments without reading the Physical seal."""
    cohorts=read(physical/"design/study-cohort.json")
    index=Path(b0_index).resolve()
    require(file_sha256(index)==cohorts["b0_index_sha256"],"Wrong 10,030-episode B0 index")
    prior=physical.parent/LITE_RECOVERY_NAME
    files=[prior/"cohort.json", prior/"approach/cohort.json"]
    released=prior/"final/panels.json"
    lock=read(released)
    for pop in ("natural","enriched"):
        p=prior/"final"/(pop+"-panel.json")
        require(file_sha256(p)==lock["files_sha256"][p.name],"Previous released enrollment changed")
        files.append(p)
    return {"b0_index":str(index),"b0_sha256":cohorts["b0_index_sha256"],
            "earlier_enrollments":{str(p):file_sha256(p) for p in files}}


def reconstruct(frozen, root):
    source=frozen["roster_inputs"]
    excluded={"libero_10/967"}
    for name,sha in source["earlier_enrollments"].items():
        p=Path(name)
        require(file_sha256(p)==sha,"Changed previous enrollment")
        public=read(p)
        excluded.update(row["instance"] for row in public["cases" if p.name.endswith("-panel.json") else "selected"])
    index=Path(source["b0_index"])
    require(file_sha256(index)==source["b0_sha256"],"Changed inherited B0 index")
    with index.open() as stream:
        rows=list(csv.DictReader(stream))
    require(len(rows)==len({r["instance"] for r in rows})==10030 and sum(r["success"]=="False" for r in rows)==2465,
            "Wrong official B0 corpus")
    pool=[r for r in rows if r["instance"] not in excluded and r["split"]=="test"]
    require(all(split_for(r["suite"],r["base_task"])=="test" for r in pool),"B0 group split mismatch")
    natural=sorted(pool,key=lambda r:mining.rank("natural",r["instance"]))[:40]
    used={r["instance"] for r in natural}
    hard=sorted((r for r in pool if r["instance"] not in used and r["success"]=="False" and r["difficulty"] in {"4","5"}
                 and r["category"] in mining.PRIORITY),key=lambda r:mining.rank("hard",r["instance"]))[:40]
    roster={"natural":[mining.public_row(r) for r in natural],"enriched":[mining.public_row(r) for r in hard],
            "boundary_rule":"natural uses one of 32,64,96 selected by independent hash modulo three; enriched uses the first eligible held-contact landmark in landmarks(), otherwise the first eligible boundary. Terminal-before-landmark is retained."}
    # Use the preregistering miner's original JSON serialization. A reordered or different
    # sample is rejected before any case can be opened, captured, or scored.
    digest=hashlib.sha256(json.dumps(roster,indent=2,allow_nan=False).encode()).hexdigest()
    require(digest==frozen["sealed_roster_sha256"],"Reconstructed sample differs from the unchanged preregistration")
    save(root/"roster.json",roster)
    return roster


def options(params):
    """Compare normalized named flags while preserving sequence-valued arms and instances."""
    fields={}
    key=None
    for item in params:
        if item.startswith("--"):
            key=item
            require(key not in fields,"Duplicate registered option")
            fields[key]=[]
        else:
            require(key is not None,"Registered option value without a flag")
            fields[key].append(item)
    return fields


def match_job(expected, prior):
    if any(expected[k]!=prior.get(k) for k in ("kind","slug","out","lane_role")):
        return False
    if expected["kind"]=="eval":
        a,b=options(expected["args"]),options(prior["args"])
        left=a.pop("--archive-boundaries",[])
        right=b.pop("--archive-boundaries",[])
        return a==b and len(left)==len(right)==1 and read(Path(left[0]))==read(Path(right[0]))
    def comparable(job):
        return [(r["name"],str(Path(r["fork"]).resolve()),options(r["args"])) for r in job.get("cases",[])]
    return comparable(expected)==comparable(prior)


def shared_receipt(physical,frozen,pop,cases,expected):
    """A foreign queue, raw scores or pending selections never decide the source."""
    base=physical/"final"
    dispatch=base/"dispatch"/(expected["slug"]+".json")
    opening=base/"opening.json"
    panel_file=base/(pop+"-panel.json")
    panel_lock=base/"panel-lock.json"
    if not all(p.is_file() for p in (opening,panel_file,panel_lock,dispatch)):
        return None
    # This metadata exists only after the other study has independently frozen and opened.
    opened=read(opening)
    if opened.get("roster_sha256")!=frozen["sealed_roster_sha256"]:
        return None
    foreign_freeze=base/"model-freeze.json"
    if not foreign_freeze.is_file() or opened["freeze_sha256"]!=file_sha256(foreign_freeze):
        return None
    locked=read(panel_lock)
    if (locked.get("freeze_sha256")!=opened["freeze_sha256"]
            or locked.get("files_sha256",{}).get(panel_file.name)!=file_sha256(panel_file)):
        return None
    panel=read(panel_file)
    if panel.get("freeze_sha256")!=opened["freeze_sha256"] or panel.get("population")!=pop:
        return None
    registered={r["instance"]:r for r in panel["cases"]}
    fields=("suite","base_task","boundary","capture_path","fork_path")
    if any(c["instance"] not in registered or any(c[k]!=registered[c["instance"]].get(k) for k in fields) for c in cases):
        return None
    if not match_job(expected,read(dispatch)["job"]):
        return None
    # Completion is an outcome-blind existence test. Read-only adoption requires the
    # whole matching batch; a foreign registration alone cannot promise delivery.
    out=Path(expected["out"])
    if expected["kind"]=="eval":
        outputs=[out/"manifest.json", *(out/c["instance"]/"result.json" for c in cases)]
    else:
        outputs=[out/c["name"]/arm/"result.json" for c in expected["cases"] for arm in options(c["args"])["--arms"]]
    if not all(p.is_file() for p in outputs):
        return None
    return {str(p):file_sha256(p) for p in (dispatch,opening,foreign_freeze,panel_file,panel_lock,*outputs)}


def choose(study,physical,frozen,pop,rows,expected):
    """Pin ownership before looking at outcomes. Later foreign work cannot replace the original arm."""
    stage=study/"stage2"
    receipt=stage/"source-locks"/(expected["slug"]+".json")
    kind="capture" if expected["kind"]=="eval" else "controls"
    if receipt.is_file():
        record=read(receipt)
        require(record["expected"]==expected and record["collection"]==pop,"Changed enrolled operation")
        require(all(file_sha256(Path(k))==v for k,v in record["shared_evidence"].items()),
                "Changed registered shared operation")
        return record
    shared=shared_receipt(physical,frozen,pop,rows,expected)
    out=Path(expected["out"]) if shared else stage/"owned"/kind/expected["slug"]
    rec={"owner":"physical" if shared else "code","expected":expected,"out":str(out),
         "collection":pop,"shared_evidence":shared or {}}
    save(receipt,rec)
    return rec
