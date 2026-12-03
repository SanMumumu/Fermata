"""Resolve one prospective, restore-only technical retry inside its original assignment."""
import json
from pathlib import Path

from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.lite import design, start_digest


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_path(study, path):
    p=Path(path)
    if p.is_absolute():
        return p.resolve()
    auth=study/"receipts/authorization.json"
    if auth.exists():
        return (Path(read(auth)["worktree"])/p).resolve()
    return p.resolve()


def checkpoint(study, args):
    return (source_path(study,args["checkpoint"]) if args.get("checkpoint") else
            (study/"checkpoints"/args["name"]/"checkpoint").resolve())


def enrollment(study, reg_file):
    item=read(reg_file)
    args=item["args"]
    require(reg_file.parent.name==args["name"],"Registration does not name this cohort")
    ledger=source_path(study,args["enrollment"])
    require(file_sha256(ledger)==item["enrollment_sha256"],"Assignment changed after registration")
    rows=read(ledger)
    require(len({str(source_path(study,r["fork"])) for r in rows})==len(rows),"Duplicate fork in assignment")
    return args,ledger,rows


def branch_path(study, name, fork):
    slug=f"{fork.parents[2].name}-{fork.parents[1].name}-{fork.name}"
    return study/"causal_pairs"/name/slug/"A4"


def original_registration(study, file):
    study=Path(study).resolve()
    file=Path(file).resolve()
    require(file.parent.parent==study/"services","Registration is outside its study")
    args,_,rows=enrollment(study,file)
    parents={source_path(study,r["technical_parent"]).parents[2].name for r in rows if r.get("technical_parent")}
    if not parents:
        return file
    require(len(parents)==1 and all("technical_parent" in r for r in rows),
            "A technical cohort cannot mix original assignments")
    parent=study/"services"/parents.pop()/"registration.json"
    require(parent!=file and parent.is_file(),"Missing or self-referential technical parent")
    return parent


def parent_guard(study, parent, fork, invocation, *, arm="A4"):
    stop=parent/"interrupted.json"
    r=read(stop)
    meta=read(fork/"fork.json")
    sha=(fork/"fork.sha256").read_text()
    ctx=meta["context"]["spec"]
    require(fingerprint(meta)==sha and (r["arm"],r["instance"],r["tick"],r["start_hash"])==
            (arm,f"{ctx['suite']}/{ctx['instance_id']}",meta["step"],start_digest(meta)),
            "Interruption is not bound to this fork")
    # Strictly pre-policy XML/renderer restore failure. A completed or acted-upon parent
    # cannot be exchanged for a better outcome, even if an interruption file also exists.
    message=r["error"].lower()
    require(any(s in message for s in ("different model xml","renderer","different rendered","pixel mismatch",
                                        "restored camera","image mismatch")), "Unrecognized restore-only interruption")
    for name in ("result.json","native_start.npy","executed_actions.npy","option_events.jsonl","suffix_events.jsonl",
                 "lite_decisions.jsonl","code_attempts.jsonl","ticks.jsonl","tool_calls.jsonl","lite_calls.jsonl","session_teacher.jsonl"):
        f=parent/name
        require(not f.exists() or (name.endswith(".jsonl") and not f.stat().st_size),
                f"Technical parent already scored, acted or requested a policy: {name}")
    proof=parent/"restore-proof.json"
    if proof.exists():
        p=read(proof)
        require(not p.get("all_fields_and_histories_exact_after_restore")
                or any(d["max_lsb"]>1 for d in p.get("renderer_differences",[])),
                "Technical parent has a successful restore proof")
    actual=read(parent/"design.json")
    expected=design(meta,invocation["policy"],option_steps=128,program_calls=16,suffix_steps=16)
    require(actual==expected and actual["fork_manifest_sha256"]==sha,"Parent design or pinned recovery budget changed")
    return actual


class TechnicalAssignments:
    """Map a complete original enrollment onto its score or sole registered child."""
    def __init__(self,study,original):
        self.study=Path(study).resolve()
        self.original=Path(original).resolve()
        args,self.ledger,rows=enrollment(self.study,self.original)
        require(not any(r.get("technical_parent") for r in rows),"Expected the immutable original enrollment")
        self.name=args["name"]
        self.forks={source_path(self.study,r["fork"]) for r in rows}
        self.parents={fork:branch_path(self.study,self.name,fork) for fork in self.forks}
        self.children={}
        self.bindings={str(self.original):file_sha256(self.original),str(self.ledger):file_sha256(self.ledger)}
        checked_weights={}
        for file in sorted((self.study/"services").glob("*/registration.json")):
            child_args=read(file)["args"]
            if file==self.original or child_args.get("freeze") or child_args.get("variant")!=args.get("variant"):
                continue
            if not child_args.get("checkpoint") or checkpoint(self.study,child_args)!=checkpoint(self.study,args):
                continue
            child_args,ledger,attempts=enrollment(self.study,file)
            for r in attempts:
                record=r.get("technical_parent")
                if not record:
                    continue
                stop=source_path(self.study,record)
                if stop.parents[2].name!=self.name:
                    continue
                fork=source_path(self.study,r["fork"])
                require(fork in self.forks and stop==self.parents[fork]/"interrupted.json",
                        "Technical parent path and originally assigned fork differ")
                require(fork not in self.children,"Multiple technical replacements for an original assignment")
                require(all(child_args.get(k)==args.get(k) for k in ("variant","library","fixed_rules","template_matched","freeze")),
                        "Retry changed the learned variant, skill library or arm")
                allowed=r["verified_renderers"]
                require(allowed and set(child_args["gpus"])<=set(allowed) and all(type(v) is int and 0<=v<8 for v in allowed),
                        "Technical retry not pinned to compatible renderers")
                parent=self.parents[fork]
                parent_inv=read(parent.parent/"invocation.json")
                identity=parent_inv["policy"]
                ck=checkpoint(self.study,args)
                meta=read(ck/"code_recovery.json")
                require(Path(identity["adapter"]).resolve()==ck and meta["adapter_sha256"]==identity["adapter_sha256"]
                        and meta["adapter_config_sha256"]==identity["adapter_config_sha256"]
                        and meta["contract_sha256"]==identity["adapter_contract_sha256"],"Parent checkpoint changed")
                if ck not in checked_weights:
                    checked_weights[ck]=(file_sha256(ck/"adapter_model.safetensors"),file_sha256(ck/"adapter_config.json"))
                require(checked_weights[ck]==(identity["adapter_sha256"],identity["adapter_config_sha256"]),
                        "Frozen checkpoint bytes differ from the attempted parent")
                pd=parent_guard(self.study,parent,fork,parent_inv)
                b=branch_path(self.study,child_args["name"],fork)
                status="registered"
                if (b/"result.json").is_file():
                    require(not (b/"interrupted.json").exists(),"Child contains both a score and an interruption")
                    status="scored"
                elif (b/"interrupted.json").is_file():
                    failure=read(b/"interrupted.json")
                    require(all(failure[k]==read(stop)[k] for k in ("arm","instance","tick","start_hash")),
                            "Failed technical child belongs to another state")
                    status="interrupted"
                terminal=file.parent/"evaluation.json"
                if terminal.is_file():
                    summary=read(terminal)
                    require(summary["enrolled"]==len(attempts),"Terminal technical ledger has wrong enrollment count")
                    unscored={source_path(self.study,item["fork"]) for item in summary["interruptions"]}
                    if fork in unscored:
                        require(status!="scored","Scored child conflicts with interruption ledger")
                        status="interrupted"
                    else:
                        require(status=="scored","Terminal child lacks its score or registered interruption")
                if (b/"design.json").is_file() or status=="scored":
                    require(read(b/"design.json")==pd,"Child changed inherited design or budget")
                if (b.parent/"invocation.json").is_file() or status=="scored":
                    inv=read(b.parent/"invocation.json")
                    exclude={"code_revision"}
                    require({k:v for k,v in inv.items() if k not in exclude}==
                            {k:v for k,v in parent_inv.items() if k not in exclude},
                            "Technical retry changed checkpoint, rules or executable harness")
                if status=="scored":
                    result=read(b/"result.json")
                    proof=read(b/"restore-proof.json")
                    require(Path(result["fork"]).resolve()==fork and result["design_sha256"]==fingerprint(pd)
                            and result["policy"]==identity and proof["all_fields_and_histories_exact_after_restore"]
                            and all(d["max_lsb"]<=1 for d in proof["renderer_differences"]),
                            "Technical child lacks the original state, policy or valid restoration")
                service=file.parent/"service.json"
                if service.is_file() or status=="scored":
                    srv=read(service)
                    leases=[json.loads(l) for l in (file.parent/"events.jsonl").read_text().splitlines()]
                    require(srv["hello"]["identity"]==identity and srv["gpu"] in allowed and
                            any(e.get("event")=="leased" and e["gpu"]==srv["gpu"] for e in leases),
                            "Child ran on a different model or renderer")
                for artifact in (file,ledger,stop,parent/"design.json",parent.parent/"invocation.json",ck/"code_recovery.json"):
                    self.bindings[str(artifact)]=file_sha256(artifact)
                self.children[fork]={"branch":b,"status":status,"registration":str(file),"technical_parent":str(stop),
                                     "technical_parent_sha256":file_sha256(stop),"enrollment_sha256":file_sha256(ledger)}

    def selected(self,fork):
        child=self.children.get(fork)
        return child["branch"] if child else self.parents[fork]

    def evidence(self,fork):
        child=self.children.get(fork)
        return ({**child,"branch":str(child["branch"]),"independent_repeat":False} if child else None)
