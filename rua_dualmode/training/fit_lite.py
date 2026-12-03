"""Train only a Lite Recovery adapter on frozen OFT-50K and audit native actions."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from rua_dualmode.libero.agent_harness.lite_wire import VARIANTS, WIRE, row_chat
from rua_dualmode.libero.agent_harness.lite_units import decode_program
from rua_dualmode.libero.agent_harness.physical_pixel_wire import contract_digest, supervision, MM_VARIANTS, PHYSICAL_VARIANTS, validation, decode_for
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, policy_identity, require_permit, require_prefix
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import Observation
from rua_dualmode.libero.benchmark.libero_plus.task_registry import ORIGINALS
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.libero_plus import split_for


def load_data(directory, name, variant="S5"):
    from rua_dualmode.libero.agent_harness.lite_recovery import parse_call

    rows = []
    seen = set()
    with (directory / f"{name}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            group = row["original_task"]
            if group not in ORIGINALS[row["suite"]] or row["split"] != name or split_for(row["suite"], group) != name:
                raise ValueError("Original-task split mismatch")
            key = row["state_id"], row["turn"]
            if key in seen:
                raise ValueError("Duplicate decision in Lite training release")
            seen.add(key)
            validation(variant,row["program"])
            rows.append(row)
    return rows


def retention_inputs(index):
    by_suite = {}
    with index.open() as source:
        for row in csv.DictReader(source):
            if row["split"] == "train":
                by_suite.setdefault(row["suite"], []).append(row)
    observations = []
    for suite, pool in sorted(by_suite.items()):
        picked = set()
        for row in sorted(pool, key=lambda r: fingerprint(["lite-retention-v1", r["instance"]])):
            if row["base_task"] in picked:
                continue
            folder = Path(row["directory"])
            archive = folder / "reset-public.npz"
            if not archive.is_file():
                continue
            task = json.loads((folder / "task.json").read_text())
            if split_for(suite, task["original_task"]) != "train":
                raise ValueError("Retention input outside the training groups")
            with np.load(archive, allow_pickle=False) as data:
                obs = Observation(data["agentview"], data["wrist"], data["proprio"], task["instruction"])
            observations.append((row["instance"], obs, file_sha256(archive)))
            picked.add(row["base_task"])
            if len(picked) == 2:
                break
    if len(observations) != 8:
        raise ValueError("Expected two independent real fixed inputs per suite")
    return observations


def native_observations(policy, observations):
    from rua_dualmode.server.native_forward import native_actions

    policy.framework.eval()
    outputs = []
    for _, obs, _ in observations:
        chunk = policy.action_batch([obs.policy_obs()])
        if chunk.shape != (1, 8, 7):
            raise ValueError("OFT action expert contract changed")
        outputs.append((np.asarray(chunk[0]).copy(), np.asarray(native_actions(chunk, 1)[0]["actions"]).copy()))
    return outputs


def supervised_inputs(processor, row, variant, device):
    import torch

    batch = processor.apply_chat_template(row_chat(row, variant), tokenize=True, return_tensors="pt",
                                         return_dict=True, add_generation_prompt=True).to(device)
    prefix = batch.input_ids.shape[1]
    tok = processor.tokenizer
    ids = tok.encode(supervision(variant,row["program"]), add_special_tokens=False)
    labels = torch.tensor(ids + [tok.convert_tokens_to_ids("<|im_end|>")], device=device)
    batch["input_ids"] = torch.cat([batch.input_ids, labels[None]], dim=1)
    batch["attention_mask"] = torch.ones_like(batch.input_ids)
    positions = torch.arange(prefix - 1, batch.input_ids.shape[1] - 1, device=device)
    return batch, positions, labels


def fit(args):
    require_permit(args.permit, "fit")
    require_permit(args.permit, "policy")
    require_prefix("policy")
    import torch
    from torch.nn import functional as F
    from rua_dualmode.libero.evaluation.serve_libero_plus import SharedPolicy

    if args.steps < 1 or not 0 < args.lr < .01 or not 1 <= args.rank <= 128:
        raise ValueError("Invalid adapter training settings")
    train, dev = [load_data(args.data, part, args.variant) for part in ("train", "dev")]
    if not train:
        raise ValueError("No eligible training decisions")
    manifest = json.loads((args.data / "manifest.json").read_text())
    if (args.variant == "S1") != manifest["source"].startswith("S1 "):
        raise ValueError("Wrong data source for this ablation")
    args.out.mkdir(exist_ok=False, parents=True)
    if args.variant in MM_VARIANTS:
        from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
        proof = {}
        for name, rows in (("train",train),("dev",dev)):
            labels = [row["program"] for row in rows]
            encoded = [supervision(args.variant,label) for label in labels]
            if any(validation(args.variant,decode_for(args.variant,code))!=validation(args.variant,native) for code,native in zip(encoded,labels)):
                raise ValueError("Recorded teacher and S5 output units differ")
            proof[name]={"programs":len(rows),"converted_deltas":sum(a!=b for a,b in zip(labels,encoded)),
                         "native_sha256":fingerprint(labels),"encoded_sha256":fingerprint(encoded),
                         "all_semantics_exact":True}
        (args.out/"encoding-audit.json").write_text(json.dumps(proof,indent=2)+"\n")
    start = time.monotonic()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "permit"}
    cfg.update(source_sha256={p: file_sha256(args.data / p) for p in ("manifest.json", "train.jsonl", "dev.jsonl")},
               train_rows=len(train), dev_rows=len(dev), train_states=len({r["state_id"] for r in train}),
               train_originals=sorted({r["suite"] + "/" + r["original_task"] for r in train}),
               optimizer="AdamW", batch_size=1, warmup_steps=min(10, max(1, args.steps // 10)),
               base=policy_identity("native"), wire=WIRE, contract_sha256=contract_digest(args.variant))
    policy = SharedPolicy("native", args.permit).policy
    obs = retention_inputs(args.b0_index)
    before = native_observations(policy, obs)
    parent=getattr(args,"init_checkpoint",None)
    if args.variant in PHYSICAL_VARIANTS:
        if parent is None:
            raise ValueError("Physical students must continue the frozen S5 adapter")
        from rua_dualmode.libero.evaluation.serve_lite import lite_identity
        parent_identity=lite_identity(parent)
        parent_cfg=json.loads((parent/"adapter_config.json").read_text())
        if (parent_identity["adapter_variant"]!="S5" or parent_identity["base_sha256"]!=cfg["base"]["base_sha256"]
                or file_sha256(parent/"adapter_model.safetensors")!=parent_identity["adapter_sha256"]
                or file_sha256(parent/"adapter_config.json")!=parent_identity["adapter_config_sha256"]
                or parent_cfg["r"]!=args.rank):
            raise ValueError("Parent S5 identity/rank mismatch")
        cfg["parent_policy"]=parent_identity
    elif parent is not None:
        raise ValueError("Parent initialization belongs to physical SFT variants")
    policy.attach_agent_adapter(path=parent,rank=args.rank, trainable=True)
    model = policy.vlm.model
    trainable = [(name, param) for name, param in policy.framework.named_parameters() if param.requires_grad]
    if not trainable or any(".lora_" not in name for name, _ in trainable):
        raise RuntimeError("Attempt to train a native parameter")
    params = [p for _, p in trainable]
    cfg.update(trainable_parameters=sum(p.numel() for p in params), trainable_tensor_names=[n for n, _ in trainable])
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    device = model.device

    def predict(row):
        batch, pos, labels = supervised_inputs(policy.vlm.processor, row, args.variant, device)
        logits = model(**batch, use_cache=False, logits_to_keep=pos).logits[0].float()
        return F.cross_entropy(logits, labels), int((logits.argmax(-1) == labels).sum()), len(labels)

    order = []
    model.train()
    with (args.out / "fit.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.steps + 1):
            require_permit(args.permit, "fit")
            if not order:
                order = list(range(len(train)))
                rng.shuffle(order)
            row = train[order.pop()]
            t = time.monotonic()
            loss, correct, count = predict(row)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            warm = min(step / cfg["warmup_steps"], 1.)
            lr = args.lr * warm * (.25 + .375 * (1 + math.cos(math.pi * step / args.steps)))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = dict(step=step, row=[row["state_id"], row["turn"]], tokens=count, correct=correct,
                          loss=float(loss.detach()), grad=float(grad), lr=lr, wall_s=time.monotonic() - t)
            log.write(json.dumps(record, allow_nan=False) + "\n")
    model.eval()
    valid = []
    with torch.inference_mode():
        for row in dev:
            loss, hits, n = predict(row)
            valid.append({"state": row["state_id"], "turn": row["turn"], "nll": float(loss), "hits": hits, "tokens": n})
    (args.out / "dev.json").write_text(json.dumps(valid) + "\n")
    after = native_observations(policy, obs)
    receipts = []
    fixed = {}
    for i, ((name, _, digest), baseline, adapter) in enumerate(zip(obs, before, after)):
        for j, field in enumerate(("normalized", "osc_pose")):
            b, a = baseline[j], adapter[j]
            receipts.append({"input": name, "observation_sha256": digest, "output": field,
                             "shape": list(a.shape), "equal": bool(np.array_equal(a, b)),
                             "max_abs_diff": float(np.abs(a-b).max())})
            fixed[f"{i}_{field}_before"] = b
            fixed[f"{i}_{field}_disabled"] = a
    np.savez_compressed(args.out / "fixed-actions.npz", **fixed)
    (args.out / "retention.json").write_text(json.dumps(receipts, indent=2) + "\n")
    if not all(r["equal"] for r in receipts):
        raise RuntimeError("Disabled adapter changed the frozen native output")
    tmp = args.out / "pending"
    model.save_pretrained(tmp, save_embedding_layers=False)
    meta = {"wire": WIRE, "variant": args.variant, "step": args.steps, "base_sha256": cfg["base"]["base_sha256"],
            "adapter_sha256": file_sha256(tmp / "adapter_model.safetensors"),
            "adapter_config_sha256": file_sha256(tmp / "adapter_config.json"),
            "contract_sha256": cfg["contract_sha256"], "wall_s": time.monotonic() - start,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()), "retention_inputs": len(obs)}
    (tmp / "lite.json").write_text(json.dumps(meta, indent=2) + "\n")
    tmp.rename(args.out / "checkpoint")
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--permit", required=True, type=Path)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--init-checkpoint", type=Path, help="Fixed S5 adapter for physical-progress continuation")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--b0-index", required=True, type=Path)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
