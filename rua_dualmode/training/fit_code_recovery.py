"""Fit a Code-Recovery LoRA on physically admitted generation, repair and skill decisions."""

import argparse
import ast
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import policy_identity, require_permit, require_prefix
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.training.code_recovery_contract import VARIANTS, WIRE, contract_digest, row_chat, template_program
from rua_dualmode.training.code_recovery_dataset import load_release
from rua_dualmode.training.fit_lite import native_observations, retention_inputs


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def loss_on(policy, row, variant, library, cap):
    import torch
    from torch.nn import functional as F

    processor = policy.vlm.processor
    model = policy.vlm.model
    chat = row_chat(row, variant, library)
    inputs = processor.apply_chat_template(chat, tokenize=True, return_tensors="pt", return_dict=True,
                                           add_generation_prompt=True).to(model.device)
    prefix = inputs.input_ids.shape[-1]
    tok = processor.tokenizer
    ids = tok.encode(row["label"], add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
    if len(ids) > cap:
        raise ValueError(f"Teacher target exceeds frozen generation budget ({len(ids)} > {cap})")
    labels = torch.tensor(ids, device=model.device)
    inputs["input_ids"] = torch.cat([inputs.input_ids, labels[None]], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs.input_ids)
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            field = inputs[key]
            inputs[key] = torch.cat([field, field.new_zeros((1, len(ids)))], dim=1)
    positions = torch.arange(prefix - 1, prefix + len(ids) - 1, device=model.device)
    logits = model(**inputs, use_cache=False, logits_to_keep=positions).logits[0].float()
    return F.cross_entropy(logits, labels), int((logits.argmax(-1) == labels).sum()), len(ids)


def validation(raw, variant, library):
    from rua_dualmode.libero.agent_harness.code_recovery.validator import validate_program
    record = {"syntax_valid": False, "ast_valid": False}
    try:
        code = template_program(json.loads(raw)) if variant == "Code-C1-Template" else raw
        ast.parse(code)
        record["syntax_valid"] = True
        program = validate_program(code, skills=library)
        record.update(ast_valid=True, code_sha256=program.sha256)
    except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
        record["failure"] = str(exc)
    return record


def check_retention(out, policy, observations, before):
    after = native_observations(policy, observations)
    receipts, arrays = [], {}
    for i, ((name, _, digest), base, adapted) in enumerate(zip(observations, before, after)):
        for field, b, a in zip(("normalized", "osc_pose"), base, adapted):
            receipts.append({"input": name, "observation_sha256": digest, "output": field,
                             "equal": bool(np.array_equal(b, a)), "max_abs_diff": float(np.abs(a-b).max())})
            arrays[f"{i}_{field}_before"] = b
            arrays[f"{i}_{field}_disabled"] = a
    dump_json(out / "retention.json", receipts)
    np.savez_compressed(out / "fixed-actions.npz", **arrays)
    if len(receipts) != 16 or not all(entry["equal"] for entry in receipts):
        raise RuntimeError("Adapter-disabled ACT failed its eight-observation retention audit")


def first_epoch(train, rng, steps):
    """Expose every admitted supervision kind before repeating an example."""
    order = list(range(len(train)))
    rng.shuffle(order)
    first, tail = {}, []
    for i in order:
        kind = train[i]["sample_kind"]
        if kind in first:
            tail.append(i)
        else:
            first[kind] = i
    if steps < len(first):
        raise ValueError("Update budget cannot cover each supervision kind")
    return list(reversed([*first.values(), *tail]))


def fit(args):
    require_permit(args.permit, "fit")
    require_permit(args.permit, "policy")
    require_prefix("policy")
    import torch
    from rua_dualmode.libero.evaluation.serve_libero_plus import SharedPolicy

    start = time.monotonic()
    if (args.steps < 1 or not 0 < args.lr < 0.01 or not 1 <= args.rank <= 128
            or not 1 <= args.max_new_tokens <= 4096):
        raise ValueError("Invalid training budget, rank, or learning rate")
    library = None
    if args.library:
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        library = FrozenSkillLibrary.load(args.library)
    contract = contract_digest(args.variant, library)
    train, dev, counts = load_release(args.data, args.variant, library, template_matched=args.template_matched)
    rng = random.Random(args.seed)
    order = first_epoch(train, rng, args.steps)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "permit"}
    config.update(base=policy_identity("native"), manifest_sha256=file_sha256(args.data / "manifest.json"),
                  wire=WIRE, contract_sha256=contract, counts=counts, batch_size=1, optimizer="AdamW",
                  skill_library_sha256=library.digest if library is not None else None,
                  train_groups=sorted({r["suite"] + "/" + r["original_task"] for r in train}),
                  dev_groups=sorted({r["suite"] + "/" + r["original_task"] for r in dev}))
    args.out.mkdir(parents=True, exist_ok=False)
    dump_json(args.out / "config.json", config)
    torch.manual_seed(args.seed)
    policy = SharedPolicy("native", args.permit).policy
    inputs = retention_inputs(args.b0_index)
    before = native_observations(policy, inputs)
    policy.attach_agent_adapter(rank=args.rank, trainable=True)
    model = policy.vlm.model
    trainable = [(name, p) for name, p in policy.framework.named_parameters() if p.requires_grad]
    if not trainable or any(".lora_" not in name for name, _ in trainable):
        raise RuntimeError("Attempt to update a parameter outside the recovery adapter")
    params = [p for _, p in trainable]
    config.update(trainable_parameters=sum(p.numel() for p in params), trainable_tensor_names=[n for n, _ in trainable])
    dump_json(args.out / "config.json", config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warmup = min(10, max(1, args.steps // 10))
    model.train()
    with (args.out / "fit.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.steps + 1):
            require_permit(args.permit, "fit")
            if not order:
                order = list(range(len(train)))
                rng.shuffle(order)
            row = train[order.pop()]
            t = time.monotonic()
            loss, hits, tokens = loss_on(policy, row, args.variant, library, args.max_new_tokens)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            lr = args.lr * min(step / warmup, 1.) * (0.25 + 0.375 * (1 + math.cos(math.pi * step / args.steps)))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = {"step": step, "state_id": row["state_id"], "turn": row["turn"], "sample_kind": row["sample_kind"],
                      "nll": float(loss.detach()), "grad": float(grad), "correct": hits, "tokens": tokens,
                      "lr": lr, "wall_s": time.monotonic()-t}
            log.write(json.dumps(record, allow_nan=False) + "\n")
    model.eval()
    with torch.inference_mode(), (args.out / "dev.jsonl").open("x", buffering=1) as log:
        for row in dev:
            require_permit(args.permit, "fit")
            loss, hits, n = loss_on(policy, row, args.variant, library, args.max_new_tokens)
            t = time.monotonic()
            raw, count = policy.generate(row_chat(row, args.variant, library), args.max_new_tokens)
            record = {"state_id": row["state_id"], "turn": row["turn"], "sample_kind": row["sample_kind"],
                      "nll": float(loss), "correct": hits, "label_tokens": n, "raw_prediction": raw,
                      "generated_tokens": count, "generation_s": time.monotonic()-t,
                      **validation(raw, args.variant, library)}
            log.write(json.dumps(record, allow_nan=False) + "\n")
    check_retention(args.out, policy, inputs, before)
    require_permit(args.permit, "fit")
    pending = args.out / "pending"
    model.save_pretrained(pending, save_embedding_layers=False)
    meta = {k: config[k] for k in ("wire", "variant", "contract_sha256", "max_new_tokens", "skill_library_sha256")}
    meta.update(base_sha256=config["base"]["base_sha256"], adapter_sha256=file_sha256(pending/"adapter_model.safetensors"),
                adapter_config_sha256=file_sha256(pending/"adapter_config.json"), retention_inputs=len(inputs),
                retention_sha256=file_sha256(args.out/"retention.json"), manifest_sha256=config["manifest_sha256"],
                steps=args.steps, total_wall_s=time.monotonic()-start, peak_gpu_bytes=int(torch.cuda.max_memory_allocated()))
    dump_json(pending / "code_recovery.json", meta)
    pending.rename(args.out / "checkpoint")
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--permit", required=True, type=Path)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--library", type=Path, help="Frozen, physically validated library for Code-C3")
    p.add_argument("--template-matched", action="store_true", help="Fit Code-C1 only on template-projectable examples")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--b0-index", required=True, type=Path)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
