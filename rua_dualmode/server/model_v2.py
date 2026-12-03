"""Clean StarVLA Qwen3-VL-OFT loader with strict lineage, dtype audit, and LoRA ACT isolation."""

from __future__ import annotations
from rua_dualmode.paths import CHECKPOINT_DIR

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from rua_dualmode.server.model import ActionCodec, CKPT, RELEASE, ROOT

FORBIDDEN_HASHES = {
    "77b8fb665f7f454572b8768c8283e29d842ab1d3ca5b5c024304fafd9f9b4a78",
    "a8e1badf2fd4e54b861b54578373223d5d50ae33110225af254eeb126ab3a46e",
    "22fa93af9f73e96a57c2d105cfef0f6a02f991f7483f3cf55f8fe64fa69008d5",
}


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def configure_deterministic_cuda() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_model_v2(
    checkpoint: Path | str = CKPT,
    *,
    device: str = "cuda",
    expected_sha256: str | None = None,
    adapter_path: Path | str | None = None,
    expected_adapter_sha256: str | None = None,
    head_dtype: str = "float32",
    freeze_for_inference: bool = True,
    verify_sha: bool = True,
) -> tuple[Any, ActionCodec, dict[str, Any]]:
    """Load Qwen3-VL-OFT with strict checksum verification and explicit stored vs runtime dtype audit.

    Note: The released 140K checkpoint stores all 730 tensors (including action_model) as torch.bfloat16.
    Loading into Qwenvl_OFT instantiates action_model as float32 by default (exact bf16->fp32 upcast)
    unless head_dtype='bfloat16' is explicitly requested. Keeping runtime head_dtype consistent across
    base A and fine-tuned B0/B_50/C_50 eliminates precision mismatch.
    """
    from starVLA.model.framework.VLM4A.QwenOFT import Qwenvl_OFT
    from starVLA.model.framework.share_tools import apply_config_compat

    configure_deterministic_cuda()
    ckpt_path = Path(checkpoint).resolve(strict=True)
    ckpt_sha = _sha256(ckpt_path) if verify_sha else expected_sha256
    if ckpt_sha in FORBIDDEN_HASHES:
        raise RuntimeError(f"Refusing to load quarantined legacy 2-task checkpoint: {ckpt_path} ({ckpt_sha})")
    if expected_sha256 and ckpt_sha and ckpt_sha != expected_sha256:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: got {ckpt_sha}, expected {expected_sha256}")

    ckpt_dir = ckpt_path.parent.parent
    cfg_path = ckpt_dir / "config.yaml"
    stats_path = ckpt_dir / "dataset_statistics.json"
    config = OmegaConf.load(cfg_path)
    config.framework.qwenvl.base_vlm = str(CHECKPOINT_DIR / "Qwen3-VL-4B-Instruct")
    config.framework.qwenvl.attn_implementation = "sdpa"
    config = apply_config_compat(config, strict=True)
    assert config.framework.name == "QwenOFT"
    assert config.framework.action_model.action_dim == 14
    assert config.framework.action_model.action_horizon == 50
    assert config.datasets.vla_data.action_mode == "abs"

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    assert state["action_model.model.fc1.weight"].shape == (5120, 2560)
    assert state["action_model.model.fc2.weight"].shape == (14, 5120)
    stored_head_dtype = str(state["action_model.model.fc1.weight"].dtype)
    stored_backbone_dtype = str(next(v.dtype for k, v in state.items() if k.startswith("qwen_vl_interface.")))

    model = Qwenvl_OFT(config)
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    if head_dtype == "bfloat16":
        model.action_model.to(torch.bfloat16)
    elif head_dtype == "float32":
        model.action_model.to(torch.float32)
    else:
        raise ValueError(f"Unsupported head_dtype: {head_dtype}")

    model.to(device)
    if freeze_for_inference:
        model.requires_grad_(False)
        model.eval()

    orig_predict = model.action_model.predict_action
    model.action_model.predict_action = lambda q: orig_predict(q.to(next(model.action_model.parameters()).dtype))
    model.norm_stats = json.loads(stats_path.read_text())
    codec = ActionCodec(ckpt_dir)

    adapter_sha = None
    adapter_resolved = None
    if adapter_path is not None:
        from peft import PeftModel

        ap = Path(adapter_path).resolve(strict=True)
        wf = ap / "adapter_model.safetensors" if ap.is_dir() else ap
        adapter_sha = _sha256(wf)
        if adapter_sha in FORBIDDEN_HASHES:
            raise RuntimeError(f"Refusing to load quarantined legacy 840-step scripted adapter: {wf}")
        if expected_adapter_sha256 and adapter_sha != expected_adapter_sha256:
            raise RuntimeError(f"Adapter SHA256 mismatch: got {adapter_sha}, expected {expected_adapter_sha256}")
        model.qwen_vl_interface.model = PeftModel.from_pretrained(
            model.qwen_vl_interface.model, str(ap), is_trainable=not freeze_for_inference
        )
        if freeze_for_inference:
            model.requires_grad_(False)
            model.eval()
        adapter_resolved = str(ap)

    audit = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": _sha256(cfg_path),
        "stats_sha256": _sha256(stats_path),
        "adapter": adapter_resolved,
        "adapter_sha256": adapter_sha,
        "strict_load": True,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "head_parameter_count": sum(p.numel() for p in model.action_model.parameters()),
        "head_class": type(model.action_model).__name__,
        "action_horizon": 50,
        "action_dim": 14,
        "stored_backbone_dtype": stored_backbone_dtype,
        "stored_head_dtype": stored_head_dtype,
        "backbone_dtype": str(next(model.qwen_vl_interface.parameters()).dtype),
        "head_dtype": str(next(model.action_model.parameters()).dtype),
        "has_code_adapter": adapter_resolved is not None,
    }
    return model, codec, audit


def attach_fresh_code_lora(model: Any, *, rank: int = 16, alpha: int = 32, dropout: float = 0.0) -> dict[str, Any]:
    """Attach a fresh Code LoRA strictly to Qwen3-VL language attention projections; freeze base & head."""
    from peft import LoraConfig, get_peft_model

    model.requires_grad_(False)
    base = model.qwen_vl_interface.model
    pattern = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=pattern,
    )
    model.qwen_vl_interface.model = get_peft_model(base, lora_cfg)
    model.action_model.requires_grad_(False)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable), "Only lora_ parameters may be trainable"
    assert not any(p.requires_grad for p in model.action_model.parameters()), "Action head must stay frozen"
    return {
        "rank": rank,
        "alpha": alpha,
        "pattern": pattern,
        "trainable_parameter_count": sum(p.numel() for p in trainable.values()),
    }


@contextlib.contextmanager
def act_mode(model: Any):
    """Force adapter-off ACT execution so Code LoRA has exact zero effect on ACT outputs."""
    vlm = model.qwen_vl_interface.model
    if hasattr(vlm, "disable_adapter"):
        with vlm.disable_adapter():
            yield
    else:
        yield
