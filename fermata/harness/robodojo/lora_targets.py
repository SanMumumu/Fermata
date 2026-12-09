"""VLM-Only Surgical LoRA Target Discovery & Zero-Drift Verification for Plan B (Qwen3.5 Wall-OSS).

Guarantees that attaching `code_lora` to `Qwen3_5ForConditionalGeneration` NEVER touches any
Action Expert, MoT action projection, action preprocessor, or 4-loop Residual Refiner module,
preserving strict 0.0 bit-identical continuous EE-pose actions when `disable_adapter()` is active.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn

FORBIDDEN_ACTION_SUBSTRINGS: tuple[str, ...] = (
    "_action",
    "action_expert",
    "action_preprocessor",
    "action_proj",
    "refiner",
    "lm_head",
    "embed_tokens",
    "visual",
)

VLM_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def is_forbidden_action_module(module_name: str) -> bool:
    low = module_name.lower()
    return any(tok in low for tok in FORBIDDEN_ACTION_SUBSTRINGS)


def discover_vlm_only_lora_targets(model: nn.Module) -> list[str]:
    """Return exact full module names of VLM-only nn.Linear layers (0 overlap with action expert/refiner)."""
    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if is_forbidden_action_module(name):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in VLM_LINEAR_SUFFIXES:
            targets.append(name)
    # Hard safety invariant: zero action-expert / refiner layers may ever enter targets
    bad = [t for t in targets if is_forbidden_action_module(t)]
    if bad:
        raise RuntimeError(f"Action-expert modules leaked into VLM LoRA targets: {bad[:5]}")
    return targets


def attach_or_load_code_lora(
    vlm_model: nn.Module,
    *,
    adapter_path: Path | None = None,
    adapter_name: str = "code_lora",
    r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
) -> Any:
    """Attach a fresh or pretrained VLM-only PEFT `code_lora` adapter onto a Wall-OSS Qwen3.5 model."""
    from peft import LoraConfig, PeftModel, get_peft_model

    if adapter_path is not None and Path(adapter_path).is_dir():
        load_dir = Path(adapter_path)
        if not (load_dir / "adapter_config.json").is_file() and (load_dir / adapter_name / "adapter_config.json").is_file():
            load_dir = load_dir / adapter_name
        peft_model = PeftModel.from_pretrained(vlm_model, str(load_dir), adapter_name=adapter_name)
    else:
        targets = discover_vlm_only_lora_targets(vlm_model)
        if not targets:
            raise RuntimeError("No eligible VLM-only linear layers discovered for Plan B Code LoRA")
        cfg = LoraConfig(
            r=int(r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            bias="none",
            target_modules=targets,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(vlm_model, cfg, adapter_name=adapter_name)

    # Audit every created LoRA parameter to ensure 0 action-expert contamination
    action_lora_params = [
        n for n, _ in peft_model.named_parameters() if "lora_" in n and is_forbidden_action_module(n)
    ]
    if action_lora_params:
        raise RuntimeError(f"Zero-Drift Invariant Broken: LoRA attached to action modules: {action_lora_params[:5]}")
    return peft_model


@contextmanager
def wallx_act_mode(model: Any) -> Iterator[None]:
    """System 1 ACT mode: disable PEFT Code LoRA so Wall-OSS continuous flow output is bit-identical (0.0 drift)."""
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        yield


@contextmanager
def wallx_code_mode(model: Any, adapter_name: str = "code_lora") -> Iterator[None]:
    """System 2 Code mode: activate VLM-only Code LoRA for LiteHarness JSON reasoning & tool generation."""
    if hasattr(model, "set_adapter") and hasattr(model, "enable_adapter_layers"):
        model.enable_adapter_layers()
        model.set_adapter(adapter_name)
    yield


def verify_zero_drift_on_module(
    vlm_model: nn.Module,
    forward_action_fn: Any,
    forward_text_fn: Any,
    *,
    adapter_name: str = "code_lora",
) -> dict[str, Any]:
    """Verify max_abs_diff == 0.0 under wallx_act_mode() after attaching a non-zero perturbed Code LoRA."""
    vlm_model.eval()
    with torch.no_grad():
        base_act = forward_action_fn(vlm_model).detach().clone()
        base_txt = forward_text_fn(vlm_model).detach().clone()

    peft_model = attach_or_load_code_lora(vlm_model, adapter_name=adapter_name, r=8, lora_alpha=16, lora_dropout=0.0)
    # Perturb lora_B away from zero so enabled adapter produces real non-zero delta
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)

    peft_model.eval()
    with torch.no_grad():
        with wallx_act_mode(peft_model):
            dis_act = forward_action_fn(peft_model).detach().clone()
            dis_txt = forward_text_fn(peft_model).detach().clone()
        with wallx_code_mode(peft_model, adapter_name=adapter_name):
            en_txt = forward_text_fn(peft_model).detach().clone()

    act_diff = float((dis_act - base_act).abs().max().item())
    txt_diff = float((dis_txt - base_txt).abs().max().item())
    en_delta = float((en_txt - base_txt).abs().max().item())
    lora_cnt = sum(1 for n, _ in peft_model.named_parameters() if "lora_A" in n)
    action_lora_cnt = sum(
        1 for n, _ in peft_model.named_parameters() if "lora_" in n and is_forbidden_action_module(n)
    )
    return {
        "pass_zero_drift": act_diff == 0.0 and txt_diff == 0.0 and en_delta > 0.0 and action_lora_cnt == 0,
        "max_abs_diff_action_disabled": act_diff,
        "max_abs_diff_text_disabled": txt_diff,
        "enabled_text_delta": round(en_delta, 6),
        "lora_target_count": lora_cnt,
        "action_expert_lora_count": action_lora_cnt,
    }
