"""Base abstraction for One-Model Dual-Mode backbones with strict 0.0 zero-drift surgical LoRA toggling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np

from rua_unified.embodiment import BackboneBinding

FORBIDDEN_ACTION_SUBSTRINGS: tuple[str, ...] = (
    "_action",
    "action_model",
    "action_expert",
    "action_head",
    "action_preprocessor",
    "action_proj",
    "pi_head",
    "flow_head",
    "diffusion",
    "refiner",
    "lm_head",
    "embed_tokens",
    "visual",
    "vision_tower",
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
    """Return True if a module path touches any action head, refiner, embedding, or vision tower."""
    low = module_name.lower()
    return any(tok in low for tok in FORBIDDEN_ACTION_SUBSTRINGS)


def discover_surgical_vlm_lora_targets(
    model: Any,
    *,
    allowed_suffixes: tuple[str, ...] = VLM_LINEAR_SUFFIXES,
    extra_forbidden: tuple[str, ...] = (),
) -> list[str]:
    """Discover VLM-only nn.Linear layers strictly excluding all action-head / refiner / vision layers."""
    import torch.nn as nn

    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if is_forbidden_action_module(name) or any(tok in low for tok in extra_forbidden):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in allowed_suffixes:
            targets.append(name)

    leaked = [t for t in targets if is_forbidden_action_module(t)]
    if leaked:
        raise RuntimeError(f"Zero-Drift Invariant Violated: action module leaked into VLM targets: {leaked[:5]}")
    return targets


def extract_endogenous_query_features(hidden_states: np.ndarray | Any) -> dict[str, Any]:
    """Extract zero-re-encoding endogenous query statistics (h_first, h_mean, h_std_norm) from [1, Q, D] or [Q, D]."""
    arr = hidden_states.detach().float().cpu().numpy() if hasattr(hidden_states, "detach") else np.asarray(hidden_states, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError(f"Expected 2D/3D hidden query tensor, got shape={arr.shape}")
    arr = arr.astype(np.float32, copy=False)
    h_first = arr[0].copy()
    h_mean = arr.mean(axis=0).astype(np.float32)
    h_std_norm = float(np.linalg.norm(arr.std(axis=0))) if arr.shape[0] > 1 else 0.0
    return {
        "h_first": h_first,
        "h_mean": h_mean,
        "h_std_norm": h_std_norm,
        "query_tokens": int(arr.shape[0]),
        "hidden_dim": int(arr.shape[1]),
    }


class _SurgicalLoRALinear:
    """Lightweight multi-adapter linear wrapper matching PEFT disable_adapter() semantics bit-for-bit."""

    @staticmethod
    def build_module(base_linear: Any, adapter_specs: dict[str, tuple[int, float]]) -> Any:
        import math
        import torch
        import torch.nn as nn

        class MultiAdapterLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_layer = base_linear
                self.base_layer.weight.requires_grad_(False)
                if self.base_layer.bias is not None:
                    self.base_layer.bias.requires_grad_(False)
                self.lora_A = nn.ParameterDict()
                self.lora_B = nn.ParameterDict()
                self.scaling: dict[str, float] = {}
                self.active_adapter: str | None = None
                self.adapters_disabled: bool = False
                in_f, out_f = int(base_linear.in_features), int(base_linear.out_features)
                for name, (r, alpha) in adapter_specs.items():
                    pa = nn.Parameter(torch.empty((r, in_f), dtype=base_linear.weight.dtype, device=base_linear.weight.device))
                    pb = nn.Parameter(torch.zeros((out_f, r), dtype=base_linear.weight.dtype, device=base_linear.weight.device))
                    nn.init.kaiming_uniform_(pa, a=math.sqrt(5))
                    self.lora_A[name] = pa
                    self.lora_B[name] = pb
                    self.scaling[name] = float(alpha) / float(r)
                    if self.active_adapter is None:
                        self.active_adapter = name

            def forward(self, x: Any) -> Any:
                out = self.base_layer(x)
                if self.adapters_disabled or self.active_adapter is None or self.active_adapter not in self.lora_A:
                    return out
                a = self.lora_A[self.active_adapter]
                b = self.lora_B[self.active_adapter]
                delta = (x @ a.t()) @ b.t()
                return out + delta * self.scaling[self.active_adapter]

        return MultiAdapterLinear()


class SurgicalDualLoRAWrapper:
    """Host-agnostic multi-adapter controller supporting `code_lora` + optional `contact_lora` with 0.0 disable drift."""

    def __init__(self, model: Any, target_modules: list[str], adapter_specs: dict[str, tuple[int, float]]) -> None:
        self.model = model
        self.target_modules = list(target_modules)
        self.adapter_specs = dict(adapter_specs)
        self._wrapped_layers: list[Any] = []
        for full_name in self.target_modules:
            if "." in full_name:
                parent_name, child_name = full_name.rsplit(".", 1)
                parent = self._get_submodule(model, parent_name)
            else:
                parent, child_name = model, full_name
            orig = getattr(parent, child_name)
            wrapped = _SurgicalLoRALinear.build_module(orig, self.adapter_specs)
            setattr(parent, child_name, wrapped)
            self._wrapped_layers.append(wrapped)

    @staticmethod
    def _get_submodule(root: Any, path: str) -> Any:
        cur = root
        for part in path.split("."):
            cur = getattr(cur, part)
        return cur

    def set_adapter(self, adapter_name: str) -> None:
        if adapter_name not in self.adapter_specs:
            raise KeyError(f"Unknown adapter {adapter_name!r}; available={sorted(self.adapter_specs)}")
        for layer in self._wrapped_layers:
            layer.adapters_disabled = False
            layer.active_adapter = adapter_name

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = [layer.adapters_disabled for layer in self._wrapped_layers]
        for layer in self._wrapped_layers:
            layer.adapters_disabled = True
        try:
            yield
        finally:
            for layer, state in zip(self._wrapped_layers, prev):
                layer.adapters_disabled = state

    def named_parameters(self) -> Any:
        return self.model.named_parameters()

    def parameters(self) -> Any:
        return self.model.parameters()

    def eval(self) -> "SurgicalDualLoRAWrapper":
        self.model.eval()
        return self


class DualModeBackboneAdapter(ABC):
    """Unified interface for all System 1 VLA backbones in `rua_unified`."""

    family_name: str = "Base"

    def __init__(self, binding: BackboneBinding) -> None:
        self.binding = binding

    @abstractmethod
    def vlm_linear_suffixes(self) -> tuple[str, ...]:
        """Allowed VLM-only linear suffixes for surgical LoRA attachment."""

    @abstractmethod
    def extra_forbidden_substrings(self) -> tuple[str, ...]:
        """Backbone-specific action-head module tokens strictly excluded from LoRA."""

    def discover_targets(self, vlm_or_full_model: Any) -> list[str]:
        return discover_surgical_vlm_lora_targets(
            vlm_or_full_model,
            allowed_suffixes=self.vlm_linear_suffixes(),
            extra_forbidden=self.extra_forbidden_substrings(),
        )

    def attach_adapters(
        self,
        model: Any,
        *,
        code_rank: int = 32,
        code_alpha: int = 64,
        include_contact_lora: bool = False,
        contact_rank: int = 16,
        contact_alpha: int = 32,
    ) -> SurgicalDualLoRAWrapper:
        """Attach surgical VLM-only `code_lora` (and optional `contact_lora`) while freezing all base & action params."""
        for p in model.parameters():
            p.requires_grad_(False)
        targets = self.discover_targets(model)
        if not targets:
            raise RuntimeError(f"No VLM-only LoRA targets discovered for {self.family_name}")
        specs: dict[str, tuple[int, float]] = {"code_lora": (int(code_rank), float(code_alpha))}
        if include_contact_lora:
            specs["contact_lora"] = (int(contact_rank), float(contact_alpha))
        wrapper = SurgicalDualLoRAWrapper(model, targets, specs)
        # Hard invariant check: zero LoRA parameters inside forbidden action modules
        bad = [n for n, _ in wrapper.named_parameters() if "lora_" in n and is_forbidden_action_module(n)]
        if bad:
            raise RuntimeError(f"Zero-Drift invariant violated: {bad[:5]}")
        return wrapper

    @contextmanager
    def act_mode(self, wrapped_or_peft: Any) -> Iterator[None]:
        """System 1 ACT mode: disable all LoRA adapters so continuous actions have exact 0.0 drift."""
        if hasattr(wrapped_or_peft, "disable_adapter"):
            with wrapped_or_peft.disable_adapter():
                yield
        else:
            yield

    @contextmanager
    def code_mode(self, wrapped_or_peft: Any, adapter_name: str = "code_lora") -> Iterator[None]:
        """System 2 Code / Contact mode: enable the selected named adapter."""
        if hasattr(wrapped_or_peft, "set_adapter"):
            if hasattr(wrapped_or_peft, "enable_adapter_layers"):
                wrapped_or_peft.enable_adapter_layers()
            wrapped_or_peft.set_adapter(adapter_name)
        yield

    def verify_dual_adapter_zero_drift(
        self,
        model: Any,
        forward_act_fn: Callable[[Any], Any],
        forward_code_fn: Callable[[Any], Any],
        *,
        include_contact_lora: bool = True,
    ) -> dict[str, Any]:
        """Prove max_abs_diff == 0.0 under act_mode() even after perturbing both code_lora & contact_lora."""
        import torch

        model.eval()
        with torch.no_grad():
            base_act = forward_act_fn(model).detach().clone()
            base_code = forward_code_fn(model).detach().clone()

        wrapped = self.attach_adapters(
            model,
            code_rank=8,
            code_alpha=16,
            include_contact_lora=include_contact_lora,
            contact_rank=4,
            contact_alpha=8,
        )
        with torch.no_grad():
            for n, p in wrapped.named_parameters():
                if "lora_B" in n:
                    p.fill_(0.05)

        wrapped.eval()
        with torch.no_grad():
            with self.act_mode(wrapped):
                dis_act = forward_act_fn(wrapped.model).detach().clone()
                dis_code = forward_code_fn(wrapped.model).detach().clone()
            with self.code_mode(wrapped, "code_lora"):
                en_code = forward_code_fn(wrapped.model).detach().clone()
            en_contact_delta = 0.0
            if include_contact_lora:
                with self.code_mode(wrapped, "contact_lora"):
                    en_contact = forward_code_fn(wrapped.model).detach().clone()
                    en_contact_delta = float((en_contact - base_code).abs().max().item())

        act_diff = float((dis_act - base_act).abs().max().item())
        code_diff = float((dis_code - base_code).abs().max().item())
        code_delta = float((en_code - base_code).abs().max().item())
        action_lora_cnt = sum(1 for n, _ in wrapped.named_parameters() if "lora_" in n and is_forbidden_action_module(n))
        return {
            "family": self.family_name,
            "pass_zero_drift": bool(
                act_diff == 0.0
                and code_diff == 0.0
                and code_delta > 0.0
                and (not include_contact_lora or en_contact_delta > 0.0)
                and action_lora_cnt == 0
            ),
            "max_abs_diff_act_disabled": act_diff,
            "max_abs_diff_code_disabled": code_diff,
            "enabled_code_delta": round(code_delta, 6),
            "enabled_contact_delta": round(en_contact_delta, 6),
            "target_module_count": len(wrapped.target_modules),
            "action_head_lora_count": action_lora_cnt,
        }
