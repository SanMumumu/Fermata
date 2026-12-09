"""Gate 0: ``disable_adapter()`` zero-drift self-check.

The dual-mode claim is that ACT mode with a Code LoRA attached is *bit-identical* to the
released VLA.  Three levels:

1. ``test_native_forward_enters_disable_adapter`` -- the serving path always gates the adapter.
2. ``test_peft_disable_adapter_is_bit_exact``    -- CPU check on a small transformer with a
   non-zero LoRA: adapter-off output == base output (max |diff| == 0), adapter-on differs.
3. ``test_gate0_released_checkpoint``           -- opt-in full check on the real StarVLA
   checkpoint (GPU).  Set ``FERMATA_GATE0_CHECKPOINT=/path/to/steps_XXXX_pytorch_model.pt``.

Run: ``pytest tests/test_gate0_zero_drift.py -v``
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import pytest


def test_native_forward_enters_disable_adapter() -> None:
    from threading import RLock

    from fermata.server.native_forward import native_forward

    calls = []

    class VLM:
        @contextmanager
        def disable_adapter(self):
            calls.append("enter")
            yield
            calls.append("exit")

    class Native:
        def predict_action(self, examples, **kw):
            assert calls == ["enter"], "action must be computed while the adapter is disabled"
            return {"actions": examples}

    class Policy:
        mode_lock = RLock()
        has_adapter = True
        vlm = type("V", (), {"model": VLM()})()
        native = Native()

    assert native_forward(Policy(), [1], lambda x: x) == [1]
    assert calls == ["enter", "exit"]


def test_peft_disable_adapter_is_bit_exact() -> None:
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    torch.manual_seed(0)

    class Block(torch.nn.Module):
        def __init__(self, d=32):
            super().__init__()
            self.q_proj = torch.nn.Linear(d, d)
            self.v_proj = torch.nn.Linear(d, d)
            self.o_proj = torch.nn.Linear(d, d)

        def forward(self, x):
            return x + self.o_proj(torch.tanh(self.q_proj(x)) * self.v_proj(x))

    base = torch.nn.Sequential(Block(), Block()).eval()
    x = torch.randn(4, 7, 32)
    with torch.no_grad():
        reference = base(x).clone()
    cfg = peft.LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj", "o_proj"], lora_dropout=0.0)
    model = peft.get_peft_model(base, cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.5)  # make the adapter non-trivial
        enabled = model(x)
        with model.disable_adapter():
            disabled = model(x)
        after = model(x)
    assert float((disabled - reference).abs().max()) == 0.0, "ACT drift with adapter disabled"
    assert float((enabled - reference).abs().max()) > 1e-4, "LoRA had no effect; test is vacuous"
    assert torch.equal(enabled, after), "disable_adapter() must restore the adapter on exit"


@pytest.mark.skipif(not os.environ.get("FERMATA_GATE0_CHECKPOINT"), reason="set FERMATA_GATE0_CHECKPOINT to run")
def test_gate0_released_checkpoint() -> None:
    torch = pytest.importorskip("torch")
    from fermata.server.lora_model import act_mode, attach_fresh_code_lora, load_lora_model

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    model, codec, audit = load_lora_model(os.environ["FERMATA_GATE0_CHECKPOINT"], verify_sha=False)
    torch.manual_seed(0)
    vlm = model.qwen_vl_interface
    probe = torch.randint(0, 1000, (1, 64), device="cuda")

    def hidden():
        with torch.no_grad():
            return vlm.model(input_ids=probe, output_hidden_states=True).hidden_states[-1].float().clone()

    reference = hidden()
    attach_fresh_code_lora(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.02)
    with act_mode(model):
        gated = hidden()
    enabled = hidden()
    assert float((gated - reference).abs().max()) == 0.0
    assert float((enabled - reference).abs().max()) > 0.0
