"""Fast constrained tool-name decoding & O(1) complete-JSON stopping criteria for Harness v2.3."""

from __future__ import annotations

from typing import Any

from rua_dualmode.harness.v2_2.grammar import TOOL_CLOSING_SUFFIXES_V22, CompleteJsonStoppingCriteriaV22
from rua_dualmode.harness.v2_3.protocol import allowed_tools_v23

try:
    from transformers import StoppingCriteria as _StoppingCriteriaBase
except Exception:  # pragma: no cover - sim env without transformers
    class _StoppingCriteriaBase:  # type: ignore[no-redef]
        pass


class AllowedToolNameLogitsProcessorV23:
    """Blocks hallucinated tool names right after '"tool":"' with precomputed token tables (0 encode/step overhead)."""

    def __init__(self, tokenizer: Any, prompt_length: int, *, allow_return_act: bool = True) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.valid_tools = list(allowed_tools_v23(allow_return_act))
        # Precompute allowed next-token IDs for every valid partial prefix of every tool name
        self._prefix_allowed: dict[str, list[int]] = {}
        prefixes: set[str] = {""}
        for t in self.valid_tools:
            for k in range(len(t) + 1):
                prefixes.add(t[:k])
        for partial in prefixes:
            matching = [t for t in self.valid_tools if t.startswith(partial)]
            ids: set[int] = set()
            for t in matching:
                tail = t[len(partial) :]
                for suf in TOOL_CLOSING_SUFFIXES_V22:
                    toks = tokenizer.encode(tail + suf, add_special_tokens=False)
                    if toks:
                        ids.add(int(toks[0]))
            if ids:
                self._prefix_allowed[partial] = sorted(ids)

    def __call__(self, input_ids, scores):
        import torch

        start = max(self.prompt_length, int(input_ids.shape[1]) - 12)
        gen_ids = input_ids[0, start:].tolist()
        if not gen_ids:
            return scores
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        marker = '"tool":'
        pos = text.rfind(marker)
        if pos != -1:
            after = text[pos + len(marker) :].lstrip()
            if after.startswith('"'):
                partial = after[1:]
                if '"' not in partial:
                    allowed = self._prefix_allowed.get(partial)
                    if allowed:
                        mask = torch.full_like(scores, float("-inf"))
                        valid_ids = [tid for tid in allowed if tid < scores.shape[-1]]
                        if valid_ids:
                            mask[:, valid_ids] = scores[:, valid_ids]
                            return mask
        return scores


class CompleteJsonStoppingCriteriaV23(_StoppingCriteriaBase):
    """O(1) fast JSON stopper: only decodes sequence when the newly generated token contains '}'."""

    def __init__(self, tokenizer: Any, prompt_length: int, brace_token_ids: set[int] | None = None) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        if brace_token_ids is not None:
            self._brace_ids = brace_token_ids
        else:
            vocab = tokenizer.get_vocab()
            self._brace_ids = {int(tid) for tok, tid in vocab.items() if "}" in tok}

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if int(input_ids.shape[1]) <= self.prompt_length:
            return False
        last_id = int(input_ids[0, -1].item())
        if last_id not in self._brace_ids:
            return False
        gen_ids = input_ids[0, self.prompt_length :].tolist()
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return CompleteJsonStoppingCriteriaV22.has_complete_json_object(text)


__all__ = [
    "AllowedToolNameLogitsProcessorV23",
    "CompleteJsonStoppingCriteriaV22",
    "CompleteJsonStoppingCriteriaV23",
]
