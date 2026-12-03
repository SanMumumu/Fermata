"""Constrained tool-name decoding hook for 4B Code LoRA-50 student under Harness v2.2."""

from __future__ import annotations

from typing import Any

from rua_dualmode.harness.v2_2.protocol import allowed_tools_v22

try:
    from transformers import StoppingCriteria as _StoppingCriteriaBase
except Exception:  # pragma: no cover - sim env without transformers
    class _StoppingCriteriaBase:  # type: ignore[no-redef]
        pass


# Closing quote tokens in Qwen3 BPE frequently merge '"' with following JSON punctuation
# (e.g. '","' = 2198, '"}' = 9207, '"},{"' = merged multi-call separator, '"},' = 14345, '",' = 497).
TOOL_CLOSING_SUFFIXES_V22 = (
    '","',
    '"},{"',
    '"},{',
    '"},',
    '"}]',
    '"}',
    '",',
    '"',
)


class AllowedToolNameLogitsProcessorV22:
    """Blocks hallucinated tool names right after '"tool":"' while permitting BPE-merged closing quotes."""

    def __init__(
        self, tokenizer: Any, prompt_length: int, *, allow_return_act: bool = True, allow_locate: bool = True
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.valid_tools = list(allowed_tools_v22(allow_return_act, allow_locate=allow_locate))

    def __call__(self, input_ids, scores):
        import torch

        gen_ids = input_ids[0, self.prompt_length :].tolist()
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        marker = '"tool":'
        pos = text.rfind(marker)
        if pos != -1:
            after = text[pos + len(marker) :].lstrip()
            if after.startswith('"'):
                partial = after[1:]
                if '"' not in partial:
                    matching = [t for t in self.valid_tools if t.startswith(partial)]
                    if matching:
                        allowed_ids = []
                        for t in matching:
                            tail = t[len(partial) :]
                            for suf in TOOL_CLOSING_SUFFIXES_V22:
                                toks = self.tokenizer.encode(tail + suf, add_special_tokens=False)
                                if toks:
                                    allowed_ids.append(toks[0])
                        if allowed_ids:
                            mask = torch.full_like(scores, float("-inf"))
                            for tid in set(allowed_ids):
                                if tid < scores.shape[-1]:
                                    mask[:, tid] = scores[:, tid]
                            return mask
        return scores


class CompleteJsonStoppingCriteriaV22(_StoppingCriteriaBase):
    """Stops generation immediately once the top-level JSON decision object closes outside string literals."""

    def __init__(self, tokenizer: Any, prompt_length: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)

    @staticmethod
    def has_complete_json_object(text: str) -> bool:
        depth = 0
        started = False
        in_string = False
        escape = False
        for ch in text:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                    started = True
                elif ch == "}":
                    if started:
                        depth -= 1
                        if depth == 0:
                            return True
        return False

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        gen_ids = input_ids[0, self.prompt_length :].tolist()
        if not gen_ids:
            return False
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return self.has_complete_json_object(text)
