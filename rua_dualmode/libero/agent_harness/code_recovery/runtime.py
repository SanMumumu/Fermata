"""Execute generated and revised programs on one already authorized LiteRecovery."""
from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy

from rua_dualmode.libero.agent_harness.code_recovery.interpreter import ProgramSession
from rua_dualmode.libero.agent_harness.code_recovery.validator import ProgramError
from rua_dualmode.libero.agent_harness.lite_recovery import LiteRecovery


class CodeRecoveryRuntime:
    """Each revision observes the prior attempt and inherits its remaining call/step budget."""

    def __init__(self, harness, *, skills=None, max_attempts=2):
        if not isinstance(harness, LiteRecovery):
            raise TypeError("an existing LiteRecovery harness is required")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 8:
            raise ValueError("use 1..8 program attempts per option")
        self.harness = harness
        self.skills = skills
        self.max_attempts = max_attempts
        self.attempts = []
        self.log = harness.directory / "program_attempts.jsonl"
        # An arm directory belongs to a single native continuation.
        if self.log.exists():
            raise FileExistsError(self.log)

    def execute(self, source, *, target=None, source_model, revision_of=None):
        idx = len(self.attempts)
        if idx >= self.max_attempts or (idx == 0 and revision_of is not None) or (
            idx > 0 and (type(revision_of) is not int or revision_of != idx - 1)
        ):
            raise ValueError("expected one new attempt or a revision of the last attempt within budget")
        if not isinstance(source, str) or not isinstance(source_model, str) or not source_model.strip():
            raise ValueError("record the exact source and the generating model or teacher")
        h = self.harness
        if h.completed or h.closed or h.world.done or h.calls_left <= 0 or time.monotonic() >= h.world.deadline:
            raise ValueError("the recovery option has ended")
        raw = source.encode("utf8")
        digest = hashlib.sha256(raw).hexdigest()
        folder = h.directory / "code_sources"
        folder.mkdir(exist_ok=True)
        path = folder / f"{idx:03d}-{digest}.py"
        with path.open("xb") as stream:
            stream.write(raw)
        row = {
            "attempt": idx, "revision_of": revision_of, "source": source, "source_file": str(path.relative_to(h.directory)),
            "source_model": source_model, "code_sha256": digest, "target": target, "function": None,
            "library_sha256": self.skills.digest if self.skills is not None else None,
            "validation": {"ok": False, "error": None}, "tools": [], "result": None, "error": None, "stop": None,
            "start_tick": h.tick, "start_mono_s": time.monotonic(),
        }
        try:
            try:
                session = ProgramSession(source, target=target, skills=self.skills)
            except ProgramError as exc:
                row.update(stop="validation_error", error=str(exc))
                row["validation"]["error"] = str(exc)
                return row
            row["function"] = session.program.name
            row["validation"]["ok"] = True
            receipt = None
            while not h.world.done and time.monotonic() < h.world.deadline:
                native = session.next_call(receipt)
                if native is None:
                    row["result"] = session.result
                    row["stop"] = "function_return"
                    break
                before, started = h.tick, time.monotonic()
                if started >= h.world.deadline:
                    break
                receipt = h.step(native)
                if receipt["steps"] != h.tick - before:
                    raise RuntimeError("Lite receipt disagrees with the live control tick count")
                row["tools"].append({
                    "call": session.tool_name, "model_call": session.model_call, "native_program": native,
                    "receipt": deepcopy(receipt), "before_tick": before, "after_tick": h.tick,
                    "start_mono_s": started, "end_mono_s": time.monotonic(), "skill": session.current_skill,
                })
                if receipt["finished"]:
                    row["stop"] = "return_act" if receipt["call"] == "return_act" else "lite_option_end"
                    break
            if row["stop"] is None:
                row["stop"] = "terminal" if h.world.done else "deadline"
        except ProgramError as exc:
            row.update(stop="program_error", error=str(exc))
        except Exception as exc:
            row.update(stop="infrastructure_error", error=str(exc))
            raise
        finally:
            row.update(end_tick=h.tick, end_mono_s=time.monotonic(), remaining_calls=h.calls_left,
                       remaining_steps=h.remaining_steps)
            with self.log.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.attempts.append(row)
        return row
