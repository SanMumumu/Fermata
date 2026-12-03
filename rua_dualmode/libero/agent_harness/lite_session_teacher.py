"""Collect a decision from a session teacher using only images and receipts available at this tick."""
import hashlib
import json
import time
import uuid
from pathlib import Path

from PIL import Image

from rua_dualmode.libero.agent_harness.lite_recovery import LITE_INSTRUCTIONS
from rua_dualmode.libero.agent_harness.lite_wire import public_context
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint
from rua_dualmode.libero.benchmark.libero_plus.rpc import PolicyDeadline


class SessionTeacher:
    def __init__(self, spool, *, extra_guide=""):
        self.guide=LITE_INSTRUCTIONS+("\n"+extra_guide if extra_guide else "")
        self.spool = Path(spool)
        self.spool.mkdir(parents=True, exist_ok=True)
        self.rooms = {}

    def decide(self, branch, observation, actions, turns, deadline):
        if branch not in self.rooms:
            room = self.spool / uuid.uuid4().hex
            room.mkdir(mode=0o700)
            self.rooms[branch] = room
        folder = self.rooms[branch] / f"{len(turns):02d}"
        folder.mkdir(mode=0o700)
        hashes = {}
        for name, view in zip(("front", "wrist"), observation.tool_views()):
            file = folder / (name + ".png")
            Image.fromarray(view).save(file)
            hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        data = {
            "task": observation.instruction, "api": self.guide,
            "proprio": observation.proprio.tolist(), "images_sha256": hashes,
            **public_context(actions, turns),
        }
        request_id = fingerprint(data)
        tmp = folder / "request.tmp"
        tmp.write_text(json.dumps({"id": request_id, **data}, allow_nan=False))
        tmp.rename(folder / "request.json")
        reply = folder / "decision.json"
        while not reply.is_file():
            if time.monotonic() >= deadline:
                raise PolicyDeadline("Interactive teacher reached the common episode deadline")
            time.sleep(.2)
        choice = json.loads(reply.read_text())
        if set(choice) != {"id", "program"} or choice["id"] != request_id or not isinstance(choice["program"], str):
            raise ValueError("Teacher answer does not match the pending public observation")
        with (branch / "session_teacher.jsonl").open("a") as f:
            f.write(json.dumps({"turn":len(turns), "request":str(folder/"request.json"), "id":request_id,
                                "decision":str(reply), "decision_sha256":hashlib.sha256(reply.read_bytes()).hexdigest()})+"\n")
        return choice["program"]
