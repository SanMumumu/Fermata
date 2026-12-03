"""Frozen DSL prompt and implementation identity shared by teacher, student and runtime."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from rua_dualmode.libero.agent_harness.lite_units import contract_digest as lite_digest
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint

INSTRUCTIONS = """Generate exactly one Python-like function def recover(target): or def recover(): without prose or code fences.
Use inspect(target, goal=None), correct(operation, target=None, parameters=None, max_steps=None), verify(target=None, expected_effect=None), return_act(reason='').
Correct uses 'delta_mm' with {'xyz':[dx,dy,dz]} in robot-base millimeters (vector length <=120), 'pose' with absolute xyz in meters or 'gripper' with {'command':'open'/'close'/'release'}.
Each tool returns a public receipt with ok, executed, steps, remaining_steps, remaining_calls, finished, value, error. After inspect, read value.target.valid, value.target.position_m, value.robot.eef_position_m using string subscripts. Unknown measurements can be None. After verify, target_delta_m and correspondence report measured object motion. Motion of the robot alone does not prove object motion.
Use local assignments, comparisons, if/else, numeric + - * /, min/max of numbers, abs, list/dict subscripts, and for i in range(N) with literal N=1..8. Call only the four tools and skills supplied in the frozen catalog. No attributes or method calls.
Inspect before a named correction. Return an explicit return_act() to hand off. A plain return ends the current program attempt and allows a feedback-driven revision within the original budget."""


@lru_cache(maxsize=1)
def contract_digest():
    folder = Path(__file__).parent
    files = ("validator.py", "interpreter.py", "runtime.py", "skill_registry.py", "wire.py")
    return fingerprint({"version": "code-recovery-v1", "lite_codec": lite_digest("S5"),
                        "sha256": {name: sha256((folder / name).read_bytes()).hexdigest() for name in files}})
