"""Zero-privilege static audit (AST).

The Agent-mode harness, the failure monitor, the router glue and the policy factories may only
consume RGB, language and proprioception.  This test parses every module in those layers and
fails if it touches simulator ground truth (object poses, contacts, success oracles) or any
task specific privileged helper.  ``success()`` methods of benchmark adapters are exempt because
they are used for scoring only and never feed a policy/monitor/router input.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCAN = [
    REPO / "rua_unified/core",
    REPO / "rua_unified/adapters",
    REPO / "rua_unified/runtime.py",
    REPO / "rua_dualmode/harness",
    REPO / "rua_dualmode/monitor/kinematic.py",
    REPO / "rua_dualmode/server/policies.py",
    REPO / "benchmarks/common",
]
FORBIDDEN_ATTRIBUTES = {
    "get_contacts",        # physics contacts
    "check_success",       # success oracle
    "get_pose",            # actor (object) ground-truth pose
    "get_actor_pose",
    "get_functional_point",
    "get_target_pose",
}
FORBIDDEN_TOKENS = (
    "recovery_task_priority",
    "functional_matrix",
    "held_mug_placement",
    "live_mug_placement",
    "mug_shape_hypotheses",
    "place_mug_step",
    "grasp_handle",
)
EXEMPT_FUNCTIONS = {"success"}


def _files() -> list[Path]:
    out: list[Path] = []
    for p in SCAN:
        out += sorted(p.rglob("*.py")) if p.is_dir() else [p]
    return out


class _Audit(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[tuple[int, str]] = []
        self._stack: list[str] = []

    def visit_FunctionDef(self, node):  # noqa: N802
        self._stack.append(node.name)
        self.generic_visit(node)
        self._stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node):  # noqa: N802
        if node.attr in FORBIDDEN_ATTRIBUTES and not (set(self._stack) & EXEMPT_FUNCTIONS):
            self.violations.append((node.lineno, node.attr))
        self.generic_visit(node)


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(REPO)))
def test_zero_privilege(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    audit = _Audit()
    audit.visit(tree)
    tokens = [t for t in FORBIDDEN_TOKENS if t in text]
    assert not audit.violations and not tokens, f"{path}: privileged access {audit.violations} tokens {tokens}"


def test_scan_is_not_empty() -> None:
    assert len(_files()) >= 15
