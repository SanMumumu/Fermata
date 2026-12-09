"""Restricted AST-whitelisted Python compute sandbox for RoboDojo Open-Vocab equation, number & logic tasks."""

from __future__ import annotations

import ast
import fractions
import itertools
import math
import multiprocessing as mp
from typing import Any

MAX_CODE_CHARS = 2048
DEFAULT_TIMEOUT_S = 2.0

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "type",
        "object",
        "super",
        "breakpoint",
        "memoryview",
        "classmethod",
        "staticmethod",
        "property",
    }
)

_ALLOWED_AST_NODES = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Return,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Lambda,
    ast.IfExp,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Index,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.keyword,
    ast.Starred,
    ast.JoinedStr,
    ast.FormattedValue,
)

_SAFE_MATH_ATTRS = frozenset(
    {
        "sqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "hypot",
        "degrees",
        "radians",
        "floor",
        "ceil",
        "fabs",
        "gcd",
        "lcm",
        "isclose",
        "pi",
        "e",
        "tau",
        "log",
        "log10",
        "exp",
    }
)

_SAFE_ITERTOOLS_ATTRS = frozenset({"permutations", "combinations", "product", "combinations_with_replacement"})


class _SafeNamespace:
    def __init__(self, obj: Any, allowed: frozenset[str]) -> None:
        self._obj = obj
        self._allowed = allowed

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_") or item not in self._allowed:
            raise AttributeError(f"Attribute {item!r} is not permitted in compute sandbox")
        return getattr(self._obj, item)


def validate_compute_ast(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Empty code passed to compute()")
    if len(code) > MAX_CODE_CHARS:
        raise ValueError(f"Code too long ({len(code)} > {MAX_CODE_CHARS} chars)")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("import statements are forbidden in compute()")
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Forbidden syntax node: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _FORBIDDEN_NAMES:
                raise ValueError(f"Forbidden identifier: {node.id!r}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"Forbidden dunder/private attribute: {node.attr!r}")
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
            raise ValueError(f"Forbidden function name: {node.name!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Guard against huge exponentiation DoS
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) > 20:
                raise ValueError("Exponent > 20 rejected")
    return tree


def _dist2d(a: Any, b: Any) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _dist3d(a: Any, b: Any) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def _midpoint(a: Any, b: Any) -> list[float]:
    return [round((float(a[i]) + float(b[i])) / 2.0, 2) for i in range(min(len(a), len(b)))]


def _worker_exec(code: str, out_q: mp.Queue) -> None:
    try:
        tree = validate_compute_ast(code)
        # If final statement is an expression, capture its value as `result`
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            expr_node = tree.body[-1].value
            tree.body[-1] = ast.Assign(
                targets=[ast.Name(id="result", ctx=ast.Store())],
                value=expr_node,
            )
            ast.fix_missing_locations(tree)

        safe_builtins = {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "divmod": divmod,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "pow": pow,
            "range": lambda *a: range(*a) if (len(a) < 2 or abs(a[1] - (a[0] if len(a) >= 2 else 0)) <= 10000) else (_ for _ in ()).throw(ValueError("range too large")),
            "reversed": reversed,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "Fraction": fractions.Fraction,
        }
        env: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "math": _SafeNamespace(math, _SAFE_MATH_ATTRS),
            "itertools": _SafeNamespace(itertools, _SAFE_ITERTOOLS_ATTRS),
            "dist2d": _dist2d,
            "dist3d": _dist3d,
            "midpoint": _midpoint,
        }
        exec(compile(tree, "<compute_sandbox>", "exec"), env, env)
        val = env.get("result")
        if val is None:
            # Fallback to last non-helper user variable
            user_vars = {
                k: repr(v)[:200]
                for k, v in env.items()
                if k not in ("__builtins__", "math", "itertools", "dist2d", "dist3d", "midpoint") and not callable(v)
            }
            val = user_vars
        out_q.put({"ok": True, "result": repr(val)[:600]})
    except Exception as exc:
        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})


def run_compute_sandbox(code: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Execute restricted numeric/logic Python code safely in an isolated child process."""
    try:
        validate_compute_ast(code)
    except Exception as exc:
        return {"ok": False, "status": "rejected", "error": f"{type(exc).__name__}: {exc}"[:300]}

    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue(maxsize=1)
    p = ctx.Process(target=_worker_exec, args=(code, q), daemon=True)
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.kill()
        p.join(timeout=2.0)
        return {"ok": False, "status": "timeout", "error": f"compute() exceeded {timeout_s:.1f}s timeout"}
    if not q.empty():
        res = q.get_nowait()
        return {"ok": bool(res.get("ok")), "status": "ok" if res.get("ok") else "error", **res}
    return {"ok": False, "status": "error", "error": "compute() exited without output"}
