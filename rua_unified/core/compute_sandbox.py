"""Safe AST-whitelisted deterministic Python math, SE(3) pose & logic sandbox for `compute` tool."""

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

_SAFE_ATTRS = frozenset(
    {
        # math
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "hypot", "degrees", "radians",
        "fabs", "floor", "ceil", "pi", "e", "tau", "isfinite", "isclose", "gcd", "lcm", "comb", "perm", "dist",
        # itertools
        "permutations", "combinations", "product", "accumulate", "chain",
        # container methods
        "append", "extend", "pop", "sort", "reverse", "copy", "clear", "count", "index",
        "keys", "values", "items", "get", "update", "add", "remove", "discard", "union", "intersection",
        "strip", "split", "join", "lower", "upper", "replace", "startswith", "endswith",
    }
)


def _validate_ast(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("compute code must be a non-empty string")
    if len(code) > MAX_CODE_CHARS:
        raise ValueError(f"compute code exceeds {MAX_CODE_CHARS} chars")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST construct in compute sandbox: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN_NAMES:
                raise ValueError(f"Disallowed symbol in compute sandbox: {node.id!r}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _SAFE_ATTRS:
                raise ValueError(f"Disallowed attribute access in compute sandbox: {node.attr!r}")
    return tree


def _vec_add(a: list[float], b: list[float]) -> list[float]:
    return [float(x) + float(y) for x, y in zip(a, b)]


def _vec_sub(a: list[float], b: list[float]) -> list[float]:
    return [float(x) - float(y) for x, y in zip(a, b)]


def _vec_norm(a: list[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in a))


def _vec_midpoint(a: list[float], b: list[float]) -> list[float]:
    return [0.5 * (float(x) + float(y)) for x, y in zip(a, b)]


def _rot_z_deg(vec3: list[float], angle_deg: float) -> list[float]:
    r = math.radians(float(angle_deg))
    c, s = math.cos(r), math.sin(r)
    x, y, z = float(vec3[0]), float(vec3[1]), float(vec3[2])
    return [round(c * x - s * y, 4), round(s * x + c * y, 4), round(z, 4)]


def _sandbox_worker(code: str, out_q: Any) -> None:
    try:
        tree = _validate_ast(code)
        safe_builtins = {
            "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
            "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
            "int": int, "len": len, "list": list, "map": map, "max": max, "min": min,
            "pow": pow, "range": range, "reversed": reversed, "round": round, "set": set,
            "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
        }
        env: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "math": math,
            "itertools": itertools,
            "Fraction": fractions.Fraction,
            "vec_add": _vec_add,
            "vec_sub": _vec_sub,
            "vec_norm": _vec_norm,
            "vec_midpoint": _vec_midpoint,
            "rot_z_deg": _rot_z_deg,
        }
        compiled = compile(tree, "<compute_sandbox>", "exec")
        exec(compiled, env, env)
        if "result" in env:
            val = env["result"]
        elif tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = ast.Expression(body=tree.body[-1].value)
            val = eval(compile(last_expr, "<compute_sandbox>", "eval"), env, env)
        else:
            val = {k: v for k, v in env.items() if k not in safe_builtins and k not in ("__builtins__", "math", "itertools", "Fraction", "vec_add", "vec_sub", "vec_norm", "vec_midpoint", "rot_z_deg")}
        out_q.put({"status": "ok", "result": val})
    except Exception as exc:
        out_q.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


def run_safe_compute(code: str, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Execute validated arithmetic/geometry/logic snippet in an isolated subprocess with hard timeout."""
    try:
        _validate_ast(code)
    except Exception as exc:
        return {"status": "rejected_unsafe_code", "error": str(exc)}

    ctx = mp.get_context("spawn")
    q: Any = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_sandbox_worker, args=(code, q), daemon=True)
    proc.start()
    proc.join(timeout=float(timeout_s))
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        return {"status": "timeout", "error": f"compute exceeded {timeout_s:.1f}s"}
    if not q.empty():
        return q.get_nowait()
    return {"status": "error", "error": "compute produced no output"}
