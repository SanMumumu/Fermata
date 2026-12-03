"""Validate one function before any of its statements can reach the controller."""
from __future__ import annotations

import ast
import hashlib
import math
import re
from dataclasses import dataclass

TOOLS = {
    "inspect": (("target", "goal"), 1),
    "correct": (("operation", "target", "parameters", "max_steps"), 1),
    "verify": (("target", "expected_effect"), 0),
    "return_act": (("reason",), 0),
}
MATH = {"min", "max", "abs"}
RESERVED = set(TOOLS) | MATH | {"range"}
BINARY = (ast.Add, ast.Sub, ast.Mult, ast.Div)
COMPARISONS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
               ast.Is, ast.IsNot, ast.In, ast.NotIn)
MAX_SOURCE_BYTES = 8192
MAX_NODES = 700
MAX_ITERATIONS = 8
MAX_NUMBER = 1e9


class ProgramError(ValueError):
    """A deterministic source, budget, or public-data contract error."""


@dataclass(frozen=True)
class Program:
    name: str
    parameter: str | None
    function: ast.FunctionDef
    sha256: str
    tools: tuple[str, ...]


def fail(node, message):
    raise ProgramError(f"line {getattr(node, 'lineno', 1)}: {message}")


def identifier(node, name, reserved):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", name) or name in reserved:
        fail(node, "expected a distinct public name")


def signature(node, names, minimum):
    keys = [k.arg for k in node.keywords]
    used = list(names[:len(node.args)]) + keys
    if (len(node.args) > len(names) or set(used) - set(names) or len(set(used)) != len(used)
            or not set(names[:minimum]) <= set(used)):
        fail(node, f"use {node.func.id}({', '.join(names)})")


class _Validator:
    def __init__(self, skills):
        self.skills = skills
        self.tools = set()
        self.reserved = RESERVED | set(skills.names if skills is not None else ())

    def expression(self, n, scope):
        if isinstance(n, ast.Constant):
            value = n.value
            if value is None or type(value) is bool:
                return
            if type(value) is str and len(value) <= 160:
                return
            if type(value) in (int, float) and abs(value) <= MAX_NUMBER and math.isfinite(value):
                return
            fail(n, "expected a bounded literal")
        elif isinstance(n, ast.Name) and n.id in scope:
            return
        elif isinstance(n, ast.List) and len(n.elts) <= 16:
            children = n.elts
        elif isinstance(n, ast.Dict) and len(n.keys) <= 16:
            keys = [k.value if isinstance(k, ast.Constant) and type(k.value) is str else None for k in n.keys]
            if None in keys or len(set(keys)) != len(keys) or any(len(k) > 80 for k in keys):
                fail(n, "use distinct, short literal string keys")
            children = n.values
        elif isinstance(n, ast.Subscript):
            children = [n.value, n.slice]
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
            children = [n.operand]
        elif isinstance(n, ast.BinOp) and isinstance(n.op, BINARY):
            children = [n.left, n.right]
        elif isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
            children = n.values
        elif isinstance(n, ast.Compare) and all(isinstance(op, COMPARISONS) for op in n.ops):
            for op, rhs in zip(n.ops, n.comparators):
                if isinstance(op, (ast.Is, ast.IsNot)) and not (isinstance(rhs, ast.Constant) and rhs.value is None):
                    fail(n, "identity comparison requires None")
            children = [n.left, *n.comparators]
        elif isinstance(n, ast.IfExp):
            children = [n.test, n.body, n.orelse]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            name = n.func.id
            if name in TOOLS:
                signature(n, *TOOLS[name])
                self.tools.add(name)
            elif name in MATH:
                valid = len(n.args) == 1 if name == "abs" else 2 <= len(n.args) <= 8
                if n.keywords or not valid:
                    fail(n, f"invalid arguments to {name}")
            elif self.skills is not None and name in self.skills.names:
                param = self.skills.program(name).parameter
                signature(n, (param,) if param else (), int(param is not None))
                self.tools.update(self.skills.program(name).tools)
            else:
                fail(n, "unknown tool, math function or frozen skill")
            children = [*n.args, *(k.value for k in n.keywords)]
        else:
            fail(n, "unsupported expression or unbound local")
        for child in children:
            self.expression(child, scope)

    def local(self, n):
        if not isinstance(n, ast.Name):
            fail(n, "assign only to a local name")
        identifier(n, n.id, self.reserved)
        return n.id

    def block(self, statements, scope):
        for n in statements:
            if isinstance(n, ast.Assign) and len(n.targets) == 1:
                self.expression(n.value, scope)
                scope.add(self.local(n.targets[0]))
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                self.expression(n.value, scope)
            elif isinstance(n, ast.Return):
                if n.value:
                    self.expression(n.value, scope)
            elif isinstance(n, ast.If):
                self.expression(n.test, scope)
                scope.update(self.block(n.body, scope.copy()) & self.block(n.orelse, scope.copy()))
            elif isinstance(n, ast.For) and not n.orelse:
                it = n.iter
                if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                        and not it.keywords and len(it.args) == 1 and isinstance(it.args[0], ast.Constant)
                        and type(it.args[0].value) is int and 1 <= it.args[0].value <= MAX_ITERATIONS):
                    fail(n, "for requires range with one literal bound in [1,8]")
                scope.add(self.local(n.target))
                self.block(n.body, scope)
            else:
                fail(n, "unsupported statement")
        return scope


def validate_program(source, *, skills=None):
    """Check every branch, including unreachable branches, without executing any source."""
    if not isinstance(source, str) or not 0 < len(source) <= MAX_SOURCE_BYTES:
        raise ProgramError("expected one short function")
    try:
        raw = source.encode("utf8")
        if len(raw) > MAX_SOURCE_BYTES:
            raise ProgramError("source exceeds byte limit")
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, UnicodeError, ValueError) as exc:
        raise ProgramError(f"invalid source: {exc}") from None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ProgramError("expected exactly one function definition")
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ProgramError("program exceeds AST budget")
    fn = tree.body[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or getattr(fn, "type_params", ()) or args.posonlyargs
            or args.kwonlyargs or args.vararg or args.kwarg or args.defaults or len(args.args) > 1
            or any(a.annotation for a in args.args)):
        fail(fn, "use def name(target) or def name() without annotations or defaults")
    visitor = _Validator(skills)
    identifier(fn, fn.name, visitor.reserved)
    visitor.reserved.add(fn.name)
    param = args.args[0].arg if args.args else None
    if param is not None:
        identifier(fn, param, visitor.reserved)
    try:
        visitor.block(fn.body, {param} if param is not None else set())
    except RecursionError:
        raise ProgramError("program nesting too deep") from None
    return Program(fn.name, param, fn, hashlib.sha256(raw).hexdigest(), tuple(sorted(visitor.tools)))
