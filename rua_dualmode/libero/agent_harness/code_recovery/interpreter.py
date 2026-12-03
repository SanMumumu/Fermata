"""Interpret validated syntax as a resumable stream of literal Lite calls."""
from __future__ import annotations

import ast
import math
import operator

from rua_dualmode.libero.agent_harness.code_recovery.validator import MAX_NUMBER, MATH, TOOLS, ProgramError, validate_program
from rua_dualmode.libero.agent_harness.lite_units import decode_program
from rua_dualmode.libero.agent_harness.lite_wire import RECEIPT_KEYS

ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
           ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
MAX_INSTRUCTIONS = 4096


def number(value):
    if type(value) not in (int, float) or abs(value) > MAX_NUMBER or not math.isfinite(value):
        raise ProgramError("arithmetic requires finite, bounded real numbers")
    return value


def check_container(value):
    # Count the expanded tree, including repeated references. Comparisons and literal
    # serialization then have a fixed cost even when locals are reused in composites.
    pending = [value]
    count = 0
    while pending:
        item = pending.pop()
        count += 1
        if count > 4096:
            raise ProgramError("value exceeds the data budget")
        if type(item) in (dict, list):
            if len(item) > 256:
                raise ProgramError("container exceeds the data budget")
            if type(item) is dict:
                if any(type(k) is not str or len(k) > 256 for k in item):
                    raise ProgramError("expected short public field names")
                pending.extend(item.values())
            else:
                pending.extend(item)
        elif type(item) in (int, float):
            number(item)
        elif type(item) is str and len(item) <= 2048:
            pass
        elif item is not None and type(item) is not bool:
            raise ProgramError("expected bounded public JSON data")
    return value


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class ProgramSession:
    """Send each yielded call to LiteRecovery.step and feed its real receipt back once."""

    def __init__(self, source, *, target=None, skills=None):
        if target is not None and (type(target) is not str or len(target) > 160):
            raise ProgramError("target requires a public short string")
        self.program = validate_program(source, skills=skills)
        self.skills = skills
        self.instructions_left = MAX_INSTRUCTIONS
        self.model_call = self.native_call = self.tool_name = self.current_skill = None
        self.finished = False
        self.result = None
        self._started = False
        self._stream = self._function(self.program, target)

    def _tick(self):
        self.instructions_left -= 1
        if self.instructions_left < 0:
            raise ProgramError("instruction budget exhausted")

    def next_call(self, receipt=None):
        if self.finished:
            if receipt is not None:
                raise ProgramError("program has already ended")
            return None
        try:
            if not self._started:
                if receipt is not None:
                    raise ProgramError("unexpected initial receipt")
                self._started = True
                return next(self._stream)
            if (type(receipt) is not dict or set(receipt) != RECEIPT_KEYS
                    or receipt["call"] != self.tool_name or type(receipt["finished"]) is not bool):
                raise ProgramError("expected the pending tool's public Lite receipt")
            check_container(receipt)
            if receipt["finished"]:
                self.finished = True
                self._stream.close()
                return None
            return self._stream.send(receipt)
        except StopIteration as ended:
            self.finished = True
            self.result = ended.value
            return None
        except (ValueError, KeyError, IndexError, TypeError, ArithmeticError, RecursionError) as exc:
            self.finished = True
            self._stream.close()
            raise ProgramError(str(exc)) from None

    def _function(self, program, value):
        scope = {program.parameter: value} if program.parameter else {}
        try:
            yield from self._block(program.function.body, scope)
        except _Return as ended:
            return ended.value

    def _block(self, statements, scope):
        for n in statements:
            self._tick()
            if isinstance(n, ast.Assign):
                scope[n.targets[0].id] = yield from self._expr(n.value, scope)
            elif isinstance(n, ast.Expr):
                yield from self._expr(n.value, scope)
            elif isinstance(n, ast.Return):
                value = (yield from self._expr(n.value, scope)) if n.value else None
                raise _Return(value)
            elif isinstance(n, ast.If):
                test = yield from self._expr(n.test, scope)
                yield from self._block(n.body if test else n.orelse, scope)
            elif isinstance(n, ast.For):
                for i in range(n.iter.args[0].value):
                    scope[n.target.id] = i
                    yield from self._block(n.body, scope)
            else:
                raise ProgramError("unexpected statement")

    def _expr(self, n, scope):
        self._tick()
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return scope[n.id]
        if isinstance(n, ast.Subscript):
            obj = yield from self._expr(n.value, scope)
            key = yield from self._expr(n.slice, scope)
            if not ((type(obj) is list and type(key) is int) or (type(obj) is dict and type(key) is str)):
                raise ProgramError("subscript a list by index or public dict by field name")
            return obj[key]
        if isinstance(n, (ast.List, ast.Dict)):
            values = []
            for child in n.elts if isinstance(n, ast.List) else n.values:
                values.append((yield from self._expr(child, scope)))
            if isinstance(n, ast.Dict):
                return check_container(dict(zip((k.value for k in n.keys), values)))
            return check_container(values)
        if isinstance(n, ast.IfExp):
            test = yield from self._expr(n.test, scope)
            return (yield from self._expr(n.body if test else n.orelse, scope))
        if isinstance(n, ast.UnaryOp):
            value = yield from self._expr(n.operand, scope)
            if isinstance(n.op, ast.Not):
                return not value
            return -number(value) if isinstance(n.op, ast.USub) else number(value)
        if isinstance(n, ast.BinOp):
            left = yield from self._expr(n.left, scope)
            right = yield from self._expr(n.right, scope)
            if isinstance(n.op, ast.Add) and type(left) is type(right) is str:
                if len(left) + len(right) > 160:
                    raise ProgramError("target or message exceeds the string budget")
                return left + right
            return number(ARITHMETIC[type(n.op)](number(left), number(right)))
        if isinstance(n, ast.Compare):
            left = yield from self._expr(n.left, scope)
            for op, item in zip(n.ops, n.comparators):
                right = yield from self._expr(item, scope)
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.BoolOp):
            for item in n.values:
                value = yield from self._expr(item, scope)
                if bool(value) == isinstance(n.op, ast.Or):
                    break
            return value
        if isinstance(n, ast.Call):
            args, kwargs = [], {}
            for item in n.args:
                args.append((yield from self._expr(item, scope)))
            for kw in n.keywords:
                kwargs[kw.arg] = yield from self._expr(kw.value, scope)
            name = n.func.id
            if name in MATH:
                op = {"abs": abs, "min": min, "max": max}[name]
                return op(*(number(a) for a in args))
            if name in TOOLS:
                parts = [repr(a) for a in args] + [k + "=" + repr(v) for k, v in kwargs.items()]
                self.model_call = name + "(" + ", ".join(parts) + ")"
                self.native_call = decode_program(self.model_call)
                self.tool_name = name
                return (yield self.native_call)
            skill = self.skills.program(name)
            arg = args[0] if args else kwargs.get(skill.parameter)
            if skill.parameter and (type(arg) is not str or not 0 < len(arg) <= 160):
                raise ProgramError("skill target must be a short public string")
            self.current_skill = name
            try:
                return (yield from self._function(skill, arg))
            finally:
                self.current_skill = None
        raise ProgramError("unexpected expression")
