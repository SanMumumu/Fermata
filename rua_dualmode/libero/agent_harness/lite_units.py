"""Lossless decimal units for the S5 model output; the controller always consumes meters."""
import ast
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path

from rua_dualmode.libero.agent_harness.lite_recovery import LITE_INSTRUCTIONS, literal_call, parse_call
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint


def instructions(variant):
    if variant != "S5":
        return LITE_INSTRUCTIONS
    return LITE_INSTRUCTIONS.replace(
        "correct('delta', target=None, parameters={'xyz':[dx,dy,dz]}, max_steps=32) moves the end effector by a relative translation in robot-base meters.",
        "correct('delta_mm', target=None, parameters={'xyz':[dx,dy,dz]}, max_steps=32) moves the end effector by a relative translation in robot-base millimeters. Real-valued dx,dy,dz are allowed. The maximum vector length is 120 mm. Past receipts and executed programs use the controller's original meter units. Absolute poses still use meters.",
    )


@lru_cache(maxsize=5)
def contract_digest(variant):
    if variant != "S5":
        return fingerprint(LITE_INSTRUCTIONS)
    return fingerprint({"canonical_api":LITE_INSTRUCTIONS, "model_api":instructions(variant),
                        "history":"S4", "codec":"literal-decimal-millimeters-v1",
                        "implementation":sha256(Path(__file__).read_bytes()).hexdigest()})


def argument(call, key, position):
    if len(call.args) > position:
        return call.args[position]
    return next((kw.value for kw in call.keywords if kw.arg == key),None)


def shift(value, places):
    sign, digits, exp = value.as_tuple()
    x = Decimal((sign, digits, exp + places))
    if x.is_zero():
        return "-0.0" if x.is_signed() else "0"
    if x.adjusted() < -8:
        return str(x)
    text = format(x, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def numeric_literal(source, node, *, from_meters):
    value = ast.literal_eval(node)
    if type(value) not in {int,float} or (isinstance(value,float) and not math.isfinite(value)):
        raise ValueError("xyz requires three finite real numbers")
    if from_meters or isinstance(value,int) or value == 0:
        # Shortest round-tripping decimal of the actual native Python value.
        return Decimal(str(value))
    operand = node.operand if isinstance(node, ast.UnaryOp) else node
    if not isinstance(operand,ast.Constant) or type(operand.value) is not float:
        raise ValueError("Use real numeric literals for xyz")
    # Retain all emitted decimal digits. Parsing mm into a binary float before
    # converting to m would round twice for some valid native displacements.
    number = Decimal(ast.get_source_segment(source,operand).replace("_",""))
    return number.copy_negate() if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub) else number


def translate_delta(source, call, dest, places):
    """Replace only the operation token and xyz literals, including in multiline programs."""
    source = source.strip()
    op = argument(call,"operation",0)
    parameters = argument(call,"parameters",2)
    if not isinstance(parameters,ast.Dict) or len(parameters.keys)!=1 or ast.literal_eval(parameters.keys[0])!="xyz":
        raise ValueError("Delta parameters require only xyz")
    xyz=parameters.values[0]
    if not isinstance(xyz,ast.List) or len(xyz.elts)!=3:
        raise ValueError("xyz requires three finite real numbers")
    replacements = [(op,repr(dest))]
    replacements += [(node,shift(numeric_literal(source,node,from_meters=places>0),places)) for node in xyz.elts]
    code = source.encode("utf8")
    starts=[0]
    for line in code.splitlines(keepends=True):
        starts.append(starts[-1]+len(line))
    spans=[(starts[n.lineno-1]+n.col_offset, starts[n.end_lineno-1]+n.end_col_offset, text.encode())
           for n,text in replacements]
    for start,end,text in sorted(spans,reverse=True):
        code=code[:start]+text+code[end:]
    return code.decode("utf8")


def decode_program(raw):
    """Compile one S5 output. Invalid output is rejected without alternate parsing or repair."""
    name,params,call=literal_call(raw)
    if name=="correct" and params["operation"]=="delta":
        raise ValueError("S5 relative translations require delta_mm")
    if name=="correct" and params["operation"]=="delta_mm":
        raw=translate_delta(raw,call,"delta",-3)
    parse_call(raw)
    return raw


def supervision(variant, native):
    if variant!="S5":
        return native
    name,params=parse_call(native)
    if name!="correct" or params["operation"]!="delta":
        return native
    _,_,call=literal_call(native)
    encoded=translate_delta(native,call,"delta_mm",3)
    if parse_call(decode_program(encoded))!=(name,params):
        raise ValueError("Millimeter target differs from recorded native teacher action")
    return encoded
