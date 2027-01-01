"""Arithmetic in plan files: `"2.38*femur.max_length + 614"`, `"-0.5*pelvis.hjc_width"`, `"lerp(10, 15, flex)"`.

A plan value that is a string is an expression over the resolved namespace (anatomy/plan/resolve.py): dotted names
(`femur.max_length`, `dial.legs`, `stature`), numbers, + - * / ** %, unary minus, comparisons and `a if c else b`, and the
functions below. Trigonometric functions take and return DEGREES (every plan angle is in degrees). Values are torch scalars,
so an expression is differentiable in the dials it reads. Anything else (attribute calls, subscripts, lambdas) is refused.
"""
from __future__ import annotations

import ast
import math
from functools import lru_cache
from typing import Any, Mapping

import torch

Tensor = torch.Tensor
D2R = math.pi / 180.0


def _f(x):
    return x if isinstance(x, Tensor) else torch.as_tensor(float(x), dtype=torch.float64)


def _clamp(x, lo, hi):
    return torch.clamp(_f(x), min=_f(lo), max=_f(hi))


def _smoothstep(e0, e1, x):
    t = _clamp((_f(x) - _f(e0)) / (_f(e1) - _f(e0)), 0.0, 1.0)
    return t * t * (3 - 2 * t)


FUNCS: dict[str, Any] = {
    "min": lambda *a: torch.stack([_f(x) for x in a]).min(),
    "max": lambda *a: torch.stack([_f(x) for x in a]).max(),
    "abs": lambda x: torch.abs(_f(x)),
    "sqrt": lambda x: torch.sqrt(_f(x)),
    "exp": lambda x: torch.exp(_f(x)),
    "log": lambda x: torch.log(_f(x)),
    "pow": lambda x, y: _f(x) ** _f(y),
    "sin": lambda x: torch.sin(_f(x) * D2R),
    "cos": lambda x: torch.cos(_f(x) * D2R),
    "tan": lambda x: torch.tan(_f(x) * D2R),
    "asin": lambda x: torch.asin(_f(x)) / D2R,
    "acos": lambda x: torch.acos(_f(x)) / D2R,
    "atan": lambda x: torch.atan(_f(x)) / D2R,
    "atan2": lambda y, x: torch.atan2(_f(y), _f(x)) / D2R,
    "clamp": _clamp,
    "lerp": lambda a, b, t: _f(a) + (_f(b) - _f(a)) * _f(t),
    "smoothstep": _smoothstep,
    "sign": lambda x: torch.sign(_f(x)),
}

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: torch.remainder(a, b)}
_CMP = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


class ExprError(ValueError):
    pass


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


class Expr:
    """A compiled expression: `names` it reads, called with a namespace (name → number or tensor) it returns a tensor."""

    def __init__(self, text: str):
        self.text = text
        try:
            self.tree = ast.parse(text, mode="eval").body
        except SyntaxError as e:
            raise ExprError(f"{text!r} is not an expression: {e.msg}.") from None
        self.names: set[str] = set()
        self._check(self.tree)

    def _check(self, n: ast.AST) -> None:
        if isinstance(n, ast.Constant):
            if not isinstance(n.value, (int, float)) or isinstance(n.value, bool):
                raise ExprError(f"{self.text!r}: only numbers may appear as constants.")
        elif isinstance(n, (ast.Name, ast.Attribute)):
            name = _dotted(n)
            if name is None:
                raise ExprError(f"{self.text!r}: only dotted names may be read.")
            self.names.add(name)
        elif isinstance(n, ast.BinOp):
            if type(n.op) not in _BIN:
                raise ExprError(f"{self.text!r}: operator {type(n.op).__name__} is not allowed.")
            self._check(n.left), self._check(n.right)
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd)):
                raise ExprError(f"{self.text!r}: only unary + and - are allowed.")
            self._check(n.operand)
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUNCS or n.keywords:
                raise ExprError(f"{self.text!r}: calls are limited to {', '.join(sorted(FUNCS))}.")
            for a in n.args:
                self._check(a)
        elif isinstance(n, ast.Compare):
            if any(type(o) not in _CMP for o in n.ops):
                raise ExprError(f"{self.text!r}: comparison not allowed.")
            self._check(n.left)
            for c in n.comparators:
                self._check(c)
        elif isinstance(n, ast.IfExp):
            self._check(n.test), self._check(n.body), self._check(n.orelse)
        else:
            raise ExprError(f"{self.text!r}: {type(n).__name__} is not allowed in a plan expression.")

    def __call__(self, ns: Mapping[str, Any]) -> Tensor:
        return _f(self._eval(self.tree, ns))

    def _eval(self, n: ast.AST, ns: Mapping[str, Any]):
        if isinstance(n, ast.Constant):
            return _f(n.value)
        if isinstance(n, (ast.Name, ast.Attribute)):
            name = _dotted(n)
            if name in FUNCS:
                raise ExprError(f"{self.text!r}: {name} is a function.")
            try:
                return _f(ns[name])
            except KeyError:
                raise ExprError(f"{self.text!r} reads {name!r}, which is not resolved.") from None
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](_f(self._eval(n.left, ns)), _f(self._eval(n.right, ns)))
        if isinstance(n, ast.UnaryOp):
            v = _f(self._eval(n.operand, ns))
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Call):
            return FUNCS[n.func.id](*[self._eval(a, ns) for a in n.args])
        if isinstance(n, ast.Compare):
            left = _f(self._eval(n.left, ns))
            result = torch.tensor(True)
            for op, c in zip(n.ops, n.comparators):
                right = _f(self._eval(c, ns))
                result = result & _CMP[type(op)](left, right)
                left = right
            return result.to(torch.float64)
        if isinstance(n, ast.IfExp):
            test = _f(self._eval(n.test, ns))
            return torch.where(test != 0, _f(self._eval(n.body, ns)), _f(self._eval(n.orelse, ns)))
        raise ExprError(f"{self.text!r}: cannot evaluate {type(n).__name__}.")  # pragma: no cover


@lru_cache(maxsize=None)
def compile_expr(text: str) -> Expr:
    return Expr(text)


def names_in(value: Any) -> set[str]:
    """Every name a plan value (number, expression string or nested list of them) reads."""
    if isinstance(value, str):
        return set(compile_expr(value).names)
    if isinstance(value, (list, tuple)):
        out: set[str] = set()
        for v in value:
            out |= names_in(v)
        return out
    return set()


def value(v: Any, ns: Mapping[str, Any]) -> Tensor:
    """A plan value as a tensor: a number, an expression string, or a (nested) list of them (stacked)."""
    if isinstance(v, str):
        return compile_expr(v)(ns)
    if isinstance(v, (list, tuple)):
        return torch.stack([value(x, ns) for x in v])
    if isinstance(v, bool) or v is None:
        raise ExprError(f"{v!r} is not a number or expression.")
    return _f(v)
