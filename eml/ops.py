"""Extended-vocabulary operator table for Track A search.

Adds Plus/Times/Sin/Cos/... as first-class search primitives in addition to the
binary `eml` operator. Each op has a fixed arity, a numeric implementation, and
a string token used in RPN serialization. Pure-EML semantics are preserved:
the `E` op (binary) is the original eml(x,y) = exp(x) − ln(y).

The numeric implementation is numpy-complex128 with errstate suppression so
intermediate inf/NaN propagate without raising — same convention as
`eml/numeric.py`.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional

import numpy as np


# numpy errstate context shared with eml.numeric
_ERRSTATE = {"divide": "ignore", "invalid": "ignore", "over": "ignore", "under": "ignore"}


# ----- Arity table --------------------------------------------------------
# Each operator's arity. The terminal tokens (Const, Var) are not in this table.
# Note: 'E' is the canonical EML binary op; 'Eml' is an alias.
OP_ARITY: dict[str, int] = {
    "E": 2,
    "Plus": 2,
    "Minus": 2,
    "Times": 2,
    "Divide": 2,
    "Power": 2,
    "LogB": 2,        # LogB[base, x] = ln(x) / ln(base)
    "Hypot": 2,
    "Avg": 2,
    # Unary
    "Neg": 1,
    "Inv": 1,
    "Half": 1,
    "Sqrt": 1,
    "Sqr": 1,
    "Exp": 1,
    "Log": 1,
    "Sin": 1,
    "Cos": 1,
    "Tan": 1,
    "Sinh": 1,
    "Cosh": 1,
    "Tanh": 1,
    "ArcSin": 1,
    "ArcCos": 1,
    "ArcTan": 1,
    "ArcSinh": 1,
    "ArcCosh": 1,
    "ArcTanh": 1,
    "Abs": 1,
    "Sigmoid": 1,
}


def is_op_token(t: str) -> bool:
    return t in OP_ARITY


def arity_of(name: str) -> int:
    if name not in OP_ARITY:
        raise KeyError(f"unknown op {name!r}")
    return OP_ARITY[name]


# ----- Numeric implementations -------------------------------------------

C0 = np.complex128(0)
C1 = np.complex128(1)


def _eml(a, b):
    return np.exp(a) - np.log(b)


# All implementations take numpy complex128 (or compatible) and return same.
# They run inside np.errstate(...) so non-finite intermediates propagate.
_OP_IMPL: dict[str, Callable[..., Any]] = {
    "E": _eml,
    "Plus": lambda a, b: a + b,
    "Minus": lambda a, b: a - b,
    "Times": lambda a, b: a * b,
    "Divide": lambda a, b: a / b,
    "Power": lambda a, b: np.power(a, b),
    "LogB": lambda b, x: np.log(x) / np.log(b),
    "Hypot": lambda a, b: np.sqrt(a * a + b * b),
    "Avg": lambda a, b: (a + b) / 2,
    "Neg": lambda x: -x,
    "Inv": lambda x: 1 / x,
    "Half": lambda x: x / 2,
    "Sqrt": np.sqrt,
    "Sqr": lambda x: x * x,
    "Exp": np.exp,
    "Log": np.log,
    "Sin": np.sin,
    "Cos": np.cos,
    "Tan": np.tan,
    "Sinh": np.sinh,
    "Cosh": np.cosh,
    "Tanh": np.tanh,
    "ArcSin": np.arcsin,
    "ArcCos": np.arccos,
    "ArcTan": np.arctan,
    "ArcSinh": np.arcsinh,
    "ArcCosh": np.arccosh,
    "ArcTanh": np.arctanh,
    "Abs": np.abs,
    "Sigmoid": lambda x: 1 / (1 + np.exp(-x)),
}


def apply_op(name: str, args: tuple) -> Optional[np.complex128]:
    """Apply named op with positional args (already numpy complex128).
    Returns numpy complex (possibly inf/nan — caller filters), or None on KeyError."""
    fn = _OP_IMPL.get(name)
    if fn is None:
        return None
    expected = OP_ARITY.get(name, len(args))
    if len(args) != expected:
        return None
    with np.errstate(**_ERRSTATE):
        try:
            v = fn(*args)
        except (TypeError, ValueError, OverflowError):
            return None
    return v


# ----- Vocabulary helpers -------------------------------------------------

# Tier presets — convenient batches of ops to expose to search/policy.
TIER_BASE = ("E",)  # just EML, equivalent to pure-EML grammar
TIER_BASIC = (
    "E", "Plus", "Minus", "Times", "Divide",
    "Exp", "Log", "Neg", "Inv", "Half", "Sqr", "Sqrt",
)
TIER_TRIG = TIER_BASIC + (
    "Sin", "Cos", "Tan", "Sinh", "Cosh", "Tanh",
    "ArcSin", "ArcCos", "ArcTan", "ArcSinh", "ArcCosh", "ArcTanh",
)
TIER_ALL = tuple(OP_ARITY.keys())


def vocab_for(arity: int, ops: tuple[str, ...] = TIER_BASIC) -> list[str]:
    """Build a token vocabulary: '1', then variables (x, y, ...), then op tokens."""
    var_names = ["x", "y", "z"][:max(arity, 1)]
    return ["1"] + list(var_names) + list(ops)
