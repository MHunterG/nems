"""Numeric evaluator for EML trees.

Uses NumPy `complex128` for IEEE-754 extended-real arithmetic. The compiler
emits expressions that **rely on** `ln 0 = -inf`, `exp(-inf) = 0`, and inf
propagation (paper Sec. 6: "many derived expressions assume `ln 0 = −∞` and
`e^{−∞} = 0`. Works in IEEE-754 ... fails in plain Python/Julia").

Returns a Python `complex` or `None` if the final value is non-finite or NaN.
Intermediate inf values are allowed and propagated through cleanly.
"""
from __future__ import annotations
import math
from typing import Mapping, Optional

import numpy as np

from .ops import apply_op as _apply_op
from .tree import Const, Eml, Node, Op, Var

# Suppress numpy floating-point warnings during evaluation. EML compiler trees
# legitimately divide by zero / log zero / overflow at intermediate steps and
# rely on IEEE-754 inf propagation to cancel out at the top level.
_ERRSTATE = {"divide": "ignore", "invalid": "ignore", "over": "ignore", "under": "ignore"}

_C0 = np.complex128(0)
_C1 = np.complex128(1)

CONST_VALUES: dict[str, np.complex128] = {
    "0": np.complex128(0),
    "1": np.complex128(1),
    "-1": np.complex128(-1),
    "2": np.complex128(2),
    "Pi": np.complex128(math.pi),
    "E": np.complex128(math.e),
    "I": np.complex128(1j),
    "GoldenRatio": np.complex128((1.0 + math.sqrt(5.0)) / 2.0),
}


def _const_value(s: str) -> Optional[np.complex128]:
    v = CONST_VALUES.get(s)
    if v is not None:
        return v
    try:
        return np.complex128(complex(s))
    except (TypeError, ValueError):
        return None


def _is_finite(z: np.complex128) -> bool:
    return bool(np.isfinite(z.real) and np.isfinite(z.imag))


def evaluate_raw(node: Node, env: Mapping[str, complex]) -> Optional[np.complex128]:
    """Evaluate to numpy complex128, allowing inf intermediates. Returns None on NaN
    or unknown variable."""
    if isinstance(node, Const):
        return _const_value(node.value)
    if isinstance(node, Var):
        v = env.get(node.name)
        if v is None:
            return None
        return np.complex128(v)
    if isinstance(node, Eml):
        with np.errstate(**_ERRSTATE):
            a = evaluate_raw(node.left, env)
            if a is None:
                return None
            b = evaluate_raw(node.right, env)
            if b is None:
                return None
            if np.isnan(a.real) or np.isnan(a.imag) or np.isnan(b.real) or np.isnan(b.imag):
                return None
            return np.exp(a) - np.log(b)
    if isinstance(node, Op):
        # Evaluate children; bail on any unknown var or NaN propagation.
        evaled = []
        for a in node.args:
            v = evaluate_raw(a, env)
            if v is None:
                return None
            if np.isnan(v.real) or np.isnan(v.imag):
                return None
            evaled.append(v)
        return _apply_op(node.name, tuple(evaled))
    raise TypeError(f"Unknown node type: {type(node)}")


def evaluate(node: Node, env: Mapping[str, complex]) -> Optional[complex]:
    """Evaluate to a finite Python complex, or None if the final result is inf/NaN."""
    v = evaluate_raw(node, env)
    if v is None:
        return None
    if not _is_finite(v):
        return None
    if np.isnan(v.real) or np.isnan(v.imag):
        return None
    return complex(v)


def evaluate_batch(node: Node, envs: list[Mapping[str, complex]]) -> Optional[list[complex]]:
    """Evaluate at multiple points. Returns None if any point yields a non-finite final value."""
    out: list[complex] = []
    for env in envs:
        v = evaluate(node, env)
        if v is None:
            return None
        out.append(v)
    return out
