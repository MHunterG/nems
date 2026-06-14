"""Reverse Polish Notation serialization for EML / extended-vocab trees.

Token alphabet:
    * terminals: '1' (canonical const), other constants like '0', '-1', 'Pi'
      (when present), and variable names 'x', 'y', 'z', ...
    * binary EML op: 'E' (== `Eml(left, right)` node)
    * extended ops: tokens from `eml.ops.OP_ARITY` ('Plus', 'Times', 'Sin', ...)

Stack semantics: each token of arity k pops k items and pushes 1. A complete
program leaves stack height 1.

Compact form (`'11xE1EE'`) only works when every token is a single character.
For extended vocab the canonical form is **space-separated**: `'x y Plus'`.
"""
from __future__ import annotations
from typing import Iterable, List, Sequence

from .ops import OP_ARITY, arity_of, is_op_token
from .tree import Const, Eml, Node, Op, Var

EML_TOKEN = "E"


def to_rpn(node: Node) -> list[str]:
    out: list[str] = []
    _emit(node, out)
    return out


def _emit(node: Node, out: list[str]) -> None:
    if isinstance(node, Eml):
        _emit(node.left, out)
        _emit(node.right, out)
        out.append(EML_TOKEN)
    elif isinstance(node, Op):
        for a in node.args:
            _emit(a, out)
        out.append(node.name)
    elif isinstance(node, Const):
        out.append(node.value)
    elif isinstance(node, Var):
        out.append(node.name)
    else:
        raise TypeError(f"Unknown node type: {type(node)}")


def to_rpn_str(node: Node) -> str:
    """Compact form when every token is single-char (back-compat with pure-EML),
    otherwise space-separated."""
    toks = to_rpn(node)
    if all(len(t) == 1 for t in toks):
        return "".join(toks)
    return " ".join(toks)


_VAR_NAMES = frozenset({"x", "y", "z", "u", "v", "w"})


def from_rpn(tokens: Iterable[str]) -> Node:
    """Build a tree from RPN tokens. Multi-char op tokens are looked up in
    `OP_ARITY`; single-char `'E'` is treated as the canonical Eml node for
    pure-EML compatibility."""
    stack: list[Node] = []
    for t in tokens:
        if t == EML_TOKEN:
            if len(stack) < 2:
                raise ValueError(f"EML applied to stack of height < 2 at token: {t}")
            r = stack.pop()
            l = stack.pop()
            stack.append(Eml(l, r))
        elif t in OP_ARITY:
            ar = arity_of(t)
            if len(stack) < ar:
                raise ValueError(
                    f"op {t!r} (arity {ar}) applied to stack of height {len(stack)}"
                )
            args = tuple(stack[-ar:])
            del stack[-ar:]
            stack.append(Op(t, args))
        elif t in _VAR_NAMES:
            stack.append(Var(t))
        else:
            stack.append(Const(t))
    if len(stack) != 1:
        raise ValueError(
            f"RPN sequence does not produce a single tree (final stack height = {len(stack)})"
        )
    return stack[0]


def from_rpn_str(s: str) -> Node:
    """Parse a compact ('11xE1EE') or space-separated RPN string. Tokenization
    is space-aware first, character-aware second."""
    s = s.strip()
    if not s:
        raise ValueError("empty RPN string")
    if " " in s or "\t" in s or "\n" in s:
        return from_rpn(s.split())
    return from_rpn(list(s))


def validate_prefix(tokens: Sequence[str]) -> int:
    """Return the resulting stack height after processing `tokens`.

    Handles multi-arity ops: each token of arity k requires height ≥ k and
    decrements height by (k - 1).
    """
    h = 0
    for i, t in enumerate(tokens):
        if t == EML_TOKEN:
            if h < 2:
                raise ValueError(f"Stack underflow at position {i}: height={h}")
            h -= 1
        elif t in OP_ARITY:
            ar = arity_of(t)
            if h < ar:
                raise ValueError(
                    f"Stack underflow for op {t!r} (arity {ar}) at position {i}: height={h}"
                )
            h -= ar - 1
        else:
            h += 1
    return h


def is_complete_rpn(tokens: Sequence[str]) -> bool:
    try:
        return validate_prefix(tokens) == 1
    except ValueError:
        return False
