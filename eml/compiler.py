"""Wolfram-style formula → EML tree.

Wraps the vendored `_compiler_vendored.eml_compile_from_string` (which emits
strings of nested `EML[a,b]`) with a tokenizer that produces our `Node` AST.
"""
from __future__ import annotations
from typing import List

from . import _compiler_vendored as _v
from .tree import Const, Eml, Node, Var

_VARS = frozenset({"x", "y", "z", "u", "v", "w"})


def compile_formula(formula: str) -> Node:
    """Compile a Wolfram-style formula like 'Sin[x]', 'Plus[x,y]', or 'Log[x/y]'.

    Output is an EML tree using only `1` (Const) and the formula's free variables (Var)
    as leaves, plus binary `Eml` internal nodes.
    """
    eml_str = _v.eml_compile_from_string(formula)
    return parse_eml_string(eml_str)


def parse_eml_string(s: str) -> Node:
    """Parse the `EML[a,b]` nested-bracket emit format used by the vendored compiler."""
    tokens = _tokenize(s)
    pos = [0]
    node = _parse(tokens, pos)
    if pos[0] != len(tokens):
        raise ValueError(f"Trailing tokens after parse: {tokens[pos[0]:]!r}")
    return node


def _tokenize(s: str) -> List[str]:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c in "[],":
            out.append(c)
            i += 1
            continue
        j = i
        while j < n and not s[j].isspace() and s[j] not in "[],":
            j += 1
        out.append(s[i:j])
        i = j
    return out


def _parse(tokens: list[str], pos: list[int]) -> Node:
    t = tokens[pos[0]]
    pos[0] += 1
    if t == "EML":
        _expect(tokens, pos, "[")
        left = _parse(tokens, pos)
        _expect(tokens, pos, ",")
        right = _parse(tokens, pos)
        _expect(tokens, pos, "]")
        return Eml(left, right)
    if t in _VARS:
        return Var(t)
    return Const(t)


def _expect(tokens: list[str], pos: list[int], want: str) -> None:
    if pos[0] >= len(tokens) or tokens[pos[0]] != want:
        ctx = tokens[max(0, pos[0] - 2):pos[0] + 3]
        raise ValueError(f"Expected {want!r}, got context {ctx!r}")
    pos[0] += 1
