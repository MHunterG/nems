"""AST for EML trees, with optional extended-vocabulary `Op` nodes.

Track A grammar (pure EML, original):
    Tree ::= Const | Var | Eml(Tree, Tree)
where `eml(x, y) = exp(x) - ln(y)` and `{1, eml}` is functionally complete
(Odrzywolek, arXiv:2603.21852).

Track A extension (Phase 5):
    Tree ::= Const | Var | Eml(Tree, Tree) | Op(name, args)
`Op` covers Plus, Times, Sin, Cos, ... — see `eml.ops.OP_ARITY`. Eml is kept as
its own node for backward compatibility with all existing pure-EML code; new
code emits `Op("Plus", (x, y))` etc. directly.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterator, Union


@dataclass(frozen=True, slots=True)
class Const:
    value: str

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class Var:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Eml:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"EML[{self.left},{self.right}]"


@dataclass(frozen=True, slots=True)
class Op:
    """Variable-arity extended operator. `name` is one of the keys in
    `eml.ops.OP_ARITY`; `args` is a tuple of subtrees of length `arity_of(name)`.
    """
    name: str
    args: tuple["Node", ...]

    def __str__(self) -> str:
        body = ",".join(str(a) for a in self.args)
        return f"{self.name}[{body}]"


Node = Union[Const, Var, Eml, Op]


def depth(node: Node) -> int:
    if isinstance(node, Eml):
        return 1 + max(depth(node.left), depth(node.right))
    if isinstance(node, Op):
        if not node.args:
            return 0
        return 1 + max(depth(a) for a in node.args)
    return 0


def size(node: Node) -> int:
    """RPN token count == Kolmogorov-style complexity K (paper Sec. 2)."""
    if isinstance(node, Eml):
        return 1 + size(node.left) + size(node.right)
    if isinstance(node, Op):
        return 1 + sum(size(a) for a in node.args)
    return 1


def free_vars(node: Node) -> frozenset[str]:
    if isinstance(node, Eml):
        return free_vars(node.left) | free_vars(node.right)
    if isinstance(node, Op):
        out: frozenset[str] = frozenset()
        for a in node.args:
            out = out | free_vars(a)
        return out
    if isinstance(node, Var):
        return frozenset({node.name})
    return frozenset()


def walk(node: Node) -> Iterator[Node]:
    """Pre-order traversal yielding every subtree."""
    yield node
    if isinstance(node, Eml):
        yield from walk(node.left)
        yield from walk(node.right)
    elif isinstance(node, Op):
        for a in node.args:
            yield from walk(a)


def num_nodes(node: Node) -> int:
    """Total node count (same as size)."""
    return size(node)


def is_internal(node: Node) -> bool:
    """True iff node has children (Eml or Op of arity > 0)."""
    if isinstance(node, Eml):
        return True
    if isinstance(node, Op):
        return bool(node.args)
    return False
