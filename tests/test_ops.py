"""Tests for extended-vocabulary Op nodes (Phase 5a)."""
from __future__ import annotations

import cmath
import math

import numpy as np
import pytest

from eml.canonical import default_probes, equivalent, signature
from eml.numeric import evaluate
from eml.ops import OP_ARITY, TIER_BASIC, apply_op, arity_of, vocab_for
from eml.rpn import EML_TOKEN, from_rpn, from_rpn_str, to_rpn, to_rpn_str, validate_prefix
from eml.tree import Const, Eml, Op, Var, depth, free_vars, size


# ----- Op AST -------------------------------------------------------------

def test_op_construction():
    n = Op("Plus", (Var("x"), Var("y")))
    assert n.name == "Plus"
    assert n.args == (Var("x"), Var("y"))
    assert depth(n) == 1
    assert size(n) == 3
    assert free_vars(n) == frozenset({"x", "y"})


def test_op_unary():
    n = Op("Sin", (Var("x"),))
    assert depth(n) == 1
    assert size(n) == 2


def test_op_nested():
    # x*y + 1: Plus(Times(x, y), 1)
    n = Op("Plus", (Op("Times", (Var("x"), Var("y"))), Const("1")))
    assert size(n) == 5  # x, y, Times, 1, Plus
    assert depth(n) == 2


def test_op_hashable():
    a = Op("Plus", (Var("x"), Var("y")))
    b = Op("Plus", (Var("x"), Var("y")))
    assert a == b
    assert hash(a) == hash(b)
    s = {a, b}
    assert len(s) == 1


# ----- Arity table ---------------------------------------------------------

def test_arity_table_known_ops():
    assert arity_of("Plus") == 2
    assert arity_of("Sin") == 1
    assert arity_of("E") == 2
    assert arity_of("Hypot") == 2


def test_arity_unknown_raises():
    with pytest.raises(KeyError):
        arity_of("DefinitelyNotAnOp")


# ----- Numeric evaluator on Op ---------------------------------------------

def test_eval_plus():
    n = Op("Plus", (Var("x"), Var("y")))
    v = evaluate(n, {"x": 1.5 + 0j, "y": 2.5 + 0j})
    assert v is not None
    assert abs(v - 4.0) < 1e-12


def test_eval_times():
    n = Op("Times", (Var("x"), Var("y")))
    v = evaluate(n, {"x": 3.0 + 0j, "y": 4.0 + 0j})
    assert abs(v - 12.0) < 1e-12


def test_eval_sin():
    n = Op("Sin", (Var("x"),))
    v = evaluate(n, {"x": 0.5 + 0j})
    assert abs(v - cmath.sin(0.5)) < 1e-12


def test_eval_hypot():
    n = Op("Hypot", (Var("x"), Var("y")))
    v = evaluate(n, {"x": 3.0 + 0j, "y": 4.0 + 0j})
    assert abs(v - 5.0) < 1e-12


def test_eval_sigmoid():
    n = Op("Sigmoid", (Var("x"),))
    v = evaluate(n, {"x": 0.0 + 0j})
    assert abs(v - 0.5) < 1e-12


def test_apply_op_overflow_returns_inf_not_none():
    """apply_op returns inf for overflow; None only for unknown name/arity mismatch."""
    big = np.complex128(complex(1000, 0))
    v = apply_op("Exp", (big,))
    # numpy will warn-and-return inf; we expect inf, not None
    assert v is not None
    assert not np.isfinite(v.real)


def test_apply_op_arity_mismatch():
    assert apply_op("Plus", (np.complex128(1),)) is None
    assert apply_op("Sin", (np.complex128(1), np.complex128(2))) is None


def test_apply_op_unknown_name():
    assert apply_op("NotAnOp", (np.complex128(1),)) is None


# ----- RPN with multi-char tokens -----------------------------------------

def test_rpn_op_round_trip():
    n = Op("Plus", (Var("x"), Var("y")))
    toks = to_rpn(n)
    assert toks == ["x", "y", "Plus"]
    assert from_rpn(toks) == n


def test_rpn_str_multi_char_uses_spaces():
    n = Op("Times", (Var("x"), Var("y")))
    s = to_rpn_str(n)
    # Multi-char token → space separated
    assert " " in s
    assert s == "x y Times"


def test_rpn_str_pure_eml_stays_compact():
    """Pure EML trees keep the compact form for back-compat."""
    n = Eml(Const("1"), Var("x"))
    assert to_rpn_str(n) == "1xE"


def test_rpn_validate_prefix_with_ops():
    # x y Plus: terminals push 1+1=2, Plus pops 2 push 1 → height 1
    assert validate_prefix(["x", "y", "Plus"]) == 1
    # x Sin: x pushes, Sin pops 1 push 1 → height 1
    assert validate_prefix(["x", "Sin"]) == 1
    # underflow: Plus on empty stack
    with pytest.raises(ValueError):
        validate_prefix(["Plus"])


def test_rpn_str_parses_back():
    n = Op("Hypot", (Op("Times", (Var("x"), Var("x"))), Op("Times", (Var("y"), Var("y")))))
    s = to_rpn_str(n)
    n2 = from_rpn_str(s)
    assert n == n2


def test_rpn_mixed_eml_and_ops():
    # Plus(EML(1, x), y): RPN = 1 x E y Plus
    n = Op("Plus", (Eml(Const("1"), Var("x")), Var("y")))
    toks = to_rpn(n)
    assert toks == ["1", "x", "E", "y", "Plus"]
    assert from_rpn(toks) == n


# ----- Signatures and equivalence -----------------------------------------

def test_signature_with_op():
    plus_xy = Op("Plus", (Var("x"), Var("y")))
    sig = signature(plus_xy, default_probes(2))
    assert sig is not None
    assert len(sig) == 4


def test_pure_eml_and_op_form_equivalent():
    """eml(x, 1) (pure EML) and Op('Exp', (x,)) should give same signature."""
    eml_form = Eml(Var("x"), Const("1"))   # exp(x)
    op_form = Op("Exp", (Var("x"),))
    assert equivalent(eml_form, op_form, default_probes(1))


def test_op_plus_commutative_signatures_equal():
    """Plus(x, y) and Plus(y, x) numerically agree at probes."""
    a = Op("Plus", (Var("x"), Var("y")))
    b = Op("Plus", (Var("y"), Var("x")))
    assert equivalent(a, b, default_probes(2))


# ----- Vocabulary helpers --------------------------------------------------

def test_vocab_for_basic():
    v = vocab_for(2, TIER_BASIC)
    assert "1" in v
    assert "x" in v
    assert "y" in v
    assert "E" in v
    assert "Plus" in v
    assert "Sin" not in v   # only TIER_TRIG


# ----- Pure-EML regression ------------------------------------------------

def test_eml_node_unchanged():
    """Sanity: existing pure-EML trees still parse / evaluate / serialize."""
    ln_x = Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))
    assert size(ln_x) == 7
    assert to_rpn_str(ln_x) == "11xE1EE"
    v = evaluate(ln_x, {"x": 2.0 + 0j})
    assert v is not None
    assert abs(v - cmath.log(2.0)) < 1e-12
