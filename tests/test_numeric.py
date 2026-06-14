import cmath
import math

from eml.numeric import evaluate
from eml.tree import Const, Eml, Var


def test_exp_x():
    # eml(x, 1) = exp(x) - ln(1) = exp(x)
    tree = Eml(Var("x"), Const("1"))
    v = evaluate(tree, {"x": 1.5 + 0j})
    assert v is not None
    assert abs(v - cmath.exp(1.5)) < 1e-12


def test_ln_x():
    # ln x = eml(1, eml(eml(1, x), 1)) (paper eq. 5)
    tree = Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))
    v = evaluate(tree, {"x": 2.0 + 0j})
    assert v is not None
    assert abs(v - cmath.log(2.0)) < 1e-12


def test_constant_e():
    # e = eml(1, 1) = exp(1) - ln(1) = e
    tree = Eml(Const("1"), Const("1"))
    v = evaluate(tree, {})
    assert v is not None
    assert abs(v - math.e) < 1e-12


def test_overflow_returns_none():
    # eml(1000, 1) → exp(1000) overflows
    tree = Eml(Const("1000"), Const("1"))
    v = evaluate(tree, {})
    assert v is None


def test_ln_zero_returns_none():
    # eml(0, 0) → exp(0) - ln(0). ln(0) is undefined → None.
    tree = Eml(Const("0"), Const("0"))
    v = evaluate(tree, {})
    assert v is None


def test_unknown_var_returns_none():
    tree = Var("z")
    v = evaluate(tree, {"x": 1 + 0j})
    assert v is None
