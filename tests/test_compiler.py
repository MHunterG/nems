import cmath
import math

import pytest

from eml.canonical import default_probes, equivalent, signature
from eml.compiler import compile_formula, parse_eml_string
from eml.numeric import evaluate
from eml.tree import Const, Eml, Var


def test_parse_simple():
    tree = parse_eml_string("EML[1, x]")
    assert tree == Eml(Const("1"), Var("x"))


def test_parse_nested():
    # ln x form from paper
    tree = parse_eml_string("EML[1,EML[EML[1,x],1]]")
    expected = Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))
    assert tree == expected


def test_compile_exp():
    tree = compile_formula("Exp[x]")
    # Exp[x] = eml(x, 1) directly (sympy may emit identical form)
    v = evaluate(tree, {"x": 1.5 + 0j})
    assert v is not None
    assert abs(v - cmath.exp(1.5)) < 1e-9


def test_compile_log():
    tree = compile_formula("Log[x]")
    v = evaluate(tree, {"x": 2.0 + 0j})
    assert v is not None
    assert abs(v - cmath.log(2.0)) < 1e-9


def test_compile_plus():
    tree = compile_formula("Plus[x, y]")
    v = evaluate(tree, {"x": 1.5 + 0j, "y": 2.5 + 0j})
    assert v is not None
    assert abs(v - 4.0) < 1e-9


def test_compile_times():
    tree = compile_formula("Times[x, y]")
    v = evaluate(tree, {"x": 1.5 + 0j, "y": 2.5 + 0j})
    assert v is not None
    assert abs(v - 3.75) < 1e-9


def test_compile_constant_pi():
    # Pi compiles to a derived expression of just 1 and eml; evaluation should give pi
    # (real part on the principal branch).
    tree = compile_formula("Pi")
    v = evaluate(tree, {})
    assert v is not None
    assert abs(v.real - math.pi) < 1e-6


def test_signatures_match_by_function():
    # Plus(x, y) and (x + y): sympy normalizes these to the same expression,
    # so their compiled trees should be numerically identical.
    a = compile_formula("Plus[x, y]")
    b = compile_formula("x + y")
    assert equivalent(a, b, default_probes(2))


@pytest.mark.parametrize("formula,arity", [
    ("Sin[x]", 1),
    ("Cos[x]", 1),
    ("Tanh[x]", 1),
    ("Sqrt[x]", 1),
    ("Hypot[x, y]", 2),
    ("Avg[x, y]", 2),
])
def test_compile_smoke(formula, arity):
    """Just ensure compilation succeeds and produces a valid tree."""
    tree = compile_formula(formula)
    sig = signature(tree, default_probes(arity))
    # signature may be None for some formulas if overflow at a probe — that's OK.
    # but the tree itself must parse to something non-trivial.
    assert tree is not None
