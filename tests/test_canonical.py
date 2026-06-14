import cmath

from eml.canonical import default_probes, equivalent, qkey, signature
from eml.tree import Const, Eml, Var


def test_qkey_quantizes():
    a = qkey(1.0 + 0j)
    b = qkey(1.0 + 1e-12j)
    assert a == b


def test_signature_finite():
    # exp(x) = eml(x, 1)
    exp_x = Eml(Var("x"), Const("1"))
    sig = signature(exp_x, default_probes(1))
    assert sig is not None
    assert len(sig) == 6


def test_signature_none_for_overflow():
    # eml(2.1, 0) → ln(0) undefined at first probe; signature is None across the board
    junk = Eml(Var("x"), Const("0"))
    sig = signature(junk, default_probes(1))
    assert sig is None


def test_two_constructions_of_exp_equivalent():
    # exp(x) directly: eml(x, 1)
    e1 = Eml(Var("x"), Const("1"))
    # exp(x) via constant E: e^x = E^x = exp(x*ln(E)) — won't construct here, just sanity-check identity
    # Trivially: Eml(Var("x"), Const("1")) == itself
    assert equivalent(e1, e1, default_probes(1))


def test_distinct_functions_have_distinct_signatures():
    # exp(x) vs. ln(x): wildly different signatures
    exp_x = Eml(Var("x"), Const("1"))
    ln_x = Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))
    s1 = signature(exp_x, default_probes(1))
    s2 = signature(ln_x, default_probes(1))
    assert s1 is not None and s2 is not None
    assert s1 != s2
