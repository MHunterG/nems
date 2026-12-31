"""Regression cases for automatic substitutions, without downloads."""

import pytest
from mpmath import mp

from experiments.bounds import terms as t
from experiments.bounds.rewrite import (
    negative_catalogue,
    nodes,
    shift_variants,
    shorten_real,
)
from tests.test_bounds import interpret


@pytest.mark.parametrize("bad", ["xE", "11", "x1E1", "x2E", ""])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        list(nodes(bad))


@pytest.mark.parametrize(
    "build", [t.square, t.reciprocal, t.real_div, t.product, t.power]
)
def test_log_rewrite(build):
    args = ("x",) if build in (t.square, t.reciprocal) else ("x", "y")
    old = build(*args)
    result = shorten_real(old)
    assert result == build(*args, extended=True)
    assert len(result) < len(old)
    assert shorten_real(result) == result


def test_requires_gap_witness():
    # log(x) can be negative even though x is positive.
    a, b = "x", "y"
    old = t.D(t.L(a), t.F(t.L(t.F(t.L(a), a)), b))
    assert shorten_real(old) == old


def test_pair_found_by_inverting_root():
    def value(word, sem, x=None, y=None, dps=None):
        with mp.workdps(dps):
            return interpret(word, sem, x, y)

    old = t.F(t.exponent_arg(t.mul(t.MINUS_ONE, t.shield("x"))), t.MINUS_ONE)
    with mp.workdps(120):
        sample = (mp.mpc(-1), None, mp.log(-1))
        variants = set(shift_variants(old, sample, value, negative_catalogue()))
        assert t.principal_log("x") in variants
    assert len(old) == 79 and len(t.principal_log("x")) == 67


@pytest.mark.parametrize("w", [-3, 1, 1j, -1j, -1, 2 + 1j])
def test_cut_word(w):
    with mp.workdps(160):
        got = interpret(t.one_signal("y"), "C", None, mp.mpc(w))
        expected = -mp.pi * mp.j * (3 if w == 1 else 1)
        assert abs(got - expected) < mp.mpf("1e-85")


@pytest.mark.parametrize(
    "u,v", [(0, 1), (0, 4), (1, 1), (1, -1), (0.5, 0.5), (0.25, 0), (0.25, 2)]
)
def test_extended_edge(u, v):
    with mp.workdps(160):
        x, y = mp.mpf(u), mp.mpf(v)
        z = interpret(t.extended_power("x", "y"), "Rinf", x, y)
        assert abs(z - x**y) < mp.mpf("1e-70")
