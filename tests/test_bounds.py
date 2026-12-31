"""Small independent RPN checks for the hand constructions."""

import mpmath as mp
import pytest

from eml.rpn import from_rpn_str, to_rpn_str
from eml.tree import size
from experiments.bounds.terms import witnesses
from experiments.bounds.verify import points


def interpret(word, sem, x, y):
    """High precision RPN, separate from the author's sem4 checker."""
    stack = []
    for token in word:
        if token != "E":
            stack.append({"1": mp.mpf(1), "x": x, "y": y}[token])
            continue
        right, left = stack.pop(), stack.pop()
        if sem in ("R", "Rinf"):
            assert right >= 0
        if sem in ("R", "C"):
            assert right != 0 and mp.isfinite(left) and mp.isfinite(right)
        if mp.isinf(right):
            assert left != mp.inf
            stack.append(-mp.inf)
            continue
        if right == 0 or left == mp.inf:
            stack.append(mp.inf)
            continue
        a, b = mp.exp(left), mp.log(right)
        z = a - b
        # Keep the cut at the negative real axis on the complex principal branch.
        stack.append(mp.chop(z, tol=mp.mpf("1e-100") * max(abs(a), abs(b))))
    assert len(stack) == 1
    return stack[0]


@pytest.mark.parametrize("term", witnesses(), ids=lambda t: t.name)
def test_witness(term):
    tree = from_rpn_str(term.rpn)
    assert set(term.rpn) <= set("1xyE")
    assert size(tree) == term.k
    if term.previous is not None:
        assert term.k < term.previous
    assert to_rpn_str(tree) == term.rpn
    with mp.workdps(160):
        tests = points(term.name)
        for x, y, target in tests[:: max(1, len(tests) // 8)]:
            observed = interpret(term.rpn, term.sem, x, y)
            assert abs(observed - target) <= mp.mpf("1e-75") * max(1, abs(target))


def test_published_rpn_matches_generator():
    import io
    from pathlib import Path

    from experiments.bounds import terms

    stream = io.StringIO()
    terms.export(stream)
    assert (
        stream.getvalue() == Path(terms.__file__).with_name("witnesses.tsv").read_text()
    )


@pytest.mark.parametrize("w", [1, -1, 0.125, 1j, -1j, 1.25, 2 + 3j])
def test_one_detector(w):
    from experiments.bounds.terms import sign_at_one

    with mp.workdps(160):
        result = interpret(sign_at_one("y"), "C", None, mp.mpc(w))
        assert abs(result - (-1 if w == 1 else 1)) < mp.mpf("1e-75")


@pytest.mark.parametrize("x", [0, 0.000001, 0.5, 1, 2])
def test_zero_detector(x):
    from experiments.bounds.terms import zero_flag

    with mp.workdps(160):
        result = interpret(zero_flag("x"), "C", mp.mpf(x), None)
        assert abs(result - int(x == 0)) < mp.mpf("1e-75")
