"""Small, offline checks of the unary search and its numerical contract."""

import os
import shutil

import numpy as np
import pytest

from experiments.dense_k.bench import parse
from experiments.dense_k.solver import backend, count, evaluate, solve, unrank


@pytest.fixture(scope="module")
def native():
    if not shutil.which(os.environ.get("CXX", "c++")):
        pytest.skip("Dense-K uses a C++17 compiler")
    with backend() as lib:
        yield lib


def test_ordered_terms():
    levels = [["1", "x"]]
    for n in range(1, 5):
        levels.append(
            [
                a + b + "E"
                for i in range(n)
                for a in levels[i]
                for b in levels[n - 1 - i]
            ]
        )
        assert [unrank(n, i) for i in range(count(n))] == levels[n]
    assert sum(count(n) for n in range(9)) == 862118


def test_strict_grammar():
    assert parse("eml(eml(x, 1), x)") == "x1ExE"
    for text in ["eml(1, y)", "eml(x,1,1)", "f(x)", "0"]:
        with pytest.raises(ValueError):
            parse(text)
    for word in ["", "E", "xx", "xyE"]:
        with pytest.raises(ValueError):
            evaluate(word, [1])


def test_duplicate_pivot_not_enough(native):
    x = np.array([1.0, 2.0, 3.0])
    y = np.stack([np.ones_like(x), x, x, [1.0, 2.0, 6.0]])
    results = solve(native, x, y, cap=1, budget=2, pivot=0, retry=True)
    assert [r["rpn"] for r in results] == ["1", "x", "x", ""]
    assert results[-1]["stage"] == "miss"


def test_inverse_search(native):
    x = np.array([2.01, 2.4, 2.55, 2.7, 2.9])
    # Force both left and right peeling with a table limited to 2 operators.
    words = ["1xxEE", "11xE1EE", "x11xE1EEE", "11xE1EExE", "1x11xE1EEEE"]
    samples = np.stack([evaluate(w, x) for w in words])
    records = solve(native, x, samples, cap=2, budget=5, branches=1, neighbours=1)
    assert records[0]["stage"] == "direct"
    assert any(r["stage"] == "join+2" for r in records)
    for r, obs in zip(records, samples):
        assert len(r["rpn"]) <= 11
        np.testing.assert_array_equal(evaluate(r["rpn"], x), obs)


def test_complex_log(native):
    x = np.array([-2.0, -0.5, 0.65, 2.5])
    y = np.log(x.astype(complex))
    w = solve(native, x, [evaluate("11xE1EE", x)], cap=2, budget=3)[0]["rpn"]
    np.testing.assert_allclose(evaluate(w, x), y, atol=1.0e-14)


def test_budget_and_invalid_inputs(native):
    x = np.array([2.0, 2.2])
    with pytest.raises(ValueError):
        solve(native, x, [[3.0]])
    with pytest.raises(ValueError):
        solve(native, x, [[np.inf, 2.0]])
    with pytest.raises(ValueError):
        solve(native, x, [x], cap=1, budget=23)
    r = solve(native, x, [x], seconds=1e-12)[0]
    assert r["stage"] == "timeout" and not r["rpn"]


def test_binary_search_and_approximate_check(native):
    x = np.array([0.7, 1.3, 1.1, 1.52, 0.65, 0.3, 1.72, 1.18])
    y = np.array([1.45, 0.55, 1.2, 0.89, 0.95, 1.1, 0.42, 1.6])
    observations = np.stack([x + y, x - y, x * y, x / y])
    records = solve(native, x, observations, second=y, cap=6, budget=9, tolerance=1e-10)
    for r, t in zip(records, observations, strict=True):
        assert r["rpn"] and len(r["rpn"]) <= 19
        np.testing.assert_allclose(evaluate(r["rpn"], x, y), t, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError):
        solve(native, x, observations, second=y, cap=8, budget=12)


def test_larger_budget_can_recover_deep_tree(native):
    x = np.array([2.01, 2.4, 2.55, 2.7, 2.9])
    word = "1" * 5 + "x" + "E" * 5
    y = evaluate(word, x)
    result = solve(native, x, [y], cap=1, budget=22, seconds=1)[0]
    assert result["rpn"]
    np.testing.assert_array_equal(evaluate(result["rpn"], x), y)
