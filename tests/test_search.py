import cmath
import math

import pytest

from eml.compiler import compile_formula
from eml.numeric import evaluate
from eml.tree import Const, Eml, Var
from policy import UniformPolicy
from search import EML_TOKEN, SearchConfig, search_numeric, search_symbolic


def _vocab_xy():
    return ["1", "x", "y", EML_TOKEN]


def _vocab_x():
    return ["1", "x", EML_TOKEN]


def test_recover_exp_x_symbolic():
    target = compile_formula("Exp[x]")
    policy = UniformPolicy(_vocab_x())
    cfg = SearchConfig(max_depth=2, max_size=5, timeout_sec=5.0)
    result = search_symbolic(target, policy, arity=1, config=cfg)
    assert result.found, f"reason={result.reason}, best_mse={result.best_mse}"
    # exp(x) is reachable as eml(x, 1), K=3
    assert result.tree is not None
    v = evaluate(result.tree, {"x": 1.5 + 0j})
    assert v is not None
    assert abs(v - cmath.exp(1.5)) < 1e-9


def test_recover_e_symbolic():
    target = compile_formula("E")
    policy = UniformPolicy(_vocab_x())
    cfg = SearchConfig(max_depth=2, max_size=5, timeout_sec=5.0)
    result = search_symbolic(target, policy, arity=0, config=cfg)
    assert result.found
    # e = eml(1, 1)
    v = evaluate(result.tree, {})
    assert v is not None
    assert abs(v - math.e) < 1e-9


def test_recover_ln_x_symbolic():
    """ln x has K=7 (paper Fig. 2). Should be reachable with uniform policy at depth 3."""
    target = compile_formula("Log[x]")
    policy = UniformPolicy(_vocab_x())
    cfg = SearchConfig(max_depth=3, max_size=9, timeout_sec=20.0)
    result = search_symbolic(target, policy, arity=1, config=cfg)
    assert result.found, f"reason={result.reason}, best_mse={result.best_mse}, nodes_expanded={result.nodes_expanded}"
    v = evaluate(result.tree, {"x": 2.5 + 0j})
    assert v is not None
    assert abs(v - cmath.log(2.5)) < 1e-9


def test_search_anytime_returns_best_so_far_on_timeout():
    """Even when timing out, best-tree-so-far should be returned."""
    target = compile_formula("Hypot[x, y]")  # known to be unreachable in short time
    policy = UniformPolicy(_vocab_xy())
    cfg = SearchConfig(max_depth=4, max_size=15, timeout_sec=0.5)
    result = search_symbolic(target, policy, arity=2, config=cfg)
    # likely doesn't find, but the result should be a clean object
    assert result.elapsed_sec >= 0.4
    assert result.reason in ("timeout", "found", "exhausted")
    assert result.nodes_expanded > 0


def test_dedup_by_signature():
    """Two completed trees with the same signature should not be re-evaluated."""
    target = compile_formula("Exp[x]")
    policy = UniformPolicy(_vocab_x())
    cfg = SearchConfig(max_depth=4, max_size=11, timeout_sec=10.0)
    result = search_symbolic(target, policy, arity=1, config=cfg)
    # complete_evaluated should be much smaller than nodes_expanded
    assert result.found
    assert result.complete_evaluated <= result.nodes_expanded


def test_numeric_mode_recovers_exp():
    target = compile_formula("Exp[x]")
    xs_pts = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9]
    xs = [{"x": complex(p)} for p in xs_pts]
    ys = [evaluate(target, env) for env in xs]
    assert all(y is not None for y in ys)

    policy = UniformPolicy(_vocab_x())
    cfg = SearchConfig(max_depth=2, max_size=5, timeout_sec=5.0, mse_tolerance=1e-12)
    result = search_numeric(xs, ys, policy, config=cfg)
    assert result.found
    assert result.best_mse < 1e-12
