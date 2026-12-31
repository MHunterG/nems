"""Offline checks for the model-free EML experiment."""

from __future__ import annotations

import pytest
from mpmath import mp

from experiments.discovery.goals import (
    check_reference,
    extra_points,
    guides,
    read_goals,
    validate,
)
from experiments.discovery.patterns import Rule, abstract, parse


def goals():
    return {t.name: t for t in read_goals()}


def test_evaluator_and_domains():
    check_reference()
    for goal in read_goals():
        assert guides(goal, 21)
        with mp.workdps(90):
            for x, y, z in extra_points(goal.name, 1, 6):
                assert mp.isfinite(z)
                if goal.name in (
                    "power",
                    "power_ext",
                    "power_at_zero_ext",
                    "power_at_zero",
                    "power_c",
                ):
                    assert x > 0 or (x == 0 and y > 0)


def test_checks_and_precision_are_isolated():
    g = goals()
    before = mp.dps
    for name in ("pi", "log", "root_at_zero", "square_ext"):
        t = g[name]
        r = validate(t, t.source, 123)
        assert not r.get("failure"), r
        assert r["passes"][1]["dps"] == 256
        assert mp.dps == before
    assert validate(g["log"], "x", 456)["failure"]["reason"] == "mismatch"
    assert validate(g["inv"], "1xE", 27)["failure"]["reason"] == "undefined or guard"
    with pytest.raises(ValueError):
        validate(g["pi"], "x", 0)


def test_repeated_holes_and_generalization():
    # A structural example only. The rule has no mathematical status.
    rules = list(abstract("xyExyEE", "xyE"))
    assert Rule("aaE", "a") in rules
    rule = Rule("aaE", "a")
    word = "1xExyExyEEE"
    assert list(rule.apply(word, parse(word))) == [("xyExyEE", "xyE", "1xExyEE")]
    assert not list(rule.apply("xyE", parse("xyE")))
    with pytest.raises(ValueError, match="unbound"):
        Rule("a1E", "b")


@pytest.mark.parametrize("word", ["", "a", "1EE", "xy", "x!E", "1x1E"])
def test_malformed_words(word):
    with pytest.raises(ValueError):
        parse(word)
