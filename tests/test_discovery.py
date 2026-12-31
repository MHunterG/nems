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
    assert (
        validate(g["inv"], "x111E1EEE", 27)["failure"]["reason"] == "undefined or guard"
    )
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


def test_inverse_probe_finds_isolated_singularity():
    from experiments.bounds.terms import MINUS_ONE, ONE, F, L, X, mul
    from experiments.discovery.goals import singular_points

    # This candidate implements log(x) except at x=exp(e-1), where it takes log(0).
    offset = F(ONE, X(ONE))
    shift = F(L(offset), "x")
    candidate = F(mul(MINUS_ONE, shift)[:-2], X(F(L(ONE), X(X(ONE)))))
    g = goals()["log"]
    with mp.workdps(128):
        assert any(
            mp.almosteq(x, mp.exp(mp.e - 1))
            for x, _, _ in singular_points(g, candidate, 128)
        )
    assert validate(g, candidate, 123)["failure"]["inverse_probe"]
    assert "failure" not in validate(g, g.source, 123)


def test_discovery_recovers_old_log_without_receiving_answer():
    from dataclasses import replace

    from experiments.bounds.terms import MINUS_ONE, F, mul, shield
    from experiments.discovery.search import Budget, proposals

    old = F(mul(MINUS_ONE, shield("x"))[:-2], MINUS_ONE)
    goal = replace(goals()["log"], source=old)
    found = proposals(goal, old, 312, Budget())
    assert len({p.word for p in found}) == len(found)
    assert all(len(p.word) < len(old) for p in found)
    best = next(p for p in found if "failure" not in validate(goal, p.word, 42))
    assert len(best.word) <= 67
    assert best.method == "refit"


def test_persistent_rule_transfer(tmp_path):
    from dataclasses import replace

    from experiments.bounds.terms import (
        I_PI,
        NEG_ONE_EXT,
        ROT,
        div,
        mul,
        sub,
    )
    from experiments.discovery.engine import advance
    from experiments.discovery.search import Budget
    from experiments.discovery.store import Store

    g = goals()

    # Start with the two former Table 12 trees. No new replacement is supplied.
    def original(z, w):
        t = mul(NEG_ONE_EXT, z)
        return div(sub(mul(ROT, sub(t, w)), mul(ROT, sub(w, w))), I_PI)

    first = replace(g["sum"], source=original("x", "y"))
    second = replace(g["squares"], source=original(mul("x", "x"), mul("y", "y")))
    db = tmp_path / "lab.sqlite"
    with Store(db) as lab:
        lab.register([first, second])
        out = advance(lab, first, seed=312)
        assert out["k"] < 177 and out["method"] == "join"
        assert lab.rulebook("Cinf") and not lab.rulebook("C")
        assert lab.visits(first) == 1
    with Store(db) as lab:
        assert lab.best(first)["word"] == out["rpn"]
        assert lab.visits(first) == 1 and lab.visits(second) == 0
        # Disable new joins and mutations to isolate reuse.
        res = advance(lab, second, seed=312, budget=Budget(pairs=0, mutations=0))
        assert res["method"] == "reuse" and res["k"] < 233
        assert lab.best(second)["via_rule"] is not None
        assert lab.counts()["numeric"] == 2
        lab.retract(lab.best(first), {"failure": {"x": "2", "y": "-1"}}, 44)
        assert lab.rulebook("Cinf")  # second observation still supports it
        lab.retract(lab.best(second), {"failure": {"x": "2", "y": "-1"}}, 55)
        assert not lab.rulebook("Cinf")
        pairs, seeds = lab.feedback(first)
        assert (2 + 0j, -1 + 0j) in pairs and 44 in seeds
        assert lab.best(first) is None
        assert lab.counts()["retracted"] == 2
        assert lab.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_rejections_do_not_become_rules(tmp_path):
    from experiments.discovery.engine import advance
    from experiments.discovery.store import Store

    g = goals()["log"]
    with Store(tmp_path / "lab.sqlite") as db:
        db.register([g])
        first = advance(db, g, seed=312)
        assert first["checked"] > 0 and db.best(g) is None
        assert db.feedback(g)[0] and not db.rulebook("C")
        nxt = advance(db, g, seed=312)
        assert first["seed"] != nxt["seed"]
        assert db.counts()["rounds"] == 2


def test_long_winding_rejects_small_real_rotation():
    from experiments.bounds.terms import ROT
    from experiments.discovery.__main__ import DEMO
    from experiments.discovery.goals import evaluate
    from experiments.discovery.patterns import parse
    from experiments.discovery.search import Budget, proposals

    g = read_goals(DEMO)[0]
    assert g.name == "sum"
    baseline = next(
        p.word for p in proposals(g, g.source, 312, Budget()) if len(p.word) == 175
    )
    assert ROT in parse(baseline)
    wrong = baseline.replace(ROT, "111E11EEE")
    with mp.workdps(128):
        assert abs(evaluate(wrong, "Cinf", 1, 1j, 128)[0] - (1 + 1j)) < mp.mpf("1e-80")
    assert validate(g, wrong, 12).get("failure")


def test_cli_resume_and_report(tmp_path, capsys):
    import csv

    from experiments.discovery.__main__ import main

    path = tmp_path / "state"
    opts = ["--workdir", str(path), "--demo", "--target", "sum"]
    main(["run", *opts])
    assert "177 -> 175" in capsys.readouterr().out
    main(["run", *opts, "--checks", "1"])
    main(["status", *opts])
    assert "rounds=2" in capsys.readouterr().out
    with (path / "candidates.tsv").open() as f:
        (row,) = list(csv.DictReader(f, delimiter="\t"))
    assert row["name"] == "sum" and row["status"] == "numeric"
    assert len(row["rpn"]) == int(row["K"]) <= 175
    assert (path / "rules.tsv").is_file() and (path / "counterexamples.tsv").is_file()


def test_near_one_and_guard_restoration():
    from experiments.discovery import _sem4

    before = _sem4.AMAX
    for name in ("logbase", "logbase_ext"):
        g = goals()[name]
        report = validate(g, g.source, 13579, holdout_only=True)
        assert "failure" not in report and report["raised_guard"] >= 2
        assert _sem4.AMAX == before


def test_rewrite_with_a_variable_is_learned_and_reapplied(tmp_path):
    from dataclasses import replace

    from experiments.bounds.terms import L, X
    from experiments.discovery.engine import advance
    from experiments.discovery.search import Budget
    from experiments.discovery.store import Store

    original = goals()
    # Undoing exp on real expressions does not require a fixed, named rule.
    g, h = original["sqrt"], original["power"]
    g = replace(g, source=g.source.replace("x", L(X("x"))))
    h = replace(h, source=h.source.replace("y", L(X("y"))))
    with Store(tmp_path / "rules.sqlite") as db:
        db.register([g, h])
        first = advance(db, g, seed=12)
        assert first["k"] < len(g.source)
        assert any("a" in rule.lhs for _, rule in db.rulebook("R"))
        result = advance(db, h, seed=34, budget=Budget(pairs=0, mutations=0))
        assert result["method"] == "reuse" and result["k"] < len(h.source)


@pytest.mark.parametrize("name", ["sum", "diff", "squares"])
def test_winding_error_hidden_on_small_inputs(name):
    from experiments.bounds.terms import ROT
    from experiments.discovery.goals import evaluate

    g = goals()[name]
    almost_imaginary = "1111E1E1EE11E1E1EEE"
    wrong = g.source.replace(ROT, almost_imaginary)
    assert len(wrong) == len(g.source) - 6
    with mp.workdps(128):
        assert abs(
            evaluate(wrong, g.sem, 1, 80 + 80j, 128)[0]
            - evaluate(g.source, g.sem, 1, 80 + 80j, 128)[0]
        ) < mp.mpf("1e-80")
    assert validate(g, wrong, 42, holdout_only=True)["failure"]["reason"] == "mismatch"
    assert "failure" not in validate(g, g.source, 42, holdout_only=True)


def test_large_counterexample_does_not_disable_search():
    from experiments.discovery.__main__ import DEMO
    from experiments.discovery.search import Budget, proposals

    g = read_goals(DEMO)[0]
    found = proposals(g, g.source, 312, Budget(), feedback=[(1, 20_000_000j)])
    assert any(len(p.word) == 175 for p in found)
