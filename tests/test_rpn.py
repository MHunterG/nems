import pytest

from eml.rpn import (
    EML_TOKEN,
    from_rpn,
    from_rpn_str,
    is_complete_rpn,
    to_rpn,
    to_rpn_str,
    validate_prefix,
)
from eml.tree import Const, Eml, Var


def test_ln_x_rpn():
    # ln x = eml(1, eml(eml(1, x), 1)), RPN '11xE1EE' (paper Fig. 2, K=7)
    ln_x = Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))
    assert to_rpn(ln_x) == ["1", "1", "x", "E", "1", "E", "E"]
    assert to_rpn_str(ln_x) == "11xE1EE"


def test_round_trip():
    cases = [
        Const("1"),
        Var("x"),
        Eml(Var("x"), Const("1")),
        Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1"))),
    ]
    for tree in cases:
        toks = to_rpn(tree)
        assert from_rpn(toks) == tree


def test_from_rpn_str():
    tree = from_rpn_str("11xE1EE")
    assert tree == Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))


def test_validate_prefix():
    assert validate_prefix(["1"]) == 1
    assert validate_prefix(["1", "x"]) == 2
    assert validate_prefix(["1", "x", "E"]) == 1
    # incomplete: '11x' has stack height 3
    assert validate_prefix(["1", "1", "x"]) == 3


def test_validate_prefix_underflow():
    with pytest.raises(ValueError):
        validate_prefix(["E"])
    with pytest.raises(ValueError):
        validate_prefix(["1", "E"])


def test_is_complete():
    assert is_complete_rpn(["1"])
    assert is_complete_rpn(["1", "x", "E"])
    assert not is_complete_rpn(["1", "x"])
    assert not is_complete_rpn(["E"])  # invalid
