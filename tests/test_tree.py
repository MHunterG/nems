from eml.tree import Const, Eml, Var, depth, free_vars, size, walk


def test_leaves():
    one = Const("1")
    x = Var("x")
    assert depth(one) == 0
    assert depth(x) == 0
    assert size(one) == 1
    assert size(x) == 1
    assert free_vars(one) == frozenset()
    assert free_vars(x) == frozenset({"x"})


def test_eml_node():
    # ln x = eml(1, eml(eml(1, x), 1)) per paper eq. 5
    ln_x = Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))
    assert depth(ln_x) == 3
    # K = 7 RPN tokens
    assert size(ln_x) == 7
    assert free_vars(ln_x) == frozenset({"x"})
    # walk yields 7 nodes
    assert sum(1 for _ in walk(ln_x)) == 7


def test_hashable():
    a = Eml(Const("1"), Var("x"))
    b = Eml(Const("1"), Var("x"))
    assert a == b
    assert hash(a) == hash(b)
    assert a is not b
    s = {a, b}
    assert len(s) == 1
