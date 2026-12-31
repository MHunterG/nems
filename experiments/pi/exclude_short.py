"""Enumerate constant trees with the pinned MPFR checker from Table 11.

Any interval that still meets the target must match a case in SHORT.md.
The case exclusions are mathematical arguments, not Lean certificates.
"""

import argparse
import hashlib
import runpy
from collections import Counter
from math import comb
from pathlib import Path

from experiments.bounds.terms import MINUS_I_PI, ROT, TWO, F, X

SHA = "abf4933e15cb5843c1da2012054ff138938459a659a30108e2b588fe1c771e46"


def iterate(f, n, x):
    for _ in range(n):
        x = f(x)
    return x


def cases():
    """Generate the exceptional shapes from the formulas in SHORT.md."""

    def f(t):
        return F("1", t)

    e = X("1")
    b = X(e)
    h = X(b)
    t = X(h)
    u = F(t, e)
    v = F(e, X(t))
    d = f(t)
    tiny = [F(b, F(h, e)), F(X(d), e)]
    large = [f(s) for s in tiny] + [F(e, X(f(X(t))))]
    small = [F(b, e), X(F(e, e)), X(X(F("1", e)))]
    return {
        "A": {F(b, z) for z in [f(X(t)), f(u), f(X(F(h, e))), v]},
        "B": {f(F(d, h)), f(X(f(F(d, e))))},
        "C": {iterate(f, 4, u), iterate(f, 3, v)},
        "D": set(large) | {X(s) for s in large},
        "E": {X(X(F(b, f(f(h)))))},
        "F": {F(h, u), F(h, X(X(t))), F(t, X(t))},
        "G": {F(h, X(X(s))) for s in small} | {F(s, X(t)) for s in small},
    }


def check(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected certify.py version")
    mod = runpy.run_path(str(path))
    targets = {
        "minus_i_pi": (mod["O"], mod["NEG_PI"]),
        "pi": (mod["PI"], mod["O"]),
        "two": mod["real"](2),
    }
    groups = cases()
    index = {s: n for n, ss in groups.items() for s in ss}
    for mode, k in [("C", len(MINUS_I_PI)), ("Cinf", len(ROT))]:
        checked = Counter()
        survivors = {n: Counter() for n in targets}
        for size in range(1, k, 2):
            leaves = (size + 1) // 2
            words = mod["trees"](leaves)
            catalan = comb(2 * (leaves - 1), leaves - 1) // leaves
            if len(set(words)) != catalan:
                raise ValueError("incomplete enumeration")
            for word in words:
                val = mod["value"](word, mode == "C")
                for name, target in targets.items():
                    if name == "two" and size >= len(TWO):
                        continue
                    checked[name] += 1
                    if not mod["possible"](val, target):
                        continue
                    group = index.get(word)
                    if (
                        group is None
                        or group
                        not in {"minus_i_pi": "ABCDE", "pi": "DEFG", "two": ""}[name]
                    ):
                        raise ValueError(f"unresolved: {mode} {name} {word}")
                    survivors[name][group] += 1
        for name in targets:
            limit = (len(TWO) if name == "two" else k) - 2
            print(
                mode,
                name,
                "through",
                limit,
                "tested",
                checked[name],
                "algebraic cases",
                dict(sorted(survivors[name].items())),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certify", type=Path)
    check(parser.parse_args().certify)
