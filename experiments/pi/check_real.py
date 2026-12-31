"""Reevaluate the real candidates with interval arithmetic, without zero snapping."""

import sys
from pathlib import Path
from mpmath import iv


def evaluate(word):
    stack = []
    for ch in word:
        if ch == "1":
            stack.append(iv.mpf(1))
        elif ch == "E" and len(stack) >= 2:
            b, a = stack.pop(), stack.pop()
            if not (b > 0):
                raise ValueError("unresolved or invalid real logarithm")
            stack.append(iv.exp(a) - iv.ln(b))
        else:
            raise ValueError("invalid tree")
    if len(stack) != 1:
        raise ValueError("invalid stack")
    return stack[0]


def check(path):
    rows = [line.split() for line in Path(path).read_text().splitlines()]
    words = sorted(set(r[2] for r in rows))
    for digits in [80, 160]:
        iv.dps = digits
        errors = [(abs(evaluate(s) - iv.pi), s) for s in words]
        unresolved = [s for err, s in errors if not (err > 0)]
        best, word = min(errors, key=lambda a: float(a[0].b))
        print(
            f"{digits} digits, {len(words)} distinct words, {len(unresolved)} unresolved"
        )
        print(len(word), word, float(best.a), float(best.b))
        for s in unresolved:
            print("needs further checks", s)


if __name__ == "__main__":
    check(sys.argv[1])
