"""Find shorter words by changing a constant or rewriting a log pair.

The old witness TSV and optionally Table 11 are the inputs. No proposed word
is read from the new witness TSV. Results are numerical candidates. A proof
must still cover the whole domain before registering a word in audit.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import runpy
import sys
from pathlib import Path

from mpmath import mp

from .terms import D, F, L, N, Witness, X
from .verify import SEM4_SHA, points, verify


def nodes(word):
    """Yield every complete subtree, with its operands, in postfix order."""
    stack = []
    for c in word:
        if c in "1xy":
            stack.append(c)
        elif c == "E" and len(stack) >= 2:
            b = stack.pop()
            a = stack.pop()
            stack.append(F(a, b))
            yield stack[-1], a, b
        else:
            raise ValueError("invalid EML word")
    if len(stack) != 1:
        raise ValueError("incomplete EML word")


def shorten_real(word):
    """Specialize R to Rinf only. Both inputs must be positive gap terms."""
    candidates = set()
    for s, a, b in nodes(word):
        # exp(a)-a or b-ln(b). A defined strict real source guarantees
        # b>0 wherever the second pattern is reached.
        if b == X(a) or a == L(b):
            candidates.add(s)
    replacements = {}
    for a in candidates:
        for b in candidates:
            left = L(a)
            old = D(left, F(L(F(left, a)), b))
            if old in word:
                replacements[old] = F(L(left), X(N(b)))
    for old in sorted(replacements, key=lambda w: (-len(w), w)):
        if len(replacements[old]) < len(old):
            word = word.replace(old, replacements[old])
    return word


def negative_catalogue(max_k=17):
    """Screen real constant trees. The sign and every fit are rechecked later."""
    if max_k < 1 or max_k > 21 or max_k % 2 == 0:
        raise ValueError("use an odd maximum K between 1 and 21")
    layers = {1: [("1", mp.mpf(1))]}
    found = []
    for k in range(3, max_k + 1, 2):
        layer = []
        for i in range(1, k, 2):
            for a, x in layers[i]:
                if abs(x) > 1000:
                    continue
                ex = mp.exp(x)
                for b, y in layers[k - i - 1]:
                    if y <= 0:
                        continue
                    ly = mp.log(y)
                    z = ex - ly
                    # Exact real identity. Preserve a usable zero without
                    # promoting arbitrary small residuals to zero.
                    if b == X(X(a)):
                        z = mp.mpf(0)
                    elif abs(z) < mp.eps ** mp.mpf(".5") * max(1, ex, abs(ly)):
                        continue
                    w = F(a, b)
                    layer.append((w, z))
                    if z < 0:
                        found.append((w, z))
        layers[k] = layer
    return found


def constant(w):
    return "x" not in w and "y" not in w


def shift_variants(word, sample, value, catalogue):
    """Try shifts with imaginary part -pi and, if needed, invert the root.

    Negative real v gives Im F(1,v)=-pi. When the right operand is a
    constant, recover it from exp(exp(left)-target) on a single sample.
    This inverse is only a filter because the logarithm has a cut.
    """
    parsed = list(nodes(word))
    _, left, right = parsed[-1]
    pool = {s for s, _, _ in parsed if constant(s) and len(s) > 11}
    shifts = []
    for s in sorted(pool, key=lambda u: (-len(u), u)):
        z = value(s, sem="C", dps=mp.dps)
        if z is not None and abs(z.imag + mp.pi) < mp.mpf("1e-50"):
            shifts.append(s)
    x, y, target = sample
    for old in shifts:
        for arg, _ in catalogue:
            new = F("1", arg)
            if len(new) >= len(old):
                break
            candidate = word.replace(old, new)
            yield candidate
            if not constant(right) or old not in left:
                continue
            lhs = left.replace(old, new)
            a = value(lhs, sem="C", x=x, y=y, dps=mp.dps)
            if a is None or abs(a.real) > 100:
                continue
            u = mp.exp(a) - target
            if abs(u.real) > 1000:
                continue
            goal = mp.exp(u)
            for w, v in catalogue:
                if len(lhs) + len(w) + 1 >= len(word):
                    break
                if abs(v - goal) < mp.mpf("1e-52") * max(1, abs(v)):
                    yield F(lhs, w)


def discover(row, name, mode, value, catalogue):
    """Filter short candidates against fresh target values at two precisions."""
    old = row["rpn"]
    with mp.workdps(90):
        inputs = points(name)
        if mode == "C":
            pool = shift_variants(old, inputs[0], value, catalogue)
        elif mode == "Rinf":
            pool = [shorten_real(old)]
        else:
            raise ValueError(mode)
        for word in sorted(set(pool), key=lambda s: (len(s), s)):
            if len(word) >= len(old):
                continue
            # Cheap first pass, before checking the entire sample set.
            # For Rinf there is only one rewrite. Go directly through
            # verify(), which handles sem4's intermediate size guard.
            probes = (
                (inputs[0], inputs[-1], inputs[len(inputs) // 2]) if mode == "C" else ()
            )
            for x, y, z in probes:
                got = value(word, sem=mode, x=x, y=y, dps=90)
                if (
                    got is None
                    or not mp.isfinite(got)
                    or abs(got - z) > mp.mpf("1e-35") * max(abs(z), 1)
                ):
                    break
            else:
                t = Witness(
                    name,
                    int(row["table"].removeprefix("table")),
                    mode,
                    row["domain"],
                    len(old),
                    word,
                )
                if all(not verify(value, t, d)["failures"] for d in (128, 256)):
                    return t
    return None


def jobs(before, author=None):
    renamed = {
        "inv": "inverse_ext",
        "divide": "divide_ext",
        "logbase": "logbase_ext",
        "power": "power_ext",
    }
    for row in before:
        n = row["name"]
        if n in renamed and row["sem"] == "R":
            yield row, renamed[n], "Rinf"
        if n in ("log", "power_at_zero", "root_at_zero") and row["sem"] == "C":
            yield row, n, "C"
    functions = {"x^2": "square_ext", "x*y": "multiply_ext", "x^2+y^2": "norm_ext"}
    for row in author or ():
        if (
            row["table"] == "table11"
            and row["sem"] == "Rinf"
            and row["name"] in functions
            and row["rpn"]
            and set(row["rpn"]) <= set("1xyE")
        ):
            yield row, functions[row["name"]], "Rinf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("sem4", type=Path)
    parser.add_argument("--author", type=Path, help="optional tables_10_12_terms.tsv")
    args = parser.parse_args()
    if hashlib.sha256(args.sem4.read_bytes()).hexdigest() != SEM4_SHA:
        raise ValueError("unexpected sem4.py version")
    value = runpy.run_path(str(args.sem4))["value"]

    def read(path):
        with path.open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    with mp.workdps(90):
        catalogue = negative_catalogue()
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(["name", "sem", "source_K", "candidate_K", "rpn"])
    for row, name, mode in jobs(
        read(args.before), read(args.author) if args.author else None
    ):
        result = discover(row, name, mode, value, catalogue)
        if result is not None:
            out.writerow([name, mode, result.previous, result.k, result.rpn])


if __name__ == "__main__":
    main()
