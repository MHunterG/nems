"""Generate unlabeled probes and score a frozen submission separately from search."""

import argparse
import ast
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .solver import evaluate

DENSE_SHA = "718aeb3de8652a172902b1ab079a5fc0678d0e96f027bd5c8948036696d650f2"
GRID = np.array([2 + (1 / 101) * i for i in range(1, 101)], np.complex128)


def parse(s):
    """Read the three productions in targets.json without executing Python."""

    def walk(t):
        if isinstance(t, ast.Name) and t.id == "x":
            return "x"
        if isinstance(t, ast.Constant) and t.value == 1:
            return "1"
        if (
            isinstance(t, ast.Call)
            and isinstance(t.func, ast.Name)
            and t.func.id == "eml"
            and not t.keywords
            and len(t.args) == 2
        ):
            return walk(t.args[0]) + walk(t.args[1]) + "E"
        raise ValueError("unsupported target expression")

    return walk(ast.parse(s, mode="eval").body)


def read_dense(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DENSE_SHA:
        raise ValueError("expected swogger/EML-GP targets.json at 620a5324")
    return [(d["target_id"], parse(d["expression"])) for d in json.loads(raw)]


def extra_targets(original, seed, *, long=False):
    """Sample ordered binary trees uniformly before screening, independently by size."""
    rng = random.Random(seed)
    cats = [math.comb(2 * n, n) // (n + 1) for n in range(23)]

    def tree(n):
        if not n:
            return rng.choice("1x")
        i = rng.choices(range(n), [cats[j] * cats[n - 1 - j] for j in range(n)])[0]
        return tree(i) + tree(n - 1 - i) + "E"

    bank = np.empty((len(original) + 210, len(GRID)), np.complex128)
    bank[: len(original)] = [evaluate(w, GRID) for _, w in original]
    used = len(original)
    result = []
    for n in range(16, 23) if long else range(9, 16):
        for j in range(30):
            for _ in range(100000):
                w = tree(n)
                v = evaluate(w, GRID)
                if not np.isfinite(v).all() or np.max(np.abs(v)) > 1.0e7:
                    continue
                scale = max(1.0, np.max(np.abs(v)))
                if np.std(v) < 1.0e-5 * scale:
                    continue
                if np.min(np.max(np.abs(bank[:used] - v), axis=1)) <= 1.0e-8 * scale:
                    continue
                bank[used] = v
                used += 1
                result.append((f"fresh_{2 * n + 1}_{j:02}", w))
                break
            else:
                raise RuntimeError("failed to sample a distinct numerical target")
    return result


def prepare(path, folder, fresh=False, seed=777, long=False):
    data = read_dense(path)
    if fresh or long:
        data = extra_targets(data, seed, long=long)
    random.Random(seed).shuffle(data)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    probes = GRID[::13].copy()
    y = np.stack([evaluate(w, probes) for _, w in data])
    np.savez(folder / "samples.npz", x=probes, y=y)
    (folder / "labels.json").write_text(json.dumps(data, indent=2))
    print(len(data), "targets, inputs:", probes.size, "seed", seed)


def sample(n, seed):
    rng = random.Random(seed)
    return np.array([rng.uniform(2, 3) for _ in range(n)], np.complex128)


def precise_difference(a, b):
    import mpmath as mp

    def val(w, x):
        stack = []
        for c in w:
            if c == "E":
                right, left = stack.pop(), stack.pop()
                # Extremely nested exponentials can require an unbounded
                # exponent or argument reduction. Mark these separately.
                if abs(left) > 1e12 or right == 0:
                    return mp.nan
                stack.append(mp.exp(left) - mp.log(right))
            else:
                stack.append(x if c == "x" else mp.mpf(1))
        return stack[0]

    with mp.workdps(80):
        mx = mp.mpf(0)
        for i in range(1, 101):
            x = 2 + mp.mpf(i) / 101
            u, v = val(a, x), val(b, x)
            if not (mp.isfinite(u) and mp.isfinite(v)):
                return "unchecked"
            mx = max(mx, abs(u - v) / max(1, abs(u)))
        return mp.nstr(mx, 8)


def score(folder, submission, name, stress=65536):
    folder = Path(folder)
    if stress < 1:
        raise ValueError("stress length must be positive")
    labels = json.loads((folder / "labels.json").read_text())
    output = json.loads(Path(submission).read_text())
    if (
        output["input_sha256"]
        != hashlib.sha256((folder / "samples.npz").read_bytes()).hexdigest()
    ):
        raise ValueError("different samples")
    # Bind labels to the stored observations as well as predictions to the input file.
    with np.load(folder / "samples.npz", allow_pickle=False) as data:
        if not np.array_equal(
            data["y"], np.stack([evaluate(w, data["x"]) for _, w in labels])
        ):
            raise ValueError("labels do not match samples")
    checks = np.concatenate(
        [GRID, sample(100, 20260722), sample(256, 31122026), sample(1000, 91827501)]
    )
    other = sample(stress, 712772)
    rows = []
    for (tid, ref), rec in zip(labels, output["records"], strict=True):
        w = rec["rpn"]
        same = w == ref
        if len(w) > output["max_k"]:
            raise ValueError("out-of-budget result")
        row = dict(
            target_id=tid,
            K_ref=len(ref),
            K_found=len(w),
            **rec,
            same=same,
            exact=False,
            stress_exact=False,
            max_rel="",
            stress_diffs="",
            mp80="",
        )
        if w:
            expected = evaluate(ref, checks)
            actual = evaluate(w, checks)
            row["exact"] = bool(
                np.isfinite(expected).all() and np.array_equal(expected, actual)
            )
            extra_ref = evaluate(ref, other)
            extra_fit = extra_ref if same else evaluate(w, other)
            row["stress_diffs"] = np.count_nonzero(extra_ref != extra_fit)
            row["stress_exact"] = bool(
                np.isfinite(extra_ref).all() and row["stress_diffs"] == 0
            )
            pairs = [(expected, actual), (extra_ref, extra_fit)]
            if all(np.isfinite(a).all() and np.isfinite(b).all() for a, b in pairs):
                row["max_rel"] = max(
                    np.max(abs(a - b) / np.maximum(1, abs(a))) for a, b in pairs
                )
            else:
                row["max_rel"] = "nonfinite"
            if not same:
                row["mp80"] = precise_difference(ref, w)
        rows.append(row)
    with Path(name).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("seconds", output["seconds"], "max RSS bytes", output["peak_bytes"])
    print("K  count hits exact1456 exactStress sameRPN shorter")
    for k in sorted({r["K_ref"] for r in rows}) + ["all"]:
        part = [r for r in rows if k == "all" or r["K_ref"] == k]
        print(
            k,
            len(part),
            sum(bool(r["rpn"]) for r in part),
            *(sum(r[f] for r in part) for f in ("exact", "stress_exact", "same")),
            sum(r["exact"] and r["K_found"] < r["K_ref"] for r in part),
        )
    print(Counter(r["stage"] for r in rows))
    print(
        "MP80",
        Counter(
            "same"
            if r["same"]
            else "missing"
            if not r["rpn"]
            else "unchecked"
            if r["mp80"] == "unchecked"
            else "matched"
            if float(r["mp80"]) <= 1e-60
            else "different"
            for r in rows
        ),
    )
    for r in rows:
        if (
            not r["exact"]
            or not r["stress_exact"]
            or (r["mp80"] and (r["mp80"] == "unchecked" or float(r["mp80"]) > 1e-60))
        ):
            print(
                r["target_id"],
                r["stage"],
                r["exact"],
                r["stress_diffs"],
                r["max_rel"],
                r["mp80"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("prepare")
    p.add_argument("targets")
    p.add_argument("folder")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--fresh", action="store_true")
    group.add_argument(
        "--long", action="store_true", help="210 targets at K=33,35,...45"
    )
    p.add_argument("--seed", type=int, default=777)
    p = subs.add_parser("score")
    p.add_argument("folder")
    p.add_argument("submission")
    p.add_argument("csv")
    p.add_argument("--stress", type=int, default=65536)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.targets, args.folder, args.fresh, args.seed, args.long)
    else:
        score(args.folder, args.submission, args.csv, args.stress)


if __name__ == "__main__":
    main()
