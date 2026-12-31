"""Cross-check witnesses using the upstream EML four-semantics evaluator."""

import argparse
import hashlib
import itertools
import json
import runpy
from pathlib import Path

from mpmath import mp

from .terms import witnesses

# VA00/SymbolicRegressionPackage, c3d890ee, EML_toolkit/EML_RPN_complexity
SEM4_SHA = "287fd389990a91c1fcae88246f81c2bb681eb64f642b7b461725f550243648d2"


def points(name):
    const = name.removesuffix("_ext")
    if const in ("pi", "minus_pi", "ln_pi", "exp_pi"):
        target = {
            "pi": +mp.pi,
            "minus_pi": -mp.pi,
            "ln_pi": mp.log(mp.pi),
            "exp_pi": mp.exp(mp.pi),
        }[const]
        return [(None, None, target)]
    if name in ("power_c", "power_ext"):
        return points("power")
    if name in ("inverse_ext", "divide_ext", "logbase_ext", "norm_ext"):
        return points(
            {
                "inverse_ext": "inv",
                "divide_ext": "divide",
                "logbase_ext": "logbase",
                "norm_ext": "norm2",
            }[name]
        )
    positive = [
        mp.mpf(v)
        for v in ["0.000001", "0.0625", "0.5", "0.99999", "1", "1.00001", "2", "4"]
    ]
    real = [
        mp.mpf(v)
        for v in ["-3", "-1", "-0.1", "-0.000001", "0", "0.000001", "0.1", "1", "3"]
    ]
    special = [
        *real,
        mp.e,
        mp.exp(mp.e),
        mp.j,
        mp.pi * mp.j,
        -mp.pi * mp.j,
        mp.mpc(-1, "1e-20"),
        mp.mpc(-1, "-1e-20"),
        mp.mpc(2, -7),
        mp.mpc(-2, 9),
        mp.mpc(-1, 39),
    ]
    if name == "complex_base":
        # Centre of the switch, the unit circle, both sides of the cut,
        # and a base with Log(z)/2 = exp(e) that breaks an unshifted quotient.
        eps = mp.mpf("1e-16")
        bases = [
            mp.mpf(2),
            mp.mpf(-1),
            mp.j,
            mp.mpc(2, -3),
            1 + eps,
            mp.exp(2 * mp.exp(mp.e)),
            mp.mpc(-1, -eps),
        ]
        arguments = [
            mp.mpf(1),
            mp.mpf(-1),
            mp.mpf(2),
            mp.mpf("0.5"),
            mp.j,
            -mp.j,
            mp.mpc(3, 4) / 5,
            mp.mpc(-1, eps),
            mp.mpc(-1, -eps),
            1 + eps,
            1 - eps,
            1 + mp.j * eps,
            mp.mpc(2, 3),
        ]
        return [
            (z, w, mp.log(w) / mp.log(z))
            for z, w in itertools.product(bases, arguments)
        ]
    if name in ("root_at_zero", "power_at_zero", "power_at_zero_ext"):
        # Include exact zero, both sides of 1, equal inputs and negative powers.
        xs = [mp.mpf(v) for v in ("0", "1e-12", ".25", ".5", "1", "2", "4")]
        xs += [1 + sign * mp.mpf("1e-16") for sign in (-1, 1)]
        if name == "root_at_zero":
            return [(x, None, mp.sqrt(x)) for x in xs]
        ys = [mp.mpf(v) for v in ("-2", "-.25", "0", "1e-6", ".5", "1", "2", "4")]
        return [
            (x, y, x**y) for x in xs for y in dict.fromkeys([*ys, x]) if x > 0 or y > 0
        ]
    if name in ("sqrt", "sqrt_zero", "sqrt_positive"):
        return [
            (x, None, mp.sqrt(x))
            for x in positive + ([mp.mpf(0)] if name == "sqrt_zero" else [])
        ]
    if name == "square_ext":
        return [(x, None, x * x) for x in real]
    if name == "multiply_ext":
        return [(x, y, x * y) for x in real for y in real]
    if name == "inv":
        return [(x, None, 1 / x) for x in real if x]
    if name == "divide":
        return [(x, y, x / y) for x in real for y in real if y]
    if name == "logbase":
        return [
            (x, y, mp.log(y) / mp.log(x)) for x in positive if x != 1 for y in positive
        ]
    if name == "power":
        return [(x, y, x**y) for x in positive for y in real]
    if name == "norm2":
        return [
            (x, y, x * x + y * y)
            for x in real + [mp.exp(mp.e)]
            for y in real + [mp.exp(mp.e)]
        ]
    if name == "log":
        return [(z, None, mp.log(z)) for z in special if z]
    if name == "sqrt_complex":
        return [(z, None, mp.sqrt(z)) for z in special]
    if name == "one_minus":
        return [(z, None, 1 - z) for z in special]
    target = {
        "mean": lambda z, w: (z + w) / 2,
        "diff": lambda z, w: z - w,
        "sum": lambda z, w: z + w,
        "squares": lambda z, w: z * z + w * w,
    }[name]
    # Include the branch cut, winding by several full turns, partial and
    # complete cancellation, and both inputs equal to zero.
    return [(z, w, target(z, w)) for z, w in itertools.product(special[4:], repeat=2)]


def verify(value, term, dps):
    with mp.workdps(dps):
        cases = points(term.name)
        worst = mp.mpf(0)
        failed = []
        retries = 0
        for x, y, t in cases:
            got = value(term.rpn, sem=term.sem, x=x, y=y, dps=dps)
            if got is None and term.sem in ("R", "Rinf"):
                # sem4 stops above |Re a|=1e5 even if the mathematical exp
                # is finite. Repeat only those cases, logging every retry.
                previous = value.__globals__["AMAX"]
                try:
                    value.__globals__["AMAX"] = mp.mpf("1e18")
                    retries += 1
                    got = value(term.rpn, sem=term.sem, x=x, y=y, dps=dps)
                finally:
                    value.__globals__["AMAX"] = previous
            if got is None or not mp.isfinite(got):
                failed.append([str(x), str(y), "guard/undefined"])
                continue
            err = abs(got - t) / max(1, abs(t))
            worst = max(worst, err)
            if err > mp.mpf(10) ** (-dps // 2 + 10):
                failed.append([str(x), str(y), mp.nstr(err, 8)])
        return {
            "name": term.name,
            "dps": dps,
            "K": term.k,
            "total": len(cases),
            "raised_guard": retries,
            "failures": failed,
            "max_scaled_error": mp.nstr(worst, 8),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sem4", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.sem4.read_bytes()).hexdigest()
    if digest != SEM4_SHA:
        raise ValueError("incorrect sem4.py version")
    value = runpy.run_path(str(args.sem4))["value"]
    reports = []
    for dps in (128, 256):
        for t in witnesses():
            rec = verify(value, t, dps)
            reports.append(rec)
            print(
                dps,
                t.name,
                t.k,
                rec["total"],
                len(rec["failures"]),
                rec["max_scaled_error"],
                flush=True,
            )
    args.out.write_text(
        json.dumps({"sem4_sha256": digest, "checks": reports}, indent=2)
    )
    if any(r["failures"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
