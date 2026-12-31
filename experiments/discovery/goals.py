"""Input contracts and numerical checks independent of the search heuristics."""

from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from mpmath import mp

from experiments.bounds.terms import Witness
from experiments.bounds.verify import SEM4_SHA, points
from formal.audit import CLAIMS

from . import _sem4
from .patterns import parse

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "bounds" / "witnesses.tsv"


@dataclass(frozen=True)
class Goal:
    name: str
    table: int
    sem: str
    domain: str
    source: str

    @property
    def key(self):
        parts = (self.name, str(self.table), self.sem, self.domain, self.source)
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()

    def witness(self, word):
        return Witness(
            self.name, self.table, self.sem, self.domain, len(self.source), word
        )


def read_goals(path=DEFAULT_INPUT):
    seen = set()
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name, word = row["name"], row["rpn"]
            if name in seen or name not in CLAIMS:
                raise ValueError(f"duplicate or unknown goal: {name}")
            seen.add(name)
            spec = CLAIMS[name]
            if (row["sem"], row["domain"]) != (spec.mode, spec.domain):
                raise ValueError(f"changed domain or semantics for {name}")
            if len(word) != int(row["K"]) or len(word) > 10000:
                raise ValueError(f"bad K for {name}")
            parse(word)
            if spec.domain == "const" and set(word) - set("1E"):
                raise ValueError("variable in constant")
            rows.append(Goal(name, int(row["table"]), spec.mode, spec.domain, word))
    if not rows:
        raise ValueError("empty input")
    return rows


def check_reference():
    if hashlib.sha256(Path(_sem4.__file__).read_bytes()).hexdigest() != SEM4_SHA:
        raise ValueError("unexpected sem4 reference version")


def extra_points(name, seed, count):
    """Build fresh inputs at the active precision, without using the source word."""
    if CLAIMS[name].domain == "const":
        return []
    rng = random.Random(seed)

    def draw():
        # Nonzero dyadic with a modest magnitude. Probe both half-planes.
        return mp.mpf(rng.choice((-1, 1)) * rng.randint(17, 183)) / 128

    def z():
        return mp.mpc(draw(), draw())

    eps = mp.mpf("1e-22")
    result = []
    if name in ("log", "complex_base", "sqrt_complex"):
        for t in (
            mp.mpf(-1),
            -mp.exp(mp.e),
            -1 + eps * mp.j,
            -1 - eps * mp.j,
            mp.exp(mp.e),
            mp.exp(-mp.e),
        ):
            if name == "complex_base":
                result += [(t, mp.mpf(1), mp.mpf(0)), (t, -1, mp.log(-1) / mp.log(t))]
            elif name == "log":
                result.append((t, None, mp.log(t)))
            else:
                result.append((t, None, mp.sqrt(t)))
    if name in ("root_at_zero", "power_at_zero", "power_at_zero_ext"):
        for x in (mp.mpf(0), eps, mp.mpf(1), 1 + eps):
            if name == "root_at_zero":
                result.append((x, None, mp.sqrt(x)))
            else:
                result.append((x, mp.mpf("0.5"), mp.sqrt(x)))
    if name in ("logbase", "logbase_ext"):
        for a in (1 - eps, 1 + eps):
            result.append((a, mp.mpf(1), mp.mpf(0)))
    for _ in range(count):
        x, y = draw(), draw()
        if name in ("inv", "inverse_ext"):
            row = x, None, 1 / x
        elif name in ("divide", "divide_ext"):
            row = x, y, x / y
        elif name == "multiply_ext":
            row = x, y, x * y
        elif name == "square_ext":
            row = x, None, x * x
        elif name in ("norm2", "norm_ext"):
            row = x, y, x * x + y * y
        elif name in ("logbase", "logbase_ext"):
            a, b = abs(x), abs(y)
            if a == 1:
                a = mp.mpf("1.125")
            row = a, b, mp.log(b) / mp.log(a)
        elif name in ("sqrt", "sqrt_zero", "sqrt_positive", "root_at_zero"):
            row = abs(x), None, mp.sqrt(abs(x))
        elif name in (
            "power",
            "power_ext",
            "power_c",
            "power_at_zero",
            "power_at_zero_ext",
        ):
            row = abs(x), y, abs(x) ** y
        elif name in ("log", "sqrt_complex", "one_minus"):
            a = z()
            row = (
                a,
                None,
                {"log": mp.log, "sqrt_complex": mp.sqrt, "one_minus": lambda u: 1 - u}[
                    name
                ](a),
            )
        else:
            a, b = z(), z()
            value = {
                "complex_base": lambda a, b: mp.log(b) / mp.log(a),
                "sum": lambda a, b: a + b,
                "diff": lambda a, b: a - b,
                "mean": lambda a, b: (a + b) / 2,
                "squares": lambda a, b: a * a + b * b,
            }[name](a, b)
            row = a, b, value
        result.append(row)
    return result


def guides(goal, seed):
    """Small, well-conditioned search set. Holdouts are generated separately."""
    if goal.domain == "const":
        return [(None, None)]
    with mp.workdps(40):
        fresh = extra_points(goal.name, seed, 4)[-4:]
        contrast = {
            "complex_base": [(2, 1), (-1, -1), (2, 2), (2, 1j)],
            "root_at_zero": [(0, None), (1, None)],
            "power_at_zero": [(0, 1), (1, 0)],
            "power_at_zero_ext": [(0, 1), (1, 0)],
            "sqrt_zero": [(0, None), (1, None)],
            "sqrt_complex": [(0, None), (-1, None)],
            "log": [(-1, None), (1, None)],
        }.get(goal.name, [])
        return contrast + [
            (complex(x), None if y is None else complex(y)) for x, y, _ in fresh
        ]


def evaluate(word, sem, x, y, dps):
    """Use the pinned evaluator, including the project's real-only guard retry."""
    got = _sem4.value(word, sem=sem, x=x, y=y, dps=dps)
    retry = got is None and sem in ("R", "Rinf")
    if retry:
        old = _sem4.AMAX
        try:
            _sem4.AMAX = mp.mpf("1e18")
            got = _sem4.value(word, sem=sem, x=x, y=y, dps=dps)
        finally:
            _sem4.AMAX = old
    return got, retry


def validate(goal, word, seed, *, previous_seeds=(), holdout_only=False):
    """Rebuild the mathematical targets at each dps. Never compare to a fitted tree."""
    parse(word)
    if set(word).intersection("xy") - set(goal.source):
        raise ValueError("candidate introduces a new variable")
    report = {"checks": 0, "raised_guard": 0, "passes": []}

    def fmt(x):
        return None if x is None else mp.nstr(x, 42)

    for dps in (128, 256, 600) if goal.domain == "const" else (128, 256):
        with mp.workdps(dps):
            worst = mp.mpf(0)
            samples = (
                [] if holdout_only and goal.domain != "const" else points(goal.name)
            )
            for s in dict.fromkeys([seed, *previous_seeds]):
                samples.extend(extra_points(goal.name, s, 8))
            if not samples:
                raise ValueError("empty validation set")
            for x, y, target in samples:
                got, retry = evaluate(word, goal.sem, x, y, dps)
                report["checks"] += 1
                report["raised_guard"] += int(retry)
                bad = got is None or not mp.isfinite(got)
                err = mp.inf if bad else abs(got - target) / max(1, abs(target))
                if not mp.isfinite(err) or err > mp.mpf(10) ** (-dps // 2 + 10):
                    report["failure"] = {
                        "dps": dps,
                        "x": fmt(x),
                        "y": fmt(y),
                        "expected": fmt(target),
                        "got": fmt(got),
                        "reason": "undefined or guard" if bad else "mismatch",
                    }
                    return report
                worst = max(worst, err)
            report["passes"].append(
                {"dps": dps, "samples": len(samples), "max_error": mp.nstr(worst, 8)}
            )
    return report
