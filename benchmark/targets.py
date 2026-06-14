"""Benchmark target formulas, organized by expected difficulty tier.

Tier conventions (matches the project plan):
    EASY    — depth 3-4, baseline expected to recover at high rate
    MEDIUM  — depth 5-6, baseline starts to fail (paper Sect. 4.3)
    HARD    — depth 7+, baseline reliably times out
    ML      — feature-engineering shapes that show up in tabular ML
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Target:
    name: str           # short identifier
    formula: str        # Wolfram-style formula consumed by the EML compiler
    arity: int          # number of free variables (matches probe table)
    tier: str           # "EASY" | "MEDIUM" | "HARD" | "ML"
    notes: str = ""     # citation-style hint, e.g. "paper Table 4 timeout"


TARGETS: list[Target] = [
    # --- EASY: depth 3-4 -------------------------------------------------
    Target("exp_x", "Exp[x]", 1, "EASY"),
    Target("log_x", "Log[x]", 1, "EASY"),
    Target("sqr_x", "Sqr[x]", 1, "EASY"),
    Target("inv_x", "Inv[x]", 1, "EASY"),
    Target("minus_x", "Minus[x]", 1, "EASY"),
    Target("plus", "Plus[x, y]", 2, "EASY"),
    Target("subtract", "Subtract[x, y]", 2, "EASY"),
    Target("times", "Times[x, y]", 2, "EASY"),
    Target("e", "E", 0, "EASY"),

    # --- MEDIUM: depth 5-6 -----------------------------------------------
    Target("log_div", "Log[x/y]", 2, "MEDIUM"),
    Target("hypot", "Hypot[x, y]", 2, "MEDIUM", notes="paper Table 4 — search timed out at >27"),
    Target("avg", "Avg[x, y]", 2, "MEDIUM", notes="paper Table 4 — search timed out at >27"),
    Target("power", "Power[x, y]", 2, "MEDIUM"),
    Target("log_xy", "Log[x, y]", 2, "MEDIUM"),
    Target("sin_x", "Sin[x]", 1, "MEDIUM"),
    Target("cos_x", "Cos[x]", 1, "MEDIUM"),
    Target("tan_x", "Tan[x]", 1, "MEDIUM"),
    Target("sqrt_x", "Sqrt[x]", 1, "MEDIUM", notes="paper Table 4 — only partial bound"),

    # --- HARD: depth 7+ --------------------------------------------------
    Target("sigmoid", "LogisticSigmoid[x]", 1, "HARD"),
    Target("tanh", "Tanh[x]", 1, "HARD"),
    Target("sinh", "Sinh[x]", 1, "HARD"),
    Target("cosh", "Cosh[x]", 1, "HARD"),
    Target("softplus", "Log[1 + Exp[x]]", 1, "HARD"),
    Target("arcsin", "ArcSin[x]", 1, "HARD"),
    Target("arctan", "ArcTan[x]", 1, "HARD"),

    # --- ML: feature engineering ----------------------------------------
    Target("ml_log1p", "Log[1 + x]", 1, "ML", notes="log-transform of count features"),
    Target("ml_softsign", "x / (1 + Abs[x])", 1, "ML", notes="bounded normalization"),
    Target("ml_zlogratio", "Log[x / y]", 2, "ML", notes="price-vs-baseline ratio"),
]


def by_tier(tier: str) -> list[Target]:
    return [t for t in TARGETS if t.tier == tier]


def get_target(name: str) -> Target:
    for t in TARGETS:
        if t.name == name:
            return t
    raise KeyError(f"no target named {name!r}; available: {[t.name for t in TARGETS]}")
