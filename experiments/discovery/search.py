"""Numerical proposal generation. This module cannot mark a formula as proven."""

from __future__ import annotations

import cmath
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from .goals import guides
from .patterns import parse

INF = complex(math.inf)
M = "11111E1EEEE"  # A fully counted expression for -infinity.


def edge(z, mode, left):
    """Compute one side of exp(A)-Log(B), with conservative range limits."""
    real = mode.startswith("R")
    extended = mode.endswith("inf")
    if (real and z.imag) or (not extended and not cmath.isfinite(z)):
        return None
    if left:
        if z in (INF, -INF):
            return INF if z == INF else 0j
        if not -680 < z.real < 680 or abs(z.imag) > 1e8:
            return None
        return cmath.exp(z)
    if real and z.real < 0:
        return None
    if z == 0:
        return -INF if extended else None
    if z in (INF, -INF):
        return INF
    return cmath.log(complex(z.real, 0.0) if z.imag == 0 else z)


def difference(a, b):
    if a == INF and b == INF:
        return None
    if a == INF or b == -INF:
        return INF
    if b == INF:
        return -INF
    z = a - b
    if not cmath.isfinite(z):
        return None
    # Snap components for this cheap filter only. The validator starts again
    # at the leaves in the pinned mpmath evaluator.
    eps = 2e-13 * max(abs(a), abs(b))
    return complex(
        0 if abs(z.real) <= eps else z.real, 0 if abs(z.imag) <= eps else z.imag
    )


def vector(items):
    values = []
    for item in items:
        if item is None:
            return None
        values.append(item)
    return tuple(values)


def close(x, y):
    return x == y or (
        cmath.isfinite(x)
        and cmath.isfinite(y)
        and abs(x - y) <= 2e-8 * max(1, abs(x), abs(y))
    )


def agrees(a, b):
    return (
        a is not None
        and b is not None
        and all(close(x, y) for x, y in zip(a, b, strict=True))
    )


def bucket(z):
    # Coarsely key two components. Exact agreement is never inferred from a key.
    return round(math.asinh(z.real) * 1e6), round(math.asinh(z.imag) * 1e6)


@lru_cache(maxsize=32)
def grammar(alphabet, k):
    """All full ordered trees up to a small size, without named constants."""
    if k == 1:
        return tuple(alphabet)
    return tuple(
        a + b + "E"
        for i in range(1, k, 2)
        for a in grammar(alphabet, i)
        for b in grammar(alphabet, k - 1 - i)
    )


@dataclass(frozen=True)
class Proposal:
    word: str
    method: str
    old: str
    new: str
    rule_id: int | None = None


@dataclass(frozen=True)
class Budget:
    k: int = 7
    constants: int = 17
    pairs: int = 350
    mutations: int = 180
    checks: int = 8

    def __post_init__(self):
        if self.k not in (3, 5, 7, 9) or self.constants not in range(3, 22, 2):
            raise ValueError(
                "K must be odd: 3..9 for functions and 3..21 for constants"
            )
        if min(self.pairs, self.mutations) < 0 or self.checks < 1:
            raise ValueError("invalid work limits")


class Pool:
    """One local value table. It must not be shared between probe sets."""

    def __init__(self, mode, probes):
        self.mode = mode
        self.n = len(probes)
        self.values = {"1": (1 + 0j,) * self.n}
        for i, c in enumerate("xy"):
            if all(p[i] is not None for p in probes):
                self.values[c] = tuple(complex(p[i]) for p in probes)

    def edges(self, v, left):
        if v is not None:
            return vector(edge(x, self.mode, left) for x in v)
        return None

    def combine(self, a, b):
        if a is None or b is None:
            return None
        return vector(
            difference(edge_a, edge_b)
            if edge_a is not None and edge_b is not None
            else None
            for edge_a, edge_b in (
                (edge(x, self.mode, True), edge(y, self.mode, False))
                for x, y in zip(a, b, strict=True)
            )
        )

    def evaluate(self, word, *, remember=False):
        if word in self.values:
            return self.values[word]
        local = {} if not remember else self.values
        for s, children in parse(word).items():
            if s in self.values:
                continue
            if children is None:
                return None
            a, b = children
            local[s] = self.combine(
                self.values.get(a, local.get(a)), self.values.get(b, local.get(b))
            )
        return local.get(word)

    def fill(self, source, parts, budget, library):
        alphabet = "1" + "".join(c for c in "xy" if c in source)
        for word in library:
            if set(word) <= set(alphabet + "E"):
                self.evaluate(word, remember=True)
        for alpha, lim in [("1", budget.constants), (alphabet, budget.k)]:
            if alpha == "1" and lim == budget.k:
                continue
            for k in range(3, lim + 1, 2):
                for w in grammar(alpha, k):
                    if w not in self.values:
                        self.evaluate(w, remember=True)
        # Expand unary contexts around observed fragments. No list of
        # equivalent pairs is supplied. The joins infer which ones to use.
        for u in parts:
            if len(u) >= len(source):
                continue
            for s in (u + "1E", "1" + u + "E", "11" + u + "E1EE"):
                if len(s) < len(source):
                    self.evaluate(s, remember=True)
            if self.mode.endswith("inf"):
                for s in (M + u + "E", M + u + "E1E"):
                    if len(s) < len(source):
                        self.evaluate(s, remember=True)


def shortlist(words, n, rng):
    if len(words) <= n:
        return words
    m = n // 2
    return words[:m] + rng.sample(words[m:], n - m)


def local_joins(pool, parts, budget, rng):
    """Replace a subtree by a shorter word or a new join with the same signature."""
    direct = defaultdict(list)
    left_by_value = defaultdict(list)
    rights = []
    for word, v in sorted(
        pool.values.items(), key=lambda item: (len(item[0]), item[0])
    ):
        if v is None:
            continue
        if cmath.isfinite(v[0]):
            direct[bucket(v[0])].append(word)
        left = pool.edges(v, True)
        right = pool.edges(v, False)
        if left is not None and cmath.isfinite(left[0]):
            left_by_value[bucket(left[0])].append((word, left))
        if right is not None and cmath.isfinite(right[0]):
            rights.append((word, right))
    # Alternate short and random fragments, always keeping the actual children.
    focused = [r for r in rights if r[0] in parts]
    sampled = shortlist([r for r in rights if r[0] not in parts], budget.pairs, rng)
    rhs = sorted(focused + sampled, key=lambda r: len(r[0]))
    for old in parts:
        target = pool.values.get(old)
        if len(old) < 3 or target is None or not cmath.isfinite(target[0]):
            continue
        best = len(old)
        for candidate in direct[bucket(target[0])]:
            if len(candidate) >= best:
                break
            if agrees(target, pool.values[candidate]):
                best = len(candidate)
                yield old, candidate, "match"
                break
        for b, right in rhs:
            if len(b) + 2 >= best:
                break
            key = bucket(target[0] + right[0])
            for a, left in left_by_value.get(key, ()):
                cost = len(a) + len(b) + 1
                if cost >= best:
                    break
                if agrees(
                    target,
                    vector(difference(x, y) for x, y in zip(left, right, strict=True)),
                ):
                    best = cost
                    yield old, a + b + "E", "join"
                    break


def mutate(pool, parts, source, budget, rng):
    """Change correlated constants; optionally refit a constant right child."""
    if not budget.mutations or not parts[source]:
        return
    left, right = parts[source]
    target = pool.values[source]
    if target is None or not cmath.isfinite(target[0]):
        return
    const = sorted(
        (
            s
            for s, v in pool.values.items()
            if v and not (set("xy") & set(s)) and cmath.isfinite(v[0])
        ),
        key=lambda s: (len(s), s),
    )
    index = defaultdict(list)
    for s in const:
        index[bucket(pool.values[s][0])].append(s)
    groups = []
    for old in sorted(parts, key=lambda w: (-len(w), w)):
        if len(old) < 5 or set(old) & set("xy"):
            continue
        v = pool.values[old]
        if v is None or not cmath.isfinite(v[0]):
            continue
        # Keep the imaginary part on complex cuts. A constant can be
        # replaced at many positions without preserving its real part.
        choices = [
            s
            for s in const
            if len(s) < len(old) and close(pool.values[s][0].imag, v[0].imag)
        ]
        if choices:
            priority = 0 if v[0].imag else 1
            groups.append((priority, old, shortlist(choices, 24, rng)))
    groups.sort(key=lambda t: t[0])
    count = 0
    for priority in (0, 1):
        for i in range(24):
            for level, old, choices in groups:
                if level != priority or i >= len(choices):
                    continue
                if count >= budget.mutations:
                    return
                count += 1
                new = choices[i]
                word = source.replace(old, new)
                if agrees(pool.evaluate(word), target):
                    yield Proposal(word, "substitute", source, word)
                if "x" in right or "y" in right or old not in left:
                    continue
                lhs = left.replace(old, new)
                v = pool.evaluate(lhs)
                if v is None:
                    continue
                a = edge(v[0], pool.mode, True)
                if a is None or not cmath.isfinite(a):
                    continue
                wanted = edge(a - target[0], pool.mode, True)
                if wanted is None or not cmath.isfinite(wanted):
                    continue
                for b in index.get(bucket(wanted), ()):
                    w = lhs + b + "E"
                    if len(w) >= len(source):
                        break
                    if agrees(pool.combine(v, pool.values[b]), target):
                        yield Proposal(w, "refit", source, w)
                        break


def proposals(goal, source, seed, budget, rules=(), library=(), feedback=()):
    """Yield ranked, deduplicated local hypotheses for independent validation."""
    rng = random.Random(seed)
    # Keep extreme cases in the high-precision validator. A single overflow
    # in the fast filter would otherwise disable matching even on good probes.
    usable = [
        pair for pair in feedback if Pool(goal.sem, [pair]).evaluate(source) is not None
    ]
    pool = Pool(goal.sem, guides(goal, seed) + usable)
    parts = parse(source)
    target = pool.evaluate(source, remember=True)
    found = {}

    def add(p):
        if len(p.word) >= len(source) or p.word in found:
            return
        if target is not None and not agrees(target, pool.evaluate(p.word)):
            return
        found[p.word] = p

    for rule_id, rule in rules:
        for old, new, word in rule.apply(source, parts):
            add(Proposal(word, "reuse", old, new, rule_id))
    pool.fill(source, parts, budget, library)
    for old, new, method in local_joins(pool, parts, budget, rng):
        add(Proposal(source.replace(old, new), method, old, new))
    for p in mutate(pool, parts, source, budget, rng):
        add(p)
    return sorted(
        found.values(), key=lambda p: (len(p.word), p.method != "reuse", p.word)
    )
