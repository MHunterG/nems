"""Numeric-signature canonicalization for EML trees.

There is no syntactic canonicalizer: equivalence is decided by evaluation at fixed
transcendental probe points and quantizing the resulting complex value to 1e-10.
Justified informally by Schanuel's conjecture (distinct exp/log expressions don't
collide accidentally on transcendental probes).

This is a direct port of `qkey` + `signature` + `sample_inputs` from
/tmp/sr-eml/rust_autogen_search/src/main.rs.
"""
from __future__ import annotations
import math
from typing import Mapping, Optional, Sequence

from .numeric import evaluate
from .tree import Node, free_vars

GLAISHER = 1.2824271291006226
EULER_GAMMA = 0.5772156649015329

# 6 single-variable probes
PROBES_1: list[Mapping[str, complex]] = [
    {"x": -1.3 + 0j},
    {"x": -0.4 + 0j},
    {"x": 0.3 + 0j},
    {"x": 0.9 + 0j},
    {"x": 2.1 + 0j},
    {"x": 0.8 + 0.2j},
]
# 4 two-variable probes; first slot uses the transcendental pair (γ, A) per paper.
PROBES_2: list[Mapping[str, complex]] = [
    {"x": EULER_GAMMA + 0j, "y": GLAISHER + 0j},
    {"x": 1.3 + 0j, "y": 0.7 + 0j},
    {"x": 0.8 + 0.2j, "y": 1.1 + 0j},
    {"x": -0.7 + 0j, "y": 0.4 + 0.9j},
]
PROBES_0: list[Mapping[str, complex]] = [{}]

PROBES_BY_ARITY: dict[int, list[Mapping[str, complex]]] = {
    0: PROBES_0,
    1: PROBES_1,
    2: PROBES_2,
}

QUANT = 1e10
# Values whose magnitude exceeds this are treated as junk: multiplying by QUANT
# overflows float64 and `round(inf)` raises OverflowError. We deem any such
# value semantically equivalent to infinity for signature purposes.
_QKEY_MAX_ABS = 1e290


def qkey(z: complex) -> tuple[int, int]:
    """10-decimal quantization. Two values agreeing to ~1e-10 hash the same."""
    return (round(z.real * QUANT), round(z.imag * QUANT))


Probes = Sequence[Mapping[str, complex]]
Signature = tuple[tuple[int, int], ...]


def default_probes(arity: int) -> Probes:
    if arity in PROBES_BY_ARITY:
        return PROBES_BY_ARITY[arity]
    raise ValueError(f"No default probes for arity {arity}")


def signature(node: Node, probes: Optional[Probes] = None) -> Optional[Signature]:
    """Numeric signature. None means the tree is junk (overflow/undefined at some probe)."""
    if probes is None:
        arity = len(free_vars(node))
        probes = default_probes(arity if arity in PROBES_BY_ARITY else 2)
    out: list[tuple[int, int]] = []
    for p in probes:
        v = evaluate(node, p)
        if v is None:
            return None
        if not (math.isfinite(v.real) and math.isfinite(v.imag)):
            return None
        if abs(v.real) > _QKEY_MAX_ABS or abs(v.imag) > _QKEY_MAX_ABS:
            return None
        out.append(qkey(v))
    return tuple(out)


def equivalent(a: Node, b: Node, probes: Optional[Probes] = None) -> bool:
    """True iff `a` and `b` agree numerically on every probe (junk → never equal)."""
    sa = signature(a, probes)
    sb = signature(b, probes)
    return sa is not None and sa == sb


# ----- Inf-aware signature (preserves extended-reals intermediates) -------

# Sentinel tokens for the inf-aware variant: distinct from any qkey int so the
# downstream dedup map sees them as their own equivalence class.
_INF_PLUS = "+inf"
_INF_MINUS = "-inf"


def _bucket_inf_aware(x: float) -> object:
    """Quantize a finite float to qkey int, or return a +inf/-inf sentinel."""
    if math.isinf(x):
        return _INF_PLUS if x > 0 else _INF_MINUS
    return round(x * QUANT)


SignatureExt = tuple[tuple, ...]


def signature_inf_aware(node: Node, probes: Optional[Probes] = None) -> Optional[SignatureExt]:
    """Like `signature()`, but treats `+inf`, `-inf` as their own equivalence
    classes instead of folding them into the junk bucket. Only NaN values are
    rejected (returns None).

    This unblocks pure-EML enumeration of compiler chains that legitimately
    rely on extended-reals semantics — `eml(1, 0) = e - ln(0) = +inf` as an
    intermediate, then later combined to recover a finite value (e.g. the
    paper-known K=15 form for -1).
    """
    from .numeric import evaluate_raw

    if probes is None:
        arity = len(free_vars(node))
        probes = default_probes(arity if arity in PROBES_BY_ARITY else 2)
    out: list[tuple] = []
    for p in probes:
        v = evaluate_raw(node, p)
        if v is None:
            return None
        re, im = float(v.real), float(v.imag)
        if math.isnan(re) or math.isnan(im):
            return None
        # Cap absurdly large finite magnitudes too so qkey doesn't overflow.
        if abs(re) > _QKEY_MAX_ABS:
            re = float("inf") if re > 0 else float("-inf")
        if abs(im) > _QKEY_MAX_ABS:
            im = float("inf") if im > 0 else float("-inf")
        out.append((_bucket_inf_aware(re), _bucket_inf_aware(im)))
    return tuple(out)
