"""Build pure-EML training corpus by bottom-up exhaustive enumeration.

Phase B-1 of the distilled-transformer track. Produces a JSONL file of
(signature, shortest_pure_eml_tree, K) tuples for every semantically
distinct value reachable in pure EML grammar at K ≤ max_k.

Algorithm: dynamic programming over RPN size.
  level[1] = {Const("1")} ∪ {Var(name) for name in vars}
  level[k] = { Eml(a, b) : a ∈ level[i], b ∈ level[k-1-i], i ∈ [1, k-2] }
  Across all levels we keep only one representative per numeric signature
  (the shortest one — first one popped is shortest because we iterate k
  in ascending order).

Output format: one JSON object per line with keys:
  signature : tuple of (re_int, im_int) qkey pairs — one per probe
  rpn       : space-separated RPN tokens
  k         : token count (== Kolmogorov complexity)
  arity     : number of free variables (0, 1, or 2)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import (
    Signature, SignatureExt, default_probes, signature, signature_inf_aware,
)
from eml.rpn import to_rpn_str
from eml.tree import Const, Eml, Node, Var


def enumerate_pure_eml(
    max_k: int,
    arity: int,
    *,
    progress_every: int = 5,
    inf_aware: bool = False,
) -> dict:
    """Bottom-up DP over RPN-size in pure EML grammar.

    Returns: {signature: (tree, k)} — for each distinct signature the smallest
    tree (lowest k) found at that signature.

    If `inf_aware=True`, intermediate trees that evaluate to ±∞ at probes are
    kept as their own equivalence classes (instead of dropped). This is needed
    to enumerate paper-known forms that rely on extended-reals chains like
    `eml(1, 0) = e − ln(0) = +∞` recovering to finite at the top level.
    """
    if arity not in (0, 1, 2):
        raise ValueError(f"arity must be 0, 1, or 2; got {arity}")
    var_names = ["x", "y"][:arity]
    probes = default_probes(arity if arity in (1, 2) else 1)
    sig_fn = signature_inf_aware if inf_aware else signature

    # by_size[k] = list of (signature, tree) reached at size exactly k
    by_size: dict[int, list] = {1: []}
    by_sig: dict = {}

    # K=1: terminals
    starting = [Const("1")] + [Var(name) for name in var_names]
    for term in starting:
        sig = sig_fn(term, probes)
        if sig is None:
            continue
        if sig not in by_sig:
            by_sig[sig] = (term, 1)
            by_size[1].append((sig, term))

    n_at = lambda k: len(by_size.get(k, []))  # noqa: E731
    print(f"[init] arity={arity}, max_k={max_k}, level 1 has {n_at(1)} unique signatures")

    # Iterate k = 3, 5, 7, ... (only odd k in pure-EML grammar)
    t0 = time.perf_counter()
    for k in range(3, max_k + 1, 2):
        new_at_level: list[tuple[Signature, Node]] = []
        # k-token tree = Eml(left, right) with size(left) + size(right) + 1 = k
        # ⇒ size(left) ∈ [1, k-2]
        for kl in range(1, k - 1):
            kr = k - 1 - kl
            left_pool = by_size.get(kl, [])
            right_pool = by_size.get(kr, [])
            if not left_pool or not right_pool:
                continue
            for _, tree_l in left_pool:
                for _, tree_r in right_pool:
                    candidate = Eml(tree_l, tree_r)
                    sig = sig_fn(candidate, probes)
                    if sig is None:
                        continue
                    existing = by_sig.get(sig)
                    if existing is None:
                        by_sig[sig] = (candidate, k)
                        new_at_level.append((sig, candidate))
                    # If existing is at smaller or equal k, keep it.
                    # If existing is at LARGER k... that can't happen since we
                    # iterate k ascending.

        by_size[k] = new_at_level
        if k % progress_every == 1 or k == max_k:
            elapsed = time.perf_counter() - t0
            print(
                f"[level {k:>3}] {len(new_at_level):>6} new sigs  "
                f"total={len(by_sig):>7}  elapsed={elapsed:.1f}s"
            )

    return by_sig


def save_corpus(by_sig: dict, arity: int, path: str) -> None:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for sig, (tree, k) in by_sig.items():
            # Each entry of sig is (re_key, im_key) — both are int OR str
            # ('+inf'/'-inf'). JSON handles both transparently.
            rec = {
                "signature": [list(qk) for qk in sig],
                "rpn": to_rpn_str(tree),
                "k": k,
                "arity": arity,
            }
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"[saved] {n} records → {path}")


def k_distribution(by_sig: dict[Signature, tuple[Node, int]]) -> dict[int, int]:
    out: dict[int, int] = {}
    for sig, (tree, k) in by_sig.items():
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def main() -> int:
    p = argparse.ArgumentParser(prog="build_corpus")
    p.add_argument("--max-k", type=int, default=13)
    p.add_argument("--arity", type=int, choices=[0, 1, 2], default=2)
    p.add_argument("--out", default=None,
                   help="output JSONL path (default: corpus_pureEML_arity{N}_k{K}.jsonl)")
    p.add_argument("--inf-aware", action="store_true",
                   help="keep ±∞ intermediates as their own equivalence classes")
    args = p.parse_args()

    out = args.out or f"corpus_pureEML_arity{args.arity}_k{args.max_k}.jsonl"
    by_sig = enumerate_pure_eml(args.max_k, args.arity, inf_aware=args.inf_aware)

    dist = k_distribution(by_sig)
    print()
    print("K distribution:")
    for k, n in dist.items():
        print(f"  K={k:>3}: {n:>6} unique signatures")
    print(f"  total : {sum(dist.values())} records")

    save_corpus(by_sig, args.arity, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
