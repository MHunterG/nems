"""Re-check paper Table 4 with paper's single-probe (γ, A) equivalence.

Our standard corpus uses 4 probes for arity-2, which is STRICTER than the
paper's `qkey` at the (Euler-γ, Glaisher-A) probe pair. To compare on
paper's footing we project each corpus signature down to its first probe
(`signature[0]`) and look up paper targets there. If a target appears at
smaller K under this relaxed equivalence than paper reports — that's a
genuine beat against paper's methodology.

Caveat: single-probe equivalence is loose (collisions are possible even
under Schanuel). A "BEATS!" hit needs symbolic verification before being
accepted as a valid result.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from experiments.beat_paper import PAPER_TABLE4, parse_search_k


def main():
    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/corpus_a2_k15.jsonl"
    print(f"Loading corpus {corpus_path} (projecting to single-probe (γ, A))...")
    by_p0 = {}  # first-probe-only signature → (rpn, k, full_sig)
    multi_collisions = 0
    n = 0
    with open(corpus_path) as f:
        for line in f:
            rec = json.loads(line)
            full_sig = tuple(tuple(p) for p in rec["signature"])
            p0 = full_sig[0]
            existing = by_p0.get(p0)
            if existing is None:
                by_p0[p0] = (rec["rpn"], rec["k"], full_sig)
            else:
                # collision: pick the smallest K representative for this single-probe class
                if rec["k"] < existing[1]:
                    by_p0[p0] = (rec["rpn"], rec["k"], full_sig)
                multi_collisions += 1
            n += 1
    print(f"  {n} records → {len(by_p0)} distinct single-probe equivalence classes")
    print(f"  ({multi_collisions} multi-probe-distinct trees collapsed under single-probe)")
    print()

    probes = default_probes(2)
    print(f"{'name':<10} {'formula':<14} {'paper.cK':>9} {'paper.sK':>10} "
          f"{'corpus.K':>9} {'verdict':<14} rpn")
    print("-" * 110)
    n_beats = n_match = n_loss = n_missing = 0
    for name, formula, comp_k, search_k in PAPER_TABLE4:
        try:
            tree = compile_formula(formula)
            sig = signature(tree, probes)
        except Exception as e:
            print(f"{name:<10} {formula:<14} compile_err: {e}")
            continue
        if sig is None:
            print(f"{name:<10} {formula:<14} sig=None")
            continue
        p0 = sig[0]
        rec = by_p0.get(p0)
        sk_int, is_timeout = parse_search_k(search_k)

        if rec is None:
            verdict = "not-in-K≤15"
            n_missing += 1
            print(f"{name:<10} {formula:<14} {comp_k:>9} {str(search_k):>10} {'—':>9} {verdict:<14}")
            continue
        rpn, k, full_sig = rec

        # Check if this is the SAME tree class (multi-probe match) or only single-probe coincidence
        is_full_match = (full_sig == sig)
        coinc_marker = "" if is_full_match else "[1-probe-only]"

        verdict = ""
        if is_timeout:
            if k <= sk_int:
                verdict = "DISAGREES?"
            else:
                verdict = f"NEW@K{k}"
                n_beats += 1
        else:
            if k < sk_int:
                verdict = f"BEATS! (-{sk_int-k})"
                n_beats += 1
            elif k == sk_int:
                verdict = "matches"
                n_match += 1
            else:
                verdict = "loses"
                n_loss += 1
        print(f"{name:<10} {formula:<14} {comp_k:>9} {str(search_k):>10} {k:>9} "
              f"{verdict:<14} {coinc_marker} {rpn[:50]}")

    print()
    print(f"Tally: {n_beats} beats/new, {n_match} matches, {n_loss} losses, "
          f"{n_missing} not-in-K≤15")
    return 0


if __name__ == "__main__":
    sys.exit(main())
