"""Augment K=15 corpus by duplicating rare-target trees N times.

The session-9 analysis showed the inf-aware K=15 corpus has exactly ONE
example each for the signatures of -x, 1/x, and -1. Under any sampler
(K-stratified or sig-stratified), the model sees each of these ~1-8 times
total across 8 epochs — far too few to learn a 15-token sequence.

This script writes a new corpus that interleaves the original 2.85M
records with N copies of each target trajectory we want to learn. With
N=10000, each rare target gets ~10K × 8 = 80K exposures vs ~8 baseline.

Usage:
    python experiments/make_augmented_corpus.py \\
        --src /tmp/corpus_a2_k15_inf.jsonl \\
        --dst /tmp/corpus_a2_k15_inf_aug10k.jsonl \\
        --n-copies 10000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula

# Targets to upsample. Defaults to K=15 + K=17 paper-known representations
# that appear as canonical-dedup singletons in our inf-aware corpus. With
# 10K copies each under uniform per-example sampling, the model sees them
# ~80K times across 8 epochs instead of ~1-8.
RARE_TARGETS = [
    # K=15
    ("-x",     "Minus[x]"),
    ("1/x",    "Inv[x]"),
    ("-1",     "-1"),
    # K=17 (paper-Table-4 verified in session-11 K=17 enumeration)
    ("xy",     "Times[x,y]"),
    ("x/y",    "Divide[x,y]"),
    ("x^2",    "x*x"),
    # K=11 (already paper-match in v5_aug but cheap to reinforce)
    ("x-y",    "Subtract[x,y]"),
    ("x-1",    "x - 1"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--n-copies", type=int, default=10000)
    args = p.parse_args()

    # Compute target sigs (must match how corpus was built).
    target_sigs = {}
    for name, formula in RARE_TARGETS:
        tree = compile_formula(formula)
        sig = signature(tree, default_probes(2))
        if sig is None:
            print(f"# WARN: {name} sig=None — skipping"); continue
        target_sigs[name] = tuple(tuple(p) for p in sig)
        print(f"# target {name:<5} sig={target_sigs[name]}")

    # Find matching records in source corpus
    found_records = {n: None for n in target_sigs}
    with open(args.src) as f:
        for line in f:
            rec = json.loads(line)
            rec_sig = tuple(tuple(p) for p in rec["signature"])
            for name, ts in target_sigs.items():
                if rec_sig == ts and found_records[name] is None:
                    found_records[name] = rec
                    print(f"# found {name}: K={rec['k']}, rpn={rec['rpn']}")

    missing = [n for n, r in found_records.items() if r is None]
    if missing:
        print(f"# WARN: {missing} not found in corpus")

    n_copies = args.n_copies
    print(f"# writing augmented corpus with {n_copies} copies of each found target")

    n_written = 0
    with open(args.src) as fin, open(args.dst, "w") as fout:
        for line in fin:
            fout.write(line)
            n_written += 1
        # Append copies
        for name, rec in found_records.items():
            if rec is None:
                continue
            line = json.dumps(rec) + "\n"
            for _ in range(n_copies):
                fout.write(line)
                n_written += 1

    print(f"# total records written: {n_written}")
    print(f"# = {n_written - n_copies * len([r for r in found_records.values() if r])} original "
          f"+ {n_copies * len([r for r in found_records.values() if r])} duplicates")


if __name__ == "__main__":
    sys.exit(main())
