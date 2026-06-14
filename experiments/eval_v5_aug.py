"""Eval v5_aug (augmented-corpus retrain) — critical test of imbalance fix.

v5_aug was trained on corpus_a2_k15_inf_aug10k.jsonl which has 10000 copies
each of the K=15 inf-aware trees for -x, 1/x, -1. If the session-9
hypothesis "K=15 negation/inversion fails only due to data imbalance" is
correct, v5_aug should find these targets where v5_sup and v5_sigstrat
both failed.

Compares: v5_sup (K-stratified, no aug), v5_sigstrat (uniform, no aug),
v5_aug (uniform, +10K dupes).
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN
from eml.tree import size as node_size
from policy.transformer import TransformerPolicy
from search import SearchConfig, search_symbolic

VOCAB = ["1", "x", "y", EML_TOKEN]
CKPTS = [
    ("v5_sup",      os.environ.get("V5_SUP_CKPT",     "/tmp/transformer_v5_sup.pt")),
    ("v5_sigstrat", os.environ.get("V5_SIGSTRAT_CKPT","/tmp/transformer_v5_sigstrat.pt")),
    ("v5_aug",      os.environ.get("V5_AUG_CKPT",     "/tmp/transformer_v5_aug.pt")),
]

TARGETS = [
    ("e",         "E",             3),
    ("exp(x)",    "Exp[x]",        3),
    ("ln(x)",     "Log[x]",        7),
    ("0",         "0",             7),
    ("Sub(x,y)",  "Subtract[x,y]", 11),
    ("x-1",       "x - 1",         11),
    ("-1",        "-1",            15),
    ("-x",        "Minus[x]",      15),
    ("1/x",       "Inv[x]",        15),
]


@dataclass
class RunRes:
    found: bool
    K: int
    rpn: Optional[str]
    nodes: int
    elapsed: float


def run(target_tree, target_sig, ckpt, max_size, timeout, beam=20_000):
    policy = TransformerPolicy.from_checkpoint(ckpt, target_sig, vocab=VOCAB)
    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout,
        beam_width=beam, trim_factor=5,
    )
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunRes(r.found, K, r.rpn, r.nodes_expanded, time.perf_counter() - t0)


def fmt(r: RunRes) -> str:
    tag = "✓" if r.found else "✗"
    return f"{tag} K={r.K:>2} N={r.nodes:>6} t={r.elapsed:>5.1f}s"


def main():
    for tag, ck in CKPTS:
        print(f"# {tag:<12} = {ck}")
    print()
    print("--- Pass 1: 60s/30s timeout, beam=20K ---")
    hdr = (f"{'target':<10} {'K':>3} | " +
           " | ".join(f"{t:<24}" for t, _ in CKPTS))
    print(hdr); print("-" * len(hdr))

    k15_targets = []
    for name, formula, paper_k in TARGETS:
        tree = compile_formula(formula)
        sig = signature(tree, default_probes(2))
        if sig is None: print(f"{name:<10} sig=None"); continue
        max_size = paper_k + 4
        timeout = 30.0 if paper_k <= 11 else 60.0
        cells = []
        for _, ck in CKPTS:
            r = run(tree, sig, ck, max_size, timeout)
            cells.append(fmt(r))
        print(f"{name:<10} {paper_k:>3} | " + " | ".join(f"{c:<24}" for c in cells),
              flush=True)
        if paper_k == 15:
            k15_targets.append((name, tree, sig, max_size))

    print()
    print("--- Pass 2: K=15 targets, 300s/beam=50K (the actual question) ---")
    hdr2 = (f"{'target':<10} | " +
            " | ".join(f"{t:<26}" for t, _ in CKPTS))
    print(hdr2); print("-" * len(hdr2))
    for name, tree, sig, max_size in k15_targets:
        cells = []
        for _, ck in CKPTS:
            r = run(tree, sig, ck, max_size, 300.0, beam=50_000)
            cells.append(fmt(r))
            if r.found:
                print(f"# FOUND {name} via {ck}: RPN={r.rpn}", flush=True)
        print(f"{name:<10} | " + " | ".join(f"{c:<26}" for c in cells), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
