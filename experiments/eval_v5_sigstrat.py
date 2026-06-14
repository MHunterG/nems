"""Eval v5_sigstrat (sig-stratified retrain) vs v5_sup baseline on K=15 targets.

Critical test: did upweighting rare target signatures during training enable
the model to find -x and 1/x at K=15 via the inf-aware ZERO trick that's
present in the corpus but vanishingly rare under K-only stratification?

Usage:
    V5_SUP_CKPT=/tmp/transformer_v5_sup.pt \
    V5_SIGSTRAT_CKPT=/tmp/transformer_v5_sigstrat.pt \
    python experiments/eval_v5_sigstrat.py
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
V5_SUP_CKPT = os.environ.get("V5_SUP_CKPT", "/tmp/transformer_v5_sup.pt")
V5_SIGSTRAT_CKPT = os.environ.get("V5_SIGSTRAT_CKPT", "/tmp/transformer_v5_sigstrat.pt")


@dataclass
class RunRes:
    found: bool
    K: int
    rpn: Optional[str]
    nodes: int
    elapsed: float


# Full session-8 benchmark + K=15 targets where we hope sig-stratified helps.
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


def main():
    print(f"# v5_sup     = {V5_SUP_CKPT}")
    print(f"# v5_sigstrat= {V5_SIGSTRAT_CKPT}")

    # Two-pass eval: standard 60s + extended 300s/beam=50K on K=15 only.
    print()
    print("--- Pass 1: 60s timeout, beam=20K ---")
    hdr = (f"{'target':<10} {'paper.K':>8} | "
           f"{'v5_sup':<26} | {'v5_sigstrat':<26}")
    print(hdr); print("-" * len(hdr))

    k15_targets = []  # save for pass 2
    wins_sigstrat = wins_sup = 0
    for name, formula, paper_k in TARGETS:
        target_tree = compile_formula(formula)
        target_sig = signature(target_tree, default_probes(2))
        if target_sig is None:
            print(f"{name:<10} sig=None — skip"); continue
        max_size = paper_k + 4
        timeout = 30.0 if paper_k <= 11 else 60.0

        r_sup = run(target_tree, target_sig, V5_SUP_CKPT, max_size, timeout)
        r_sig = run(target_tree, target_sig, V5_SIGSTRAT_CKPT, max_size, timeout)

        def fmt(r: RunRes) -> str:
            tag = "✓" if r.found else "✗"
            return f"{tag} K={r.K:>2} N={r.nodes:>6} t={r.elapsed:>5.1f}s"

        if r_sig.found and not r_sup.found: wins_sigstrat += 1
        elif r_sup.found and not r_sig.found: wins_sup += 1

        print(f"{name:<10} {paper_k:>8} | {fmt(r_sup):<26} | {fmt(r_sig):<26}",
              flush=True)
        if paper_k == 15:
            k15_targets.append((name, target_tree, target_sig, max_size))

    print(f"\n# pass-1 summary: v5_sigstrat wins={wins_sigstrat}, v5_sup wins={wins_sup}")

    # Pass 2: K=15 with extended budget
    print()
    print("--- Pass 2: K=15 targets, 300s timeout, beam=50K ---")
    hdr2 = (f"{'target':<10} | {'v5_sup':<28} | {'v5_sigstrat':<28}")
    print(hdr2); print("-" * len(hdr2))
    for name, tree, sig, max_size in k15_targets:
        r_sup = run(tree, sig, V5_SUP_CKPT, max_size, 300.0, beam=50_000)
        r_sig = run(tree, sig, V5_SIGSTRAT_CKPT, max_size, 300.0, beam=50_000)
        def fmt(r):
            tag = "✓" if r.found else "✗"
            return f"{tag} K={r.K:>2} N={r.nodes:>7} t={r.elapsed:>5.1f}s"
        print(f"{name:<10} | {fmt(r_sup):<28} | {fmt(r_sig):<28}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
