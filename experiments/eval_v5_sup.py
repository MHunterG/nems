"""Evaluate v5_sup (supervised on K=15 inf-aware corpus) vs v2 baseline.

Both ckpts use the same TransformerPolicy (SigCondDecoder) wrapper — so this
is a clean A/B on the policy only, no value head, no MCTS.

Usage:
    V2_CKPT=/tmp/transformer_v2.pt \
    V5_SUP_CKPT=/tmp/transformer_v5_sup.pt \
    python experiments/eval_v5_sup.py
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
V2_CKPT = os.environ.get("V2_CKPT", "/tmp/transformer_v2.pt")
V5_SUP_CKPT = os.environ.get("V5_SUP_CKPT", "/tmp/transformer_v5_sup.pt")


@dataclass
class RunRes:
    found: bool
    K: int
    rpn: Optional[str]
    nodes: int
    elapsed: float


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


def run(target_tree, target_sig, ckpt, max_size, timeout):
    policy = TransformerPolicy.from_checkpoint(ckpt, target_sig, vocab=VOCAB)
    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout,
        beam_width=20_000, trim_factor=5,
    )
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunRes(r.found, K, r.rpn, r.nodes_expanded, time.perf_counter() - t0)


def main():
    print(f"# v2={V2_CKPT}")
    print(f"# v5_sup={V5_SUP_CKPT}")
    hdr = (f"{'target':<10} {'paper.K':>8} | "
           f"{'v2 policy':<28} | {'v5_sup policy':<28}")
    print(hdr)
    print("-" * len(hdr))

    wins_v5 = wins_v2 = ties = 0
    for name, formula, paper_k in TARGETS:
        target_tree = compile_formula(formula)
        target_sig = signature(target_tree, default_probes(2))
        if target_sig is None:
            print(f"{name:<10} sig=None — skip"); continue
        max_size = paper_k + 4
        timeout = 30.0 if paper_k <= 11 else 60.0

        r2 = run(target_tree, target_sig, V2_CKPT, max_size, timeout)
        r5 = run(target_tree, target_sig, V5_SUP_CKPT, max_size, timeout)

        def fmt(r: RunRes) -> str:
            tag = "✓" if r.found else "✗"
            return f"{tag} K={r.K:>2} N={r.nodes:>5} t={r.elapsed:>5.1f}s"

        if r5.found and not r2.found:
            wins_v5 += 1
        elif r2.found and not r5.found:
            wins_v2 += 1
        elif r5.found and r2.found:
            if r5.nodes < r2.nodes * 0.8: wins_v5 += 1
            elif r2.nodes < r5.nodes * 0.8: wins_v2 += 1
            else: ties += 1

        print(f"{name:<10} {paper_k:>8} | "
              f"{fmt(r2):<28} | {fmt(r5):<28}", flush=True)

    print(f"\n# summary: v5_sup wins={wins_v5}  v2 wins={wins_v2}  ties={ties}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
