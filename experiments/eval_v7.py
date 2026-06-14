"""Eval v7 (IO-conditioned) vs v6 (signature-conditioned).

Same target set as eval_v6.py: K=3..17 paper-known + paper-timeout.
Tests whether IO conditioning provides better generalization to paper-timeout
targets where v6 had only 4-probe signature to work with.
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
from policy.transformer_v7 import TransformerIOPolicy
from search import SearchConfig, search_symbolic

VOCAB = ["1", "x", "y", EML_TOKEN]
V6_CKPT = os.environ.get("V6_CKPT", "/tmp/transformer_v6.pt")
V7_CKPT = os.environ.get("V7_CKPT", "/tmp/transformer_v7.pt")


TARGETS = [
    ("e",          "E",             3,   8),
    ("exp(x)",     "Exp[x]",        3,   8),
    ("ln(x)",      "Log[x]",        7,  12),
    ("0",          "0",             7,  12),
    ("Sub(x,y)",   "Subtract[x,y]", 11, 15),
    ("x-1",        "x - 1",         11, 15),
    ("-1",         "-1",            15, 19),
    ("-x",         "Minus[x]",      15, 19),
    ("1/x",        "Inv[x]",        15, 19),
    ("xy",         "Times[x,y]",    17, 21),
    ("x/y",        "Divide[x,y]",   17, 21),
    ("x^2",        "x*x",           17, 21),
    ("Hypot",      "Sqrt[x*x + y*y]", "timeout", 25),
    ("Avg",        "(x + y)/2",     "timeout", 25),
    ("sqrt(2)",    "Sqrt[2]",       "timeout", 25),
    ("Sin(x)",     "Sin[x]",        "timeout", 25),
    ("Cos(x)",     "Cos[x]",        "timeout", 25),
    ("Tan(x)",     "Tan[x]",        "timeout", 25),
    ("ArcTan(x)",  "ArcTan[x]",     "timeout", 25),
    ("ArcCos(x)",  "ArcCos[x]",     "timeout", 25),
    ("Plus",       "Plus[x,y]",     19, 23),
]


@dataclass
class RunRes:
    found: bool
    K: int
    rpn: Optional[str]
    nodes: int
    elapsed: float


def run_v6(target_tree, target_sig, ckpt, max_size, timeout, beam=20_000):
    policy = TransformerPolicy.from_checkpoint(ckpt, target_sig, vocab=VOCAB)
    cfg = SearchConfig(max_depth=12, max_size=max_size, timeout_sec=timeout,
                       beam_width=beam, trim_factor=5)
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunRes(r.found, K, r.rpn, r.nodes_expanded, time.perf_counter() - t0)


def run_v7(target_tree, ckpt, max_size, timeout, beam=20_000):
    policy = TransformerIOPolicy.from_checkpoint(ckpt, target_tree, vocab=VOCAB)
    cfg = SearchConfig(max_depth=12, max_size=max_size, timeout_sec=timeout,
                       beam_width=beam, trim_factor=5)
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunRes(r.found, K, r.rpn, r.nodes_expanded, time.perf_counter() - t0)


def fmt(r: RunRes) -> str:
    tag = "✓" if r.found else "✗"
    return f"{tag} K={r.K:>2} N={r.nodes:>6} t={r.elapsed:>5.1f}s"


def main():
    print(f"# v6 = {V6_CKPT}")
    print(f"# v7 = {V7_CKPT}")
    print()
    print("--- Pass 1: 60s timeout, beam=20K ---")
    hdr = f"{'target':<10} {'paper.K':>7} | {'v6':<25} | {'v7':<25}"
    print(hdr); print("-" * len(hdr))

    stretch = []
    for name, formula, paper_k, max_size in TARGETS:
        try:
            tree = compile_formula(formula)
        except Exception as e:
            print(f"{name:<10} compile err: {e}"); continue
        sig = signature(tree, default_probes(2))
        if sig is None:
            print(f"{name:<10} {str(paper_k):>7} sig=None — skip"); continue
        timeout = 30.0 if (isinstance(paper_k, int) and paper_k <= 11) else 60.0
        r6 = run_v6(tree, sig, V6_CKPT, max_size, timeout)
        r7 = run_v7(tree, V7_CKPT, max_size, timeout)
        print(f"{name:<10} {str(paper_k):>7} | {fmt(r6):<25} | {fmt(r7):<25}",
              flush=True)
        if r7.found and isinstance(paper_k, str):
            print(f"# NEW! v7 found {name}: K={r7.K} rpn={r7.rpn}", flush=True)
        if (isinstance(paper_k, str) and paper_k == "timeout") or \
           (isinstance(paper_k, int) and paper_k >= 17):
            stretch.append((name, tree, sig, max_size, paper_k))

    print()
    print("--- Pass 2: K≥17 + timeout, 300s/beam=50K ---")
    hdr2 = f"{'target':<10} {'paper.K':>7} | {'v6':<27} | {'v7':<27}"
    print(hdr2); print("-" * len(hdr2))
    for name, tree, sig, max_size, paper_k in stretch:
        r6 = run_v6(tree, sig, V6_CKPT, max_size, 300.0, beam=50_000)
        r7 = run_v7(tree, V7_CKPT, max_size, 300.0, beam=50_000)
        print(f"{name:<10} {str(paper_k):>7} | {fmt(r6):<27} | {fmt(r7):<27}",
              flush=True)
        if r7.found:
            print(f"# pass2 NEW v7 {name}: K={r7.K} rpn={r7.rpn}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
