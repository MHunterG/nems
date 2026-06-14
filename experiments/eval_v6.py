"""Eval v6 (K=17 corpus + augmentation) against v5_aug baseline.

Three buckets of targets:
  A) Paper-known low-K (e, exp, ln, 0, Sub, x-1) — should match paper trivially
  B) Paper-known K=15 (-x, -1, 1/x) — v5_aug already solved; check v6 doesn't regress
  C) Paper-known K=17 (Times, Divide, Sqr) — first time we'd find via search
  D) Paper-timeout (Hypot, Avg, sqrt(2), Tan, Sin, Cos, ArcTan, ArcCos)
     — any non-fail = NEW result

Search budget: 60s standard, 300s stretch on D class.

Usage:
    V5_AUG_CKPT=/tmp/transformer_v5_aug.pt \\
    V6_CKPT=/tmp/transformer_v6.pt \\
    python experiments/eval_v6.py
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
V5_AUG_CKPT = os.environ.get("V5_AUG_CKPT", "/tmp/transformer_v5_aug.pt")
V6_CKPT = os.environ.get("V6_CKPT", "/tmp/transformer_v6.pt")

CKPTS = [("v5_aug", V5_AUG_CKPT), ("v6", V6_CKPT)]

TARGETS = [
    # name, mathematica-formula, paper.K, max_size_search
    # A — easy paper-known
    ("e",          "E",             3,   8),
    ("exp(x)",     "Exp[x]",        3,   8),
    ("ln(x)",      "Log[x]",        7,  12),
    ("0",          "0",             7,  12),
    ("Sub(x,y)",   "Subtract[x,y]", 11, 15),
    ("x-1",        "x - 1",         11, 15),
    # B — paper K=15
    ("-1",         "-1",            15, 19),
    ("-x",         "Minus[x]",      15, 19),
    ("1/x",        "Inv[x]",        15, 19),
    # C — paper K=17 (verified in our enum)
    ("xy",         "Times[x,y]",    17, 21),
    ("x/y",        "Divide[x,y]",   17, 21),
    ("x^2",        "x*x",           17, 21),
    # D — paper timeout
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
        print(f"# {tag:<8} = {ck}")
    print()
    print("--- Pass 1: 60s timeout, beam=20K ---")
    hdr = (f"{'target':<10} {'paper.K':>7} | " +
           " | ".join(f"{t:<25}" for t, _ in CKPTS))
    print(hdr); print("-" * len(hdr))

    stretch_targets = []
    for name, formula, paper_k, max_size in TARGETS:
        try:
            tree = compile_formula(formula)
        except Exception as e:
            print(f"{name:<10} compile error: {e}"); continue
        sig = signature(tree, default_probes(2))
        if sig is None:
            print(f"{name:<10} {str(paper_k):>7} sig=None — skip"); continue
        timeout = 30.0 if (isinstance(paper_k, int) and paper_k <= 11) else 60.0
        cells = []
        for _, ck in CKPTS:
            r = run(tree, sig, ck, max_size, timeout)
            cells.append(fmt(r))
            if r.found and r.rpn:
                # Annotate K=15+ findings
                if r.K >= 15 and isinstance(paper_k, str):
                    print(f"# NEW! {name}: ckpt={ck} K={r.K} rpn={r.rpn}", flush=True)
        print(f"{name:<10} {str(paper_k):>7} | "
              + " | ".join(f"{c:<25}" for c in cells), flush=True)
        if (isinstance(paper_k, str) and paper_k == "timeout") or \
           (isinstance(paper_k, int) and paper_k >= 17):
            stretch_targets.append((name, tree, sig, max_size, paper_k))

    print()
    print("--- Pass 2: K≥17 + paper-timeout targets, 300s/beam=50K ---")
    hdr2 = (f"{'target':<10} {'paper.K':>7} | " +
            " | ".join(f"{t:<27}" for t, _ in CKPTS))
    print(hdr2); print("-" * len(hdr2))
    for name, tree, sig, max_size, paper_k in stretch_targets:
        cells = []
        for _, ck in CKPTS:
            r = run(tree, sig, ck, max_size, 300.0, beam=50_000)
            cells.append(fmt(r))
            if r.found and r.rpn:
                print(f"# pass2 FOUND {name}: ckpt={ck} K={r.K} rpn={r.rpn}", flush=True)
        print(f"{name:<10} {str(paper_k):>7} | "
              + " | ".join(f"{c:<27}" for c in cells), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
