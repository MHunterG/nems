"""Stretch eval: v5_sup on K=15 paper targets with 300s timeout + larger beam.

Tests whether supervised K=15 policy *would* find -1, -x, 1/x given more
compute. Compares against v2 and v3 as anchors.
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
    ("v2",     os.environ.get("V2_CKPT",     "/tmp/transformer_v2.pt")),
    ("v3",     os.environ.get("V3_CKPT",     "/tmp/transformer_v3.pt")),
    ("v5_sup", os.environ.get("V5_SUP_CKPT", "/tmp/transformer_v5_sup.pt")),
]

# K=15 paper-timeout targets only
TARGETS = [
    ("-1",   "-1",       15),
    ("-x",   "Minus[x]", 15),
    ("1/x",  "Inv[x]",   15),
]


@dataclass
class RunRes:
    found: bool
    K: int
    rpn: Optional[str]
    nodes: int
    elapsed: float


def run(target_tree, target_sig, ckpt, max_size, timeout):
    policy = TransformerPolicy.from_checkpoint(ckpt, target_sig, vocab=VOCAB)
    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout,
        beam_width=50_000, trim_factor=10,
    )
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunRes(r.found, K, r.rpn, r.nodes_expanded, time.perf_counter() - t0)


def main():
    TIMEOUT = 300.0
    for tag, ck in CKPTS:
        print(f"# {tag} = {ck}")
    print(f"# timeout = {TIMEOUT}s, beam=50000")
    hdr = (f"{'target':<8} | "
           f"{'v2':<26} | {'v3':<26} | {'v5_sup':<26}")
    print(hdr)
    print("-" * len(hdr))

    for name, formula, paper_k in TARGETS:
        target_tree = compile_formula(formula)
        target_sig = signature(target_tree, default_probes(2))
        if target_sig is None:
            print(f"{name:<8} sig=None — skip"); continue
        max_size = paper_k + 4

        cells = []
        for _, ck in CKPTS:
            r = run(target_tree, target_sig, ck, max_size, TIMEOUT)
            tag = "✓" if r.found else "✗"
            cells.append(f"{tag} K={r.K:>2} N={r.nodes:>6} t={r.elapsed:>5.1f}s")

        print(f"{name:<8} | " + " | ".join(f"{c:<26}" for c in cells), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
