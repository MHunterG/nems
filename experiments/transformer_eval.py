"""Compare uniform vs transformer policy on pure-EML benchmark targets.

Iterates over a curated target list, runs `search_symbolic` with each policy,
reports time / nodes / found tree. The transformer is loaded from
/tmp/transformer_v1.pt (produced by `experiments/transformer_v1.py`).
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN
from policy import UniformPolicy
from policy.transformer import TransformerPolicy
from search import SearchConfig, search_symbolic


VOCAB = ["1", "x", "y", EML_TOKEN]


# Targets and the K we'd hope the policy reaches. paper_K = paper Table 4 search-K.
TARGETS = [
    ("e",          "E",            3),
    ("exp(x)",     "Exp[x]",       3),
    ("ln(x)",      "Log[x]",       7),
    ("Sub(x,y)",   "Subtract[x,y]", 11),
    ("0",          "0",            7),
    ("Plus(x,y)",  "Plus[x,y]",    19),
    ("Times(x,y)", "Times[x,y]",   17),
    ("Sqr(x)",     "Sqr[x]",       17),
    ("Inv(x)",     "Inv[x]",       15),
    ("Neg(x)",     "Minus[x]",     15),
]


def run_one(target_name, formula, paper_k, max_size, timeout_sec, ckpt_path):
    target_tree = compile_formula(formula)
    target_sig = signature(target_tree, default_probes(2))

    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout_sec,
        beam_width=100_000, trim_factor=10,
    )

    # Uniform run
    uni = UniformPolicy(VOCAB)
    t0 = time.perf_counter()
    r_uni = search_symbolic(target_tree, uni, arity=2, config=cfg)
    t_uni = time.perf_counter() - t0

    # Transformer run
    pol = TransformerPolicy.from_checkpoint(ckpt_path, target_sig, vocab=VOCAB)
    t0 = time.perf_counter()
    r_tr = search_symbolic(target_tree, pol, arity=2, config=cfg)
    t_tr = time.perf_counter() - t0

    return {
        "name": target_name, "formula": formula, "paper_k": paper_k,
        "uniform": {
            "found": r_uni.found, "time": t_uni, "N": r_uni.nodes_expanded,
            "K": (r_uni.tree and __import__("eml.tree", fromlist=["size"]).size(r_uni.tree)) or None,
            "rpn": r_uni.rpn,
        },
        "transformer": {
            "found": r_tr.found, "time": t_tr, "N": r_tr.nodes_expanded,
            "K": (r_tr.tree and __import__("eml.tree", fromlist=["size"]).size(r_tr.tree)) or None,
            "rpn": r_tr.rpn,
            "tr_calls": pol.calls,
        },
    }


def main():
    ckpt = os.environ.get("TRANSFORMER_CKPT", "/tmp/transformer_v2.pt")
    if not os.path.exists(ckpt):
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 1

    print(f"# pure-EML benchmark, vocab={VOCAB}, ckpt={ckpt}")
    print(f"{'target':<11} {'paper.K':>8} | {'uni.found':<9} {'uni.K':>5} {'uni.N':>9} {'uni.t':>7}"
          f" | {'tr.found':<9} {'tr.K':>5} {'tr.N':>7} {'tr.t':>7} {'tr.calls':>9}")
    print("-" * 110)

    rows = []
    for name, formula, paper_k in TARGETS:
        # Choose max_size and timeout proportional to expected K
        if paper_k <= 7:
            max_size, timeout = 9, 5.0
        elif paper_k <= 11:
            max_size, timeout = 13, 30.0
        elif paper_k <= 15:
            max_size, timeout = 17, 60.0
        else:
            max_size, timeout = 19, 120.0
        try:
            r = run_one(name, formula, paper_k, max_size, timeout, ckpt)
        except Exception as e:
            print(f"{name:<11} ERROR: {e}")
            continue
        rows.append(r)
        u, t = r["uniform"], r["transformer"]
        print(
            f"{name:<11} {paper_k:>8} | "
            f"{str(u['found']):<9} {str(u['K']):>5} {u['N']:>9} {u['time']:>6.2f}s | "
            f"{str(t['found']):<9} {str(t['K']):>5} {t['N']:>7} {t['time']:>6.2f}s {t['tr_calls']:>9}"
        )

    print()
    n_uni = sum(1 for r in rows if r["uniform"]["found"])
    n_tr = sum(1 for r in rows if r["transformer"]["found"])
    print(f"Uniform:     {n_uni}/{len(rows)} found")
    print(f"Transformer: {n_tr}/{len(rows)} found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
