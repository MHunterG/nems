"""Targeted search for paper-timeout pure-EML targets.

For each target where paper Table 4 timed out (Hypot >27, Avg >27, sqrt(2) >47,
sqrt(x) >35, π >53, i >55), run transformer-guided best-first search at large
max_size with a wide timeout. If we find any pure-EML form at all — that's a
first-reported K bound, since paper has only the (much larger) compiler form.

Cost: $0 (pure local compute). Wall ~10 min per target.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN, to_rpn_str
from eml.tree import size as node_size
from policy.transformer import TransformerPolicy
from search import SearchConfig, search_symbolic


VOCAB = ["1", "x", "y", EML_TOKEN]
CKPT = os.environ.get("TRANSFORMER_CKPT", "/tmp/transformer_v2.pt")


# Paper-timeout targets, with paper bounds for context.
TARGETS = [
    # name, formula, paper_search_K (timeout level), arity, compiler_K
    ("Sqrt(2)",   "Sqrt[2]",    47,  0,   165),
    ("Hypot",     "Hypot[x,y]", 27,  2,   175),
    ("Avg",       "Avg[x,y]",   27,  2,   287),
    ("Sqrt(x)",   "Sqrt[x]",    35,  1,   139),
]


def hunt(target_name, formula, paper_timeout_k, arity, compiler_k, max_size, timeout_sec):
    target_tree = compile_formula(formula)
    target_sig = signature(target_tree, default_probes(2))
    if target_sig is None:
        print(f"  {target_name}: target signature is None — skip")
        return

    policy = TransformerPolicy.from_checkpoint(
        CKPT, target_sig, vocab=VOCAB, device="auto",
    )
    cfg = SearchConfig(
        max_depth=20,
        max_size=max_size,
        timeout_sec=timeout_sec,
        beam_width=20_000,
        trim_factor=5,
        expand_batch=1,
    )
    print(f"\n=== {target_name} (paper timeout >{paper_timeout_k}, compiler K={compiler_k}) ===")
    print(f"   max_size={max_size}, timeout={timeout_sec}s")
    t0 = time.perf_counter()
    result = search_symbolic(target_tree, policy, arity=arity, config=cfg)
    elapsed = time.perf_counter() - t0
    print(f"   elapsed={elapsed:.1f}s  found={result.found}  reason={result.reason}")
    print(f"   nodes_expanded={result.nodes_expanded}  complete_evaluated={result.complete_evaluated}")
    print(f"   tr_calls={policy.calls}  best_mse={result.best_mse:.4e}")
    if result.found and result.tree is not None:
        K = node_size(result.tree)
        print(f"   ★★★ FOUND ★★★ K={K}  RPN={result.rpn[:80]}")
        if K < compiler_k:
            print(f"   beats compiler bound (K={compiler_k}) by {compiler_k-K} tokens")
        if K > paper_timeout_k:
            print(f"   provides first known K-bound (paper timed out at {paper_timeout_k})")
    elif result.tree is not None:
        K = node_size(result.tree)
        print(f"   best partial: K={K} dist={result.best_mse:.4e} RPN={result.rpn[:80] if result.rpn else '?'}")


def main():
    if not os.path.exists(CKPT):
        print(f"ERR: checkpoint not found at {CKPT}", file=sys.stderr)
        return 1
    print(f"# transformer ckpt = {CKPT}", flush=True)
    for tg in TARGETS:
        name, formula, paper_k, arity, comp_k = tg
        # Cap max_size to paper_timeout + a small margin so the search space
        # is bounded. Heap must stay manageable for transformer-paced search.
        max_sz = min(paper_k + 4, 33)
        hunt(name, formula, paper_k, arity, comp_k, max_size=max_sz, timeout_sec=180.0)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
