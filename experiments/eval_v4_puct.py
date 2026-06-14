"""Compare v2 (policy-only) vs v4 (policy+value with PUCT-style priority).

For each target:
  * v2 baseline: existing `search_symbolic` with TransformerPolicy.
  * v4 PUCT: mini search loop that adjusts priority by value-head bonus —
            promising states (high V) pop earlier than length-norm alone says.

Cost: $0, ~5-15 min wall.
"""
from __future__ import annotations

import heapq
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN, to_rpn_str
from eml.tree import Const, Eml, Node, Var, depth as node_depth, size as node_size
from policy.transformer import TransformerPolicy
from policy.transformer_v4 import TransformerPolicyValue
from search.search import SearchConfig, SearchState, search_symbolic

VOCAB = ["1", "x", "y", EML_TOKEN]
V2_CKPT = "/tmp/transformer_v2.pt"
V4_CKPT = "/tmp/transformer_v4.pt"


@dataclass
class RunResult:
    found: bool
    K: int
    rpn: str | None
    nodes: int
    elapsed: float
    n_policy_calls: int
    n_value_calls: int


def search_v4_puct(target_tree, policy_value, max_size, timeout_sec, alpha=2.0):
    """Mini PUCT-style search using policy + value."""
    probes = default_probes(2)
    target_sig = signature(target_tree, probes)
    if target_sig is None:
        return RunResult(False, 0, None, 0, 0.0, 0, 0)

    heap = []
    seen_partial = set()
    seen_complete = set()
    counter = itertools.count()
    sig_cache = {}

    def get_sig(n):
        if n not in sig_cache:
            sig_cache[n] = signature(n, probes)
        return sig_cache[n]

    initial = SearchState.empty()
    seen_partial.add(())
    heapq.heappush(heap, (0.0, next(counter), initial, ()))

    start = time.perf_counter()
    nodes = 0

    while heap and time.perf_counter() - start < timeout_sec:
        _, _, state, sig_tuple = heapq.heappop(heap)
        nodes += 1
        if state.is_complete:
            sig = sig_tuple[0]
            if sig is not None and sig not in seen_complete:
                seen_complete.add(sig)
                if sig == target_sig:
                    return RunResult(
                        True, node_size(state.root()), to_rpn_str(state.root()),
                        nodes, time.perf_counter() - start,
                        policy_value.calls, policy_value.value_calls,
                    )
        if state.size >= max_size:
            continue

        probs = policy_value.next_token_probs(state)
        for tok, p in probs.items():
            if p <= 0.0:
                continue
            log_p = math.log(p)
            if tok == EML_TOKEN:
                if state.stack_height < 2:
                    continue
                new_state = state.apply_eml(log_p)
                if new_state.deepest > 12:
                    continue
                new_subtree = new_state.stack[-1]
                new_sig = get_sig(new_subtree)
                new_sig_tuple = sig_tuple[:-2] + (new_sig,)
            else:
                leaf = Var(tok) if tok in {"x", "y", "z"} else Const(tok)
                new_state = state.push_terminal(leaf, log_p)
                term_sig = get_sig(leaf)
                new_sig_tuple = sig_tuple + (term_sig,)
            if new_state.size > max_size:
                continue
            if new_sig_tuple in seen_partial:
                continue
            seen_partial.add(new_sig_tuple)

            # PUCT priority: base length-normed log-prob + value bonus
            length = max(new_state.size, 1)
            base_prio = -new_state.log_prob / (length ** 0.7)
            v = policy_value.state_value(new_state)
            priority = base_prio - alpha * v
            heapq.heappush(heap, (priority, next(counter), new_state, new_sig_tuple))

        if len(heap) > 100_000:
            heap = heapq.nsmallest(20_000, heap)
            heapq.heapify(heap)

    return RunResult(False, 0, None, nodes, time.perf_counter() - start,
                     policy_value.calls, policy_value.value_calls)


def run_v2(target_tree, target_sig, max_size, timeout_sec):
    """v2 baseline using existing search."""
    policy = TransformerPolicy.from_checkpoint(V2_CKPT, target_sig, vocab=VOCAB)
    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout_sec,
        beam_width=20_000, trim_factor=5,
    )
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunResult(r.found, K, r.rpn, r.nodes_expanded,
                     time.perf_counter() - t0, policy.calls, 0)


TARGETS = [
    ("e",         "E",            3),
    ("exp(x)",    "Exp[x]",       3),
    ("ln(x)",     "Log[x]",       7),
    ("0",         "0",            7),
    ("Sub(x,y)",  "Subtract[x,y]", 11),
    ("x-1",       "x - 1",        11),
]


def main():
    print(f"# v2 ckpt={V2_CKPT}  v4 ckpt={V4_CKPT}")
    print(f"{'target':<10} {'paper.K':>8} | "
          f"{'v2.found':<9} {'v2.K':>5} {'v2.N':>7} {'v2.t':>7} {'v2.calls':>8} | "
          f"{'v4.found':<9} {'v4.K':>5} {'v4.N':>7} {'v4.t':>7} {'p+v calls':>11}")
    print("-" * 130)

    for name, formula, paper_k in TARGETS:
        target_tree = compile_formula(formula)
        target_sig = signature(target_tree, default_probes(2))
        if target_sig is None:
            print(f"{name:<10} sig=None — skip")
            continue

        # Pick budget
        max_sz = max(paper_k + 4, 13)
        timeout = 60.0 if paper_k <= 11 else 120.0

        r2 = run_v2(target_tree, target_sig, max_sz, timeout)
        pv = TransformerPolicyValue.from_checkpoint(V4_CKPT, target_sig, vocab=VOCAB)
        r4 = search_v4_puct(target_tree, pv, max_sz, timeout, alpha=2.0)

        print(
            f"{name:<10} {paper_k:>8} | "
            f"{str(r2.found):<9} {r2.K:>5} {r2.nodes:>7} {r2.elapsed:>6.2f}s {r2.n_policy_calls:>8} | "
            f"{str(r4.found):<9} {r4.K:>5} {r4.nodes:>7} {r4.elapsed:>6.2f}s "
            f"{r4.n_policy_calls}+{r4.n_value_calls:>5}"
        , flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
