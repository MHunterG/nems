"""Collect search trajectories for v4 (policy+value) training.

For each sampled corpus target:
  1. Run transformer-guided search until match found or budget exhausted.
  2. Record EVERY state visited (target_sig, prefix tokens, action taken).
  3. Label each transition with: did the search FIND the target on a path
     extending this prefix? (1.0 if yes, 0.0 if no).

This is the AlphaZero-flavored data signal: value = "from this state, did we
manage to reach the goal within budget".

Output: JSONL with {target_sig, prefix, next, found}.
"""
from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.rpn import EML_TOKEN, from_rpn_str, to_rpn
from eml.tree import Const, Eml, Node, Var, depth as node_depth, size as node_size
from policy.transformer import TransformerPolicy
from search.search import SearchState

VOCAB = ["1", "x", "y", EML_TOKEN]
TOKEN_IDS = {"1": 3, "x": 4, "y": 5, EML_TOKEN: 6}


def state_to_token_ids(state: SearchState) -> list[int]:
    """Concatenate RPN of all stack subtrees → token-id sequence."""
    out: list[int] = []
    for subtree in state.stack:
        for tok in to_rpn(subtree):
            out.append(TOKEN_IDS.get(tok, 0))
    return out


def collect_one_target(
    target_tree: Node, target_sig, policy: TransformerPolicy,
    *, max_size: int, max_calls: int,
) -> tuple[bool, list[dict]]:
    """Run a transformer-guided search; return (found, list_of_transitions)."""
    counter = itertools.count()
    heap: list[tuple[float, int, SearchState, list[dict]]] = []
    seen_sigs: set = set()

    initial = SearchState.empty()
    heapq.heappush(heap, (0.0, next(counter), initial, []))

    found_path: Optional[list[dict]] = None  # noqa: F821
    all_transitions: list[dict] = []

    while heap and len(all_transitions) < max_calls:
        _, _, state, path = heapq.heappop(heap)
        # Check completion
        if state.is_complete:
            sig = signature(state.root())
            if sig is not None and sig == target_sig:
                # FOUND. Mark this path as success.
                for t in path:
                    t["found"] = 1.0
                all_transitions.extend(path)
                return True, all_transitions

        if state.size >= max_size:
            # Path failed (no extension possible). Mark transitions as 0.
            for t in path:
                t.setdefault("found", 0.0)
            all_transitions.extend(path)
            continue

        # Query transformer policy
        probs = policy.next_token_probs(state)

        # Expand
        for tok, p in probs.items():
            if p <= 0.0:
                continue
            log_p = math.log(p)
            if tok == EML_TOKEN:
                if state.stack_height < 2:
                    continue
                new_state = state.apply_eml(log_p)
            else:
                leaf: Node = Var(tok) if tok in {"x", "y", "z"} else Const(tok)
                new_state = state.push_terminal(leaf, log_p)
            if new_state.size > max_size:
                continue
            if new_state.deepest > 12:
                continue

            # Record transition
            transition = {
                "target_sig": [list(qk) for qk in target_sig],
                "prefix": state_to_token_ids(state),
                "next": TOKEN_IDS.get(tok, 0),
                # "found" filled in later when we know outcome of this branch
            }
            new_path = path + [transition]

            length = max(new_state.size, 1)
            priority = -new_state.log_prob / (length ** 0.7)
            heapq.heappush(heap, (priority, next(counter), new_state, new_path))

        # Beam pruning
        if len(heap) > 50_000:
            heap = heapq.nsmallest(20_000, heap)
            heapq.heapify(heap)

    # Heap exhausted or call cap hit. Mark unfilled transitions as 0.
    for t in all_transitions:
        t.setdefault("found", 0.0)
    return False, all_transitions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="/tmp/corpus_a2_k15_inf.jsonl")
    p.add_argument("--ckpt", default="/tmp/transformer_v2.pt")
    p.add_argument("--out", default="/tmp/traj_v2.jsonl")
    p.add_argument("--n-targets", type=int, default=200)
    p.add_argument("--max-size", type=int, default=15)
    p.add_argument("--max-calls", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-target-k", type=int, default=11,
                   help="only sample corpus targets with K ≤ this")
    args = p.parse_args()

    random.seed(args.seed)

    # Sample corpus targets
    print(f"# loading corpus {args.corpus}", flush=True)
    candidates = []
    with open(args.corpus) as f:
        for line in f:
            rec = json.loads(line)
            if rec["k"] > args.max_target_k:
                continue
            candidates.append(rec)
    print(f"# {len(candidates)} candidate targets at K ≤ {args.max_target_k}")
    sample = random.sample(candidates, min(args.n_targets, len(candidates)))
    print(f"# sampled {len(sample)} targets")

    # Open output
    out_f = open(args.out, "w")
    n_traj = n_found = 0
    t0 = time.perf_counter()
    for i, rec in enumerate(sample):
        target_tree = from_rpn_str(rec["rpn"])
        target_sig = tuple(tuple(p) for p in rec["signature"])
        policy = TransformerPolicy.from_checkpoint(
            args.ckpt, target_sig, vocab=VOCAB, device="auto",
        )
        found, transitions = collect_one_target(
            target_tree, target_sig, policy,
            max_size=args.max_size, max_calls=args.max_calls,
        )
        for t in transitions:
            out_f.write(json.dumps(t) + "\n")
        n_traj += len(transitions)
        n_found += int(found)
        if (i + 1) % 10 == 0 or i == len(sample) - 1:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{i+1}/{len(sample)}]  found={n_found} traj={n_traj}  "
                f"elapsed={elapsed:.0f}s", flush=True,
            )
    out_f.close()
    print(f"# saved {n_traj} transitions → {args.out}")
    print(f"# found {n_found}/{len(sample)} targets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
