"""Plan A: MCTS at inference on v4 PolicyValueDecoder for K=15 paper-timeout
targets that policy-only search cannot reach.

For each of {-x, 1/x, -1}:
  1. Single greedy episode (temperature=0) at n_sims_per_move=200
  2. If that fails, 5 stochastic episodes (temperature=1) at n_sims=200
  3. If still fails, 1 deep episode at n_sims=600

Compares to a v5_sup policy-only baseline (best-first, 120s timeout) for
each target so we have a sanity-check that the K=15 wall is what we
documented in session 8.

Run locally; no GPU needed (uses MPS on macOS or CPU).
"""
from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN, to_rpn_str
from eml.tree import size as node_size

from experiments.mcts import NetworkQueryCache, play_episode
from experiments.transformer_v1 import (
    BOS_ID, PAD_ID, TOKEN_IDS, VOCAB_SIZE, encode_signature, pick_device,
)
from experiments.transformer_v4 import PolicyValueDecoder
from policy.transformer import TransformerPolicy
from search import SearchConfig, search_symbolic

VOCAB = ["1", "x", "y", EML_TOKEN]
V4_CKPT = os.environ.get("V4_CKPT", "/tmp/transformer_v4.pt")
V5_SUP_CKPT = os.environ.get("V5_SUP_CKPT", "/tmp/transformer_v5_sup.pt")

TARGETS = [
    ("-x",   "Minus[x]", 15),
    ("1/x",  "Inv[x]",   15),
    ("-1",   "-1",       15),
]


@dataclass
class EpisodeResult:
    found: bool
    K: int
    rpn: Optional[str]
    n_sims: int
    queries: int
    elapsed: float
    label: str


def make_v4_query_fn(target_sig, device):
    """Build a closure that returns (policy_dict, value) for a SearchState
    using v4 PolicyValueDecoder."""
    ckpt = torch.load(V4_CKPT, map_location=device, weights_only=False)
    max_seq_len = ckpt["max_seq_len"]
    cfg = ckpt["config"]
    model = PolicyValueDecoder(
        vocab_size=VOCAB_SIZE, d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 4), n_heads=cfg.get("n_heads", 4),
        max_len=max_seq_len + 1,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    sig_vec = encode_signature([list(p) for p in target_sig]).unsqueeze(0).to(device)
    max_len = model.max_len

    from eml.rpn import to_rpn as _to_rpn

    def query(state):
        ids = [BOS_ID]
        for sub in state.stack:
            for tok in _to_rpn(sub):
                ids.append(TOKEN_IDS.get(tok, PAD_ID))
        # Clip to model's positional embedding window
        if len(ids) > max_len:
            ids = [BOS_ID] + ids[-(max_len - 1):]
        toks = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.no_grad():
            policy_logits, value_logit = model(sig_vec, toks)
            probs = torch.softmax(policy_logits[0, -1, :], dim=-1).cpu().tolist()
            v = float(torch.sigmoid(value_logit).item())
        out = {}
        for tok in VOCAB:
            tid = TOKEN_IDS.get(tok)
            out[tok] = max(probs[tid] if tid is not None else 0.0, 0.0)
        total = sum(out.values())
        if total > 0:
            out = {k: vv / total for k, vv in out.items()}
        return out, v

    return query


def run_v4_mcts_episode(target_tree, target_sig, *, max_size, n_sims, temperature,
                        seed, device, label):
    cache = NetworkQueryCache(make_v4_query_fn(target_sig, device))
    rng = random.Random(seed)
    t0 = time.perf_counter()
    rs = play_episode(
        target_tree, target_sig, cache,
        max_size=max_size, max_depth=12,
        n_sims_per_move=n_sims, c_puct=1.5,
        temperature=temperature, rng=rng,
    )
    elapsed = time.perf_counter() - t0
    K = node_size(rs.final_tree) if rs.final_tree is not None else 0
    rpn = to_rpn_str(rs.final_tree) if rs.final_tree is not None else None
    return EpisodeResult(rs.found, K, rpn, n_sims, cache.misses, elapsed, label)


def run_v5_sup_baseline(target_tree, target_sig, max_size, timeout):
    policy = TransformerPolicy.from_checkpoint(V5_SUP_CKPT, target_sig, vocab=VOCAB)
    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout,
        beam_width=20_000, trim_factor=5,
    )
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    elapsed = time.perf_counter() - t0
    return EpisodeResult(r.found, K, r.rpn, 0, r.nodes_expanded, elapsed,
                         "v5_sup policy-only (baseline)")


def fmt(r: EpisodeResult) -> str:
    tag = "✓" if r.found else "✗"
    return (f"{tag} K={r.K:>2} q={r.queries:>5} t={r.elapsed:>6.1f}s"
            f"  rpn={r.rpn[:60] if r.rpn else '—'}")


def main():
    device = pick_device("auto")
    print(f"# device = {device}")
    print(f"# v4 ckpt = {V4_CKPT}")
    print(f"# v5_sup ckpt = {V5_SUP_CKPT}")

    for name, formula, paper_k in TARGETS:
        target_tree = compile_formula(formula)
        target_sig = signature(target_tree, default_probes(2))
        if target_sig is None:
            print(f"\n=== {name}: sig=None — skip"); continue
        max_size = paper_k + 4
        print(f"\n=== {name} (paper K={paper_k}, max_size={max_size}) ===")

        # Baseline: v5_sup policy-only
        r = run_v5_sup_baseline(target_tree, target_sig, max_size, 30.0)
        print(f"  baseline:  {fmt(r)}")

        # A1: v4 + MCTS greedy at n_sims=200
        r = run_v4_mcts_episode(
            target_tree, target_sig, max_size=max_size, n_sims=200,
            temperature=0.0, seed=0, device=device,
            label="v4+MCTS greedy n=200",
        )
        print(f"  greedy200: {fmt(r)}")
        if r.found:
            continue

        # A2: v4 + MCTS 5 stochastic episodes at n_sims=200
        any_found = False
        for s in range(5):
            r = run_v4_mcts_episode(
                target_tree, target_sig, max_size=max_size, n_sims=200,
                temperature=1.0, seed=42 + s, device=device,
                label=f"v4+MCTS stoch n=200 seed={42+s}",
            )
            print(f"  stoch{s}:    {fmt(r)}")
            if r.found:
                any_found = True
                break
        if any_found:
            continue

        # A3: v4 + MCTS deep (n_sims=600, greedy)
        r = run_v4_mcts_episode(
            target_tree, target_sig, max_size=max_size, n_sims=600,
            temperature=0.0, seed=0, device=device,
            label="v4+MCTS greedy n=600",
        )
        print(f"  deep600:   {fmt(r)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
