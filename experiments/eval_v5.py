"""Evaluate v5 (post-AlphaZero training) against v2 baseline.

Three modes per target:
  v2-policy-only: TransformerPolicy on v2 ckpt + standard best-first search
  v5-policy-only: TransformerPolicyValue on v5 ckpt, policy head only
  v5-mcts:        v5 with full MCTS at inference (n_sims per move)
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
from eml.rpn import EML_TOKEN, to_rpn, to_rpn_str
from eml.tree import Const, Eml, Node, Var, size as node_size

from experiments.mcts import NetworkQueryCache, play_episode
from experiments.transformer_v1 import (
    BOS_ID, PAD_ID, TOKEN_IDS, VOCAB_SIZE, encode_signature, pick_device,
)
from experiments.transformer_v4 import PolicyValueDecoder
from policy.transformer import TransformerPolicy
from policy.transformer_v4 import TransformerPolicyValue
from search import SearchConfig, search_symbolic

VOCAB = ["1", "x", "y", EML_TOKEN]
V2_CKPT = "/tmp/transformer_v2.pt"
V5_CKPT = "/tmp/transformer_v5.pt"


@dataclass
class RunRes:
    found: bool
    K: int
    rpn: Optional[str]
    nodes: int
    elapsed: float


TARGETS = [
    ("e",         "E",            3),
    ("exp(x)",    "Exp[x]",       3),
    ("ln(x)",     "Log[x]",       7),
    ("0",         "0",            7),
    ("Sub(x,y)",  "Subtract[x,y]", 11),
    ("x-1",       "x - 1",        11),
    ("-1",        "-1",           15),
    ("-x",        "Minus[x]",     15),
    ("1/x",       "Inv[x]",       15),
]


def run_via_search(target_tree, target_sig, ckpt, vocab_class, max_size, timeout, **kw):
    if vocab_class == "TransformerPolicy":
        policy = TransformerPolicy.from_checkpoint(ckpt, target_sig, vocab=VOCAB)
    else:
        policy = TransformerPolicyValue.from_checkpoint(ckpt, target_sig, vocab=VOCAB)
    cfg = SearchConfig(
        max_depth=12, max_size=max_size, timeout_sec=timeout,
        beam_width=20_000, trim_factor=5,
    )
    t0 = time.perf_counter()
    r = search_symbolic(target_tree, policy, arity=2, config=cfg)
    K = node_size(r.tree) if r.tree is not None else 0
    return RunRes(r.found, K, r.rpn, r.nodes_expanded, time.perf_counter() - t0)


def run_v5_mcts(target_tree, target_sig, max_size, timeout_sec, n_sims=30):
    """Play one MCTS-driven episode with v5 model. Time-bounded."""
    device = pick_device("auto")
    ckpt = torch.load(V5_CKPT, map_location=device, weights_only=False)
    max_seq_len = ckpt["max_seq_len"]
    cfg = ckpt["config"]
    model = PolicyValueDecoder(
        vocab_size=VOCAB_SIZE, d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], max_len=max_seq_len + 1,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    sig_vec = encode_signature([list(p) for p in target_sig]).unsqueeze(0).to(device)

    def query(state):
        ids = [BOS_ID]
        for sub in state.stack:
            for tok in to_rpn(sub):
                ids.append(TOKEN_IDS.get(tok, PAD_ID))
        toks = torch.tensor([ids], device=device, dtype=torch.long)
        with torch.no_grad():
            policy_logits, value_logit = model(sig_vec, toks)
            probs = torch.softmax(policy_logits[0, -1, :], dim=-1).cpu().tolist()
            v = float(torch.sigmoid(value_logit).item())
        out = {}
        total = 0.0
        for tok in VOCAB:
            tid = TOKEN_IDS.get(tok)
            p = probs[tid] if tid is not None else 0.0
            out[tok] = max(p, 0.0)
            total += out[tok]
        if total > 0:
            out = {k: v / total for k, v in out.items()}
        return out, v

    cache = NetworkQueryCache(query)
    rng = random.Random(0)
    t0 = time.perf_counter()
    rs = play_episode(
        target_tree, target_sig, cache,
        max_size=max_size, n_sims_per_move=n_sims, c_puct=1.5,
        temperature=0.0,  # argmax at eval
        rng=rng,
    )
    elapsed = time.perf_counter() - t0
    K = node_size(rs.final_tree) if rs.final_tree is not None else 0
    rpn = to_rpn_str(rs.final_tree) if rs.final_tree is not None else None
    return RunRes(rs.found, K, rpn, cache.misses, elapsed)


def main():
    print(f"# v2={V2_CKPT}  v5={V5_CKPT}")
    hdr = (
        f"{'target':<10} {'paper.K':>8} | "
        f"{'v2 policy':<25} | "
        f"{'v5 policy':<25} | "
        f"{'v5 mcts':<25}"
    )
    print(hdr)
    print("-" * len(hdr))

    for name, formula, paper_k in TARGETS:
        target_tree = compile_formula(formula)
        target_sig = signature(target_tree, default_probes(2))
        if target_sig is None:
            print(f"{name:<10} sig=None — skip"); continue
        max_size = paper_k + 4
        timeout = 30.0 if paper_k <= 11 else 60.0

        r2 = run_via_search(target_tree, target_sig, V2_CKPT,
                            "TransformerPolicy", max_size, timeout)
        r5p = run_via_search(target_tree, target_sig, V5_CKPT,
                             "TransformerPolicyValue", max_size, timeout)
        r5m = run_v5_mcts(target_tree, target_sig, max_size, timeout)

        def fmt(r: RunRes) -> str:
            tag = "✓" if r.found else "✗"
            return f"{tag} K={r.K:>2} N={r.nodes:>5} t={r.elapsed:>5.1f}s"

        print(
            f"{name:<10} {paper_k:>8} | "
            f"{fmt(r2):<25} | "
            f"{fmt(r5p):<25} | "
            f"{fmt(r5m):<25}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
