"""AlphaZero training loop for pure-EML synthesis.

One iteration:
  1. Self-play: pick N random corpus targets at varied K, run MCTS-driven
     synthesis. Record (state, target_sig, mcts_policy, outcome) per step.
  2. Train: update policy + value heads on collected data.

Iterates 3-5 rounds, alternating self-play and training. Each round's data
augments (or replaces) the previous training set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from eml.canonical import default_probes, signature
from eml.rpn import EML_TOKEN, from_rpn_str, to_rpn
from eml.tree import Const, Eml, Node, Var, size as node_size

from experiments.mcts import (
    MCTSNode, NetworkQueryCache, SelfPlayResult, VOCAB, apply_action, play_episode,
)
from experiments.transformer_v1 import (
    BOS_ID, PAD_ID, SIG_DIM, TOKEN_IDS, VOCAB_SIZE, encode_signature, pick_device,
)
from experiments.transformer_v4 import PolicyValueDecoder, init_from_v2

VAR_NAMES = {"x", "y", "z"}


# ----- Network wrapper that gives policy_dict + value scalar -----------

class PolicyValueQuery:
    """Bridges PolicyValueDecoder ↔ MCTS NetworkQueryCache.fn signature."""

    def __init__(self, model: PolicyValueDecoder, target_sig, device: torch.device) -> None:
        self.model = model
        self.device = device
        sig_list = [list(p) for p in target_sig]
        self.sig_vec = encode_signature(sig_list).unsqueeze(0).to(device)

    def __call__(self, state) -> tuple[dict[str, float], float]:
        ids = [BOS_ID]
        for sub in state.stack:
            for tok in to_rpn(sub):
                ids.append(TOKEN_IDS.get(tok, PAD_ID))
        toks = torch.tensor([ids], device=self.device, dtype=torch.long)
        with torch.no_grad():
            policy_logits, value_logit = self.model(self.sig_vec, toks)
            probs = torch.softmax(policy_logits[0, -1, :], dim=-1).cpu().tolist()
            v = float(torch.sigmoid(value_logit).item())
        # Project to vocab tokens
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


# ----- Self-play data collection -----------------------------------------

@dataclass
class TrainingExample:
    target_sig: list  # qkey list-of-pairs
    prefix_token_ids: list[int]
    action_dist: dict[str, float]   # MCTS-improved policy (for policy head)
    outcome: float                   # 1.0 or 0.0 (for value head)


def state_to_token_ids(state) -> list[int]:
    ids = []
    for sub in state.stack:
        for tok in to_rpn(sub):
            ids.append(TOKEN_IDS.get(tok, PAD_ID))
    return ids


def self_play_round(
    model: PolicyValueDecoder,
    targets: list[tuple[Node, tuple, int]],   # [(target_tree, sig, paper_K), ...]
    *,
    device: torch.device,
    n_sims_per_move: int = 50,
    max_size_margin: int = 2,
    c_puct: float = 1.5,
    temperature_train: float = 1.0,
    rng: Optional[random.Random] = None,
) -> tuple[list[TrainingExample], dict]:
    rng = rng or random.Random()
    examples: list[TrainingExample] = []
    n_found = 0
    t0 = time.perf_counter()
    cache_hits_total = 0
    cache_misses_total = 0
    for i, (target_tree, sig, paper_k) in enumerate(targets):
        max_size = paper_k + max_size_margin
        query = PolicyValueQuery(model, sig, device)
        cache = NetworkQueryCache(query)
        rs = play_episode(
            target_tree, sig, cache,
            max_size=max_size, n_sims_per_move=n_sims_per_move, c_puct=c_puct,
            temperature=temperature_train, rng=rng,
        )
        cache_hits_total += cache.hits
        cache_misses_total += cache.misses
        outcome = 1.0 if rs.found else 0.0
        if rs.found:
            n_found += 1
        for step in rs.steps:
            examples.append(TrainingExample(
                target_sig=[list(p) for p in step.target_sig],
                prefix_token_ids=state_to_token_ids(step.state),
                action_dist=dict(step.action_distribution),
                outcome=outcome,
            ))
        if (i + 1) % 5 == 0 or i == len(targets) - 1:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{i+1}/{len(targets)}]  found={n_found}  "
                f"examples={len(examples)}  elapsed={elapsed:.0f}s",
                flush=True,
            )
    stats = {
        "found": n_found,
        "n_targets": len(targets),
        "examples": len(examples),
        "cache_hits": cache_hits_total,
        "cache_misses": cache_misses_total,
        "elapsed_sec": time.perf_counter() - t0,
    }
    return examples, stats


# ----- Training -----------------------------------------------------------

class ExampleDataset(Dataset):
    def __init__(self, examples: list[TrainingExample], max_seq_len: int) -> None:
        self.examples = examples
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        sig = encode_signature(ex.target_sig)
        return sig, ex.prefix_token_ids, ex.action_dist, ex.outcome


def collate_examples(batch, max_seq_len: int):
    B = len(batch)
    sig = torch.stack([b[0] for b in batch])
    inputs = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    target_policy = torch.zeros(B, VOCAB_SIZE, dtype=torch.float32)  # soft targets
    target_value = torch.zeros(B, dtype=torch.float32)
    last_pos = torch.zeros(B, dtype=torch.long)  # which position to apply policy loss on
    for i, (_, prefix, action_dist, outcome) in enumerate(batch):
        seq_in = [BOS_ID] + prefix
        L = min(len(seq_in), max_seq_len)
        inputs[i, :L] = torch.tensor(seq_in[:L], dtype=torch.long)
        # Policy target: distribution over vocab, mapped to TOKEN_IDS
        for tok, p in action_dist.items():
            tid = TOKEN_IDS.get(tok)
            if tid is not None:
                target_policy[i, tid] = p
        # Renormalize defensively
        total = target_policy[i].sum()
        if total > 0:
            target_policy[i] /= total
        target_value[i] = outcome
        # Apply policy loss at the position of the LAST input token (because
        # the model predicts NEXT-token, conditioned on sig + prefix tokens).
        # In our model output (B, T, V), position L-1 corresponds to the
        # prediction made AFTER consuming prefix's last token.
        last_pos[i] = L - 1
    return sig, inputs, target_policy, target_value, last_pos


def train_one_epoch(
    model: PolicyValueDecoder,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    *,
    pol_weight: float = 1.0,
    val_weight: float = 1.0,
) -> tuple[float, float]:
    model.train()
    total_pol = total_val = 0.0
    n_batches = 0
    pol_loss_fn = nn.KLDivLoss(reduction="batchmean")
    val_loss_fn = nn.BCEWithLogitsLoss()
    for sig, inputs, t_pol, t_val, last_pos in loader:
        sig = sig.to(device); inputs = inputs.to(device)
        t_pol = t_pol.to(device); t_val = t_val.to(device); last_pos = last_pos.to(device)
        opt.zero_grad()
        policy_logits, value_logit = model(sig, inputs)  # (B, T, V), (B,)
        # Take logits at last_pos for each batch row
        B = policy_logits.size(0)
        idx = last_pos.unsqueeze(1).unsqueeze(2).expand(-1, 1, VOCAB_SIZE)
        sel = policy_logits.gather(1, idx).squeeze(1)  # (B, V)
        log_probs = torch.log_softmax(sel, dim=-1)
        pol_loss = pol_loss_fn(log_probs, t_pol)
        val_loss = val_loss_fn(value_logit, t_val)
        loss = pol_weight * pol_loss + val_weight * val_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_pol += pol_loss.item(); total_val += val_loss.item(); n_batches += 1
    return total_pol / max(n_batches, 1), total_val / max(n_batches, 1)


# ----- Main training orchestrator ---------------------------------------

def load_target_pool(corpus_path: str, k_min: int = 5, k_max: int = 13) -> list:
    """Load corpus targets in given K range. Returns [(target_tree, sig, K), ...]."""
    pool = []
    with open(corpus_path) as f:
        for line in f:
            rec = json.loads(line)
            if not (k_min <= rec["k"] <= k_max):
                continue
            tree = from_rpn_str(rec["rpn"])
            sig = tuple(tuple(p) for p in rec["signature"])
            pool.append((tree, sig, rec["k"]))
    return pool


def alphazero_train(
    *,
    corpus_path: str = "/tmp/corpus_a2_k15_inf.jsonl",
    init_ckpt: str = "/tmp/transformer_v4.pt",
    out_ckpt: str = "/tmp/transformer_v5.pt",
    n_iterations: int = 3,
    n_targets_per_iter: int = 30,
    n_sims: int = 50,
    n_train_epochs: int = 3,
    batch_size: int = 256,
    lr: float = 1e-4,
    k_min: int = 5,
    k_max: int = 13,
    max_seq_len: int = 16,
    seed: int = 1,
) -> None:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = pick_device("auto")
    print(f"# device={device}", flush=True)

    # Load target pool
    pool = load_target_pool(corpus_path, k_min, k_max)
    print(f"# loaded {len(pool)} corpus targets at K∈[{k_min}, {k_max}]", flush=True)

    # Build / init model
    model = PolicyValueDecoder(
        vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, n_heads=4,
        max_len=max_seq_len + 1,
    ).to(device)
    if init_ckpt and os.path.exists(init_ckpt):
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        try:
            model.load_state_dict(ckpt["model_state"])
            print(f"# loaded full state from {init_ckpt}", flush=True)
        except Exception:
            n_copied = init_from_v2(model, init_ckpt)
            print(f"# init_from_v2 copied {n_copied} tensors from {init_ckpt}", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"# model: {n_params:,} params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    accumulated_examples: list[TrainingExample] = []
    for iteration in range(1, n_iterations + 1):
        print(f"\n=== Iteration {iteration}/{n_iterations} ===", flush=True)
        # Sample diverse targets (stratified by K)
        by_k: dict[int, list] = {}
        for t in pool:
            by_k.setdefault(t[2], []).append(t)
        sampled = []
        per_k = max(1, n_targets_per_iter // len(by_k))
        for k, ts in sorted(by_k.items()):
            sampled.extend(rng.sample(ts, min(per_k, len(ts))))
        # Top up
        while len(sampled) < n_targets_per_iter:
            sampled.append(rng.choice(pool))
        rng.shuffle(sampled)
        sampled = sampled[:n_targets_per_iter]

        print(f"-- self-play on {len(sampled)} targets --", flush=True)
        new_examples, stats = self_play_round(
            model, sampled,
            device=device, n_sims_per_move=n_sims,
            max_size_margin=2, rng=rng,
        )
        print(f"-- self-play: found={stats['found']}/{stats['n_targets']}  "
              f"examples={len(new_examples)}  "
              f"cache hit-rate={stats['cache_hits']/(stats['cache_hits']+max(stats['cache_misses'],1)):.2%}  "
              f"elapsed={stats['elapsed_sec']:.0f}s", flush=True)

        # Append + train
        accumulated_examples.extend(new_examples)
        # Cap memory: keep last 50K examples
        if len(accumulated_examples) > 50_000:
            accumulated_examples = accumulated_examples[-50_000:]
        print(f"-- training on {len(accumulated_examples)} cumulative examples --", flush=True)
        ds = ExampleDataset(accumulated_examples, max_seq_len)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=True,
            collate_fn=lambda b: collate_examples(b, max_seq_len),
        )
        for ep in range(1, n_train_epochs + 1):
            t0 = time.perf_counter()
            pol_loss, val_loss = train_one_epoch(model, loader, opt, device)
            print(f"   epoch {ep}/{n_train_epochs}  pol_loss={pol_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  ({time.perf_counter()-t0:.0f}s)",
                  flush=True)

        # Save snapshot
        snap_path = out_ckpt.replace(".pt", f"_iter{iteration}.pt")
        torch.save({
            "model_state": model.state_dict(),
            "iteration": iteration,
            "max_seq_len": max_seq_len,
            "config": {
                "d_model": 128, "n_layers": 4, "n_heads": 4,
            },
        }, snap_path)
        print(f"-- saved snapshot {snap_path}", flush=True)

    # Final save
    torch.save({
        "model_state": model.state_dict(),
        "iteration": n_iterations,
        "max_seq_len": max_seq_len,
        "config": {"d_model": 128, "n_layers": 4, "n_heads": 4},
    }, out_ckpt)
    print(f"\n# final model saved → {out_ckpt}", flush=True)


import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="/tmp/corpus_a2_k15_inf.jsonl")
    p.add_argument("--init", default="/tmp/transformer_v4.pt")
    p.add_argument("--out", default="/tmp/transformer_v5.pt")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--targets-per-iter", type=int, default=30)
    p.add_argument("--sims", type=int, default=50)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--k-min", type=int, default=5)
    p.add_argument("--k-max", type=int, default=13)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    alphazero_train(
        corpus_path=args.corpus,
        init_ckpt=args.init,
        out_ckpt=args.out,
        n_iterations=args.iterations,
        n_targets_per_iter=args.targets_per_iter,
        n_sims=args.sims,
        n_train_epochs=args.epochs,
        k_min=args.k_min,
        k_max=args.k_max,
        seed=args.seed,
    )


if __name__ == "__main__":
    sys.exit(main())
