"""Fast AlphaZero training: batched MCTS + torch.compile + fp16-on-cuda.

Designed for GPU runs (RTX 4090 / A6000 / H100). Falls back gracefully on
MPS / CPU for local dev.

Key speedups vs `alphazero_loop.py`:
  * Batched MCTS query — ~5-10× on GPU
  * torch.compile(model) — ~2-3× free
  * fp16 inference on CUDA — ~1.5-2× memory + speed
  * Per-episode sig_vec stays cached on device

Wire-compatible CLI:
    python experiments/alphazero_loop_fast.py \\
        --iterations 30 --targets-per-iter 1000 --sims 800 \\
        --batch-size 64 --out /tmp/transformer_v5_full.pt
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

from experiments.mcts import MCTSNode, SelfPlayResult, VOCAB
from experiments.mcts_batched import (
    BatchedNetworkQuery, mcts_simulate_batched, play_episode_batched,
)
from experiments.transformer_v1 import (
    BOS_ID, PAD_ID, SIG_DIM, TOKEN_IDS, VOCAB_SIZE, encode_signature, pick_device,
)
from experiments.transformer_v4 import PolicyValueDecoder, init_from_v2


# ----- Batched model forward ---------------------------------------------

class BatchedModelQuery:
    """Wraps a PolicyValueDecoder to evaluate K states in one forward pass.

    Hot path optimizations:
      * sig_vec is fixed per episode → cached on device, expanded to (K, _)
      * Token sequences padded to a fixed length per batch, single forward
      * Optional fp16 autocast on CUDA
      * torch.compile() applied once at construction
    """

    def __init__(
        self,
        model: PolicyValueDecoder,
        target_sig,
        device: torch.device,
        *,
        use_fp16: bool = False,
        compile_model: bool = False,
        max_seq_len: int = 32,
    ) -> None:
        self.model = model
        self.device = device
        self.use_fp16 = use_fp16 and device.type == "cuda"
        self.max_seq_len = max_seq_len
        sig_list = [list(p) for p in target_sig]
        self.sig_vec = encode_signature(sig_list).unsqueeze(0).to(device)
        if compile_model:
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception as e:
                print(f"# torch.compile failed: {e} — running uncompiled", flush=True)

    def __call__(self, states) -> list[tuple[dict[str, float], float]]:
        """Forward K states; return K (policy_dict, value) tuples."""
        K = len(states)
        if K == 0:
            return []
        # Build padded input tensor
        token_lists = []
        for s in states:
            ids = [BOS_ID]
            for sub in s.stack:
                for tok in to_rpn(sub):
                    ids.append(TOKEN_IDS.get(tok, PAD_ID))
            token_lists.append(ids[:self.max_seq_len])
        max_len = max(len(t) for t in token_lists)
        max_len = min(max_len, self.max_seq_len)
        inputs = torch.full((K, max_len), PAD_ID, dtype=torch.long, device=self.device)
        for i, ids in enumerate(token_lists):
            L = min(len(ids), max_len)
            inputs[i, :L] = torch.tensor(ids[:L], dtype=torch.long, device=self.device)
        sig_batch = self.sig_vec.expand(K, -1)
        # Last valid position per row (where to read policy)
        seq_lens = torch.tensor([len(t) for t in token_lists], device=self.device)
        last_pos = (seq_lens.clamp(max=max_len) - 1).long()

        with torch.inference_mode():
            if self.use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    policy_logits, value_logit = self.model(sig_batch, inputs)
            else:
                policy_logits, value_logit = self.model(sig_batch, inputs)
            # gather policy at last_pos
            idx = last_pos.view(K, 1, 1).expand(-1, 1, VOCAB_SIZE)
            sel = policy_logits.gather(1, idx).squeeze(1)  # (K, V)
            probs = torch.softmax(sel.float(), dim=-1).cpu().numpy()
            values = torch.sigmoid(value_logit.float()).cpu().numpy()

        results = []
        for i in range(K):
            row = probs[i]
            out = {}
            total = 0.0
            for tok in VOCAB:
                tid = TOKEN_IDS.get(tok)
                p = float(row[tid]) if tid is not None else 0.0
                out[tok] = max(p, 0.0)
                total += out[tok]
            if total > 0:
                out = {k: v / total for k, v in out.items()}
            results.append((out, float(values[i])))
        return results


# ----- Self-play round with batched MCTS ----------------------------------

@dataclass
class TrainingExample:
    target_sig: list
    prefix_token_ids: list[int]
    action_dist: dict[str, float]
    outcome: float


def state_to_token_ids(state) -> list[int]:
    ids = []
    for sub in state.stack:
        for tok in to_rpn(sub):
            ids.append(TOKEN_IDS.get(tok, PAD_ID))
    return ids


def self_play_round_fast(
    model: PolicyValueDecoder,
    targets: list[tuple[Node, tuple, int]],
    *,
    device: torch.device,
    n_sims_per_move: int = 800,
    mcts_batch_size: int = 64,
    max_size_margin: int = 2,
    c_puct: float = 1.5,
    temperature_train: float = 1.0,
    rng: Optional[random.Random] = None,
    use_fp16: bool = False,
    compile_model: bool = False,
) -> tuple[list[TrainingExample], dict]:
    rng = rng or random.Random()
    examples: list[TrainingExample] = []
    n_found = 0
    cache_hits_total = 0
    cache_misses_total = 0
    n_batches_total = 0
    t0 = time.perf_counter()
    for i, (target_tree, sig, paper_k) in enumerate(targets):
        max_size = paper_k + max_size_margin
        batched_fn = BatchedModelQuery(
            model, sig, device,
            use_fp16=use_fp16, compile_model=compile_model,
        )
        query = BatchedNetworkQuery(batched_fn)
        rs = play_episode_batched(
            target_tree, sig, query,
            max_size=max_size, n_sims_per_move=n_sims_per_move,
            batch_size=mcts_batch_size, c_puct=c_puct,
            temperature=temperature_train, rng=rng,
        )
        cache_hits_total += query.hits
        cache_misses_total += query.misses
        n_batches_total += query.batches
        if rs.found:
            n_found += 1
        outcome = 1.0 if rs.found else 0.0
        for step in rs.steps:
            examples.append(TrainingExample(
                target_sig=[list(p) for p in step.target_sig],
                prefix_token_ids=state_to_token_ids(step.state),
                action_dist=dict(step.action_distribution),
                outcome=outcome,
            ))
        if (i + 1) % 10 == 0 or i == len(targets) - 1:
            elapsed = time.perf_counter() - t0
            sec_per_target = elapsed / (i + 1)
            print(
                f"  [{i+1}/{len(targets)}]  found={n_found}  examples={len(examples)}  "
                f"batches={n_batches_total}  elapsed={elapsed:.0f}s  "
                f"({sec_per_target:.1f}s/target)",
                flush=True,
            )
    stats = {
        "found": n_found, "n_targets": len(targets), "examples": len(examples),
        "cache_hits": cache_hits_total, "cache_misses": cache_misses_total,
        "n_batches": n_batches_total,
        "avg_batch_size": cache_misses_total / max(n_batches_total, 1),
        "elapsed_sec": time.perf_counter() - t0,
    }
    return examples, stats


# ----- Training (same as alphazero_loop) ---------------------------------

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
    target_policy = torch.zeros(B, VOCAB_SIZE, dtype=torch.float32)
    target_value = torch.zeros(B, dtype=torch.float32)
    last_pos = torch.zeros(B, dtype=torch.long)
    for i, (_, prefix, action_dist, outcome) in enumerate(batch):
        seq_in = [BOS_ID] + prefix
        L = min(len(seq_in), max_seq_len)
        inputs[i, :L] = torch.tensor(seq_in[:L], dtype=torch.long)
        for tok, p in action_dist.items():
            tid = TOKEN_IDS.get(tok)
            if tid is not None:
                target_policy[i, tid] = p
        total = target_policy[i].sum()
        if total > 0:
            target_policy[i] /= total
        target_value[i] = outcome
        last_pos[i] = L - 1
    return sig, inputs, target_policy, target_value, last_pos


def train_one_epoch(model, loader, opt, device, *, use_fp16=False):
    model.train()
    total_pol = total_val = 0.0
    n_batches = 0
    pol_loss_fn = nn.KLDivLoss(reduction="batchmean")
    val_loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler() if use_fp16 and device.type == "cuda" else None
    for sig, inputs, t_pol, t_val, last_pos in loader:
        sig = sig.to(device); inputs = inputs.to(device)
        t_pol = t_pol.to(device); t_val = t_val.to(device); last_pos = last_pos.to(device)
        opt.zero_grad()
        if scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                policy_logits, value_logit = model(sig, inputs)
                B = policy_logits.size(0)
                idx = last_pos.view(B, 1, 1).expand(-1, 1, VOCAB_SIZE)
                sel = policy_logits.gather(1, idx).squeeze(1)
                log_probs = torch.log_softmax(sel, dim=-1)
                pol_loss = pol_loss_fn(log_probs, t_pol)
                val_loss = val_loss_fn(value_logit, t_val)
                loss = pol_loss + val_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            policy_logits, value_logit = model(sig, inputs)
            B = policy_logits.size(0)
            idx = last_pos.view(B, 1, 1).expand(-1, 1, VOCAB_SIZE)
            sel = policy_logits.gather(1, idx).squeeze(1)
            log_probs = torch.log_softmax(sel, dim=-1)
            pol_loss = pol_loss_fn(log_probs, t_pol)
            val_loss = val_loss_fn(value_logit, t_val)
            loss = pol_loss + val_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        total_pol += pol_loss.item(); total_val += val_loss.item(); n_batches += 1
    return total_pol / max(n_batches, 1), total_val / max(n_batches, 1)


# ----- Main loop ---------------------------------------------------------

def load_target_pool(corpus_path: str, k_min: int, k_max: int) -> list:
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


def alphazero_train_fast(
    *,
    corpus_path: str,
    init_ckpt: str,
    out_ckpt: str,
    n_iterations: int,
    n_targets_per_iter: int,
    n_sims: int,
    mcts_batch_size: int,
    n_train_epochs: int,
    batch_size: int,
    lr: float,
    k_min: int,
    k_max: int,
    max_seq_len: int,
    seed: int,
    use_fp16: bool = False,
    compile_model: bool = False,
    replay_max: int = 200_000,
) -> None:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = pick_device("auto")
    print(f"# device={device}  fp16={use_fp16}  compile={compile_model}", flush=True)

    pool = load_target_pool(corpus_path, k_min, k_max)
    print(f"# corpus targets at K∈[{k_min}, {k_max}]: {len(pool)}", flush=True)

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
    print(f"# model: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    replay_buffer: list[TrainingExample] = []
    for iteration in range(1, n_iterations + 1):
        print(f"\n=== Iteration {iteration}/{n_iterations} ===", flush=True)
        # Stratified target sample
        by_k: dict[int, list] = {}
        for t in pool:
            by_k.setdefault(t[2], []).append(t)
        sampled: list = []
        per_k = max(1, n_targets_per_iter // len(by_k))
        for k, ts in sorted(by_k.items()):
            sampled.extend(rng.sample(ts, min(per_k, len(ts))))
        while len(sampled) < n_targets_per_iter:
            sampled.append(rng.choice(pool))
        rng.shuffle(sampled)
        sampled = sampled[:n_targets_per_iter]

        print(f"-- self-play on {len(sampled)} targets, {n_sims} sims/move, batch={mcts_batch_size} --",
              flush=True)
        new_examples, stats = self_play_round_fast(
            model, sampled, device=device,
            n_sims_per_move=n_sims, mcts_batch_size=mcts_batch_size,
            max_size_margin=2, rng=rng,
            use_fp16=use_fp16, compile_model=compile_model,
        )
        cache_total = stats["cache_hits"] + stats["cache_misses"]
        print(
            f"-- self-play: found={stats['found']}/{stats['n_targets']}  "
            f"examples={len(new_examples)}  "
            f"batches={stats['n_batches']}  avg_batch={stats['avg_batch_size']:.1f}  "
            f"cache-hit={stats['cache_hits']/max(cache_total, 1):.1%}  "
            f"elapsed={stats['elapsed_sec']:.0f}s",
            flush=True,
        )
        replay_buffer.extend(new_examples)
        if len(replay_buffer) > replay_max:
            replay_buffer = replay_buffer[-replay_max:]
        print(f"-- training on {len(replay_buffer)} replay examples --", flush=True)
        ds = ExampleDataset(replay_buffer, max_seq_len)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=True,
            collate_fn=lambda b: collate_examples(b, max_seq_len),
            num_workers=0,
        )
        for ep in range(1, n_train_epochs + 1):
            t0 = time.perf_counter()
            pol_loss, val_loss = train_one_epoch(model, loader, opt, device, use_fp16=use_fp16)
            print(f"   epoch {ep}/{n_train_epochs}  pol={pol_loss:.4f}  val={val_loss:.4f}  "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)

        snap_path = out_ckpt.replace(".pt", f"_iter{iteration}.pt")
        torch.save({
            "model_state": model.state_dict(),
            "iteration": iteration, "max_seq_len": max_seq_len,
            "config": {"d_model": 128, "n_layers": 4, "n_heads": 4},
            "iter_stats": stats,
        }, snap_path)
        print(f"-- snapshot → {snap_path}", flush=True)

    torch.save({
        "model_state": model.state_dict(),
        "iteration": n_iterations, "max_seq_len": max_seq_len,
        "config": {"d_model": 128, "n_layers": 4, "n_heads": 4},
    }, out_ckpt)
    print(f"\n# final saved → {out_ckpt}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="/tmp/corpus_a2_k15_inf.jsonl")
    p.add_argument("--init", default="/tmp/transformer_v4.pt")
    p.add_argument("--out", default="/tmp/transformer_v5_fast.pt")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--targets-per-iter", type=int, default=1000)
    p.add_argument("--sims", type=int, default=800)
    p.add_argument("--mcts-batch", type=int, default=64,
                   help="MCTS leaf batch size; larger = more GPU-saturation")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--k-min", type=int, default=5)
    p.add_argument("--k-max", type=int, default=13)
    p.add_argument("--max-seq-len", type=int, default=16)
    p.add_argument("--fp16", action="store_true", help="autocast inference on CUDA")
    p.add_argument("--compile", action="store_true", help="torch.compile model")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--replay-max", type=int, default=200_000)
    args = p.parse_args()

    alphazero_train_fast(
        corpus_path=args.corpus, init_ckpt=args.init, out_ckpt=args.out,
        n_iterations=args.iterations, n_targets_per_iter=args.targets_per_iter,
        n_sims=args.sims, mcts_batch_size=args.mcts_batch,
        n_train_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        k_min=args.k_min, k_max=args.k_max, max_seq_len=args.max_seq_len,
        seed=args.seed, use_fp16=args.fp16, compile_model=args.compile,
        replay_max=args.replay_max,
    )


if __name__ == "__main__":
    sys.exit(main())
