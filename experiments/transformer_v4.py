"""Track B v4 — AlphaZero-style policy+value transformer for pure-EML.

Architecture:
  * Shared decoder backbone (same as v1/v2/v3 SigCondDecoder).
  * Two heads: policy (next-token, as before) + value (scalar P(complete-to-match)).
  * Initialize backbone from v2 checkpoint, train value head from scratch.

Use:
    .venv/bin/python experiments/transformer_v4.py train --traj /tmp/traj.jsonl
    .venv/bin/python experiments/transformer_v4.py collect --n-targets 200

Search-time use is in `policy/transformer_v4.py` (TransformerPolicyValue).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from experiments.transformer_v1 import (
    BOS_ID, EOS_ID, ID_TO_TOKEN, PAD_ID, SIG_DIM, TOKEN_IDS, VOCAB, VOCAB_SIZE,
    SigCondDecoder, encode_signature, pick_device, tokens_to_ids,
)


class PolicyValueDecoder(nn.Module):
    """Backbone-shared two-headed model: policy (next-token over vocab) and
    value (scalar in [0, 1] for "this state leads to a match")."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 32,
        sig_dim: int = SIG_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.sig_proj = nn.Sequential(
            nn.Linear(sig_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len + 1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head_policy = nn.Linear(d_model, vocab_size)
        self.head_value = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, sig: torch.Tensor, tokens: torch.Tensor):
        B, T = tokens.shape
        sig_emb = self.sig_proj(sig).unsqueeze(1)
        tok_emb = self.tok_emb(tokens)
        x = torch.cat([sig_emb, tok_emb], dim=1)
        T_full = x.size(1)
        pos_ids = torch.arange(T_full, device=x.device).unsqueeze(0)
        x = x + self.pos_emb(pos_ids)
        causal = torch.triu(
            torch.ones(T_full, T_full, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        x = self.layers(x, mask=causal)
        x = self.norm(x)
        # Policy: per-token at positions 1..T (skip sig position)
        policy_logits = self.head_policy(x)[:, 1:, :]
        # Value: from position T (last token) — pooled state representation
        value_logit = self.head_value(x[:, -1, :]).squeeze(-1)
        return policy_logits, value_logit


def init_from_v2(model: PolicyValueDecoder, ckpt_path: str) -> int:
    """Copy v2's shared-backbone weights into the v4 model. Returns # of
    parameter tensors copied."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = ckpt["model_state"]
    dst = model.state_dict()
    copied = 0
    for k in dst:
        if k in src and src[k].shape == dst[k].shape:
            dst[k] = src[k].clone()
            copied += 1
    model.load_state_dict(dst)
    return copied


# ----- Trajectory dataset (state, target_value, target_token) -------------

@dataclass
class TrajRecord:
    """One transition in a search trajectory."""
    target_sig: list  # [[re, im], ...] from qkey
    prefix_token_ids: list[int]
    next_token_id: int       # for policy training
    found_in_branch: float   # 0.0 or 1.0 — value label


class TrajDataset(Dataset):
    def __init__(self, path: str, max_seq_len: int = 32) -> None:
        self.records: list[TrajRecord] = []
        with open(path, "r") as f:
            for line in f:
                rec = json.loads(line)
                self.records.append(TrajRecord(
                    target_sig=rec["target_sig"],
                    prefix_token_ids=rec["prefix"],
                    next_token_id=rec["next"],
                    found_in_branch=float(rec["found"]),
                ))
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        sig = encode_signature(r.target_sig)
        return sig, r.prefix_token_ids, r.next_token_id, r.found_in_branch


def collate_traj(batch, max_seq_len: int):
    B = len(batch)
    sig = torch.stack([b[0] for b in batch])
    inputs = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    targets_pol = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    targets_val = torch.zeros(B, dtype=torch.float32)
    for i, (_, prefix, nxt, val) in enumerate(batch):
        seq_in = [BOS_ID] + prefix
        seq_tg = prefix + [nxt]
        L = min(len(seq_in), max_seq_len)
        inputs[i, :L] = torch.tensor(seq_in[:L], dtype=torch.long)
        targets_pol[i, :L] = torch.tensor(seq_tg[:L], dtype=torch.long)
        targets_val[i] = val
    return sig, inputs, targets_pol, targets_val


# ----- Training ---------------------------------------------------------

@dataclass
class TrainV4Config:
    traj_path: str
    init_from: str = "/tmp/transformer_v2.pt"
    out_path: str = "/tmp/transformer_v4.pt"
    epochs: int = 4
    batch_size: int = 256
    lr: float = 1e-4
    val_split: float = 0.05
    max_seq_len: int = 16
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    device: str = "auto"
    seed: int = 42
    freeze_backbone: bool = False


def train_v4(cfg: TrainV4Config):
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    print(f"# device={device}")

    print(f"# loading trajectories from {cfg.traj_path}")
    ds = TrajDataset(cfg.traj_path, max_seq_len=cfg.max_seq_len)
    print(f"# {len(ds)} trajectory records")

    n_val = max(1, int(len(ds) * cfg.val_split))
    n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val], generator=g)
    print(f"# split train={n_train} val={n_val}")

    def loader(d, shuffle):
        return DataLoader(
            d, batch_size=cfg.batch_size, shuffle=shuffle,
            collate_fn=lambda b: collate_traj(b, cfg.max_seq_len),
        )
    train_loader = loader(train_ds, True)
    val_loader = loader(val_ds, False)

    model = PolicyValueDecoder(
        vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, n_heads=4,
        max_len=cfg.max_seq_len + 1,
    ).to(device)
    if cfg.init_from and os.path.exists(cfg.init_from):
        n_copied = init_from_v2(model, cfg.init_from)
        print(f"# initialized {n_copied} tensors from {cfg.init_from}")

    if cfg.freeze_backbone:
        for name, p in model.named_parameters():
            if not (name.startswith("head_value") or name.startswith("head_policy")):
                p.requires_grad = False
        print(f"# frozen backbone — only training heads")
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"# trainable params: {n_train_p:,}")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01,
    )
    pol_loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    val_loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        train_pol = train_val = 0.0
        n_batches = 0
        for sig, inputs, t_pol, t_val in train_loader:
            sig, inputs = sig.to(device), inputs.to(device)
            t_pol, t_val = t_pol.to(device), t_val.to(device)
            opt.zero_grad()
            policy_logits, value_logit = model(sig, inputs)
            pol = pol_loss_fn(policy_logits.reshape(-1, VOCAB_SIZE), t_pol.reshape(-1))
            val = val_loss_fn(value_logit, t_val)
            loss = cfg.policy_loss_weight * pol + cfg.value_loss_weight * val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            train_pol += pol.item(); train_val += val.item(); n_batches += 1
        train_pol /= max(n_batches, 1); train_val /= max(n_batches, 1)

        model.eval()
        val_pol = val_val = 0.0; vbatches = 0
        v_correct = v_total = 0
        with torch.no_grad():
            for sig, inputs, t_pol, t_val in val_loader:
                sig = sig.to(device); inputs = inputs.to(device)
                t_pol = t_pol.to(device); t_val = t_val.to(device)
                policy_logits, value_logit = model(sig, inputs)
                val_pol += pol_loss_fn(policy_logits.reshape(-1, VOCAB_SIZE), t_pol.reshape(-1)).item()
                val_val += val_loss_fn(value_logit, t_val).item()
                vbatches += 1
                v_pred = (torch.sigmoid(value_logit) > 0.5).float()
                v_correct += (v_pred == t_val).sum().item()
                v_total += t_val.numel()
        val_pol /= max(vbatches, 1); val_val /= max(vbatches, 1)
        v_acc = v_correct / max(v_total, 1)
        print(f"epoch {epoch}/{cfg.epochs}  "
              f"pol[train={train_pol:.4f} val={val_pol:.4f}]  "
              f"val[train={train_val:.4f} val={val_val:.4f} acc={v_acc:.3f}]  "
              f"({time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save({
        "model_state": model.state_dict(),
        "config": vars(cfg),
        "vocab": VOCAB,
        "max_seq_len": cfg.max_seq_len,
        "model_type": "PolicyValueDecoder",
    }, cfg.out_path)
    print(f"# saved → {cfg.out_path}")
    return model


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--traj", required=True)
    pt.add_argument("--init-from", default="/tmp/transformer_v2.pt")
    pt.add_argument("--out", default="/tmp/transformer_v4.pt")
    pt.add_argument("--epochs", type=int, default=4)
    pt.add_argument("--batch-size", type=int, default=256)
    pt.add_argument("--lr", type=float, default=1e-4)
    pt.add_argument("--max-seq-len", type=int, default=16)
    pt.add_argument("--freeze-backbone", action="store_true")
    args = p.parse_args()

    if args.cmd == "train":
        cfg = TrainV4Config(
            traj_path=args.traj, init_from=args.init_from, out_path=args.out,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            max_seq_len=args.max_seq_len, freeze_backbone=args.freeze_backbone,
        )
        train_v4(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
