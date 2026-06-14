"""v7 — IO-conditioned EML synthesis.

Replaces v6's 4-probe signature conditioning with N=32 sampled (x,y,f) tuples.
At each training step, we generate fresh random (x,y) ∈ C² for the tree and
evaluate; model learns to invert "I/O behavior → RPN program".

Architecture:
  IO encoder:   (B, N, 6)   real/imag of (x, y, f)
                → linear   → (B, N, d_model)
                → 2 layers self-attn → (B, N, d_model)
                → mean-pool → (B, d_model)
  Decoder:      causal transformer over RPN tokens, cross-attention to IO emb.
  max_len = 64  (supports K up to 63).

Compared to v1/v6, the conditioning is much richer (32 complex tuples vs
4-tuple qkey signature). The model must learn structural patterns from
function behavior, not memorize sigs.

Usage:
  python experiments/transformer_v7.py \
    --corpus /tmp/corpus_a2_k17_inf.jsonl \
    --epochs 8 --batch-size 256 --n-io 32 \
    --out /tmp/transformer_v7.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eml.canonical import default_probes
from eml.numeric import evaluate_raw
from eml.rpn import EML_TOKEN
from eml.tree import Const, Eml, Node, Var


# ----- Vocabulary (same as v1) ------------------------------------------

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
TOKEN_IDS = {"1": 3, "x": 4, "y": 5, "E": 6}
VOCAB_SIZE = 7
ID_TO_TOKEN = {v: k for k, v in TOKEN_IDS.items()}


def tokens_to_ids(rpn_str: str) -> list[int]:
    return [TOKEN_IDS[t] for t in rpn_str.split()] if " " in rpn_str else \
           [TOKEN_IDS[c] for c in rpn_str]


# ----- IO sampling ------------------------------------------------------

def sample_complex_point(rng: random.Random, x_range: float = 2.0,
                          complex_prob: float = 0.4) -> complex:
    """Sample a complex number in roughly [-x_range, x_range]² × [-1,1] imag."""
    re = rng.uniform(-x_range, x_range)
    if rng.random() < complex_prob:
        im = rng.uniform(-1.0, 1.0)
    else:
        im = 0.0
    # avoid zero-singularities
    if abs(re) < 0.05 and abs(im) < 0.05:
        re = 0.05 * (1 if rng.random() > 0.5 else -1)
    return complex(re, im)


def evaluate_tree_at(tree: Node, x: complex, y: complex) -> Optional[complex]:
    """Evaluate tree at given (x, y). Returns None on numerical failure."""
    env = {"x": x, "y": y}
    try:
        v = evaluate_raw(tree, env)
        if v is None:
            return None
        if math.isnan(v.real) or math.isnan(v.imag):
            return None
        # Cap absurdly large values; we'll represent them with a marker
        if abs(v.real) > 1e100 or abs(v.imag) > 1e100:
            return None
        return complex(v)
    except Exception:
        return None


def io_pairs_for_tree(tree: Node, n: int, rng: random.Random,
                       x_range: float = 2.0) -> list[tuple[complex, complex, complex]]:
    """Sample n valid (x, y, f(x,y)) tuples for tree."""
    out: list[tuple] = []
    attempts = 0
    while len(out) < n and attempts < n * 4:
        x = sample_complex_point(rng, x_range=x_range)
        y = sample_complex_point(rng, x_range=x_range)
        v = evaluate_tree_at(tree, x, y)
        if v is not None and abs(v.real) < 1e10 and abs(v.imag) < 1e10:
            out.append((x, y, v))
        attempts += 1
    # If we couldn't get enough, pad with what we have or fail
    while len(out) < n:
        out.append(out[-1] if out else (0.5+0j, 0.5+0j, 0.5+0j))
    return out


def encode_io_pairs(ios: list[tuple[complex, complex, complex]]) -> torch.Tensor:
    """Convert list of (x, y, f) into (n, 6) float tensor.

    Each entry: [x.real, x.imag, y.real, y.imag, log1p(|f|)·sign(f.real),
                 f.imag/(|f|+1)]
    The encoding for f is log-magnitude (handles large values) plus normalized imag.
    """
    n = len(ios)
    out = torch.zeros(n, 6, dtype=torch.float32)
    for i, (x, y, f) in enumerate(ios):
        out[i, 0] = float(x.real)
        out[i, 1] = float(x.imag)
        out[i, 2] = float(y.real)
        out[i, 3] = float(y.imag)
        absf = abs(f) + 1e-10
        sign_re = 1.0 if f.real >= 0 else -1.0
        out[i, 4] = math.copysign(math.log1p(absf), sign_re)
        out[i, 5] = float(f.imag) / absf
    return out


# ----- Dataset ----------------------------------------------------------

class IOCorpusDataset(Dataset):
    """Loads RPN corpus, parses each into Tree once. __getitem__ samples N IO
    pairs on the fly via random points."""

    def __init__(self, path: str, max_k: Optional[int] = None,
                 n_io: int = 32, x_range: float = 2.0) -> None:
        self.records: list[tuple[Node, list[int], int]] = []
        self.n_io = n_io
        self.x_range = x_range
        # We'll use a per-worker rng later
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if max_k is not None and rec["k"] > max_k:
                    continue
                tree = _rpn_string_to_tree(rec["rpn"])
                if tree is None:
                    continue
                tok_ids = tokens_to_ids(rec["rpn"])
                self.records.append((tree, tok_ids, rec["k"]))
        self.max_k = max(r[2] for r in self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        tree, tok_ids, k = self.records[idx]
        # Use python rng seeded by idx for repro per index per epoch
        rng = random.Random(idx ^ int.from_bytes(os.urandom(2), "little"))
        ios = io_pairs_for_tree(tree, self.n_io, rng, x_range=self.x_range)
        io_tensor = encode_io_pairs(ios)
        return io_tensor, tok_ids, k


def _rpn_string_to_tree(rpn: str) -> Optional[Node]:
    """Build Node tree from RPN string (no spaces or space-separated)."""
    toks = rpn.split() if " " in rpn else list(rpn)
    stack: list[Node] = []
    for t in toks:
        if t == "1":
            stack.append(Const("1"))
        elif t == "x":
            stack.append(Var("x"))
        elif t == "y":
            stack.append(Var("y"))
        elif t == "E":
            if len(stack) < 2:
                return None
            r = stack.pop(); l = stack.pop()
            stack.append(Eml(l, r))
        else:
            return None
    if len(stack) != 1:
        return None
    return stack[0]


class CollateFn:
    """Picklable collate: replaces lambda for multiprocessing dataloader."""
    def __init__(self, max_seq_len: int):
        self.max_seq_len = max_seq_len
    def __call__(self, batch):
        return collate(batch, self.max_seq_len)


def collate(batch, max_seq_len: int):
    B = len(batch)
    io = torch.stack([b[0] for b in batch])  # (B, n_io, 6)
    inputs = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    targets = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    for i, (_, tok_ids, _) in enumerate(batch):
        seq_in = [BOS_ID] + tok_ids
        seq_tg = tok_ids + [EOS_ID]
        L = min(len(seq_in), max_seq_len)
        inputs[i, :L] = torch.tensor(seq_in[:L], dtype=torch.long)
        targets[i, :L] = torch.tensor(seq_tg[:L], dtype=torch.long)
    return io, inputs, targets


# ----- Model ------------------------------------------------------------

class IOEncoder(nn.Module):
    """Encodes (B, N, 6) IO tuples into (B, d_model) summary embedding."""

    def __init__(self, d_model: int = 128, n_layers: int = 2, n_heads: int = 4,
                 io_features: int = 6) -> None:
        super().__init__()
        self.proj = nn.Linear(io_features, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pool_ln = nn.LayerNorm(d_model)

    def forward(self, io_tensor: torch.Tensor) -> torch.Tensor:
        # io_tensor: (B, N, 6)
        x = self.proj(io_tensor)               # (B, N, d)
        x = self.layers(x)                      # (B, N, d)
        x = self.pool_ln(x.mean(dim=1))         # (B, d)
        return x


class IOConditionedDecoder(nn.Module):
    """Decoder over RPN tokens conditioned on IO embedding (at position 0)."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 128,
                 n_layers: int = 4, n_heads: int = 4, max_len: int = 64,
                 dropout: float = 0.1, n_io_features: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.io_encoder = IOEncoder(d_model=d_model, io_features=n_io_features)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len + 1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_ln = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, vocab_size)

    def forward(self, io_tensor: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        io_emb = self.io_encoder(io_tensor).unsqueeze(1)        # (B, 1, d)
        tok = self.tok_emb(tokens)                              # (B, T, d)
        x = torch.cat([io_emb, tok], dim=1)                     # (B, T+1, d)
        pos = torch.arange(T + 1, device=tokens.device).unsqueeze(0).expand(B, T + 1)
        x = x + self.pos_emb(pos)
        causal = torch.triu(
            torch.ones(T + 1, T + 1, device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.layers(x, mask=causal)
        # Drop the IO position, predict per token slot
        x = self.final_ln(x[:, 1:, :])
        return self.out_head(x)


# ----- Training ---------------------------------------------------------

def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    corpus: str = "/tmp/corpus_a2_k17_inf.jsonl"
    max_k: Optional[int] = None
    n_io: int = 32
    x_range: float = 2.0
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    max_len: int = 64
    batch_size: int = 256
    lr: float = 3e-4
    epochs: int = 4
    val_split: float = 0.02
    device: str = "auto"
    seed: int = 42
    out_path: str = "/tmp/transformer_v7.pt"


def train(cfg: TrainConfig) -> IOConditionedDecoder:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    print(f"# device={device}")
    print(f"# loading corpus {cfg.corpus}")
    ds = IOCorpusDataset(cfg.corpus, max_k=cfg.max_k, n_io=cfg.n_io,
                          x_range=cfg.x_range)
    print(f"# {len(ds)} records, max K = {ds.max_k}, n_io={cfg.n_io}")
    max_seq_len = max(cfg.max_len, ds.max_k + 1)

    n_val = max(1, int(len(ds) * cfg.val_split))
    n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val], g)
    print(f"# split train={len(train_ds)} val={len(val_ds)}")

    collate_fn = CollateFn(max_seq_len)
    def make_loader(d, shuffle):
        nw = int(os.environ.get("DATALOADER_WORKERS", "8"))
        return DataLoader(
            d, batch_size=cfg.batch_size, shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=nw, pin_memory=(device.type != "mps"),
            persistent_workers=(nw > 0), prefetch_factor=(4 if nw > 0 else None),
        )

    train_loader = make_loader(train_ds, True)
    val_loader = make_loader(val_ds, False)

    model = IOConditionedDecoder(
        d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
        max_len=max_seq_len,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"# model: {n_params:,} params, max_len={max_seq_len}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95),
                             weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="mean")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        train_loss = 0.0
        n_train_batches = 0
        for io, inputs, targets in train_loader:
            io = io.to(device); inputs = inputs.to(device); targets = targets.to(device)
            logits = model(io, inputs)            # (B, T, V)
            loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            train_loss += loss.item(); n_train_batches += 1
        train_loss /= max(1, n_train_batches)

        model.eval()
        val_loss = 0.0; n_val_batches = 0; correct = 0; total = 0
        with torch.no_grad():
            for io, inputs, targets in val_loader:
                io = io.to(device); inputs = inputs.to(device); targets = targets.to(device)
                logits = model(io, inputs)
                loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
                val_loss += loss.item(); n_val_batches += 1
                preds = logits.argmax(-1)
                mask = (targets != PAD_ID)
                correct += ((preds == targets) & mask).sum().item()
                total += mask.sum().item()
        val_loss /= max(1, n_val_batches)
        acc = correct / max(1, total)
        print(f"epoch {epoch}/{cfg.epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  next_tok_acc={acc:.3f}  "
              f"({time.perf_counter()-t0:.1f}s)", flush=True)

    torch.save({
        "model_state": model.state_dict(),
        "max_seq_len": max_seq_len,
        "config": cfg.__dict__,
    }, cfg.out_path)
    print(f"# saved checkpoint → {cfg.out_path}")
    return model


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="/tmp/corpus_a2_k17_inf.jsonl")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--n-io", type=int, default=32)
    p.add_argument("--x-range", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-k", type=int, default=None)
    p.add_argument("--out", default="/tmp/transformer_v7.pt")
    args = p.parse_args()

    cfg = TrainConfig(
        corpus=args.corpus, epochs=args.epochs, batch_size=args.batch_size,
        max_len=args.max_len, n_io=args.n_io, x_range=args.x_range,
        lr=args.lr, device=args.device, max_k=args.max_k, out_path=args.out,
    )
    train(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
