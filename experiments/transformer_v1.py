"""Track B-2 — target-conditioned transformer policy for pure-EML synthesis.

Loads the JSONL corpus produced by `experiments/build_corpus.py`, trains a small
decoder-only transformer that, given a target signature + a partial RPN prefix,
predicts the next token. Model is saved to a checkpoint that can be loaded by
`policy.transformer.TransformerPolicy` (built later) for in-search inference.

Vocabulary (pure-EML grammar):
  PAD=0  BOS=1  EOS=2  '1'=3  'x'=4  'y'=5  'E'=6

Signature encoding: 4 probes × (re, im) ints from `qkey()`. Decoded back to
floats (÷1e10) and squashed via `sign(z) * log1p(|z|)` to keep input bounded
even for very-large-but-finite values.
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

# ----- Vocabulary --------------------------------------------------------

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2
TOKEN_IDS = {"1": 3, "x": 4, "y": 5, "E": 6}
VOCAB = ["<PAD>", "<BOS>", "<EOS>", "1", "x", "y", "E"]
VOCAB_SIZE = len(VOCAB)
ID_TO_TOKEN = {i: t for t, i in TOKEN_IDS.items()}


def tokens_to_ids(rpn_str: str) -> list[int]:
    if " " in rpn_str:
        toks = rpn_str.split()
    else:
        toks = list(rpn_str)
    return [TOKEN_IDS[t] for t in toks]


# ----- Signature encoding ------------------------------------------------

SIG_DIM = 4 * 2  # 4 probes × (re, im)
QUANT_INV = 1e-10  # qkey was round(z * 1e10), so divide back


_INF_BIG = 1e18  # finite stand-in for ±∞ sentinels in inf-aware sigs


def _decode_qkey_component(q) -> float:
    """Convert a qkey component to a real number. Accepts int (from regular
    qkey) and string '+inf'/'-inf' sentinels (from inf-aware qkey)."""
    if isinstance(q, str):
        if q == "+inf":
            return _INF_BIG
        if q == "-inf":
            return -_INF_BIG
        try:
            return float(q)
        except ValueError:
            return 0.0
    return float(q) * QUANT_INV


def encode_signature(sig: list[list]) -> torch.Tensor:
    """Convert qkey list-of-pairs to a float tensor of shape (SIG_DIM,)."""
    out = torch.empty(SIG_DIM, dtype=torch.float32)
    for i, (re_q, im_q) in enumerate(sig):
        re = _decode_qkey_component(re_q)
        im = _decode_qkey_component(im_q)
        out[2 * i] = math.copysign(math.log1p(abs(re)), re)
        out[2 * i + 1] = math.copysign(math.log1p(abs(im)), im)
    return out


# ----- Dataset -----------------------------------------------------------

class CorpusDataset(Dataset):
    """Loads a JSONL corpus and exposes (sig_tensor, token_id_list, K) per record."""

    def __init__(self, path: str, max_k: Optional[int] = None,
                 keep_sig_key: bool = False) -> None:
        self.records: list[tuple[torch.Tensor, list[int], int]] = []
        self.sig_keys: list[tuple] = []   # populated iff keep_sig_key
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if max_k is not None and rec["k"] > max_k:
                    continue
                sig = encode_signature(rec["signature"])
                tok_ids = tokens_to_ids(rec["rpn"])
                self.records.append((sig, tok_ids, rec["k"]))
                if keep_sig_key:
                    # Hashable key per record's target signature (raw, not encoded).
                    self.sig_keys.append(tuple(tuple(p) for p in rec["signature"]))
        self.max_k = max(r[2] for r in self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        return self.records[idx]


def collate(batch, max_seq_len: int):
    """Pad each RPN to max_seq_len with PAD; output input/target tensors."""
    B = len(batch)
    sig = torch.stack([b[0] for b in batch])         # (B, SIG_DIM)
    inputs = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    targets = torch.full((B, max_seq_len), PAD_ID, dtype=torch.long)
    for i, (_, tok_ids, _) in enumerate(batch):
        # input  = [BOS, tok1, ..., tokK]                length K+1
        # target = [tok1, ..., tokK, EOS]                length K+1
        seq_in = [BOS_ID] + tok_ids
        seq_tg = tok_ids + [EOS_ID]
        L = min(len(seq_in), max_seq_len)
        inputs[i, :L] = torch.tensor(seq_in[:L], dtype=torch.long)
        targets[i, :L] = torch.tensor(seq_tg[:L], dtype=torch.long)
    return sig, inputs, targets


# ----- Model -------------------------------------------------------------

class SigCondDecoder(nn.Module):
    """Decoder-only transformer conditioned on a target signature.

    Position 0 carries the signature embedding (one virtual token); positions
    1..T+1 carry RPN tokens. Standard causal mask; final linear layer over the
    full vocabulary.
    """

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
        self.head = nn.Linear(d_model, vocab_size)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, sig: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """
        sig:    (B, SIG_DIM)
        tokens: (B, T) long token ids including BOS at position 0
        Returns logits (B, T, vocab_size) — predictions at each token position.
        Position i predicts what comes after tokens[i].
        """
        B, T = tokens.shape
        sig_emb = self.sig_proj(sig).unsqueeze(1)             # (B, 1, D)
        tok_emb = self.tok_emb(tokens)                         # (B, T, D)
        x = torch.cat([sig_emb, tok_emb], dim=1)               # (B, T+1, D)
        T_full = x.size(1)
        pos_ids = torch.arange(T_full, device=x.device).unsqueeze(0)
        x = x + self.pos_emb(pos_ids)
        causal = torch.triu(
            torch.ones(T_full, T_full, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        x = self.layers(x, mask=causal)
        x = self.norm(x)
        logits = self.head(x)                                   # (B, T+1, V)
        # Drop the position-0 (sig-only) prediction; we want T predictions
        # aligned with input tokens[0..T-1] predicting tokens[1..T] / EOS.
        return logits[:, 1:, :]


# ----- Training ----------------------------------------------------------

@dataclass
class TrainConfig:
    corpus: str = "/tmp/corpus_a2_k13.jsonl"
    max_k: Optional[int] = None
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    batch_size: int = 256
    lr: float = 3e-4
    epochs: int = 5
    val_split: float = 0.05
    device: str = "auto"
    seed: int = 42
    out_path: str = "/tmp/transformer_v1.pt"
    stratified: bool = False  # equal weight per K-group when sampling batches
    sig_stratified: bool = False  # equal weight per (sig, K) unique pair


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(cfg: TrainConfig) -> SigCondDecoder:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    print(f"# device={device}")

    print(f"# loading corpus {cfg.corpus}")
    ds = CorpusDataset(cfg.corpus, max_k=cfg.max_k, keep_sig_key=cfg.sig_stratified)
    print(f"# {len(ds)} records, max K = {ds.max_k}")
    max_seq_len = ds.max_k + 1  # BOS + tokens

    # train/val split
    n_val = max(1, int(len(ds) * cfg.val_split))
    n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val], generator=g)
    print(f"# split train={n_train} val={n_val}")

    def make_loader(d, shuffle, sampler=None):
        nw = int(os.environ.get("DATALOADER_WORKERS", "0"))
        return DataLoader(
            d, batch_size=cfg.batch_size,
            shuffle=(shuffle and sampler is None),
            sampler=sampler,
            collate_fn=lambda b: collate(b, max_seq_len),
            num_workers=nw,
            pin_memory=(device.type != "mps"),
            persistent_workers=(nw > 0),
            prefetch_factor=(4 if nw > 0 else None),
        )

    train_sampler = None
    if cfg.sig_stratified:
        # Weight each example by 1/count[(sig, K)] so every unique (signature, K)
        # pair is sampled equally on average. This is the inverse-frequency
        # weighting that upsamples extremely rare target signatures (e.g. -x at
        # K=15 with only 1 example in 2.85M records gets ~10^5 the weight of a
        # common K=15 example). Used to test session-9 sig-imbalance hypothesis.
        from collections import Counter
        # Reconstruct (sig_key, K) per index in train_ds.
        # train_ds is a torch.utils.data.Subset; .indices maps subset → ds index.
        if hasattr(train_ds, "indices"):
            sub_idx = train_ds.indices
        else:
            sub_idx = list(range(len(train_ds)))
        train_sig_k = [(ds.sig_keys[i], ds.records[i][2]) for i in sub_idx]
        sig_k_counts = Counter(train_sig_k)
        weights = [1.0 / sig_k_counts[sk] for sk in train_sig_k]
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights, num_samples=len(train_ds), replacement=True,
        )
        # Report a small summary instead of full counter (could be huge).
        c = sig_k_counts.most_common(1)[0][1]
        rare = sum(1 for v in sig_k_counts.values() if v == 1)
        print(f"# sig-stratified sampling: {len(sig_k_counts)} unique (sig,K) pairs, "
              f"max bucket={c}, singletons={rare}")
    elif cfg.stratified:
        # Weight each example by 1/count(K) so each K-group is sampled equally on
        # average. With 251K records this typically upsamples K=3 (only 9 records)
        # to be ~30% of each batch instead of <0.001%.
        weights = []
        from collections import Counter
        k_counts = Counter(r[2] for r in train_ds)
        for _, _, k in train_ds:
            weights.append(1.0 / k_counts[k])
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights, num_samples=len(train_ds), replacement=True,
        )
        print(f"# stratified sampling: K-counts {dict(k_counts)}")

    train_loader = make_loader(train_ds, True, sampler=train_sampler)
    val_loader = make_loader(val_ds, False)

    model = SigCondDecoder(
        vocab_size=VOCAB_SIZE, d_model=cfg.d_model,
        n_layers=cfg.n_layers, n_heads=cfg.n_heads,
        max_len=max_seq_len + 1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"# model: {n_params:,} params, vocab={VOCAB_SIZE}, max_len={max_seq_len}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="mean")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        train_loss = 0.0
        n_batches = 0
        for sig, inputs, targets in train_loader:
            sig = sig.to(device); inputs = inputs.to(device); targets = targets.to(device)
            opt.zero_grad()
            logits = model(sig, inputs)                          # (B, T, V)
            loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= max(n_batches, 1)

        # validation
        model.eval()
        val_loss = 0.0; n_val_batches = 0
        correct = 0; total = 0
        with torch.no_grad():
            for sig, inputs, targets in val_loader:
                sig = sig.to(device); inputs = inputs.to(device); targets = targets.to(device)
                logits = model(sig, inputs)
                loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
                val_loss += loss.item(); n_val_batches += 1
                preds = logits.argmax(dim=-1)
                mask = (targets != PAD_ID)
                correct += ((preds == targets) & mask).sum().item()
                total += mask.sum().item()
        val_loss /= max(n_val_batches, 1)
        acc = correct / max(total, 1)
        elapsed = time.perf_counter() - t0
        print(
            f"epoch {epoch}/{cfg.epochs}  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  next_tok_acc={acc:.3f}  ({elapsed:.1f}s)"
        )

    torch.save({
        "model_state": model.state_dict(),
        "config": vars(cfg),
        "vocab": VOCAB,
        "max_seq_len": max_seq_len,
    }, cfg.out_path)
    print(f"# saved checkpoint → {cfg.out_path}")
    return model


# ----- Inference smoke test ---------------------------------------------

def sample_from(model: SigCondDecoder, sig_vec: torch.Tensor,
                device: torch.device, max_len: int = 16,
                temperature: float = 1.0) -> list[int]:
    """Greedy sample from the model conditioned on a signature."""
    model.eval()
    with torch.no_grad():
        sig = sig_vec.unsqueeze(0).to(device)
        tokens = torch.tensor([[BOS_ID]], device=device, dtype=torch.long)
        out: list[int] = []
        for _ in range(max_len):
            logits = model(sig, tokens)         # (1, T, V)
            last = logits[0, -1, :] / max(temperature, 1e-6)
            nxt = int(last.argmax().item())
            if nxt == EOS_ID or nxt == PAD_ID:
                break
            out.append(nxt)
            tokens = torch.cat(
                [tokens, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1
            )
        return out


def test_known_targets(model: SigCondDecoder, ds: CorpusDataset, device: torch.device) -> None:
    """For e, exp(x), ln(x), Sub from corpus, see what model produces."""
    from eml.canonical import default_probes, signature
    from eml.compiler import compile_formula

    targets = [
        ("e",        "E"),
        ("exp(x)",   "Exp[x]"),
        ("ln(x)",    "Log[x]"),
        ("Sub(x,y)", "Subtract[x,y]"),
    ]
    probes = default_probes(2)
    print()
    print(f"{'target':<12} {'greedy decode':<25}")
    print("-" * 50)
    for name, formula in targets:
        try:
            tree = compile_formula(formula)
            sig = signature(tree, probes)
        except Exception as e:
            print(f"{name:<12} compile-err: {e}")
            continue
        if sig is None:
            print(f"{name:<12} sig=None")
            continue
        sig_vec = encode_signature([list(p) for p in sig])
        ids = sample_from(model, sig_vec, device, max_len=ds.max_k + 1)
        rpn = " ".join(ID_TO_TOKEN.get(i, "?") for i in ids)
        print(f"{name:<12} {rpn[:30]:<30}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="/tmp/corpus_a2_k13.jsonl")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="/tmp/transformer_v1.pt")
    p.add_argument("--max-k", type=int, default=None)
    p.add_argument("--stratified", action="store_true")
    p.add_argument("--sig-stratified", action="store_true",
                   help="(sig, K)-stratified weights — upweight rare target sigs")
    args = p.parse_args()

    cfg = TrainConfig(
        corpus=args.corpus, epochs=args.epochs, batch_size=args.batch_size,
        d_model=args.d_model, n_layers=args.n_layers, lr=args.lr,
        device=args.device, out_path=args.out, max_k=args.max_k,
        stratified=args.stratified, sig_stratified=args.sig_stratified,
    )
    model = train(cfg)
    device = pick_device(args.device)
    ds = CorpusDataset(cfg.corpus, max_k=cfg.max_k)
    test_known_targets(model, ds, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
