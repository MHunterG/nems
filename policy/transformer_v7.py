"""TransformerPolicy v7 — wraps an IO-conditioned v7 model for search.

Same Policy protocol as v1/v6 (next_token_probs(state)), but condition is
computed from the target_tree via on-the-fly evaluation at N random points
rather than from a fixed 4-probe signature.
"""
from __future__ import annotations

import os
import random
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from eml.rpn import EML_TOKEN, to_rpn
from eml.tree import Node
from experiments.transformer_v7 import (   # type: ignore
    BOS_ID, PAD_ID, TOKEN_IDS, VOCAB_SIZE, IOConditionedDecoder,
    encode_io_pairs, evaluate_tree_at, sample_complex_point, pick_device,
)


class TransformerIOPolicy:
    def __init__(
        self,
        model: IOConditionedDecoder,
        vocab: Sequence[str],
        target_tree: Node,
        device: torch.device,
        n_io: int = 32,
        x_range: float = 2.0,
        seed: int = 0,
    ) -> None:
        if EML_TOKEN not in vocab:
            raise ValueError(f"vocab must include {EML_TOKEN!r}")
        self.vocab = list(vocab)
        self._known = [t for t in vocab if t in TOKEN_IDS]
        self._unknown = [t for t in vocab if t not in TOKEN_IDS]
        self.model = model
        self.device = device
        self.n_io = n_io
        self.x_range = x_range
        # Pre-compute IO tensor for target — sampled once, reused
        rng = random.Random(seed)
        ios = []
        attempts = 0
        while len(ios) < n_io and attempts < n_io * 4:
            x = sample_complex_point(rng, x_range=x_range)
            y = sample_complex_point(rng, x_range=x_range)
            v = evaluate_tree_at(target_tree, x, y)
            if v is not None and abs(v.real) < 1e10 and abs(v.imag) < 1e10:
                ios.append((x, y, v))
            attempts += 1
        # Pad if needed
        while len(ios) < n_io:
            ios.append(ios[-1] if ios else (0.5+0j, 0.5+0j, 0.5+0j))
        self.io_tensor = encode_io_pairs(ios).unsqueeze(0).to(device)  # (1, N, 6)
        self.calls = 0
        self.unknown_warned = False

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        target_tree: Node,
        *,
        vocab: Sequence[str] = ("1", "x", "y", EML_TOKEN),
        device: str = "auto",
        n_io: int = 32,
        x_range: float = 2.0,
        seed: int = 0,
    ) -> "TransformerIOPolicy":
        dev = pick_device(device)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        max_seq_len = ckpt["max_seq_len"]
        cfg = ckpt["config"]
        model = IOConditionedDecoder(
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 4),
            n_heads=cfg.get("n_heads", 4),
            max_len=max_seq_len,
        ).to(dev)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return cls(model=model, vocab=vocab, target_tree=target_tree,
                   device=dev, n_io=n_io, x_range=x_range, seed=seed)

    def next_token_probs(self, state) -> dict[str, float]:
        self.calls += 1
        ids = [BOS_ID]
        for subtree in getattr(state, "stack", ()):
            for tok in to_rpn(subtree):
                ids.append(TOKEN_IDS.get(tok, PAD_ID))
        max_len = self.model.max_len
        if len(ids) > max_len:
            ids = [BOS_ID] + ids[-(max_len - 1):]
        toks = torch.tensor([ids], device=self.device, dtype=torch.long)
        with torch.no_grad():
            logits = self.model(self.io_tensor, toks)[0, -1, :]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        out = {t: max(probs[TOKEN_IDS[t]], 0.0) for t in self._known}
        for t in self._unknown:
            out[t] = 1e-3
        total = sum(out.values())
        if total <= 0:
            n = len(out)
            return {t: 1.0 / n for t in out}
        return {t: v / total for t, v in out.items()}
