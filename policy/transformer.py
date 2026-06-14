"""Track B-3 — TransformerPolicy backed by a checkpoint trained via
`experiments/transformer_v1.py`.

Implements the existing `policy.Policy` protocol so it plugs straight into
`search.search_symbolic` / `search.search_numeric`:

    from policy.transformer import TransformerPolicy
    target_sig = signature(target_tree, default_probes(2))
    policy = TransformerPolicy.from_checkpoint(
        "/tmp/transformer_v1.pt",
        target_signature=target_sig,
        vocab=["1", "x", "y", "E"],
    )
    result = search_symbolic(target_tree, policy, arity=2, config=cfg)

Conditioning: target signature is fixed at construction (one search = one
target). On each `next_token_probs(state)` call we serialize the partial
state's stack into RPN, prepend BOS, push through the model, take softmax of
the last position's logits, and renormalize over our search vocabulary
(masking PAD/BOS/EOS).
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Sequence

# Make sibling experiments/ importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from eml.rpn import EML_TOKEN, to_rpn
from experiments.transformer_v1 import (  # type: ignore
    BOS_ID, EOS_ID, ID_TO_TOKEN, PAD_ID, SigCondDecoder, TOKEN_IDS, VOCAB_SIZE,
    encode_signature, pick_device,
)


class TransformerPolicy:
    def __init__(
        self,
        model: SigCondDecoder,
        vocab: Sequence[str],
        target_signature,
        device: torch.device,
    ) -> None:
        if not vocab:
            raise ValueError("vocab must be non-empty")
        if EML_TOKEN not in vocab:
            raise ValueError(f"vocab must include {EML_TOKEN!r}")
        self.vocab = list(vocab)
        # Vocabulary entries that the trained model knows about
        self._known_tokens = [t for t in self.vocab if t in TOKEN_IDS]
        self._unknown_tokens = [t for t in self.vocab if t not in TOKEN_IDS]
        self.model = model
        self.device = device
        sig_list = [list(p) for p in target_signature]
        self.sig_vec = encode_signature(sig_list).unsqueeze(0).to(device)
        # diagnostics
        self.calls = 0
        self.unknown_token_warned = False

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        target_signature,
        *,
        vocab: Sequence[str] = ("1", "x", "y", "E"),
        device: str = "auto",
    ) -> "TransformerPolicy":
        dev = pick_device(device)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = ckpt["config"]
        max_seq_len = ckpt["max_seq_len"]
        model = SigCondDecoder(
            vocab_size=VOCAB_SIZE,
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            max_len=max_seq_len + 1,
        ).to(dev)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return cls(model=model, vocab=vocab, target_signature=target_signature, device=dev)

    # ----- Policy protocol --------------------------------------------------

    def next_token_probs(self, state) -> dict[str, float]:
        self.calls += 1
        ids = [BOS_ID]
        for subtree in getattr(state, "stack", ()):
            for tok in to_rpn(subtree):
                tid = TOKEN_IDS.get(tok, PAD_ID)
                ids.append(tid)
        # Clip to model's positional-embedding window (BOS counts toward it,
        # and pos_emb has slots 0..max_len). For autoregressive next-token
        # prediction, keep the last `max_len` tokens so we always have a fresh
        # BOS-equivalent start.
        max_len = getattr(self.model, "max_len", None)
        if max_len is not None and len(ids) > max_len:
            ids = [BOS_ID] + ids[-(max_len - 1):]
        toks = torch.tensor([ids], device=self.device, dtype=torch.long)
        with torch.no_grad():
            logits = self.model(self.sig_vec, toks)[0, -1, :]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        out = {t: max(probs[TOKEN_IDS[t]], 0.0) for t in self._known_tokens}
        # Vocabulary entries the model wasn't trained on (e.g. extra ops if you
        # pass an extended vocab) get a small uniform mass so search can still
        # consider them.
        if self._unknown_tokens:
            unknown_mass = 1e-3 * len(self._unknown_tokens)
            for t in self._unknown_tokens:
                out[t] = 1e-3
            if not self.unknown_token_warned:
                print(f"[TransformerPolicy] {len(self._unknown_tokens)} vocab tokens "
                      f"unseen by model, using flat 1e-3 prior: {self._unknown_tokens}",
                      file=sys.stderr)
                self.unknown_token_warned = True
        else:
            unknown_mass = 0.0
        total = sum(out.values())
        if total <= 0:
            n = len(out)
            return {t: 1.0 / n for t in out}
        return {t: v / total for t, v in out.items()}

    def next_token_probs_batch(self, states) -> list[dict[str, float]]:
        # Batched inference — one forward pass per unique prefix length is the
        # natural batching unit; for now we just iterate (still GPU-fast for
        # K≤32 sequences).
        return [self.next_token_probs(s) for s in states]
