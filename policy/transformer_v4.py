"""TransformerPolicyValue — v4 (policy+value) checkpoint loader.

Provides both policy distribution and state-value scalar predictions, so the
search loop can use a PUCT-flavored priority that favors states the value
head considers likely to lead to a target match.
"""
from __future__ import annotations

import os
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from eml.rpn import EML_TOKEN, to_rpn
from experiments.transformer_v1 import (  # type: ignore
    BOS_ID, ID_TO_TOKEN, PAD_ID, TOKEN_IDS, VOCAB_SIZE, encode_signature, pick_device,
)
from experiments.transformer_v4 import PolicyValueDecoder  # type: ignore


class TransformerPolicyValue:
    def __init__(
        self,
        model: PolicyValueDecoder,
        vocab: Sequence[str],
        target_signature,
        device: torch.device,
    ) -> None:
        if EML_TOKEN not in vocab:
            raise ValueError(f"vocab must include {EML_TOKEN!r}")
        self.vocab = list(vocab)
        self._known = [t for t in vocab if t in TOKEN_IDS]
        self._unknown = [t for t in vocab if t not in TOKEN_IDS]
        self.model = model
        self.device = device
        sig_list = [list(p) for p in target_signature]
        self.sig_vec = encode_signature(sig_list).unsqueeze(0).to(device)
        self.calls = 0
        self.value_calls = 0

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        target_signature,
        *,
        vocab: Sequence[str] = ("1", "x", "y", EML_TOKEN),
        device: str = "auto",
    ) -> "TransformerPolicyValue":
        dev = pick_device(device)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = ckpt["config"]
        max_seq_len = ckpt["max_seq_len"]
        # Use config to instantiate, but PolicyValueDecoder defaults to 128/4/4.
        model = PolicyValueDecoder(
            vocab_size=VOCAB_SIZE, d_model=128, n_layers=4, n_heads=4,
            max_len=max_seq_len + 1,
        ).to(dev)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return cls(model=model, vocab=vocab, target_signature=target_signature, device=dev)

    def _state_to_tokens(self, state) -> torch.Tensor:
        ids = [BOS_ID]
        for sub in getattr(state, "stack", ()):
            for tok in to_rpn(sub):
                ids.append(TOKEN_IDS.get(tok, PAD_ID))
        max_len = getattr(self.model, "max_len", None)
        if max_len is not None and len(ids) > max_len:
            ids = [BOS_ID] + ids[-(max_len - 1):]
        return torch.tensor([ids], device=self.device, dtype=torch.long)

    def next_token_probs(self, state) -> dict[str, float]:
        self.calls += 1
        toks = self._state_to_tokens(state)
        with torch.no_grad():
            policy_logits, _ = self.model(self.sig_vec, toks)
            probs = torch.softmax(policy_logits[0, -1, :], dim=-1).cpu().tolist()
        out = {t: max(probs[TOKEN_IDS[t]], 0.0) for t in self._known}
        for t in self._unknown:
            out[t] = 1e-3
        total = sum(out.values())
        if total <= 0:
            n = len(out)
            return {t: 1.0 / n for t in out}
        return {t: v / total for t, v in out.items()}

    def state_value(self, state) -> float:
        """Returns sigmoid-of-value-logit ∈ (0, 1) — model's estimated
        probability that this state leads to a target match."""
        self.value_calls += 1
        toks = self._state_to_tokens(state)
        with torch.no_grad():
            _, value_logit = self.model(self.sig_vec, toks)
            return float(torch.sigmoid(value_logit).item())

    def next_token_probs_batch(self, states) -> list[dict[str, float]]:
        return [self.next_token_probs(s) for s in states]
