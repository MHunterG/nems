"""Policy interfaces for neural-guided EML search.

A Policy maps a partial-tree state to a probability distribution over the next RPN
token from the configured vocabulary. The search loop applies validity masking
(EML token requires stack height >= 2) on top of the policy's distribution.
"""
from __future__ import annotations
from typing import Mapping, Protocol, Sequence


class Policy(Protocol):
    vocab: Sequence[str]

    def next_token_probs(self, state: "SearchState") -> Mapping[str, float]:  # noqa: F821
        ...


class UniformPolicy:
    """Phase 3 baseline: uniform distribution over the configured vocabulary."""

    def __init__(self, vocab: Sequence[str]) -> None:
        if not vocab:
            raise ValueError("vocab must be non-empty")
        self.vocab = list(vocab)
        self._p = 1.0 / len(self.vocab)

    def next_token_probs(self, state) -> dict[str, float]:
        return {t: self._p for t in self.vocab}
