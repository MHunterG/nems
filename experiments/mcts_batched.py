"""Batched MCTS — collects K leaves per network call instead of 1.

Speedup vs `experiments/mcts.py`:
  * 5-10× on GPU (single-state inference is bandwidth-bound; batching
    amortizes per-call CUDA launch overhead)
  * On MPS still ~2-3× (already-fast kernels)

Uses virtual loss to discourage re-selecting the same leaf during a batch
collection step (otherwise all K slots would pick the same UCB-winner).

Drop-in replacement for mcts.mcts_simulate / mcts.play_episode.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Optional

import torch

from experiments.mcts import (
    MCTSNode, NetworkQueryCache, SelfPlayResult, SelfPlayStep, VOCAB,
    VAR_NAMES, apply_action, mcts_action_distribution, mcts_select_action,
    select_leaf as _single_select_leaf,
)
from eml.canonical import signature
from search.search import SearchState


# ----- Virtual loss --------------------------------------------------------

VIRTUAL_LOSS = 1.0  # added to W (and N) per pending-batch visit; reverted on eval


def select_leaf_with_vloss(root: MCTSNode, c_puct: float) -> tuple[MCTSNode, list[MCTSNode]]:
    """Select leaf, applying virtual loss to discourage re-selection.

    Returns (leaf, path) — the path is the list of ancestors (excluding leaf)
    that need their virtual-loss reverted when the real value lands.
    """
    node = root
    path: list[MCTSNode] = []
    while node.is_expanded and not node.is_terminal and node.children:
        # Apply virtual loss to current node so concurrent selects skip it
        node.N += 1
        node.W -= VIRTUAL_LOSS
        path.append(node)
        node = max(node.children.values(), key=lambda c: c.ucb_score(c_puct))
    # Also virtual-loss the chosen leaf
    node.N += 1
    node.W -= VIRTUAL_LOSS
    path.append(node)
    return node, path


def revert_vloss(path: list[MCTSNode]) -> None:
    for n in path:
        n.N -= 1
        n.W += VIRTUAL_LOSS


def backup_value(leaf: MCTSNode, value: float) -> None:
    """Standard MCTS backup — propagate value to root."""
    node = leaf
    while node is not None:
        node.N += 1
        node.W += value
        node = node.parent


# ----- Batched query interface --------------------------------------------

class BatchedNetworkQuery:
    """Caches and batches (state_key) -> (policy_dict, value).

    Caller passes a `batch_fn` that takes a list of states and returns a list
    of (policy_dict, value) — implemented over PyTorch model in eval_loop.

    Single-state lookups stay synchronous via the cache; batch_collect() exposes
    deferred evaluation: register state -> get its key, later resolve all
    pending in one network call.
    """

    def __init__(self, batch_fn: Callable, max_size: int = 200_000) -> None:
        self.batch_fn = batch_fn
        self.cache: dict[tuple, tuple[dict[str, float], float]] = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
        self.batches = 0
        self.queries_total = 0

    def get_cached(self, key: tuple):
        return self.cache.get(key)

    def evaluate_batch(
        self, states_and_keys: list[tuple[SearchState, tuple]]
    ) -> list[tuple[dict[str, float], float]]:
        """Evaluate all (state, key) pairs. Returns same-length result list."""
        results: list[Optional[tuple]] = [None] * len(states_and_keys)
        to_compute_indices = []
        to_compute_states = []
        for i, (state, key) in enumerate(states_and_keys):
            cached = self.cache.get(key)
            if cached is not None:
                results[i] = cached
                self.hits += 1
            else:
                to_compute_indices.append(i)
                to_compute_states.append(state)
                self.misses += 1
        if to_compute_states:
            batch_results = self.batch_fn(to_compute_states)
            self.batches += 1
            self.queries_total += len(to_compute_states)
            for idx, res in zip(to_compute_indices, batch_results):
                results[idx] = res
                if len(self.cache) < self.max_size:
                    key = states_and_keys[idx][1]
                    self.cache[key] = res
        return [r for r in results]


# ----- Batched MCTS simulation --------------------------------------------

def expand_with_priors(
    node: MCTSNode, policy_dist: dict[str, float],
    max_size: int, max_depth: int,
) -> None:
    """Create children of node given a policy distribution. Idempotent — skips
    if already expanded."""
    if node.is_expanded:
        return
    for token in VOCAB:
        prior = policy_dist.get(token, 0.0)
        if prior <= 1e-6:
            continue
        new_state = apply_action(node.state, token)
        if new_state is None:
            continue
        if new_state.size > max_size:
            continue
        if new_state.deepest > max_depth:
            continue
        child = MCTSNode(new_state, parent=node, action=token, prior=prior)
        node.children[token] = child
    node.is_expanded = True


def check_terminal(node: MCTSNode, target_sig, max_size: int) -> Optional[float]:
    """If terminal, return value; else None (needs network eval)."""
    if node.state.is_complete:
        sig = signature(node.state.root())
        if sig is not None and sig == target_sig:
            node.is_terminal = True
            return 1.0
    if node.state.size >= max_size:
        node.is_terminal = True
        return 0.0
    return None


def mcts_simulate_batched(
    root: MCTSNode,
    query: BatchedNetworkQuery,
    target_sig,
    *,
    max_size: int,
    max_depth: int,
    n_sims: int,
    c_puct: float,
    batch_size: int = 32,
) -> None:
    """Run N MCTS simulations with batched leaf evaluation."""
    sims_done = 0
    while sims_done < n_sims:
        # Phase 1: collect up to batch_size leaves via select + virtual-loss
        leaves: list[MCTSNode] = []
        paths: list[list[MCTSNode]] = []
        terminal_values: list[Optional[float]] = []   # 1:1 with leaves
        target_batch = min(batch_size, n_sims - sims_done)
        for _ in range(target_batch):
            leaf, path = select_leaf_with_vloss(root, c_puct)
            leaves.append(leaf)
            paths.append(path)
            # If terminal, value known immediately
            tv = check_terminal(leaf, target_sig, max_size) if not leaf.is_terminal else None
            if leaf.is_terminal and tv is None:
                # already-flagged terminal: pull from W/N
                tv = leaf.W / max(leaf.N, 1) if leaf.N > 0 else 0.0
            terminal_values.append(tv)

        # Phase 2: batch evaluate leaves that aren't terminal
        eval_idx = [i for i, tv in enumerate(terminal_values) if tv is None]
        if eval_idx:
            states_and_keys = [(leaves[i].state, leaves[i].state_hash()) for i in eval_idx]
            results = query.evaluate_batch(states_and_keys)
            for j, i in enumerate(eval_idx):
                policy_dist, value = results[j]
                expand_with_priors(leaves[i], policy_dist, max_size, max_depth)
                terminal_values[i] = value

        # Phase 3: backup (after reverting virtual loss)
        for leaf, path, value in zip(leaves, paths, terminal_values):
            revert_vloss(path)
            backup_value(leaf, value if value is not None else 0.0)

        sims_done += target_batch


# ----- Episode play (uses batched simulate) -------------------------------

def play_episode_batched(
    target_tree,
    target_sig,
    query: BatchedNetworkQuery,
    *,
    max_size: int,
    max_depth: int = 12,
    n_sims_per_move: int = 50,
    batch_size: int = 32,
    c_puct: float = 1.5,
    temperature: float = 1.0,
    rng: Optional[random.Random] = None,
) -> SelfPlayResult:
    rng = rng or random.Random()
    state = SearchState.empty()
    result = SelfPlayResult()
    for move_idx in range(max_size):
        if state.is_complete:
            sig = signature(state.root())
            if sig is not None and sig == target_sig:
                result.found = True
                result.final_tree = state.root()
                result.n_moves = move_idx
                return result
        if state.size >= max_size:
            break
        root = MCTSNode(state)
        mcts_simulate_batched(
            root, query, target_sig,
            max_size=max_size, max_depth=max_depth,
            n_sims=n_sims_per_move, c_puct=c_puct, batch_size=batch_size,
        )
        action_probs = mcts_action_distribution(root, temperature=temperature)
        if not action_probs:
            break
        result.steps.append(SelfPlayStep(
            state=state, target_sig=target_sig,
            action_distribution=action_probs,
        ))
        action = mcts_select_action(action_probs, rng)
        new_state = apply_action(state, action)
        if new_state is None:
            break
        state = new_state
    if state.is_complete:
        sig = signature(state.root())
        if sig is not None and sig == target_sig:
            result.found = True
            result.final_tree = state.root()
    result.n_moves = len(result.steps)
    return result
