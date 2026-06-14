"""Real MCTS for pure-EML symbolic synthesis (AlphaZero-style).

Each MCTSNode carries (state, children, N, W, P). At every "move" in self-play
we run N simulations from the current state:
  1. SELECT: traverse via PUCT until an unexpanded leaf
  2. EXPAND: query model for policy + value; create children with priors
  3. BACKUP: propagate leaf value up to root, updating N and W

The IMPROVED policy at the root (visit-count distribution) becomes the
training target for the policy head — better than the raw model output
because it incorporates lookahead.

Value cache: identical states recur often (different paths lead to same
syntactic state). We memoize policy+value queries by state hash.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from eml.canonical import default_probes, signature
from eml.rpn import EML_TOKEN, to_rpn
from eml.tree import Const, Eml, Node, Var, depth as node_depth
from search.search import SearchState

VOCAB = ["1", "x", "y", EML_TOKEN]
VAR_NAMES = {"x", "y", "z"}


# ----- MCTS Node ---------------------------------------------------------

class MCTSNode:
    __slots__ = ("state", "parent", "action", "children", "N", "W", "P",
                 "is_expanded", "is_terminal", "_state_key")

    def __init__(self, state: SearchState, parent: Optional["MCTSNode"] = None,
                 action: Optional[str] = None, prior: float = 0.0) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.children: dict[str, MCTSNode] = {}
        self.N = 0
        self.W = 0.0
        self.P = prior
        self.is_expanded = False
        self.is_terminal = False
        self._state_key = None

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N > 0 else 0.0

    def ucb_score(self, c_puct: float) -> float:
        if self.parent is None or self.parent.N == 0:
            return self.Q
        return self.Q + c_puct * self.P * math.sqrt(self.parent.N) / (1 + self.N)

    def state_hash(self) -> tuple:
        if self._state_key is None:
            # Hash by syntactic stack — fast and unique per RPN prefix.
            self._state_key = tuple(self._tree_id(t) for t in self.state.stack)
        return self._state_key

    @staticmethod
    def _tree_id(node: Node) -> tuple:
        if isinstance(node, Const):
            return ("c", node.value)
        if isinstance(node, Var):
            return ("v", node.name)
        if isinstance(node, Eml):
            return ("E", MCTSNode._tree_id(node.left), MCTSNode._tree_id(node.right))
        return ("?",)


# ----- Action / state helpers -------------------------------------------

def apply_action(state: SearchState, token: str) -> Optional[SearchState]:
    if token == EML_TOKEN:
        if state.stack_height < 2:
            return None
        return state.apply_eml(log_p=0.0)
    leaf: Node = Var(token) if token in VAR_NAMES else Const(token)
    return state.push_terminal(leaf, log_p=0.0)


# ----- Network query interface (model wrapper) -------------------------

class NetworkQueryCache:
    """Caches (state_key) -> (policy_dict, value) to avoid duplicate model calls."""

    def __init__(self, model_query_fn: Callable, max_size: int = 200_000) -> None:
        self.fn = model_query_fn
        self.cache: dict[tuple, tuple[dict[str, float], float]] = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0

    def __call__(self, state: SearchState, key: tuple) -> tuple[dict[str, float], float]:
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        result = self.fn(state)
        if len(self.cache) < self.max_size:
            self.cache[key] = result
        return result


# ----- MCTS core: select / expand / backup ------------------------------

def select_leaf(root: MCTSNode, c_puct: float) -> MCTSNode:
    node = root
    while node.is_expanded and not node.is_terminal and node.children:
        node = max(node.children.values(), key=lambda c: c.ucb_score(c_puct))
    return node


def expand_node(
    node: MCTSNode,
    network_query: NetworkQueryCache,
    target_sig,
    max_size: int,
    max_depth: int,
) -> float:
    """Expand node by querying network. Returns the value to backup."""
    # Terminal checks
    if node.state.is_complete:
        sig = signature(node.state.root())
        if sig is not None and sig == target_sig:
            node.is_terminal = True
            return 1.0
    if node.state.size >= max_size:
        node.is_terminal = True
        return 0.0

    # Query network
    state_key = node.state_hash()
    policy_dist, value = network_query(node.state, state_key)

    # Expand: create children with priors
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

    # Auxiliary: if node is COMPLETE but didn't match, treat value as 0 (still
    # allow extension via children but not high-Q for being there).
    if node.state.is_complete:
        return 0.0
    return value


def backup(node: MCTSNode, value: float) -> None:
    while node is not None:
        node.N += 1
        node.W += value
        node = node.parent


def mcts_simulate(
    root: MCTSNode,
    network_query: NetworkQueryCache,
    target_sig,
    *,
    max_size: int,
    max_depth: int,
    n_sims: int,
    c_puct: float,
) -> None:
    """Run N MCTS simulations from root."""
    for _ in range(n_sims):
        leaf = select_leaf(root, c_puct)
        if leaf.is_terminal:
            # Terminal node — its W already encodes outcome; backup that value
            value = leaf.W / max(leaf.N, 1) if leaf.N > 0 else 0.0
            backup(leaf, value)
        else:
            value = expand_node(leaf, network_query, target_sig, max_size, max_depth)
            backup(leaf, value)


def mcts_action_distribution(root: MCTSNode, temperature: float = 1.0) -> dict[str, float]:
    """Return visit-count-based probability over actions."""
    if not root.children:
        return {}
    visits = {a: c.N for a, c in root.children.items()}
    if temperature <= 1e-3:
        # Argmax
        best = max(visits, key=visits.get)
        return {a: 1.0 if a == best else 0.0 for a in visits}
    counts = {a: max(v, 0) ** (1.0 / temperature) for a, v in visits.items()}
    total = sum(counts.values())
    if total <= 0:
        n = len(counts)
        return {a: 1.0 / n for a in counts}
    return {a: c / total for a, c in counts.items()}


def mcts_select_action(action_probs: dict[str, float], rng: random.Random) -> str:
    items = list(action_probs.items())
    actions = [a for a, _ in items]
    weights = [p for _, p in items]
    return rng.choices(actions, weights=weights, k=1)[0]


# ----- One self-play game (synthesis episode) ---------------------------

@dataclass
class SelfPlayStep:
    state: SearchState
    target_sig: tuple
    action_distribution: dict[str, float]


@dataclass
class SelfPlayResult:
    steps: list[SelfPlayStep] = field(default_factory=list)
    found: bool = False
    final_tree: Optional[Node] = None
    n_moves: int = 0


def play_episode(
    target_tree: Node,
    target_sig,
    network_query: NetworkQueryCache,
    *,
    max_size: int,
    max_depth: int = 12,
    n_sims_per_move: int = 50,
    c_puct: float = 1.5,
    temperature: float = 1.0,
    rng: Optional[random.Random] = None,
) -> SelfPlayResult:
    rng = rng or random.Random()
    state = SearchState.empty()
    result = SelfPlayResult()

    for move_idx in range(max_size):
        # Check immediate completion
        if state.is_complete:
            sig = signature(state.root())
            if sig is not None and sig == target_sig:
                result.found = True
                result.final_tree = state.root()
                result.n_moves = move_idx
                return result
        if state.size >= max_size:
            break

        # MCTS on root = current state
        root = MCTSNode(state)
        mcts_simulate(
            root, network_query, target_sig,
            max_size=max_size, max_depth=max_depth,
            n_sims=n_sims_per_move, c_puct=c_puct,
        )
        action_probs = mcts_action_distribution(root, temperature=temperature)
        if not action_probs:
            break
        # Record step: state + improved policy
        result.steps.append(SelfPlayStep(
            state=state,
            target_sig=target_sig,
            action_distribution=action_probs,
        ))
        action = mcts_select_action(action_probs, rng)
        new_state = apply_action(state, action)
        if new_state is None:
            break
        state = new_state

    # final check
    if state.is_complete:
        sig = signature(state.root())
        if sig is not None and sig == target_sig:
            result.found = True
            result.final_tree = state.root()
    result.n_moves = len(result.steps)
    return result
