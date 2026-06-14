"""Best-first search over EML RPN-prefix space.

Implements the algorithm sketched in the project plan:

* state = stack of completed subtrees + cumulative log-prob
* priority = -log_prob / size**alpha   (length-normalized; NMT trick)
* expand state by appending one RPN token (terminal pushes 1, EML pops 2 push 1)
* dedup *partial states* by tuple-of-subtree-signatures  -- main search-space win
* dedup *complete trees* by numeric signature
* anytime: keep best-so-far, return on timeout

Two task modes:
    symbolic — target is a known formula; success = signature match.
    numeric  — target is an (xs, ys) dataset; success = MSE below tolerance.

The signature mechanism is shared with eml.canonical (numeric quantization at
fixed transcendental probes; Schanuel-conjecture-justified).
"""
from __future__ import annotations
import heapq
import itertools
import math
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

from eml.canonical import (
    Probes,
    Signature,
    default_probes,
    signature,
)
from eml.numeric import evaluate_batch
from eml.ops import OP_ARITY, arity_of
from eml.rpn import EML_TOKEN, to_rpn_str
from eml.tree import Const, Eml, Node, Op, Var, depth as node_depth
from policy import Policy


# ----- Search state -------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SearchState:
    """A partial RPN program represented by the stack of completed subtrees.

    We dedup partial states by the tuple of subtree signatures (semantic
    equivalence under the same probes). Two states with equivalent stacks have
    equivalent futures, so keeping one is sufficient.
    """
    stack: tuple[Node, ...]
    log_prob: float
    size: int  # cumulative RPN-token count (sum of sub-tree sizes)
    deepest: int  # max(node_depth) among stack elements

    @staticmethod
    def empty() -> "SearchState":
        return SearchState(stack=(), log_prob=0.0, size=0, deepest=0)

    @property
    def stack_height(self) -> int:
        return len(self.stack)

    @property
    def is_complete(self) -> bool:
        return len(self.stack) == 1

    def root(self) -> Node:
        if len(self.stack) != 1:
            raise ValueError("stack must have exactly one tree to read root")
        return self.stack[0]

    def push_terminal(self, leaf: Node, log_p: float) -> "SearchState":
        return SearchState(
            stack=self.stack + (leaf,),
            log_prob=self.log_prob + log_p,
            size=self.size + 1,
            deepest=max(self.deepest, 0),
        )

    def apply_eml(self, log_p: float) -> "SearchState":
        if len(self.stack) < 2:
            raise ValueError("apply_eml requires stack height >= 2")
        l = self.stack[-2]
        r = self.stack[-1]
        new_node = Eml(l, r)
        new_d = node_depth(new_node)
        rest_max = 0
        for n in self.stack[:-2]:
            d = node_depth(n)
            if d > rest_max:
                rest_max = d
        return SearchState(
            stack=self.stack[:-2] + (new_node,),
            log_prob=self.log_prob + log_p,
            size=self.size + 1,
            deepest=max(rest_max, new_d),
        )

    def apply_op(self, name: str, arity: int, log_p: float) -> "SearchState":
        """Pop `arity` items, push Op(name, args). Used for extended-vocab ops."""
        if len(self.stack) < arity:
            raise ValueError(f"apply_op {name!r} needs stack height >= {arity}")
        args = self.stack[-arity:]
        new_node = Op(name, args)
        new_d = node_depth(new_node)
        rest_max = 0
        for n in self.stack[: len(self.stack) - arity]:
            d = node_depth(n)
            if d > rest_max:
                rest_max = d
        return SearchState(
            stack=self.stack[: len(self.stack) - arity] + (new_node,),
            log_prob=self.log_prob + log_p,
            size=self.size + 1,
            deepest=max(rest_max, new_d),
        )


# ----- Public API ---------------------------------------------------------

@dataclass(frozen=True)
class SearchConfig:
    max_depth: int = 7
    max_size: int = 31
    timeout_sec: float = 60.0
    beam_width: int = 100_000
    length_alpha: float = 0.7
    quick_check_points: int = 10
    mse_tolerance: float = 1e-10
    dedup_partial_states: bool = True   # subtree-signature dedup of partial states
    expand_batch: int = 1               # states per policy call; raise for LLM policy
    # Extended vocab makes the heap 5-10× wider than pure EML. Trim only when
    # heap grows past `trim_factor × beam_width` to avoid prematurely pruning
    # paths that still need to be expanded.
    trim_factor: int = 10


@dataclass
class SearchResult:
    found: bool
    tree: Optional[Node]
    rpn: Optional[str]
    elapsed_sec: float
    nodes_expanded: int            # states popped from heap
    complete_evaluated: int        # complete trees evaluated against the target
    states_pushed: int = 0         # states pushed to heap (after dedup)
    states_dropped_dedup: int = 0  # states dropped because state-key already seen
    sig_cache_hits: int = 0
    sig_cache_size: int = 0
    best_mse: float = math.inf
    reason: str = "exhausted"      # "found" | "timeout" | "exhausted"


# ----- Symbolic mode ------------------------------------------------------

def search_symbolic(
    target: Node,
    policy: Policy,
    *,
    arity: Optional[int] = None,
    config: SearchConfig = SearchConfig(),
    probes: Optional[Probes] = None,
) -> SearchResult:
    """Find any EML tree numerically equivalent to `target` (signature match)."""
    if probes is None:
        if arity is None:
            arity = max(len(_collect_vars(target)), 1)
        # Constants (arity=0) get arity-1 probes so we have a richer signature
        # for partial-state dedup.
        probe_arity = arity if arity in (1, 2) else 1
        probes = default_probes(probe_arity)
    target_sig = signature(target, probes)
    if target_sig is None:
        return SearchResult(
            found=False, tree=None, rpn=None,
            elapsed_sec=0.0, nodes_expanded=0, complete_evaluated=0,
            reason="target_signature_undefined",
        )

    def is_match(tree: Node, sig: Optional[Signature]) -> tuple[bool, float]:
        if sig is None:
            return False, math.inf
        return sig == target_sig, 0.0 if sig == target_sig else 1.0

    return _run_search(policy, config, probes=probes, is_match=is_match)


# ----- Numeric mode -------------------------------------------------------

def search_numeric(
    xs: Sequence[Mapping[str, complex]],
    ys: Sequence[complex],
    policy: Policy,
    *,
    config: SearchConfig = SearchConfig(),
    probes: Optional[Probes] = None,
) -> SearchResult:
    """Find a tree whose values on `xs` are close to `ys` (MSE < tolerance)."""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    if not xs:
        raise ValueError("dataset must be non-empty")

    quick_n = min(config.quick_check_points, len(xs))
    xs_quick = list(xs[:quick_n])
    ys_quick = list(ys[:quick_n])

    # For partial-state dedup we need a small fixed probe set. Reuse the
    # first quick_check_points dataset points so dedup uses task-relevant inputs.
    if probes is None:
        probes = xs_quick

    def is_match(tree: Node, _sig: Optional[Signature]) -> tuple[bool, float]:
        vals_q = evaluate_batch(tree, list(xs_quick))
        if vals_q is None:
            return False, math.inf
        qmse = sum(abs(v - y) ** 2 for v, y in zip(vals_q, ys_quick)) / quick_n
        if qmse > 1e-3:
            return False, qmse
        vals = evaluate_batch(tree, list(xs))
        if vals is None:
            return False, math.inf
        mse = sum(abs(v - y) ** 2 for v, y in zip(vals, ys)) / len(ys)
        return mse < config.mse_tolerance, mse

    return _run_search(policy, config, probes=probes, is_match=is_match)


# ----- Core search loop ---------------------------------------------------

def _run_search(
    policy: Policy,
    config: SearchConfig,
    *,
    probes: Probes,
    is_match: Callable[[Node, Optional[Signature]], tuple[bool, float]],
) -> SearchResult:
    counter = itertools.count()
    seen_complete: set[Signature] = set()
    seen_partial: set[tuple[Optional[Signature], ...]] = set()
    sig_cache: dict[Node, Optional[Signature]] = {}
    sig_hits = 0

    eml_tok = EML_TOKEN
    vocab = list(policy.vocab)
    if eml_tok not in vocab:
        raise ValueError(f"policy vocab must contain {eml_tok!r}; got {vocab!r}")

    # Precompute terminal nodes and their signatures once. Terminals are
    # vocab entries that are neither the EML token nor an extended op.
    terminal_node: dict[str, Node] = {}
    terminal_sig: dict[str, Optional[Signature]] = {}
    for tok in vocab:
        if tok == eml_tok or tok in OP_ARITY:
            continue
        node = Var(tok) if tok in _VAR_NAMES else Const(tok)
        terminal_node[tok] = node
        s = signature(node, probes)
        sig_cache[node] = s
        terminal_sig[tok] = s

    def get_sig(n: Node) -> Optional[Signature]:
        nonlocal sig_hits
        cached = sig_cache.get(n, _SENTINEL)
        if cached is not _SENTINEL:
            sig_hits += 1
            return cached
        s = signature(n, probes)
        sig_cache[n] = s
        return s

    nodes_expanded = 0
    complete_evaluated = 0
    states_pushed = 0
    states_dropped = 0
    best_mse = math.inf
    best_tree: Optional[Node] = None
    start = time.perf_counter()

    # Heap entry layout: (priority, counter, state, sig_tuple)
    # sig_tuple mirrors state.stack — sig_tuple[i] = signature of state.stack[i].
    # Inherited from parent state via slice/concat, so we never recompute the
    # whole tuple from scratch.
    initial = SearchState.empty()
    initial_key: tuple[Optional[Signature], ...] = ()
    if config.dedup_partial_states:
        seen_partial.add(initial_key)
    heap: list[tuple[float, int, SearchState, tuple]] = []
    heapq.heappush(heap, (0.0, next(counter), initial, initial_key))
    states_pushed += 1

    timeout = config.timeout_sec
    alpha = config.length_alpha
    dedup = config.dedup_partial_states

    def _terminate(reason: str) -> SearchResult:
        return SearchResult(
            found=(reason == "found"),
            tree=best_tree,
            rpn=to_rpn_str(best_tree) if best_tree is not None else None,
            elapsed_sec=time.perf_counter() - start,
            nodes_expanded=nodes_expanded,
            complete_evaluated=complete_evaluated,
            states_pushed=states_pushed,
            states_dropped_dedup=states_dropped,
            sig_cache_hits=sig_hits,
            sig_cache_size=len(sig_cache),
            best_mse=best_mse,
            reason=reason,
        )

    # Batch-aware policy interface: prefer next_token_probs_batch when the
    # policy supports batching (LLMPolicy does). Falls back to N single calls.
    has_batch_iface = hasattr(policy, "next_token_probs_batch")
    expand_batch = max(1, config.expand_batch)

    def _batch_predict(states_to_query):
        if has_batch_iface and len(states_to_query) > 1:
            return policy.next_token_probs_batch(states_to_query)
        return [policy.next_token_probs(s) for s in states_to_query]

    while heap:
        if time.perf_counter() - start > timeout:
            return _terminate("timeout")

        # Pop up to `expand_batch` states. Score complete ones inline (this
        # may terminate on a match), defer the rest for a single batched
        # policy call so API-bound LLM policies aren't bottlenecked by RTT.
        popped: list[tuple[SearchState, tuple]] = []
        for _ in range(expand_batch):
            if not heap:
                break
            _, _, state, sig_tuple = heapq.heappop(heap)
            nodes_expanded += 1

            if state.is_complete:
                tree = state.root()
                sig = sig_tuple[0]
                already_seen = sig is not None and sig in seen_complete
                if not already_seen:
                    if sig is not None:
                        seen_complete.add(sig)
                    complete_evaluated += 1
                    matched, mse = is_match(tree, sig)
                    if mse < best_mse:
                        best_mse = mse
                        best_tree = tree
                    if matched:
                        return _terminate("found")

            if state.size >= config.max_size:
                continue
            popped.append((state, sig_tuple))

        if not popped:
            continue

        states_only = [s for s, _ in popped]
        prob_dists = _batch_predict(states_only)

        for (state, sig_tuple), probs in zip(popped, prob_dists):
            for tok, p in probs.items():
                if p <= 0.0:
                    continue
                log_p = math.log(p)
                if tok == eml_tok:
                    if state.stack_height < 2:
                        continue
                    new_state = state.apply_eml(log_p)
                    if new_state.deepest > config.max_depth:
                        continue
                    new_subtree = new_state.stack[-1]
                    new_sig = get_sig(new_subtree)
                    new_sig_tuple = sig_tuple[:-2] + (new_sig,)
                elif tok in OP_ARITY:
                    ar = arity_of(tok)
                    if state.stack_height < ar:
                        continue
                    new_state = state.apply_op(tok, ar, log_p)
                    if new_state.deepest > config.max_depth:
                        continue
                    new_subtree = new_state.stack[-1]
                    new_sig = get_sig(new_subtree)
                    new_sig_tuple = sig_tuple[:-ar] + (new_sig,) if ar > 0 else sig_tuple + (new_sig,)
                else:
                    leaf = terminal_node[tok]
                    new_state = state.push_terminal(leaf, log_p)
                    new_sig_tuple = sig_tuple + (terminal_sig[tok],)

                if new_state.size > config.max_size:
                    continue

                if dedup:
                    if new_sig_tuple in seen_partial:
                        states_dropped += 1
                        continue
                    seen_partial.add(new_sig_tuple)

                length = max(new_state.size, 1)
                priority = -new_state.log_prob / (length ** alpha)
                heapq.heappush(heap, (priority, next(counter), new_state, new_sig_tuple))
                states_pushed += 1

        if len(heap) > config.beam_width * config.trim_factor:
            heap = heapq.nsmallest(config.beam_width, heap)
            heapq.heapify(heap)

    return _terminate("exhausted")


_VAR_NAMES = frozenset({"x", "y", "z", "u", "v", "w"})
_SENTINEL = object()


def _collect_vars(node: Node) -> set[str]:
    if isinstance(node, Var):
        return {node.name}
    if isinstance(node, Eml):
        return _collect_vars(node.left) | _collect_vars(node.right)
    return set()
