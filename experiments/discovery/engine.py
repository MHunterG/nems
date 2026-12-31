"""Search, challenge the incumbent on fresh probes, and learn from accepted steps."""

from __future__ import annotations

import time

from .goals import validate
from .search import Budget, proposals

DEFAULT_BUDGET = Budget()


def advance(store, goal, *, budget=DEFAULT_BUDGET, seed=1, deadline=None):
    """Run one bounded search step. Save outcomes immediately, including failures."""
    t0 = time.monotonic()
    seed = (seed + store.visits(goal) * 1_000_003) % 2**63
    probe_seed = seed ^ 0xABC123
    retracted = 0

    def stopped():
        return deadline is not None and time.monotonic() >= deadline

    current = store.best(goal)
    while current is not None and not stopped():
        report = validate(goal, current["word"], probe_seed, holdout_only=True)
        if "failure" not in report:
            break
        store.retract(current, report, probe_seed)
        retracted += 1
        current = store.best(goal)
    best = current["word"] if current else goal.source
    # Periodically explore a different route from the unmodified tree.
    source = goal.source if store.visits(goal) % 5 == 4 else best
    feedback, past_seeds = store.feedback(goal)
    candidates = (
        []
        if stopped()
        else proposals(
            goal,
            source,
            seed,
            budget,
            rules=store.rulebook(goal.sem),
            library=store.library(goal.sem),
            feedback=feedback,
        )
    )
    checked = 0
    winner = None
    for p in candidates:
        if stopped() or checked >= budget.checks:
            break
        if len(p.word) >= len(best) or store.seen(goal, p.word):
            continue
        report = validate(goal, p.word, probe_seed, previous_seeds=past_seeds)
        store.record(goal, probe_seed, source, p, report)
        checked += 1
        if "failure" not in report:
            winner = p
            break
    after = winner.word if winner else best
    elapsed = time.monotonic() - t0
    store.finish(
        goal, seed, len(best), len(after), len(candidates), checked, retracted, elapsed
    )
    return {
        "name": goal.name,
        "sem": goal.sem,
        "seed": seed,
        "from_k": len(best),
        "k": len(after),
        "generated": len(candidates),
        "checked": checked,
        "retracted": retracted,
        "method": winner.method if winner else None,
        "rpn": winner.word if winner else None,
        "seconds": round(elapsed, 3),
    }
