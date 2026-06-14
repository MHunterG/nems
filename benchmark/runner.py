"""Run the search against benchmark targets and print a summary table.

Usage:
    python -m benchmark.runner --tier EASY --timeout 5
    python -m benchmark.runner --target exp_x --max-depth 3
    python -m benchmark.runner --tier MEDIUM --timeout 30 --policy uniform
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional

from eml.compiler import compile_formula
from eml.ops import TIER_BASIC, TIER_TRIG, TIER_ALL, vocab_for
from eml.rpn import EML_TOKEN
from policy import LLMPolicy, UniformPolicy
from search import SearchConfig, search_symbolic

from .targets import TARGETS, Target, by_tier, get_target


VOCAB_TIERS = {
    "pure-eml": None,            # legacy {1, vars, E}
    "basic": TIER_BASIC,         # E + arithmetic + Exp/Log/Sqrt
    "trig": TIER_TRIG,           # basic + trig + hyperbolic
    "all": TIER_ALL,             # everything in OP_ARITY
}


@dataclass
class RunRecord:
    name: str
    tier: str
    formula: str
    arity: int
    found: bool
    elapsed_sec: float
    nodes_expanded: int
    complete_evaluated: int
    best_mse: float
    reason: str
    rpn: Optional[str]
    api_calls: int = 0
    api_errors: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0
    last_error: Optional[str] = None


def _vocab_for_arity(arity: int, tier: str = "pure-eml") -> list[str]:
    """Build a token vocabulary for the requested tier.
    tier='pure-eml' keeps the legacy {1, vars, E} alphabet; other tiers add
    extended ops as defined in `eml.ops.TIER_*`.
    """
    if tier == "pure-eml":
        var_names = ["x", "y", "z"][:max(arity, 1)]
        return ["1"] + var_names + [EML_TOKEN]
    ops = VOCAB_TIERS.get(tier)
    if ops is None:
        raise ValueError(f"unknown vocab tier: {tier!r}")
    return vocab_for(arity, ops)


def _make_policy(name: str, target: Target, *, model: str, batch_size: int, tier: str):
    vocab = _vocab_for_arity(target.arity, tier=tier)
    if name == "uniform":
        return UniformPolicy(vocab)
    if name == "llm":
        return LLMPolicy.from_env(
            vocab,
            model=model,
            target_hint=target.formula,
            batch_size=batch_size,
        )
    raise ValueError(f"unknown policy: {name!r}")


def run_one(
    target: Target,
    config: SearchConfig,
    *,
    policy_name: str = "uniform",
    model: str = "claude-sonnet-4-6",
    batch_size: int = 8,
    tier: str = "pure-eml",
) -> RunRecord:
    tree = compile_formula(target.formula)
    policy = _make_policy(policy_name, target, model=model, batch_size=batch_size, tier=tier)
    t0 = time.perf_counter()
    result = search_symbolic(
        tree, policy,
        arity=target.arity if target.arity > 0 else 1,
        config=config,
    )
    elapsed = time.perf_counter() - t0
    rec = RunRecord(
        name=target.name,
        tier=target.tier,
        formula=target.formula,
        arity=target.arity,
        found=result.found,
        elapsed_sec=elapsed,
        nodes_expanded=result.nodes_expanded,
        complete_evaluated=result.complete_evaluated,
        best_mse=result.best_mse,
        reason=result.reason,
        rpn=result.rpn,
    )
    if policy_name == "llm":
        s = policy.stats  # type: ignore[attr-defined]
        rec.api_calls = s.api_calls
        rec.api_errors = s.api_errors
        rec.cache_hits = s.cache_hits
        rec.cost_usd = s.estimated_cost_usd()
        rec.last_error = s.last_error
    return rec


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="benchmark.runner")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--tier", choices=["EASY", "MEDIUM", "HARD", "ML"], help="run all targets in a tier")
    g.add_argument("--target", help="run a single target by name (see benchmark/targets.py)")
    g.add_argument("--all", action="store_true", help="run every target")
    p.add_argument("--timeout", type=float, default=10.0, help="seconds per target (default 10)")
    p.add_argument("--max-depth", type=int, default=7)
    p.add_argument("--max-size", type=int, default=31)
    p.add_argument("--beam-width", type=int, default=10_000)
    p.add_argument("--policy", choices=["uniform", "llm"], default="uniform")
    p.add_argument("--model", default="claude-sonnet-4-6", help="LLM model id (only for --policy llm)")
    p.add_argument("--batch-size", type=int, default=8, help="states per LLM API call")
    p.add_argument("--vocab", choices=list(VOCAB_TIERS.keys()), default="pure-eml",
                   help="search vocabulary tier (Phase 5 extended-vocab uses 'basic' or 'trig')")
    p.add_argument("--no-dedup", action="store_true", help="disable subtree-signature dedup")
    p.add_argument("--json", action="store_true", help="emit JSON Lines instead of a table")
    return p


def _format_row(r: RunRecord, *, llm: bool) -> str:
    status = "OK" if r.found else r.reason[:9]
    rpn = (r.rpn or "")[:40]
    base = (
        f"{r.tier:<6} {r.name:<14} {status:<10} "
        f"t={r.elapsed_sec:6.2f}s  N={r.nodes_expanded:>9d}  E={r.complete_evaluated:>7d}  "
        f"mse={r.best_mse:>9.2e}"
    )
    if llm:
        base += f"  api={r.api_calls}/{r.api_errors}  cache={r.cache_hits}  $={r.cost_usd:.4f}"
    return f"{base}  rpn={rpn}"


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.all:
        targets = TARGETS
    elif args.tier:
        targets = by_tier(args.tier)
    elif args.target:
        targets = [get_target(args.target)]
    else:
        targets = by_tier("EASY")

    # When the policy is LLM-backed, batch the inner search loop so we don't
    # spend the whole timeout on one-state-per-API-call round-trip latency.
    expand_batch = args.batch_size if args.policy == "llm" else 1
    config = SearchConfig(
        max_depth=args.max_depth,
        max_size=args.max_size,
        timeout_sec=args.timeout,
        beam_width=args.beam_width,
        dedup_partial_states=not args.no_dedup,
        expand_batch=expand_batch,
    )

    records: list[RunRecord] = []
    if not args.json:
        print(f"# {len(targets)} target(s), policy={args.policy}, vocab={args.vocab}, "
              f"timeout={args.timeout}s, max_depth={args.max_depth}, max_size={args.max_size}, "
              f"dedup={'off' if args.no_dedup else 'on'}"
              + (f", model={args.model}, batch={args.batch_size}" if args.policy == "llm" else ""))
    for t in targets:
        r = run_one(t, config, policy_name=args.policy, model=args.model,
                    batch_size=args.batch_size, tier=args.vocab)
        records.append(r)
        if args.json:
            print(json.dumps(asdict(r), default=str))
        else:
            print(_format_row(r, llm=(args.policy == "llm")))
            if args.policy == "llm" and r.last_error:
                print(f"       last_error: {r.last_error}")

    if not args.json:
        n_found = sum(1 for r in records if r.found)
        line = f"# success rate: {n_found}/{len(records)} ({100.0 * n_found / max(len(records),1):.1f}%)"
        if args.policy == "llm":
            total_cost = sum(r.cost_usd for r in records)
            total_calls = sum(r.api_calls for r in records)
            total_errors = sum(r.api_errors for r in records)
            line += f"   total_api={total_calls} errors={total_errors} cost=${total_cost:.4f}"
        print(line)

    return 0


if __name__ == "__main__":
    sys.exit(main())
