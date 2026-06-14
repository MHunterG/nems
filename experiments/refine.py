"""Iterative refinement pilot — Phase 4 Step 2.

For each target (Times, Divide), run up to N rounds of LLM tree-proposal where
each round receives *structural* (per-candidate, not global) feedback on what
went wrong in the previous round:

  * stack-balance trajectory + where it broke (mechanical errors)
  * numeric distance to target at probe points (semantic errors)
  * K constraints derived from previous batch (avoid regressing to trivial)

The system prompt is cached (Anthropic ephemeral). Only the last round's
history travels in user context, keeping cost roughly flat per round.

Stop conditions (per target):
  S1  match found (any candidate distance < 1e-8) → SUCCESS
  S2  n_balanced not improving for 2 consecutive rounds → MECHANICAL plateau
  S3  n_balanced ≥ 3 but min_distance not improving for 2 rounds → SEMANTIC plateau
  S4  max_rounds reached → HARD ceiling
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anthropic import Anthropic

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.numeric import evaluate
from eml.rpn import EML_TOKEN, validate_prefix
from eml.tree import Node, depth as node_depth, size as node_size

from experiments.prompt_eval import (
    CANDIDATES_TOOL,
    EML_DEF,
    PRICE_CACHE_R,
    PRICE_CACHE_W,
    PRICE_IN,
    PRICE_OUT,
    WITNESSES,
    evaluate_candidate,
)

MODEL = "claude-sonnet-4-6"
MAX_ROUNDS = 4
N_CANDIDATES = 10
MAX_K = 27
EPSILON = 1e-8

# ----- Targets -----------------------------------------------------------

@dataclass
class TargetSpec:
    name: str
    formula: str
    arity: int
    paper_min_k: int
    hint: str  # explicit decomposition guidance to control exploration path


TARGETS: list[TargetSpec] = [
    TargetSpec(
        name="times",
        formula="Times[x, y]",
        arity=2,
        paper_min_k=17,
        hint=(
            "Decomposition: x*y = exp(ln(x) + ln(y)). The hard part is "
            "encoding `+` in pure EML — recall a + b = a - (-b), and -z requires "
            "an extended-reals chain via eml_zero = ln(1) = EML(1, EML(EML(1,1),1))."
        ),
    ),
    TargetSpec(
        name="divide",
        formula="Divide[x, y]",
        arity=2,
        paper_min_k=17,
        hint=(
            "Decomposition: x/y = exp(ln(x) - ln(y)). Subtraction is native to "
            "EML: a - b = EML(ln(a), exp(b)) since exp(ln(a)) - ln(exp(b)) = a - b. "
            "Wrap exp() around it via the EML(z,1) identity."
        ),
    ),
]


# ----- Candidate analysis ------------------------------------------------

@dataclass
class CandidateReport:
    rpn: str
    parsable: bool
    K: int = 0
    stack_trajectory: list[int] = field(default_factory=list)
    parse_err: Optional[str] = None
    finite: bool = False
    distance: float = float("inf")        # sum |val - target_val| across probes
    eval_at_first_probe: Optional[complex] = None
    target_at_first_probe: Optional[complex] = None
    matched: bool = False
    tree: Optional[Node] = None


def analyze_candidate(
    rpn: str,
    target_tree: Node,
    probes: list[dict],
    target_sig,
) -> CandidateReport:
    rpt = CandidateReport(rpn=rpn, parsable=False)
    tokens = rpn.strip().split() if " " in rpn or "\t" in rpn else list(rpn.strip())
    if not tokens:
        rpt.parse_err = "empty"
        return rpt
    # Stack trajectory (always computed for diagnostics, even if balance breaks)
    h = 0
    traj: list[int] = []
    underflow_at: Optional[int] = None
    for i, t in enumerate(tokens):
        if t == EML_TOKEN:
            if h < 2:
                underflow_at = i
                break
            h -= 1
        else:
            h += 1
        traj.append(h)
    rpt.stack_trajectory = traj
    if underflow_at is not None:
        rpt.parse_err = f"stack underflow at token {underflow_at}"
        return rpt
    if h != 1:
        rpt.parse_err = f"final stack height {h} (need 1)"
        return rpt
    # Now use evaluate_candidate to get the tree
    base = evaluate_candidate(rpn, target_sig)
    if not base.parsable:
        rpt.parse_err = base.parse_err
        return rpt
    rpt.parsable = True
    rpt.tree = base.tree
    rpt.K = base.K
    # Numeric evaluation + distance
    total = 0.0
    finite = True
    for p in probes:
        vc = evaluate(base.tree, p)
        vt = evaluate(target_tree, p)
        if rpt.eval_at_first_probe is None:
            rpt.eval_at_first_probe = vc
            rpt.target_at_first_probe = vt
        if vc is None or vt is None:
            finite = False
            total = float("inf")
            break
        total += abs(vc - vt)
    rpt.finite = finite
    rpt.distance = total
    rpt.matched = finite and total < EPSILON
    return rpt


# ----- Per-candidate feedback string -------------------------------------

def candidate_feedback(idx: int, r: CandidateReport, target_str: str) -> str:
    head = f"  [{idx+1:2d}] {r.rpn!r}"
    if not r.parsable:
        # Show stack trajectory up to where it broke
        traj_str = ",".join(str(h) for h in r.stack_trajectory[:30])
        return (
            f"{head}\n"
            f"       parse: BROKEN — {r.parse_err}\n"
            f"       stack heights so far: [{traj_str}]\n"
            f"       (a valid RPN ends with stack height exactly 1)"
        )
    if not r.finite:
        return (
            f"{head}\n"
            f"       parse: OK (K={r.K})\n"
            f"       evaluation: NON-FINITE on at least one probe (overflow / log 0)"
        )
    if r.matched:
        return f"{head}\n       parse: OK (K={r.K})  ★ MATCHES {target_str} ★"
    # Finite but wrong — show distance and one probe value
    return (
        f"{head}\n"
        f"       parse: OK (K={r.K})\n"
        f"       eval at probe[0]: {_fmt_c(r.eval_at_first_probe)}  "
        f"target: {_fmt_c(r.target_at_first_probe)}\n"
        f"       distance from {target_str}: {r.distance:.4f}  (lower = closer)"
    )


def _fmt_c(z: Optional[complex]) -> str:
    if z is None:
        return "None"
    return f"{z.real:+.4f}{z.imag:+.4f}j"


# ----- Round runner ------------------------------------------------------

@dataclass
class RoundResult:
    round_num: int
    candidates: list[CandidateReport]
    n_parsable: int
    n_balanced: int       # alias for n_parsable (parsable == balanced)
    n_finite: int
    n_matched: int
    min_distance: float
    cost_usd: float
    api_error: Optional[str] = None


def system_prompt_text(target: TargetSpec) -> str:
    return (
        "You generate EML symbolic-regression candidates as RPN strings.\n\n"
        f"{EML_DEF}\n\n"
        f"{WITNESSES}\n\n"
        f"Vocabulary tokens: 1, x, y, E. Target Kolmogorov size K ≤ {MAX_K}.\n\n"
        "Workflow you should follow when asked for candidates:\n"
        "  1. Reason about how the target decomposes into elementary primitives.\n"
        "  2. For each candidate, mentally simulate the EML stack machine on your\n"
        "     RPN string token-by-token. Track stack height: terminals push 1,\n"
        "     'E' pops 2 and pushes 1. Final height MUST be 1.\n"
        "  3. After balance check, compute the value of your tree at probe\n"
        "     points (γ ≈ 0.577, A ≈ 1.282) to verify it equals the target.\n"
        "  4. Submit only candidates that pass both checks.\n\n"
        "Diversity matters: emit 10 STRUCTURALLY DIFFERENT candidates — vary\n"
        "the placement of x and y, the depth, the path of intermediate sub-\n"
        "expressions. Do not submit near-duplicates of one template.\n\n"
        f"Target-specific guidance: {target.hint}"
    )


def round_user_message(
    target: TargetSpec,
    round_num: int,
    prev_round: Optional[RoundResult],
) -> str:
    base = (
        f"Target: produce {N_CANDIDATES} different RPN strings that compute "
        f"exactly {target.formula} on the real axis. Total RPN length per "
        f"candidate ≤ {MAX_K}. Vocabulary: 1, x, y, E. Hand off the candidates "
        f"by calling submit_candidates."
    )
    if round_num == 0 or prev_round is None:
        return base
    # Round 2+: include feedback for last round only.
    feedback_blocks = [
        candidate_feedback(i, r, target.formula) for i, r in enumerate(prev_round.candidates)
    ]
    feedback = "\n".join(feedback_blocks)

    n_par = prev_round.n_parsable
    n_fin = prev_round.n_finite
    min_d = prev_round.min_distance
    matched_lines = "\n".join(
        f"   ★ {c.rpn}" for c in prev_round.candidates if c.matched
    )

    constraints = []
    # Suggest K range based on previous round
    parsed_ks = [c.K for c in prev_round.candidates if c.parsable]
    if parsed_ks:
        kmin, kmax = min(parsed_ks), max(parsed_ks)
        # Encourage growth toward target K (paper minimum), bound above by MAX_K
        constraints.append(
            f"Aim for K in roughly [{max(kmin - 2, 5)}, {MAX_K}]. The paper minimum "
            f"for {target.formula} is K={target.paper_min_k}; if last round was "
            f"trivially short (≤7), grow toward that range."
        )
    if prev_round.n_parsable < N_CANDIDATES // 2:
        constraints.append(
            "Most of last round failed the stack-balance check. Re-derive each "
            "candidate token-by-token before submitting."
        )
    if prev_round.n_finite > 0 and prev_round.n_matched == 0:
        constraints.append(
            "Some candidates parsed and evaluated but produced wrong values. "
            "For each new candidate include in `comment` what target-equivalent "
            "expression it implements (e.g. 'exp(ln x + ln y)' for x*y), so you "
            "can sanity-check before submitting."
        )

    constraints.append(
        "Diversity: do NOT submit candidates that are simple permutations or "
        "trivial rewrites of last round's structures. Try genuinely different "
        "decomposition paths."
    )

    return (
        f"{base}\n\n"
        f"=== Round {round_num} feedback (only last round shown) ===\n"
        f"Last round: {n_par}/{N_CANDIDATES} parsable, {n_fin}/{N_CANDIDATES} "
        f"finite, {prev_round.n_matched}/{N_CANDIDATES} matched. "
        f"Best distance to target: {min_d:.4f}.\n"
        + (f"Matched candidates from last round:\n{matched_lines}\n" if matched_lines else "")
        + "\nPer-candidate analysis:\n"
        + feedback
        + "\n\nConstraints for this round:\n"
        + "\n".join(f" - {c}" for c in constraints)
    )


def run_round(
    client: Anthropic,
    target: TargetSpec,
    round_num: int,
    prev: Optional[RoundResult],
) -> RoundResult:
    sys_blocks = [
        {
            "type": "text",
            "text": system_prompt_text(target),
            "cache_control": {"type": "ephemeral"},
        }
    ]
    user = round_user_message(target, round_num, prev)
    target_tree = compile_formula(target.formula)
    target_sig = signature(target_tree, default_probes(target.arity))
    probes = list(default_probes(target.arity))
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=2400,
            system=sys_blocks,
            messages=[{"role": "user", "content": user}],
            tools=[CANDIDATES_TOOL],
            tool_choice={"type": "tool", "name": CANDIDATES_TOOL["name"]},
        )
    except Exception as e:
        return RoundResult(
            round_num=round_num,
            candidates=[],
            n_parsable=0,
            n_balanced=0,
            n_finite=0,
            n_matched=0,
            min_distance=float("inf"),
            cost_usd=0.0,
            api_error=f"{type(e).__name__}: {str(e)[:200]}",
        )
    usage = resp.usage
    cost = (
        usage.input_tokens * PRICE_IN / 1e6
        + usage.output_tokens * PRICE_OUT / 1e6
        + (getattr(usage, "cache_read_input_tokens", 0) or 0) * PRICE_CACHE_R / 1e6
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * PRICE_CACHE_W / 1e6
    )
    raw_cands: list[dict] = []
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use":
            inp = block.input
            if isinstance(inp, dict) and isinstance(inp.get("candidates"), list):
                raw_cands = inp["candidates"]
                break
    reports = []
    for c in raw_cands:
        rpn = c.get("rpn", "") if isinstance(c, dict) else ""
        reports.append(analyze_candidate(rpn, target_tree, probes, target_sig))
    n_par = sum(1 for r in reports if r.parsable)
    n_fin = sum(1 for r in reports if r.finite)
    n_match = sum(1 for r in reports if r.matched)
    finite_distances = [r.distance for r in reports if r.finite]
    min_d = min(finite_distances) if finite_distances else float("inf")
    return RoundResult(
        round_num=round_num,
        candidates=reports,
        n_parsable=n_par,
        n_balanced=n_par,
        n_finite=n_fin,
        n_matched=n_match,
        min_distance=min_d,
        cost_usd=cost,
    )


# ----- Stop-condition logic ----------------------------------------------

@dataclass
class PilotResult:
    target: str
    rounds: list[RoundResult]
    outcome: str  # "match" | "mechanical_plateau" | "semantic_plateau" | "hard_ceiling" | "api_error"
    total_cost: float
    matched_rpn: Optional[str] = None


def decide_stop(history: list[RoundResult]) -> Optional[str]:
    """Return outcome label if we should stop, or None to continue."""
    if not history:
        return None
    last = history[-1]
    if last.n_matched > 0:
        return "match"
    if last.api_error:
        return "api_error"
    if len(history) >= MAX_ROUNDS:
        return "hard_ceiling"
    if len(history) >= 3:
        # mechanical plateau: n_balanced not improving across last 2 transitions
        a, b, c = history[-3].n_balanced, history[-2].n_balanced, history[-1].n_balanced
        if c <= b and b <= a:
            return "mechanical_plateau"
        # semantic plateau: enough balanced but distance not improving
        if c >= 3:
            da, db, dc = history[-3].min_distance, history[-2].min_distance, history[-1].min_distance
            if dc >= db and db >= da and dc != float("inf"):
                return "semantic_plateau"
    return None


# ----- Driving function --------------------------------------------------

def run_pilot(client: Anthropic, target: TargetSpec) -> PilotResult:
    print(f"\n{'='*72}\n=== PILOT: {target.name} ({target.formula}, K_min≈{target.paper_min_k}) ===\n{'='*72}")
    history: list[RoundResult] = []
    prev: Optional[RoundResult] = None
    for round_num in range(MAX_ROUNDS):
        rr = run_round(client, target, round_num, prev)
        history.append(rr)
        # Per-round summary
        print(
            f"\n[round {round_num}] balanced={rr.n_balanced}/10  finite={rr.n_finite}/10  "
            f"matched={rr.n_matched}/10  min_dist={rr.min_distance:.4f}  ${rr.cost_usd:.4f}"
        )
        if rr.api_error:
            print(f"   API ERROR: {rr.api_error}")
            break
        for i, r in enumerate(rr.candidates):
            tag = "✓" if r.matched else ("·" if r.finite else ("?" if r.parsable else "✗"))
            d = f" d={r.distance:.3f}" if r.finite else ""
            print(f"   {tag} [{i+1:2d}] K={r.K:>3} {r.rpn[:60]}{d}")
        outcome = decide_stop(history)
        if outcome is not None:
            print(f"\n→ stop: {outcome}")
            break
        prev = rr
        time.sleep(0.5)
    final_outcome = decide_stop(history) or "hard_ceiling"
    matched_rpn = None
    for rr in history:
        for r in rr.candidates:
            if r.matched:
                matched_rpn = r.rpn
                break
        if matched_rpn:
            break
    return PilotResult(
        target=target.name,
        rounds=history,
        outcome=final_outcome,
        total_cost=sum(r.cost_usd for r in history),
        matched_rpn=matched_rpn,
    )


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1
    client = Anthropic()
    pilots = [run_pilot(client, t) for t in TARGETS]
    grand_cost = sum(p.total_cost for p in pilots)
    print("\n" + "=" * 72)
    print("PILOT SUMMARY")
    print("=" * 72)
    for p in pilots:
        print(
            f" {p.target:<8} outcome={p.outcome:<22} "
            f"rounds={len(p.rounds)}  cost=${p.total_cost:.4f}"
            + (f"  matched={p.matched_rpn!r}" if p.matched_rpn else "")
        )
    print(f"\n total cost: ${grand_cost:.4f}")
    # Decision tree
    out_t, out_d = pilots[0].outcome, pilots[1].outcome
    print("\nDECISION:")
    if out_t == "match" and out_d == "match":
        print(" → refinement works; extend to Plus/Power/log_div")
    elif out_d == "match" and out_t != "match":
        print(" → `+` encoding is the wall; switch to extended vocabulary (Profile B/C)")
    elif out_t == "match" and out_d != "match":
        print(" → unexpected; inspect candidates before deciding")
    elif "mechanical" in out_t and "mechanical" in out_d:
        print(" → mechanical plateau on both; Sonnet cannot balance K=17. Switch to extended vocab.")
    elif "semantic" in out_t and "semantic" in out_d:
        print(" → semantic plateau; balance OK but wrong topology. Switch to extended vocab or distillation.")
    else:
        print(" → mixed/error outcomes; manual review needed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
