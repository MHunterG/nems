"""√2 pilot v2 — Opus 4.7 with iterative refinement, $4 hard budget.

Lessons from v1:
  * adaptive thinking + effort=high burned 22K tokens on cogitation, never
    reached tool_use → $1.68 per useless call
  * Pre-call cost cap was the right idea but was applied AFTER the round; we
    now estimate cost BEFORE sending and abort if it would exceed budget.

This v2 runs Opus 4.7 with NO thinking and FORCED tool_use (compatible combo),
up to 8 iterative rounds with per-candidate structural feedback. Each call
has a predictable max_tokens=4000 budget → cost ~$0.30/call. $4 budget allows
~12 attempts.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anthropic import Anthropic

from eml.numeric import evaluate
from eml.rpn import EML_TOKEN, from_rpn, validate_prefix
from eml.tree import Node, size as node_size

MODEL = "claude-opus-4-7"
TARGET_VALUE = math.sqrt(2)
TOLERANCE = 1e-9
MAX_K = 80
N_CANDIDATES = 10
MAX_OUTPUT_TOKENS = 4000
MAX_ROUNDS = 8
HARD_BUDGET_USD = 4.00

# Opus 4 list pricing
PRICE_IN = 15.0
PRICE_OUT = 75.0
PRICE_CACHE_R = 1.50
PRICE_CACHE_W = 18.75


CANDIDATES_TOOL = {
    "name": "submit_sqrt2_candidates",
    "description": (
        "Submit candidate pure-EML RPN strings for √2. Tokens are only '1' "
        "and 'E' (E = binary EML operator). Stack-walk every candidate "
        "before submitting; final stack height MUST be 1."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": N_CANDIDATES,
                "maxItems": N_CANDIDATES,
                "items": {
                    "type": "object",
                    "properties": {
                        "rpn": {
                            "type": "string",
                            "description": (
                                "Space-separated RPN tokens, only '1' and 'E'. "
                                f"Total length K ≤ {MAX_K}."
                            ),
                        },
                        "approach": {"type": "string"},
                    },
                    "required": ["rpn"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["candidates"],
        "additionalProperties": False,
    },
}


SYSTEM = """\
You are a symbolic-search expert producing pure-EML representations of math
constants. EML(x, y) = exp(x) - ln(y), evaluated over complex numbers
(principal branch of ln). Pure EML grammar uses only '1' and the binary 'E'.
{1, E} is functionally complete on the real axis (Odrzywolek 2026).

Stack semantics: '1' pushes 1; 'E' pops top two values (a, b) and pushes
exp(a) - ln(b). A complete RPN program ends with stack height EXACTLY 1.

CONCRETE PURE-EML BUILDING BLOCKS (RPN; K = token count):

    e         = EML(1, 1)                       RPN: 1 1 E              (K=3)
    exp(z)    = EML(z, 1)                       RPN: <z> 1 E            (K = Kz + 2)
    ln(z)     = EML(1, EML(EML(1,z), 1))         RPN: 1 1 <z> E 1 E E    (K = Kz + 6)
    0         = ln(1)                            RPN: 1 1 1 E 1 E E      (K=7)

For *negation* and *subtraction*, the compiler uses extended-reals chains
(the IEEE-754 evaluator treats ln 0 = -∞, exp(-∞) = 0):

    -z        = exp(ln(0)) - z = EML(ln(0), exp(z))
                where ln(0) = ln-template applied to 0 = K(0)+6 = 13.
    a - b     = a - b directly via EML(ln(a), exp(b)) if you treat the
                top-level differently. The cleanest pure-EML pattern is:
                  sub(a, b) = EML(ln(a), exp(b))  (RPN: <ln(a)> <exp(b)> E)
    a + b     = a - (-b)  = sub(a, neg(b))
                Adds the neg(b) chain, which itself needs ln(0). Long.

CRITICAL: STACK-WALK every candidate before submitting. Track the integer
stack height token-by-token: start at 0; '1' adds 1; 'E' requires height ≥ 2
and decrements by 1; final height MUST equal 1. Reject any candidate that
fails this check or evaluates outside [√2 ± 1e-9].

Diversity matters: try genuinely different decomposition paths, not minor
variations of one template.
"""


@dataclass
class CandidateReport:
    rpn: str
    parsable: bool
    K: int
    final_height: Optional[int]
    error: Optional[str]
    value: Optional[complex]
    distance: float
    matched: bool
    approach: str


def analyze(rpn: str, approach: str = "") -> CandidateReport:
    rpt = CandidateReport(
        rpn=rpn, parsable=False, K=0, final_height=None,
        error=None, value=None, distance=math.inf, matched=False,
        approach=approach,
    )
    s = rpn.strip()
    if not s:
        rpt.error = "empty"
        return rpt
    tokens = s.split() if " " in s or "\t" in s or "\n" in s else list(s)
    impure = [t for t in tokens if t not in ("1", "E")]
    if impure:
        rpt.error = f"non-pure tokens: {impure[:5]}"
        return rpt
    h = 0
    for i, t in enumerate(tokens):
        if t == "E":
            if h < 2:
                rpt.error = f"underflow at token {i}"
                rpt.final_height = h
                return rpt
            h -= 1
        else:
            h += 1
    rpt.final_height = h
    if h != 1:
        rpt.error = f"final height {h}"
        return rpt
    try:
        tree = from_rpn(tokens)
    except Exception as e:
        rpt.error = f"build: {e}"
        return rpt
    rpt.parsable = True
    rpt.K = node_size(tree)
    v = evaluate(tree, {})
    rpt.value = v
    if v is None:
        rpt.error = "non-finite eval"
        return rpt
    if abs(v.imag) > TOLERANCE:
        rpt.error = f"imag={v.imag:.3e}"
        return rpt
    rpt.distance = abs(v.real - TARGET_VALUE)
    rpt.matched = rpt.distance < TOLERANCE
    return rpt


def build_user_msg(round_num: int, prev: Optional[list[CandidateReport]]) -> str:
    base = (
        f"Find pure-EML RPN expressions for √2 = {TARGET_VALUE}.\n\n"
        f"Constraints: tokens only '1' and 'E', total K ≤ {MAX_K}, must "
        f"evaluate within 1e-9 of target. Submit {N_CANDIDATES} structurally "
        "diverse candidates via the submit_sqrt2_candidates tool.\n\n"
        "Background (paper Table 4):\n"
        "- Direct exhaustive search reached K=47 without finding √2.\n"
        "- Compiler emits a representation of K=165.\n"
        f"- Optimal K is in [48, 165]; we target K ≤ {MAX_K}.\n\n"
        "Strategies:\n"
        "  A. √2 = exp(ln(2) / 2). Build 2 in pure EML, take ln, halve, exp.\n"
        "  B. √2 = exp(ln 2 · 0.5) via your division/multiplication chain.\n"
        "  C. Algebraic shortcuts via ln/exp cancellation in EML."
    )
    if round_num == 0 or not prev:
        return base
    # feedback
    parsed = sum(1 for c in prev if c.parsable)
    matched = sum(1 for c in prev if c.matched)
    best_d = min((c.distance for c in prev if c.parsable), default=math.inf)
    feedback = []
    for i, c in enumerate(prev):
        if c.matched:
            feedback.append(f"  [{i+1:2d}] ★ {c.rpn[:70]} K={c.K}")
        elif not c.parsable:
            feedback.append(
                f"  [{i+1:2d}] BROKEN: {c.error}; "
                f"rpn={c.rpn[:60]} (final stack height {c.final_height})"
            )
        else:
            v = f"{c.value.real:+.6f}" if c.value is not None else "?"
            feedback.append(
                f"  [{i+1:2d}] K={c.K} value={v} dist={c.distance:.3e} "
                f"rpn={c.rpn[:60]}"
            )
    return (
        f"{base}\n\n"
        f"=== Round {round_num} feedback ===\n"
        f"Last batch: {parsed}/{N_CANDIDATES} parsable, {matched} matched, "
        f"best distance {best_d:.3e}.\n\n"
        + "\n".join(feedback)
        + "\n\nFor THIS round: address the failures above. Most attempts "
        "had K<25 — the answer almost certainly lives at K=30-80 because "
        "exhaustive search proved K≤47 has no solution. Stack-balance every "
        "candidate by walking it token-by-token before submitting. Try at "
        "least 3 different decomposition paths."
    )


def estimate_cost(in_tokens: int, max_out: int) -> float:
    """Conservative pre-call cost estimate."""
    return in_tokens * PRICE_IN / 1e6 + max_out * PRICE_OUT / 1e6


def call_opus(client: Anthropic, system: str, user_msg: str, max_out: int) -> tuple[Optional[list[dict]], dict]:
    sys_blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    try:
        # Streaming required for >10min ops; we keep max_tokens small so it shouldn't
        # actually take 10+ min, but stream is the safe API.
        with client.messages.stream(
            model=MODEL,
            max_tokens=max_out,
            system=sys_blocks,
            messages=[{"role": "user", "content": user_msg}],
            tools=[CANDIDATES_TOOL],
            tool_choice={"type": "tool", "name": CANDIDATES_TOOL["name"]},
        ) as stream:
            for _ in stream:
                pass
            resp = stream.get_final_message()
    except Exception as e:
        return None, {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    cands = []
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use":
            inp = block.input
            if isinstance(inp, dict) and isinstance(inp.get("candidates"), list):
                cands = inp["candidates"]
                break
    usage = resp.usage
    meta = {
        "in_tokens": usage.input_tokens,
        "out_tokens": usage.output_tokens,
        "cache_r": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_w": getattr(usage, "cache_creation_input_tokens", 0) or 0,
    }
    meta["cost"] = (
        meta["in_tokens"] * PRICE_IN / 1e6
        + meta["out_tokens"] * PRICE_OUT / 1e6
        + meta["cache_r"] * PRICE_CACHE_R / 1e6
        + meta["cache_w"] * PRICE_CACHE_W / 1e6
    )
    return cands, meta


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    print(f"# √2 pilot v2 with {MODEL} (no thinking, forced tool)")
    print(f"# Target √2 = {TARGET_VALUE}, tolerance {TOLERANCE}, K ≤ {MAX_K}")
    print(f"# Hard budget: ${HARD_BUDGET_USD}, max {MAX_ROUNDS} rounds")
    print(f"# Per-call max_out_tokens: {MAX_OUTPUT_TOKENS}")
    print()

    client = Anthropic()
    total_cost = 0.0
    history: list[CandidateReport] = []

    # Estimate per-call cost ceiling: ~3500 input + 4000 output = ~$0.35
    expected_cost_per_call = estimate_cost(3500, MAX_OUTPUT_TOKENS)
    print(f"# Expected cost per call: ~${expected_cost_per_call:.4f}")
    print()

    best_overall: Optional[CandidateReport] = None

    for round_num in range(MAX_ROUNDS):
        # PRE-CALL cost check
        if total_cost + expected_cost_per_call > HARD_BUDGET_USD:
            print(f"\n[pre-call cost check: {total_cost:.4f} + {expected_cost_per_call:.4f} "
                  f"would exceed ${HARD_BUDGET_USD} — stopping]")
            break
        print(f"=== Round {round_num} (spent ${total_cost:.4f} / ${HARD_BUDGET_USD}) ===")
        user_msg = build_user_msg(round_num, history if round_num > 0 else None)
        cands, meta = call_opus(client, SYSTEM, user_msg, MAX_OUTPUT_TOKENS)
        if "error" in meta:
            print(f"  API error: {meta['error']}")
            break
        cost = meta["cost"]
        total_cost += cost
        print(
            f"  in={meta['in_tokens']}  out={meta['out_tokens']}  "
            f"cost=${cost:.4f}  total=${total_cost:.4f}"
        )

        history = []
        for c in cands or []:
            rpn = c.get("rpn", "") if isinstance(c, dict) else ""
            approach = c.get("approach", "") if isinstance(c, dict) else ""
            history.append(analyze(rpn, approach))

        # report this round
        for i, r in enumerate(history):
            tag = "★" if r.matched else ("·" if r.parsable else "✗")
            v = f"{r.value.real:+.6f}" if r.value is not None else "?"
            d = f"d={r.distance:.3e}" if r.parsable else (r.error or "?")
            print(f"  {tag} [{i+1:2d}] K={r.K:>3} val={v:<11} {d:<26} {r.rpn[:50]}")

        # update best
        for r in history:
            if r.parsable and (best_overall is None or r.distance < best_overall.distance):
                best_overall = r

        if any(r.matched for r in history):
            wins = sorted([r for r in history if r.matched], key=lambda r: r.K)
            print(f"\n★★★ MATCH FOUND in round {round_num} ★★★")
            for w in wins:
                print(f"   K={w.K}  RPN={w.rpn}")
                if w.approach:
                    print(f"   approach: {w.approach}")
            print(f"\n  Min K = {wins[0].K}")
            if wins[0].K < 165:
                print(f"  Beats compiler upper bound (165) by {165-wins[0].K} tokens.")
            if wins[0].K <= 48:
                print(f"  Near-optimal! (lower bound K>47)")
            print(f"  Total cost: ${total_cost:.4f}")
            return 0

    print()
    print("=" * 70)
    print("=== FINAL: no exact match ===")
    if best_overall is not None:
        print(f"  best non-match: K={best_overall.K}, distance={best_overall.distance:.6e}")
        print(f"  rpn: {best_overall.rpn}")
        print(f"  approach: {best_overall.approach}")
    print(f"  Total cost: ${total_cost:.4f}  (cap was ${HARD_BUDGET_USD})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
