"""√2 pilot with Claude Opus 4.7 + extended thinking.

Sonnet pilot (sqrt2_pilot.py) hit the encoding ceiling: 0/15 candidates
matched because Sonnet couldn't mentally simulate K=15-20 pure-EML stack
execution before submitting. Opus 4.7 with extended-thinking budget should
be able to verify candidates internally, raising the ceiling.

Budget: $2 hard cap. Up to 2 rounds (initial + refinement on failures).

Pricing assumed (Opus 4 list rates, $/Mtok):
  input            $15.00
  output           $75.00
  cache read        $1.50
  cache write      $18.75

Design:
  * Round 1: 10 candidates with 16K thinking budget, single API call
  * If no match: Round 2 with per-candidate structural feedback, 10 more
  * Hard cost cap: $1.80 (small buffer below user's $2)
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
THINKING_BUDGET = 16000
MAX_TOKENS = 22000   # 16K thinking + 6K output
COST_CAP_USD = 1.80

# Opus 4 pricing
PRICE_IN = 15.0
PRICE_OUT = 75.0
PRICE_CACHE_R = 1.50
PRICE_CACHE_W = 18.75


CANDIDATES_TOOL = {
    "name": "submit_sqrt2_candidates",
    "description": (
        "Submit candidate pure-EML RPN strings for √2. Tokens are only '1' and "
        "'E' (E = binary EML operator). Verify each candidate internally before "
        "submitting: walk the stack token-by-token (terminals push 1, E pops 2 "
        "push 1, final height MUST be 1) and evaluate to a number close to √2."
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
                                "RPN tokens separated by spaces, e.g. '1 1 E' "
                                "for the constant e. ONLY '1' and 'E' allowed. "
                                f"Total length K ≤ {MAX_K}."
                            ),
                        },
                        "verified_K": {
                            "type": "integer",
                            "description": "Token count you verified.",
                        },
                        "verified_value": {
                            "type": "string",
                            "description": "Value you computed (e.g. '1.41421356').",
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
You search for compact pure-EML representations of mathematical constants.

EML(x, y) = exp(x) - ln(y), evaluated over complex numbers (principal branch
of ln). Pure EML grammar uses only the literal '1' and the binary operator
'E'. The pair {1, E} is functionally complete for elementary functions on
the real axis (Odrzywolek 2026).

Stack semantics: '1' pushes 1; 'E' pops the top two values (a, b) and pushes
exp(a) - ln(b). A complete RPN program leaves stack height exactly 1.

Pure-EML identities you should know (RPN length K in parens):

    e        = EML(1, 1)                          RPN: 1 1 E              (K=3)
    ln(1)    = EML(1, EML(EML(1,1), 1))           RPN: 1 1 1 E 1 E E      (K=7)
              = e - ln(exp(e) - 0) = e - e = 0
    EML(EML(1,1), 1) = exp(e) - 0 = exp(e)        RPN: 1 1 E 1 E          (K=5)

For more complex constants you'll need:

    exp(z)   = EML(z, 1)                                                   (K = K(z) + 2)
    ln(z)    = EML(1, EML(EML(1,z), 1))                                    (K = K(z) + 6)
    -z       = exp(ln(0)) - z                requires extended-reals route
    z + w    = needs subtraction/negation chain (depth grows fast)

Extended reals: the IEEE-754 evaluator treats `ln 0 = -∞`, `exp(-∞) = 0`,
which lets the compiler encode subtraction via cancellation:
    EML(ln 0, exp(z)) = exp(-∞) - ln(exp(z)) = 0 - z = -z

USE YOUR THINKING TIME to:
  1. Pick a decomposition strategy and lay it out symbolically.
  2. Lower each piece to pure-EML using the identities above.
  3. Concatenate the RPN tokens carefully.
  4. STACK-WALK every candidate token-by-token: track the integer height
     (start 0; '1' adds 1; 'E' requires height ≥ 2 and decrements by 1; final
     height must equal 1). REJECT candidates that fail this check.
  5. Numerically simulate the candidate's value (in your head or via algebra)
     and reject those that diverge from the target by more than 1e-9.

Submit only candidates that PASSED both checks. Diversity matters across
the batch — try genuinely different decomposition routes.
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
    verified_K: Optional[int]


def analyze(rpn: str, approach: str = "", verified_K: Optional[int] = None) -> CandidateReport:
    rpt = CandidateReport(
        rpn=rpn, parsable=False, K=0, final_height=None,
        error=None, value=None, distance=math.inf, matched=False,
        approach=approach, verified_K=verified_K,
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
    # walk stack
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


def build_round_user_msg(round_num: int, prev: Optional[list[CandidateReport]]) -> str:
    base = (
        f"Find pure-EML representations of √2 = {TARGET_VALUE}.\n\n"
        f"Constraints: only '1' and 'E' tokens, total K ≤ {MAX_K}, must "
        f"evaluate within 1e-9 of the target. Submit {N_CANDIDATES} "
        "structurally diverse candidates via the submit_sqrt2_candidates tool.\n\n"
        "Background (paper Table 4):\n"
        "- Direct exhaustive search reached K=47 without finding √2.\n"
        "- The known compiler form has K=165.\n"
        f"- Optimal K is in [48, 165]; we target K ≤ {MAX_K} (lower half).\n\n"
        "Strategies to consider:\n"
        "  A. √2 = exp(ln(2)/2)   — build 2 in EML, take ln, halve, exp.\n"
        "  B. √2 = exp(ln(2) * 1/2)  — same idea, different intermediate ordering.\n"
        "  C. √2 = sqrt(2) via complex/Euler routes if more compact.\n"
        "  D. EML-specific algebraic compactifications you discover."
    )
    if round_num == 0 or not prev:
        return base
    # Round 2+: per-candidate feedback
    feedback_lines = []
    for i, c in enumerate(prev):
        if c.matched:
            feedback_lines.append(f"  [{i+1:2d}] {c.rpn[:60]} ★ MATCH (K={c.K})")
        elif not c.parsable:
            feedback_lines.append(
                f"  [{i+1:2d}] {c.rpn[:60]}\n"
                f"        BROKEN: {c.error}; final height was {c.final_height}"
            )
        else:
            v_str = f"{c.value.real:+.6f}{c.value.imag:+.3e}j" if c.value is not None else "?"
            feedback_lines.append(
                f"  [{i+1:2d}] {c.rpn[:60]}\n"
                f"        K={c.K}, value={v_str}, distance={c.distance:.4e}"
            )
    return (
        f"{base}\n\n"
        f"=== Round {round_num} feedback ===\n"
        f"Last batch: {sum(1 for c in prev if c.matched)} matches, "
        f"{sum(1 for c in prev if c.parsable)}/{len(prev)} parsable.\n"
        f"Best distance: "
        f"{min((c.distance for c in prev if c.parsable), default=math.inf):.4e}\n\n"
        "Per-candidate analysis:\n"
        + "\n".join(feedback_lines)
        + "\n\nFor this round: study the failures above. Almost all parsable trees "
        "had K<25 — please target K=30-80 where the actual answer lives, but "
        "verify each construction painstakingly before submitting. Use the "
        "thinking budget to actually walk the stack."
    )


def call_opus(client: Anthropic, user_msg: str) -> tuple[Optional[list[dict]], dict]:
    """Single Opus call with thinking + tool use, via streaming (required for >10 min ops).
    Returns (candidates_list, usage_meta)."""
    sys_blocks = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},   # Opus 4.7 uses adaptive + output_config.effort
            extra_body={"output_config": {"effort": "high"}},
            system=sys_blocks,
            messages=[{"role": "user", "content": user_msg}],
            tools=[CANDIDATES_TOOL],
            tool_choice={"type": "auto"},
        ) as stream:
            # Drain events; the SDK accumulates them into the final message.
            for _ in stream:
                pass
            resp = stream.get_final_message()
    except Exception as e:
        return None, {"error": f"{type(e).__name__}: {e}"}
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

    print(f"# √2 pilot with {MODEL} + extended thinking ({THINKING_BUDGET} tok)")
    print(f"# Target √2 = {TARGET_VALUE}, tolerance {TOLERANCE}, K ≤ {MAX_K}")
    print(f"# Hard cost cap: ${COST_CAP_USD}")
    print()

    client = Anthropic()
    total_cost = 0.0
    history: list[CandidateReport] = []

    for round_num in range(2):
        if total_cost > COST_CAP_USD:
            print(f"\n[budget cap hit at ${total_cost:.4f} — stopping]")
            break
        print(f"=== Round {round_num} ===")
        user_msg = build_round_user_msg(round_num, history if round_num > 0 else None)
        cands, meta = call_opus(client, user_msg)
        if "error" in meta:
            print(f"  API error: {meta['error']}")
            break
        cost = meta["cost"]
        total_cost += cost
        print(
            f"  in={meta['in_tokens']}  out={meta['out_tokens']}  "
            f"cache_r={meta['cache_r']}  cost=${cost:.4f}  total=${total_cost:.4f}"
        )

        history = []
        for c in cands or []:
            rpn = c.get("rpn", "") if isinstance(c, dict) else ""
            approach = c.get("approach", "") if isinstance(c, dict) else ""
            vk = c.get("verified_K") if isinstance(c, dict) else None
            history.append(analyze(rpn, approach, vk))

        # report
        for i, r in enumerate(history):
            tag = "✓" if r.matched else ("·" if r.parsable else "✗")
            v = f"{r.value.real:+.6f}" if r.value is not None and r.value is not None else "?"
            d = f"d={r.distance:.3e}" if r.parsable else r.error or ""
            print(f"  {tag} [{i+1:2d}] K={r.K:>3} val={v:<10} {d:<25} rpn={r.rpn[:60]}")
            if r.approach:
                print(f"        approach: {r.approach[:120]}")

        any_match = any(r.matched for r in history)
        if any_match:
            wins = sorted([r for r in history if r.matched], key=lambda r: r.K)
            print(f"\n★★★ MATCH FOUND in round {round_num} ★★★")
            for w in wins:
                print(f"   K={w.K}  RPN={w.rpn}")
                print(f"   approach: {w.approach}")
            print(f"\n  Min K = {wins[0].K}")
            if wins[0].K < 165:
                print(f"  Beats compiler upper bound (165) by {165-wins[0].K} tokens.")
            print(f"  Total cost: ${total_cost:.4f}")
            return 0

    print("\n=== FINAL: no exact match ===")
    if history:
        finite = sorted(
            [(r.distance, r.K, r.rpn) for r in history if r.parsable],
            key=lambda x: x[0],
        )
        if finite:
            d, k, rpn = finite[0]
            print(f"  best non-match: distance={d:.6e}, K={k}")
            print(f"  rpn: {rpn}")
    print(f"  Total cost: ${total_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
