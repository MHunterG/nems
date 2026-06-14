"""√2 pilot — Phase 5 stretch experiment.

Per paper Table 4: √2 has direct-search lower bound K>47 and compiler upper
bound K=165. Optimal K is in [48, 165]. We ask Sonnet for 10 pure-EML RPN
candidates of K≤80 and check whether any evaluates to √2 within 1e-9.

Stakes:
  * Found at K<165: new result vs paper's reported compiler bound
  * Found at K close to 48: major improvement, near-optimal
  * Not found: clean negative; move on to HARD tier

Cost target: $1-2 (single API call typically <$0.03; budget allows for 1 follow-up).
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anthropic import Anthropic

from eml.numeric import evaluate
from eml.rpn import EML_TOKEN, from_rpn, validate_prefix
from eml.tree import Node, size as node_size

from experiments.prompt_eval import (
    PRICE_CACHE_R, PRICE_CACHE_W, PRICE_IN, PRICE_OUT,
)

MODEL = "claude-sonnet-4-6"
TARGET_VALUE = math.sqrt(2)
TOLERANCE = 1e-9
MAX_K = 80
N_CANDIDATES = 15

CANDIDATES_TOOL = {
    "name": "submit_sqrt2_candidates",
    "description": (
        "Submit candidate pure-EML RPN strings for the constant √2. "
        "Each candidate must use only the tokens '1' and 'E' "
        "(E = binary EML operator)."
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
                                "for the constant e. Only '1' and 'E' allowed. "
                                f"Total length K ≤ {MAX_K}."
                            ),
                        },
                        "approach": {
                            "type": "string",
                            "description": "One-line decomposition strategy.",
                        },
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

SYSTEM = (
    "You are a symbolic-search expert producing pure-EML representations of "
    "mathematical constants.\n\n"
    "EML(x, y) = exp(x) - ln(y). Pure EML grammar uses only the literal '1' "
    "(constant) and 'E' (the binary EML operator). The pair {1, E} is "
    "functionally complete for elementary functions on the real axis.\n\n"
    "Useful pure-EML identities (RPN length K in parens):\n"
    "  e         = EML(1, 1)                    RPN '1 1 E'           (K=3)\n"
    "  e^z       = EML(z, 1)                    RPN 'z 1 E'           (K=3)\n"
    "  ln z      = EML(1, EML(EML(1,z), 1))      RPN '1 1 z E 1 E E'   (K=7)\n"
    "  0         = ln(1) = EML(1, EML(EML(1,1), 1))  RPN '1 1 1 1 E 1 E E E' wrong;\n"
    "              actually ln(1) requires applying the ln-template to 1: K=15.\n"
    "  -z        = 0 - z, requires extended-reals chain through ln(0) = -∞.\n"
    "  z + w     = EML(ln z, EML(0, w))         requires nested ln/sub chain.\n\n"
    "Stack semantics: '1' pushes the constant 1; 'E' pops top two and pushes "
    "exp(left) - ln(right). A complete RPN program leaves stack height 1.\n\n"
    "Numerical convention: evaluation uses IEEE-754 complex128 with extended "
    "reals (`ln 0 = -∞`, `exp(-∞) = 0`). Intermediate inf values can cancel "
    "to a finite final value via the EML algebraic identity exp(-∞) - ln(z) = "
    "-ln(z), which is the trick the compiler uses to encode subtraction and "
    "negation."
)


def parse_and_eval(rpn: str) -> tuple[bool, float, int, str]:
    """Returns (matches, distance, K, error_or_value)."""
    s = rpn.strip()
    if not s:
        return False, math.inf, 0, "empty"
    tokens = s.split() if " " in s or "\t" in s or "\n" in s else list(s)
    # Pure-EML check: only '1' and 'E'
    impure = [t for t in tokens if t not in ("1", "E")]
    if impure:
        return False, math.inf, 0, f"non-pure tokens: {impure[:5]}"
    try:
        h = validate_prefix(tokens)
    except ValueError as e:
        return False, math.inf, 0, f"validate: {e}"
    if h != 1:
        return False, math.inf, 0, f"final height {h}"
    try:
        tree = from_rpn(tokens)
    except Exception as e:
        return False, math.inf, 0, f"build: {e}"
    K = node_size(tree)
    v = evaluate(tree, {})
    if v is None:
        return False, math.inf, K, "non-finite eval"
    if abs(v.imag) > TOLERANCE:
        return False, math.inf, K, f"imag={v.imag:.3e}"
    dist = abs(v.real - TARGET_VALUE)
    return dist < TOLERANCE, dist, K, f"value={v.real:.10f}"


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    user_msg = (
        f"Find pure-EML expressions for √2 = {TARGET_VALUE}.\n\n"
        "Constraints from prior research (paper Table 4):\n"
        "- Lower bound: direct exhaustive search has reached K=47 without "
        "finding √2 (no representation of length ≤47 exists or was missed).\n"
        "- Upper bound: the symbolic compiler emits a representation of K=165.\n"
        "- The optimal K is somewhere in [48, 165]. Any K<165 is a new result.\n"
        f"- Your candidates must have K ≤ {MAX_K}, so we target the lower half "
        "of the gap.\n\n"
        "Decomposition strategies to explore:\n"
        "  A. √2 = exp((ln 2) / 2). Build 2 in EML, take ln, halve, exp.\n"
        "  B. √2 = 2^(1/2) = e^(ln 2 · 1/2). Same idea via Power identity.\n"
        "  C. Through Euler-related routes that use ln(-1) = iπ branch tricks.\n"
        "  D. Algebraic identities specific to EML — e.g. EML(EML(1,1), z) "
        "constructions that compactly encode small rationals.\n\n"
        "Build 2 in pure EML: per paper, 2 has minimum K=19 form. ln(2) wraps "
        "with K=6 (the ln template). Halving an expression z requires the chain "
        "for division which is non-trivial.\n\n"
        f"Submit {N_CANDIDATES} structurally diverse candidates via "
        "submit_sqrt2_candidates. Each candidate's `rpn` field must use ONLY "
        "the tokens '1' and 'E', space-separated. Each must evaluate (in IEEE-754 "
        f"complex128 with extended reals) to {TARGET_VALUE} within 1e-9. Prefer "
        "smaller K when possible — we are explicitly trying to beat the K=165 "
        "upper bound."
    )

    print(f"# Pilot: search for pure-EML representation of √2 = {TARGET_VALUE}")
    print(f"# Target K ≤ {MAX_K}, tolerance 1e-9, 1 API call, 15 candidates.")
    print()

    client = Anthropic()
    sys_blocks = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=sys_blocks,
            messages=[{"role": "user", "content": user_msg}],
            tools=[CANDIDATES_TOOL],
            tool_choice={"type": "tool", "name": CANDIDATES_TOOL["name"]},
        )
    except Exception as e:
        print(f"API ERROR: {type(e).__name__}: {e}")
        return 1

    usage = resp.usage
    cost = (
        usage.input_tokens * PRICE_IN / 1e6
        + usage.output_tokens * PRICE_OUT / 1e6
        + (getattr(usage, "cache_read_input_tokens", 0) or 0) * PRICE_CACHE_R / 1e6
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * PRICE_CACHE_W / 1e6
    )
    cands = []
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use":
            cands = block.input.get("candidates", [])
            break

    print(f"Got {len(cands)} candidates. Cost: ${cost:.4f}")
    print(f"  in_tok={usage.input_tokens}  out_tok={usage.output_tokens}  cache_r={getattr(usage,'cache_read_input_tokens',0)}")
    print()

    matches: list[tuple[int, str, str]] = []
    for i, c in enumerate(cands):
        rpn = c.get("rpn", "") if isinstance(c, dict) else ""
        approach = c.get("approach", "") if isinstance(c, dict) else ""
        ok, dist, K, info = parse_and_eval(rpn)
        flag = "✓ MATCH" if ok else ("·" if dist != math.inf else "✗")
        print(f"  {flag} [{i+1:2d}] K={K:>3}  {info[:50]:<50}")
        if approach:
            print(f"        approach: {approach[:120]}")
        print(f"        rpn[:80]: {rpn[:80]}")
        if ok:
            matches.append((K, rpn, approach))
        print()

    print("=" * 70)
    if matches:
        matches.sort()
        kmin, rpn_min, approach_min = matches[0]
        print(f"★ SUCCESS — found √2 at K={kmin}")
        print(f"  RPN ({len(rpn_min)} chars): {rpn_min}")
        print(f"  Approach: {approach_min}")
        if kmin < 165:
            print(f"  This BEATS the paper's compiler upper bound (K=165) by {165-kmin} tokens.")
        if kmin <= 48:
            print(f"  This is essentially optimal (paper lower bound was K>47).")
    else:
        print("no exact-match candidates found")
        finite = sorted([(parse_and_eval(c.get("rpn",""))[1], c.get("rpn","")) for c in cands])
        if finite and finite[0][0] != math.inf:
            print(f"  closest miss: distance={finite[0][0]:.6e}")
            print(f"  rpn: {finite[0][1][:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
