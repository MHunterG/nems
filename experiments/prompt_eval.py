"""Prompt-engineering experiment for the tree-proposal LLM mode.

Goal (Phase 4 Step 1, ~$3 budget): pick a prompt that, on Times(x, y), produces
a batch of 10 RPN-format candidate trees with ≥30% valid+diverse+finite hits.

Methodology
-----------
For each prompt variant:
  * 3 independent API calls (variance estimate).
  * Each call asks Sonnet for 10 EML RPN-string candidates via forced tool_use.
  * Each candidate is parsed, evaluated at default arity-2 probes, scored:
      - parsable : the RPN string lexes + balances on the EML stack machine
      - distinct : count of distinct (canonical) trees in the batch
      - finite   : signature() returned a non-None tuple at all probes
      - match    : signature equals target signature → exact recovery

Output
------
A markdown table per prompt with the 4 metrics and total cost. The "winner"
is the prompt with the highest combined score that fits the $3 budget.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

# Make project importable when invoked as `python experiments/prompt_eval.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anthropic import Anthropic

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.rpn import EML_TOKEN, from_rpn, validate_prefix
from eml.tree import Node, depth as node_depth, size as node_size

MODEL = "claude-sonnet-4-6"
TARGET_FORMULA = "Times[x, y]"
N_CANDIDATES = 10
N_TRIALS = 3
MAX_K = 27
VOCAB = ["1", "x", "y", "E"]

# Pricing for cost estimate (Sonnet 4.6, $/Mtok)
PRICE_IN = 3.0
PRICE_OUT = 15.0
PRICE_CACHE_R = 0.30
PRICE_CACHE_W = 3.75


# ----- Tool schema (forced structured output) ----------------------------

CANDIDATES_TOOL = {
    "name": "submit_candidates",
    "description": (
        "Submit candidate EML trees as RPN strings that compute the requested target. "
        "Each RPN string uses tokens from {{'1', 'x', 'y', 'E'}}; 'E' applies the binary "
        "EML operator and requires stack-height ≥ 2 at that position."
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
                                "RPN tokens separated by spaces, e.g. '1 1 x E 1 E E' "
                                "for ln(x). Total tokens (Kolmogorov K) ≤ "
                                f"{MAX_K}."
                            ),
                        },
                        "comment": {"type": "string"},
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


# ----- Prompt variants ---------------------------------------------------

EML_DEF = (
    "EML(a, b) = exp(a) - ln(b), evaluated over complex numbers (principal "
    "branch of ln). Together with the constant 1 it is functionally complete "
    "for elementary functions on the real axis."
)

WITNESSES = (
    "Useful identities (RPN length K in parens):\n"
    "  e^z       = EML(z, 1)                          RPN 'z 1 E' (K=3)\n"
    "  ln z      = EML(1, EML(EML(1,z), 1))            RPN '1 1 z E 1 E E' (K=7)\n"
    "  e         = EML(1, 1)                           RPN '1 1 E' (K=3)\n"
)

PROMPTS: list[tuple[str, str, str]] = []  # (name, system, user)


def _user_for(target: str, extra: str = "") -> str:
    return (
        f"Target: produce {N_CANDIDATES} different RPN strings that, when parsed "
        f"as an EML tree, compute exactly {target} on the real axis. Total RPN "
        f"length per candidate ≤ {MAX_K}. Vocabulary: 1, x, y, E. {extra}\n\n"
        "Hand off the {N} candidates by calling the submit_candidates tool — the "
        "RPN strings go into the `rpn` field of each candidate."
    ).replace("{N}", str(N_CANDIDATES))


# A — bare-bones, just the operator definition
PROMPTS.append((
    "A_bare",
    f"You generate EML symbolic-regression candidates. {EML_DEF}",
    _user_for(TARGET_FORMULA),
))

# B — definition + witness identities (few-shot)
PROMPTS.append((
    "B_witnesses",
    f"You generate EML symbolic-regression candidates. {EML_DEF}\n\n{WITNESSES}",
    _user_for(TARGET_FORMULA),
))

# C — emphasise diversity explicitly
PROMPTS.append((
    "C_diverse",
    f"You generate EML symbolic-regression candidates. {EML_DEF}\n\n{WITNESSES}",
    _user_for(
        TARGET_FORMULA,
        extra=(
            "Diversity matters: vary the structural shape across candidates "
            "(different tree depths, different placements of the variables, "
            "different intermediate sub-expressions). Avoid trivially-equal "
            "rewrites of the same template."
        ),
    ),
))

# D — algorithmic decomposition hint
PROMPTS.append((
    "D_decomp",
    f"You generate EML symbolic-regression candidates. {EML_DEF}\n\n{WITNESSES}\n\n"
    "Decomposition strategy: x*y = exp(ln(x) + ln(y)). Use the witness identities "
    "above to lower each piece (ln, exp, +) into pure EML, then combine. Several "
    "non-equivalent compositions are usually possible; emit all of them.",
    _user_for(TARGET_FORMULA),
))

# E — strict numeric correctness instruction
PROMPTS.append((
    "E_numeric",
    f"You generate EML symbolic-regression candidates. {EML_DEF}\n\n{WITNESSES}\n\n"
    "Each emitted candidate MUST evaluate (over complex doubles, principal branch) "
    "to the exact target value at every test point. Trees that overflow exp or "
    "log(0) on common probes (e.g. x=1.3, y=0.7) are useless — skip such forms.",
    _user_for(TARGET_FORMULA),
))

# F — strong scaffold combining D + E + diversity
PROMPTS.append((
    "F_combo",
    f"You generate EML symbolic-regression candidates.\n\n{EML_DEF}\n\n{WITNESSES}\n\n"
    "When asked for candidates of a target T:\n"
    "  1. Recall how T decomposes into elementary primitives (ln, exp, +, -, ·).\n"
    "  2. Lower each primitive into the EML/{1} basis using the witness identities.\n"
    "  3. Plug them together. Usually several inequivalent EML programs exist for "
    "the same T — emit a structurally diverse set.\n"
    "  4. Self-check: every candidate must produce a finite value when evaluated "
    "on real probes like (x=1.3, y=0.7) or (x=0.8+0.2i, y=1.1).\n"
    f"  5. Keep RPN length ≤ {MAX_K}.",
    _user_for(TARGET_FORMULA),
))

# G — extreme verbose with worked example for x*y
PROMPTS.append((
    "G_worked",
    f"You generate EML symbolic-regression candidates.\n\n{EML_DEF}\n\n{WITNESSES}\n\n"
    "Worked example for x*y:\n"
    "  ln(x) = '1 1 x E 1 E E'  (K=7)\n"
    "  ln(y) = '1 1 y E 1 E E'  (K=7)\n"
    "  exp(z) = 'z 1 E'\n"
    "  Sum a+b lowers to a more involved chain; one shortest known form for x*y "
    "lives at K≈17 per the paper. Find compact RPN expressions in this style.",
    _user_for(TARGET_FORMULA),
))

# H — minimal + emphasise tool call
PROMPTS.append((
    "H_concise",
    f"{EML_DEF} Generate diverse EML/{{1}} RPN candidates for the requested target. "
    "Use only tokens 1, x, y, E.",
    _user_for(TARGET_FORMULA),
))


# ----- Candidate parsing & scoring ---------------------------------------

@dataclass
class CandidateResult:
    raw: str
    parsable: bool = False
    parse_err: Optional[str] = None
    tree: Optional[Node] = None
    K: int = 0
    sig_finite: bool = False
    matched: bool = False


def _tokenize_rpn(s: str) -> list[str]:
    s = s.strip()
    if not s:
        return []
    if " " in s or "\t" in s or "\n" in s:
        return s.split()
    return list(s)


def evaluate_candidate(rpn: str, target_sig) -> CandidateResult:
    res = CandidateResult(raw=rpn)
    tokens = _tokenize_rpn(rpn)
    if not tokens:
        res.parse_err = "empty"
        return res
    try:
        h = validate_prefix(tokens)
    except ValueError as e:
        res.parse_err = f"validate: {e}"
        return res
    if h != 1:
        res.parse_err = f"final stack height {h}"
        return res
    try:
        tree = from_rpn(tokens)
    except Exception as e:
        res.parse_err = f"build: {e}"
        return res
    res.parsable = True
    res.tree = tree
    res.K = node_size(tree)
    sig = signature(tree, default_probes(2))
    res.sig_finite = sig is not None
    if sig is not None and target_sig is not None and sig == target_sig:
        res.matched = True
    return res


# ----- Driving loop ------------------------------------------------------

@dataclass
class TrialMetrics:
    parsable: int = 0
    distinct_trees: int = 0
    finite: int = 0
    matched: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    cache_r: int = 0
    cache_w: int = 0
    error: Optional[str] = None
    parse_errs: list[str] = field(default_factory=list)
    matched_rpns: list[str] = field(default_factory=list)


def run_trial(client: Anthropic, system: str, user: str, target_sig) -> TrialMetrics:
    m = TrialMetrics()
    sys_blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=sys_blocks,
            messages=[{"role": "user", "content": user}],
            tools=[CANDIDATES_TOOL],
            tool_choice={"type": "tool", "name": CANDIDATES_TOOL["name"]},
        )
    except Exception as e:
        m.error = f"{type(e).__name__}: {str(e)[:200]}"
        return m

    usage = resp.usage
    m.in_tokens = usage.input_tokens
    m.out_tokens = usage.output_tokens
    m.cache_r = getattr(usage, "cache_read_input_tokens", 0) or 0
    m.cache_w = getattr(usage, "cache_creation_input_tokens", 0) or 0

    candidates: list[dict] = []
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use":
            inp = block.input
            if isinstance(inp, dict) and isinstance(inp.get("candidates"), list):
                candidates = inp["candidates"]
                break

    seen_canonical: set[Any] = set()
    for c in candidates:
        rpn = c.get("rpn", "") if isinstance(c, dict) else ""
        r = evaluate_candidate(rpn, target_sig)
        if r.parsable:
            m.parsable += 1
            key = _canon_key(r.tree)
            if key not in seen_canonical:
                seen_canonical.add(key)
                m.distinct_trees += 1
            if r.sig_finite:
                m.finite += 1
                if r.matched:
                    m.matched += 1
                    m.matched_rpns.append(rpn)
        else:
            m.parse_errs.append(f"{rpn[:30]!r}: {r.parse_err}")
    return m


def _canon_key(tree: Node) -> tuple:
    sig = signature(tree, default_probes(2))
    return (sig, node_size(tree)) if sig is not None else ("junk", node_size(tree))


def cost_of(m: TrialMetrics) -> float:
    return (
        m.in_tokens * PRICE_IN / 1_000_000
        + m.out_tokens * PRICE_OUT / 1_000_000
        + m.cache_r * PRICE_CACHE_R / 1_000_000
        + m.cache_w * PRICE_CACHE_W / 1_000_000
    )


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1
    target_tree = compile_formula(TARGET_FORMULA)
    target_sig = signature(target_tree, default_probes(2))
    print(f"# Target: {TARGET_FORMULA}")
    print(f"# Compiler tree K={node_size(target_tree)} depth={node_depth(target_tree)}")
    print(f"# Target signature: {target_sig}")
    print(f"# Probes: arity-2 default ({len(default_probes(2))} points)")
    print(f"# {len(PROMPTS)} prompt variants × {N_TRIALS} trials × {N_CANDIDATES} cands\n")

    client = Anthropic()
    grand_total_cost = 0.0
    summary: list[dict] = []
    for name, system, user in PROMPTS:
        trials: list[TrialMetrics] = []
        for t in range(N_TRIALS):
            m = run_trial(client, system, user, target_sig)
            trials.append(m)
            cost = cost_of(m)
            grand_total_cost += cost
            err = f" ERR={m.error}" if m.error else ""
            print(
                f"  {name} t{t+1}: parsable={m.parsable}/{N_CANDIDATES} "
                f"distinct={m.distinct_trees} finite={m.finite} match={m.matched} "
                f"in={m.in_tokens} out={m.out_tokens} cache_r={m.cache_r} "
                f"${cost:.4f}{err}"
            )
            if m.matched_rpns:
                for r in m.matched_rpns:
                    print(f"     ✓ MATCH: {r}")
            time.sleep(0.5)  # gentle on rate limits

        avg = lambda xs: sum(xs) / max(len(xs), 1)  # noqa: E731
        summary.append({
            "prompt": name,
            "parsable": avg([t.parsable for t in trials]),
            "distinct": avg([t.distinct_trees for t in trials]),
            "finite": avg([t.finite for t in trials]),
            "matched": avg([t.matched for t in trials]),
            "cost": sum(cost_of(t) for t in trials),
            "errors": sum(1 for t in trials if t.error),
        })
        print()

    print("=" * 80)
    print(f"{'prompt':<14} {'parse':>6} {'dist':>6} {'finite':>7} {'match':>6} {'cost':>9}")
    for r in summary:
        print(
            f"{r['prompt']:<14} {r['parsable']:>6.1f} {r['distinct']:>6.1f} "
            f"{r['finite']:>7.1f} {r['matched']:>6.1f} ${r['cost']:>7.4f}"
        )
    print("=" * 80)
    print(f"# total cost: ${grand_total_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
