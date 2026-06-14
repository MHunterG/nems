"""Diagnostic: dump every candidate Sonnet returns for Sub/Times so we can
see *what* the model is producing, not just aggregate metrics.

Cost: ~$0.05 (3 prompts × 2 targets × 1 trial × 10 cands).
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anthropic import Anthropic

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula
from eml.numeric import evaluate
from eml.rpn import to_rpn_str
from eml.tree import depth as node_depth, size as node_size

from experiments.prompt_eval import (
    CANDIDATES_TOOL,
    EML_DEF,
    PROMPTS,
    WITNESSES,
    evaluate_candidate,
    cost_of,
    TrialMetrics,
    run_trial,
    PRICE_IN, PRICE_OUT, PRICE_CACHE_R, PRICE_CACHE_W,
)


MODEL = "claude-sonnet-4-6"
TARGETS = [
    ("Subtract[x, y]", 2, 11),   # paper Table 4: K=11 minimum
    ("Times[x, y]", 2, 17),       # paper Table 4: K=17 minimum
]

# Take the top three prompts from prompt_eval.py
SELECTED = [name for name in ("A_bare", "H_concise", "G_worked")]
SELECTED_PROMPTS = [(name, sys_p, usr_p) for name, sys_p, usr_p in PROMPTS if name in SELECTED]


def _user_for_target(target: str, max_k: int) -> str:
    return (
        f"Target: produce 10 different RPN strings that compute exactly {target} "
        f"on the real axis. Total RPN length per candidate ≤ {max_k}. "
        f"Vocabulary: 1, x, y, E. Hand off the candidates by calling the "
        f"submit_candidates tool — RPN strings go into the rpn field."
    )


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    client = Anthropic()
    total_cost = 0.0

    for target_str, arity, paper_min_k in TARGETS:
        target_tree = compile_formula(target_str)
        target_sig = signature(target_tree, default_probes(arity))
        compiler_k = node_size(target_tree)
        max_k = max(paper_min_k * 2, 27)
        print(f"\n=================== TARGET: {target_str} ===================")
        print(f"compiler K={compiler_k}, paper-min K={paper_min_k}, our cap K≤{max_k}")
        print(f"target_sig={target_sig}")

        for name, sys_prompt, _ in SELECTED_PROMPTS:
            user = _user_for_target(target_str, max_k)
            print(f"\n--- prompt {name} ---")
            sys_blocks = [{"type": "text", "text": sys_prompt, "cache_control": {"type": "ephemeral"}}]
            try:
                resp = client.messages.create(
                    model=MODEL, max_tokens=2000,
                    system=sys_blocks,
                    messages=[{"role": "user", "content": user}],
                    tools=[CANDIDATES_TOOL],
                    tool_choice={"type": "tool", "name": CANDIDATES_TOOL["name"]},
                )
            except Exception as e:
                print(f"  ERR: {e}")
                continue

            usage = resp.usage
            cost = (
                usage.input_tokens * PRICE_IN / 1e6
                + usage.output_tokens * PRICE_OUT / 1e6
                + (getattr(usage, "cache_read_input_tokens", 0) or 0) * PRICE_CACHE_R / 1e6
                + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * PRICE_CACHE_W / 1e6
            )
            total_cost += cost

            cands = []
            for block in resp.content:
                if getattr(block, "type", None) == "tool_use":
                    cands = block.input.get("candidates", [])
                    break

            print(f"  ${cost:.4f}, {len(cands)} candidates returned")
            for i, c in enumerate(cands):
                rpn = c.get("rpn", "") if isinstance(c, dict) else ""
                comment = c.get("comment", "") if isinstance(c, dict) else ""
                r = evaluate_candidate(rpn, target_sig)
                marker = "✓" if r.matched else ("·" if r.sig_finite else "✗" if r.parsable else "?")
                if r.parsable and r.sig_finite:
                    sig = signature(r.tree, default_probes(arity))
                    val_at_probe0 = evaluate(r.tree, default_probes(arity)[0])
                    detail = f"K={r.K} val@p0={val_at_probe0}"
                elif r.parsable:
                    detail = f"K={r.K} non-finite"
                else:
                    detail = f"parse_err: {r.parse_err}"
                print(f"   {marker} [{i+1:2d}] {rpn[:70]:<70} | {detail}")
                if comment:
                    print(f"        comment: {comment[:120]}")
            time.sleep(0.5)

    print(f"\n# total cost: ${total_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
