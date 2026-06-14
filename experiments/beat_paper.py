"""Systematically check our K≤15 corpus against paper Table 4 entries.

For each paper-listed target:
  1. Compile via author's compiler → reference pure-EML tree.
  2. Compute signature at our 4-probe set.
  3. Look up signature in our K≤15 corpus.
  4. Report:
       - paper.compiler_K (what the compiler emits)
       - paper.search_K   (paper's lower bound from direct search)
       - corpus_K         (smallest K we have for that signature)
       - verdict: BEATS / matches / not-in-corpus

A "BEATS!" line for a paper-listed search-K means: we found a strictly shorter
pure-EML tree at our 4-probe equivalence than paper reports. Such a hit is a
new result.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import default_probes, signature
from eml.compiler import compile_formula


# Paper Table 4 (compiler_K, search_K) for everything we can test.
# search_K of '>N' means timeout (search reached K=N and didn't find).
PAPER_TABLE4 = [
    # constants
    ("1",          "1",            1,    1),
    ("0",          "0",            7,    7),
    ("-1",         "-1",           17,   15),
    ("2",          "2",            27,   19),
    ("-2",         "-2",           43,   27),
    ("e",          "E",            3,    3),
    ("π",          "Pi",           193,  ">53"),
    ("i",          "I",            131,  ">55"),
    ("√2",         "Sqrt[2]",      165,  ">47"),
    # unary
    ("x",          "x",            1,    9),
    ("e^x",        "Exp[x]",       3,    3),
    ("ln(x)",      "Log[x]",       7,    7),
    ("-x",         "Minus[x]",     57,   15),
    ("1/x",        "Inv[x]",       65,   15),
    ("x-1",        "x - 1",        43,   11),
    ("x+1",        "x + 1",        27,   19),
    ("x/2",        "Half[x]",      131,  27),
    ("2x",         "2*x",          131,  19),
    ("√x",         "Sqrt[x]",      139,  ">35"),
    ("x²",         "Sqr[x]",       75,   17),
    # binary
    ("x-y",        "Subtract[x,y]", 83,  11),
    ("x+y",        "Plus[x,y]",     27,  19),
    ("x*y",        "Times[x,y]",    41,  17),
    ("x/y",        "Divide[x,y]",   105, 17),
    ("x^y",        "Power[x,y]",    49,  25),
    ("log_x y",    "Log[x,y]",      117, 29),
    ("(x+y)/2",    "Avg[x,y]",      287, ">27"),
    ("hypot",      "Hypot[x,y]",    175, ">27"),
]


def parse_search_k(s):
    if isinstance(s, int):
        return s, False
    if isinstance(s, str) and s.startswith(">"):
        return int(s[1:]), True
    return None, None


def main():
    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/corpus_a2_k15.jsonl"
    print(f"Loading corpus {corpus_path}...")
    by_sig = {}
    with open(corpus_path) as f:
        for line in f:
            rec = json.loads(line)
            sig = tuple(tuple(p) for p in rec["signature"])
            existing = by_sig.get(sig)
            if existing is None or rec["k"] < existing[1]:
                by_sig[sig] = (rec["rpn"], rec["k"])
    print(f"  {len(by_sig)} signatures loaded")
    print()

    probes = default_probes(2)
    print(f"{'name':<10} {'formula':<14} {'paper.cK':>9} {'paper.sK':>10} {'corpus.K':>9} {'verdict':<14} rpn")
    print("-" * 110)
    n_beats = n_match = n_loss = n_missing = 0
    for name, formula, comp_k, search_k in PAPER_TABLE4:
        try:
            tree = compile_formula(formula)
            sig = signature(tree, probes)
        except Exception as e:
            print(f"{name:<10} {formula:<14} compile_err: {e}")
            continue
        if sig is None:
            print(f"{name:<10} {formula:<14} sig=None")
            continue

        record = by_sig.get(sig)
        sk_int, is_timeout = parse_search_k(search_k)

        if record is None:
            verdict = "not-in-K≤15"
            if is_timeout and sk_int is not None and sk_int <= 15:
                # Paper says timeout at K=N, but we'd expect target at K>N
                # which is consistent with our K≤15 corpus not containing it.
                pass
            n_missing += 1
            print(f"{name:<10} {formula:<14} {comp_k:>9} {str(search_k):>10} {'—':>9} {verdict:<14}")
            continue

        rpn, k = record
        verdict = ""
        if is_timeout:
            # Paper timed out at K=sk_int; we found at K=k. If k <= sk_int that's
            # impossible (paper exhaustively searched K≤sk_int and didn't find);
            # if k > sk_int, our find is *new* — extends the lower bound.
            if k <= sk_int:
                verdict = "DISAGREES"  # would contradict paper
            else:
                verdict = f"NEW@K{k}"   # paper had no value, we provide one
                n_beats += 1
        else:
            if k < sk_int:
                verdict = f"BEATS! (-{sk_int-k})"
                n_beats += 1
            elif k == sk_int:
                verdict = "matches"
                n_match += 1
            else:
                verdict = "loses"
                n_loss += 1
        print(f"{name:<10} {formula:<14} {comp_k:>9} {str(search_k):>10} {k:>9} {verdict:<14} {rpn[:50]}")

    print()
    print(f"Tally: {n_beats} beats/new, {n_match} matches, {n_loss} losses, "
          f"{n_missing} not-in-K≤15")
    return 0


if __name__ == "__main__":
    sys.exit(main())
