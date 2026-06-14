"""Lower extended-vocab found trees back to pure EML, compare K to paper Table 4.

Goal: for each target where we found a short extended-vocab tree, mechanically
lower it through the author's identity chain and count the resulting pure-EML K.
Then compare against paper Table 4:
  * compiler K  — what the author's compiler emits (typically large)
  * search K    — what direct exhaustive search reached (paper's lower bound;
                  >N means search timed out at N+1 without finding shorter)

A "BEATS!" mark means our lowered pure-EML form is strictly shorter than the
paper's reported search-K. That would be a new result. Realistically we expect
no beating because the same identity chain is used — but it's worth checking
in case our decomposition path collapses via sympy simplification.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml import _compiler_vendored as v
from eml.compiler import parse_eml_string
from eml.tree import Const, Eml, Node, Op, Var, size as node_size


# Map our Op-names to compiler primitive lowerings (each operates on EML strings).
OP_LOWER = {
    "Plus":   v.eml_add,
    "Minus":  v.eml_sub,
    "Times":  v.eml_mul,
    "Divide": v.eml_div,
    "Power":  v.eml_pow,
    "Neg":    v.eml_neg,
    "Inv":    v.eml_inv,
    "Exp":    v.eml_exp,
    "Log":    v.eml_log,
    "Sqr":    lambda z: v.eml_mul(z, z),
    "Sqrt":   lambda z: v.eml_pow(z, v.eml_rational(1, 2)),
    "Half":   lambda z: v.eml_div(z, v.eml_int(2)),
    "Tanh":   v.eml_tanh,
    "Sinh":   v.eml_sinh,
    "Cosh":   v.eml_cosh,
    "ArcTan": v.eml_atan,
    # Sin/Cos/Tan/ArcSin/ArcCos/ArcSinh/ArcCosh/ArcTanh would need sympy lowering;
    # for those we let the comparison route through eml_compile_from_string.
}

CONST_LOWER = {
    "1": "1",
    "0": v.eml_zero,
    "E": v.eml_const_E,
    "I": v.eml_const_I,
    "Pi": v.eml_const_Pi,
}


def lower(node: Node) -> str | None:
    """Recursively lower a Node to a pure-EML string.  Returns None if any
    sub-op is unsupported by the manual lowering table."""
    if isinstance(node, Const):
        if node.value == "1":
            return "1"
        c = CONST_LOWER.get(node.value)
        if c is not None:
            return c() if callable(c) else c
        try:
            return v.eml_int(int(node.value))
        except ValueError:
            pass
        return None
    if isinstance(node, Var):
        return node.name
    if isinstance(node, Eml):
        L = lower(node.left)
        R = lower(node.right)
        if L is None or R is None:
            return None
        return v.EML(L, R)
    if isinstance(node, Op):
        fn = OP_LOWER.get(node.name)
        if fn is None:
            return None
        children = [lower(a) for a in node.args]
        if any(c is None for c in children):
            return None
        return fn(*children)
    return None


def k_of(eml_str: str | None) -> int | str:
    if eml_str is None:
        return "n/a"
    try:
        tree = parse_eml_string(eml_str)
        return node_size(tree)
    except Exception as e:
        return f"ERR:{type(e).__name__}"


def k_via_compiler_string(formula: str) -> int | str:
    """Run the author's full compiler on a Wolfram-style formula and count K
    of the resulting pure-EML tree."""
    try:
        s = v.eml_compile_from_string(formula)
        return node_size(parse_eml_string(s))
    except Exception as e:
        return f"ERR:{type(e).__name__}"


# ----- Targets and our findings ------------------------------------------

# Paper Table 4 numbers (from the article-reading agent's summary):
#   compiler_k = K of compile_from_string output
#   search_k   = shortest K direct exhaustive search reached
#                (string form for ">N" timeouts; int otherwise)
ROWS = [
    # (name, formula_for_compiler, paper_compiler_K, paper_search_K,
    #  our_direct_pureEML_K, our_extended_tree)
    ("e",          "E",                 3,    3,    3,
        Eml(Const("1"), Const("1"))),
    ("exp(x)",     "Exp[x]",            3,    3,    3,
        Eml(Var("x"), Const("1"))),
    ("ln(x)",      "Log[x]",            7,    7,    7,
        Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1")))),
    ("Sub(x,y)",   "Subtract[x,y]",     83,   11,   11,
        # Sonnet pilot found this at K=11
        Eml(Eml(Const("1"), Eml(Eml(Const("1"), Var("x")), Const("1"))),
            Eml(Var("y"), Const("1")))),
    # ----- extended-vocab finds, no direct pure-EML K --------------------
    ("Plus(x,y)",  "Plus[x,y]",         27,   19,   None,
        Op("Plus", (Var("x"), Var("y")))),
    ("Times(x,y)", "Times[x,y]",        41,   17,   None,
        Op("Times", (Var("x"), Var("y")))),
    ("Divide(x,y)","Divide[x,y]",       105,  17,   None,
        Op("Divide", (Var("x"), Var("y")))),
    ("Sqr(x)",     "Sqr[x]",            75,   17,   None,
        Op("Sqr", (Var("x"),))),
    ("Sqrt(x)",    "Sqrt[x]",           139,  ">35", None,
        Op("Sqrt", (Var("x"),))),
    ("Hypot(x,y)", "Hypot[x,y]",        175,  ">27", None,
        Op("Sqrt", (Op("Plus", (Op("Sqr", (Var("x"),)), Op("Sqr", (Var("y"),)))),))),
    ("Avg(x,y)",   "Avg[x,y]",          287,  ">27", None,
        Op("Half", (Op("Plus", (Var("x"), Var("y"))),))),
    ("log(x/y)",   "Log[x/y]",          None, None, None,
        Op("Log", (Op("Divide", (Var("x"), Var("y"))),))),
    ("Power(x,y)", "Power[x,y]",        49,   25,   None,
        Op("Exp", (Op("Times", (Var("y"), Op("Log", (Var("x"),)))),))),
    # ----- HARD tier extended-vocab finds --------------------------------
    ("Sigmoid",    "LogisticSigmoid[x]", None, None, None,
        Op("Inv", (Op("Plus", (Const("1"), Op("Inv", (Op("Exp", (Var("x"),)),)))),))),
    ("Softplus",   "Log[1 + Exp[x]]",   None, None, None,
        Op("Log", (Op("Plus", (Const("1"), Op("Exp", (Var("x"),)))),))),
    ("Tanh(x)",    "Tanh[x]",           None, None, None,
        Op("Tanh", (Var("x"),))),
    ("Sinh(x)",    "Sinh[x]",           None, None, None,
        Op("Sinh", (Var("x"),))),
    ("Cosh(x)",    "Cosh[x]",           None, None, None,
        Op("Cosh", (Var("x"),))),
    ("ArcTan(x)",  "ArcTan[x]",         None, None, None,
        Op("ArcTan", (Var("x"),))),
]


def fmt(x):
    return str(x)


def main() -> int:
    print("=" * 110)
    print("Lowering each found extended-vocab tree to pure EML and comparing K")
    print("=" * 110)
    print(
        f"{'target':<13} {'paper.cK':>9} {'paper.sK':>9} "
        f"{'our.direct':>11} {'extK':>5} "
        f"{'manual.lower.K':>15} {'compiler.K':>11} {'beats sK?':<10}"
    )
    print("-" * 110)
    summary_rows = []
    for name, formula, comp_k, search_k, direct_k, tree in ROWS:
        extended_k = node_size(tree) if tree is not None else "n/a"
        lowered_str = lower(tree) if tree is not None else None
        manual_k = k_of(lowered_str)
        compiler_k = k_via_compiler_string(formula) if formula else "n/a"

        # Decide "beats?"
        beats = "—"
        # We compare the BEST pure-EML K we have (direct find OR manual lower)
        # against paper's search K (which is paper's lower bound for pure-EML
        # synthesis).
        candidates = []
        if isinstance(direct_k, int):
            candidates.append(direct_k)
        if isinstance(manual_k, int):
            candidates.append(manual_k)
        if candidates and search_k is not None:
            our_best = min(candidates)
            if isinstance(search_k, int):
                if our_best < search_k:
                    beats = "BEATS!"
                elif our_best == search_k:
                    beats = "matches"
                else:
                    beats = "loses"
            elif isinstance(search_k, str) and search_k.startswith(">"):
                bound = int(search_k[1:])
                if our_best <= bound:
                    beats = "BEATS!"
                else:
                    beats = "loses"

        print(
            f"{name:<13} {fmt(comp_k):>9} {fmt(search_k):>9} "
            f"{fmt(direct_k):>11} {fmt(extended_k):>5} "
            f"{fmt(manual_k):>15} {fmt(compiler_k):>11} {beats:<10}"
        )
        summary_rows.append((name, comp_k, search_k, direct_k, extended_k, manual_k, compiler_k, beats))

    print()
    print("Legend:")
    print("  paper.cK  = paper Table 4 compiler K (what the symbolic compiler emits)")
    print("  paper.sK  = paper Table 4 direct-search shortest K (lower bound; '>N' = timeout)")
    print("  our.direct = K of our DIRECT pure-EML find (LLM tree-proposal or uniform)")
    print("  extK     = K of our extended-vocab tree (Plus/Times/etc. as primitives)")
    print("  manual.lower.K = K after lowering our extended tree via OP_LOWER table")
    print("  compiler.K = K of running author's full compile_from_string on the formula name")
    print("  beats sK? = whether our best pure-EML K is shorter than paper's search bound")
    print()

    # Summary tally
    n_beats = sum(1 for r in summary_rows if r[-1] == "BEATS!")
    n_match = sum(1 for r in summary_rows if r[-1] == "matches")
    n_loss = sum(1 for r in summary_rows if r[-1] == "loses")
    print(f"Tally: {n_beats} BEATS, {n_match} matches, {n_loss} losses, "
          f"{len(summary_rows) - n_beats - n_match - n_loss} unknown/n-a")
    return 0


if __name__ == "__main__":
    sys.exit(main())
