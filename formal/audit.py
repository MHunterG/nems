"""Bind the Python constructions, TSV, theorem statements and kernel-checked RPN."""

import argparse
import csv
import io
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
BOUNDS = HERE.parent / "experiments" / "bounds"
WORDS = BOUNDS / "witnesses.tsv"
CERTIFICATES = HERE / "Nems.lean"


class Claim(NamedTuple):
    term: str
    proof: str
    mode: str
    domain: str
    hypotheses: str
    result: str


# An independent statement of the domain and value. The same term is used in
# the type check and in the length/postfix theorem generated for that row.
CLAIMS = {
    "sqrt": Claim("sqrtTerm", "sqrt81", "R", "x>0", "0 < ρ 0 → ", "Real.sqrt (ρ 0)"),
    "sqrt_zero": Claim(
        "sqrtTerm", "sqrt81ext", "Rinf", "x>=0", "0 ≤ ρ 0 → ", "Real.sqrt (ρ 0)"
    ),
    "sqrt_positive": Claim(
        "root43Term",
        "root43",
        "Cinf",
        "x>0",
        "∀ u : ℝ, 0 < u → ρ 0 = (u : ℂ) → ",
        "Real.sqrt u",
    ),
    "sqrt_complex": Claim(
        "root63Term", "root63", "Cinf", "z complex", "", "(ρ 0) ^ (1 / 2 : ℂ)"
    ),
    "inv": Claim("invTerm", "inv217", "R", "x real, nonzero", "ρ 0 ≠ 0 → ", "1 / ρ 0"),
    "divide": Claim(
        "divTerm", "div331", "R", "x,y real, y!=0", "ρ 1 ≠ 0 → ", "ρ 0 / ρ 1"
    ),
    "logbase": Claim(
        "baseTerm",
        "log439",
        "R",
        "x,y>0, x!=1",
        "0 < ρ 0 → ρ 0 ≠ 1 → 0 < ρ 1 → ",
        "Real.logb (ρ 0) (ρ 1)",
    ),
    "power": Claim(
        "powTerm", "power161", "R", "x>0, y real", "0 < ρ 0 → ", "ρ 0 ^ ρ 1"
    ),
    "norm2": Claim(
        "normTerm",
        "norm49",
        "Cinf",
        "x,y real",
        "∀ u v : ℝ, ρ 0 = (u : ℂ) → ρ 1 = (v : ℂ) → ",
        "((u^2 + v^2 : ℝ) : ℂ)",
    ),
    "log": Claim(
        "Shift.logTree",
        "Shift.log67",
        "C",
        "z complex, nonzero",
        "ρ 0 ≠ 0 → ",
        "Complex.log (ρ 0)",
    ),
    "one_minus": Claim(
        "oneMinusTerm", "oneMinus41", "Cinf", "z complex", "", "1 - ρ 0"
    ),
    "diff": Claim("diffTerm", "diff131", "Cinf", "z,w complex", "", "ρ 0 - ρ 1"),
    "sum": Claim("sumShort x y", "sum175", "Cinf", "z,w complex", "", "ρ 0 + ρ 1"),
    "mean": Claim("meanTerm", "mean163", "Cinf", "z,w complex", "", "(ρ 0 + ρ 1) / 2"),
    "squares": Claim(
        "sumShort (sq x) (sq y)",
        "squares231",
        "Cinf",
        "z,w complex",
        "",
        "(ρ 0)^2 + (ρ 1)^2",
    ),
    "root_at_zero": Claim(
        "Cut.closedRoot",
        "Cut.root441",
        "C",
        "x>=0",
        "∀ u : ℝ, 0 ≤ u → ρ 0 = (u : ℂ) → ",
        "(Real.sqrt u : ℂ)",
    ),
    "power_at_zero": Claim(
        "Cut.closedPower",
        "Cut.power631",
        "C",
        "x>0 or x=0<y",
        "∀ u v : ℝ, ρ 0 = (u : ℂ) → ρ 1 = (v : ℂ) → (0 < u ∨ u = 0 ∧ 0 < v) → ",
        "((u^v : ℝ) : ℂ)",
    ),
    "power_at_zero_ext": Claim(
        "MaxPower.result",
        "MaxPower.power1169",
        "Rinf",
        "x>0 or x=0<y",
        "(0 < ρ 0 ∨ ρ 0 = 0 ∧ 0 < ρ 1) → ",
        "(ρ 0 ^ ρ 1 : ℝ)",
    ),
    "complex_base": Claim(
        "Change.result",
        "Change.base1623",
        "C",
        "z,w complex, z!=0,1 and w!=0",
        "ρ 0 ≠ 0 → ρ 0 ≠ 1 → ρ 1 ≠ 0 → ",
        "Complex.log (ρ 1) / Complex.log (ρ 0)",
    ),
    "pi": Claim("Pi.piTerm Pi.ratioLog negPi", "Pi.pi93", "C", "const", "", "Real.pi"),
    "minus_pi": Claim(
        "Pi.minusTerm Pi.ratioLog negPi",
        "Pi.minusPi93",
        "C",
        "const",
        "",
        "-(Real.pi : ℂ)",
    ),
    "ln_pi": Claim(
        "Pi.lnTerm Pi.ratioLog negPi",
        "Pi.logPi91",
        "C",
        "const",
        "",
        "Real.log Real.pi",
    ),
    "exp_pi": Claim(
        "EML.E (Pi.piTerm Pi.ratioLog negPi)",
        "Pi.expPi95",
        "C",
        "const",
        "",
        "Real.exp Real.pi",
    ),
    "pi_ext": Claim(
        "Pi.piTerm Pi.ratioLogX rot21", "Pi.pi89", "Cinf", "const", "", "Real.pi"
    ),
    "minus_pi_ext": Claim(
        "Pi.minusTerm Pi.ratioLogX rot21",
        "Pi.minusPi89",
        "Cinf",
        "const",
        "",
        "-(Real.pi : ℂ)",
    ),
    "ln_pi_ext": Claim(
        "Pi.lnTerm Pi.ratioLogX rot21",
        "Pi.logPi87",
        "Cinf",
        "const",
        "",
        "Real.log Real.pi",
    ),
    "exp_pi_ext": Claim(
        "EML.E (Pi.piTerm Pi.ratioLogX rot21)",
        "Pi.expPi91",
        "Cinf",
        "const",
        "",
        "Real.exp Real.pi",
    ),
    "power_c": Claim(
        "EML.E (Shift.powerArg x)",
        "Shift.power113",
        "C",
        "x>0, y real",
        "∀ u v : ℝ, ρ 0 = (u : ℂ) → ρ 1 = (v : ℂ) → 0 < u → ",
        "((u^v : ℝ) : ℂ)",
    ),
    "square_ext": Claim(
        "Nonneg.sq (plain x)", "Nonneg.square73", "Rinf", "x real", "", "(ρ 0)^2"
    ),
    "inverse_ext": Claim(
        "Nonneg.inv",
        "Nonneg.inv205",
        "Rinf",
        "x real, nonzero",
        "ρ 0 ≠ 0 → ",
        "1 / ρ 0",
    ),
    "divide_ext": Claim(
        "Nonneg.quot (plain x) (plain y)",
        "Nonneg.div313",
        "Rinf",
        "x,y real, y!=0",
        "ρ 1 ≠ 0 → ",
        "ρ 0 / ρ 1",
    ),
    "multiply_ext": Claim(
        "Nonneg.product (plain x) (plain y)",
        "Nonneg.mul137",
        "Rinf",
        "x,y real",
        "",
        "ρ 0 * ρ 1",
    ),
    "logbase_ext": Claim(
        "Nonneg.quot (logged y) (logged x)",
        "Nonneg.log397",
        "Rinf",
        "x,y>0, x!=1",
        "0 < ρ 0 → ρ 0 ≠ 1 → 0 < ρ 1 → ",
        "Real.logb (ρ 0) (ρ 1)",
    ),
    "power_ext": Claim(
        "EML.E (Nonneg.product (plain y) (logged x))",
        "Nonneg.power155",
        "Rinf",
        "x>0, y real",
        "0 < ρ 0 → ",
        "(ρ 0 ^ ρ 1 : ℝ)",
    ),
    "norm_ext": Claim(
        "Nonneg.sumOfSquares (plain x) (plain y)",
        "Nonneg.norm175",
        "Rinf",
        "x,y real",
        "",
        "(ρ 0)^2 + (ρ 1)^2",
    ),
}

CONDITIONAL = ["Nems.PiReal.noExtendedPi", "Nems.PiReal.noRealPi"]


def statement(c):
    field, evaluator = {
        "R": ("ℝ", "evalR"),
        "Rinf": ("ℝ", "evalE"),
        "C": ("ℂ", "eval"),
        "Cinf": ("ℂ", "evalX"),
    }[c.mode]
    value = c.result
    if c.mode == "C" and c.domain == "const":
        value = f"{value} : ℂ"
    if c.mode == "Cinf":
        value = f"EML.XC.num ({value})"
    elif c.mode == "Rinf":
        value = f"{value} : EReal"
    prefix = f"example : ∀ {{ρ : Fin 2 → {field}}}, {c.hypotheses}".rstrip()
    return f"{prefix}\n    EML.{evaluator} ({c.term}) ρ = some ({value}) := @{c.proof}"


def tree_literal(word):
    """Render the ordered tree parsed from the word. No common subtrees are shared."""
    stack = []
    for token in word:
        if token != "E":
            stack.append("EML.Term.one" if token == "1" else token)
        else:
            if len(stack) < 2:
                raise ValueError("RPN stack underflow")
            right, left = stack.pop(), stack.pop()
            stack.append(f"(EML.Term.eml {left} {right})")
    if len(stack) != 1:
        raise ValueError("invalid RPN stack")
    return stack[0]


def certificate(c, word):
    prefix = f"theorem code_{c.proof} : nodes ({c.term}) = {len(word)} ∧"
    if len(word) <= 450:
        return [prefix, f'    rpn ({c.term}) = "{word}" := by decide +kernel']
    # Reducing repeated Unicode string concatenations on a long tree can
    # exhaust memory. Check syntactic equality with its explicit AST instead.
    return [
        prefix,
        f"    ({c.term}) = {tree_literal(word)} := by",
        "  exact ⟨by decide +kernel, rfl⟩",
    ]


def checks(tsv):
    rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t"))
    if [r["name"] for r in rows] != list(CLAIMS):
        raise ValueError(
            "witness names or order do not agree with CLAIMS in formal/audit.py"
        )
    lines = [
        "import NemsChange",
        "import NemsMax",
        "import NemsPi",
        "import NemsPiReal",
        "",
        "-- Generated by audit.py from witnesses.tsv.",
        "namespace Nems",
        "set_option maxRecDepth 8192",
        "set_option maxHeartbeats 4000000",
        "",
    ]
    for row in rows:
        name = row["name"]
        c = CLAIMS[name]
        if (row["sem"], row["domain"]) != (c.mode, c.domain):
            raise ValueError(
                f"{name}: domain or semantics differ from the theorem contract"
            )
        word = row["rpn"]
        alphabet = "[1E]+" if c.domain == "const" else "[1xyE]+"
        if not re.fullmatch(alphabet, word):
            raise ValueError(f"{name}: invalid pure EML alphabet")
        previously_open = name == "complex_base"
        if (row["previous"] == "open") != previously_open:
            raise ValueError(f"{name}: mismatched prior existence status")
        if len(word) != int(row["K"]) or (
            not previously_open and len(word) >= int(row["previous"])
        ):
            raise ValueError(
                f"{name}: incorrect length or no improvement over the stated baseline"
            )
        lines += [
            statement(c),
            *certificate(c, word),
            f"#print axioms {c.proof}",
            f"#print axioms code_{c.proof}",
            "",
        ]
    lines += [
        "example (h : PiReal.SchanuelBound) (t : EML.Term 0) (ρ : Fin 0 → ℝ) :",
        "    EML.evalR t ρ ≠ some Real.pi := PiReal.noRealPi h t ρ",
        "example (h : PiReal.SchanuelBound) (t : EML.Term 0) (ρ : Fin 0 → ℝ) :",
        "    EML.evalE t ρ ≠ some (Real.pi : EReal) := PiReal.noExtendedPi h t ρ",
        *(f"#print axioms {name}" for name in CONDITIONAL),
    ]
    return "\n".join(lines + ["end Nems", ""])


def declarations():
    return [
        "Nems." + prefix + c.proof for c in CLAIMS.values() for prefix in ("", "code_")
    ] + CONDITIONAL


def verify(log):
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    if re.search(r"\berror(?:\([^)]*\))?:|declaration uses .sorry.", log):
        raise ValueError("Lean reported a failed proof or a placeholder")
    for name in declarations():
        matches = list(
            re.finditer(
                "'"
                + re.escape(name)
                + r"' (?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])",
                log,
            )
        )
        if not matches:
            raise ValueError(f"missing axiom report for {name}")
        for match in matches:
            other = {
                a.strip() for a in (match[1] or "").split(",") if a.strip()
            } - allowed
            if other:
                raise ValueError(f"{name}: unexpected axioms {sorted(other)}")
    print(
        f"Verified {len(CLAIMS)} identities, {len(CLAIMS)} code/length reports "
        f"and {len(CONDITIONAL)} conditional exclusions."
    )


def sync(write=False):
    # A separate process keeps the lightweight checks independent of installed
    # packages and allows running from any directory.
    tsv = subprocess.check_output(
        [sys.executable, str(BOUNDS / "terms.py")], encoding="utf-8"
    )
    lean = checks(tsv)
    for path, content in ((WORDS, tsv), (CERTIFICATES, lean)):
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            if not write:
                raise ValueError(
                    f"{path.name} is stale. Review changes and run 'make lean-sync'."
                )
            path.write_text(content, encoding="utf-8")
            print("Updated", path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--log", type=Path)
    args = p.parse_args()
    try:
        sync(args.write)
        if args.log:
            verify(args.log.read_text(encoding="utf-8"))
        else:
            print(f"Generated files agree for {len(CLAIMS)} claims.")
    except (ValueError, KeyError) as exc:
        sys.exit(str(exc))
