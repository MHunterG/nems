"""Reconstruct the required parts of the upstream proofs from pinned UTF-8 files."""

import argparse
import hashlib
import subprocess
from pathlib import Path

BASE = "https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/"
SOURCES = [
    (
        "EML_lean_proofs/EML/Basic.lean",
        "1044eeb1d99c004a887c8d05502bc5c61f2bbffc237b8c7a63d6295e1c3c7989",
    ),
    (
        "EML_lean_proofs/EML/Core.lean",
        "8164ffc302113297a607a981281152f68990ca6a2d706c2ec705aefdcfe269f3",
    ),
    (
        "EML_lean_proofs/EML/Real/Strict.lean",
        "8d8aa1f9dca4590d5db7a07ce2cfd5e972c28753969b1de447acdf88c6a4f21a",
    ),
    (
        "EML_lean_proofs/EML/Real/Extended.lean",
        "56f9b3303cdc36819a66ad4e25df347fce50f863a53e2ad0901b918e63152dbd",
    ),
    (
        "EML_lean_proofs/EML/Complex/Semantics.lean",
        "b60fbcf8c8764ec16c81730456aa96c6cd68d0f9d6c8d83419200e2baac1efe4",
    ),
    (
        "EML_lean_proofs/EML/Complex/Arith.lean",
        "4f9268a3c47a1c67a0596e1ba6450efcc97c15619230526f882fcb4811d71224",
    ),
    (
        "EML_RPN_complexity/TableChecks.lean",
        "06b2bc56d40340268710c7f366abc033405b8f1dd27bba0d8e5ab3b7fafa724a",
    ),
]
IMPORTS = """import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Data.EReal.Basic
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Push
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
"""
CUT = {
    "Strict.lean": "/-! ## Lemma B.2",
    "Extended.lean": "/-! ## Lemma C.2",
    "TableChecks.lean": "-- The two obstructions",
}

REFERENCE = Path(__file__).with_name("Reference.lean")


def upstream():
    blocks = [IMPORTS]
    for path, digest in SOURCES:
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", BASE + path])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {path}")
        content = data.decode()
        namespace = "TableChecks" if path.endswith("TableChecks.lean") else "EML"
        block = content[content.index("namespace " + namespace) :]
        if cut := CUT.get(Path(path).name):
            block = block[: block.index(cut)] + "end " + namespace + "\n"
        blocks.append("-- " + BASE + path + "\n" + block)
    return "\n".join(blocks).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="replace the vendored snapshot"
    )
    args = parser.parse_args()
    expected = upstream()
    if args.write:
        REFERENCE.write_text(expected, encoding="utf-8")
    elif REFERENCE.read_text(encoding="utf-8") != expected:
        raise SystemExit("Reference.lean differs from the pinned upstream sources")
    print(f"Verified {len(SOURCES)} upstream files and the assembled Lean reference.")


if __name__ == "__main__":
    main()
