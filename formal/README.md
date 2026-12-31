# Formal certificates for the EML trees

The 35 rows in [witnesses.tsv](../experiments/bounds/witnesses.tsv) use 34 different trees. The pair of 81-node real square roots shares its postfix string and has two separate domain proofs. These identities certify explicit upper bounds. The two additional exclusions for real π take the Schanuel bound as a hypothesis. The complex identities are independent of this hypothesis. No claim is made about shortest lengths or priority.

## From the repository root

| Command | Effect |
|---|---|
| `make lean` | Check the generated files, compile the proofs and audit the axiom reports from Lake. |
| `make lean-full` | Run the same checks, then independently type-check the export with Nanoda. |
| `make lean-check` | Compare the Python generator, TSV and Lean statements with no compiler or network. |
| `make lean-sync` | Intentionally regenerate the TSV and the Lean statements. Review the diff before committing. |
| `make lean-upstream` | Fetch the seven pinned files, verify their SHA-256 digests and compare the assembled reference byte for byte. |

Use Python 3.10+, Make, Git, curl and tar. On macOS and Linux (arm64 or x86-64) the runner uses Lean on PATH if available. Otherwise it verifies and installs a pinned elan locally under `formal/.elan`. It never edits shell startup files. The first build fetches Lean 4.35.0 and the necessary Mathlib cache. Allow several minutes and roughly 5 GiB on disk. Subsequent builds reuse this setup. Both `.elan` and `.lake` are ignored by Git. To use the local toolchain for an individual command, run `(cd formal && . ./lean-env.sh && lake env lean NemsReal.lean)`.

[GitHub Actions](../.github/workflows/lean.yml) checks pull requests and pushes to main that affect the certificates, generator, tests or workflow. It also supports manual runs. The job compares the pinned reference and runs the full check. Only toolchain and dependency directories are cached. The project proofs are built afresh.

## Adding or shortening a witness

1. Edit [terms.py](../experiments/bounds/terms.py). Supply the expanded pure-EML word, reference length, arithmetic mode and exact input domain. Each copy of a subtree counts separately.
2. Define the same term and prove its value for every input in the stated domain in an appropriate Lean module. Import it from the generated entry point in audit.py. For example, `div331` uses the real evaluator and explicitly excludes a zero denominator. The Python generator cannot prove an identity by itself.
3. In [audit.py](audit.py), keep `CLAIMS` in generator order. Each entry supplies the Lean term, proof, semantics, domain, assumptions and expected result. The generated Lean example checks that the proof has this type for the very same term whose length and RPN will be checked.
4. Run `make lean-sync`, inspect `git diff` and run `make lean-full`. Include the term generator, TSV, proofs, claim and generated Nems.lean in the same change. The verification commands never rewrite the tracked certificates.
5. For numerical regression tests, add the target and points to [verify.py](../experiments/bounds/verify.py) and run `python3 -m pytest tests/test_bounds.py` with the project dependencies installed.

## Provenance and checks

The reference was assembled from [VA00/SymbolicRegressionPackage revision c3d890ee](https://github.com/VA00/SymbolicRegressionPackage/tree/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit). The MIT license notice is in [THIRD_PARTY_LICENSES](../THIRD_PARTY_LICENSES). The vendored [Reference.lean](Reference.lean) keeps the upstream definitions and proofs in selected namespace blocks. [prepare.py](prepare.py) replaces umbrella imports with an explicit Mathlib import list and truncates three files at named section boundaries. To upgrade deliberately, update the revision and hashes, review the upstream changes and run `cd formal && python3 prepare.py --write`. Normal builds never follow the upstream branch.

Each row has two exported claims. The first covers the target identity with its domain assumptions. The second proves the exact expanded size. For small trees the kernel checks the literal postfix string. For trees longer than 450 tokens it checks structural equality with the full ordered syntax tree parsed from the word. This avoids quadratic memory use from normalization of repeated string appends. The live audit permits only propositional extensionality, classical choice and quotient soundness. Archived [axiom reports](axioms.txt) and [Nanoda results](nanoda.txt) document the 35 identities and two conditional theorems and are never used as proof inputs.

[recheck.py](recheck.py) sends the named Lean declarations and their dependencies to [Nanoda](https://github.com/ammkrn/nanoda_lib) via a temporary export. The full command needs a toolchain with leanexport and nanoda_bin. An additional interval check is available via `python3 -m pip install python-flint==0.9.0` and `python3 formal/balls.py`. See [intervals.json](intervals.json) for the recorded 1,068 tests covering strict real and complex expressions, including four complex constants. In complex arithmetic the interval check cancels exp(L(t)) only after establishing that t excludes zero.

## Map of the development

- [NemsReal.lean](NemsReal.lean) defines the trees and a pair of explicit representatives for a value and its exponential. This is how the simplification of exp(ln x) is justified on a positive domain. Its six final theorems use evalR and evalE.
- [NemsComplex.lean](NemsComplex.lean) proves the strict principal logarithm and the two extended square roots. The power with exponent 1/2 is Mathlib's principal complex power.
- [NemsRotate.lean](NemsRotate.lean) proves the safe substitution at an exponential node, the branch bounds for the 45-node imaginary constant, and the shorter 175- and 231-node trees for complex addition and the sum of squares.
- [NemsZero.lean](NemsZero.lean) proves the zero indicator and strict complex square root and power on real inputs including zero.
- [NemsExtended.lean](NemsExtended.lean) proves the extended real power using max and a nonnegative correction.
- [NemsBase.lean](NemsBase.lean) proves strict complex change of base, including w=1. See [derivation](../experiments/bounds/ZERO.md).
- [NemsPi.lean](NemsPi.lean) proves eight [Table 10 improvements](../experiments/pi/README.md) using the shift 2e − iπ.
- [NemsPiReal.lean](NemsPiReal.lean) proves that the Schanuel bound implies the exclusion of π from closed strict and extended real terms. It does not import a proof of the bound.
- [NemsShift.lean](NemsShift.lean) proves the 67-node principal logarithm and the power construction with finite complex arithmetic.
- [NemsCut.lean](NemsCut.lean) and [NemsChange.lean](NemsChange.lean) prove the cut indicators and the boundary formulas and the 1,623-node change of base. The last three [search discoveries](../experiments/discovery/README.md) have separate proofs here and in NemsRotate.
- [NemsNonneg.lean](NemsNonneg.lean) proves the extended real product, quotient, square and related formulas. [NemsMax.lean](NemsMax.lean) handles powers with a zero base. See [derivations and search](../experiments/bounds/REDUCTIONS.md).
- [Nems.lean](Nems.lean) checks each submitted term and its expanded length by kernel reduction. Regenerate it from the repository root with `make lean-sync`.

The mathematical results depend on the precise definitions in the reference layer. Review the correspondence between these semantics and the intended domains before drawing conclusions. Machine checking does not substitute for external scientific review.
