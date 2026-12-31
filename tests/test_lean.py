"""Offline regression checks for the Lean certificate pipeline."""

import contextlib
import io
import unittest
from unittest.mock import patch

from formal import audit


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.table = audit.WORDS.read_text(encoding="utf-8")

    def test_artifacts_match_the_python_generator(self):
        audit.sync()
        self.assertEqual(
            len(set(audit.declarations())),
            2 * len(audit.CLAIMS) + len(audit.CONDITIONAL),
        )

    def test_constant_cannot_contain_a_variable(self):
        word = next(
            line.split("\t")[-1]
            for line in self.table.splitlines()
            if line.startswith("pi\t")
        )
        with self.assertRaisesRegex(ValueError, "alphabet"):
            audit.checks(self.table.replace(word, word.replace("1", "x", 1)))

    def test_same_length_rpn_changes_the_certificate(self):
        # A nontrivial relabeling preserves both the grammar and node count.
        old = self.table.splitlines()[1].split("\t")[-1]
        new = old.replace("x", "y")
        self.assertNotEqual(
            audit.checks(self.table.replace(old, new, 1)), audit.checks(self.table)
        )

    def test_wrong_semantics_and_missing_claim_fail(self):
        with self.assertRaisesRegex(ValueError, "domain or semantics"):
            audit.checks(self.table.replace("\tR\t", "\tC\t", 1))
        with self.assertRaisesRegex(ValueError, "names or order"):
            audit.checks(self.table[: self.table.rfind("\n", 0, -1)])

    def test_unexpected_axioms_or_missing_reports_fail(self):
        report = "\n".join(
            f"'{d}' depends on axioms: [propext]" for d in audit.declarations()
        )
        with contextlib.redirect_stdout(io.StringIO()):
            audit.verify(report)
        for axiom in ["sorryAx", "Lean.trustCompiler", "unproved"]:
            with (
                self.subTest(axiom=axiom),
                self.assertRaisesRegex(ValueError, "unexpected axioms"),
            ):
                audit.verify(report.replace("propext", axiom, 1))
        with self.assertRaisesRegex(ValueError, "missing axiom report"):
            audit.verify(report.split("\n", 1)[1])

    def test_check_does_not_overwrite_a_stale_witness(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "witnesses.tsv"
            path.write_text("stale", encoding="utf-8")
            with (
                patch.object(audit, "WORDS", path),
                self.assertRaisesRegex(ValueError, "stale"),
            ):
                audit.sync()
            self.assertEqual(path.read_text(encoding="utf-8"), "stale")

    def test_long_tree_parsing(self):
        self.assertEqual(audit.tree_literal("xyE"), "(EML.Term.eml x y)")
        for w in ["E", "xE", "xx", ""]:
            with self.assertRaises(ValueError):
                audit.tree_literal(w)
