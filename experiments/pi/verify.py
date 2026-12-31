"""Check the four search results against the certified trees and upstream sem4."""

import argparse
import csv
import hashlib
from pathlib import Path
import runpy

from experiments.bounds.terms import pi_witnesses
from experiments.bounds.verify import SEM4_SHA, verify


def match(path, extended):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    expected = pi_witnesses(extended)
    targets = {t.name.removesuffix("_ext"): t for t in expected}
    if len(rows) != len(targets) or {r[0] for r in rows} != set(targets):
        raise ValueError(f"{path}: expected one row per constant")
    for name, k, word in rows:
        term = targets[name]
        if (int(k), word) != (term.k, term.rpn):
            raise ValueError(f"{path}: {name} differs from the certified tree")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sem4", type=Path)
    parser.add_argument(
        "results", type=Path, help="directory with C.search.tsv and Cinf.search.tsv"
    )
    opts = parser.parse_args()
    if hashlib.sha256(opts.sem4.read_bytes()).hexdigest() != SEM4_SHA:
        raise ValueError("unexpected upstream sem4.py")
    value = runpy.run_path(str(opts.sem4))["value"]
    for mode in ("C", "Cinf"):
        for t in match(opts.results / f"{mode}.search.tsv", mode == "Cinf"):
            for dps in (128, 256, 600):
                report = verify(value, t, dps)
                if report["failures"] or report["raised_guard"] or report["total"] != 1:
                    raise ValueError(report)
                print(t.name, t.k, dps, report["max_scaled_error"])


if __name__ == "__main__":
    main()
