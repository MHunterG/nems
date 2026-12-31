"""Recover unary or binary EML trees from a batch of numerical observations."""

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .solver import backend, solve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--table-k", type=int, default=17)
    p.add_argument("--max-k", type=int, default=31)
    p.add_argument("--pivot", type=int, default=3)
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--branches", type=int, default=0)
    p.add_argument("--neighbours", type=int, default=0)
    p.add_argument("--retry", action="store_true")
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="maximum scaled error on the supplied probes",
    )
    p.add_argument(
        "--probe-limit",
        type=int,
        default=0,
        help="maximum lookups per row and outer cost (rounded up to a multiple of 8192)",
    )
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.table_k % 2 != 1 or args.max_k % 2 != 1:
        p.error("K must be odd")
    with np.load(args.samples, allow_pickle=False) as data:
        if set(data.files) not in ({"x", "y"}, {"x", "x2", "y"}):
            p.error("supply x, optional second input x2, and observations y")
        second = data["x2"] if "x2" in data.files else None
        x, y = data["x"], data["y"]
    if second is not None and args.table_k > 15:
        p.error("for a second input, use --table-k 15 or below")
    with backend() as lib:
        begin = time.perf_counter()
        records = solve(
            lib,
            x,
            y,
            cap=args.table_k // 2,
            second=second,
            tolerance=args.tolerance,
            budget=args.max_k // 2,
            pivot=args.pivot,
            branches=args.branches,
            neighbours=args.neighbours,
            seconds=args.seconds,
            retry=args.retry,
            probe_limit=args.probe_limit,
            verbose=args.verbose,
        )
        elapsed = time.perf_counter() - begin
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "input_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "arity": 2 if second is not None else 1,
        "tolerance": args.tolerance,
        "seconds": elapsed,
        "limit": args.seconds,
        "within": elapsed <= args.seconds,
        "peak_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "max_k": args.max_k,
        "probe_limit": args.probe_limit,
        "retry": args.retry,
        "table_k": args.table_k,
        "pivot": args.pivot,
        "branches": args.branches,
        "neighbours": args.neighbours,
        "records": records,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(
        sum(bool(r["rpn"]) for r in records),
        "/",
        len(records),
        "hits",
        round(elapsed, 4),
        "s",
        "within limit",
        report["within"],
    )


if __name__ == "__main__":
    main()
