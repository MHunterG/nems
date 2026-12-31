"""Escalate cost only for unsolved rows. Each pass has its own wall-clock budget."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .solver import backend, solve

# K, table K, pivot index, max probes per stage per goal, seconds
SCHEDULE = [
    (31, 17, 3, 15000000, 40),
    (35, 19, 0, 18000000, 65),
    (39, 19, 7, 8000000, 60),
    (45, 17, 1, 1000000, 35),
]


def run(path, out):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"x", "y"}:
            raise ValueError("only x and y observations are permitted")
        x, y = data["x"], data["y"]
    records = [None] * len(y)
    stages = []
    with backend() as lib:
        begin = time.perf_counter()
        for k, table, pivot, limit, seconds in SCHEDULE:
            ids = [j for j, r in enumerate(records) if not r or not r["rpn"]]
            if not ids:
                break
            start = time.perf_counter()
            batch = solve(
                lib,
                x,
                y[ids],
                cap=table // 2,
                budget=k // 2,
                pivot=pivot,
                seconds=seconds,
                probe_limit=limit,
            )
            for i, rec in zip(ids, batch, strict=True):
                if rec["elapsed"] is not None:
                    rec["elapsed"] += start - begin
                records[i] = {**rec, "pass_k": k}
            stages.append(
                {
                    "K": k,
                    "table_k": table,
                    "pivot": pivot,
                    "probe_limit": limit,
                    "limit": seconds,
                    "seconds": time.perf_counter() - start,
                    "goals": len(ids),
                    "hits": sum(bool(r["rpn"]) for r in batch),
                }
            )
            print(stages[-1], flush=True)
        elapsed = time.perf_counter() - begin
    import resource
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "max_k": max(p[0] for p in SCHEDULE),
        "seconds": elapsed,
        "peak_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "stages": stages,
        "records": records,
    }
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", type=Path)
    p.add_argument("submission", type=Path)
    args = p.parse_args()
    run(args.samples, args.submission)
