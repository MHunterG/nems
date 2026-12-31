"""Numerical smoke test for two variables. Pass only the sample arrays to the solver."""

import argparse
import json
from pathlib import Path

import numpy as np

from .solver import backend, evaluate, solve


def targets(x, y):
    return {
        "plus": x + y,
        "minus": x - y,
        "times": x * y,
        "divide": x / y,
        "mean": (x + y) / 2,
        "norm2": x * x + y * y,
        "power": x**y,
        "logbase": np.log(y) / np.log(x),
    }


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    x = np.array([0.7, 1.3, 1.1, 1.52, 0.65, 0.3, 1.72, 1.18])
    y = np.array([1.45, 0.55, 1.2, 0.89, 0.95, 1.1, 0.42, 1.6])
    observations = targets(x, y)
    values = np.stack(list(observations.values()))
    np.savez(folder / "samples.npz", x=x, x2=y, y=values)
    with backend() as lib:
        records = solve(
            lib,
            x,
            values,
            second=y,
            cap=6,
            budget=13,
            seconds=30,
            probe_limit=2000000,
            tolerance=1e-10,
        )
    rng = np.random.default_rng(1082)
    a, b = rng.uniform(0.25, 2.1, size=(2, 4096))
    report = {}
    for (name, target), r in zip(targets(a, b).items(), records, strict=True):
        w = r["rpn"]
        if w:
            ans = evaluate(w, a, b)
            err = np.max(abs(ans - target) / np.maximum(1, abs(target)))
            r.update(
                K=len(w),
                max_error=float(err) if np.isfinite(err) else None,
                valid=bool(err <= 1e-9),
            )
        print(name, len(w), w, r.get("max_error"))
        report[name] = r
    (folder / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    run(parser.parse_args().folder)
