"""Structured high-K diagnostic, separate from the random tree benchmark."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .bench import GRID
from .solver import count, evaluate, unrank


def prepare(folder, seed=514):
    """Two large balanced pieces with a repeated right-spine extension.

    Only tests mechanism and depth. The spine matches the first traversal path,
    so this deliberately favourable distribution cannot estimate generalisation.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    tasks = []
    for k in range(33, 46, 2):
        for j in range(3):
            n = 7 if k == 33 else 8
            for _ in range(20000):
                a = unrank(n, rng.randrange(count(n)))
                b = unrank(8, rng.randrange(count(8)))
                rpn = a + b + "E"
                while len(rpn) < k:
                    rpn = "1" + rpn + "E"
                vals = evaluate(rpn, GRID)
                if (
                    np.isfinite(vals).all()
                    and np.max(np.abs(vals)) < 100
                    and np.std(vals) > 1e-4
                    and all("x" in t for t in (a, b))
                ):
                    break
            else:
                raise RuntimeError("sampling failed")
            tasks.append((f"path_{k}_{j}", rpn))
    rng.shuffle(tasks)
    x = GRID[::13].copy()
    np.savez(
        folder / "samples.npz", x=x, y=np.stack([evaluate(t, x) for _, t in tasks])
    )
    (folder / "labels.json").write_text(json.dumps(tasks, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--seed", type=int, default=514)
    args = p.parse_args()
    prepare(args.folder, args.seed)
