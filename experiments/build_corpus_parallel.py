"""Parallel version of build_corpus.py for enumerating large K (K=17+).

Same DP-over-RPN-size algorithm, but each level's (kl, kr) split work is
chunked across multiprocessing workers. Workers compute signatures for
their slice of (tree_left, tree_right) pairs, master deduplicates.

Use this for K≥17 where single-threaded build_corpus.py takes hours.

Algorithm:
  For each k = 3, 5, ..., max_k:
    For each kl in [1..k-2]:
      kr = k - 1 - kl
      pairs = product(by_size[kl], by_size[kr])  # |L_kl| × |L_kr| items
      Chunk pairs across N workers
      Each worker yields list[(sig, tree)] for novel signatures it sees
        (workers maintain their own local dedup against a snapshot)
      Master merges, dedupes against global by_sig
    by_size[k] = entries newly added to by_sig at this level

Memory: each worker holds a copy of by_size[kl] and by_size[kr]. Total
working memory ≈ 2 × max(level_size) × num_workers. For K=15→K=17
levels (max ~2.4M trees) and 64 workers, ~300 GB. Solution: workers fork
from parent so by_size[*] is shared copy-on-write on Linux. fork is
default on Linux multiprocessing, so this works automatically.

CLI:
  python experiments/build_corpus_parallel.py \\
    --max-k 17 --arity 2 --inf-aware \\
    --out /tmp/corpus_a2_k17_inf.jsonl \\
    --workers 64 --chunk-size 50000
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Iterable, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eml.canonical import (
    Signature, default_probes, signature, signature_inf_aware,
)
from eml.rpn import to_rpn_str
from eml.tree import Const, Eml, Node, Var


# ---------------------------------------------------------------------------
# Worker globals (set via initializer; shared via fork copy-on-write).
# ---------------------------------------------------------------------------

_WORKER_LEFT_POOL: list = []   # list of (sig, tree) at level kl
_WORKER_RIGHT_POOL: list = []  # list of (sig, tree) at level kr
_WORKER_PROBES = None
_WORKER_SIG_FN = None


def _worker_init(left_pool, right_pool, probes, inf_aware):
    """Process-pool initializer — sets globals for the worker."""
    global _WORKER_LEFT_POOL, _WORKER_RIGHT_POOL, _WORKER_PROBES, _WORKER_SIG_FN
    _WORKER_LEFT_POOL = left_pool
    _WORKER_RIGHT_POOL = right_pool
    _WORKER_PROBES = probes
    _WORKER_SIG_FN = signature_inf_aware if inf_aware else signature


def _worker_chunk(args) -> list:
    """Process a chunk of (li, rj) indices. Returns list[(sig, tree)]."""
    chunk_indices = args  # iterable of (li, rj)
    out = []
    sig_fn = _WORKER_SIG_FN
    probes = _WORKER_PROBES
    L = _WORKER_LEFT_POOL
    R = _WORKER_RIGHT_POOL
    for li, rj in chunk_indices:
        tree_l = L[li][1]
        tree_r = R[rj][1]
        candidate = Eml(tree_l, tree_r)
        sig = sig_fn(candidate, probes)
        if sig is None:
            continue
        out.append((sig, candidate))
    return out


# ---------------------------------------------------------------------------
# Main parallel enumerator
# ---------------------------------------------------------------------------

def chunked_pairs(nL: int, nR: int, chunk_size: int) -> Iterable[list]:
    """Yield successive chunk_size-sized list[(li, rj)] tuples for li in [0..nL)
    × rj in [0..nR)."""
    buf = []
    for li in range(nL):
        for rj in range(nR):
            buf.append((li, rj))
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def enumerate_pure_eml_parallel(
    max_k: int,
    arity: int,
    *,
    inf_aware: bool = False,
    workers: int = 32,
    chunk_size: int = 50_000,
) -> dict:
    if arity not in (0, 1, 2):
        raise ValueError(f"arity must be 0, 1, or 2; got {arity}")
    var_names = ["x", "y"][:arity]
    probes = default_probes(arity if arity in (1, 2) else 1)
    sig_fn = signature_inf_aware if inf_aware else signature

    by_size: dict[int, list] = {1: []}
    by_sig: dict = {}

    # K=1
    starting = [Const("1")] + [Var(name) for name in var_names]
    for term in starting:
        sig = sig_fn(term, probes)
        if sig is None:
            continue
        if sig not in by_sig:
            by_sig[sig] = (term, 1)
            by_size[1].append((sig, term))
    print(f"[init] arity={arity}, max_k={max_k}, inf_aware={inf_aware}, "
          f"workers={workers}, chunk={chunk_size}", flush=True)
    print(f"[init] level 1 has {len(by_size[1])} signatures", flush=True)

    t0 = time.perf_counter()
    for k in range(3, max_k + 1, 2):
        t_k = time.perf_counter()
        new_at_level: list = []
        new_count = 0
        # For each valid (kl, kr) split
        for kl in range(1, k - 1):
            kr = k - 1 - kl
            left_pool = by_size.get(kl, [])
            right_pool = by_size.get(kr, [])
            if not left_pool or not right_pool:
                continue
            nL, nR = len(left_pool), len(right_pool)
            total_pairs = nL * nR
            t_split = time.perf_counter()

            if total_pairs < 2 * chunk_size or workers == 1:
                # Tiny job — do it inline, no pool overhead
                for li in range(nL):
                    tree_l = left_pool[li][1]
                    for rj in range(nR):
                        tree_r = right_pool[rj][1]
                        candidate = Eml(tree_l, tree_r)
                        sig = sig_fn(candidate, probes)
                        if sig is None:
                            continue
                        if sig not in by_sig:
                            by_sig[sig] = (candidate, k)
                            new_at_level.append((sig, candidate))
                            new_count += 1
            else:
                # Spawn pool, send chunks
                with mp.get_context("fork").Pool(
                    workers,
                    initializer=_worker_init,
                    initargs=(left_pool, right_pool, probes, inf_aware),
                ) as pool:
                    for batch in pool.imap_unordered(
                        _worker_chunk,
                        chunked_pairs(nL, nR, chunk_size),
                        chunksize=1,
                    ):
                        for sig, tree in batch:
                            if sig not in by_sig:
                                by_sig[sig] = (tree, k)
                                new_at_level.append((sig, tree))
                                new_count += 1

            split_dt = time.perf_counter() - t_split
            print(f"  [k={k:>2} kl={kl:>2} kr={kr:>2}] {total_pairs:>12,} pairs  "
                  f"new={new_count:>7}  {split_dt:>6.1f}s", flush=True)

        by_size[k] = new_at_level
        k_dt = time.perf_counter() - t_k
        total_dt = time.perf_counter() - t0
        print(f"[level {k:>3}] {len(new_at_level):>7} new sigs  "
              f"total={len(by_sig):>9}  level={k_dt:.1f}s  cumul={total_dt:.1f}s",
              flush=True)

    return by_sig


def save_corpus(by_sig: dict, arity: int, path: str) -> None:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for sig, (tree, k) in by_sig.items():
            rec = {
                "signature": [list(qk) for qk in sig],
                "rpn": to_rpn_str(tree),
                "k": k,
                "arity": arity,
            }
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"[saved] {n} records → {path}", flush=True)


def k_distribution(by_sig: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for sig, (tree, k) in by_sig.items():
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def main() -> int:
    p = argparse.ArgumentParser(prog="build_corpus_parallel")
    p.add_argument("--max-k", type=int, default=17)
    p.add_argument("--arity", type=int, choices=[0, 1, 2], default=2)
    p.add_argument("--out", default=None)
    p.add_argument("--inf-aware", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--chunk-size", type=int, default=50_000)
    args = p.parse_args()

    out = args.out or f"corpus_pureEML_arity{args.arity}_k{args.max_k}{'_inf' if args.inf_aware else ''}.jsonl"
    by_sig = enumerate_pure_eml_parallel(
        args.max_k, args.arity,
        inf_aware=args.inf_aware,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )

    dist = k_distribution(by_sig)
    print()
    print("K distribution:")
    for k, n in dist.items():
        print(f"  K={k:>3}: {n:>10} unique signatures")
    print(f"  total : {sum(dist.values())} records")

    save_corpus(by_sig, args.arity, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
