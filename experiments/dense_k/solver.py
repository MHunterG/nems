"""Model-free EML solver. The API accepts sample arrays, never labels."""

from __future__ import annotations

import ctypes as ct
import math
import os
import subprocess
import tempfile
import time
from bisect import bisect_right
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np


@np.errstate(all="ignore")
def evaluate(word, x, y=None):
    """Vectorised forward check with NumPy's principal complex logarithm."""
    stack = []
    x = np.asarray(x, dtype=np.complex128)
    one = np.ones_like(x)
    if y is not None:
        y = np.broadcast_to(np.asarray(y, np.complex128), x.shape)
    for token in word:
        if token in "1x":
            stack.append(x if token == "x" else one)
        elif token == "y" and y is not None:
            stack.append(y)
        elif token == "E" and len(stack) >= 2:
            b, a = stack.pop(), stack.pop()
            stack.append(np.exp(a) - np.log(b))
        else:
            raise ValueError(f"invalid RPN: {word!r}")
    if len(stack) != 1:
        raise ValueError("incomplete RPN")
    return stack[0]


def count(n, alphabet="1x"):
    """Full ordered binary trees with n operators and a fixed leaf alphabet."""
    return math.comb(2 * n, n) // (n + 1) * len(alphabet) ** (n + 1)


@lru_cache(maxsize=65536)
def unrank(n, i, alphabet="1x"):
    if n == 0:
        return alphabet[i]
    for k in range(n):
        j = n - 1 - k
        block = count(k, alphabet) * count(j, alphabet)
        if i < block:
            a, b = divmod(i, count(j, alphabet))
            return unrank(k, a, alphabet) + unrank(j, b, alphabet) + "E"
        i -= block
    raise IndexError


_Callback = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_int), ct.c_int)
_Array = np.ctypeslib.ndpointer(np.complex128, ndim=1, flags="C_CONTIGUOUS")
_Offsets = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")


@contextmanager
def backend():
    """Build the small CPU backend in an isolated temporary directory."""
    with tempfile.TemporaryDirectory(prefix="eml_join_") as folder:
        out = Path(folder) / "join.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("join.cpp")),
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(out))
        lib.create.argtypes = [_Array, _Array, _Offsets, ct.c_int, ct.c_int]
        lib.create.restype = ct.c_void_p
        lib.query.argtypes = [
            ct.c_void_p,
            ct.c_double,
            ct.c_double,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_double,
            ct.c_double,
            ct.c_uint64,
            _Callback,
            ct.POINTER(ct.c_uint64),
        ]
        lib.query.restype = ct.c_int
        lib.destroy.argtypes = [ct.c_void_p]
        lib.destroy.restype = None
        yield lib


@np.errstate(all="ignore")
def table(leaves, alphabet, wanted, cap, check, deadline, tolerance):
    """Enumerate in rank order, evaluating just one coordinate for the index."""
    offsets = np.cumsum(
        [0] + [count(n, alphabet) for n in range(cap + 1)], dtype=np.int32
    )
    ex = np.empty(offsets[-1], np.complex128)
    ln = np.empty_like(ex)
    for n in range(cap + 1):
        if time.perf_counter() >= deadline:
            return None
        block = np.empty(count(n, alphabet), np.complex128)
        if n == 0:
            block[:] = leaves
        pos = 0
        for i in range(n):
            j = n - 1 - i
            left = ex[offsets[i] : offsets[i + 1]]
            right = ln[offsets[j] : offsets[j + 1]]
            new = pos + left.size * right.size
            np.subtract(
                left[:, None], right[None, :], out=block[pos:new].reshape(len(left), -1)
            )
            pos = new
        if wanted and tolerance:
            for key in list(wanted):
                hits = np.flatnonzero(
                    abs(block - key) <= tolerance * max(1.0, abs(key))
                )
                for idx in hits:
                    if time.perf_counter() >= deadline:
                        return None
                    w = unrank(n, int(idx), alphabet)
                    for target in list(wanted[key]):
                        if check(target, w):
                            wanted[key].remove(target)
                    if not wanted[key]:
                        del wanted[key]
                        break
        elif wanted:
            keys = np.unique([key.real for key in wanted])
            keys = np.append(keys, np.nan)
            hit = keys[np.searchsorted(keys, block.real)] == block.real
            for idx in np.flatnonzero(hit):
                if time.perf_counter() >= deadline:
                    return None
                key = block[idx]
                if key in wanted:
                    w = unrank(n, int(idx), alphabet)
                    for target in list(wanted[key]):
                        if check(target, w):
                            wanted[key].remove(target)
                    if not wanted[key]:
                        del wanted[key]
        np.exp(block, out=ex[offsets[n] : offsets[n + 1]])
        np.log(block, out=ln[offsets[n] : offsets[n + 1]])
    return ex, ln, offsets


def solve(
    lib,
    x,
    samples,
    *,
    cap=8,
    budget=15,
    pivot=None,
    seconds=5,
    branches=0,
    neighbours=0,
    retry=False,
    verbose=False,
    second=None,
    tolerance=0.0,
    probe_limit=0,
):
    """Find a witness on all probes. Size parameters count E nodes (K=2*n+1).

    A batch shares its indexes and a wall-clock budget. Optional retries rotate
    the indexing coordinate for unresolved rows and scan longer buckets.
    """
    x = np.asarray(x, np.complex128)
    y = np.asarray(samples, np.complex128)
    if pivot is None:
        pivot = min(3, x.size - 1)
    if x.ndim != 1 or y.ndim != 2 or y.shape[1] != x.size or not 0 <= pivot < x.size:
        raise ValueError("expected x[P], samples[N,P] and a valid pivot")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("observations must be finite")
    if second is not None:
        second = np.asarray(second, np.complex128)
        if second.shape != x.shape or not np.isfinite(second).all():
            raise ValueError("invalid second coordinate")
    if not (0 <= tolerance <= 1e-8 and 0 <= probe_limit < 2**63):
        raise ValueError("invalid tolerance or probe limit")
    if not (1 <= cap <= (9 if second is None else 7) and cap < budget <= 22):
        raise ValueError("unsupported operator budget")
    if not (0 <= branches <= 10 and 0 <= neighbours <= 4 and 0 < seconds <= 86400):
        raise ValueError("invalid branch, bin or time budget")

    unrank.cache_clear()
    start = time.perf_counter()
    deadline = start + seconds
    records = [
        {
            "rpn": "",
            "stage": "miss",
            "calls": 0,
            "lookups": 0,
            "crowded": 0,
            "visits": 0,
            "limited": 0,
            "pivot": pivot,
            "elapsed": None,
        }
        for _ in y
    ]
    pivots = [pivot]
    if retry:
        # First try the endpoints, then the remaining input coordinates.
        pivots = list(dict.fromkeys((pivot, 0, len(x) - 1, *range(len(x)))))
    for attempt, p in enumerate(pivots):
        pending = [i for i, r in enumerate(records) if not r["rpn"]]
        if not pending or time.perf_counter() >= deadline:
            break
        for i in pending:
            records[i]["pivot"] = p
        _pass(
            lib,
            x,
            y,
            pending,
            records,
            p,
            cap,
            budget,
            branches,
            neighbours,
            4096 if attempt else 64,
            second,
            tolerance,
            probe_limit,
            start,
            deadline,
            verbose,
        )
    if time.perf_counter() >= deadline:
        for rec in records:
            if not rec["rpn"]:
                rec["stage"] = "timeout"
    return records


def _pass(
    lib,
    x,
    y,
    pending,
    records,
    pivot,
    cap,
    budget,
    branches,
    neighbours,
    chain,
    second,
    tolerance,
    probe_limit,
    start,
    deadline,
    verbose,
):
    wanted = {}
    for idx in pending:
        wanted.setdefault(y[idx, pivot], set()).add(idx)
    stage = "direct"

    def check(idx, word):
        pred = evaluate(word, x, second)
        if tolerance:
            if not np.all(
                abs(pred - y[idx]) <= tolerance * np.maximum(1.0, abs(y[idx]))
            ):
                return False
        elif not np.array_equal(pred, y[idx]):
            return False
        records[idx].update(rpn=word, stage=stage, elapsed=time.perf_counter() - start)
        return True

    leaves = [1, x[pivot]]
    if second is not None:
        leaves.append(second[pivot])
    alphabet = "1xy"[: len(leaves)]
    bank = table(leaves, alphabet, wanted, cap, check, deadline, tolerance)
    if bank is None or not wanted:
        return
    ex, ln, offsets = bank
    off = offsets.tolist()

    def word(rank):
        n = bisect_right(off, rank) - 1
        return unrank(n, rank - off[n], alphabet)

    error = None
    rejected = 0

    @_Callback
    def accept(path, depth):
        nonlocal error, rejected
        try:
            if time.perf_counter() >= deadline or rejected >= 8192:
                return -1
            rejected += 1
            w = word(path[depth]) + word(path[depth + 1]) + "E"
            for j in reversed(range(depth)):
                edge = path[j]
                side = word(abs(edge) - 1)
                w = (side + w if edge > 0 else w + side) + "E"
            return int(check(idx, w))
        # Exceptions cannot cross the ctypes boundary. Stop C++ and re-raise below.
        except BaseException as exc:  # noqa: BLE001
            error = exc
            return -1

    ptr = lib.create(ex, ln, offsets, cap, budget)
    if not ptr:
        raise MemoryError("could not allocate the EML index")
    stats = (ct.c_uint64 * 4)()
    try:
        blocked = set()
        for cost in range(budget - cap):
            stage = f"join+{cost}"
            if verbose:
                print(
                    stage,
                    round(time.perf_counter() - start, 3),
                    "unresolved",
                    sum(not r["rpn"] for r in records),
                    flush=True,
                )
            for idx in pending:
                rec = records[idx]
                if rec["rpn"] or idx in blocked:
                    continue
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                rejected = 0
                t = y[idx, pivot]
                status = lib.query(
                    ptr,
                    t.real,
                    t.imag,
                    cost,
                    branches,
                    neighbours,
                    chain,
                    remaining,
                    tolerance,
                    probe_limit,
                    accept,
                    stats,
                )
                if error is not None:
                    raise error
                for field, number in zip(
                    ("lookups", "calls", "visits", "crowded"), stats
                ):
                    rec[field] += number
                if status < 0:
                    if time.perf_counter() >= deadline:
                        break
                    if probe_limit and stats[0] >= probe_limit:
                        rec["limited"] += 1
                        rec["stage"] = "probe_limit"
                        continue
                    blocked.add(idx)
                    rec["stage"] = "collision_limit"
            if time.perf_counter() >= deadline:
                break
    finally:
        lib.destroy(ptr)
