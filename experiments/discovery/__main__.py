"""Model-free EML discovery. A candidate is never proof of an identity."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

from .engine import advance
from .goals import DEFAULT_INPUT, check_reference, read_goals
from .search import Budget
from .store import Store

DEMO = Path(__file__).with_name("demo.tsv")
ROOT = Path(__file__).resolve().parents[2]


def arguments(argv=None):
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument(
        "action",
        choices=["run", "status", "audit"],
        nargs="?",
        default="run",
        help="run a search, show stored results, or match results against freshly checked Lean certificates",
    )
    sources = cmd.add_mutually_exclusive_group()
    sources.add_argument(
        "--input", type=Path, help="witnesses.tsv with known target names and domains"
    )
    sources.add_argument(
        "--demo", action="store_true", help="use three historical starting trees"
    )
    cmd.add_argument(
        "--target",
        action="append",
        default=[],
        help="restrict the search to this name (repeatable)",
    )
    cmd.add_argument(
        "--workdir", type=Path, help="local directory for SQLite and exports"
    )
    runs = cmd.add_mutually_exclusive_group()
    runs.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="visits to each selected target (default: 1)",
    )
    runs.add_argument(
        "--forever",
        action="store_true",
        help="repeat until interrupted, or until --seconds expires",
    )
    cmd.add_argument(
        "--seconds",
        type=float,
        help="soft total time budget, checked between candidates",
    )
    cmd.add_argument("--seed", type=int, default=312)
    cmd.add_argument(
        "--k",
        type=int,
        default=7,
        help="enumerate short variable trees up to K (odd 3..9)",
    )
    cmd.add_argument(
        "--constants",
        type=int,
        default=17,
        help="enumerate constant trees up to K (odd 3..21)",
    )
    cmd.add_argument(
        "--pairs",
        type=int,
        default=350,
        help="extra right operands to sample for local joins",
    )
    cmd.add_argument(
        "--mutations", type=int, default=180, help="limit on substitutions of constants"
    )
    cmd.add_argument(
        "--checks",
        type=int,
        default=8,
        help="expensive candidate checks per target per visit",
    )
    cmd.add_argument(
        "--pause", type=float, default=2, help="seconds between continuous passes"
    )
    cmd.add_argument("--verbose", action="store_true", help="print every visit")
    args = cmd.parse_args(argv)
    if (
        args.rounds <= 0
        or (
            args.seconds is not None
            and (not math.isfinite(args.seconds) or args.seconds <= 0)
        )
        or not math.isfinite(args.pause)
        or args.pause < 0
    ):
        cmd.error("rounds and seconds must be positive, pause nonnegative")
    try:
        args.budget = Budget(
            args.k, args.constants, args.pairs, args.mutations, args.checks
        )
    except ValueError as exc:
        cmd.error(str(exc))
    return args


def export(path, header, rows):
    """Replace each report only after the new file is complete."""
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        tmp = Path(stage) / path.name
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            out = csv.writer(stream, delimiter="\t", lineterminator="\n")
            out.writerow(header)
            out.writerows(rows)
        os.replace(tmp, path)


def report(db, workdir):
    # Include every stored run, even after a --target subset or a changed source.
    hits = db.db.execute("""SELECT name,sem,domain,length(source),length(word),length(source)-length(word),
        method,via_rule,status,word,tasks.key FROM tasks JOIN trials ON tasks.key=trials.task
        WHERE status='numeric' AND NOT EXISTS
        (SELECT 1 FROM trials t WHERE t.task=trials.task AND t.status='numeric'
            AND (length(t.word),t.id)<(length(trials.word),trials.id))
        ORDER BY name,tasks.key""")
    export(
        workdir / "candidates.tsv",
        [
            "name",
            "sem",
            "domain",
            "source_K",
            "K",
            "saved",
            "method",
            "via_rule",
            "status",
            "rpn",
            "task_key",
        ],
        hits,
    )
    rules = db.db.execute("""SELECT r.id,r.sem,r.lhs,r.rhs,
        (SELECT count(*) FROM trials t WHERE t.via_rule=r.id AND t.status='numeric')
        FROM live_rules r ORDER BY r.id""")
    export(workdir / "rules.tsv", ["id", "sem", "lhs", "rhs", "reuses"], rules)
    failures = db.db.execute("""SELECT tasks.name,sem,length(word),status,seed,report,word
        FROM trials JOIN tasks ON trials.task=tasks.key WHERE status!='numeric'
        ORDER BY trials.id DESC LIMIT 200""")
    export(
        workdir / "counterexamples.tsv",
        ["name", "sem", "K", "status", "seed", "failure", "rpn"],
        (
            (
                *row[:4],
                d.get("retracted_seed", row[4]),
                json.dumps(d["failure"], ensure_ascii=False),
                row[6],
            )
            for row in failures
            for d in [json.loads(row[5])]
        ),
    )


def show(db, goals):
    counts = db.counts()
    print("Database:", db.path)
    print(
        "  ".join(
            f"{key}={counts.get(key, 0)}"
            for key in ("rounds", "numeric", "rules", "rejected", "retracted")
        )
    )
    for g in goals:
        best = db.best(g)
        if best:
            print(
                f"{g.name} ({g.sem}): {len(g.source)} -> {len(best['word'])}  {best['method']}  [numeric]"
            )


def audit(db, goals):
    """Match only the same word, target, semantics, domain and table."""
    subprocess.run(["make", "lean"], cwd=ROOT, check=True)
    registered = {g.name: g for g in read_goals()}
    matched = 0
    for goal in goals:
        best = db.best(goal)
        if best is None:
            continue
        ref = registered[goal.name]
        ok = (goal.sem, goal.domain, goal.table, best["word"]) == (
            ref.sem,
            ref.domain,
            ref.table,
            ref.source,
        )
        print(
            goal.name,
            "matches Lean certificate" if ok else "no matching certificate",
            flush=True,
        )
        matched += int(ok)
    print(f"{matched} stored candidates matched. Database statuses remain numerical.")


def run(db, goals, args, workdir):
    check_reference()
    db.register(goals)
    end = None if args.seconds is None else time.monotonic() + args.seconds
    try:
        i = 0
        while args.forever or i < args.rounds:
            if end is not None and time.monotonic() >= end:
                break
            i += 1
            ordered = sorted(goals, key=db.visits)
            print(f"Pass {i}: {len(ordered)} targets", flush=True)
            generated = checked = 0
            for g in ordered:
                if end is not None and time.monotonic() >= end:
                    return
                result = advance(
                    db, g, budget=args.budget, seed=args.seed, deadline=end
                )
                generated += result["generated"]
                checked += result["checked"]
                if result["retracted"]:
                    print(
                        f"{g.name}: retracted {result['retracted']} previous candidate(s)",
                        flush=True,
                    )
                if result["method"] or args.verbose:
                    print(
                        f"{g.name} ({g.sem}): {result['from_k']} -> {result['k']}  "
                        f"{result['method'] or '-'}  checks={result['checked']}  "
                        f"{result['seconds']}s"
                        + (" [numeric]" if result["method"] else ""),
                        flush=True,
                    )
                if result["method"] or result["retracted"]:
                    report(db, workdir)
            print(f"Proposals: {generated}, newly checked: {checked}", flush=True)
            if args.forever:
                remaining = (
                    args.pause if end is None else max(0, end - time.monotonic())
                )
                time.sleep(min(args.pause, remaining))
    except KeyboardInterrupt:
        print("Stopped. Completed checks are saved.", flush=True)
    finally:
        report(db, workdir)
        show(db, goals)


def main(argv=None):
    args = arguments(argv)
    source = DEMO if args.demo else (args.input or DEFAULT_INPUT)
    workdir = args.workdir or ROOT / "results" / (
        "discovery-demo" if args.demo else "discovery"
    )
    goals = read_goals(source)
    missing = set(args.target) - {g.name for g in goals}
    if missing:
        raise SystemExit("Unknown targets: " + ", ".join(sorted(missing)))
    if args.target:
        goals = [g for g in goals if g.name in args.target]
    path = workdir / "lab.sqlite"
    if args.action != "run" and not path.is_file():
        raise SystemExit(f"No search database at {path}")
    with Store(path) as db:
        if args.action == "run":
            run(db, goals, args, workdir)
        elif args.action == "status":
            show(db, goals)
        else:
            audit(db, goals)


if __name__ == "__main__":
    main()
