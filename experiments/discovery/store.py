"""Resumable numerical hypotheses. There is deliberately no 'proved' state here."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from .patterns import Rule, abstract

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks(
  key TEXT PRIMARY KEY, name TEXT, sem TEXT, domain TEXT, table_no INTEGER,
  source TEXT, visits INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trials(
  id INTEGER PRIMARY KEY, task TEXT REFERENCES tasks(key), seed INTEGER, parent TEXT,
  word TEXT, method TEXT, via_rule INTEGER, old TEXT, new TEXT, report TEXT,
  status TEXT CHECK (status IN ('numeric','rejected','retracted')),
  created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(task,word)
);
CREATE INDEX IF NOT EXISTS active ON trials(task,status);
CREATE TABLE IF NOT EXISTS rules(
  id INTEGER PRIMARY KEY, sem TEXT, lhs TEXT, rhs TEXT,
  UNIQUE(sem,lhs,rhs)
);
CREATE TABLE IF NOT EXISTS support(
  rule INTEGER REFERENCES rules(id), trial INTEGER REFERENCES trials(id), PRIMARY KEY(rule,trial)
);
CREATE TABLE IF NOT EXISTS rounds(
  id INTEGER PRIMARY KEY, task TEXT REFERENCES tasks(key), seed INTEGER, before_k INTEGER,
  after_k INTEGER, generated INTEGER, checked INTEGER, retracted INTEGER, elapsed REAL,
  created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE VIEW IF NOT EXISTS live_rules AS
  SELECT DISTINCT r.* FROM rules r JOIN support s ON r.id=s.rule
    JOIN trials t ON s.trial=t.id WHERE t.status='numeric';
"""


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def register(self, goals):
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO tasks(key,name,sem,domain,table_no,source) VALUES(?,?,?,?,?,?)",
                [(g.key, g.name, g.sem, g.domain, g.table, g.source) for g in goals],
            )

    def visits(self, goal):
        return self.db.execute(
            "SELECT visits FROM tasks WHERE key=?", (goal.key,)
        ).fetchone()[0]

    def best(self, goal):
        return self.db.execute(
            """SELECT * FROM trials WHERE task=? AND status='numeric'
                                ORDER BY length(word),id LIMIT 1""",
            (goal.key,),
        ).fetchone()

    def seen(self, goal, word):
        return (
            self.db.execute(
                "SELECT 1 FROM trials WHERE task=? AND word=?", (goal.key, word)
            ).fetchone()
            is not None
        )

    def record(self, goal, seed, parent, p, report):
        status = "rejected" if "failure" in report else "numeric"
        if status == "numeric" and (
            not report.get("checks")
            or not {128, 256}.issubset({r["dps"] for r in report.get("passes", [])})
        ):
            raise ValueError("incomplete validation")
        with self.db:
            saved = self.db.execute(
                """INSERT OR IGNORE INTO trials
                (task,seed,parent,word,method,via_rule,old,new,report,status)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    goal.key,
                    seed,
                    parent,
                    p.word,
                    p.method,
                    p.rule_id,
                    p.old,
                    p.new,
                    json.dumps(report),
                    status,
                ),
            )
            if not saved.rowcount or status != "numeric":
                return
            # A change in one context is only evidence. Replay a rule on any
            # other tree through the same independent domain checks.
            for rule in abstract(p.old, p.new):
                args = (goal.sem, rule.lhs, rule.rhs)
                self.db.execute(
                    "INSERT OR IGNORE INTO rules(sem,lhs,rhs) VALUES(?,?,?)", args
                )
                self.db.execute(
                    """INSERT OR IGNORE INTO support(rule,trial)
                    SELECT id,? FROM rules WHERE sem=? AND lhs=? AND rhs=?""",
                    (saved.lastrowid, *args),
                )

    def retract(self, trial, report, seed):
        if "failure" not in report:
            raise ValueError("missing counterexample")
        prior = json.loads(trial["report"])
        prior.update(report)
        prior["retracted_seed"] = seed
        with self.db:
            self.db.execute(
                "UPDATE trials SET status='retracted',report=? WHERE id=?",
                (json.dumps(prior), trial["id"]),
            )

    def rulebook(self, mode):
        rows = self.db.execute(
            "SELECT * FROM live_rules WHERE sem=? ORDER BY id DESC LIMIT 256", (mode,)
        )
        return [(r["id"], Rule(r["lhs"], r["rhs"])) for r in rows]

    def library(self, mode):
        # Only the shorter side is added as a new building block.
        return [
            r[0]
            for r in self.db.execute(
                """SELECT DISTINCT new FROM trials
             JOIN tasks ON trials.task=tasks.key WHERE status='numeric' AND sem=? AND length(new)<=512
             ORDER BY length(new), new LIMIT 128""",
                (mode,),
            )
        ]

    def feedback(self, goal):
        pairs = []
        seeds = []
        rows = self.db.execute(
            """SELECT seed,report FROM trials WHERE task=? AND status!='numeric'
                            ORDER BY id DESC LIMIT 20""",
            (goal.key,),
        )
        for row in rows:
            report = json.loads(row["report"])
            failure = report["failure"]
            seed = report.get("retracted_seed", row["seed"])
            if seed not in seeds and len(seeds) < 3:
                seeds.append(seed)
            # Rounded coordinates only guide generation. For validation the
            # original sample batches are regenerated at full precision.
            pair = tuple(
                None if failure[k] is None else complex(failure[k].replace(" ", ""))
                for k in ("x", "y")
            )
            if (
                pair != (None, None)
                and all(z is None or math.isfinite(abs(z)) for z in pair)
                and pair not in pairs
                and len(pairs) < 3
            ):
                pairs.append(pair)
        return pairs, seeds

    def finish(self, goal, seed, before, after, generated, checked, retracted, elapsed):
        with self.db:
            self.db.execute("UPDATE tasks SET visits=visits+1 WHERE key=?", (goal.key,))
            self.db.execute(
                """INSERT INTO rounds(task,seed,before_k,after_k,generated,checked,retracted,elapsed)
                              VALUES(?,?,?,?,?,?,?,?)""",
                (goal.key, seed, before, after, generated, checked, retracted, elapsed),
            )

    def counts(self):
        return dict(
            self.db.execute(
                "SELECT status,count(*) FROM trials GROUP BY status"
            ).fetchall(),
            rules=self.db.execute("SELECT count(*) FROM live_rules").fetchone()[0],
            rounds=self.db.execute("SELECT count(*) FROM rounds").fetchone()[0],
        )
