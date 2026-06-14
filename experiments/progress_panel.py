"""Tiny web panel for monitoring corpus build progress.

Runs LOCALLY on the user's machine. Every poll, SSHes into the remote
host to tail /tmp/k17.log and a `ps` snapshot. Parses, renders HTML.

Pure stdlib. No deps.

Usage:
    PANEL_SSH="ssh -p PORT user@HOST" \\
    python experiments/progress_panel.py

Then browse http://localhost:8080.
"""
from __future__ import annotations

import html
import os
import re
import shlex
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG_PATH = os.environ.get("PANEL_LOG", "/tmp/k17.log")
PORT = int(os.environ.get("PANEL_PORT", "8080"))
PID_PATH = os.environ.get("PANEL_PID", "/tmp/k17.pid")
EXPECTED_MAX_K = int(os.environ.get("PANEL_MAX_K", "17"))
SSH_CMD = os.environ.get("PANEL_SSH", "")  # e.g. "ssh -p PORT user@HOST"

LEVEL_RE = re.compile(
    r"\[level\s+(\d+)\]\s+(\d+)\s+new sigs\s+total=\s*(\d+)\s+level=([\d.]+)s\s+cumul=([\d.]+)s"
)
SPLIT_RE = re.compile(
    r"\[k=\s*(\d+)\s+kl=\s*(\d+)\s+kr=\s*(\d+)\]\s+([\d,]+)\s+pairs\s+new=\s*(\d+)\s+([\d.]+)s"
)
SAVED_RE = re.compile(r"\[saved\]\s+(\d+) records → (\S+)")


def _read_remote(path: str, tail_lines: int = 2000) -> str:
    """Fetch tail of remote file via SSH. Returns text or '' on failure."""
    if not SSH_CMD:
        # local mode
        try:
            with open(path, "r", errors="replace") as f:
                return f.read()
        except FileNotFoundError:
            return ""
    cmd = SSH_CMD.split() + [f"tail -n {tail_lines} {shlex.quote(path)} 2>/dev/null"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return r.stdout
    except Exception:
        return ""


def parse_log(path: str) -> dict:
    """Return parsed state from log."""
    out = {
        "levels": [],            # list of dicts (k, new, total, level_s, cumul_s)
        "splits_latest": [],     # last few split lines
        "saved": None,           # (count, path) if saved
        "last_line": None,
        "raw_tail": [],          # last 20 lines for context
    }
    text = _read_remote(path)
    if not text:
        return out
    lines = text.splitlines(keepends=True)
    out["raw_tail"] = lines[-40:]
    out["last_line"] = lines[-1].rstrip() if lines else None
    for line in lines:
        m = LEVEL_RE.search(line)
        if m:
            out["levels"].append({
                "k": int(m.group(1)),
                "new": int(m.group(2)),
                "total": int(m.group(3)),
                "level_s": float(m.group(4)),
                "cumul_s": float(m.group(5)),
            })
            continue
        m = SAVED_RE.search(line)
        if m:
            out["saved"] = (int(m.group(1)), m.group(2))
            continue
        m = SPLIT_RE.search(line)
        if m:
            out["splits_latest"].append({
                "k": int(m.group(1)),
                "kl": int(m.group(2)),
                "kr": int(m.group(3)),
                "pairs": int(m.group(4).replace(",", "")),
                "new": int(m.group(5)),
                "s": float(m.group(6)),
            })
    out["splits_latest"] = out["splits_latest"][-12:]
    return out


def process_state(pid_path: str) -> tuple[str, str]:
    """Return (status, detail) via SSH to remote — 'running' / 'dead' / 'unknown'."""
    if not SSH_CMD:
        # local mode
        if not os.path.exists(pid_path):
            return ("unknown", "no pidfile")
        try:
            with open(pid_path) as f:
                pid = int(f.read().strip())
        except Exception as e:
            return ("unknown", f"pidfile parse: {e}")
        try:
            r = subprocess.run(
                ["ps", "-p", str(pid), "-o", "pid,stat,etime,pcpu,pmem"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0 and str(pid) in r.stdout:
                return ("running", r.stdout.strip().split("\n")[-1])
            return ("dead", "process exited")
        except Exception as e:
            return ("unknown", str(e))
    # remote
    cmd = SSH_CMD.split() + [
        f"PID=$(cat {shlex.quote(pid_path)} 2>/dev/null); "
        f"if [ -n \"$PID\" ]; then ps -p $PID -o pid,stat,etime,pcpu,pmem 2>/dev/null | tail -1; fi"
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        text = r.stdout.strip()
        if not text or "PID" in text or not any(c.isdigit() for c in text):
            return ("dead", "process exited")
        return ("running", text)
    except Exception as e:
        return ("unknown", str(e))


def eta_estimate(levels: list) -> str:
    """Project remaining time based on level scaling (~10× growth per +2K)."""
    if not levels:
        return "—"
    last = levels[-1]
    cur_k = last["k"]
    if cur_k >= EXPECTED_MAX_K:
        return "(complete)"
    last_dt = last["level_s"]
    remaining = 0.0
    growth = 10.0
    dt = last_dt
    for k in range(cur_k + 2, EXPECTED_MAX_K + 1, 2):
        dt *= growth
        remaining += dt
    if remaining < 60:
        return f"~{remaining:.0f}s"
    if remaining < 3600:
        return f"~{remaining/60:.1f} min"
    return f"~{remaining/3600:.1f} h"


CSS = """
body { font-family: ui-monospace, 'SF Mono', Menlo, monospace; max-width: 920px;
       margin: 16px auto; padding: 0 12px; background: #0b0d10; color: #d7dfe7; }
h1 { font-size: 18px; margin: 4px 0; color: #6ee7b7; }
h2 { font-size: 14px; margin: 16px 0 6px; color: #9caec2; border-bottom: 1px solid #1f2937; padding-bottom: 2px; }
.meta { color: #9caec2; font-size: 11px; margin: 4px 0 12px; }
.pill { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-right: 4px; }
.pill.running { background: #16a34a; color: white; }
.pill.dead { background: #dc2626; color: white; }
.pill.done { background: #0284c7; color: white; }
.pill.unknown { background: #6b7280; color: white; }
table { border-collapse: collapse; width: 100%; font-size: 12px; margin: 4px 0; }
th, td { padding: 3px 8px; text-align: right; border-bottom: 1px solid #1f2937; }
th { background: #111827; color: #9caec2; font-weight: normal; text-align: right; }
td.l, th.l { text-align: left; }
.faint { color: #6b7280; }
pre { background: #111827; padding: 8px; border-radius: 4px; font-size: 10px;
      overflow-x: auto; white-space: pre-wrap; }
.eta { color: #fbbf24; font-weight: bold; }
"""

HTML_TMPL = """<!doctype html>
<html><head><meta charset=utf-8><title>K={maxk} enum progress</title>
<style>{css}</style>
<meta http-equiv="refresh" content="3">
</head><body>
<h1>nems — K={maxk} enumeration</h1>
<div class=meta>
  <span class="pill {status}">{status}</span>
  log: {log} &nbsp;|&nbsp; updated: {now} &nbsp;|&nbsp; pid: {pid_detail}
</div>

<h2>levels completed</h2>
<table>
<tr><th>K</th><th>new sigs</th><th>cumulative total</th><th>level wall</th><th>cumul wall</th></tr>
{level_rows}
</table>
<div class=meta>ETA to K={maxk}: <span class=eta>{eta}</span></div>

<h2>latest splits (current level in progress)</h2>
<table>
<tr><th>K</th><th>kl</th><th>kr</th><th>pairs</th><th>new sigs</th><th>wall</th></tr>
{split_rows}
</table>

<h2>tail of log</h2>
<pre>{tail}</pre>

{saved_html}
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_response(404); self.end_headers(); return
        state = parse_log(LOG_PATH)
        status, detail = process_state(PID_PATH)
        if state["saved"]:
            status = "done"
        # build level table rows
        if state["levels"]:
            lvl_rows = "\n".join(
                f"<tr><td>{l['k']}</td><td>{l['new']:,}</td><td>{l['total']:,}</td>"
                f"<td>{l['level_s']:.1f}s</td><td>{l['cumul_s']:.1f}s</td></tr>"
                for l in state["levels"]
            )
        else:
            lvl_rows = "<tr><td colspan=5 class=l faint>no levels parsed yet</td></tr>"
        # split rows
        if state["splits_latest"]:
            sp_rows = "\n".join(
                f"<tr><td>{s['k']}</td><td>{s['kl']}</td><td>{s['kr']}</td>"
                f"<td>{s['pairs']:,}</td><td>{s['new']:,}</td><td>{s['s']:.1f}s</td></tr>"
                for s in state["splits_latest"]
            )
        else:
            sp_rows = "<tr><td colspan=6 class=l faint>—</td></tr>"
        tail = "".join(state["raw_tail"][-25:])
        saved_html = ""
        if state["saved"]:
            n, p = state["saved"]
            saved_html = (f'<h2>output</h2><div class="pill done">saved</div> '
                          f'<code>{html.escape(p)}</code> — {n:,} records')
        body = HTML_TMPL.format(
            maxk=EXPECTED_MAX_K,
            css=CSS,
            status=status,
            log=html.escape(LOG_PATH),
            now=time.strftime("%H:%M:%S"),
            pid_detail=html.escape(detail),
            level_rows=lvl_rows,
            split_rows=sp_rows,
            tail=html.escape(tail),
            saved_html=saved_html,
            eta=eta_estimate(state["levels"]),
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # suppress access log noise
        pass


def main():
    addr = ("0.0.0.0", PORT)
    print(f"# panel serving {LOG_PATH} → http://0.0.0.0:{PORT}")
    print(f"# (use ssh -L {PORT}:localhost:{PORT} to forward)")
    with ThreadingHTTPServer(addr, Handler) as httpd:
        httpd.serve_forever()


if __name__ == "__main__":
    main()
