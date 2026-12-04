"""Local live view of training runs.

    .venv/bin/python dashboard.py            # http://127.0.0.1:8765
    .venv/bin/python dashboard.py --port 9000

Serves dashboard.html and a small JSON API over the runs/ directory:
  /api/runs                   every run (a directory with log.jsonl) + status
  /api/log?run=<r>&since=<n>  log entries from line n on
  /api/out?name=<f>           tail of runs/<f>.out (driver / experiment logs)
Runs under runs/archive/ are not listed (move finished experiments there to hide them).
Stdlib only, read-only, bound to localhost.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PAGE = HERE / "dashboard.html"


def safe_path(rel: str, suffix: str = "") -> Path | None:
    """runs/<rel><suffix>, or None if it would leave runs/."""
    p = (RUNS / (rel + suffix)).resolve()
    return p if p.is_relative_to(RUNS.resolve()) else None


def live_runs() -> dict[str, int]:
    """Run directory (relative to runs/) -> pid, for train.py processes now running."""
    out: dict[str, int] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in argv]
        if not any(a.endswith("train.py") for a in args) or "--run" not in args:
            continue
        i = args.index("--run")
        if i + 1 < len(args):
            try:
                cwd = Path(os.readlink(d / "cwd"))
            except OSError:
                cwd = HERE
            run = (cwd / args[i + 1]).resolve()
            if run.is_relative_to(RUNS.resolve()):
                out[str(run.relative_to(RUNS.resolve()))] = int(d.name)
    return out


def list_runs() -> dict:
    live = live_runs()
    runs = []
    for log in sorted(RUNS.rglob("log.jsonl")):
        rel = str(log.parent.relative_to(RUNS))
        if rel.split("/")[0] == "archive":
            continue
        st = log.stat()
        cfg = {}
        try:
            cfg = json.loads((log.parent / "config.json").read_text())
        except (OSError, ValueError):
            pass
        runs.append({"run": rel, "mtime": st.st_mtime, "size": st.st_size, "pid": live.get(rel),
                     "config": {k: cfg[k] for k in ("curriculum", "rank_reward", "mid_shaping", "order_mode", "lr", "total_hours", "d_model", "layers") if k in cfg}})
    outs = sorted((p.stem for p in RUNS.glob("*.out")), key=lambda n: -(RUNS / f"{n}.out").stat().st_mtime)
    return {"now": time.time(), "runs": runs, "outs": outs}


def read_log(rel: str, since: int) -> dict:
    p = safe_path(rel, "/log.jsonl")
    if p is None or not p.exists():
        return {"error": "no such run"}
    entries, n = [], 0
    with p.open() as f:
        for n, line in enumerate(f, 1):
            if n <= since:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                n -= 1  # partial last line: read it again next time
                break
    return {"entries": entries, "next": max(n, since)}


def tail_out(name: str, lines: int = 40) -> dict:
    p = safe_path(name, ".out")
    if p is None or not p.exists():
        return {"error": "no such file"}
    text = p.read_text(errors="replace").splitlines()[-lines:]
    return {"lines": [l[:400] for l in text]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                data = list_runs()
            elif u.path == "/api/log":
                data = read_log(q.get("run", ""), int(q.get("since", "0")))
            elif u.path == "/api/out":
                data = tail_out(q.get("name", ""))
            else:
                return self.send(404, b"not found", "text/plain")
            self.send(200, json.dumps(data).encode(), "application/json")
        except Exception as e:  # keep serving
            self.send(500, json.dumps({"error": str(e)}).encode(), "application/json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"training dashboard on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
