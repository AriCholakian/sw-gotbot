"""Play a checkpoint in a chosen house and install its best game for the web UI.

    .venv/bin/python watch_game.py runs/exp1/b-ladder/latest.pt --house greyjoy
    .venv/bin/python watch_game.py CKPT --house stark --opponents pool --games 48 --pick loss

Plays --games games (one agent seat, the rest from --opponents) with every
finished game saved, picks one, and copies it to the web UI's
local-entire-game.json (--ui-dir). Then restart the local game server
(`NODE_ENV=development npx ts-node -T src/server/server.ts`, not `yarn
run-server`, which deletes the file) and open http://localhost:8080/static/#1.
Click game-log entries to replay the board at that moment.

--pick win   the agent's best win: full-length games first, then most castles,
             then the narrowest lead over second place (default)
--pick loss  the agent's worst result, for finding mistakes
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--house", default="greyjoy")
    ap.add_argument("--opponents", default="allsmart")
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--pick", choices=["win", "loss"], default="win")
    ap.add_argument("--out", default="", help="export directory (default runs/watch/<house>)")
    ap.add_argument("--ui-dir", default=str(Path.home() / "projects/sw-gotbot/agot-bg-game-server/src/server/website-client"))
    a = ap.parse_args()

    out = Path(a.out or HERE / "runs" / "watch" / a.house)
    if out.exists():
        shutil.rmtree(out)
    procs = 4
    envs = max(1, -(-a.games // procs))
    subprocess.run([sys.executable, str(HERE / "evaluate.py"), a.checkpoint, "--opponents", a.opponents,
                    "--games", str(procs * envs), "--procs", str(procs), "--envs", str(envs), "--device", "cpu",
                    "--agent-house", a.house, "--export-dir", str(out)], check=True, cwd=HERE)

    games = [json.loads(l) for l in open(out / "index.jsonl")]
    games = [g for g in games if not g["truncated"] and a.house in g["agentHouses"]]
    if not games:
        sys.exit("no finished games")

    def lead(g):
        mine = g["castles"][a.house]
        return mine - max(v for h, v in g["castles"].items() if h != a.house)

    if a.pick == "win":
        wins = [g for g in games if g["winner"] == a.house]
        if not wins:
            sys.exit(f"the agent won none of {len(games)} games as {a.house}")
        best = max(wins, key=lambda g: (g["turn"] >= 10, g["castles"][a.house], -lead(g)))
        print(f"{len(wins)}/{len(games)} games won as {a.house}")
    else:
        best = min(games, key=lambda g: (g["castles"][a.house], lead(g)))

    dest = Path(a.ui_dir) / "local-entire-game.json"
    shutil.copyfile(best["file"], dest)
    order = sorted(best["castles"].items(), key=lambda kv: -kv[1])
    print(f"picked: winner {best['winner']}, round {best['turn']}, castles " + ", ".join(f"{h} {v}" for h, v in order))
    print(f"installed -> {dest}")


if __name__ == "__main__":
    main()
