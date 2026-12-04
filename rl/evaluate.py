"""Evaluate a checkpoint: one agent seat against 5 bots of a lineup.

    env -u CUDA_VISIBLE_DEVICES .venv/bin/python evaluate.py runs/x/latest.pt --opponents allsmart --games 300

Win rate with a 95% Wilson interval (chance = 1/6) and a per-house breakdown,
comparable to the TypeScript eval harness numbers for SmartBot.
"""
from __future__ import annotations

import argparse
import collections
import math

import torch

from agot_rl.envclient import ProcSpec, VecEnv
from agot_rl.models import build_policy, masked_logits
from train import play_quality


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--opponents", default="allsmart")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--json", action="store_true", help="also print a JSON summary line")
    ap.add_argument("--agent-house", default="", help='"rotate" deals every house equally; or a house id')
    ap.add_argument("--export-dir", default="", help="save every finished game for the web UI (see watch_game.py)")
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location=device)
    a = ck["arch"]
    model = build_policy(a).to(device).eval()
    model.load_state_dict(ck["model"])

    env = VecEnv(specs=[ProcSpec(args.procs, envs=args.envs, agents=1, opponents=args.opponents, shaping=0.0,
                                 agent_house=args.agent_house, export_dir=args.export_dir,
                                 order_mode=a.get("order_mode", "fixed"))], seed=args.seed)
    if env.obs_dim != a["obs_dim"]:
        raise SystemExit(f"checkpoint expects obs_dim {a['obs_dim']}, env has {env.obs_dim}: it was trained on another env version")
    batch = env.reset()
    # Every env contributes the same number of games. Taking "the first N games
    # to finish" over-samples short games: an env steps once per agent decision,
    # so games where the agent has few units (usually going badly) end sooner.
    per_env = math.ceil(args.games / env.n)
    env_games = [0] * env.n
    wins, games = 0, 0
    per_house = collections.defaultdict(lambda: [0, 0, 0])  # wins, games, castles
    castles_total, rank_total = 0, 0
    truncated = 0
    metrics = []
    while min(env_games) < per_env:
        with torch.inference_mode():
            logits, _ = model(torch.from_numpy(batch.obs).to(device))
            logits = masked_logits(logits, torch.from_numpy(batch.masks).to(device))
            acts = logits.argmax(-1) if args.greedy else torch.distributions.Categorical(logits=logits).sample()
        batch = env.step(acts.cpu().numpy())
        for i, ep in enumerate(batch.episodes):
            if not ep or env_games[i] >= per_env:
                continue
            env_games[i] += 1
            if ep["truncated"]:
                truncated += 1
            if ep.get("metrics") and not ep["truncated"]:
                metrics.append(ep["metrics"])
            won = ep["winner"] in ep["agentHouses"]
            wins += won
            games += 1
            h = ep["agentHouses"][0]
            c = ep.get("castles") or {}
            mine = c.get(h, 0)
            castles_total += mine
            rank_total += 1 + sum(1 for o, v in c.items() if o != h and v > mine)
            per_house[h][0] += won
            per_house[h][1] += 1
            per_house[h][2] += mine
    env.close()
    lo, hi = wilson(wins, games)
    print(f"{args.checkpoint} vs 5x {args.opponents} ({'greedy' if args.greedy else 'sampled'}): "
          f"{wins}/{games} = {100*wins/games:.1f}% [{100*lo:.1f}, {100*hi:.1f}] (chance 16.7%), "
          f"castles {castles_total/games:.2f}, rank {rank_total/games:.2f}, truncated {truncated}")
    for h, (k, n, c) in sorted(per_house.items()):
        print(f"  {h:10} {k}/{n}  castles {c/n:.2f}")
    house_avg_castles = sum(c / n for _, n, c in per_house.values()) / len(per_house)
    house_avg_win = sum(k / n for k, n, _ in per_house.values()) / len(per_house)
    print(f"  house-balanced: win {100*house_avg_win:.1f}%, castles {house_avg_castles:.2f}")
    play = play_quality(metrics)
    if play:
        print("  play quality: " + ", ".join(f"{k} {v}" for k, v in play.items()))
    if args.json:
        import json
        print("JSON " + json.dumps({"checkpoint": args.checkpoint, "opponents": args.opponents, "greedy": args.greedy,
                                    "games": games, "wins": wins, "houseAvgWin": house_avg_win, "houseAvgCastles": house_avg_castles, "castles": castles_total / games, "rank": rank_total / games, "play": play,
                                    "perHouse": {h: {"wins": k, "games": n, "castles": c / n} for h, (k, n, c) in per_house.items()}}))


if __name__ == "__main__":
    main()
