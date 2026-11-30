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
from agot_rl.models import AgotPolicy, masked_logits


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
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location=device)
    a = ck["arch"]
    model = AgotPolicy(a["obs_dim"], a["act_dim"], a["region_offset"], d=a["d"], layers=a["layers"]).to(device).eval()
    model.load_state_dict(ck["model"])

    env = VecEnv(specs=[ProcSpec(args.procs, envs=args.envs, agents=1, opponents=args.opponents, shaping=0.0)], seed=args.seed)
    batch = env.reset()
    wins, games = 0, 0
    per_house = collections.defaultdict(lambda: [0, 0])
    truncated = 0
    while games < args.games:
        with torch.inference_mode():
            logits, _ = model(torch.from_numpy(batch.obs).to(device))
            logits = masked_logits(logits, torch.from_numpy(batch.masks).to(device))
            acts = logits.argmax(-1) if args.greedy else torch.distributions.Categorical(logits=logits).sample()
        batch = env.step(acts.cpu().numpy())
        for ep in batch.episodes:
            if not ep or games >= args.games:
                continue
            if ep["truncated"]:
                truncated += 1
            won = ep["winner"] in ep["agentHouses"]
            wins += won
            games += 1
            h = ep["agentHouses"][0]
            per_house[h][0] += won
            per_house[h][1] += 1
    env.close()
    lo, hi = wilson(wins, games)
    print(f"{args.checkpoint} vs 5x {args.opponents} ({'greedy' if args.greedy else 'sampled'}): "
          f"{wins}/{games} = {100*wins/games:.1f}% [{100*lo:.1f}, {100*hi:.1f}] (chance 16.7%), truncated {truncated}")
    for h, (k, n) in sorted(per_house.items()):
        print(f"  {h:10} {k}/{n}")


if __name__ == "__main__":
    main()
