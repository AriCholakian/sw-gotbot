"""Throughput benchmark: env server(s) + policy inference in the loop.

    .venv/bin/python bench.py --procs 8 --envs 32 --agents 6 --model mlp --device cpu --steps 300

Reports agent decisions/s and finished games/s. --model random samples
uniformly from the legal actions in numpy (isolates env + IPC cost).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from agot_rl.envclient import VecEnv
from agot_rl.models import MlpPolicy, RegionTransformerPolicy, masked_sample, param_count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--envs", type=int, default=32, help="games per env process")
    ap.add_argument("--agents", type=int, default=6, help="agent seats per game")
    ap.add_argument("--opponents", default="pool")
    ap.add_argument("--model", choices=["random", "mlp", "transformer"], default="mlp")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--steps", type=int, default=200, help="batched steps to time (after warm-up)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    venv = VecEnv(args.procs, args.envs, agents=args.agents, opponents=args.opponents)
    device = torch.device(args.device)
    model = None
    if args.model == "mlp":
        model = MlpPolicy(venv.obs_dim, venv.act_dim)
    elif args.model == "transformer":
        model = RegionTransformerPolicy(venv.obs_dim, venv.act_dim)
    if model is not None:
        model = model.to(device).eval()

    rng = np.random.default_rng(0)
    infer_time = 0.0

    def act(batch) -> np.ndarray:
        nonlocal infer_time
        t = time.perf_counter()
        if model is None:
            acts = np.array([rng.choice(np.flatnonzero(m)) for m in batch.masks])
        else:
            with torch.inference_mode():
                obs = torch.from_numpy(batch.obs).to(device, non_blocking=True)
                masks = torch.from_numpy(batch.masks).to(device, non_blocking=True)
                logits, _ = model(obs)
                acts = masked_sample(logits, masks).cpu().numpy()
        infer_time += time.perf_counter() - t
        return acts

    batch = venv.reset()
    for _ in range(10):  # warm-up
        batch = venv.step(act(batch))
    infer_time = 0.0
    games = 0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        batch = venv.step(act(batch))
        games += sum(1 for e in batch.episodes if e)
    dt = time.perf_counter() - t0
    venv.close()
    decisions = args.steps * venv.n
    print(
        f"model={args.model}{'' if model is None else f' ({param_count(model)/1e6:.2f}M params)'} device={args.device} "
        f"procs={args.procs} envs/proc={args.envs} agents={args.agents} | "
        f"{decisions/dt:,.0f} decisions/s, {games/dt:.2f} games/s, "
        f"inference {100*infer_time/dt:.0f}% of wall time ({1000*infer_time/args.steps:.1f} ms per batch of {venv.n})"
    )


if __name__ == "__main__":
    main()
