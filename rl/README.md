# agot-rl

Python side of RL training for the AGoT bots. The game runs in TypeScript env
servers (`agot-bg-game-server/src/server/rl/`); this package drives them and
runs the network.

## Setup

```
cd rl
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy torch
(cd ../agot-bg-game-server && yarn build-headless)
```

If `CUDA_VISIBLE_DEVICES=-1` is set in your shell, run GPU jobs with
`env -u CUDA_VISIBLE_DEVICES ...`.

## Environment

- `AgotEnv.ts`: one game; agent seats decide through atomic steps (orders per
  region, march origin / per-unit destination / leave-token, house card,
  support, bid). Everything else for agent seats goes to an assistant SmartBot
  for now (hybrid control, to be phased out). Opponent seats come from a lineup.
- `spaces.ts`: observation layout (58 regions x 46 features + 113 globals =
  2781 floats, houses relative to the acting house) and the flat 110-slot
  action space with legality masks from the engine's own validators.
- Rewards: events `{house, reward, done}` = castle-count shaping since that
  house's last decision + terminal win reward. Per-env RNG streams make every
  episode reproducible.
- `envServer.ts`: K games per Node process, length-prefixed binary frames over
  stdin/stdout; `--selfbench N` runs a random policy with no IPC.

## Benchmark (laptop: Ryzen 7 5800H, RTX 3050 Laptop, 6 agent seats/game)

`bench.py --procs P --envs K --agents 6 --model {random,mlp,transformer} --device {cpu,cuda}`

| Setup | agent decisions/s | inference share |
|---|---|---|
| env only (8 node procs selfbench) | ~16,000 | - |
| Python loop, random actions | ~8,400 | 8% |
| MLP 1.7M params, CPU | ~7,100 | 23% |
| MLP, GPU | ~8,400 | 5% |
| region transformer 0.4M, CPU | ~1,400 | 85% |
| region transformer, GPU | ~6,100 | 30% |

The loop is lock-step: each round trip waits for the slowest env process
(~25 ms stepping + ~9 ms encoding per 32 games under full CPU load), which
is why it reaches about half the env-only ceiling. Asynchronous collection is
the next throughput lever.

## Training (PPO from scratch)

```
env -u CUDA_VISIBLE_DEVICES .venv/bin/python train.py --run runs/first --device cuda --total-hours 8
env -u CUDA_VISIBLE_DEVICES .venv/bin/python evaluate.py runs/first/latest.pt --opponents allsmart --games 300
```

- One shared policy (`AgotPolicy`: transformer over region tokens; region
  action slots read off each region's token) plays every agent seat.
- No imitation: random init. Curriculum stages in `train.py` (`STAGES`):
  1. self-play + 1 agent vs RandomBots / SimpleBots, promoted when the 95% lower
     bound of the win rate vs 5 SimpleBots reaches 50%;
  2. self-play + 1 agent vs the heuristic pool, promoted at 35% vs the pool;
  3. self-play + pool + SmartBot, castle shaping off.
- Reward: +1 win, plus castle-count shaping (0.1 per castle) in stages 1-2.
- `rollout.py`: per-seat trajectories (rewards go to that seat's previous
  decision), GAE with bootstrap from the seat's next decision; unfinished
  trajectories carry over between rollouts.
- Logs: `runs/<name>/log.jsonl` (losses, entropy, KL, decisions/s, recent
  win counts per opponent lineup). Checkpoints: `latest.pt` every 20 updates
  and `stage-<name>-done.pt` at each promotion. `--resume` continues a run.
- On the laptop 3050 (~3.7 GB usable): fp16 autocast, minibatch 1024.
