"""PPO training for the AGoT bot, from scratch (no imitation), with a curriculum.

    env -u CUDA_VISIBLE_DEVICES .venv/bin/python train.py --run runs/first --device cuda

Every agent seat in every env is played by the current policy (shared
parameters, house-conditioned observations). Each curriculum stage is a mix of
env processes: self-play processes (all 6 seats agents) give most of the data;
processes with one agent seat against fixed bot lineups give data and the
win-rate measurement that gates the next stage.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agot_rl.envclient import ProcSpec, VecEnv
from agot_rl.models import arch_from_spec, build_policy, masked_logits, param_count
from agot_rl.rollout import RolloutStore


@dataclass
class Stage:
    name: str
    procs: list[ProcSpec]
    gate_opponents: str | None = None  # lineup whose 1-agent results gate promotion
    gate_win_rate: float = 1.0
    gate_max_rank: float | None = None # if set, promote on mean final rank <= this instead of win rate
    gate_min_win: float = 0.0          # with gate_max_rank: also require this win rate
    gate_episodes: int = 200
    shaping: float = 0.1               # castle-count reward shaping in this stage


# From scratch: winnable opponents first, then the heuristic pool. Self-play
# processes (agents=6) provide most samples throughout.
STAGES = [
    Stage("1-basics", [ProcSpec(4, agents=6), ProcSpec(4, agents=1, opponents="allrandom"),
                       ProcSpec(4, agents=1, opponents="allsimple")],
          gate_opponents="allsimple", gate_win_rate=0.5),
    # Most data vs the heuristic pool (2 agent seats per game for more samples per
    # game); 1-agent processes are the clean win-rate measurement. Self-play is
    # kept small: with 3 of 12 processes self-play (overnight run 1) the policy
    # drifted after ~600 updates and lost ground vs SimpleBot (99% -> 78%).
    Stage("2-variants", [ProcSpec(1, agents=6), ProcSpec(2, agents=1, opponents="allsimple"),
                         ProcSpec(3, agents=1, opponents="pool"), ProcSpec(6, agents=2, opponents="pool")],
          gate_opponents="pool", gate_win_rate=0.35),
    Stage("3-smartbot", [ProcSpec(5, agents=6), ProcSpec(4, agents=1, opponents="pool"),
                         ProcSpec(3, agents=1, opponents="allsmart")],
          gate_opponents="allsmart", gate_win_rate=1.01, shaping=0.0),  # final stage: no promotion
]

# Opponent ladder. Rung = (lineup, win rate required before promotion). Rungs
# 0-5 are "mix:k" = one agent seat vs k pool bots + (5 - k) SimpleBots; rungs
# 6-7 are "snap:k" = one agent seat vs k frozen past versions of itself + (5 - k)
# pool bots. Each stage: most data at the current rung, some at the previous one
# (against forgetting), one all-agent self-play process. Promotion needs, over
# the last 200 games at the rung, a mean final rank clearly better than a fair
# share (an equal player averages ~3.1 with ties) AND the rung's win rate (chance
# is 1/6), both holding for --gate-patience updates in a row. The bar is highest
# against SimpleBots, where winning outright should be easy. Last rung: no promotion.
LADDER_RUNGS = [("mix:0", 0.5), ("mix:1", 0.4), ("mix:2", 0.3), ("mix:3", 0.25), ("mix:4", 0.25), ("mix:5", 0.25),
                ("snap:2", 0.25), ("snap:4", None)]


def rung_spec(label: str, count: int) -> ProcSpec:
    if label.startswith("snap:"):
        return ProcSpec(count, agents=1, snapshots=int(label[5:]), opponents="pool")
    return ProcSpec(count, agents=1, opponents=label)


LADDER = [
    Stage(f"L{k}-{label.replace(':', '')}", [ProcSpec(1, agents=6), rung_spec(LADDER_RUNGS[max(0, k - 1)][0], 2), rung_spec(label, 9)],
          gate_opponents=label, gate_max_rank=2.75 if min_win is not None else 0.0, gate_min_win=min_win or 0.0)
    for k, (label, min_win) in enumerate(LADDER_RUNGS)
]
CURRICULA = {"default": STAGES, "ladder": LADDER}


@dataclass
class Config:
    run: str = "runs/default"
    device: str = "cuda"
    seed: int = 1
    envs_per_proc: int = 24
    rollout_steps: int = 64           # lock-step env steps per rollout
    epochs: int = 3
    minibatch: int = 1024
    amp: bool = True                  # bf16 autocast on CUDA (the laptop 3050 has ~3.7 GB). Not fp16:
                                      # fp16 + GradScaler hit inf grads, the scale collapsed and every
                                      # optimizer step was skipped from ~update 220 on (overnight run 1).
    lr: float = 2.5e-4
    gamma: float = 0.999              # per decision (~250 decisions per seat per game)
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    d_model: int = 128
    layers: int = 3
    total_hours: float = 1.0
    start_stage: int = 0
    checkpoint_every: int = 20        # updates
    snapshot_minutes: float = 30.0    # keep a numbered checkpoint this often (progress curve)
    stop_at: str = ""                 # optional wall-clock stop time "HH:MM" (overrides total_hours if earlier)
    resume: str = ""
    reset_opt: bool = False           # on resume, start Adam fresh (weights only)
    curriculum: str = "default"       # "default" (SimpleBot -> pool) or "ladder" (mix:0 .. mix:5)
    rank_reward: float = 0.0          # terminal reward by final rank: +x for 1st .. -x for 6th
    mid_shaping: float = 0.0          # midgame potential + battle shaping scale at the start
    anneal_start: float = 0.3         # fraction of the run where mid shaping starts shrinking ...
    anneal_end: float = 0.8           # ... and where it reaches 0
    order_mode: str = "fixed"         # "fixed" (alphabetical), "choose" (network picks the next region), "intent" (target first)
    gate_min_win: float = -1.0        # ladder: override every rung's required win rate (-1 = the rung's own, see LADDER_RUNGS)
    gate_patience: int = 3            # the promotion test must pass this many updates in a row
    snapshot_every: int = 5           # updates between frozen copies of the policy (opponents on snap:k rungs)
    snapshot_pool: int = 4            # opponents come from the last this-many copies (~5 min back with the defaults)
    snapshot_save_every: int = 20     # also keep every n-th update's copy on disk (<run>/snapshots/)


def build_env(cfg: Config, stage: Stage, seed: int, mid: float = 0.0) -> VecEnv:
    specs = [ProcSpec(p.count, envs=cfg.envs_per_proc, agents=p.agents, snapshots=p.snapshots, opponents=p.opponents, shaping=stage.shaping,
                      rank_reward=cfg.rank_reward, mid_shaping=mid, order_mode=cfg.order_mode)
             for p in stage.procs]
    return VecEnv(specs=specs, seed=seed)


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h


def play_quality(eps: list[dict]) -> dict:
    """Ratios from the env's per-game play-quality counters (see METRIC_KEYS in AgotEnv.ts)."""
    if not eps:
        return {}
    tot = {k: sum(e.get(k, 0) for e in eps) for k in eps[0]}
    ratio = lambda a, b: round(tot[a] / tot[b], 3) if tot.get(b) else None
    return {"games": len(eps), "wasted_stars_per_round": ratio("wastedStars", "planning"),
            "supports_useful": ratio("supportsUseful", "supports"), "attacks_supported": ratio("attacksSupported", "attacks"),
            "march_trims": ratio("marchTrims", "marches")}


HOUSES = ["baratheon", "greyjoy", "lannister", "martell", "stark", "tyrell"]


def game_summary(games: list[dict]) -> dict:
    """How the agent's recent games went (one agent seat), for the dashboard."""
    n = len(games)
    if not n:
        return {}
    mean = lambda f: round(float(np.mean([f(g) for g in games])), 3)
    tot = lambda k: sum(g["m"].get(k, 0) for g in games)
    rate = lambda a, b: round(tot(a) / tot(b), 3) if tot(b) else None
    houses = {}
    for h in HOUSES:
        hg = [g for g in games if g["house"] == h]
        if hg:
            houses[h] = [sum(g["won"] for g in hg), len(hg), round(float(np.mean([g["castles"] for g in hg])), 2)]
    return {
        "n": n,
        "rank_hist": [round(sum(g["rank"] == r for g in games) / n, 3) for r in range(1, 7)],
        "turn": mean(lambda g: g["turn"]),
        "early": mean(lambda g: g["turn"] < 10),
        "battles": mean(lambda g: g["m"].get("battlesWon", 0) + g["m"].get("battlesLost", 0)),
        "battle_win": round(tot("battlesWon") / (tot("battlesWon") + tot("battlesLost")), 3) if tot("battlesWon") + tot("battlesLost") else None,
        "attacks": mean(lambda g: g["m"].get("attacks", 0)),
        "attacks_supported": rate("attacksSupported", "attacks"),
        "supports_useful": rate("supportsUseful", "supports"),
        "wasted_stars": rate("wastedStars", "planning"),
        "march_trims": rate("marchTrims", "marches"),
        "end_supply": mean(lambda g: g["m"].get("endSupply", 0)),
        "end_power": mean(lambda g: g["m"].get("endPower", 0)),
        "end_units": mean(lambda g: g["m"].get("endUnits", 0)),
        "houses": houses,
        # per house: games finishing 1st..6th
        "house_ranks": {h: [sum(1 for g in games if g["house"] == h and g["rank"] == r) for r in range(1, 7)] for h in houses},
    }


def gate_check(stage: Stage, cfg: Config, k: int, m: int, mean_rank: float | None) -> tuple[bool, str]:
    """Whether the agent's last games vs the stage's gate lineup pass the promotion test (one update)."""
    if stage.gate_max_rank is not None:
        rank_ok = mean_rank is not None and mean_rank <= stage.gate_max_rank
        min_win = stage.gate_min_win if cfg.gate_min_win < 0 else cfg.gate_min_win
        win_ok = m > 0 and k / m >= min_win
        why = f"mean rank {mean_rank} and {k}/{m} wins over {m} games vs {stage.gate_opponents}"
        return m >= stage.gate_episodes and rank_ok and win_ok, why
    return m >= stage.gate_episodes and wilson_lower(k, m) >= stage.gate_win_rate, f"{k}/{m} wins vs {stage.gate_opponents}"


def main() -> None:
    ap = argparse.ArgumentParser()
    for f, v in asdict(Config()).items():
        t = (lambda x: x.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v)
        ap.add_argument(f"--{f.replace('_', '-')}", type=t, default=v)
    cfg = Config(**{k.replace("-", "_"): v for k, v in vars(ap.parse_args()).items()})

    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    log = (run / "log.jsonl").open("a")
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    STAGES = CURRICULA[cfg.curriculum]
    stage_i = cfg.start_stage
    cur_mid = cfg.mid_shaping
    env = build_env(cfg, STAGES[stage_i], cfg.seed, cur_mid)
    off = env.spec["offsets"]
    arch = arch_from_spec(env.spec, d=cfg.d_model, layers=cfg.layers)
    model = build_policy(arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    use_amp = cfg.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    update = 0
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location=device)
        model.load_state_dict(ck["model"])
        if not cfg.reset_opt:
            opt.load_state_dict(ck["opt"])
        update, stage_i = ck["update"], ck.get("stage", stage_i)
        if stage_i != cfg.start_stage:  # env was built for start_stage
            env.close()
            env = build_env(cfg, STAGES[stage_i], cfg.seed + update, cur_mid)
            off = env.spec["offsets"]
    print(f"model {param_count(model)/1e6:.2f}M params, {env.n} envs, stage {STAGES[stage_i].name}", flush=True)

    store = RolloutStore(cfg.gamma, cfg.lam)
    # Recent 1-agent episode outcomes per opponent lineup: deque of (won, agent_house, castles, rank)
    results: dict[str, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=STAGES[stage_i].gate_episodes))
    # Same games with more detail, for the dashboard (not used for gating).
    history: dict[str, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=200))
    batch = env.reset()
    t_start = time.time()
    decisions_total = 0

    # Frozen past versions of the policy: opponents in snapshot seats (snap:k rungs).
    snap_pool: list[tuple[int, torch.nn.Module]] = []
    (run / "snapshots").mkdir(exist_ok=True)

    def add_snapshot(fresh: bool = False) -> None:
        """Freeze a copy of the current policy into the opponent pool (fresh: drop the older copies)."""
        m = build_policy(arch).to(device).eval()
        m.load_state_dict(model.state_dict())
        m.requires_grad_(False)
        if fresh:
            snap_pool.clear()
        snap_pool.append((update, m))
        del snap_pool[:-cfg.snapshot_pool]
        if update % cfg.snapshot_save_every == 0:
            torch.save({"model": model.state_dict(), "arch": arch, "update": update}, run / "snapshots" / f"u{update:05d}.pt")

    # Per env: which frozen model plays each snapshot seat in its current game.
    seat_snap: list[dict[str, torch.nn.Module]] = [{} for _ in range(env.n)]

    def assign_snapshots(i: int) -> None:
        spec = env.env_spec[i]
        houses = batch.agent_houses[i]
        seat_snap[i] = {h: random.choice(snap_pool)[1] for h in houses[spec.agents:]} if spec.snapshots else {}

    def save(tag: str) -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update, "stage": stage_i,
                    "arch": arch}, run / f"{tag}.pt")

    add_snapshot()
    for i in range(env.n):
        assign_snapshots(i)

    deadline = t_start + cfg.total_hours * 3600
    if cfg.stop_at:
        hh, mm = map(int, cfg.stop_at.split(":"))
        lt = time.localtime()
        stop = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hh, mm, 0, 0, 0, -1))
        if stop <= time.time():
            stop += 24 * 3600
        deadline = min(deadline, stop)
    last_snapshot = time.time()

    def mid_now() -> float:
        """Midgame shaping scale: full until anneal_start, linear to 0 at anneal_end (fractions of the run)."""
        if not cfg.mid_shaping:
            return 0.0
        frac = (time.time() - t_start) / max(1.0, deadline - t_start)
        k = (cfg.anneal_end - frac) / max(1e-6, cfg.anneal_end - cfg.anneal_start)
        return cfg.mid_shaping * min(1.0, max(0.0, k))

    parts_acc: list[dict] = []
    metrics_acc: list[dict] = []
    gate_streak = 0

    if use_amp and amp_dtype == torch.float16:
        print("warning: no bf16 on this GPU; fp16 autocast without GradScaler may overflow", flush=True)

    while time.time() < deadline:
        # ---------------- collect
        model.eval()
        t0 = time.time()
        # Collect until the learner made about rollout_steps x envs decisions: on snap:k rungs
        # the frozen seats' decisions don't count, so a rollout takes more env steps there.
        target, learner_n, steps = cfg.rollout_steps * env.n, 0, 0
        while learner_n < target and steps < 4 * cfg.rollout_steps:
            steps += 1
            with torch.inference_mode():
                obs_t = torch.from_numpy(batch.obs).to(device)
                mask_t = torch.from_numpy(batch.masks).to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, values = model(obs_t)
                logits, values = logits.float(), values.float()
                dist = torch.distributions.Categorical(logits=masked_logits(logits, mask_t))
                actions = dist.sample()
                logps = dist.log_prob(actions)
                # Snapshot seats: the frozen model of that seat decides instead (grouped per model).
                groups: dict[int, tuple[torch.nn.Module, list[int]]] = {}
                for i in range(env.n):
                    snap = seat_snap[i].get(batch.houses[i])
                    if snap is not None:
                        groups.setdefault(id(snap), (snap, []))[1].append(i)
                for snap, idx in groups.values():
                    ix = torch.tensor(idx, device=device)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        sl, _ = snap(obs_t[ix])
                    actions[ix] = torch.distributions.Categorical(logits=masked_logits(sl.float(), mask_t[ix])).sample()
            a_np, lp_np, v_np = actions.cpu().numpy(), logps.cpu().numpy(), values.float().cpu().numpy()
            obs16 = batch.obs.astype(np.float16)
            for i in range(env.n):
                if batch.houses[i] not in seat_snap[i]:  # learner decision
                    learner_n += 1
                    store.add_decision(i, batch.houses[i], obs16[i], batch.masks[i], int(a_np[i]), float(lp_np[i]), float(v_np[i]))
            batch = env.step(a_np)
            decisions_total += env.n
            for i in range(env.n):
                store.apply_events(i, batch.events[i])
                ep = batch.episodes[i]
                spec = env.env_spec[i]
                if ep:
                    assign_snapshots(i)  # the env already started its next game
                if ep and spec.agents == 1 and not ep["truncated"]:
                    me = ep["agentHouses"][0]  # seat 0 = the learner
                    c = ep.get("castles") or {}
                    mine = c.get(me, 0)
                    rank = 1 + sum(1 for h, v in c.items() if h != me and v > mine)
                    won = ep["winner"] == me
                    mm = (ep.get("metricsByHouse") or {}).get(me) or ep.get("metrics") or {}
                    results[spec.label].append((won, me, mine, rank))
                    history[spec.label].append({"won": won, "house": me, "castles": mine, "rank": rank, "turn": ep["turn"], "m": mm})
                    if ep.get("rewardParts") and not spec.snapshots:
                        parts_acc.append(ep["rewardParts"])
                    if mm:
                        metrics_acc.append(mm)
                elif ep and not ep["truncated"] and ep.get("metrics"):
                    metrics_acc.append(ep["metrics"])
        collect_s = time.time() - t0

        # ---------------- update
        data = store.build_batch()
        if data is None:
            continue
        model.train()
        t1 = time.time()
        n = len(data["action"])
        tensors = {k: torch.from_numpy(v).to(device) for k, v in data.items()}  # obs stays float16
        stats = collections.defaultdict(list)
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=device)
            # Near-equal minibatches of about cfg.minibatch (no tiny leftover: a 1-sample
            # minibatch has no advantage std and its NaN loss was skipped).
            for idx in torch.tensor_split(perm, max(1, round(n / cfg.minibatch))):
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, values = model(tensors["obs"][idx].float())
                logits, values = logits.float(), values.float()
                dist = torch.distributions.Categorical(logits=masked_logits(logits, tensors["mask"][idx]))
                logp = dist.log_prob(tensors["action"][idx])
                adv = tensors["adv"][idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = torch.exp(logp - tensors["logp"][idx])
                pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
                vloss = F.mse_loss(values, tensors["ret"][idx])
                ent = dist.entropy().mean()
                loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if not (torch.isfinite(loss) and torch.isfinite(gn)):
                    stats["skipped"].append(1.0)
                    continue
                opt.step()
                stats["skipped"].append(0.0); stats["gradnorm"].append(gn.item())
                with torch.no_grad():
                    stats["pg"].append(pg.item()); stats["v"].append(vloss.item()); stats["ent"].append(ent.item())
                    stats["kl"].append((tensors["logp"][idx] - logp).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
        update += 1
        update_s = time.time() - t1

        # ---------------- log, gate, checkpoint
        stage = STAGES[stage_i]
        win = {opp: (sum(r[0] for r in d), len(d)) for opp, d in results.items()}
        castles = {opp: round(float(np.mean([r[2] for r in d if len(r) > 2])), 2) for opp, d in results.items() if any(len(r) > 2 for r in d)}
        rank = {opp: round(float(np.mean([r[3] for r in d if len(r) > 3])), 2) for opp, d in results.items() if any(len(r) > 3 for r in d)}
        entry = {"update": update, "stage": stage.name, "hours": round((time.time() - t_start) / 3600, 3),
                 "decisions": decisions_total, "batch": n, "dps": round(steps * env.n / collect_s),
                 "collect_s": round(collect_s, 1), "update_s": round(update_s, 1),
                 **{k: round(float(np.mean(v)), 4) for k, v in stats.items()},
                 "win": {opp: f"{k}/{m}" for opp, (k, m) in win.items()}, "castles": castles, "rank": rank,
                 "mid": round(cur_mid, 4),
                 "parts": {k: round(float(np.mean([p[k] for p in parts_acc])), 4) for k in parts_acc[0]} if parts_acc else {}}
        parts_acc = []
        entry["play"] = play_quality(metrics_acc)
        entry["gate"] = stage.gate_opponents
        entry["snapshots"] = [u for u, _ in snap_pool]
        entry["games"] = {opp: game_summary(list(d)) for opp, d in history.items()}
        metrics_acc = []
        log.write(json.dumps(entry) + "\n"); log.flush()
        if update % 5 == 0 or update == 1:
            print(json.dumps(entry), flush=True)
        if update % cfg.checkpoint_every == 0:
            save("latest")
        if update % cfg.snapshot_every == 0:
            add_snapshot()
        if time.time() - last_snapshot >= cfg.snapshot_minutes * 60:
            save(f"snap-{time.strftime('%H%M')}-u{update:05d}")
            last_snapshot = time.time()

        w = mid_now()
        if w != cur_mid and (abs(w - cur_mid) >= 0.01 or w == 0.0):
            env.set_mid_shaping(w)
            cur_mid = w

        gate = stage.gate_opponents
        if gate and gate in win:
            k, m = win[gate]
            passed, why = gate_check(stage, cfg, k, m, rank.get(gate))
            gate_streak = gate_streak + 1 if passed else 0
            if gate_streak >= cfg.gate_patience and stage_i + 1 < len(STAGES):
                gate_streak = 0
                why += f", {cfg.gate_patience} update(s) in a row" if cfg.gate_patience > 1 else ""
                save(f"stage-{stage.name}-done")
                stage_i += 1
                print(f"== promoted to stage {STAGES[stage_i].name} after {update} updates ({why})", flush=True)
                log.write(json.dumps({"update": update, "promoted": STAGES[stage_i].name, "why": why}) + "\n"); log.flush()
                env.close()
                env = build_env(cfg, STAGES[stage_i], cfg.seed + update, cur_mid)
                store = RolloutStore(cfg.gamma, cfg.lam)
                results = collections.defaultdict(lambda: collections.deque(maxlen=STAGES[stage_i].gate_episodes))
                batch = env.reset()
                if any(p.snapshots for p in STAGES[stage_i].procs) and not any(p.snapshots for p in stage.procs):
                    add_snapshot(fresh=True)  # first past-self rung: opponents start as the current policy
                seat_snap = [{} for _ in range(env.n)]
                for i in range(env.n):
                    assign_snapshots(i)

    save("latest")
    env.close()


if __name__ == "__main__":
    main()
