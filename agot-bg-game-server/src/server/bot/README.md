# Bots

Headless bots for the AGoT game server, used for self-play, evaluation, and as
opponents / baselines for RL-trained bots.

| Bot | File | What it is |
|---|---|---|
| `SmartBot` (v2.1, current baseline) | `SmartBot.ts` | Rule-based heuristic baseline. Engine = `SmartBotBase`, weights = `SMARTBOT_WEIGHTS`. |
| `SmartBotV2_0` | `SmartBotV2_0.ts` | Frozen copy of the v2.0 release, kept as a comparison opponent. |
| Themed variants | `smartBotVariants.ts` | Same engine, different weights + small temperature (Warlord, Castellan, Turtle, Admiral, Banker, Courtier, Raider, Kingslayer, Landgrabber, Besieger, Gambler). |
| `SimpleBot` | `SimpleBot.ts` | Always the first legal option. A floor, not a real opponent. |
| `RandomBot` | `RandomBot.ts` | Uniformly random legal action at every decision. Training noise. |

All bots act only on information a human player would have (no peeking at
hidden placed orders or chosen house cards), and send only actions the
engine's validators accept, so none of the current bots stall games.

## Versioning

`SmartBot.ts` holds the current baseline; `SMARTBOT_VERSION` names it and each
release is tagged in git (`smartbot-v2.0`, `smartbot-v2.1`, ...). Results
reported against "SmartBot" must name the version. The previous release is
kept as a frozen standalone copy (`SmartBotV2_0.ts`) so a new version can be
measured head-to-head against it. The variants share the current engine.

v2.1 changes (naval and orders): ships in covered home seas (bordered by our
land, no enemy ships next door, so unraidable) stay on station and Support;
front seas Raid, Support, or attack enemy ships only with extra confidence
(`navalAttackMargin`); ships don't drift into open sea; ports only Support or
March (forced fallbacks pick the least useless order); no Consolidate Power at
sea and no Raids with nothing in reach unless forced; starred Consolidate Power
goes to raid-safe castles and is resolved as mustering when a unit can be
added; siege engines are a mid/late-game buy (`siegeEarlyMult` /
`siegeMidMult`), except for Besieger and Landgrabber.

## Lineups

`src/utils/botLineups.ts`. Seats are shuffled per game, so every class gets
random houses.

- Fixed: `allsimple`, `onesmart` (1 SmartBot + 5 Simple), `halfsmart`, `onesimple`,
  `allsmart`, `allrandom`, `onerandom`, `randomvssmart`, `showcase`,
  `onesmartvsv20` / `onev20vssmart` / `allv20` (vs the frozen v2.0).
- Sampled per game: `pool` (6 training-pool seats), `onesmartvspool`, `allvariants`,
  `variant:<Name>` (1 variant + 5 SmartBot), `variantvssimple:<Name>`.

Training opponent pool (`sampleOpponent` / `samplePoolLineup`, `DEFAULT_POOL_MIX`):
65% themed variants, 30% SmartBot, 3.5% SimpleBot, 1.5% RandomBot.

The live server picks a lineup from the `BOT_LINEUP` env var.

## Evaluating

From `agot-bg-game-server/`:

```
scripts/eval-bots.sh <lineup> <games> [workers] [outdir]   # e.g. onesmart 300 15
THRESHOLD=0.8 FOCUS=SmartBot scripts/eval-bots.sh onesmart 300 15   # pass/fail on 95% lower bound
scripts/variant-report.py [dir]                             # variant tournament table
scripts/order-report.py "dir/allsmart.*.jsonl"              # order mix by region type, useless orders, CP musters, siege timing
```

Each game is one JSON line in `eval-results/<lineup>.<worker>.jsonl` with the
winner and per-house end state and behaviour (castles, attacks/won,
defenses/held, capital lost, units, ships, power, order mix overall and by
land/sea/port, raids with nothing to raid, starred-CP musters, siege engines
mustered per game phase). Win-rate
intervals are 95% Wilson intervals; games that don't finish count as losses
for the focus bot in threshold mode.

Reproducibility: games can be seeded (`runHeadlessGame({ seed })`,
`SEED_BASE=1000 scripts/eval-bots.sh ...`). The seed covers Math.random (bots,
lodash) and crypto.randomBytes (the engine's deck shuffles and draws), so the
same seed and bots replay the identical game.

Safety nets in the runner: a game stops as stalled after 5 consecutive
rejected actions (reported with the bot that was stuck), and each worker has a
wall-clock limit (`SECONDS_PER_GAME`, default 60s/game).

## Speed and behaviour-preserving changes

Headless entry points import `headlessRuntime.ts` first. It installs the
seedable RNG and redirects `mobx` to a no-op shim (the web client and live
server keep real MobX; `HEADLESS_REAL_MOBX=1` restores it headless).
`scripts/eval-bots.sh` compiles once (`yarn build-headless`) and runs plain
node workers.

| | per game (1 core) | laptop, 15 workers |
|---|---|---|
| before (ts-node, real MobX) | ~1.1 s | ~4 games/s |
| now | ~80 ms (SmartBot/pool), ~55 ms (SimpleBot) | ~36 games/s |

Before merging any engine or bot change that should not change behaviour, run
the determinism check:

```
yarn build-headless
node build/headless/src/server/headless/determinism.js check --in perf/determinism-baseline.json
node build/headless/src/server/headless/bench.js allsmart 60     # speed
```

It replays 120 seeded games (allsmart, pool, allrandom) and compares
fingerprints of the full game log, final board, winner and step count. After
an intended behaviour change, re-record the baseline with `record`.

## Watching a bot game in the web UI

Bots finish a game in seconds, so play it headlessly and review the replay:

```
yarn build-headless && node build/headless/src/server/headless/exportGame.js --lineup showcase --candidates 10
NODE_ENV=development npx ts-node -T src/server/server.ts           # NOT `yarn run-server`: it deletes the saved game
NODE_OPTIONS=--openssl-legacy-provider yarn run run-client          # second terminal; the flag is needed on Node >= 17
```

Open http://localhost:8080/static/#1 and click entries in the game log to
replay the board at that moment. `exportGame.ts` keeps the closest finish of
the candidates (`--pick first` to disable) and writes
`src/server/website-client/local-entire-game.json`; restart the server after
exporting a new game (it caches the loaded game). The `showcase` lineup is
SmartBot plus the five strongest variants; any lineup name works.

## SmartBot v2.1 reference results (vanilla 6-player base game, 2026-11-30)

Measured with `BASE_GAME_SETTINGS` (no vassals, Iron Bank, sea orders or
gifting; 5 starting power). Results from before that fix used Mother of
Dragons defaults by accident and are superseded.

| Matchup | Games | Result | 95% CI |
|---|---|---|---|
| 1 SmartBot vs 5 SimpleBot | 300 | 99.0% wins | 97.1-99.7% |
| 1 SmartBot v2.1 vs 5 v2.0 | 270 | 17.8% wins (chance 16.7%) | 13.7-22.8% |
| 1 SmartBot v2.0 vs 5 v2.1 | 270 | 18.5% wins (chance 16.7%) | 14.3-23.6% |

v2.1 plays the same strength as v2.0 with more sensible naval/order play
(see Versioning). No stalls in ~2,900 games across all lineups.

Variant tournament (each alone vs 5 SmartBot v2.1, 90 games; chance 16.7%):
4.4-20.0%; none significantly above SmartBot (closest: Courtier 20.0%,
13.0-29.4%). All win 76-100% vs 5 SimpleBot.
`scripts/variant-report.py eval-results/v21final` reproduces the table.

House balance in SmartBot-only games (240): Greyjoy 32.9%, Stark 25.8%,
Tyrell 14.6%, Martell 12.5%, Baratheon 12.1%, Lannister 2.1% (Lannisport is
captured in a third of games).

## Gotchas

- `BetterMap` stores values in a MobX observable map: `set()` stores an
  observable *copy* of arrays, so mutate-then-read silently does nothing.
  Always `set()` again after changing a list.
- `getAvailableOrders()` returns `Order` wrappers: match on `order.type`
  (`instanceof MarchOrderType` etc.), not on the wrapper.
- A region may only be given a restricted order when no unrestricted one is
  left; leaving a region empty makes `ready` fail.
