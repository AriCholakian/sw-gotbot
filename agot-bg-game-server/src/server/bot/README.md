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

Safety nets in the runner: a game stops as stalled after 5 consecutive
rejected actions (reported with the bot that was stuck), and each worker has a
wall-clock limit (`SECONDS_PER_GAME`, default 60s/game).

## Watching a bot game in the web UI

Bots finish a game in seconds, so play it headlessly and review the replay:

```
npx ts-node -T src/server/headless/exportGame.ts --lineup showcase --candidates 10
NODE_ENV=development npx ts-node -T src/server/server.ts           # NOT `yarn run-server`: it deletes the saved game
NODE_OPTIONS=--openssl-legacy-provider yarn run run-client          # second terminal; the flag is needed on Node >= 17
```

Open http://localhost:8080/static/#1 and click entries in the game log to
replay the board at that moment. `exportGame.ts` keeps the closest finish of
the candidates (`--pick first` to disable) and writes
`src/server/website-client/local-entire-game.json`; restart the server after
exporting a new game (it caches the loaded game). The `showcase` lineup is
SmartBot plus the five strongest variants; any lineup name works.

## SmartBot v2.0 reference results (vanilla 6-player base game, 2026-11-30)

Measured with `BASE_GAME_SETTINGS` (no vassals, Iron Bank, sea orders or
gifting; 5 starting power). Results from before that fix used Mother of
Dragons defaults by accident and are superseded.

| Matchup | Games | SmartBot | 95% CI |
|---|---|---|---|
| 1 SmartBot vs 5 SimpleBot | 300 | 98.0% wins | 95.7–99.1% |
| 1 SmartBot vs 5 SmartBotV1 (finished games only) | 95 of 150 | 84.2% wins | 75.6–90.2% |
| 1 RandomBot vs 5 SmartBot | 60 | RandomBot 0% | 0–6.0% |

SmartBotV1 stalls 37% of base games (its own order/march bugs), so the V1
comparison only uses finished games.

Variant tournament (each alone vs 5 SmartBot, 90 games; chance 16.7%): most
variants land at 5.6–17.8% and all win 82–100% vs 5 SimpleBot. Exception:
**Courtier** (heavy bidding) beats v2.0: 23.1% over 360 games (95% CI
19.0–27.7%). `scripts/variant-report.py eval-results/base` reproduces the table.

House balance in SmartBot-only games (240): Stark 27.1%, Greyjoy 26.2%,
Baratheon 21.7%, Martell 13.8%, Tyrell 7.1%, Lannister 4.2% (Lannisport is
captured in 35% of games).

## Gotchas

- `BetterMap` stores values in a MobX observable map: `set()` stores an
  observable *copy* of arrays, so mutate-then-read silently does nothing.
  Always `set()` again after changing a list.
- `getAvailableOrders()` returns `Order` wrappers: match on `order.type`
  (`instanceof MarchOrderType` etc.), not on the wrapper.
- A region may only be given a restricted order when no unrestricted one is
  left; leaving a region empty makes `ready` fail.
