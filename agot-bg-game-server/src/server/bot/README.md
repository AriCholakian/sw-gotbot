# Bots

Headless bots for the AGoT game server, used for self-play, evaluation, and as
opponents / baselines for RL-trained bots.

| Bot | File | What it is |
|---|---|---|
| `SmartBot` (v2.0, **frozen**) | `SmartBot.ts` | Rule-based heuristic baseline. Engine = `SmartBotBase`, weights = `SMARTBOT_V2_WEIGHTS`. |
| Themed variants | `smartBotVariants.ts` | Same engine, different weights + small temperature (Warlord, Castellan, Turtle, Admiral, Banker, Courtier, Raider, Kingslayer, Landgrabber, Besieger, Gambler). |
| `SimpleBot` | `SimpleBot.ts` | Always the first legal option. A floor, not a real opponent. |
| `RandomBot` | `RandomBot.ts` | Uniformly random legal action at every decision. Training noise. |
| `SmartBotV1` | `SmartBotV1.ts` | The original greedy SmartBot, kept for comparison (it can stall ~5% of games). |

All bots act only on information a human player would have (no peeking at
hidden placed orders or chosen house cards), and send only actions the
engine's validators accept, so none of the current bots stall games.

## Freezing policy

`SmartBot.ts` is frozen at v2.0. Results reported against "SmartBot" assume
its exact behaviour, and the variants share its engine. To change behaviour,
copy it to a new version (`SmartBotV3.ts`) instead of editing it in place.

## Lineups

`src/utils/botLineups.ts`. Seats are shuffled per game, so every class gets
random houses.

- Fixed: `allsimple`, `onesmart` (1 SmartBot + 5 Simple), `halfsmart`, `onesimple`,
  `allsmart`, `allrandom`, `onerandom`, `randomvssmart`, `onesmartv1`, `onesmartvsv1`.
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
scripts/variant-report.py                                   # variant tournament table
```

Each game is one JSON line in `eval-results/<lineup>.<worker>.jsonl` with the
winner and per-house end state and behaviour (castles, attacks/won,
defenses/held, capital lost, units, ships, power, order mix). Win-rate
intervals are 95% Wilson intervals; games that don't finish count as losses
for the focus bot in threshold mode.

Safety nets in the runner: a game stops as stalled after 5 consecutive
rejected actions (reported with the bot that was stuck), and each worker has a
wall-clock limit (`SECONDS_PER_GAME`, default 60s/game).

## SmartBot v2.0 reference results (2026-11-30)

| Matchup | Games | SmartBot | 95% CI |
|---|---|---|---|
| 1 SmartBot vs 5 SimpleBot | 300 | 98.7% wins | 96.6–99.5% |
| 1 SmartBot vs 5 SmartBotV1 | 150 | 80.7% (6 stalls by V1 counted as losses) | lower bound 73.6% |
| SmartBot seats vs training pool | 240 | 55.4% of wins from 42% of seats | 49.1–61.6% |

Variant tournament (each alone vs 5 SmartBot, 90 games; chance 16.7%): all
variants 5.6–20% (none significantly above SmartBot defaults; Admiral's 20%
regressed to 15.2% over 270 games), and 73–100% vs 5 SimpleBot.
`scripts/variant-report.py` reproduces the table.

## Gotchas

- `BetterMap` stores values in a MobX observable map: `set()` stores an
  observable *copy* of arrays, so mutate-then-read silently does nothing.
  Always `set()` again after changing a list.
- `getAvailableOrders()` returns `Order` wrappers: match on `order.type`
  (`instanceof MarchOrderType` etc.), not on the wrapper.
- A region may only be given a restricted order when no unrestricted one is
  left; leaving a region empty makes `ready` fail.
