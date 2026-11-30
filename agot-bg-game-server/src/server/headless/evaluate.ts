// src/server/headless/evaluate.ts
//
// Batch evaluation of bot lineups.
//
//   Play games, append one JSON line per game:
//     npx ts-node -T src/server/headless/evaluate.ts play --lineup onesmart --games 100 --out results.jsonl
//
//   Summarize one or more result files:
//     npx ts-node -T src/server/headless/evaluate.ts summarize results*.jsonl [--focus SmartBot --threshold 0.8]
//
// Seats are shuffled per game (seatBots), so each bot class gets a random house.
import "./headlessRuntime"; // must load first: MobX shim + seeded randomness
import * as fs from "fs";
import { withSeed } from "./seededRandom";
import { runHeadlessGame } from "./runHeadlessGame";
import { lineupSampler } from "../../utils/botLineups";

interface GameRow {
  lineup: string;
  finished: boolean;
  winnerHouseId: string | null;
  winnerBot: string | null;
  turn: number;
  steps: number;
  endState: string;
  ms: number;
  houses: { houseId: string; bot: string; victoryPoints: number; supply: number; powerTokens: number }[];
}

function parseArgs(argv: string[]): { cmd: string; flags: Record<string, string>; rest: string[] } {
  const [cmd, ...tail] = argv;
  const flags: Record<string, string> = {};
  const rest: string[] = [];
  for (let i = 0; i < tail.length; i++) {
    if (tail[i].startsWith("--")) flags[tail[i].slice(2)] = tail[++i];
    else rest.push(tail[i]);
  }
  return { cmd, flags, rest };
}

/** Wilson score interval for a binomial proportion (z = 1.96 -> 95%). */
export function wilson(successes: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 1];
  const p = successes / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

function play(flags: Record<string, string>): void {
  const lineupName = flags.lineup ?? "allsimple";
  const games = parseInt(flags.games ?? "20", 10);
  const out = flags.out;
  const sample = lineupSampler(lineupName);
  const seedBase = flags["seed-base"] !== undefined ? parseInt(flags["seed-base"], 10) : undefined;

  // The engine and bots are chatty on stalls; keep stdout for progress only.
  const warn = console.warn;
  const warnings = new Map<string, number>();
  console.warn = (...args: any[]) => {
    const key = String(args[0]).slice(0, 160);
    warnings.set(key, (warnings.get(key) ?? 0) + 1);
  };

  for (let i = 0; i < games; i++) {
    const t0 = Date.now();
    let row: GameRow;
    try {
      const seed = seedBase !== undefined ? seedBase + i : undefined;
      const bots = withSeed(seed === undefined ? undefined : seed * 7919 + 1, () => sample());
      const r = runHeadlessGame({ bots, seed });
      row = {
        lineup: lineupName,
        finished: r.finished,
        winnerHouseId: r.winnerHouseId,
        winnerBot: r.winnerBot,
        turn: r.turn,
        steps: r.steps,
        endState: r.stallReason ? `${r.endState} (${r.stallReason})` : r.endState,
        ms: Date.now() - t0,
        houses: r.houses,
      };
    } catch (e: any) {
      row = {
        lineup: lineupName, finished: false, winnerHouseId: null, winnerBot: null,
        turn: -1, steps: -1, endState: `exception: ${String(e?.message ?? e).slice(0, 200)}`,
        ms: Date.now() - t0, houses: [],
      };
    }
    const line = JSON.stringify(row);
    if (out) fs.appendFileSync(out, line + "\n");
    else console.log(line);
  }

  console.warn = warn;
  if (warnings.size > 0) {
    console.error(`warnings (${lineupName}):`);
    [...warnings.entries()].sort((a, b) => b[1] - a[1]).slice(0, 15)
      .forEach(([k, v]) => console.error(`  ${v}x ${k}`));
  }
}

function _sortedEntries(m: Map<string, number>): [string, number][] {
  return [...m.entries()].sort((a, b) => a[0].localeCompare(b[0]));
}

function summarize(files: string[], flags: Record<string, string>): void {
  const rows: GameRow[] = files.flatMap((f) =>
    fs.readFileSync(f, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
  );
  const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

  const byLineup = new Map<string, GameRow[]>();
  rows.forEach((r) => byLineup.set(r.lineup, [...(byLineup.get(r.lineup) ?? []), r]));

  for (const [lineup, lrows] of byLineup) {
    const done = lrows.filter((r) => r.finished);
    const stalled = lrows.filter((r) => !r.finished);
    console.log(`\n=== lineup ${lineup}: ${lrows.length} games, ${done.length} finished, ${stalled.length} not finished`);
    if (stalled.length > 0) {
      const reasons = new Map<string, number>();
      stalled.forEach((r) => reasons.set(r.endState, (reasons.get(r.endState) ?? 0) + 1));
      reasons.forEach((v, k) => console.log(`    stalled in ${k}: ${v}`));
    }
    if (done.length === 0) continue;

    const turns = done.map((r) => r.turn);
    const earlyWins = done.filter((r) => r.turn < 10).length;
    console.log(`  avg turn at end ${(turns.reduce((a, b) => a + b, 0) / turns.length).toFixed(2)}, ` +
      `ended before turn 10: ${earlyWins}, avg ${(done.reduce((a, r) => a + r.ms, 0) / done.length).toFixed(0)} ms/game`);

    // Win rate per bot class, normalized by how many seats that class holds.
    // Seats per class (averaged over games, since sampled lineups vary per game).
    const seatsPerClass = new Map<string, number>();
    done.forEach((r) => r.houses.forEach((h) => seatsPerClass.set(h.bot, (seatsPerClass.get(h.bot) ?? 0) + 1 / done.length)));
    console.log("  by bot class (win share | per-seat chance baseline | 95% CI):");
    for (const [cls, seats] of _sortedEntries(seatsPerClass)) {
      const wins = done.filter((r) => r.winnerBot === cls).length;
      const [lo, hi] = wilson(wins, done.length);
      const avgVp = done.flatMap((r) => r.houses.filter((h) => h.bot === cls))
        .reduce((a, h, _, arr) => a + h.victoryPoints / arr.length, 0);
      console.log(`    ${cls.padEnd(16)} ${wins}/${done.length} = ${pct(wins / done.length).padStart(6)} ` +
        `| chance ${pct(seats / 6).padStart(6)} | [${pct(lo)}, ${pct(hi)}] | avg castles ${avgVp.toFixed(2)}`);
    }

    // Behaviour per bot class (per seat, per game): does each bot play its theme?
    const seatRows = done.flatMap((r) => r.houses);
    if (seatRows.length && (seatRows[0] as any).attacks !== undefined) {
      console.log("  behaviour per seat-game: castles | attacks (won%) | defenses (held%) | capital lost | units ships | power | order mix %");
      for (const [cls] of _sortedEntries(seatsPerClass)) {
        const hs: any[] = seatRows.filter((h) => h.bot === cls);
        const m = (f: (h: any) => number) => hs.reduce((a, h) => a + f(h), 0) / hs.length;
        const sum = (f: (h: any) => number) => hs.reduce((a, h) => a + f(h), 0);
        const att = sum((h) => h.attacks), attW = sum((h) => h.attacksWon);
        const def = sum((h) => h.defenses), defH = sum((h) => h.defensesHeld);
        const mix: Record<string, number> = {};
        hs.forEach((h) => Object.entries(h.ordersPlaced ?? {}).forEach(([k, v]) => (mix[k] = (mix[k] ?? 0) + (v as number))));
        const total = Object.values(mix).reduce((a, b) => a + b, 0) || 1;
        const mixStr = ["March", "Support", "Defense", "ConsolidatePower", "Raid"]
          .map((k) => `${k.slice(0, 3)} ${Math.round((100 * (mix[k] ?? 0)) / total)}`).join(" ");
        console.log(`    ${cls.padEnd(16)} ${m((h) => h.victoryPoints).toFixed(2)} | ${m((h) => h.attacks).toFixed(1)} (${pct(attW / (att || 1))}) | ` +
          `${m((h) => h.defenses).toFixed(1)} (${pct(defH / (def || 1))}) | ${pct(m((h) => (h.capitalLost ? 1 : 0)))} | ` +
          `${m((h) => h.units).toFixed(1)} ${m((h) => h.ships).toFixed(1)} | ${m((h) => h.powerTokens).toFixed(1)} | ${mixStr}`);
      }
    }

    // Per house: how often each house wins, and how the focus class does in that seat.
    const focus = flags.focus ?? "SmartBot";
    console.log(`  by house (overall wins | ${focus} seated there: wins/games):`);
    const houseIds = [...new Set(done.flatMap((r) => r.houses.map((h) => h.houseId)))].sort();
    for (const id of houseIds) {
      const wins = done.filter((r) => r.winnerHouseId === id).length;
      const focusGames = done.filter((r) => r.houses.some((h) => h.houseId === id && h.bot === focus));
      const focusWins = focusGames.filter((r) => r.winnerHouseId === id).length;
      console.log(`    ${id.padEnd(10)} ${String(wins).padStart(4)} (${pct(wins / done.length).padStart(6)}) | ` +
        (focusGames.length ? `${focusWins}/${focusGames.length}` : "-"));
    }

    if (flags.threshold) {
      const threshold = parseFloat(flags.threshold);
      const wins = done.filter((r) => r.winnerBot === focus).length;
      // Unfinished games count as losses for the focus bot: a bot that stalls the
      // engine hasn't "beaten" anyone.
      const [lo] = wilson(wins, lrows.length);
      const verdict = lo >= threshold ? "PASS" : "FAIL";
      console.log(`  ${verdict}: ${focus} win rate ${pct(wins / lrows.length)} over ${lrows.length} games, ` +
        `95% lower bound ${pct(lo)} vs threshold ${pct(threshold)}`);
    }
  }
}

const { cmd, flags, rest } = parseArgs(process.argv.slice(2));
if (cmd === "play") play(flags);
else if (cmd === "summarize") summarize(rest, flags);
else {
  console.error("usage: evaluate.ts play --lineup <name> --games <n> [--out file] | summarize <files...> [--focus Cls --threshold 0.8]");
  process.exit(1);
}
