// src/server/headless/determinism.ts
//
// Regression test for engine/bot changes that must not change behaviour (e.g.
// performance work): play seeded games and fingerprint them.
//
//   record: node .../determinism.js record --out base.json [--seeds 40] [--lineups allsmart,pool,allrandom]
//   check:  node .../determinism.js check --in base.json
//
// A fingerprint covers every game-log entry (minus timestamps), the final
// board, the winner and the number of bot actions. Same seed + same code =
// same fingerprint; "check" reports any game whose fingerprint changed.
import "./headlessRuntime"; // must load first: MobX shim + seeded randomness
import * as crypto from "crypto";
import * as fs from "fs";
import { assertSeedingWorks, withSeed } from "./seededRandom";
import { runHeadlessGame } from "./runHeadlessGame";
import { usingRealMobx } from "./headlessRuntime";
import { lineupSampler } from "../../utils/botLineups";

interface Fingerprint { lineup: string; seed: number; hash: string; winner: string | null; turn: number; steps: number; ms: number }

const args = process.argv.slice(2);
const cmd = args[0];
const flag = (name: string, dflt: string) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};

function play(lineup: string, seed: number): Fingerprint {
  const t0 = Date.now();
  // Lineup sampling is seeded too, so sampled lineups (pool) are reproducible.
  const bots = withSeed(seed * 7919 + 1, () => lineupSampler(lineup)());
  const r = runHeadlessGame({ bots, seed });
  const ms = Date.now() - t0;
  const ingame = r.entireGame.ingameGameState!;
  const payload = JSON.stringify({
    logs: ingame.gameLogManager.logs.map((l) => l.data),
    world: ingame.world.getSnapshot(),
    winner: r.winnerHouseId,
    steps: r.steps,
  });
  const hash = crypto.createHash("sha1").update(payload).digest("hex");
  return { lineup, seed, hash, winner: r.winnerHouseId, turn: r.turn, steps: r.steps, ms };
}

function playAll(lineups: string[], seeds: number): Fingerprint[] {
  const out: Fingerprint[] = [];
  for (const lineup of lineups) for (let seed = 0; seed < seeds; seed++) out.push(play(lineup, seed));
  return out;
}

console.warn = () => {};
assertSeedingWorks();
console.log(`MobX: ${usingRealMobx ? "real" : "headless shim"}`);

if (cmd === "record") {
  const lineups = flag("lineups", "allsmart,pool,allrandom").split(",");
  const prints = playAll(lineups, parseInt(flag("seeds", "40"), 10));
  fs.writeFileSync(flag("out", "determinism-baseline.json"), JSON.stringify(prints, null, 1));
  const ms = prints.reduce((a, p) => a + p.ms, 0);
  console.log(`recorded ${prints.length} games, ${(ms / prints.length / 1000).toFixed(2)} s/game`);
} else if (cmd === "check") {
  const base: Fingerprint[] = JSON.parse(fs.readFileSync(flag("in", "determinism-baseline.json"), "utf8"));
  const lineups = [...new Set(base.map((b) => b.lineup))];
  const seeds = Math.max(...base.map((b) => b.seed)) + 1;
  const now = playAll(lineups, seeds);
  const byKey = new Map(now.map((p) => [`${p.lineup}:${p.seed}`, p]));
  const diffs = base.filter((b) => byKey.get(`${b.lineup}:${b.seed}`)?.hash !== b.hash);
  const msBase = base.reduce((a, p) => a + p.ms, 0), msNow = now.reduce((a, p) => a + p.ms, 0);
  console.log(`checked ${base.length} games: ${diffs.length} differ | ` +
    `${(msBase / base.length / 1000).toFixed(2)} -> ${(msNow / now.length / 1000).toFixed(2)} s/game (${(msBase / msNow).toFixed(2)}x)`);
  for (const d of diffs.slice(0, 10)) {
    const n = byKey.get(`${d.lineup}:${d.seed}`)!;
    console.log(`  ${d.lineup} seed ${d.seed}: winner ${d.winner}->${n.winner}, turn ${d.turn}->${n.turn}, steps ${d.steps}->${n.steps}`);
  }
  process.exitCode = diffs.length ? 1 : 0;
} else {
  console.error("usage: determinism record --out f [--seeds n] [--lineups a,b] | check --in f");
  process.exitCode = 2;
}
