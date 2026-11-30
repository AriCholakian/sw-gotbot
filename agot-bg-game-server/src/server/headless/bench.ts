// src/server/headless/bench.ts
//
// Engine/bot speed benchmark on fixed seeds (single process).
//   node build/headless/src/server/headless/bench.js [lineup=allsmart] [games=30]
// Profile with: node --cpu-prof --cpu-prof-dir=prof build/.../bench.js allsmart 30
import "./headlessRuntime"; // must load first: MobX shim + seeded randomness
import { runHeadlessGame } from "./runHeadlessGame";
import { withSeed } from "./seededRandom";
import { lineupSampler } from "../../utils/botLineups";

console.warn = () => {};
const lineup = process.argv[2] ?? "allsmart";
const games = parseInt(process.argv[3] ?? "30", 10);
const sample = lineupSampler(lineup);
const play = (seed: number) => runHeadlessGame({ bots: withSeed(seed * 7919 + 1, () => sample()), seed });
play(10_000); // warm-up (JIT), not measured
let steps = 0;
const t0 = process.hrtime.bigint();
for (let i = 0; i < games; i++) steps += play(i).steps;
const ms = Number(process.hrtime.bigint() - t0) / 1e6;
console.log(`${lineup}: ${(ms / games).toFixed(1)} ms/game, ${(steps / games).toFixed(0)} bot actions/game, ` +
  `${(ms / steps).toFixed(3)} ms/action, ${(1000 * games / ms).toFixed(1)} games/s per core`);
