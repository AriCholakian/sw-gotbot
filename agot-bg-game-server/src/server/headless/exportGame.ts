// src/server/headless/exportGame.ts
//
// Play bot games headlessly and export one so it can be reviewed in the web UI
// (replay: click any game-log entry to see the board at that moment).
//
//   npx ts-node -T src/server/headless/exportGame.ts --lineup showcase --candidates 8
//   then start the local server WITHOUT `yarn run-server` (it deletes the file):
//     npx ts-node -T src/server/server.ts      # and `yarn run-client` in another terminal
//   open http://localhost:8080/static/#1
//
// Options:
//   --lineup <name>     any lineup from botLineups.ts (default: showcase)
//   --candidates <n>    games to play; the most interesting one is exported (default: 8)
//   --pick close|first  "close": smallest castle gap between 1st and 2nd, full-length
//                       games preferred (default); "first": the first finished game
//   --out <path>        default: src/server/website-client/local-entire-game.json
import "./headlessRuntime"; // must load first: MobX shim + seeded randomness
import * as fs from "fs";
import * as path from "path";
import { runHeadlessGame, HeadlessGameResult } from "./runHeadlessGame";
import { lineupSampler } from "../../utils/botLineups";

const args = process.argv.slice(2);
const flag = (name: string, dflt: string) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};
const lineup = flag("lineup", "showcase");
const candidates = parseInt(flag("candidates", "8"), 10);
const pick = flag("pick", "close");
// Resolve against the source tree even when running from build/headless/.
const srcHeadlessDir = __dirname.replace(/build[\\/]headless[\\/]/, "");
const out = flag("out", path.resolve(srcHeadlessDir, "../website-client/local-entire-game.json"));

console.warn = () => {};
const sample = lineupSampler(lineup);

const interest = (r: HeadlessGameResult): number => {
  const vps = r.houses.map((h) => h.victoryPoints).sort((a, b) => b - a);
  const gap = vps[0] - (vps[1] ?? 0);
  return -gap * 10 + r.turn; // close finishes first, then longer games
};

let best: HeadlessGameResult | null = null;
for (let i = 0; i < candidates; i++) {
  const r = runHeadlessGame({ bots: sample() });
  if (!r.finished) continue;
  const winner = r.houses.find((h) => h.houseId === r.winnerHouseId)!;
  console.log(`game ${i + 1}: ${winner.bot} (${r.winnerHouseId}) won on turn ${r.turn}, castles ` +
    r.houses.map((h) => `${h.houseId}:${h.victoryPoints}`).join(" "));
  if (!best || (pick === "close" && interest(r) > interest(best))) best = r;
  if (pick === "first") break;
}
if (!best) {
  console.log("no finished game to export");
  process.exit(1);
}

// Same serialization the server uses when it saves a game.
const serialized: any = best.entireGame.serializeToClient(null);
// The local server only serves game "1".
serialized.id = "1";
// Show which bot played each house.
const botOf = new Map(best.houses.map((h) => [`bot-${h.houseId}`, `${h.bot} (${h.houseId})`]));
for (const u of serialized.users ?? []) {
  const label = botOf.get(u.id);
  if (label) {
    u.name = label;
    if (u.facelessName !== undefined) u.facelessName = label;
  }
}

fs.writeFileSync(out, JSON.stringify(serialized));
const w = best.houses.find((h) => h.houseId === best!.winnerHouseId)!;
console.log(`\nexported: ${w.bot} as ${w.houseId} won on turn ${best.turn} -> ${out}`);
console.log("seats: " + best.houses.map((h) => `${h.houseId}=${h.bot}`).join(", "));
