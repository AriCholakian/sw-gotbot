// src/server/rl/seatBaseline.ts
//
// Reference numbers for RL evaluation: put ONE test bot in a random seat
// against 5 opponents drawn the same way the env draws them (lineupSampler),
// and report the same metrics train.py/evaluate.py log for the agent seat:
// win rate, final castles, rank (1 + houses with strictly more castles).
//
//   node build/headless/src/server/rl/seatBaseline.js --bot SmartBot --opponents pool --games 600
import "../headless/headlessRuntime"; // must load first: MobX shim + seeded randomness
import { runHeadlessGame } from "../headless/runHeadlessGame";
import { lineupSampler } from "../../utils/botLineups";
import SimpleBot from "../bot/SimpleBot";
import SmartBot from "../bot/SmartBot";
import RandomBot from "../bot/RandomBot";
import { BotClass } from "../bot/seatBots";

const TEST_BOTS: Record<string, BotClass> = { SmartBot, SimpleBot, RandomBot } as unknown as Record<string, BotClass>;

function flag(name: string, def: string): string {
    const i = process.argv.indexOf(`--${name}`);
    return i >= 0 ? process.argv[i + 1] : def;
}

// A subclass so the test seat is identifiable even when opponents include the same class.
function marked(cls: BotClass): BotClass {
    const C = class extends (cls as any) {} as unknown as BotClass;
    Object.defineProperty(C, "name", { value: "TestSeat" });
    return C;
}

const botName = flag("bot", "SmartBot");
const opponents = flag("opponents", "pool");
const games = parseInt(flag("games", "600"), 10);
const seedBase = parseInt(flag("seed", "500000"), 10);
const sample = lineupSampler(opponents);
const Test = marked(TEST_BOTS[botName]);

let wins = 0, castles = 0, rank = 0, n = 0, stalled = 0;
const perHouse: Record<string, [number, number, number]> = {};
for (let g = 0; g < games; g++) {
    const bots = [Test, ...sample().slice(0, 5)];
    const r = runHeadlessGame({ bots, seed: seedBase + g });
    if (!r.finished) { stalled++; continue; }
    const me = r.houses.find((h) => h.bot === "TestSeat");
    if (!me) throw new Error("test seat not found");
    const rk = 1 + r.houses.filter((h) => h !== me && h.victoryPoints > me.victoryPoints).length;
    const won = r.winnerHouseId === me.houseId ? 1 : 0;
    wins += won; castles += me.victoryPoints; rank += rk; n++;
    const ph = (perHouse[me.houseId] ??= [0, 0, 0]);
    ph[0] += won; ph[1] += 1; ph[2] += me.victoryPoints;
}
console.log(JSON.stringify({
    bot: botName, opponents, games: n, stalled, wins, winRate: +(wins / n).toFixed(4),
    castles: +(castles / n).toFixed(3), rank: +(rank / n).toFixed(3),
    perHouse: Object.fromEntries(Object.entries(perHouse).map(([h, [w, k, c]]) => [h, { win: `${w}/${k}`, castles: +(c / k).toFixed(2) }])),
}));
