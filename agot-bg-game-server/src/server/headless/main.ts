import "./headlessRuntime"; // must load first: MobX shim + seeded randomness
import { runHeadlessGame } from "./runHeadlessGame";
import { getBotLineup } from "../../utils/botLineups";

// Quick smoke test: `BOT_LINEUP=onesmart npx ts-node -T src/server/headless/main.ts`
// For win-rate measurements use evaluate.ts.
const N = 10;
const bots = getBotLineup(process.env.BOT_LINEUP);
let completed = 0;
console.time(`${N} games`);
for (let i = 0; i < N; i++) {
  const r = runHeadlessGame({ bots });
  if (r.finished) completed++;
  else console.warn(`Game ${i} did not finish - turn ${r.turn}, state: ${r.endState}`);
}
console.timeEnd(`${N} games`);
console.log(`${completed}/${N} completed`);
