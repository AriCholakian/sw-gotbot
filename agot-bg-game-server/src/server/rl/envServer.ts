// src/server/rl/envServer.ts
//
// Vectorised AGoT environment server: K games in one Node process, driven by
// a Python learner over stdin/stdout.
//
//   node build/headless/src/server/rl/envServer.js --envs 32 --agents 1 --opponents pool --seed 1
//   node build/headless/src/server/rl/envServer.js --envs 32 --selfbench 20000   # random policy, no IPC
//
// Protocol: length-prefixed frames (uint32 LE length + payload).
//   request  : JSON  {"cmd":"spec"} | {"cmd":"reset"} | {"cmd":"step","actions":[K ints]} | {"cmd":"close"}
//   response : JSON header frame, then for reset/step two binary frames:
//              obs   float32 LE [K x obsDim]
//              masks uint8     [K x actDim]
// The step header carries, per env: acting house, decision kind, reward events
// since the last response, and the finished-episode summary when a game ended
// (that env is then auto-reset, so every env always has a pending decision).
import "../headless/headlessRuntime"; // must load first: MobX shim + seeded randomness
import { AgotEnv, EnvConfig, RewardEvent, EpisodeInfo, OrderMode, METRIC_KEYS } from "./AgotEnv";
import { F, G, KIND_NAMES, N_BORDER_TYPES, RF, borderTypes } from "./spaces";

const args = process.argv.slice(2);
const flag = (name: string, dflt: string) => {
    const i = args.indexOf(`--${name}`);
    return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};
const K = parseInt(flag("envs", "16"), 10);
const baseSeed = parseInt(flag("seed", "1"), 10);
const cfg: Partial<EnvConfig> = {
    agentSeats: parseInt(flag("agents", "1"), 10),
    opponents: flag("opponents", "pool"),
    castleShaping: parseFloat(flag("shaping", "0.1")),
    rankReward: parseFloat(flag("rank-reward", "0")),
    midShaping: parseFloat(flag("mid-shaping", "0")),
    agentHouse: flag("agent-house", ""),
    exportDir: flag("export-dir", ""),
    orderMode: flag("order-mode", "fixed") as OrderMode,
};
if (!["fixed", "choose", "intent"].includes(cfg.orderMode!)) throw new Error(`bad --order-mode ${cfg.orderMode}`);
console.warn = () => {};

const envs = Array.from({ length: K }, (_, i) => new AgotEnv({ ...cfg, seed: baseSeed * 100003 + i }));
const episodes: (EpisodeInfo | null)[] = new Array(K).fill(null);

function ensureReady(i: number): void {
    // Keep every env on a pending decision: reset finished games.
    let guard = 0;
    while (envs[i].kind === null) {
        if (envs[i].episodeDone && envs[i].lastEpisode) episodes[i] = envs[i].lastEpisode;
        envs[i].reset();
        if (++guard > 10) throw new Error(`env ${i} produced no decision after 10 resets`);
    }
}

function resetAll(): void {
    envs.forEach((e, i) => { e.reset(); ensureReady(i); });
}

function stepAll(actions: number[]): RewardEvent[][] {
    const events: RewardEvent[][] = [];
    envs.forEach((e, i) => {
        e.step(actions[i]);
        events.push(e.takeEvents());
        ensureReady(i);
        events[i].push(...e.takeEvents());
    });
    return events;
}

// ---------------------------------------------------------------- self-benchmark (no IPC)

function selfbench(decisions: number): void {
    resetAll();
    const L = envs[0].layout;
    const mask = new Uint8Array(L.actDim);
    const obs = new Float32Array(L.obsDim);
    const withObs = !args.includes("--noobs");
    let games = 0, done = 0, truncated = 0, agentWins = 0;
    const t0 = process.hrtime.bigint();
    while (done < decisions) {
        const actions = envs.map((e) => {
            if (withObs) e.writeObs(obs); // include encoding cost, as in real training
            e.writeMask(mask);
            const legal: number[] = [];
            for (let a = 0; a < mask.length; a++) if (mask[a]) legal.push(a);
            return legal[Math.floor(Math.random() * legal.length)];
        });
        stepAll(actions);
        done += K;
        episodes.forEach((ep, i) => {
            if (!ep) return;
            games++;
            if (ep.truncated) truncated++;
            if (ep.winner && ep.agentHouses.includes(ep.winner)) agentWins++;
            episodes[i] = null;
        });
    }
    const s = Number(process.hrtime.bigint() - t0) / 1e9;
    console.log(JSON.stringify({ mode: "selfbench", envs: K, decisions: done, seconds: +s.toFixed(2),
        decisionsPerSec: Math.round(done / s), gamesPerSec: +(games / s).toFixed(2), gamesFinished: games, truncated, agentWins, withObs,
        obsDim: L.obsDim, actDim: L.actDim }));
}

// ---------------------------------------------------------------- stdio protocol

function writeFrame(buf: Buffer): void {
    const len = Buffer.alloc(4);
    len.writeUInt32LE(buf.length, 0);
    process.stdout.write(len);
    process.stdout.write(buf);
}

function sendState(header: object): void {
    const L = envs[0].layout;
    const obs = new Float32Array(K * L.obsDim);
    const masks = new Uint8Array(K * L.actDim);
    envs.forEach((e, i) => {
        e.writeObs(obs.subarray(i * L.obsDim, (i + 1) * L.obsDim));
        e.writeMask(masks.subarray(i * L.actDim, (i + 1) * L.actDim));
    });
    writeFrame(Buffer.from(JSON.stringify({
        ...header,
        houses: envs.map((e) => e.actingHouse),
        kinds: envs.map((e) => e.kind),
        agentHouses: envs.map((e) => e.agentHouseList), // seat order: seat 0 first
        episodes,
        prevEncodeMs: timing.encodeMs,
    })));
    writeFrame(Buffer.from(obs.buffer, obs.byteOffset, obs.byteLength));
    writeFrame(Buffer.from(masks.buffer, masks.byteOffset, masks.byteLength));
    episodes.fill(null);
}

let lastSend: bigint | null = null;
const timing = { encodeMs: 0 };

function serve(): void {
    let pending = Buffer.alloc(0);
    process.stdin.on("data", (chunk: Buffer) => {
        pending = Buffer.concat([pending, chunk]);
        while (pending.length >= 4) {
            const len = pending.readUInt32LE(0);
            if (pending.length < 4 + len) break;
            const msg = JSON.parse(pending.subarray(4, 4 + len).toString("utf8"));
            pending = pending.subarray(4 + len);
            if (msg.cmd === "spec") {
                if (!envs[0].layout) envs[0].reset();
                const L = envs[0].layout;
                writeFrame(Buffer.from(JSON.stringify({
                    envs: K, obsDim: L.obsDim, actDim: L.actDim, R: L.R, regionIds: L.regionIds, offsets: L.off, kinds: KIND_NAMES,
                    F, G, contextFeature: RF.CONTEXT, borders: borderTypes(envs[0].game.world, L), nBorderTypes: N_BORDER_TYPES,
                    orderMode: cfg.orderMode, metricKeys: METRIC_KEYS,
                })));
            } else if (msg.cmd === "reset") {
                resetAll();
                sendState({ events: envs.map(() => []) });
            } else if (msg.cmd === "step") {
                const t0 = process.hrtime.bigint();
                const events = stepAll(msg.actions);
                const t1 = process.hrtime.bigint();
                sendState({ events, timing: { stepMs: Number(t1 - t0) / 1e6, sinceLastMs: lastSend ? Number(t0 - lastSend) / 1e6 : 0 } });
                lastSend = process.hrtime.bigint();
                timing.encodeMs = Number(lastSend - t1) / 1e6;
            } else if (msg.cmd === "config") {
                // Runtime settings (the trainer anneals midgame shaping).
                if (typeof msg.midShaping === "number") envs.forEach((e) => e.setMidShaping(msg.midShaping));
                writeFrame(Buffer.from(JSON.stringify({ ok: true, midShaping: envs[0].cfg.midShaping })));
            } else if (msg.cmd === "close") {
                process.exit(0);
            }
        }
    });
}

const bench = flag("selfbench", "");
if (bench) selfbench(parseInt(bench, 10));
else serve();
