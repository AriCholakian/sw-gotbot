// src/server/rl/AgotEnv.ts
//
// One AGoT game as an RL environment. Some seats are "agent" seats controlled
// through reset()/step(); the rest are heuristic bots from a lineup.
//
// The env runs the game until an agent seat has a network-controlled decision
// (orders, march, house card, support, bid), then exposes it as a sequence of
// atomic steps (see spaces.ts). Other prompts for agent seats are answered by
// an assistant SmartBot for now (hybrid control, to be phased out).
//
// Rewards are reported as events {house, reward, done}: shaping accrued since
// that house's last decision, plus the terminal reward. Reward terms:
//   castle    castleShaping per castle gained/lost
//   potential midShaping x change in a midgame potential (army vs rivals, supply,
//             Iron Throne/Fiefdoms position, King's Court stars, castle threat).
//             The potential is set to 0 at game end, so over a whole game these
//             terms add up to a constant: they move credit earlier, they never
//             change which strategy is best.
//   battle    midShaping x BATTLE_REWARD per combat won (+) or lost (-)
//   terminal  winReward if the house won, plus rankReward x (3.5 - rank) / 2.5
//             (+rankReward for 1st place ... -rankReward for 6th; rank = 1 + houses
//             with strictly more castles)
// The env never sends an action the engine would reject: masks come from the
// engine's own validators, and finished moves are re-validated.
import _ from "lodash";
import * as fs from "fs";
import * as path from "path";
import { v4 } from "uuid";
import EntireGame from "../../common/EntireGame";
import BetterMap from "../../utils/BetterMap";
import User from "../User";
import BotManager from "../bot/BotManager";
import BotController from "../bot/BotController";
import { createBotUser } from "../bot/BotUser";
import { seatBots, BotClass } from "../bot/seatBots";
import SmartBot from "../bot/SmartBot";
import { lineupSampler } from "../../utils/botLineups";
import { BASE_GAME_SETTINGS } from "../headless/runHeadlessGame";
import { mulberry32, withRng } from "../headless/seededRandom";
import GameEndedGameState from "../../common/ingame-game-state/game-ended-game-state/GameEndedGameState";
import IngameGameState from "../../common/ingame-game-state/IngameGameState";
import ActionGameState from "../../common/ingame-game-state/action-game-state/ActionGameState";
import PlanningGameState from "../../common/ingame-game-state/planning-game-state/PlanningGameState";
import WesterosGameState from "../../common/ingame-game-state/westeros-game-state/WesterosGameState";
import PlaceOrdersGameState from "../../common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import ResolveSingleMarchOrderGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/resolve-single-march-order-game-state/ResolveSingleMarchOrderGameState";
import CombatGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/CombatGameState";
import ChooseHouseCardGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import DeclareSupportGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/declare-support-game-state/DeclareSupportGameState";
import BiddingGameState from "../../common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ClashOfKingsGameState from "../../common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/ClashOfKingsGameState";
import Region from "../../common/ingame-game-state/game-data-structure/Region";
import Unit from "../../common/ingame-game-state/game-data-structure/Unit";
import House from "../../common/ingame-game-state/game-data-structure/House";
import Order from "../../common/ingame-game-state/game-data-structure/Order";
import orders from "../../common/ingame-game-state/game-data-structure/orders";
import { land, sea, port } from "../../common/ingame-game-state/game-data-structure/regionTypes";
import { footman, knight, siegeEngine, ship } from "../../common/ingame-game-state/game-data-structure/unitTypes";
import { HouseCardState } from "../../common/ingame-game-state/game-data-structure/house-card/HouseCard";
import MarchOrderType from "../../common/ingame-game-state/game-data-structure/order-types/MarchOrderType";
import SupportOrderType from "../../common/ingame-game-state/game-data-structure/order-types/SupportOrderType";
import DefenseOrderType from "../../common/ingame-game-state/game-data-structure/order-types/DefenseOrderType";
import ConsolidatePowerOrderType from "../../common/ingame-game-state/game-data-structure/order-types/ConsolidatePowerOrderType";
import RaidOrderType from "../../common/ingame-game-state/game-data-structure/order-types/RaidOrderType";
import { F, G, GF, HOUSE_IDS, Kind, Layout, MAX_BID, MAX_CARDS, N_ORDERS, N_SLOTS, RF, SLOT, SLOT_SIZE, makeLayout } from "./spaces";

/** How the network places orders: "fixed" = regions in alphabetical order; "choose" = it picks the
 *  next region each time; "intent" = it first picks a target region (or none), then as "choose". */
export type OrderMode = "fixed" | "choose" | "intent";

export interface EnvConfig {
    agentSeats: number;        // how many of the 6 seats the agent controls
    opponents: string;         // lineup name; its first (6 - agentSeats) bots fill the other seats
    castleShaping: number;     // reward per castle gained/lost (0 = pure win/loss)
    winReward: number;
    rankReward: number;        // terminal reward by final castle rank (see header)
    midShaping: number;        // scale of the midgame potential and battle terms (0 = off)
    seed: number;
    maxStepsPerGame: number;   // safety cap on engine actions per game
    agentHouse: string;        // "" = random house for the (first) agent seat, "rotate" = cycle through all six, or a house id
    exportDir: string;         // if set, every finished game is saved there for the web UI (see exportGame)
    orderMode: OrderMode;
}

export const DEFAULT_ENV_CONFIG: EnvConfig = {
    agentSeats: 1, opponents: "pool", castleShaping: 0.1, winReward: 1, rankReward: 0, midShaping: 0, seed: 1, maxStepsPerGame: 20000, agentHouse: "", exportDir: "", orderMode: "fixed",
};

/** Weights inside the midgame potential (each feature is roughly 0..1; a castle is worth castleShaping = 0.1). */
export const POTENTIAL_WEIGHTS = { army: 0.2, supply: 0.05, tracks: 0.1, stars: 0.05, threatPerCastle: 0.03 };
const BATTLE_REWARD = 0.02;

export type RewardParts = { castle: number; potential: number; battle: number; terminal: number };

export interface RewardEvent { house: string; reward: number; done: boolean }
export interface EpisodeInfo {
    winner: string | null; turn: number; agentHouses: string[]; truncated: boolean; decisions: number;
    castles: Record<string, number>;
    rewardParts: RewardParts; // summed over the game, averaged over agent seats
    metrics: Record<string, number>; // play-quality counters (see METRIC_KEYS), summed over the game, averaged over agent seats
    metricsByHouse: Record<string, Record<string, number>>; // the same per agent seat (house id)
}

/**
 * Play-quality counters per agent seat:
 *   planning        planning phases where the network placed orders
 *   wastedStars     star orders it could have used by upgrading a placed plain order of the same type, but didn't
 *   supports        its support orders on the board at the start of an action phase
 *   supportsUseful  ... of those, next to a region that was attacked that round or holds its own march order
 *   attacks         its attacks (marches into a fight)
 *   attacksSupported ... of those, with one of its support orders next to the attacked region
 *   marches         march orders it resolved
 *   marchTrims      ... where the combined move was invalid and trailing moves were dropped
 *   battlesWon/Lost combats it fought as attacker or defender
 *   endSupply/endPower/endUnits  supply level, power tokens in hand and units on the board at game end
 */
export const METRIC_KEYS = ["planning", "wastedStars", "supports", "supportsUseful", "attacks", "attacksSupported", "marches", "marchTrims",
    "battlesWon", "battlesLost", "endSupply", "endPower", "endUnits"];

/** Placeholder controller registered for agent seats (the env decides for them). */
class AgentSeat implements BotController {
    act(): boolean {
        return false;
    }
}

// --- decision builders -------------------------------------------------------

interface Builder {
    kind(): Kind;
    /** Fill `mask` (zeroed by the caller) with the legal slots for the current step. */
    mask(mask: Uint8Array): void;
    /** Apply one atomic choice; returns true when the decision is complete (message sent). */
    apply(action: number): boolean;
    contextRegion(): Region | null;
    marchTargets(): Region[];
    unitType(): string | null;
}

export class AgotEnv {
    readonly cfg: EnvConfig;
    layout!: Layout;

    private rng: () => number;
    private entireGame!: EntireGame;
    private manager!: BotManager;
    private assistant = new SmartBot();
    private agentUsers = new Map<string, User>(); // user id -> user
    private agentHouses: string[] = [];
    private builder: Builder | null = null;
    private actingUser: User | null = null;
    private serverMessages = 0;
    private engineSteps = 0;
    private lastCastles = new Map<string, number>();
    private pendingReward = new Map<string, number>();
    private lastPotential = new Map<string, number>();
    private parts = new Map<string, RewardParts>();
    private logIndex = 0;
    private pendingAttack: { attacker: string; defender: string | null } | null = null;
    private events: RewardEvent[] = [];
    private decisions = 0;
    private sampleLineup: () => BotClass[];
    episodeDone = false;
    private gamesStarted = 0;
    lastEpisode: EpisodeInfo | null = null;
    private intents = new Map<string, Region | null>();          // agent house -> intended target (orderMode "intent")
    private metrics = new Map<string, Record<string, number>>(); // agent house -> counters
    private reachCache: { key: string; byHouse: Map<House, Uint8Array> } | null = null;
    private snapTurn = -1;                                        // action phase whose orders are snapshotted
    private snap = new Map<string, { supports: Region[]; marches: Set<Region> }>();
    private fights = new Set<string>();                           // regions attacked in the snapshotted action phase

    constructor(cfg: Partial<EnvConfig> = {}) {
        this.cfg = { ...DEFAULT_ENV_CONFIG, ...cfg };
        this.rng = mulberry32(this.cfg.seed);
        this.sampleLineup = lineupSampler(this.cfg.opponents);
    }

    private run<T>(fn: () => T): T {
        return withRng(this.rng, fn);
    }

    // ------------------------------------------------------------------ API

    /** Start a new game and advance to the first agent decision. */
    reset(): void {
        this.run(() => {
            const eg = new EntireGame(v4(), "owner-proxy", "RL env");
            eg.publicChatRoomId = "unused";
            Object.assign(eg.gameSettings, BASE_GAME_SETTINGS);
            eg.firstStart();
            const owner = createBotUser(eg, "owner-proxy", "Owner");
            this.manager = new BotManager();
            const opponents = this.sampleLineup().slice(0, 6 - this.cfg.agentSeats);
            const seats: BotClass[] = [..._.times(this.cfg.agentSeats, () => AgentSeat as unknown as BotClass), ...opponents];
            const ah = this.cfg.agentHouse;
            const firstHouse = ah === "rotate" ? HOUSE_IDS[(this.gamesStarted + (this.cfg.seed % 6)) % 6] : ah || undefined;
            this.gamesStarted++;
            seatBots(eg, this.manager, seats, firstHouse);
            eg.onSendServerMessage = () => { this.serverMessages++; };
            eg.onClientMessage(owner, { type: "launch-game" });

            this.entireGame = eg;
            this.agentUsers.clear();
            for (const u of eg.users.values) {
                if (this.manager.controllerOf(u.id) instanceof AgentSeat) this.agentUsers.set(u.id, u);
            }
            const ingame = eg.ingameGameState!;
            this.agentHouses = [...this.agentUsers.values()].map((u) => ingame.players.get(u).house.id);
            if (!this.layout) this.layout = makeLayout(ingame.world);
            this.lastCastles = new Map(this.agentHouses.map((h) => [h, ingame.game.getVictoryPoints(ingame.game.houses.get(h))]));
            this.pendingReward = new Map(this.agentHouses.map((h) => [h, 0]));
            this.lastPotential = new Map(this.agentHouses.map((h) => [h, this.potential(ingame.game.houses.get(h))]));
            this.parts = new Map(this.agentHouses.map((h) => [h, { castle: 0, potential: 0, battle: 0, terminal: 0 }]));
            this.logIndex = 0;
            this.pendingAttack = null;
            this.intents.clear();
            this.metrics = new Map(this.agentHouses.map((h) => [h, Object.fromEntries(METRIC_KEYS.map((k) => [k, 0]))]));
            this.reachCache = null;
            this.snapTurn = -1;
            this.snap.clear();
            this.fights.clear();
            this.builder = null;
            this.actingUser = null;
            this.engineSteps = 0;
            this.decisions = 0;
            this.episodeDone = false;
            this.advance();
        });
    }

    /** Apply one atomic action to the pending decision and advance. */
    step(action: number): void {
        this.run(() => {
            if (this.episodeDone || !this.builder) throw new Error("step() without a pending decision");
            this.decisions++;
            // If the rest of the decision is forced, skipForcedSteps completes it and the
            // game must be advanced too (otherwise the env sits with no decision and no
            // finished episode, and the server silently starts a new game).
            if (this.builder.apply(action) || this.skipForcedSteps()) {
                this.builder = null;
                this.advance();
            }
        });
    }

    /** Reward events since the last call (cleared on read). */
    takeEvents(): RewardEvent[] {
        const e = this.events;
        this.events = [];
        return e;
    }

    /** Houses of the agent seats in seat order (seat 0 first), for the current game. */
    get agentHouseList(): string[] {
        return this.agentHouses;
    }

    get actingHouse(): string | null {
        return this.actingUser && this.entireGame.ingameGameState
            ? this.entireGame.ingameGameState.players.get(this.actingUser).house.id
            : null;
    }

    get kind(): Kind | null {
        return this.builder ? this.builder.kind() : null;
    }

    writeMask(mask: Uint8Array): void {
        mask.fill(0);
        if (this.builder) this.run(() => this.builder!.mask(mask));
    }

    writeObs(obs: Float32Array): void {
        obs.fill(0);
        if (this.builder) this.run(() => this.encode(obs));
    }

    // ------------------------------------------------------------------ game loop

    /** Run bots/assistant until an agent decision is pending or the game ends. */
    private advance(): void {
        let noProgress = 0;
        for (;;) {
            const ingame = this.entireGame.ingameGameState;
            if (!ingame || ingame.childGameState instanceof GameEndedGameState || ingame.isEndedOrCancelled) {
                return this.finish(false);
            }
            if (this.engineSteps++ > this.cfg.maxStepsPerGame || noProgress >= 5) return this.finish(true);

            if (ingame.childGameState instanceof ActionGameState && this.snapTurn !== ingame.game.turn) this.snapshotOrders();

            let waiting: User[];
            try {
                waiting = this.entireGame.leafState.getWaitedUsers();
            } catch {
                return this.finish(true);
            }
            if (waiting.length === 0) return this.finish(true);

            const before = this.serverMessages;
            // Agent seats first when several players wait (deterministic order).
            const agent = waiting.find((u) => this.agentUsers.has(u.id));
            if (agent) {
                const builder = this.makeBuilder(agent);
                if (builder) {
                    this.actingUser = agent;
                    this.builder = builder;
                    this.accrueShaping();
                    if (this.skipForcedSteps()) continue; // decision was fully forced
                    return;
                }
                this.assistant.act(this.entireGame, agent);
            } else {
                const user = waiting.find((u) => this.manager.isBot(u.id));
                if (!user) return this.finish(true);
                this.manager.controllerOf(user.id)!.act(this.entireGame, user);
            }
            noProgress = this.serverMessages === before ? noProgress + 1 : 0;
        }
    }

    /** Apply steps with exactly one legal option automatically. Returns true if the decision completed. */
    private skipForcedSteps(): boolean {
        const mask = new Uint8Array(this.layout.actDim);
        while (this.builder) {
            mask.fill(0);
            this.builder.mask(mask);
            let only = -1, count = 0;
            for (let i = 0; i < mask.length && count < 2; i++) if (mask[i]) { only = i; count++; }
            if (count !== 1) return false;
            if (this.builder.apply(only)) {
                this.builder = null;
                return true;
            }
        }
        return false;
    }

    /** Change the midgame shaping scale (annealed by the trainer). */
    setMidShaping(x: number): void {
        this.cfg.midShaping = x;
    }

    private addReward(h: string, part: keyof RewardParts, r: number): void {
        if (!r) return;
        this.pendingReward.set(h, (this.pendingReward.get(h) ?? 0) + r);
        this.parts.get(h)![part] += r;
    }

    /**
     * Midgame potential of a house: what usually precedes castles. Army strength
     * vs the strongest rival, supply level, Iron Throne and Fiefdoms positions,
     * King's Court stars, and for every castle the house doesn't hold, how well
     * its adjacent units (land, plus ships as support) outweigh the defenders.
     */
    potential(h: House): number {
        const ingame = this.entireGame.ingameGameState!;
        const game = ingame.game, world = ingame.world;
        const W = POTENTIAL_WEIGHTS;
        const strength = new Map<House, number>();
        for (const r of world.regions.values) {
            for (const u of r.units.values) strength.set(u.allegiance, (strength.get(u.allegiance) ?? 0) + (u.type === knight ? 2 : 1));
        }
        const mine = strength.get(h) ?? 0;
        let rival = 0;
        for (const [o, v] of strength.entries()) if (o !== h) rival = Math.max(rival, v);
        const army = Math.min(2, rival > 0 ? mine / rival : 2) / 2;
        const supply = h.supplyLevel / 6;
        const pos = (track: House[]) => { const i = track.indexOf(h); return i < 0 ? 0 : (5 - i) / 5; };
        const tracks = (pos(game.ironThroneTrack) + pos(game.fiefdomsTrack)) / 2;
        const stars = Math.min(1, game.getAllowedCountOfStarredOrders(h) / 3);
        let threat = 0;
        for (const r of world.regions.values) {
            if (r.castleLevel <= 0 || r.isBlocked) continue;
            const owner = r.getController();
            if (owner === h) continue;
            let landAttack = 0, support = 0, defense = r.garrison;
            for (const u of r.units.values) defense += u.type === knight ? 2 : u.type === siegeEngine ? 0 : 1;
            for (const n of world.getNeighbouringRegions(r)) {
                for (const u of n.units.values) {
                    if (u.allegiance === h) {
                        if (n.type === land) landAttack += u.type === knight ? 2 : u.type === siegeEngine ? 4 : 1;
                        else if (n.type === sea) support += 1;
                    } else if (owner && u.allegiance === owner && n.type !== port) {
                        defense += u.type === knight ? 2 : u.type === siegeEngine ? 0 : 1;
                    }
                }
            }
            if (landAttack > 0) threat += 1 / (1 + Math.exp(-(landAttack + support - defense)));
        }
        return W.army * army + W.supply * supply + W.tracks * tracks + W.stars * stars + W.threatPerCastle * threat;
    }

    /** Combats since the last call, from the game log: +/- battle reward for agent seats. */
    private accrueBattles(): void {
        const logs = this.entireGame.ingameGameState!.gameLogManager.logs;
        for (; this.logIndex < logs.length; this.logIndex++) {
            const d: any = logs[this.logIndex].data;
            if (d.type === "attack") {
                this.pendingAttack = { attacker: d.attacker, defender: d.attacked ?? null };
                this.fights.add(d.attackedRegion);
                const mine = this.snap.get(d.attacker);
                if (mine) {
                    this.metric(d.attacker, "attacks");
                    const target = this.game.world.regions.tryGet(d.attackedRegion, null);
                    if (target && mine.supports.some((r) => this.game.world.getNeighbouringRegions(r).includes(target))) this.metric(d.attacker, "attacksSupported");
                }
            }
            else if (d.type === "combat-result" && this.pendingAttack) {
                for (const h of [this.pendingAttack.attacker, this.pendingAttack.defender]) {
                    if (h && this.parts.has(h)) {
                        this.addReward(h, "battle", this.cfg.midShaping * BATTLE_REWARD * (d.winner === h ? 1 : -1));
                        this.metric(h, d.winner === h ? "battlesWon" : "battlesLost");
                    }
                }
                this.pendingAttack = null;
            }
        }
    }

    private accrueShaping(): void {
        const game = this.entireGame.ingameGameState!.game;
        for (const h of this.agentHouses) {
            if (this.cfg.castleShaping) {
                const now = game.getVictoryPoints(game.houses.get(h));
                const delta = now - (this.lastCastles.get(h) ?? now);
                this.addReward(h, "castle", this.cfg.castleShaping * delta);
                this.lastCastles.set(h, now);
            }
            const phi = this.potential(game.houses.get(h));
            this.addReward(h, "potential", this.cfg.midShaping * (phi - (this.lastPotential.get(h) ?? phi)));
            this.lastPotential.set(h, phi);
        }
        this.accrueBattles();
        const acting = this.actingHouse;
        if (acting) {
            const r = this.pendingReward.get(acting) ?? 0;
            if (r !== 0) this.events.push({ house: acting, reward: r, done: false });
            this.pendingReward.set(acting, 0);
        }
    }

    private finish(truncated: boolean): void {
        this.accrueShaping();
        this.finalizeSupports();
        const ingame = this.entireGame.ingameGameState;
        const ended = ingame?.childGameState instanceof GameEndedGameState ? (ingame.childGameState as GameEndedGameState) : null;
        const winner = ended ? ended.winner.id : null;
        const castles: Record<string, number> = {};
        if (ingame) for (const h of ingame.game.houses.values) castles[h.id] = ingame.game.getVictoryPoints(h);
        for (const h of this.agentHouses) {
            // Potential is 0 at the end of the game (see header).
            this.addReward(h, "potential", -this.cfg.midShaping * (this.lastPotential.get(h) ?? 0));
            const rank = 1 + Object.entries(castles).filter(([o, v]) => o !== h && v > (castles[h] ?? 0)).length;
            this.addReward(h, "terminal", (winner === h ? this.cfg.winReward : 0) + this.cfg.rankReward * (3.5 - rank) / 2.5);
            this.events.push({ house: h, reward: this.pendingReward.get(h) ?? 0, done: true });
            this.pendingReward.set(h, 0);
        }
        const n = Math.max(1, this.agentHouses.length);
        const rewardParts: RewardParts = { castle: 0, potential: 0, battle: 0, terminal: 0 };
        for (const p of this.parts.values()) for (const k of Object.keys(rewardParts) as (keyof RewardParts)[]) rewardParts[k] += p[k] / n;
        if (ingame) {
            for (const h of this.agentHouses) {
                const house = ingame.game.houses.get(h);
                this.metric(h, "endSupply", house.supplyLevel);
                this.metric(h, "endPower", house.powerTokens);
                this.metric(h, "endUnits", _.sum(ingame.world.regions.values.map((r) => r.units.values.filter((u) => u.allegiance === house).length)));
            }
        }
        const metrics: Record<string, number> = Object.fromEntries(METRIC_KEYS.map((k) => [k, 0]));
        for (const m of this.metrics.values()) for (const k of METRIC_KEYS) metrics[k] += m[k] / n;
        this.lastEpisode = { winner, turn: ingame?.game.turn ?? 0, agentHouses: [...this.agentHouses], truncated, decisions: this.decisions, castles, rewardParts, metrics,
            metricsByHouse: Object.fromEntries([...this.metrics.entries()].map(([h, m]) => [h, { ...m }])) };
        if (this.cfg.exportDir && ingame) this.exportGame(this.lastEpisode);
        this.builder = null;
        this.actingUser = null;
        this.episodeDone = true;
    }

    /** Save the finished game in the format the local web UI loads (src/server/website-client/local-entire-game.json). */
    private exportGame(ep: EpisodeInfo): void {
        const serialized: any = this.entireGame.serializeToClient(null);
        serialized.id = "1"; // the local server only serves game "1"
        for (const u of serialized.users ?? []) {
            const ctl = this.manager.controllerOf(u.id);
            const who = ctl instanceof AgentSeat ? "RL agent" : ctl ? ctl.constructor.name : u.name;
            const label = `${who} (${String(u.id).replace(/^bot-/, "")})`;
            u.name = label;
            if (u.facelessName !== undefined) u.facelessName = label;
        }
        fs.mkdirSync(this.cfg.exportDir, { recursive: true });
        const file = path.join(this.cfg.exportDir, `game-${this.cfg.seed}-${this.gamesStarted}.json`);
        fs.writeFileSync(file, JSON.stringify(serialized));
        fs.appendFileSync(path.join(this.cfg.exportDir, "index.jsonl"), JSON.stringify({ file, ...ep }) + "\n");
    }

    // ------------------------------------------------------------------ play-quality metrics

    metric(house: string, key: string, n = 1): void {
        const m = this.metrics.get(house);
        if (m) m[key] += n;
    }

    setIntent(house: string, region: Region | null): void {
        this.intents.set(house, region);
    }

    /** At the start of an action phase: remember the agent seats' support and march orders. */
    private snapshotOrders(): void {
        this.accrueBattles();   // attacks logged so far belong to the previous action phase
        this.finalizeSupports();
        const ingame = this.entireGame.ingameGameState!;
        const board = (ingame.childGameState as ActionGameState).ordersOnBoard;
        this.snapTurn = ingame.game.turn;
        for (const h of this.agentHouses) {
            const supports: Region[] = [], marches = new Set<Region>();
            for (const [r, o] of board.entries) {
                if (r.getController()?.id !== h) continue;
                if (o.type instanceof SupportOrderType) supports.push(r);
                else if (o.type instanceof MarchOrderType) marches.add(r);
            }
            this.snap.set(h, { supports, marches });
            this.metric(h, "supports", supports.length);
        }
    }

    /** Count the snapshotted support orders that had a fight or an own march next to them. */
    private finalizeSupports(): void {
        const world = this.game.world;
        for (const [h, s] of this.snap.entries()) {
            const useful = s.supports.filter((r) => world.getNeighbouringRegions(r).some((n) => this.fights.has(n.id) || s.marches.has(n)));
            this.metric(h, "supportsUseful", useful.length);
        }
        this.snap.clear();
        this.fights.clear();
    }

    /** When the network finishes placing orders: star orders it left unused although it could have upgraded a placed order. */
    recordPlanning(house: House, state: PlaceOrdersGameState): void {
        this.metric(house.id, "planning");
        const allowed = this.game.getAllowedCountOfStarredOrders(house);
        const mine = state.placedOrders.entries.filter(([r, o]) => o && r.getController() === house) as [Region, Order][];
        const starsLeft = allowed - mine.filter(([, o]) => o.type.starred).length;
        if (starsLeft <= 0) return;
        const restrictions = state.planningGameState.planningRestrictions;
        const upgrades = state.getAvailableOrders(house).filter((s) => s.type.starred && mine.some(([r, o]) =>
            !o.type.starred && o.type.constructor === s.type.constructor && !this.game.isOrderRestricted(r, s, restrictions, true)));
        this.metric(house.id, "wastedStars", Math.min(starsLeft, upgrades.length));
    }

    /**
     * Where each house's armies could march right now (ship transport included).
     * Recomputed only when the game log grows (units only move with a log entry).
     */
    private reach(): Map<House, Uint8Array> {
        const ingame = this.entireGame.ingameGameState!;
        const key = `${ingame.game.turn}:${ingame.gameLogManager.logs.length}`;
        if (this.reachCache && this.reachCache.key === key) return this.reachCache.byHouse;
        const world = ingame.world, L = this.layout;
        const byHouse = new Map<House, Uint8Array>();
        for (const h of ingame.game.houses.values) byHouse.set(h, new Uint8Array(L.R));
        for (const r of world.regions.values) {
            if (r.units.size === 0) continue;
            const owner = r.units.values[0].allegiance;
            const flags = byHouse.get(owner);
            if (!flags) continue;
            for (const army of _.values(_.groupBy(r.units.values, (u) => u.type.walksOn))) {
                let targets: Region[] = [];
                try {
                    targets = world.getReachableRegions(r, owner, army);
                } catch {
                    continue;
                }
                for (const t of targets) flags[L.regionIndex.get(t.id)!] = 1;
            }
        }
        this.reachCache = { key, byHouse };
        return byHouse;
    }

    // ------------------------------------------------------------------ builders

    private makeBuilder(user: User): Builder | null {
        const eg = this.entireGame;
        const ingame = eg.ingameGameState!;
        const house = ingame.players.get(user).house;
        const leaf = eg.leafState;
        if (leaf instanceof PlaceOrdersGameState) {
            const regions = leaf.getPossibleRegionsForOrders(house).filter((r) => !leaf.placedOrders.has(r));
            if (regions.length === 0) return null;
            return new OrdersBuilder(this, user, house, leaf, this.sortRegions(regions), this.cfg.orderMode);
        }
        if (leaf instanceof ResolveSingleMarchOrderGameState && leaf.house === house) {
            return new MarchBuilder(this, user, house, leaf);
        }
        if (leaf instanceof ChooseHouseCardGameState) {
            const commanded = leaf.combatGameState.getCommandedHouseInCombat(house);
            if (commanded && !leaf.houseCards.has(commanded)) return new CardBuilder(this, user, commanded, leaf);
            return null;
        }
        if (leaf instanceof DeclareSupportGameState && leaf.house === house) {
            return new SupportBuilder(this, user, house, leaf);
        }
        if (leaf instanceof BiddingGameState && leaf.participatingHouses.includes(house) && !leaf.bids.has(house)) {
            return new BidBuilder(this, user, house);
        }
        return null;
    }

    sortRegions(regions: Region[]): Region[] {
        return _.sortBy(regions, (r) => this.layout.regionIndex.get(r.id)!);
    }

    send(user: User, message: any): void {
        this.entireGame.onClientMessage(user, message);
    }

    get game() {
        return this.entireGame.ingameGameState!.game;
    }

    // ------------------------------------------------------------------ observation

    private slotOf(me: House, house: House | null): number {
        if (!house) return -1;
        if (house === me) return 0;
        const others = HOUSE_IDS.filter((id) => id !== me.id);
        return 1 + others.indexOf(house.id);
    }

    private encode(obs: Float32Array): void {
        const eg = this.entireGame;
        const ingame = eg.ingameGameState!;
        const game = ingame.game;
        const world = ingame.world;
        const me = ingame.players.get(this.actingUser!).house;
        const L = this.layout;
        const b = this.builder!;

        // Visible orders: in planning only our own placed orders; in action all revealed orders.
        let visibleOrders: BetterMap<Region, Order> | null = null;
        if (eg.hasChildGameState(ActionGameState)) {
            visibleOrders = eg.getChildGameState<ActionGameState>(ActionGameState).ordersOnBoard;
        } else if (eg.hasChildGameState(PlaceOrdersGameState)) {
            const po = eg.getChildGameState<PlaceOrdersGameState>(PlaceOrdersGameState);
            visibleOrders = new BetterMap(po.placedOrders.entries.filter(([r, o]) => o && r.getController() === me) as [Region, Order][]);
        }
        const combat = eg.hasChildGameState(CombatGameState) ? eg.getChildGameState<CombatGameState>(CombatGameState) : null;
        const context = b.contextRegion();
        const targets = new Set(b.marchTargets());
        const reach = this.reach();
        const intent = this.intents.get(me.id) ?? null;

        for (let i = 0; i < L.R; i++) {
            const r = world.regions.get(L.regionIds[i]);
            const o = i * F;
            obs[o + RF.TYPE + (r.type === land ? 0 : r.type === sea ? 1 : 2)] = 1;
            obs[o + RF.CASTLE + Math.min(2, r.castleLevel)] = 1;
            obs[o + RF.CROWNS] = r.crownIcons / 2;
            obs[o + RF.BARRELS] = r.supplyIcons / 2;
            obs[o + RF.GARRISON] = r.garrison / 4;
            const controller = r.getController();
            obs[o + RF.CONTROLLER + 1 + this.slotOf(me, controller)] = 1;
            for (const u of r.units.values) {
                const t = u.type === footman ? 0 : u.type === knight ? 1 : u.type === siegeEngine ? 2 : u.type === ship ? 3 : -1;
                if (t >= 0) obs[o + RF.UNITS + t] += 0.25;
                if (u.wounded) obs[o + RF.WOUNDED] += 0.25;
            }
            obs[o + RF.POWER_TOKEN + 1 + this.slotOf(me, r.controlPowerToken)] = 1;
            const cap = this.slotOf(me, r.superControlPowerToken);
            if (cap >= 0) obs[o + RF.CAPITAL_OF + cap] = 1;
            const order = visibleOrders ? visibleOrders.tryGet(r, null) : null;
            if (order) {
                const t = order.type;
                const cat = t instanceof MarchOrderType ? 1 : t instanceof SupportOrderType ? 2 : t instanceof DefenseOrderType ? 3
                    : t instanceof ConsolidatePowerOrderType ? 4 : t instanceof RaidOrderType ? 5 : 0;
                obs[o + RF.ORDER_TYPE + cat] = 1;
                obs[o + RF.ORDER_STAR] = t.starred ? 1 : 0;
                const mod = (t as any).attackModifier ?? (t as any).supportModifier ?? (t as any).defenseModifier ?? 0;
                obs[o + RF.ORDER_MOD] = mod / 2;
            } else {
                obs[o + RF.ORDER_TYPE] = 1;
            }
            if (r === context) obs[o + RF.CONTEXT] = 1;
            if (targets.has(r)) obs[o + RF.MARCH_TARGET] = 1;
            if (combat && r === combat.attackingRegion) obs[o + RF.COMBAT_ATTACK] = 1;
            if (combat && r === combat.defendingRegion) obs[o + RF.COMBAT_DEFEND] = 1;
            for (const [h, flags] of reach.entries()) if (flags[i]) obs[o + RF.REACH + this.slotOf(me, h)] = 1;
            if (intent === r) obs[o + RF.INTENT] = 1;
        }

        const g = L.R * F;
        obs[g + GF.ME + HOUSE_IDS.indexOf(me.id)] = 1;
        obs[g + GF.ROUND] = game.turn / 10;
        const phase = eg.hasChildGameState(PlanningGameState) ? 0 : eg.hasChildGameState(ActionGameState) ? 1 : eg.hasChildGameState(WesterosGameState) ? 2 : -1;
        if (phase >= 0) obs[g + GF.PHASE + phase] = 1;
        obs[g + GF.KIND + b.kind()] = 1;
        for (const h of game.houses.values) {
            const s = this.slotOf(me, h);
            if (s < 0) continue;
            const o = g + GF.SLOTS + s * SLOT_SIZE;
            obs[o + SLOT.POWER] = h.powerTokens / 20;
            obs[o + SLOT.SUPPLY] = h.supplyLevel / 6;
            obs[o + SLOT.CASTLES] = game.getVictoryPoints(h) / 7;
            obs[o + SLOT.THRONE] = game.ironThroneTrack.indexOf(h) / 5;
            obs[o + SLOT.FIEFDOMS] = game.fiefdomsTrack.indexOf(h) / 5;
            obs[o + SLOT.COURT] = game.kingsCourtTrack.indexOf(h) / 5;
            for (const c of h.houseCards.values) {
                if (c.state === HouseCardState.AVAILABLE) obs[o + SLOT.CARDS + Math.min(4, Math.max(0, c.combatStrength))] += 1;
            }
        }
        obs[g + GF.WILDLINGS] = game.wildlingStrength / 12;
        if (b.kind() === Kind.BID) {
            const bidding = eg.getChildGameState<BiddingGameState<any>>(BiddingGameState);
            const parent = bidding.parentGameState;
            obs[g + GF.BID_CONTEXT + (parent instanceof ClashOfKingsGameState ? Math.max(0, Math.min(2, parent.currentTrackI)) : 3)] = 1;
        }
        if (eg.hasChildGameState(PlanningGameState)) {
            const restrictions = eg.getChildGameState<PlanningGameState>(PlanningGameState).planningRestrictions;
            for (let id = 1; id <= N_ORDERS; id++) {
                const order = ordersById.get(id);
                if (order && restrictions.some((pr) => pr.restriction(order.type))) obs[g + GF.ORDER_RESTRICTED + id - 1] = 1;
            }
        }
        const ut = b.unitType();
        if (ut) obs[g + GF.UNIT_TYPE + ["footman", "knight", "siege-engine", "ship"].indexOf(ut)] = 1;
        if (combat && (combat.attacker === me || combat.defender === me)) {
            obs[g + GF.COMBAT + (combat.attacker === me ? 0 : 1)] = 1;
            try {
                obs[g + GF.COMBAT + 2] = combat.getTotalCombatStrength(me) / 10;
                obs[g + GF.COMBAT + 3] = combat.getTotalCombatStrength(combat.getEnemy(me)) / 10;
            } catch {
                // strength not computable in every combat sub-state
            }
        }
        obs[g + GF.VSB] = game.valyrianSteelBladeHolder === me ? 1 : 0;
        obs[g + GF.VSB + 1] = game.valyrianSteelBladeUsed ? 1 : 0;
        // Every house's cards by identity (same index as the CARD action: the house's card ids, sorted).
        for (const h of game.houses.values) {
            const base = g + GF.CARDS_HELD + HOUSE_IDS.indexOf(h.id) * MAX_CARDS;
            _.sortBy(h.houseCards.keys).slice(0, MAX_CARDS).forEach((id, k) => {
                if (h.houseCards.get(id).state === HouseCardState.AVAILABLE) obs[base + k] = 1;
            });
        }
        if (eg.hasChildGameState(PlaceOrdersGameState)) {
            const po = eg.getChildGameState<PlaceOrdersGameState>(PlaceOrdersGameState);
            for (const o of po.getAvailableOrders(me)) if (o.id >= 1 && o.id <= N_ORDERS) obs[g + GF.ORDERS_LEFT + o.id - 1] = 1;
            const placedStars = po.placedOrders.entries.filter(([r, o]) => o && o.type.starred && r.getController() === me).length;
            obs[g + GF.STARS_LEFT] = Math.max(0, game.getAllowedCountOfStarredOrders(me) - placedStars) / 3;
        }
    }
}

const ordersById: Map<number, Order> = new Map(orders.entries);

// ----------------------------------------------------------------------------

/**
 * Places the agent's orders, one region per step. orderMode "fixed" walks the regions in
 * alphabetical order; "choose" lets the network pick which region to order next (ORDER_REGION
 * step, then ORDER step); "intent" first asks for a target region or none (INTENT step), which
 * is shown in the observation until the next planning phase.
 */
class OrdersBuilder implements Builder {
    private current: Region | null = null;
    private needIntent: boolean;
    constructor(private env: AgotEnv, private user: User, private house: House, private state: PlaceOrdersGameState,
                private remaining: Region[], private mode: string) {
        this.needIntent = mode === "intent";
    }
    private target(): Region | null {
        return this.mode === "fixed" ? this.remaining[0] ?? null : this.current;
    }
    kind() {
        if (this.needIntent) return Kind.INTENT;
        return this.target() ? Kind.ORDER : Kind.ORDER_REGION;
    }
    contextRegion() { return this.kind() === Kind.ORDER ? this.target() : null; }
    marchTargets() { return []; }
    unitType() { return null; }
    private legal(region: Region): Order[] {
        const available = this.state.getAvailableOrders(this.house);
        const restrictions = this.state.planningGameState.planningRestrictions;
        const free = available.filter((o) => !this.state.game.isOrderRestricted(region, o, restrictions, true));
        // A restricted order may only be placed when nothing unrestricted is left.
        return free.length ? free : available;
    }
    mask(m: Uint8Array) {
        const L = this.env.layout;
        const k = this.kind();
        if (k === Kind.INTENT) {
            for (let i = 0; i < L.R; i++) m[L.off.region + i] = 1;
            m[L.off.stay] = 1;
        } else if (k === Kind.ORDER_REGION) {
            for (const r of this.remaining) m[L.off.region + L.regionIndex.get(r.id)!] = 1;
        } else {
            for (const o of this.legal(this.target()!)) if (o.id >= 1 && o.id <= N_ORDERS) m[L.off.order + o.id - 1] = 1;
        }
    }
    apply(action: number): boolean {
        const L = this.env.layout;
        const k = this.kind();
        const regionOf = (a: number) => this.env.game.world.regions.get(L.regionIds[a - L.off.region]);
        if (k === Kind.INTENT) {
            this.env.setIntent(this.house.id, action === L.off.stay ? null : regionOf(action));
            this.needIntent = false;
            return false;
        }
        if (k === Kind.ORDER_REGION) {
            this.current = regionOf(action);
            return false;
        }
        const region = this.target()!;
        this.env.send(this.user, { type: "place-order", regionId: region.id, orderId: action - L.off.order + 1 });
        this.remaining = this.remaining.filter((r) => r !== region);
        this.current = null;
        if (this.remaining.length === 0 || this.state.getAvailableOrders(this.house).length === 0) {
            this.env.recordPlanning(this.house, this.state);
            this.env.send(this.user, { type: "ready" });
            return true;
        }
        return false;
    }
}

class MarchBuilder implements Builder {
    private from: Region | null = null;
    private units: Unit[] = [];
    private u = 0;
    private moves: [Region, Unit[]][] = [];
    private askToken = false;
    constructor(private env: AgotEnv, private user: User, private house: House, private state: ResolveSingleMarchOrderGameState) {}
    kind() { return this.from === null ? Kind.MARCH_FROM : this.askToken ? Kind.MARCH_TOKEN : Kind.MARCH_UNIT; }
    contextRegion() { return this.from; }
    marchTargets() { return this.moves.map(([r]) => r); }
    unitType() { return this.from && !this.askToken ? this.units[this.u]?.type.id ?? null : null; }
    mask(m: Uint8Array) {
        const off = this.env.layout.off;
        const idx = this.env.layout.regionIndex;
        if (this.from === null) {
            for (const r of this.state.getRegionsWithMarchOrder()) m[off.region + idx.get(r.id)!] = 1;
            return;
        }
        if (this.askToken) {
            m[off.binary] = 1;
            m[off.binary + 1] = 1;
            return;
        }
        const unit = this.units[this.u];
        m[off.stay] = 1;
        this.moves.forEach(([target], i) => {
            const joined = this.moves.map(([r, us], j) => [r, j === i ? [...us, unit] : us] as [Region, Unit[]]);
            if (this.state.areValidMoves(this.from!, joined)) m[off.region + idx.get(target.id)!] = 1;
        });
        for (const t of this.state.getValidTargetRegions(this.from, this.moves, [unit])) m[off.region + idx.get(t.id)!] = 1;
    }
    apply(action: number): boolean {
        const L = this.env.layout;
        if (this.from === null) {
            this.from = this.env.game.world.regions.get(L.regionIds[action - L.off.region]);
            this.units = _.sortBy(this.state.getValidMarchUnits(this.from), (u) => u.id);
            if (this.units.length === 0) return this.finish(false);
            return false;
        }
        if (this.askToken) return this.finish(action === L.off.binary + 1);
        const unit = this.units[this.u];
        if (action !== L.off.stay) {
            const target = this.env.game.world.regions.get(L.regionIds[action - L.off.region]);
            const existing = this.moves.find(([r]) => r === target);
            if (existing) existing[1].push(unit);
            else this.moves.push([target, [unit]]);
        }
        this.u++;
        if (this.u < this.units.length) return false;
        const moved = _.sum(this.moves.map(([, us]) => us.length));
        if (moved > 0 && moved === this.from.units.size && this.state.canLeavePowerToken(this.from, new BetterMap(this.moves)).success) {
            this.askToken = true;
            return false;
        }
        return this.finish(false);
    }
    private finish(leaveToken: boolean): boolean {
        let moves = this.moves;
        while (moves.length > 0 && !this.state.areValidMoves(this.from!, moves)) moves = moves.slice(0, -1);
        this.env.metric(this.house.id, "marches");
        if (moves.length < this.moves.length) this.env.metric(this.house.id, "marchTrims");
        this.env.send(this.user, {
            type: "resolve-march-order",
            startingRegionId: this.from!.id,
            moves: moves.map(([r, us]) => [r.id, us.map((u) => u.id)] as [string, number[]]),
            leavePowerToken: leaveToken,
        });
        return true;
    }
}

class CardBuilder implements Builder {
    private cards: string[];
    constructor(private env: AgotEnv, private user: User, private house: House, private state: ChooseHouseCardGameState) {
        this.cards = _.sortBy(house.houseCards.keys).slice(0, MAX_CARDS);
    }
    kind() { return Kind.CARD; }
    contextRegion() { return this.state.combatGameState.defendingRegion; }
    marchTargets() { return []; }
    unitType() { return null; }
    mask(m: Uint8Array) {
        const choosable = new Set(this.state.getChoosableCards(this.house).map((c) => c.id));
        this.cards.forEach((id, i) => { if (choosable.has(id)) m[this.env.layout.off.card + i] = 1; });
    }
    apply(action: number): boolean {
        const id = this.cards[action - this.env.layout.off.card];
        this.env.send(this.user, { type: "choose-house-card", houseCardId: id, dontSkipVsbQuestion: false });
        return true;
    }
}

class SupportBuilder implements Builder {
    constructor(private env: AgotEnv, private user: User, private house: House, private state: DeclareSupportGameState) {}
    kind() { return Kind.SUPPORT; }
    contextRegion() { return this.state.combatGameState.defendingRegion; }
    marchTargets() { return []; }
    unitType() { return null; }
    mask(m: Uint8Array) {
        const c = this.state.combatGameState;
        const off = this.env.layout.off.support;
        m[off] = 1;
        const restricted = c.isRestrictedToHimself(this.house);
        if (!restricted || c.attacker === this.house) m[off + 1] = 1;
        if (!restricted || c.defender === this.house) m[off + 2] = 1;
    }
    apply(action: number): boolean {
        const c = this.state.combatGameState;
        const choice = action - this.env.layout.off.support;
        const supported = choice === 1 ? c.attacker : choice === 2 ? c.defender : null;
        this.env.send(this.user, { type: "declare-support", supportedHouseId: supported ? supported.id : null });
        return true;
    }
}

class BidBuilder implements Builder {
    constructor(private env: AgotEnv, private user: User, private house: House) {}
    kind() { return Kind.BID; }
    contextRegion() { return null; }
    marchTargets() { return []; }
    unitType() { return null; }
    mask(m: Uint8Array) {
        const max = Math.min(MAX_BID, this.house.powerTokens);
        for (let b = 0; b <= max; b++) m[this.env.layout.off.bid + b] = 1;
    }
    apply(action: number): boolean {
        this.env.send(this.user, { type: "bid", powerTokens: action - this.env.layout.off.bid });
        return true;
    }
}
