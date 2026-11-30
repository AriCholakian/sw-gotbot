// src/server/bot/SmartBotV2_0.ts - frozen copy of SmartBot v2.0 (git tag smartbot-v2.0), kept as a comparison opponent. Do not edit.
//
// SmartBot v2.0: rule-based heuristic bot, the fixed baseline for RL /
// self-play bots to be measured against.
//
// FROZEN at v2.0. Results reported against "SmartBot" assume this exact
// behaviour, and the themed variants in smartBotVariants.ts share this engine.
// To change behaviour, copy this file to a new version (SmartBotV3.ts) rather
// than editing it in place.
//
// Design rules:
//   * Only uses information a human player at the table would have: the board,
//     revealed orders (action phase), public house-card hands, tracks, tokens.
//     It never reads other houses' hidden placed orders or chosen house cards.
//   * Every action is checked against the engine's own validators before being
//     sent, with a guaranteed-valid fallback, so the bot can't stall a game.
//   * Decisions are greedy one-ply scores driven by SmartBotWeights. With
//     temperature > 0 the main choices are sampled from a softmax over scores.
//
// Earlier versions are kept for comparison: SmartBotV1 (original greedy bot).
import _ from "lodash";
import EntireGame from "../../common/EntireGame";
import BetterMap from "../../utils/BetterMap";
import User from "../User";
import SimpleBot from "./SimpleBot";
import IngameGameState from "../../common/ingame-game-state/IngameGameState";
import ActionGameState from "../../common/ingame-game-state/action-game-state/ActionGameState";
import PlaceOrdersGameState from "../../common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import ResolveSingleMarchOrderGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/resolve-single-march-order-game-state/ResolveSingleMarchOrderGameState";
import CombatGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/CombatGameState";
import ChooseHouseCardGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import DeclareSupportGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/declare-support-game-state/DeclareSupportGameState";
import UseValyrianSteelBladeGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/use-valyrian-steel-blade-game-state/UseValyrianSteelBladeGameState";
import ResolveRetreatGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/post-combat-game-state/resolve-retreat-game-state/ResolveRetreatGameState";
import ResolveSingleRaidOrderGameState from "../../common/ingame-game-state/action-game-state/resolve-raid-order-game-state/resolve-single-raid-order-game-state/ResolveSingleRaidOrderGameState";
import SelectHouseCardGameState from "../../common/ingame-game-state/select-house-card-game-state/SelectHouseCardGameState";
import SimpleChoiceGameState from "../../common/ingame-game-state/simple-choice-game-state/SimpleChoiceGameState";
import SelectUnitsGameState from "../../common/ingame-game-state/select-units-game-state/SelectUnitsGameState";
import SelectRegionGameState from "../../common/ingame-game-state/select-region-game-state/SelectRegionGameState";
import SelectOrdersGameState from "../../common/ingame-game-state/select-orders-game-state/SelectOrdersGameState";
import BiddingGameState from "../../common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ClashOfKingsGameState from "../../common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/ClashOfKingsGameState";
import ResolveTiesGameState from "../../common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/resolve-ties-game-state/ResolveTiesGameState";
import PlayerMusteringGameState from "../../common/ingame-game-state/westeros-game-state/mustering-game-state/player-mustering-game-state/PlayerMusteringGameState";
import PlayerReconcileArmiesGameState from "../../common/ingame-game-state/westeros-game-state/reconcile-armies-game-state/player-reconcile-armies-game-state/PlayerReconcileArmiesGameState";
import Region from "../../common/ingame-game-state/game-data-structure/Region";
import Unit from "../../common/ingame-game-state/game-data-structure/Unit";
import World from "../../common/ingame-game-state/game-data-structure/World";
import House from "../../common/ingame-game-state/game-data-structure/House";
import Order from "../../common/ingame-game-state/game-data-structure/Order";
import RegionKind from "../../common/ingame-game-state/game-data-structure/RegionKind";
import { land, sea, port } from "../../common/ingame-game-state/game-data-structure/regionTypes";
import { footman, knight, ship, siegeEngine } from "../../common/ingame-game-state/game-data-structure/unitTypes";
import HouseCard, { HouseCardState } from "../../common/ingame-game-state/game-data-structure/house-card/HouseCard";
import MarchOrderType from "../../common/ingame-game-state/game-data-structure/order-types/MarchOrderType";
import RaidOrderType from "../../common/ingame-game-state/game-data-structure/order-types/RaidOrderType";
import SupportOrderType from "../../common/ingame-game-state/game-data-structure/order-types/SupportOrderType";
import DefenseOrderType from "../../common/ingame-game-state/game-data-structure/order-types/DefenseOrderType";
import ConsolidatePowerOrderType from "../../common/ingame-game-state/game-data-structure/order-types/ConsolidatePowerOrderType";
import RaidSupportOrderType from "../../common/ingame-game-state/game-data-structure/order-types/RaidSupportOrderType";

const SMARTBOT_VERSION = "2.0";

/** Every tunable knob of the SmartBot engine. Variants override a subset. */
interface SmartBotWeights {
    // --- region values
    castle: number;          // a castle/stronghold = 1 victory point
    stronghold: number;      // extra for a stronghold (more mustering)
    capitalBonus: number;    // extra value of our own capital when defending it
    crown: number;
    barrel: number;
    landRegion: number;      // land count is the 2nd victory tiebreak
    seaBase: number;
    seaPerCoast: number;     // per adjacent land region we hold / castle
    seaValueMult: number;    // multiplier on all sea/port values (naval focus)
    // --- combat model
    expectedEnemyCard: number;  // assumed card when an opponent's hand is unknown
    attackMargin: number;       // required (ours - theirs) incl. expected cards to attack
    lossCostPerStrength: number;
    thirdPartySupport: number;  // share of other houses' adjacent support assumed to go to the defender
    leaderHunt: number;         // extra attack value per VP the defender leads the field by
    // --- planning (order placement)
    marchMult: number;
    threatDefenseWeight: number;  // value of Defense orders on at-risk regions
    supportDefenseWeight: number; // value of Support orders next to our at-risk castles
    cpBase: number;
    cpMult: number;
    raidBase: number;
    raidMult: number;
    // --- marching
    captureWeight: number;     // multiplier on taking empty regions
    positionalWeight: number;  // value of moving an idle army toward targets
    garrisonSafety: number;    // home garrison needed = threat * this
    powerTokenReserve: number; // never leave power tokens below this many
    // --- mustering (value per point)
    knightValue: number;
    footmanValue: number;
    siegeValue: number;        // only next to a castle we could attack
    shipValue: number;
    shipContestedValue: number;
    // --- bidding: share of current power tokens
    bidShares: [number, number, number]; // Iron Throne, Fiefdoms, King's Court
    wildlingShares: [number, number, number]; // threat <6, 6-9, >=10
    // --- politics
    supportOthers: number;     // 1: back the side opposing the VP leader in others' fights; 0: stay out
    // --- randomness
    temperature: number;       // 0 = deterministic argmax
}

const SMARTBOT_V2_WEIGHTS: Readonly<SmartBotWeights> = Object.freeze({
    castle: 8,
    stronghold: 1,
    capitalBonus: 4,
    crown: 1.2,
    barrel: 1,
    landRegion: 1,
    seaBase: 0.6,
    seaPerCoast: 0.5,
    seaValueMult: 1,
    expectedEnemyCard: 2,
    attackMargin: 0,
    lossCostPerStrength: 1.2,
    thirdPartySupport: 0.5,
    leaderHunt: 0,
    marchMult: 1,
    threatDefenseWeight: 1,
    supportDefenseWeight: 1,
    cpBase: 1,
    cpMult: 1,
    raidBase: 1.2,
    raidMult: 1,
    captureWeight: 1,
    positionalWeight: 0.8,
    garrisonSafety: 1,
    powerTokenReserve: 1,
    knightValue: 2.4,
    footmanValue: 1.3,
    siegeValue: 2.6,
    shipValue: 0.9,
    shipContestedValue: 1.6,
    bidShares: [0.25, 0.35, 0.6] as [number, number, number],
    wildlingShares: [0.1, 0.2, 0.4] as [number, number, number],
    supportOthers: 1,
    temperature: 0,
});

interface AttackEstimate {
    ours: number;   // our strength before house cards
    theirs: number; // their strength before house cards (garrison, defense order, support)
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** The SmartBot engine, parameterised by weights. */
class SmartBotV2_0Base extends SimpleBot {
    protected readonly w: SmartBotWeights;

    // Static adjacency: region id -> neighbour ids. Borders never change.
    private neighbourIds = new Map<string, string[]>();
    // Enemy threat per region, cached until the game log grows.
    private threatCache: { key: string; map: Map<string, number> } | null = null;

    constructor(weights: Partial<SmartBotWeights> = {}) {
        super();
        this.w = { ...SMARTBOT_V2_WEIGHTS, ...weights };
    }

    // ---------------------------------------------------------------------
    // Board helpers
    // ---------------------------------------------------------------------

    protected nbrs(world: World, region: Region): Region[] {
        let ids = this.neighbourIds.get(region.id);
        if (!ids) {
            ids = world.getNeighbouringRegions(region).map((r) => r.id);
            this.neighbourIds.set(region.id, ids);
        }
        return ids.map((id) => world.regions.get(id));
    }

    protected isCastle(r: Region): boolean {
        return r.castleLevel > 0;
    }

    private isCapitalOf(r: Region, house: House): boolean {
        return r.superControlPowerToken === house;
    }

    /** Intrinsic worth of controlling a region, from `house`'s point of view. */
    protected regionValue(world: World, r: Region, house: House): number {
        if (r.type === land) {
            let v = this.w.landRegion + this.w.crown * r.crownIcons + this.w.barrel * r.supplyIcons;
            if (this.isCastle(r)) v += this.w.castle + (r.castleLevel > 1 ? this.w.stronghold : 0);
            return v;
        }
        const coasts = this.nbrs(world, r).filter(
            (n) => n.type === land && (n.getController() === house || this.isCastle(n))
        ).length;
        return this.w.seaValueMult * (this.w.seaBase + this.w.seaPerCoast * coasts);
    }

    /** What we stand to lose if an enemy takes `r` from us. */
    private stakeOf(world: World, r: Region, house: House): number {
        return this.regionValue(world, r, house) + (this.isCapitalOf(r, house) ? this.w.capitalBonus : 0);
    }

    protected armyStrength(units: Unit[], attackingStructure: boolean): number {
        return _.sum(units.map((u) => u.getCombatStrength(attackingStructure)));
    }

    private canSupportInto(world: World, from: Region, target: Region): boolean {
        // Mirrors ActionGameState.getPossibleSupportingRegions.
        if (from.type === port && world.getAdjacentLandOfPort(from) === target) return false;
        if (target.type === sea && from.type === land) return false;
        return true;
    }

    /**
     * Enemy strength that could hit `r` next action phase: the strongest
     * enemy army that can reach it (marching, including by ship transport),
     * plus half of the other armies that could reach or support it.
     */
    protected threatTo(world: World, r: Region, house: House): number {
        return this.threatMap(world, house).get(r.id) ?? 0;
    }

    private threatMap(world: World, house: House): Map<string, number> {
        const game = world.regions.values[0].game;
        const key = `${house.id}:${game.turn}:${game.ingame.gameLogManager.logs.length}`;
        if (this.threatCache && this.threatCache.key === key) return this.threatCache.map;

        const best = new Map<string, number>();
        const total = new Map<string, number>();
        const add = (id: string, s: number) => {
            best.set(id, Math.max(best.get(id) ?? 0, s));
            total.set(id, (total.get(id) ?? 0) + s);
        };
        for (const src of world.regions.values) {
            if (src.units.size === 0) continue;
            const enemy = src.getController();
            if (!enemy || enemy === house) continue;
            const units = src.units.values;
            const strength = this.armyStrength(units, false) + 0.5 * units.filter((u) => u.type === siegeEngine).length;
            let reach: Region[] = [];
            try {
                reach = world.getReachableRegions(src, enemy, units);
            } catch {
                reach = this.nbrs(world, src);
            }
            const touched = new Set<string>();
            for (const t of reach) { add(t.id, strength); touched.add(t.id); }
            // Adjacent regions it could support an attack into.
            for (const n of this.nbrs(world, src)) {
                if (!touched.has(n.id) && this.canSupportInto(world, src, n)) total.set(n.id, (total.get(n.id) ?? 0) + strength);
            }
        }
        const map = new Map<string, number>();
        for (const [id, t] of total) {
            const b = best.get(id) ?? 0;
            if (b > 0) map.set(id, b + 0.5 * (t - b));
        }
        this.threatCache = { key, map };
        return map;
    }

    /** Probability-ish that an enemy takes `r` if we leave `defense` strength there. */
    private lossRisk(world: World, r: Region, house: House, defense: number): number {
        const threat = this.threatTo(world, r, house);
        if (threat === 0) return 0;
        return sigmoid(1.2 * (threat * this.w.garrisonSafety + this.w.expectedEnemyCard * 0.5 - defense - r.garrison));
    }

    protected availableCards(house: House): HouseCard[] {
        return house.houseCards.values.filter((c) => c.state === HouseCardState.AVAILABLE);
    }

    private avgCardStrength(house: House): number {
        const cards = this.availableCards(house);
        return cards.length ? _.mean(cards.map((c) => c.combatStrength)) : this.w.expectedEnemyCard;
    }

    /** Average of our two strongest available cards: we can't always play the best one. */
    private avgTopCard(house: House): number {
        const top = _.sortBy(this.availableCards(house).map((c) => c.combatStrength), (s) => -s).slice(0, 2);
        return top.length ? _.mean(top) : 0;
    }

    protected vp(ingame: IngameGameState, h: House): number {
        return ingame.game.getVictoryPoints(h);
    }

    private ordersOnBoard(entireGame: EntireGame): BetterMap<Region, Order> | null {
        return entireGame.hasChildGameState(ActionGameState)
            ? entireGame.getChildGameState<ActionGameState>(ActionGameState).ordersOnBoard
            : null;
    }

    /** argmax, or a softmax sample when temperature > 0. */
    protected choose<T>(items: T[], score: (t: T) => number): T | undefined {
        if (items.length === 0) return undefined;
        const scores = items.map(score);
        const T = this.w.temperature;
        if (T <= 0) return items[scores.indexOf(_.max(scores)!)];
        const finite = scores.map((s) => (Number.isFinite(s) ? s : -1e9));
        const m = _.max(finite)!;
        const weights = finite.map((s) => Math.exp((s - m) / T));
        let x = Math.random() * _.sum(weights);
        for (let i = 0; i < items.length; i++) {
            x -= weights[i];
            if (x <= 0) return items[i];
        }
        return items[items.length - 1];
    }

    /**
     * Pre-card strength estimate for `attackers` (from `from`) attacking
     * `target`. With `board` (action phase) revealed orders are used: our
     * march bonus, their defense order, our and the defender's adjacent
     * supports, and a share of third parties' supports for the defender.
     * Without it (planning) we assume a +1 defense order and half our
     * adjacent units as support.
     */
    private estimateAttack(
        world: World, house: House, from: Region, target: Region, attackers: Unit[],
        board: BetterMap<Region, Order> | null, marchBonus: number
    ): AttackEstimate {
        const structure = this.isCastle(target);
        const defender = target.getController();
        let ours = this.armyStrength(attackers, structure) + marchBonus;
        let theirs = target.garrison + this.armyStrength(target.units.values, false);

        if (board) {
            const defOrder = board.tryGet(target, null);
            if (defOrder && defOrder.type instanceof DefenseOrderType) theirs += defOrder.type.defenseModifier;
        } else if (defender && target.units.size > 0) {
            theirs += 1;
        }

        for (const n of this.nbrs(world, target)) {
            if (n === from || n.units.size === 0 || !this.canSupportInto(world, n, target)) continue;
            const c = n.getController();
            if (board) {
                const o = board.tryGet(n, null);
                if (!o || !(o.type instanceof SupportOrderType || o.type instanceof RaidSupportOrderType)) continue;
                const s = this.armyStrength(n.units.values, structure && c === house) + o.type.supportModifier;
                if (c === house) ours += s;
                else if (c === defender) theirs += s;
                else theirs += this.w.thirdPartySupport * s;
            } else if (c === house) {
                ours += 0.5 * this.armyStrength(n.units.values, structure);
            }
        }
        return { ours, theirs };
    }

    /** Expected value of an attack given pre-card strengths. -Infinity if too risky. */
    private attackValue(world: World, house: House, target: Region, est: AttackEstimate, attackers: Unit[]): number {
        const defender = target.getController();
        const ourCard = this.avgTopCard(house);
        const theirCard = defender ? this.avgCardStrength(defender) : 0;
        const margin = est.ours + ourCard - (est.theirs + theirCard);
        if (margin < this.w.attackMargin) return -Infinity;
        const pWin = sigmoid(1.2 * (margin + 0.5));
        let gain = this.regionValue(world, target, house) + (defender ? 1 : 0);
        if (defender && this.w.leaderHunt) {
            const ingame = target.game.ingame;
            const field = _.mean(ingame.game.houses.values.filter((h) => h !== defender).map((h) => this.vp(ingame, h)));
            gain += this.w.leaderHunt * Math.max(0, this.vp(ingame, defender) - field);
        }
        const loss = this.w.lossCostPerStrength * this.armyStrength(attackers, false) * 0.5;
        return pWin * gain - (1 - pWin) * loss;
    }

    // ---------------------------------------------------------------------
    // Planning: order placement
    // ---------------------------------------------------------------------

    /**
     * Scores every (region, order) pair and fills regions greedily, best pair
     * first, re-querying the engine's available orders after each placement
     * (that handles star-order limits and planning restrictions).
     *
     * March       = best attack/capture reachable from the region.
     * Support     = next to a target one of our planned marches will hit, or
     *               next to one of our at-risk castles.
     * Defense     = what we stand to lose here x the risk of losing it.
     * Consolidate = power tokens (1 + crowns), less if threatened.
     * Raid        = enemy regions adjacent.
     */
    protected placeOrders(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const house = ingame.players.get(botUser).house;
        const state = entireGame.getChildGameState<PlaceOrdersGameState>(PlaceOrdersGameState);
        const world = ingame.world;
        const restrictions = state.planningGameState.planningRestrictions;
        const w = this.w;

        const regions = state.getPossibleRegionsForOrders(house).filter((r) => !state.placedOrders.has(r));

        const marchPlan = new Map<Region, { value: number; target: Region | null; attack: boolean }>();
        for (const r of regions) marchPlan.set(r, this.planMarch(world, house, r));

        const marchCount = state.getAvailableOrders(house).filter((o) => o.type instanceof MarchOrderType).length;
        const plannedTargets = new Set<Region>(
            _.sortBy(regions.filter((r) => marchPlan.get(r)!.value > 0), (r) => -marchPlan.get(r)!.value)
                .slice(0, marchCount)
                .filter((r) => marchPlan.get(r)!.attack)
                .map((r) => marchPlan.get(r)!.target!)
        );

        // Risk of losing each of our regions if left with its current units.
        const own = new Map(regions.map((r) => [r, this.armyStrength(r.units.values, false)]));
        const risk = new Map(regions.map((r) => [r, this.lossRisk(world, r, house, own.get(r)!)]));
        const stake = new Map(regions.map((r) => [r, this.stakeOf(world, r, house)]));
        // Our castles (with or without units) that are at risk, for defensive support.
        const atRiskCastles = world.regions.values.filter((r) =>
            this.isCastle(r) && r.getController() === house &&
            this.lossRisk(world, r, house, this.armyStrength(r.units.values, false)) > 0.3
        );

        const scoreOf = (r: Region, o: Order): number => {
            const t = o.type;
            const plan = marchPlan.get(r)!;
            const rk = risk.get(r)!;
            if (t instanceof MarchOrderType) {
                if (plan.value <= 0) return -1;
                // Marching out of an at-risk castle costs part of what's at stake.
                const leaveCost = this.isCastle(r) ? 0.3 * rk * stake.get(r)! : 0;
                return w.marchMult * plan.value - leaveCost + (plan.attack ? 1.5 * t.attackModifier : 0.1 * t.attackModifier);
            }
            if (t instanceof SupportOrderType || t instanceof RaidSupportOrderType) {
                const offense = this.nbrs(world, r).some((n) => plannedTargets.has(n) && this.canSupportInto(world, r, n))
                    ? 2 + own.get(r)! + t.supportModifier : 0;
                const defense = _.sum(atRiskCastles
                    .filter((c) => c !== r && this.nbrs(world, c).includes(r) && this.canSupportInto(world, r, c))
                    .map((c) => 0.4 * this.stakeOf(world, c, house) * this.lossRisk(world, c, house, this.armyStrength(c.units.values, false))));
                const v = Math.max(offense, w.supportDefenseWeight * defense * (own.get(r)! + t.supportModifier > 0 ? 1 : 0.3));
                return v > 0 ? v : (this.threatTo(world, r, house) > 0 ? 0.3 : 0.05);
            }
            if (t instanceof DefenseOrderType) {
                if (rk === 0) return 0;
                const withOrder = this.lossRisk(world, r, house, own.get(r)! + t.defenseModifier);
                return w.threatDefenseWeight * stake.get(r)! * (rk - withOrder + 0.25 * rk);
            }
            if (t instanceof ConsolidatePowerOrderType) {
                if (r.type !== land) return 0.1;
                return w.cpMult * (w.cpBase + r.crownIcons) * (1 - 0.5 * rk) + (t.starred ? 0.3 : 0);
            }
            if (t instanceof RaidOrderType) {
                const enemies = this.nbrs(world, r).filter((n) => {
                    if (n.units.size === 0) return false;
                    const c = n.getController();
                    return c && c !== house && (r.type === land ? n.type === land : true);
                }).length;
                return enemies > 0 ? w.raidMult * (w.raidBase + 0.2 * enemies) + (t.starred ? 0.2 : 0) : 0;
            }
            return 0;
        };

        const remaining = new Set(regions);
        while (remaining.size > 0) {
            const available = state.getAvailableOrders(house);
            if (available.length === 0) break;
            const pairs: { r: Region; o: Order; s: number }[] = [];
            for (const r of remaining) {
                for (const o of available) {
                    if (!state.game.isOrderRestricted(r, o, restrictions, true)) pairs.push({ r, o, s: scoreOf(r, o) });
                }
            }
            // Nothing unrestricted left: the engine lets us place a restricted one.
            const best = this.choose(pairs, (p) => p.s) ?? { r: [...remaining][0], o: available[0], s: 0 };
            entireGame.onClientMessage(botUser, { type: "place-order", regionId: best.r.id, orderId: best.o.id });
            remaining.delete(best.r);
        }

        entireGame.onClientMessage(botUser, { type: "ready" });
        return true;
    }

    /** Planning-phase march evaluation for a region's whole army. */
    private planMarch(world: World, house: House, r: Region): { value: number; target: Region | null; attack: boolean } {
        const units = r.units.values;
        let best = { value: 0, target: null as Region | null, attack: false };
        if (units.length === 0) return best;
        let reachable: Region[];
        try {
            reachable = world.getReachableRegions(r, house, units);
        } catch {
            return best;
        }
        for (const t of reachable) {
            const c = t.getController();
            if (c === house) continue;
            const isAttack = c !== null ? t.units.size > 0 || t.garrison > 0 : t.garrison > 0;
            const value = isAttack
                ? this.attackValue(world, house, t, this.estimateAttack(world, house, r, t, units, null, 0.5), units)
                : this.w.captureWeight * this.regionValue(world, t, house);
            if (value > best.value) best = { value, target: t, attack: isAttack };
        }
        if (best.value <= 0 && units.some((u) => u.type !== ship) && this.threatTo(world, r, house) === 0) {
            best = { value: 0.4 * this.w.positionalWeight, target: null, attack: false };
        }
        return best;
    }

    // ---------------------------------------------------------------------
    // Action phase: marches
    // ---------------------------------------------------------------------

    /**
     * Resolves whichever of our march orders has the most valuable plan:
     *   1. home garrison: castles keep enough units to cover the threat
     *      against them, valued against what the attack would gain;
     *   2. at most one attack with the units that can go;
     *   3. spare units capture empty uncontrolled regions, one unit each;
     *   4. otherwise, an idle army steps toward the nearest region worth taking.
     * The final move set is re-validated with the engine's areValidMoves.
     */
    protected resolveSingleMarchOrder(entireGame: EntireGame, botUser: User): boolean {
        const state = entireGame.getChildGameState<ResolveSingleMarchOrderGameState>(ResolveSingleMarchOrderGameState);
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;

        const house = state.house;
        const world = ingame.world;
        const board = state.actionGameState.ordersOnBoard;
        const startingRegions = state.getRegionsWithMarchOrder();
        if (startingRegions.length === 0) return false;

        const plans = startingRegions.map((r) => ({ r, ...this.buildMarch(state, world, house, r, board) }));
        const chosen = this.choose(plans, (p) => p.value)!;

        let moves = chosen.moves;
        while (moves.length > 0 && !state.areValidMoves(chosen.r, moves)) moves = moves.slice(0, -1);

        const movedCount = _.sum(moves.map(([, us]) => us.length));
        const leaving = movedCount > 0 && movedCount === chosen.r.units.size;
        const worthHolding = this.isCastle(chosen.r) || chosen.r.crownIcons > 0 || chosen.r.supplyIcons > 0;
        const reserve = this.w.powerTokenReserve;
        const wantToken = leaving
            && house.powerTokens > reserve
            && (worthHolding || house.powerTokens > reserve + 3)
            && state.canLeavePowerToken(chosen.r, new BetterMap(moves)).success;

        entireGame.onClientMessage(botUser, {
            type: "resolve-march-order",
            startingRegionId: chosen.r.id,
            moves: moves.map(([t, us]) => [t.id, us.map((u) => u.id)] as [string, number[]]),
            leavePowerToken: wantToken,
        });
        return true;
    }

    /** Units to keep at home so the region's loss risk stays acceptable; [] if none needed. */
    private garrisonFor(world: World, from: Region, house: House, units: Unit[]): Unit[] {
        if (!this.isCastle(from) && !(from.crownIcons > 0 && this.threatTo(world, from, house) > 0)) return [];
        if (this.threatTo(world, from, house) === 0) return [];
        const keep: Unit[] = [];
        // Weakest-first keeps the cheap units home and sends the strong ones out.
        for (const u of _.sortBy(units, (u) => u.getCombatStrength(false))) {
            if (this.lossRisk(world, from, house, this.armyStrength(keep, false)) < 0.35) break;
            keep.push(u);
        }
        return keep;
    }

    private buildMarch(
        state: ResolveSingleMarchOrderGameState, world: World, house: House, from: Region,
        board: BetterMap<Region, Order>
    ): { value: number; moves: [Region, Unit[]][] } {
        const units = state.getValidMarchUnits(from);
        if (units.length === 0) return { value: 0, moves: [] };
        const order = board.tryGet(from, null);
        const marchBonus = order && order.type instanceof MarchOrderType ? order.type.attackModifier : 0;
        const stake = this.stakeOf(world, from, house);
        const homeRisk = (left: Unit[]) => this.lossRisk(world, from, house, this.armyStrength(left, false));

        const garrison = this.garrisonFor(world, from, house, units);
        const mobile = units.filter((u) => !garrison.includes(u));

        // 1+2. Best attack, either with only the mobile units (home stays covered)
        //      or with everything (home exposed): compare net of home risk.
        type Option = { t: Region; army: Unit[]; v: number };
        const options: Option[] = [];
        const armies = _.uniqBy([mobile, units].filter((a) => a.length > 0), (a) => a.length);
        for (const army of armies) {
            const left = units.filter((u) => !army.includes(u));
            const exposure = (this.isCastle(from) || from.crownIcons > 0) ? (homeRisk(left) - homeRisk(units)) * stake : 0;
            for (const t of state.getValidTargetRegions(from, [], army)) {
                if (!state.doesMoveTriggerAttack(t)) continue;
                const v = this.w.marchMult * this.attackValue(world, house, t, this.estimateAttack(world, house, from, t, army, board, marchBonus), army) - exposure;
                if (v > 0) options.push({ t, army, v });
            }
        }
        const moves: [Region, Unit[]][] = [];
        let value = 0;
        const attack = this.choose(options, (o) => o.v);
        if (attack) {
            moves.push([attack.t, attack.army]);
            value += attack.v;
        }

        // 3. Captures of empty, uncontrolled regions with single units, never
        //    eating into the garrison.
        let spare = mobile.filter((u) => !(attack && attack.army.includes(u)));
        for (;;) {
            if (spare.length === 0) break;
            let best: { t: Region; u: Unit; v: number } | null = null;
            for (const u of _.sortBy(spare, (u) => u.getCombatStrength(false))) {
                for (const t of state.getValidTargetRegions(from, moves, [u])) {
                    if (state.doesMoveTriggerAttack(t) || t.getController() === house) continue;
                    const v = this.w.captureWeight * this.regionValue(world, t, house) - (this.threatTo(world, t, house) > 0 ? 0.5 : 0);
                    if (v > 0 && (!best || v > best.v)) best = { t, u, v };
                }
                if (best) break; // the weakest unit that can capture something does so
            }
            if (!best) break;
            moves.push([best.t, [best.u]]);
            value += best.v;
            spare = spare.filter((u) => u !== best!.u);
        }

        // 4. Idle army: step toward the closest attractive region.
        if (moves.length === 0 && spare.length > 0 && !this.isCastle(from)) {
            const step = this.positionalStep(state, world, house, from, spare);
            if (step) {
                moves.push([step.t, spare]);
                value += step.v;
            }
        }
        return { value, moves };
    }

    /** Move toward the nearest uncontrolled castle (or uncontrolled sea, for ships) without fighting. */
    private positionalStep(
        state: ResolveSingleMarchOrderGameState, world: World, house: House, from: Region, army: Unit[]
    ): { t: Region; v: number } | null {
        if (this.w.positionalWeight <= 0) return null;
        const kind = army[0].type.walksOn;
        if (!army.every((u) => u.type.walksOn === kind)) return null;
        const goals = world.regions.values.filter((r) =>
            r.type.kind === kind && r.getController() !== house && (kind === RegionKind.SEA || this.isCastle(r))
        );
        if (goals.length === 0) return null;
        const nearest = (start: Region) => {
            const d = this.bfs(world, start, kind);
            return _.min(goals.map((g) => d.get(g.id) ?? 99))!;
        };
        const hereBest = nearest(from);
        let best: { t: Region; v: number } | null = null;
        for (const t of state.getValidTargetRegions(from, [], army)) {
            if (state.doesMoveTriggerAttack(t)) continue;
            const tBest = nearest(t);
            if (tBest >= hereBest) continue;
            const danger = this.threatTo(world, t, house) > this.armyStrength(army, false) + 1 ? 1 : 0;
            const v = this.w.positionalWeight * (hereBest - tBest) - danger;
            if (v > 0 && (!best || v > best.v)) best = { t, v };
        }
        return best;
    }

    private bfs(world: World, start: Region, kind: RegionKind): Map<string, number> {
        const dist = new Map<string, number>([[start.id, 0]]);
        let frontier = [start];
        let d = 0;
        while (frontier.length && d < 8) {
            const next: Region[] = [];
            for (const r of frontier) {
                for (const n of this.nbrs(world, r)) {
                    if (dist.has(n.id) || n.type.kind !== kind) continue;
                    dist.set(n.id, d + 1);
                    next.push(n);
                }
            }
            frontier = next;
            d++;
        }
        return dist;
    }

    // ---------------------------------------------------------------------
    // Combat
    // ---------------------------------------------------------------------

    private isCombatant(combat: CombatGameState, house: House): boolean {
        return combat.attacker === house || combat.defender === house;
    }

    /**
     * Pick the cheapest card that wins even against the opponent's best
     * available card; failing that, the cheapest that wins against their
     * average card; failing that, throw the weakest card and save the good
     * ones. Defending our capital, play to win if any card can. Ties go to
     * whoever is higher on Fiefdoms.
     */
    protected chooseHouseCard(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ChooseHouseCardGameState>(ChooseHouseCardGameState);
        const player = ingame.players.get(botUser);
        const commanded = state.combatGameState.getCommandedHouseInCombat(player.house);
        if (!commanded || state.houseCards.has(commanded)) return false;
        const cards = state.getChoosableCards(commanded);
        if (cards.length === 0) return false;

        const combat = state.combatGameState;
        const enemy = combat.getEnemy(commanded);
        // No cards are chosen yet, so these are the exact pre-card totals.
        const ours = combat.getTotalCombatStrength(commanded);
        const theirs = combat.getTotalCombatStrength(enemy);
        const theirCards = this.availableCards(enemy).map((c) => c.combatStrength);
        const theirMax = theirCards.length ? _.max(theirCards)! : 0;
        const theirAvg = theirCards.length ? _.mean(theirCards) : 0;
        const winsTie = ingame.game.isAheadInTrack(ingame.game.fiefdomsTrack, commanded, enemy);
        const beats = (total: number, vs: number) => total > vs || (total === vs && winsTie);

        const sorted = _.sortBy(cards, (c) => c.combatStrength);
        const defendingCapital = combat.defender === commanded && this.isCapitalOf(combat.defendingRegion, commanded);
        const card =
            sorted.find((c) => beats(ours + c.combatStrength, theirs + theirMax)) ??
            sorted.find((c) => beats(ours + c.combatStrength, theirs + theirAvg)) ??
            (defendingCapital ? sorted.find((c) => beats(ours + c.combatStrength, theirs + _.min(theirCards)!)) : undefined) ??
            sorted[0];

        entireGame.onClientMessage(botUser, { type: "choose-house-card", houseCardId: card.id, dontSkipVsbQuestion: false });
        return true;
    }

    /**
     * Support ourselves when fighting. In other houses' fights (if
     * supportOthers), back the side opposing the combatant with more victory
     * points when that one is at least level with us; otherwise stay out.
     */
    protected declareSupport(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<DeclareSupportGameState>(DeclareSupportGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        const combat = state.combatGameState;
        const me = state.house;

        let supported: House | null = this.isCombatant(combat, me) ? me : null;
        if (!supported && this.w.supportOthers > 0 && !combat.isRestrictedToHimself(me)) {
            const a = combat.attacker, d = combat.defender;
            const [leader, other] = this.vp(ingame, a) >= this.vp(ingame, d) ? [a, d] : [d, a];
            if (this.vp(ingame, leader) >= this.vp(ingame, me) && this.vp(ingame, leader) > this.vp(ingame, other)) {
                supported = other;
            }
        }
        entireGame.onClientMessage(botUser, { type: "declare-support", supportedHouseId: supported ? supported.id : null });
        return true;
    }

    /** Use the blade only when +1 flips the result. */
    protected useValyrianSteelBlade(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<UseValyrianSteelBladeGameState>(UseValyrianSteelBladeGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        const combat = state.combatGameState;
        const me = state.house;
        let use = false;
        if (this.isCombatant(combat, me)) {
            const enemy = combat.getEnemy(me);
            const ours = combat.getTotalCombatStrength(me);
            const theirs = combat.getTotalCombatStrength(enemy);
            const winsTie = ingame.game.isAheadInTrack(ingame.game.fiefdomsTrack, me, enemy);
            const wins = (t: number) => t > theirs || (t === theirs && winsTie);
            use = !wins(ours) && wins(ours + 1);
        }
        entireGame.onClientMessage(botUser, { type: "use-valyrian-steel-blade", use });
        return true;
    }

    /**
     * Generic "pick a house card" prompt: our replacement card (Aeron,
     * Tyrion) or an opponent card to discard (Patchface). The strongest card
     * is the right pick in each case.
     */
    protected selectHouseCard(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectHouseCardGameState<any>>(SelectHouseCardGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        if (state.houseCards.length === 0) return false;
        const card: HouseCard = _.maxBy(state.houseCards as HouseCard[], (c) => c.combatStrength)!;
        entireGame.onClientMessage(botUser, { type: "select-house-card", houseCard: card.id });
        return true;
    }

    // ---------------------------------------------------------------------
    // Raids, order removal
    // ---------------------------------------------------------------------

    /** Raid the most damaging reachable enemy order. */
    protected resolveSingleRaidOrder(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ResolveSingleRaidOrderGameState>(ResolveSingleRaidOrderGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        const raids = state.resolveRaidOrderGameState.getRegionsWithRaidOrderOfHouse(state.house);
        if (raids.length === 0) return false;
        const board = state.resolveRaidOrderGameState.actionGameState.ordersOnBoard;

        let best: { from: Region; to: Region | null; s: number } = { from: raids[0][0], to: null, s: -1 };
        for (const [from, ot] of raids) {
            for (const to of state.getRaidableRegions(from, ot)) {
                const s = this.orderThreatScore(ingame, board.tryGet(to, null), to, state.house);
                if (s > best.s) best = { from, to, s };
            }
        }
        entireGame.onClientMessage(botUser, {
            type: "resolve-raid", orderRegionId: best.from.id, targetRegionId: best.to ? best.to.id : null,
        });
        return true;
    }

    /** How much removing this order hurts its owner / helps us. */
    private orderThreatScore(ingame: IngameGameState, order: Order | null, region: Region, me: House): number {
        if (!order) return 0;
        const t = order.type;
        const nearUs = this.nbrs(ingame.world, region).some((n) => n.units.size > 0 && n.getController() === me);
        const owner = region.getController();
        let s = 1;
        if (t instanceof ConsolidatePowerOrderType) s = 3 + region.crownIcons;
        else if (t instanceof SupportOrderType || t instanceof RaidSupportOrderType) s = nearUs ? 3.5 : 2.5;
        else if (t instanceof MarchOrderType) s = nearUs ? 4 : 2;
        else if (t instanceof DefenseOrderType) s = nearUs ? 2.5 : 1.5;
        else if (t instanceof RaidOrderType) s = 1.5;
        return s + (owner ? 0.3 * this.vp(ingame, owner) : 0) + (t.starred ? 0.5 : 0);
    }

    /** Remove opponent orders (Cersei, Queen of Thorns): the most dangerous ones. */
    protected selectOrders(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectOrdersGameState<any>>(SelectOrdersGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        const board = this.ordersOnBoard(entireGame);
        const chosen = _.sortBy(state.possibleRegions as Region[], (r) =>
            -this.orderThreatScore(ingame, board ? board.tryGet(r, null) : null, r, state.house)
        ).slice(0, state.count);
        entireGame.onClientMessage(botUser, { type: "select-orders", regions: chosen.map((r) => r.id) });
        return true;
    }

    // ---------------------------------------------------------------------
    // Westeros: bidding, ties, mustering, choices
    // ---------------------------------------------------------------------

    /**
     * Clash of Kings: spend a share of current tokens per track (bidShares);
     * always bid at least 1 if we can so zero-bidders never beat us for free.
     * Wildlings: chip in more as the threat grows (wildlingShares).
     */
    protected bid(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<BiddingGameState<any>>(BiddingGameState);
        const player = ingame.players.get(botUser);
        if (!state.participatingHouses.includes(player.house)) return false;
        const P = player.house.powerTokens;
        let share: number;
        if (state.parentGameState instanceof ClashOfKingsGameState) {
            share = this.w.bidShares[state.parentGameState.currentTrackI] ?? 0.3;
        } else {
            const threat = ingame.game.wildlingStrength;
            share = this.w.wildlingShares[threat >= 10 ? 2 : threat >= 6 ? 1 : 0];
        }
        const bid = P > 0 ? Math.min(P, Math.max(1, Math.floor(P * share))) : 0;
        entireGame.onClientMessage(botUser, { type: "bid", powerTokens: bid });
        return true;
    }

    /** When deciding ties: ourselves first, then rivals with fewer victory points. */
    protected resolveTies(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ResolveTiesGameState>(ResolveTiesGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.decider) !== player) return false;
        const resolvedTies = state.getTiesToResolve().map((tie) => {
            const others = _.sortBy(tie.houses.filter((h) => h !== player.house), (h) => this.vp(ingame, h));
            const ordered = tie.houses.includes(player.house) ? [player.house, ...others] : others;
            return ordered.map((h) => h.id);
        });
        entireGame.onClientMessage(botUser, { type: "resolve-ties", resolvedTies });
        return true;
    }

    /**
     * Mustering: repeatedly take the best value-per-point recruitment, most
     * threatened castles first. Siege engines only next to a castle we could
     * attack; ships valued more where a sea is contested.
     */
    protected playerMustering(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<PlayerMusteringGameState>(PlayerMusteringGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        const house = state.house;
        const world = ingame.world;
        const w = this.w;

        const allowed = state.regions;
        if (allowed.length === 0) {
            entireGame.onClientMessage(botUser, { type: "muster", units: [] });
            return true;
        }
        const singleRegion = state.type === 1 || state.type === 2 || state.type === 3;
        const musterings = new BetterMap<Region, any[]>();

        const ruleScore = (target: Region, rule: any): number => {
            const to = rule.to;
            let v = 0;
            if (to === knight) v = rule.from ? w.knightValue - w.footmanValue + 0.2 : w.knightValue;
            else if (to === footman) v = w.footmanValue;
            else if (to === siegeEngine) {
                const nearCastle = this.nbrs(world, target).some(
                    (n) => n.type === land && this.isCastle(n) && n.getController() !== house
                );
                v = nearCastle ? w.siegeValue : 0.2;
            } else if (to === ship) {
                const contested = target.units.values.some((u) => u.allegiance !== house) ||
                    this.nbrs(world, target).some((n) => n.type !== land && n.units.values.some((u) => u.allegiance !== house));
                v = contested ? w.shipContestedValue : w.shipValue;
            }
            v += 0.15 * this.threatTo(world, target, house);
            return v / Math.max(1, rule.cost);
        };

        const fill = (origin: Region): number => {
            const list: any[] = [];
            musterings.set(origin, list);
            let total = 0;
            // Hard cap (a stronghold has 2 points): never spin if the engine disagrees with us.
            for (let guard = 0; guard < 6; guard++) {
                const options: { region: Region; rule: any; s: number }[] = [];
                for (const g of state.getValidMusteringRules(origin, musterings)) {
                    for (const rule of g.rules) {
                        const s = ruleScore(g.region, rule);
                        if (s > 0.3) options.push({ region: g.region, rule, s });
                    }
                }
                const best = this.choose(options, (o) => o.s);
                if (!best) break;
                list.push({ from: best.rule.from, to: best.rule.to, region: best.region });
                // BetterMap's backing map is a MobX observable: set() stores an
                // observable copy, so mutating `list` alone is invisible to it.
                musterings.set(origin, [...list]);
                total += best.s;
            }
            return total;
        };

        if (singleRegion) {
            let bestRegion: Region | null = null;
            let bestScore = 0;
            for (const r of allowed) {
                const s = fill(r);
                musterings.delete(r);
                if (s > bestScore) { bestScore = s; bestRegion = r; }
            }
            if (bestRegion) fill(bestRegion);
        } else {
            for (const r of _.sortBy(allowed, (r) => -this.threatTo(world, r, house))) fill(r);
        }

        const units: [string, { from: number | null; to: string; region: string }[]][] = musterings.entries
            .filter(([, recs]) => recs.length > 0)
            .map(([origin, recs]) => [
                origin.id,
                recs.map((m) => ({ from: m.from ? m.from.id : null, to: m.to.id, region: m.region.id })),
            ]);
        entireGame.onClientMessage(botUser, { type: "muster", units });
        return true;
    }

    /** Remove the least valuable units: weakest, away from castles and threats. */
    protected reconcileArmies(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<PlayerReconcileArmiesGameState>(PlayerReconcileArmiesGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        const world = ingame.world;

        let removed = new BetterMap<Region, Unit[]>();
        for (const unit of _.sortBy(state.getAllArmyUnitsOfHouse(state.house), (u) => this.unitKeepValue(world, u))) {
            if (state.isEnoughToReconcile(removed)) break;
            removed.set(unit.region, [...removed.tryGet(unit.region, []), unit]);
        }
        if (!state.isEnoughToReconcile(removed)) return super.reconcileArmies(entireGame, botUser);

        // Put back whatever isn't needed, most valuable first.
        for (const unit of _.sortBy(_.flatten(removed.values), (u) => -this.unitKeepValue(world, u))) {
            const candidate = new BetterMap(removed.entries);
            const rest = candidate.get(unit.region).filter((u) => u !== unit);
            if (rest.length) candidate.set(unit.region, rest);
            else candidate.delete(unit.region);
            if (state.isEnoughToReconcile(candidate)) removed = candidate;
        }
        entireGame.onClientMessage(botUser, {
            type: "reconcile-armies",
            unitsToRemove: removed.entries.map(([r, us]) => [r.id, us.map((u) => u.id)]),
        });
        return true;
    }

    private unitKeepValue(world: World, u: Unit): number {
        const r = u.region;
        return u.getCombatStrength(true) + (u.type === siegeEngine ? 0.5 : 0)
            + (this.isCastle(r) ? 2 : 0) + (this.isCapitalOf(r, u.allegiance) ? 1.5 : 0)
            + (r.units.size === 1 ? 1.5 : 0) + 0.3 * this.threatTo(world, r, u.allegiance);
    }

    /** Unit prompts: wildling penalties / casualties give up the least valuable; Renly upgrades the most useful. */
    protected selectUnits(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectUnitsGameState<any>>(SelectUnitsGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;

        const parentName = (state.parentGameState as any)?.constructor?.name ?? "";
        const sign = parentName.startsWith("RenlyBaratheon") ? -1 : 1;
        const cost = (u: Unit) => sign * this.unitKeepValue(ingame.world, u);
        const possible = state.possibleUnits as Unit[];
        const needed = Math.min(state.count, possible.length);

        let chosen: Unit[];
        if (state.selectedUnitsMustBeOfSameRegion) {
            // All picks from one region: the region whose cheapest `needed` units cost least.
            const groups = _.groupBy(possible, (u) => u.region.id);
            const options = Object.values(groups)
                .filter((us) => us.length >= needed)
                .map((us) => _.sortBy(us, cost).slice(0, needed));
            chosen = options.length
                ? _.minBy(options, (us) => _.sum(us.map(cost)))!
                : _.sortBy(_.maxBy(Object.values(groups), (us) => us.length)!, cost).slice(0, needed);
        } else {
            chosen = _.sortBy(possible, cost).slice(0, needed);
        }
        const byRegion = new Map<string, number[]>();
        for (const u of chosen) byRegion.set(u.region.id, [...(byRegion.get(u.region.id) ?? []), u.id]);
        entireGame.onClientMessage(botUser, { type: "select-units", units: [...byRegion.entries()] });
        return true;
    }

    /** Retreats: fewest casualties, then our castles, then safety. Other prompts: most valuable region. */
    protected selectRegion(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectRegionGameState<any>>(SelectRegionGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        if (state.regions.length === 0) return false;
        const world = ingame.world;
        const house = state.house;
        const parent = state.parentGameState;

        const score = parent instanceof ResolveRetreatGameState
            ? (r: Region) => -10 * parent.getCasualtiesOfRetreatRegion(r)
                + (this.isCastle(r) && r.getController() === house ? 2 : 0)
                - 0.5 * this.threatTo(world, r, house) + 0.3 * r.units.size
            : (r: Region) => this.regionValue(world, r, house);
        const chosen = _.maxBy(state.regions as Region[], score)!;
        entireGame.onClientMessage(botUser, { type: "select-region", region: chosen.id });
        return true;
    }

    /** Context-dependent multiple choice, recognised by the parent state. */
    protected simpleChoice(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SimpleChoiceGameState>(SimpleChoiceGameState);
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        if (state.choices.length === 0) return false;

        const choice = this.pickChoice(entireGame, ingame, state, state.house);
        entireGame.onClientMessage(botUser, {
            type: "choose-choice",
            choice: choice >= 0 && choice < state.choices.length ? choice : 0,
        });
        return true;
    }

    private pickChoice(entireGame: EntireGame, ingame: IngameGameState, state: SimpleChoiceGameState, me: House): number {
        const parentName = (state.parentGameState as any)?.constructor?.name ?? "";
        const choices = state.choices;
        const idx = (label: string) => choices.findIndex((c) => c.toLowerCase().startsWith(label.toLowerCase()));
        const game = ingame.game;
        const others = game.houses.values.filter((h) => h !== me);
        const avg = (f: (h: House) => number) => _.mean(others.map(f));

        switch (parentName) {
            case "AThroneOfBladesGameState": {
                const pts = (h: House) => _.sum(ingame.world.getControlledRegions(h).map((r) => r.castleLevel));
                if (pts(me) > avg(pts)) return idx("Mustering");
                if (game.getControlledSupplyIcons(me) > avg((h) => game.getControlledSupplyIcons(h))) return idx("Supply");
                return idx("Nothing");
            }
            case "DarkWingsDarkWordsGameState": {
                if (me.powerTokens > avg((h) => h.powerTokens)) return idx("Clash");
                const crowns = (h: House) => _.sum(ingame.world.getControlledRegions(h).map((r) => r.crownIcons));
                if (crowns(me) >= avg(crowns)) return idx("Game of Thrones");
                return idx("Nothing");
            }
            case "PutToTheSwordGameState":
                // Attackers deny defense orders; cautious players deny march +1.
                return this.w.attackMargin > 0.5 ? idx("No March") : idx("No Defense");
            case "AeronDamphairAbilityGameState":
                return idx("Ignore"); // costs 2 power for an unknown swap
            case "TakeControlOfEnemyPortGameState":
                return choices.length - 1; // take as many ships as allowed
            case "DoranMartellAbilityGameState": {
                const combat = entireGame.hasChildGameState(CombatGameState)
                    ? entireGame.getChildGameState<CombatGameState>(CombatGameState) : null;
                if (!combat) return 0;
                const enemy = combat.getEnemy(me);
                const pos = [game.ironThroneTrack, game.fiefdomsTrack, game.kingsCourtTrack].map((t) => t.indexOf(enemy));
                return pos.indexOf(_.min(pos)!); // knock them down where they're highest
            }
            case "WildlingsAttackGameState": {
                // Iron Throne holder picks which lowest bidder suffers: never us, prefer the leader.
                const candidates = choices
                    .map((c, i) => ({ h: game.houses.values.find((h) => h.name === c) ?? null, i }))
                    .filter(({ h }) => h && h !== me);
                if (candidates.length === 0) return 0;
                return _.maxBy(candidates, ({ h }) => this.vp(ingame, h!))!.i;
            }
            case "PreemptiveRaidWildlingVictoryGameState":
                return ingame.world.getUnitsOfHouse(me).length >= 7 ? idx("Destroy") : idx("Reduce");
            case "AKingBeyondTheWallWildlingVictoryGameState":
            case "AKingBeyondTheWallNightsWatchVictoryGameState": {
                // Losing: drop on the track where we're already worst. Winning: climb where we're worst.
                const tracks: [string, House[]][] = [
                    ["Iron Throne", game.ironThroneTrack], ["Fiefdoms", game.fiefdomsTrack], ["King's Court", game.kingsCourtTrack],
                ];
                const options = tracks.map(([n, t]) => ({ i: idx(n), pos: t.indexOf(me) })).filter((o) => o.i >= 0);
                return options.length ? _.maxBy(options, (o) => o.pos)!.i : 0;
            }
            default:
                // Remaining house-card abilities (Tyrion, Patchface, Cersei, ...) are "Activate | Ignore".
                return idx("Activate") >= 0 ? idx("Activate") : 0;
        }
    }
}

/** SmartBot v2.0 with its default weights: the frozen baseline. */
export default class SmartBotV2_0 extends SmartBotV2_0Base {
    constructor() {
        super(SMARTBOT_V2_WEIGHTS);
    }
}
