// src/server/bot/SmartBot.ts
//
// SmartBot: rule-based heuristic bot, the baseline for RL / self-play bots to
// be measured against. The themed variants in smartBotVariants.ts share this
// engine.
//
// Versioning: SMARTBOT_VERSION names the behaviour in this file, and each
// released version gets a git tag (smartbot-vX.Y). The previous release is
// kept as a frozen standalone copy (SmartBotV2_0.ts) to measure against.
//
// v2.1 (naval + orders): covered home seas hold ships on Support; front seas
// Raid/Support/attack only with confidence; ports only Support or March; no
// ineffective orders (sea Consolidate Power, Raids with nothing to raid) unless
// forced; starred Consolidate Power in raid-safe castles, used to muster;
// siege engines are a mid/late-game buy.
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
import ResolveSingleConsolidatePowerGameState from "../../common/ingame-game-state/action-game-state/resolve-consolidate-power-game-state/resolve-single-consolidate-power-game-state/ResolveSingleConsolidatePowerGameState";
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
import UnitType from "../../common/ingame-game-state/game-data-structure/UnitType";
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

export const SMARTBOT_VERSION = "2.1";

/** Every tunable knob of the SmartBot engine. Variants override a subset. */
export interface SmartBotWeights {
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
    starMusterValue: number;     // per mustering point, for a starred CP in a raid-safe castle
    coveredSupportBase: number;  // Support value of ships in a covered home sea
    uselessOrderPenalty: number; // score for orders that can't do anything (placed last, if forced)
    // --- marching
    navalAttackMargin: number; // extra margin required to attack enemy ships
    captureWeight: number;     // multiplier on taking empty regions
    positionalWeight: number;  // value of moving an idle army toward targets
    garrisonSafety: number;    // home garrison needed = threat * this
    powerTokenReserve: number; // never leave power tokens below this many
    // --- mustering (value per point)
    knightValue: number;
    footmanValue: number;
    siegeValue: number;        // only next to a castle we could attack
    siegeEarlyMult: number;    // multiplier on siegeValue in rounds 1-3
    siegeMidMult: number;      // multiplier on siegeValue in rounds 4-6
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

export const SMARTBOT_WEIGHTS: Readonly<SmartBotWeights> = Object.freeze({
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
    starMusterValue: 1.6,
    coveredSupportBase: 2.5,
    uselessOrderPenalty: -4,
    navalAttackMargin: 1,
    captureWeight: 1,
    positionalWeight: 0.8,
    garrisonSafety: 1,
    powerTokenReserve: 1,
    knightValue: 2.4,
    footmanValue: 1.3,
    siegeValue: 2.6,
    siegeEarlyMult: 0.15,
    siegeMidMult: 0.6,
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
export class SmartBotBase extends SimpleBot {
    protected readonly w: SmartBotWeights;

    // Static adjacency: region id -> neighbour ids. Borders never change.
    private neighbourIds = new Map<string, string[]>();
    // Enemy threat per region, cached until the game log grows.
    private threatCache: { key: string; map: Map<string, number> } | null = null;
    // getValidTargetRegions results within one march decision (the board can't
    // change mid-decision; march planning asks for many overlapping unit sets).
    private targetMemo: Map<string, Region[]> | null = null;

    constructor(weights: Partial<SmartBotWeights> = {}) {
        super();
        this.w = { ...SMARTBOT_WEIGHTS, ...weights };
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

    /** Can a Raid order in `from` target `to`? Mirrors ResolveSingleRaidOrderGameState's kind rule. */
    private raidKindAllows(from: Region, to: Region): boolean {
        return to.type.kind === from.type.kind || from.type.canAdditionalyRaid === to.type.kind;
    }

    /** Adjacent enemy regions (with units, so they will hold orders) that a Raid in `r` could hit. */
    private raidTargetsFrom(world: World, r: Region, house: House): Region[] {
        return this.nbrs(world, r).filter((n) => {
            if (n.units.size === 0) return false;
            const c = n.getController();
            return c !== null && c !== house && this.raidKindAllows(r, n);
        });
    }

    /** Could an enemy order adjacent to `r` raid it? */
    private raidExposed(world: World, r: Region, house: House): boolean {
        return this.nbrs(world, r).some((n) => {
            if (n.units.size === 0) return false;
            const c = n.getController();
            return c !== null && c !== house && this.raidKindAllows(n, r);
        });
    }

    /** Enemy ship strength in seas/ports adjacent to `r`. */
    private adjacentEnemyShips(world: World, r: Region, house: House): number {
        return _.sum(this.nbrs(world, r)
            .filter((n) => n.type !== land)
            .map((n) => this.armyStrength(n.units.values.filter((u) => u.type === ship && u.allegiance !== house), false)));
    }

    /** A sea/port facing enemy ships next door. */
    protected isFrontSea(world: World, r: Region, house: House): boolean {
        return r.type !== land && this.adjacentEnemyShips(world, r, house) > 0;
    }

    /** A sea (not port) next to our land that no enemy ships border: a safe home bay. */
    protected isCoveredSea(world: World, r: Region, house: House): boolean {
        return r.type === sea && !this.isFrontSea(world, r, house)
            && this.nbrs(world, r).some((n) => n.type === land && n.getController() === house);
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
        // Attacks on enemy ships need extra confidence: losing a fleet opens the coast.
        const required = this.w.attackMargin + (target.type !== land ? this.w.navalAttackMargin : 0);
        if (margin < required) return -Infinity;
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

        // Per-region naval/raid context.
        const isFront = new Map(regions.map((r) => [r, r.type !== land && this.isFrontSea(world, r, house)]));
        const isCovered = new Map(regions.map((r) => [r, this.isCoveredSea(world, r, house)]));
        const raidTargets = new Map(regions.map((r) => [r, this.raidTargetsFrom(world, r, house).length]));
        const exposed = new Map(regions.map((r) => [r, this.raidExposed(world, r, house)]));

        // Orders that can't do anything score `useless`: they are only placed
        // when a region must take an order and nothing better is left.
        const useless = w.uselessOrderPenalty;

        const scoreOf = (r: Region, o: Order): number => {
            const t = o.type;
            const plan = marchPlan.get(r)!;
            const rk = risk.get(r)!;
            const isLand = r.type === land;
            if (t instanceof MarchOrderType) {
                // A port's only alternative is Support: a March with no moves costs nothing there.
                if (plan.value <= 0) return r.type === port ? 0.8 : isLand ? -1 : useless / 2; // ships with nowhere worth going stay put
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
                let v = Math.max(offense, w.supportDefenseWeight * defense * (own.get(r)! + t.supportModifier > 0 ? 1 : 0.3));
                if (isCovered.get(r)) {
                    // Home bay: unraidable support for our coast and the neighbouring front.
                    const coast = this.nbrs(world, r).filter((n) => n.type === land && n.getController() === house).length;
                    const fronts = this.nbrs(world, r).filter((n) => n.type !== land && n.getController() === house && this.isFrontSea(world, n, house)).length;
                    v = Math.max(v, w.coveredSupportBase + 0.3 * coast + 0.5 * fronts);
                } else if (!isLand) {
                    // Front sea / port: support the naval fight next door.
                    const navalFight = isFront.get(r) || this.nbrs(world, r).some((n) =>
                        n.type !== land && n.units.size > 0 && n.getController() === house && this.isFrontSea(world, n, house));
                    // Ports must hold Support or March, so claim a token ahead of low-value uses.
                    v = Math.max(v, navalFight ? 1.5 + own.get(r)! + t.supportModifier : r.type === port ? 1.2 : 0.4);
                }
                return v > 0 ? v : (this.threatTo(world, r, house) > 0 ? 0.3 : 0.05);
            }
            // Ports only ever Support or March. When neither is left (starred ones beyond
            // the King's Court limit, or a Westeros restriction), take the least useless one.
            if (r.type === port) {
                if (t instanceof RaidOrderType && raidTargets.get(r)! > 0) return useless / 2;
                if (t instanceof DefenseOrderType && this.adjacentEnemyShips(world, r, house) > 0) return useless / 2 - 0.5;
                return useless;
            }
            if (t instanceof DefenseOrderType) {
                if (rk === 0) return isLand ? 0 : useless / 2;
                const withOrder = this.lossRisk(world, r, house, own.get(r)! + t.defenseModifier);
                const v = w.threatDefenseWeight * stake.get(r)! * (rk - withOrder + 0.25 * rk);
                return isLand ? v : Math.min(v, 1); // at sea, Raid/Support/attack come first
            }
            if (t instanceof ConsolidatePowerOrderType) {
                if (!isLand) return useless; // does nothing at sea
                let v = w.cpMult * (w.cpBase + r.crownIcons) * (1 - 0.5 * rk);
                if (t.starred) {
                    // Starred CP in a castle that can't be raided: we'll muster with it.
                    v += this.isCastle(r) && !exposed.get(r) && rk < 0.5 ? w.starMusterValue * r.castleLevel : 0.3;
                }
                return exposed.get(r) ? 0.7 * v : v;
            }
            if (t instanceof RaidOrderType) {
                const n = raidTargets.get(r)!;
                if (n === 0) return useless; // nothing in reach to raid
                let v = w.raidMult * (w.raidBase + 0.2 * n) + (t.starred ? 0.2 : 0);
                if (isFront.get(r)) v += 0.5;
                if (isCovered.get(r)) v *= 0.5; // home bays support instead
                return v;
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
        const naval = r.type !== land;
        // A covered home bay keeps at least one ship, so a lone ship there doesn't march.
        if (naval && units.length < 2 && this.isCoveredSea(world, r, house)) return best;
        for (const t of reachable) {
            const c = t.getController();
            if (c === house) {
                // Ships may reinforce one of our front seas (e.g. out of a port).
                if (naval && t.type === sea && t.units.size > 0 && this.isFrontSea(world, t, house) && !this.isFrontSea(world, r, house)) {
                    if (1 > best.value) best = { value: 1, target: t, attack: false };
                }
                continue;
            }
            const isAttack = c !== null ? t.units.size > 0 || t.garrison > 0 : t.garrison > 0;
            let value = isAttack
                ? this.attackValue(world, house, t, this.estimateAttack(world, house, r, t, units, null, 0.5), units)
                : this.w.captureWeight * this.regionValue(world, t, house);
            // Ships only take empty seas that border land (ours or castles): no open-sea wandering.
            if (naval && !isAttack && t.type !== land && this.regionValue(world, t, house) <= this.w.seaValueMult * this.w.seaBase) value = 0;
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

        this.targetMemo = new Map();
        let plans: { r: Region; value: number; moves: [Region, Unit[]][] }[];
        try {
            plans = startingRegions.map((r) => ({ r, ...this.buildMarch(state, world, house, r, board) }));
        } finally {
            this.targetMemo = null;
        }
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

    private validTargets(
        state: ResolveSingleMarchOrderGameState, from: Region, moves: [Region, Unit[]][], army: Unit[]
    ): Region[] {
        if (!this.targetMemo) return state.getValidTargetRegions(from, moves, army);
        const key = `${from.id}|${moves.map(([r, us]) => `${r.id}:${us.map((u) => u.id).join(",")}`).join(";")}|${army.map((u) => u.id).join(",")}`;
        let targets = this.targetMemo.get(key);
        if (!targets) {
            targets = state.getValidTargetRegions(from, moves, army);
            this.targetMemo.set(key, targets);
        }
        return targets;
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

        let garrison = this.garrisonFor(world, from, house, units);
        // A covered home bay always keeps at least one ship on station.
        if (this.isCoveredSea(world, from, house) && garrison.length === 0) {
            garrison = [_.maxBy(units, (u) => u.getCombatStrength(false))!];
        }
        const mobile = units.filter((u) => !garrison.includes(u));
        const naval = from.type !== land;

        // 1+2. Best attack, either with only the mobile units (home stays covered)
        //      or with everything (home exposed): compare net of home risk.
        type Option = { t: Region; army: Unit[]; v: number };
        const options: Option[] = [];
        const armies = _.uniqBy([mobile, units].filter((a) => a.length > 0), (a) => a.length);
        for (const army of armies) {
            const left = units.filter((u) => !army.includes(u));
            const exposure = (this.isCastle(from) || from.crownIcons > 0) ? (homeRisk(left) - homeRisk(units)) * stake : 0;
            for (const t of this.validTargets(state, from, [], army)) {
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
                for (const t of this.validTargets(state, from, moves, [u])) {
                    if (state.doesMoveTriggerAttack(t) || t.getController() === house) continue;
                    // Ships only take empty seas that border land (ours or castles): no open-sea wandering.
                    if (naval && t.type !== land && this.regionValue(world, t, house) <= this.w.seaValueMult * this.w.seaBase) continue;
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

        // 4a. Ships away from the action (ports, quiet seas) reinforce an adjacent front sea of ours.
        if (naval && moves.length === 0 && spare.length > 0 && !this.isFrontSea(world, from, house)) {
            const front = this.validTargets(state, from, [], spare).find((t) =>
                t.type === sea && t.getController() === house && t.units.size > 0 && this.isFrontSea(world, t, house));
            if (front) {
                moves.push([front, spare]);
                value += 1;
            }
        }

        // 4b. Idle land army: step toward the closest attractive region.
        if (moves.length === 0 && spare.length > 0 && !this.isCastle(from)) {
            const step = this.positionalStep(state, world, house, from, spare);
            if (step) {
                moves.push([step.t, spare]);
                value += step.v;
            }
        }
        return { value, moves };
    }

    /** Move a land army toward the nearest uncontrolled castle without fighting. */
    private positionalStep(
        state: ResolveSingleMarchOrderGameState, world: World, house: House, from: Region, army: Unit[]
    ): { t: Region; v: number } | null {
        if (this.w.positionalWeight <= 0) return null;
        const kind = army[0].type.walksOn;
        if (!army.every((u) => u.type.walksOn === kind)) return null;
        if (kind === RegionKind.SEA) return null; // ships hold stations; they don't drift toward open sea
        const goals = world.regions.values.filter((r) =>
            r.type.kind === kind && r.getController() !== house && this.isCastle(r)
        );
        if (goals.length === 0) return null;
        const nearest = (start: Region) => {
            const d = this.bfs(world, start, kind);
            return _.min(goals.map((g) => d.get(g.id) ?? 99))!;
        };
        const hereBest = nearest(from);
        let best: { t: Region; v: number } | null = null;
        for (const t of this.validTargets(state, from, [], army)) {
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
                // A mid/late-game unit: only next to a castle we could attack, scaled by
                // game phase, and at most 1 per 4 other land units.
                const turn = ingame.game.turn;
                const phase = turn <= 3 ? w.siegeEarlyMult : turn <= 6 ? w.siegeMidMult : 1;
                const nearCastle = this.nbrs(world, target).some(
                    (n) => n.type === land && this.isCastle(n) && n.getController() !== house
                );
                const ourLand = world.getUnitsOfHouse(house).filter((u) => u.type.walksOn === RegionKind.LAND);
                const pending = _.flatten(musterings.values).filter((m: any) => m.to === siegeEngine).length;
                const sieges = ourLand.filter((u) => u.type === siegeEngine).length + pending;
                const tooMany = sieges >= 1 + Math.floor((ourLand.length - sieges) / 4);
                v = nearCastle && !tooMany ? w.siegeValue * phase : 0.1;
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

    /**
     * Consolidate Power: a starred CP in a castle musters when a unit can
     * actually be added there (upgrade, or a footman within supply and unit
     * limits); otherwise CP orders take power tokens. Iron Bank / defense-muster
     * orders fall back to SimpleBot's handling.
     */
    protected resolveSingleConsolidatePower(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ResolveSingleConsolidatePowerGameState>(ResolveSingleConsolidatePowerGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const entries = state.parentGameState.getAvailableOrdersOfHouse(state.house).entries;
        if (entries.length === 0) return false;

        const muster = entries.find(([r, ot]) =>
            ot instanceof ConsolidatePowerOrderType && ot.starred && r.castleLevel > 0 && this.canMusterIn(ingame, r, state.house));
        if (muster) {
            entireGame.onClientMessage(botUser, { type: "resolve-consolidate-power-choice", region: muster[0].id, musterUnits: true });
            return true;
        }
        const cp = entries.find(([, ot]) => ot instanceof ConsolidatePowerOrderType);
        if (cp) {
            entireGame.onClientMessage(botUser, { type: "resolve-consolidate-power-choice", region: cp[0].id, gainPowerTokens: true });
            return true;
        }
        return super.resolveSingleConsolidatePower(entireGame, botUser);
    }

    private canMusterIn(ingame: IngameGameState, r: Region, house: House): boolean {
        const game = ingame.game;
        if (r.units.values.some((u) => u.type === footman) && game.getAvailableUnitsOfType(house, knight) > 0) return true;
        if (game.getAvailableUnitsOfType(house, footman) > 0) {
            const added = new BetterMap<Region, UnitType[]>([[r, [footman]]]);
            if (!game.hasTooMuchArmies(house, added)) return true;
        }
        return false;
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

/** SmartBot with its default weights: the baseline (version SMARTBOT_VERSION). */
export default class SmartBot extends SmartBotBase {
    constructor() {
        super(SMARTBOT_WEIGHTS);
    }
}
