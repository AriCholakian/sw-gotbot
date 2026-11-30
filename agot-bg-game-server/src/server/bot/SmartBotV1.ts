// src/server/bot/SmartBotV1.ts - original greedy SmartBot (Sept 2026), kept for comparison
import EntireGame from "../../common/EntireGame";
import BetterMap from "../../utils/BetterMap";
import User from "../User";
import SimpleBot from "./SimpleBot";
import PlaceOrdersGameState from "../../common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import ResolveSingleMarchOrderGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/resolve-single-march-order-game-state/ResolveSingleMarchOrderGameState";
import ChooseHouseCardGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import SelectHouseCardGameState from "../../common/ingame-game-state/select-house-card-game-state/SelectHouseCardGameState";
import BiddingGameState from "../../common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ResolveTiesGameState from "../../common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/resolve-ties-game-state/ResolveTiesGameState";
import UseValyrianSteelBladeGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/use-valyrian-steel-blade-game-state/UseValyrianSteelBladeGameState";
import SelectOrdersGameState from "../../common/ingame-game-state/select-orders-game-state/SelectOrdersGameState";
import PlayerReconcileArmiesGameState from "../../common/ingame-game-state/westeros-game-state/reconcile-armies-game-state/player-reconcile-armies-game-state/PlayerReconcileArmiesGameState";
import Region from "../../common/ingame-game-state/game-data-structure/Region";
import Unit from "../../common/ingame-game-state/game-data-structure/Unit";
import World from "../../common/ingame-game-state/game-data-structure/World";
import RegionKind from "../../common/ingame-game-state/game-data-structure/RegionKind";
import House from "../../common/ingame-game-state/game-data-structure/House";
import _ from "lodash";
import { ship } from "../../common/ingame-game-state/game-data-structure/unitTypes";
import Order from "../../common/ingame-game-state/game-data-structure/Order";
import OrderType from "../../common/ingame-game-state/game-data-structure/order-types/OrderType";
import MarchOrderType from "../../common/ingame-game-state/game-data-structure/order-types/MarchOrderType";
import RaidOrderType from "../../common/ingame-game-state/game-data-structure/order-types/RaidOrderType";
import SupportOrderType from "../../common/ingame-game-state/game-data-structure/order-types/SupportOrderType";
import DefenseOrderType from "../../common/ingame-game-state/game-data-structure/order-types/DefenseOrderType";
import ConsolidatePowerOrderType from "../../common/ingame-game-state/game-data-structure/order-types/ConsolidatePowerOrderType";


/**
 * SmartBot: greedy/individualistic heuristics on top of SimpleBot.
 *
 * Overridden (see method bodies for the actual heuristic):
 *   placeOrders, resolveSingleMarchOrder, chooseHouseCard, selectHouseCard,
 *   bid, resolveTies, useValyrianSteelBlade, selectOrders, reconcileArmies
 *
 * Left inherited from SimpleBot (unchanged - either already a reasonable
 * default, or genuinely needs info this class doesn't have access to):
 *   declareSupport      - needs to know who's fighting whom; always declines
 *   selectUnits          - semantics too ambiguous across use-sites to guess
 *   selectRegion          - same
 *   simpleChoice          - no semantic info about what the choices mean
 *   playerMustering       - already a cost-greedy heuristic, has its own
 *                           FLAGGED type issue, not touching it here
 *   resolveSingleRaidOrder- already "first available target", low leverage
 *                           to improve without knowing what's at the target
 *   resolveSingleConsolidatePower - "always take tokens" is already the
 *                           greedy default this asked for
 *
 * FLAGGED / unverified against real source, grep-and-check before trusting:
 *   - House card strength field (getCardStrength) - guessing combatStrength/strength
 *   - Unit strength field (getUnitStrength) - guessing type.strength/strength
 *   - House power token field (bid) - guessing house.powerTokens
 *   - Order type class names in placeOrders (MarchOrderType, RaidOrderType,
 *     SupportOrderType) - only ConsolidatePowerOrderType/DefenseMusterOrderType/
 *     IronBankOrderType are confirmed to exist (imported in SimpleBot); the
 *     other three are inferred from that naming pattern, not confirmed.
 *     Matched via constructor.name string compare, so a wrong guess just
 *     never matches - falls back to first legal order, same as SimpleBot.
 */

export default class SmartBotV1 extends SimpleBot {

    private readonly SHIP_EXPANSION_MARGIN = 1.5;
    private readonly CASTLE_FOCUS_THRESHOLD = 6;

    // --- shared scoring helpers ---------------------------------------------
    private getCardStrength(card: any): number {
        return card?.combatStrength ?? card?.strength ?? 0;
    }
    private getUnitStrength(unit: Unit, attackingAStructure: boolean): number {
        return unit.getCombatStrength(attackingAStructure);
    }

    private bfsDistances(world: World, start: Region, maxDepth = 8): Map<Region, number> {
        const distances = new Map<Region, number>([[start, 0]]);
        let frontier = [start];
        let depth = 0;
        while (frontier.length > 0 && depth < maxDepth) {
            const next: Region[] = [];
            for (const region of frontier) {
                for (const neighbour of world.getNeighbouringRegions(region)) {
                    if (!distances.has(neighbour)) {
                        distances.set(neighbour, depth + 1);
                        next.push(neighbour);
                    }
                }
            }
            frontier = next;
            depth++;
        }
        return distances;
    }

    private hasNearbyEnemyShips(region: Region, world: World, house: House): boolean {
        if (region.type.kind !== RegionKind.SEA) return false;

        const enemyShipsHere = region.units.values.some(
            (u) => u.type === ship && u.allegiance !== house
        );
        const enemyShipsOneHopAway = world.getNeighbouringRegions(region).some(
            (n) =>
                n.type.kind === RegionKind.SEA &&
                n.units.values.some((u) => u.type === ship && u.allegiance !== house)
        );

        return enemyShipsHere || enemyShipsOneHopAway;
    }

    private wouldStrandFriendlyTroops(
        startingRegion: Region,
        shipsInMove: Unit[],
        world: World,
        house: House
    ): boolean {
        if (startingRegion.type.kind !== RegionKind.SEA) return false;

        const remainingShips = startingRegion.units.values.filter(
            (u) => u.type === ship && !shipsInMove.includes(u)
        );
        if (remainingShips.length > 0) return false; // not a full evacuation

        // Simple, conservative rule rather than full connectivity graph analysis:
        // if evacuating leaves an adjacent land region with our troops and no
        // ships at all in this sea zone, that's the "stranding" case to avoid.
        return world.getNeighbouringRegions(startingRegion).some(
            (n) =>
                n.type.kind === RegionKind.LAND &&
                n.units.values.some((u) => u.allegiance === house && u.type !== ship)
        );
    }

    // Ships expand far more cautiously than land troops: only commit to a sea
    // region if the ships that can reach it clearly outnumber any enemy ships
    // already there. Undefended sea is still free to take.

    private canConfidentlyOvertakeWithShips(
        startingRegion: Region,
        target: Region,
        validUnits: Unit[],
        state: ResolveSingleMarchOrderGameState
    ): boolean {
        if (target.type.kind !== RegionKind.SEA) return true; // land targets: unchanged

        const shipsReachingTarget = validUnits.filter(
            (u) =>
                u.type === ship &&
                state.getValidTargetRegions(startingRegion, [], [u]).some((t) => t.id === target.id)
        );

        if (shipsReachingTarget.length === 0) return false;

        const attackStrength = shipsReachingTarget.reduce(
            (sum, u) => sum + u.getCombatStrength(false),
            0
        );

        const defendingShips = target.units.values.filter((u) => u.type === ship);
        const defenseStrength = defendingShips.reduce(
            (sum, u) => sum + u.getCombatStrength(false),
            0
        );

        if (defenseStrength === 0) return true;

        return attackStrength >= defenseStrength * this.SHIP_EXPANSION_MARGIN;
    }

    // --- overrides ------------------------------------------------------------

    private scoreSupportRegion(region: Region, world: World, house: House): number {
        // Approximates "how useful is a Support order here": neighbours that
        // hold our own troops (support a fight we're already in), or look like
        // plausible attack opportunities (weak/empty, not already ours).
        // Not a real lookahead into planned marches - just a proxy.
        return world.getNeighbouringRegions(region).filter((n) => {
            const hasFriendlyTroops = n.units.values.some((u) => u.allegiance === house);
            if (hasFriendlyTroops) return true;
            return n.getController() !== house && n.units.size <= 1;
        }).length;
    }

    protected placeOrders(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const player = ingame.players.get(botUser);
        const state = entireGame.getChildGameState<PlaceOrdersGameState>(PlaceOrdersGameState);
        const world = ingame.world;

        const emptyRegions = state
            .getPossibleRegionsForOrders(player.house)
            .filter((r) => !state.placedOrders.has(r));

        // Matched with instanceof on Order.type - getAvailableOrders() returns
        // Order wrappers, so the wrapper's own constructor name is always "Order".
        type OrderClass = abstract new (...args: any[]) => OrderType;
        const strongPreference: OrderClass[] = [
            MarchOrderType, RaidOrderType, SupportOrderType,
            ConsolidatePowerOrderType, DefenseOrderType
        ];
        const weakPreference: OrderClass[] = [
            DefenseOrderType, ConsolidatePowerOrderType, SupportOrderType,
            RaidOrderType, MarchOrderType
        ];
        const findOfType = (orders: Order[], cls: OrderClass) => orders.find((o) => o.type instanceof cls);

        const supportScores = new Map<Region, number>(
            emptyRegions.map((r) => [r, this.scoreSupportRegion(r, world, player.house)])
        );
        // FLAGGED: "top 2" is a guess at how many Support orders are typically
        // in supply at once - tune against the actual order pool if it's wrong.
        const bestSupportCandidates = new Set(
            [...emptyRegions]
                .filter((r) => (supportScores.get(r) ?? 0) > 0)
                .sort((a, b) => (supportScores.get(b) ?? 0) - (supportScores.get(a) ?? 0))
                .slice(0, 2)
        );

        const sortedRegions = [...emptyRegions].sort((a, b) => b.units.size - a.units.size);

        for (const region of sortedRegions) {
            const legalOrders = state
                .getAvailableOrders(player.house)
                .filter(
                    (o) =>
                        !state.game.isOrderRestricted(
                            region, o, state.planningGameState.planningRestrictions, true
                        )
                );

            if (legalOrders.length === 0) continue;

            let chosenOrder = bestSupportCandidates.has(region)
                ? findOfType(legalOrders, SupportOrderType) ?? null
                : null;

            if (!chosenOrder) {
                const preference = region.units.size >= 2 ? strongPreference : weakPreference;
                chosenOrder =
                    preference.map((cls) => findOfType(legalOrders, cls))
                        .find((o) => o !== undefined) ?? legalOrders[0];
            }

            entireGame.onClientMessage(botUser, {
                type: "place-order",
                regionId: region.id,
                orderId: chosenOrder!.id
            });
        }

        entireGame.onClientMessage(botUser, { type: "ready" });
        return true;
    }

    protected resolveSingleMarchOrder(entireGame: EntireGame, botUser: User): boolean {
        const state = entireGame.getChildGameState<ResolveSingleMarchOrderGameState>(
            ResolveSingleMarchOrderGameState
        );

        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const player = ingame.players.get(botUser);
        if (player.house !== state.house) return false;

        const world = ingame.world;
        const startingRegions = state.getRegionsWithMarchOrder();

        for (const startingRegion of startingRegions) {
            const validUnits = state.getValidMarchUnits(startingRegion);

            if (validUnits.length === 0) {
                entireGame.onClientMessage(botUser, {
                    type: "resolve-march-order",
                    startingRegionId: startingRegion.id,
                    moves: [],
                    leavePowerToken: false
                });
                return true;
            }

            const shipsHere = validUnits.filter((u) => u.type === ship);

            // Defense duty: ships stay put (excluded from the attack search
            // entirely) whenever enemy ships are one hop away or already here.
            const dutyBoundShips = this.hasNearbyEnemyShips(startingRegion, world, player.house)
                ? shipsHere
                : [];
            const offensiveUnits = validUnits.filter((u) => !dutyBoundShips.includes(u));

            // Castle targeting: many simultaneous nearby targets below the
            // threshold, one funnel target once we hold enough castles.
            const controlledCastles = world.regions.values.filter(
                (r) => r.hasStructure && r.getController() === player.house
            );
            const focusMode = controlledCastles.length >= this.CASTLE_FOCUS_THRESHOLD;

            const uncontrolledCastles = world.regions.values.filter(
                (r) => r.hasStructure && r.getController() !== player.house
            );

            let castleFocusTargets = uncontrolledCastles;
            if (focusMode && uncontrolledCastles.length > 0) {
                const distancesFromHere = this.bfsDistances(world, startingRegion);
                const nearest = _.minBy(
                    uncontrolledCastles,
                    (c) => distancesFromHere.get(c) ?? Infinity
                );
                castleFocusTargets = nearest ? [nearest] : [];
            }

            let bestTarget: Region | null = null;
            let bestCombo: Unit[] | null = null;
            let bestScore = -Infinity;

            for (const unit of offensiveUnits) {
                const availableShips = shipsHere.filter((s) => !dutyBoundShips.includes(s));
                const combos: Unit[][] =
                    unit.type !== ship && availableShips.length > 0
                        ? [[unit], [unit, ...availableShips]]
                        : [[unit]];

                for (const combo of combos) {
                    const targets = state.getValidTargetRegions(startingRegion, [], combo);
                    const attackable = targets.filter(
                        (target) =>
                            target.controlPowerToken !== player.house &&
                            target.superControlPowerToken !== player.house &&
                            this.canConfidentlyOvertakeWithShips(startingRegion, target, combo, state)
                    );

                    for (const target of attackable) {
                        const distancesFromTarget = this.bfsDistances(world, target);
                        const nearestCastleDistance =
                            castleFocusTargets.length > 0
                                ? Math.min(...castleFocusTargets.map((c) => distancesFromTarget.get(c) ?? 99))
                                : 99;
                        const isCastleItself = target.hasStructure && castleFocusTargets.includes(target);

                        const score =
                            -target.units.size + (isCastleItself ? 100 : 0) + Math.max(0, 10 - nearestCastleDistance);

                        if (score > bestScore) {
                            bestScore = score;
                            bestTarget = target;
                            bestCombo = combo;
                        }
                    }
                }
            }

            const moves: [string, number[]][] = [];
            const usedUnitIds = new Set<number>();

            if (bestTarget && bestCombo) {
                const finalTarget = bestTarget;
                let unitsForBestTarget = [...bestCombo];

                const originIsWorthGarrisoning = startingRegion.crownIcons > 0 || startingRegion.hasStructure;
                if (originIsWorthGarrisoning && unitsForBestTarget.length === validUnits.length) {
                    const weakest = [...unitsForBestTarget].sort(
                        (a, b) => this.getUnitStrength(a, false) - this.getUnitStrength(b, false)
                    )[0];
                    if (weakest) unitsForBestTarget = unitsForBestTarget.filter((u) => u.id !== weakest.id);
                }

                const shipsInMove = unitsForBestTarget.filter((u) => u.type === ship);
                if (
                    shipsInMove.length > 0 &&
                    this.wouldStrandFriendlyTroops(startingRegion, shipsInMove, world, player.house)
                ) {
                    const shipToKeep = shipsInMove[0];
                    unitsForBestTarget = unitsForBestTarget.filter((u) => u.id !== shipToKeep.id);
                }

                if (unitsForBestTarget.length > 0) {
                    moves.push([finalTarget.id, unitsForBestTarget.map((u) => u.id)]);
                    unitsForBestTarget.forEach((u) => usedUnitIds.add(u.id));
                }
            }

            // Leftover ships (not on defense duty, not used above): reposition
            // to support friendly troops instead of idling.
            const leftoverShips = shipsHere.filter(
                (s) => !dutyBoundShips.includes(s) && !usedUnitIds.has(s.id)
            );
            if (leftoverShips.length > 0) {
                const supportiveSeaTargets = state
                    .getValidTargetRegions(startingRegion, [], leftoverShips)
                    .filter(
                        (t) =>
                            t.type.kind === RegionKind.SEA &&
                            !this.hasNearbyEnemyShips(t, world, player.house) &&
                            world.getNeighbouringRegions(t).some(
                                (n) =>
                                    n.type.kind === RegionKind.LAND &&
                                    n.units.values.some((u) => u.allegiance === player.house && u.type !== ship)
                            )
                    );

                if (supportiveSeaTargets.length > 0) {
                    // FLAGGED: takes the first eligible region rather than
                    // ranking candidates - reasonable first pass, revisit with
                    // batch-test data if ship placement looks off.
                    moves.push([supportiveSeaTargets[0].id, leftoverShips.map((u) => u.id)]);
                }
            }

            const totalUnitsMoved = moves.reduce((sum, [, ids]) => sum + ids.length, 0);
            const leavesRegionEmpty = totalUnitsMoved === startingRegion.units.size;

            entireGame.onClientMessage(botUser, {
                type: "resolve-march-order",
                startingRegionId: startingRegion.id,
                moves,
                leavePowerToken: leavesRegionEmpty
            });

            return true;
        }

        return false;
    }

    protected chooseHouseCard(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<ChooseHouseCardGameState>(ChooseHouseCardGameState);
        const player = ingame.players.get(botUser);

        const commandedHouse = state.combatGameState.getCommandedHouseInCombat(player.house);
        if (!commandedHouse) return false;
        if (state.houseCards.has(commandedHouse)) return false;

        const cards = state.getChoosableCards(commandedHouse);
        if (cards.length === 0) return false;

        // Greedy: always play our strongest available card. No bluffing or
        // holding back for a bigger fight later - that needs modeling future
        // combats, which is out of scope for "greedy".
        const card = [...cards].sort(
            (a, b) => this.getCardStrength(b) - this.getCardStrength(a)
        )[0];

        entireGame.onClientMessage(botUser, {
            type: "choose-house-card",
            houseCardId: card.id,
            dontSkipVsbQuestion: false
        });

        return true;
    }

    protected selectHouseCard(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<SelectHouseCardGameState<any>>(SelectHouseCardGameState);
        const player = ingame.players.get(botUser);

        if (ingame.getControllerOfHouse(state.house) !== player) return false;
        if (state.houseCards.length === 0) return false;

        const card = [...state.houseCards].sort(
            (a, b) => this.getCardStrength(b) - this.getCardStrength(a)
        )[0];

        entireGame.onClientMessage(botUser, {
            type: "select-house-card",
            houseCard: card.id
        });

        return true;
    }

    protected bid(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<BiddingGameState<any>>(BiddingGameState);
        const player = ingame.players.get(botUser);

        if (!state.participatingHouses.includes(player.house)) return false;

        // FLAGGED: house.powerTokens is a guess, unverified. If it doesn't
        // exist this silently bids 0, same as SimpleBot.
        const available = (player.house as any).powerTokens ?? 0;
        const bidAmount = Math.min(2, available);

        entireGame.onClientMessage(botUser, { type: "bid", powerTokens: bidAmount });
        return true;
    }

    protected resolveTies(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<ResolveTiesGameState>(ResolveTiesGameState);
        const player = ingame.players.get(botUser);

        if (ingame.getControllerOfHouse(state.decider) !== player) return false;

        const tiesToResolve = state.getTiesToResolve();

        // Greedy: when we're one of the tied houses, put ourselves first in
        // that tie's order (first = wins, per base game rules). Ties we're
        // not part of are left in whatever order the engine gave us.
        const resolvedTies = tiesToResolve.map((tie) => {
            const ids = tie.houses.map((house) => house.id);
            const ourIndex = tie.houses.findIndex((house) => house === player.house);
            if (ourIndex > 0) {
                const [ours] = ids.splice(ourIndex, 1);
                ids.unshift(ours);
            }
            return ids;
        });

        entireGame.onClientMessage(botUser, { type: "resolve-ties", resolvedTies });
        return true;
    }

    protected useValyrianSteelBlade(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<UseValyrianSteelBladeGameState>(
            UseValyrianSteelBladeGameState
        );
        const player = ingame.players.get(botUser);

        if (ingame.getControllerOfHouse(state.house) !== player) return false;

        // Greedy: always take the free +1 combat strength in a fight we're
        // already committed to.
        entireGame.onClientMessage(botUser, { type: "use-valyrian-steel-blade", use: true });
        return true;
    }

    protected selectOrders(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<SelectOrdersGameState<any>>(SelectOrdersGameState);
        const player = ingame.players.get(botUser);

        if (ingame.getControllerOfHouse(state.house) !== player) return false;

        // Greedy: favor regions where we already have more units - same
        // "build on strength" bias as placeOrders/reconcileArmies.
        const chosen = [...state.possibleRegions]
            .sort((a, b) => b.units.size - a.units.size)
            .slice(0, state.count);

        entireGame.onClientMessage(botUser, {
            type: "select-orders",
            regions: chosen.map((r) => r.id)
        });

        return true;
    }

    protected reconcileArmies(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;

        const state = entireGame.getChildGameState<PlayerReconcileArmiesGameState>(
            PlayerReconcileArmiesGameState
        );
        const player = ingame.players.get(botUser);
        if (ingame.getControllerOfHouse(state.house) !== player) return false;

        // Weakest units first: greedily give up the least valuable units,
        // keep our strongest ones on the board.
        const allUnits = [...state.getAllArmyUnitsOfHouse(state.house)].sort(
            (a, b) => this.getUnitStrength(a, false) - this.getUnitStrength(b, false)
        );

        let removedUnits = new BetterMap<Region, Unit[]>();

        for (const unit of allUnits) {
            if (state.isEnoughToReconcile(removedUnits)) break;
            const current = removedUnits.tryGet(unit.region, []);
            removedUnits.set(unit.region, [...current, unit]);
        }

        if (!state.isEnoughToReconcile(removedUnits)) return false;

        let prunedSomething = true;
        while (prunedSomething) {
            prunedSomething = false;

            outer: for (const [region, units] of removedUnits.entries) {
                for (const unit of units) {
                    const candidate = new BetterMap(removedUnits.entries);
                    const remaining = units.filter((u) => u.id !== unit.id);
                    if (remaining.length > 0) candidate.set(region, remaining);
                    else candidate.delete(region);

                    if (state.isEnoughToReconcile(candidate)) {
                        removedUnits = candidate;
                        prunedSomething = true;
                        break outer;
                    }
                }
            }
        }

        entireGame.onClientMessage(botUser, {
            type: "reconcile-armies",
            unitsToRemove: removedUnits.entries.map(([region, units]) => [
                region.id,
                units.map((u) => u.id)
            ])
        });

        return true;
    }
}