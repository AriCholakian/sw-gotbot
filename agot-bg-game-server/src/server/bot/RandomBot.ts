// src/server/bot/RandomBot.ts
//
// RandomBot: every decision is a uniformly random legal choice. Meant as a
// rare "noise" opponent in training pools (and as a floor in evaluations).
// Moves are validated with the engine's own checks, so it never stalls a game.
import _ from "lodash";
import EntireGame from "../../common/EntireGame";
import BetterMap from "../../utils/BetterMap";
import User from "../User";
import SimpleBot from "./SimpleBot";
import PlaceOrdersGameState from "../../common/ingame-game-state/planning-game-state/place-orders-game-state/PlaceOrdersGameState";
import ResolveSingleMarchOrderGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/resolve-single-march-order-game-state/ResolveSingleMarchOrderGameState";
import ChooseHouseCardGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/choose-house-card-game-state/ChooseHouseCardGameState";
import DeclareSupportGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/declare-support-game-state/DeclareSupportGameState";
import UseValyrianSteelBladeGameState from "../../common/ingame-game-state/action-game-state/resolve-march-order-game-state/combat-game-state/use-valyrian-steel-blade-game-state/UseValyrianSteelBladeGameState";
import ResolveSingleRaidOrderGameState from "../../common/ingame-game-state/action-game-state/resolve-raid-order-game-state/resolve-single-raid-order-game-state/ResolveSingleRaidOrderGameState";
import SelectHouseCardGameState from "../../common/ingame-game-state/select-house-card-game-state/SelectHouseCardGameState";
import SimpleChoiceGameState from "../../common/ingame-game-state/simple-choice-game-state/SimpleChoiceGameState";
import SelectUnitsGameState from "../../common/ingame-game-state/select-units-game-state/SelectUnitsGameState";
import SelectRegionGameState from "../../common/ingame-game-state/select-region-game-state/SelectRegionGameState";
import SelectOrdersGameState from "../../common/ingame-game-state/select-orders-game-state/SelectOrdersGameState";
import BiddingGameState from "../../common/ingame-game-state/westeros-game-state/bidding-game-state/BiddingGameState";
import ResolveTiesGameState from "../../common/ingame-game-state/westeros-game-state/clash-of-kings-game-state/resolve-ties-game-state/ResolveTiesGameState";
import PlayerMusteringGameState from "../../common/ingame-game-state/westeros-game-state/mustering-game-state/player-mustering-game-state/PlayerMusteringGameState";
import PlayerReconcileArmiesGameState from "../../common/ingame-game-state/westeros-game-state/reconcile-armies-game-state/player-reconcile-armies-game-state/PlayerReconcileArmiesGameState";
import Region from "../../common/ingame-game-state/game-data-structure/Region";
import Unit from "../../common/ingame-game-state/game-data-structure/Unit";
import House from "../../common/ingame-game-state/game-data-structure/House";

export default class RandomBot extends SimpleBot {
    protected placeOrders(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const house = ingame.players.get(botUser).house;
        const state = entireGame.getChildGameState<PlaceOrdersGameState>(PlaceOrdersGameState);
        const restrictions = state.planningGameState.planningRestrictions;

        for (const region of _.shuffle(state.getPossibleRegionsForOrders(house).filter((r) => !state.placedOrders.has(r)))) {
            const available = state.getAvailableOrders(house);
            if (available.length === 0) break;
            const legal = available.filter((o) => !state.game.isOrderRestricted(region, o, restrictions, true));
            const order = _.sample(legal.length ? legal : available)!;
            entireGame.onClientMessage(botUser, { type: "place-order", regionId: region.id, orderId: order.id });
        }
        entireGame.onClientMessage(botUser, { type: "ready" });
        return true;
    }

    /** Random march order; each unit randomly stays, joins an existing move, or opens a new valid move. */
    protected resolveSingleMarchOrder(entireGame: EntireGame, botUser: User): boolean {
        const state = entireGame.getChildGameState<ResolveSingleMarchOrderGameState>(ResolveSingleMarchOrderGameState);
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const regions = state.getRegionsWithMarchOrder();
        if (regions.length === 0) return false;
        const from = _.sample(regions)!;

        let moves: [Region, Unit[]][] = [];
        for (const unit of _.shuffle(state.getValidMarchUnits(from))) {
            const choices: (() => [Region, Unit[]][])[] = [() => moves]; // stay
            moves.forEach((_m, i) => {
                const joined = moves.map(([r, us], j) => [r, j === i ? [...us, unit] : us] as [Region, Unit[]]);
                if (state.areValidMoves(from, joined)) choices.push(() => joined);
            });
            for (const t of state.getValidTargetRegions(from, moves, [unit])) {
                choices.push(() => [...moves, [t, [unit]]]);
            }
            moves = _.sample(choices)!();
        }
        while (moves.length > 0 && !state.areValidMoves(from, moves)) moves = moves.slice(0, -1);

        const leaveToken = Math.random() < 0.5 && state.canLeavePowerToken(from, new BetterMap(moves)).success;
        entireGame.onClientMessage(botUser, {
            type: "resolve-march-order",
            startingRegionId: from.id,
            moves: moves.map(([r, us]) => [r.id, us.map((u) => u.id)] as [string, number[]]),
            leavePowerToken: leaveToken,
        });
        return true;
    }

    protected chooseHouseCard(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ChooseHouseCardGameState>(ChooseHouseCardGameState);
        const commanded = state.combatGameState.getCommandedHouseInCombat(ingame.players.get(botUser).house);
        if (!commanded || state.houseCards.has(commanded)) return false;
        const cards = state.getChoosableCards(commanded);
        if (cards.length === 0) return false;
        entireGame.onClientMessage(botUser, { type: "choose-house-card", houseCardId: _.sample(cards)!.id, dontSkipVsbQuestion: false });
        return true;
    }

    protected declareSupport(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<DeclareSupportGameState>(DeclareSupportGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const combat = state.combatGameState;
        const options: (House | null)[] = combat.isRestrictedToHimself(state.house)
            ? [null, ...[combat.attacker, combat.defender].filter((h) => h === state.house)]
            : [null, combat.attacker, combat.defender];
        const pick = _.sample(options) ?? null;
        entireGame.onClientMessage(botUser, { type: "declare-support", supportedHouseId: pick ? pick.id : null });
        return true;
    }

    protected useValyrianSteelBlade(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<UseValyrianSteelBladeGameState>(UseValyrianSteelBladeGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        entireGame.onClientMessage(botUser, { type: "use-valyrian-steel-blade", use: Math.random() < 0.5 });
        return true;
    }

    protected selectHouseCard(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectHouseCardGameState<any>>(SelectHouseCardGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        if (state.houseCards.length === 0) return false;
        entireGame.onClientMessage(botUser, { type: "select-house-card", houseCard: _.sample(state.houseCards)!.id });
        return true;
    }

    protected simpleChoice(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SimpleChoiceGameState>(SimpleChoiceGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        if (state.choices.length === 0) return false;
        entireGame.onClientMessage(botUser, { type: "choose-choice", choice: _.random(0, state.choices.length - 1) });
        return true;
    }

    protected bid(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<BiddingGameState<any>>(BiddingGameState);
        const house = ingame.players.get(botUser).house;
        if (!state.participatingHouses.includes(house)) return false;
        entireGame.onClientMessage(botUser, { type: "bid", powerTokens: _.random(0, house.powerTokens) });
        return true;
    }

    protected resolveTies(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ResolveTiesGameState>(ResolveTiesGameState);
        if (ingame.getControllerOfHouse(state.decider) !== ingame.players.get(botUser)) return false;
        const resolvedTies = state.getTiesToResolve().map((tie) => _.shuffle(tie.houses).map((h) => h.id));
        entireGame.onClientMessage(botUser, { type: "resolve-ties", resolvedTies });
        return true;
    }

    protected selectUnits(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectUnitsGameState<any>>(SelectUnitsGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const possible = state.possibleUnits as Unit[];
        const needed = Math.min(state.count, possible.length);
        let pool = possible;
        if (state.selectedUnitsMustBeOfSameRegion) {
            const groups = Object.values(_.groupBy(possible, (u) => u.region.id));
            const big = groups.filter((g) => g.length >= needed);
            pool = big.length ? _.sample(big)! : _.maxBy(groups, (g) => g.length)!;
        }
        const chosen = _.sampleSize(pool, needed);
        const byRegion = new Map<string, number[]>();
        for (const u of chosen) byRegion.set(u.region.id, [...(byRegion.get(u.region.id) ?? []), u.id]);
        entireGame.onClientMessage(botUser, { type: "select-units", units: [...byRegion.entries()] });
        return true;
    }

    protected selectRegion(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectRegionGameState<any>>(SelectRegionGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        if (state.regions.length === 0) return false;
        entireGame.onClientMessage(botUser, { type: "select-region", region: _.sample(state.regions as Region[])!.id });
        return true;
    }

    protected selectOrders(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<SelectOrdersGameState<any>>(SelectOrdersGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const chosen = _.sampleSize(state.possibleRegions as Region[], state.count);
        entireGame.onClientMessage(botUser, { type: "select-orders", regions: chosen.map((r) => r.id) });
        return true;
    }

    protected resolveSingleRaidOrder(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<ResolveSingleRaidOrderGameState>(ResolveSingleRaidOrderGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const raids = state.resolveRaidOrderGameState.getRegionsWithRaidOrderOfHouse(state.house);
        if (raids.length === 0) return false;
        const [from, ot] = _.sample(raids)!;
        const targets = state.getRaidableRegions(from, ot);
        const to = Math.random() < 0.15 ? null : _.sample(targets) ?? null;
        entireGame.onClientMessage(botUser, { type: "resolve-raid", orderRegionId: from.id, targetRegionId: to ? to.id : null });
        return true;
    }

    /** Random sequence of valid recruitments, stopping at a random point. */
    protected playerMustering(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<PlayerMusteringGameState>(PlayerMusteringGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        const allowed = state.regions;
        const singleRegion = state.type === 1 || state.type === 2 || state.type === 3;
        const origins = allowed.length === 0 ? [] : singleRegion ? [_.sample(allowed)!] : allowed;
        const musterings = new BetterMap<Region, any[]>();
        for (const origin of origins) {
            const list: any[] = [];
            musterings.set(origin, list);
            for (let guard = 0; guard < 6 && Math.random() < 0.85; guard++) {
                const options = state.getValidMusteringRules(origin, musterings)
                    .flatMap((g) => g.rules.map((rule) => ({ region: g.region, rule })));
                const pick = _.sample(options);
                if (!pick) break;
                list.push({ from: pick.rule.from, to: pick.rule.to, region: pick.region });
                musterings.set(origin, [...list]); // BetterMap stores an observable copy
            }
        }
        const units: [string, { from: number | null; to: string; region: string }[]][] = musterings.entries
            .filter(([, recs]) => recs.length > 0)
            .map(([origin, recs]) => [origin.id, recs.map((m) => ({ from: m.from ? m.from.id : null, to: m.to.id, region: m.region.id }))]);
        entireGame.onClientMessage(botUser, { type: "muster", units });
        return true;
    }

    /** Remove random units until supply is satisfied, then put back any that aren't needed. */
    protected reconcileArmies(entireGame: EntireGame, botUser: User): boolean {
        const ingame = entireGame.ingameGameState;
        if (!ingame) return false;
        const state = entireGame.getChildGameState<PlayerReconcileArmiesGameState>(PlayerReconcileArmiesGameState);
        if (ingame.getControllerOfHouse(state.house) !== ingame.players.get(botUser)) return false;
        let removed = new BetterMap<Region, Unit[]>();
        for (const unit of _.shuffle(state.getAllArmyUnitsOfHouse(state.house))) {
            if (state.isEnoughToReconcile(removed)) break;
            removed.set(unit.region, [...removed.tryGet(unit.region, []), unit]);
        }
        if (!state.isEnoughToReconcile(removed)) return super.reconcileArmies(entireGame, botUser);
        for (const unit of _.shuffle(_.flatten(removed.values))) {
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
}
