// src/server/rl/spaces.ts
//
// Observation and action layout for the RL environment (6-player base game).
//
// Actions: every network decision is a sequence of atomic steps, each choosing
// one slot of a single flat action vector, restricted by a legality mask:
//
//   [ORDER x15 | REGION xR | STAY | CARD x10 | SUPPORT x3 | BID x21 | BINARY x2]
//
//   ORDER    which of the 15 base-game order tokens to put on the current region
//   REGION   a region (march: which march order to resolve / where a unit goes;
//            planning with orderMode "choose"/"intent": which region to order next,
//            or the intended target)
//   STAY     the current unit stays in its region (intent step: no target)
//   CARD     house card, by index in the house's card list (sorted by id)
//   SUPPORT  none / attacker / defender
//   BID      power tokens to bid, 0..20
//   BINARY   no / yes (leave a power token when vacating a region)
//
// Observations: Float32 [R x F region features | G global features]. Houses
// are encoded relative to the acting house: slot 0 = me, slots 1-5 = the other
// houses in canonical order. The acting house's identity is in the globals.
// House cards are the exception: they are encoded by absolute house and card
// index, so each card keeps one identity whichever house is acting.
//
// Border types (borderTypes) are not part of the observation: the learner gets
// them once from the spec and uses them as attention biases.
import World from "../../common/ingame-game-state/game-data-structure/World";
import { land, sea, port } from "../../common/ingame-game-state/game-data-structure/regionTypes";

export const HOUSE_IDS = ["baratheon", "greyjoy", "lannister", "martell", "stark", "tyrell"];
export const N_SLOTS = HOUSE_IDS.length;
export const N_ORDERS = 15;     // base-game order tokens, ids 1..15
export const MAX_CARDS = 10;
export const MAX_BID = 20;

export enum Kind {
    ORDER = 0,
    MARCH_FROM = 1,
    MARCH_UNIT = 2,
    MARCH_TOKEN = 3,
    CARD = 4,
    SUPPORT = 5,
    BID = 6,
    ORDER_REGION = 7,   // orderMode "choose"/"intent": pick the region to order next
    INTENT = 8,         // orderMode "intent": pick this round's target region (or none) before ordering
}
export const N_KINDS = 9;
export const KIND_NAMES = ["order", "march_from", "march_unit", "march_token", "card", "support", "bid", "order_region", "intent"];

// Region feature offsets (F per region).
export const RF = {
    TYPE: 0,            // 3: land / sea / port
    CASTLE: 3,          // 3: none / castle / stronghold
    CROWNS: 6,
    BARRELS: 7,
    GARRISON: 8,
    CONTROLLER: 9,      // 7: none + 6 house slots
    UNITS: 16,          // 4: footman / knight / siege / ship counts (of the controller)
    WOUNDED: 20,
    POWER_TOKEN: 21,    // 7: none + 6 slots
    CAPITAL_OF: 28,     // 6 slots
    ORDER_TYPE: 34,     // 6: none / march / support / defense / consolidate / raid (visible orders only)
    ORDER_STAR: 40,
    ORDER_MOD: 41,
    CONTEXT: 42,        // region the current step is about (region to order / march origin)
    MARCH_TARGET: 43,   // already chosen as a destination in the current march
    COMBAT_ATTACK: 44,  // attacking region of the current combat
    COMBAT_DEFEND: 45,  // defending region of the current combat
    REACH: 46,          // 6 slots: some army of that house could march here now (incl. ship transport)
    REACH_MINE: 52,     // my units that could march here / 8
    REACH_ENEMY: 53,    // the most units any single rival could march here / 8
    INTENT: 54,         // my intended target this round (orderMode "intent")
};
export const F = 55;

// Global feature offsets (G).
export const GF = {
    ME: 0,              // 6: acting house identity
    ROUND: 6,
    PHASE: 7,           // 3: planning / action / westeros
    KIND: 10,           // N_KINDS: decision kind
    SLOTS: 19,          // 6 x 11 per house slot, see SLOT_* below
    WILDLINGS: 85,
    BID_CONTEXT: 86,    // 4: iron throne / fiefdoms / king's court / wildlings
    ORDER_RESTRICTED: 90, // 15: order token banned by a planning restriction
    UNIT_TYPE: 105,     // 4: type of the unit being moved
    COMBAT: 109,        // 4: I attack / I defend / my strength / their strength
    VSB: 113,           // 2: I hold the Valyrian Steel Blade / it is used
    CARDS_HELD: 115,    // 6 houses (absolute order) x MAX_CARDS: card still in hand
    ORDERS_LEFT: 175,   // 15: order token still available to me (planning only)
    STARS_LEFT: 190,    // star orders I may still place / 3 (planning only)
};
export const SLOT = { POWER: 0, SUPPLY: 1, CASTLES: 2, THRONE: 3, FIEFDOMS: 4, COURT: 5, CARDS: 6 /* 5: available cards by strength 0-4 */ };
export const SLOT_SIZE = 11;
export const G = 191;

export interface Layout {
    regionIds: string[];
    regionIndex: Map<string, number>;
    R: number;
    obsDim: number;
    actDim: number;
    off: { order: number; region: number; stay: number; card: number; support: number; bid: number; binary: number };
}

export function makeLayout(world: World): Layout {
    const regionIds = [...world.regions.keys].sort();
    const R = regionIds.length;
    const off = {
        order: 0,
        region: N_ORDERS,
        stay: N_ORDERS + R,
        card: N_ORDERS + R + 1,
        support: N_ORDERS + R + 1 + MAX_CARDS,
        bid: N_ORDERS + R + 1 + MAX_CARDS + 3,
        binary: N_ORDERS + R + 1 + MAX_CARDS + 3 + MAX_BID + 1,
    };
    return {
        regionIds,
        regionIndex: new Map(regionIds.map((id, i) => [id, i])),
        R,
        obsDim: R * F + G,
        actDim: off.binary + 2,
        off,
    };
}

/** Border type between regions i and j (R x R), for attention biases. */
export const BORDER = { NONE: 0, SELF: 1, LAND_LAND: 2, LAND_SEA: 3, SEA_SEA: 4, PORT: 5 };
export const N_BORDER_TYPES = 6;

export function borderTypes(world: World, layout: Layout): number[][] {
    const R = layout.R;
    const t: number[][] = Array.from({ length: R }, () => new Array(R).fill(BORDER.NONE));
    for (let i = 0; i < R; i++) {
        const a = world.regions.get(layout.regionIds[i]);
        t[i][i] = BORDER.SELF;
        for (const b of world.getNeighbouringRegions(a)) {
            const j = layout.regionIndex.get(b.id)!;
            const kinds = [a.type, b.type];
            t[i][j] = kinds.includes(port) ? BORDER.PORT
                : kinds[0] === land && kinds[1] === land ? BORDER.LAND_LAND
                : kinds[0] === sea && kinds[1] === sea ? BORDER.SEA_SEA : BORDER.LAND_SEA;
        }
    }
    return t;
}
