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
//   REGION   a region (march: which march order to resolve / where a unit goes)
//   STAY     the current unit stays in its region
//   CARD     house card, by index in the house's card list (sorted by id)
//   SUPPORT  none / attacker / defender
//   BID      power tokens to bid, 0..20
//   BINARY   no / yes (leave a power token when vacating a region)
//
// Observations: Float32 [R x F region features | G global features]. Houses
// are encoded relative to the acting house: slot 0 = me, slots 1-5 = the other
// houses in canonical order. The acting house's identity is in the globals.
import World from "../../common/ingame-game-state/game-data-structure/World";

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
}
export const N_KINDS = 7;
export const KIND_NAMES = ["order", "march_from", "march_unit", "march_token", "card", "support", "bid"];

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
};
export const F = 46;

// Global feature offsets (G).
export const GF = {
    ME: 0,              // 6: acting house identity
    ROUND: 6,
    PHASE: 7,           // 3: planning / action / westeros
    KIND: 10,           // 7: decision kind
    SLOTS: 17,          // 6 x 11 per house slot, see SLOT_* below
    WILDLINGS: 83,
    BID_CONTEXT: 84,    // 4: iron throne / fiefdoms / king's court / wildlings
    ORDER_RESTRICTED: 88, // 15: order token banned by a planning restriction
    UNIT_TYPE: 103,     // 4: type of the unit being moved
    COMBAT: 107,        // 4: I attack / I defend / my strength / their strength
    VSB: 111,           // 2: I hold the Valyrian Steel Blade / it is used
};
export const SLOT = { POWER: 0, SUPPLY: 1, CASTLES: 2, THRONE: 3, FIEFDOMS: 4, COURT: 5, CARDS: 6 /* 5: available cards by strength 0-4 */ };
export const SLOT_SIZE = 11;
export const G = 113;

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
