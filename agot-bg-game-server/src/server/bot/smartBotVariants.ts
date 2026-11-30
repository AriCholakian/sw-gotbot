// src/server/bot/smartBotVariants.ts
//
// Themed SmartBot variants: the same v2.0 engine with different weights, used
// to give RL / self-play training a diverse field of opponents. Each variant
// has a small temperature so it doesn't play identically every game.
import { SmartBotBase, SmartBotWeights } from "./SmartBot";
import { BotClass } from "./seatBots";

export interface VariantSpec {
    name: string;
    theme: string;
    weights: Partial<SmartBotWeights>;
}

export const SMARTBOT_VARIANTS: VariantSpec[] = [
    {
        name: "Warlord",
        theme: "Aggressive: attacks on thin margins, cheap losses, light home guard.",
        weights: {
            attackMargin: -1.5, lossCostPerStrength: 0.6, marchMult: 1.4, positionalWeight: 1.4,
            threatDefenseWeight: 0.5, garrisonSafety: 0.6, knightValue: 2.8, temperature: 0.2,
        },
    },
    {
        name: "Castellan",
        theme: "Defensive: holds what it has, big garrisons, defense and support orders at home.",
        weights: {
            attackMargin: 1.5, threatDefenseWeight: 2.2, supportDefenseWeight: 2, garrisonSafety: 1.5,
            capitalBonus: 8, lossCostPerStrength: 1.8, temperature: 0.2,
        },
    },
    {
        name: "Turtle",
        theme: "Barely expands: only sure fights, consolidates power, rarely leaves home.",
        weights: {
            attackMargin: 3, marchMult: 0.6, positionalWeight: 0, captureWeight: 0.6,
            threatDefenseWeight: 2.5, garrisonSafety: 2, cpMult: 1.6, capitalBonus: 10, temperature: 0.15,
        },
    },
    {
        name: "Admiral",
        theme: "Naval: values seas highly, musters ships, attacks at sea on thinner margins.",
        weights: {
            seaValueMult: 3, seaPerCoast: 1, shipValue: 2.2, shipContestedValue: 3,
            footmanValue: 1, knightValue: 1.8, navalAttackMargin: 0, coveredSupportBase: 1.5, temperature: 0.2,
        },
    },
    {
        name: "Banker",
        theme: "Power hoarder: consolidates heavily, bids little, keeps a large token reserve.",
        weights: {
            cpMult: 2.5, cpBase: 1.5, bidShares: [0.05, 0.1, 0.2], wildlingShares: [0.05, 0.1, 0.2],
            powerTokenReserve: 6, raidMult: 0.7, temperature: 0.2,
        },
    },
    {
        name: "Courtier",
        theme: "Track climber: bids big for Iron Throne / Fiefdoms / King's Court, consolidates to fund it.",
        weights: {
            bidShares: [0.5, 0.6, 0.9], wildlingShares: [0.2, 0.35, 0.6], cpMult: 1.6, temperature: 0.2,
        },
    },
    {
        name: "Raider",
        theme: "Harasser: raids enemy orders wherever possible, steals power.",
        weights: { raidBase: 3, raidMult: 2, cpMult: 0.8, temperature: 0.2 },
    },
    {
        name: "Kingslayer",
        theme: "Leader hunter: attacks whoever leads on castles and backs anyone fighting the leader.",
        weights: { leaderHunt: 4, attackMargin: -0.5, supportOthers: 1, temperature: 0.2 },
    },
    {
        name: "Landgrabber",
        theme: "Expansionist: spreads out over empty land, crowns and supply, footmen everywhere, early siege.",
        weights: {
            captureWeight: 2, landRegion: 3, crown: 2, barrel: 2, castle: 6,
            positionalWeight: 1.2, footmanValue: 1.8, siegeEarlyMult: 0.7, siegeMidMult: 0.9, temperature: 0.2,
        },
    },
    {
        name: "Besieger",
        theme: "Castle rusher: castles above all, siege engines from the start, knights.",
        weights: {
            castle: 14, siegeValue: 4, siegeEarlyMult: 0.9, siegeMidMult: 1, knightValue: 2.8, attackMargin: -0.5,
            landRegion: 0.5, temperature: 0.2,
        },
    },
    {
        name: "Gambler",
        theme: "Erratic: sensible options but picked with high randomness.",
        weights: { temperature: 1.2, attackMargin: -1 },
    },
];

/** Build a bot class for a variant; its class name is the variant name (used in results). */
export function makeVariantClass(spec: VariantSpec): BotClass {
    const cls = class extends SmartBotBase {
        constructor() {
            super(spec.weights);
        }
    };
    Object.defineProperty(cls, "name", { value: spec.name });
    return cls as unknown as BotClass;
}

export const variantClasses: Record<string, BotClass> = Object.fromEntries(
    SMARTBOT_VARIANTS.map((v) => [v.name, makeVariantClass(v)])
);

