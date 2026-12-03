import _ from "lodash";
import { BotClass } from "../server/bot/seatBots";
import SimpleBot from "../server/bot/SimpleBot";
import SmartBot from "../server/bot/SmartBot";
import SmartBotV2_0 from "../server/bot/SmartBotV2_0";
import RandomBot from "../server/bot/RandomBot";
import { variantClasses } from "../server/bot/smartBotVariants";

const six = (c: BotClass): BotClass[] => [c, c, c, c, c, c];
/** One `hero` seat among five `field` seats (seats are shuffled per game). */
const oneAmong = (hero: BotClass, field: BotClass): BotClass[] => [field, field, field, field, field, hero];

/** Fixed lineups. */
export const botLineups: Record<string, BotClass[]> = {
  allsimple: six(SimpleBot),
  onesmart: oneAmong(SmartBot, SimpleBot),
  // 3v3: SmartBot vs SimpleBot with equal seat counts (chance = 50% per class).
  halfsmart: [SimpleBot, SimpleBot, SimpleBot, SmartBot, SmartBot, SmartBot],
  onesimple: oneAmong(SimpleBot, SmartBot),
  allsmart: six(SmartBot),
  allrandom: six(RandomBot),
  onerandom: oneAmong(RandomBot, SimpleBot),
  randomvssmart: oneAmong(RandomBot, SmartBot),
  // Current SmartBot vs the frozen v2.0 release, both directions.
  onesmartvsv20: oneAmong(SmartBot, SmartBotV2_0),
  onev20vssmart: oneAmong(SmartBotV2_0, SmartBot),
  allv20: six(SmartBotV2_0),
  // For watching: SmartBot v2.0 plus the five strongest variants vs SmartBot.
  showcase: [SmartBot, variantClasses.Admiral, variantClasses.Courtier, variantClasses.Besieger,
             variantClasses.Kingslayer, variantClasses.Castellan],
};

// ---------------------------------------------------------------------------
// Opponent pool for training: mostly SmartBot and its themed variants, with a
// little SimpleBot and a rare RandomBot as noise.
// ---------------------------------------------------------------------------

export interface PoolMix {
  random: number;   // RandomBot
  simple: number;   // SimpleBot
  smart: number;    // SmartBot v2.0
  variants: number; // one of the themed variants, uniformly
}

export const DEFAULT_POOL_MIX: Readonly<PoolMix> = Object.freeze({
  random: 0.015,
  simple: 0.035,
  smart: 0.3,
  variants: 0.65,
});

export function sampleOpponent(mix: PoolMix = DEFAULT_POOL_MIX): BotClass {
  const total = mix.random + mix.simple + mix.smart + mix.variants;
  let x = Math.random() * total;
  if ((x -= mix.random) < 0) return RandomBot;
  if ((x -= mix.simple) < 0) return SimpleBot;
  if ((x -= mix.smart) < 0) return SmartBot;
  return _.sample(Object.values(variantClasses))!;
}

export function samplePoolLineup(seats = 6, mix: PoolMix = DEFAULT_POOL_MIX): BotClass[] {
  return _.times(seats, () => sampleOpponent(mix));
}

// ---------------------------------------------------------------------------
// Lineup names, resolved per game (sampled lineups differ every game).
//   pool                     6 seats from the training pool
//   onesmartvspool           SmartBot + 5 pool seats
//   allvariants              6 distinct variants
//   variant:<Name>           1 variant + 5 SmartBot
//   variantvssimple:<Name>   1 variant + 5 SimpleBot
//   mix:<k>                  k pool seats + (5 - k) SimpleBot, then a 6th pool seat;
//                            with one agent seat (which takes the first 5) this is
//                            the RL opponent ladder, k = 0 (all SimpleBot) .. 5 (all pool)
//   <fixed>                  any key of botLineups
// ---------------------------------------------------------------------------

export function lineupSampler(name: string = "allsimple"): () => BotClass[] {
  if (botLineups[name]) return () => botLineups[name];
  if (name === "pool") return () => samplePoolLineup(6);
  if (name === "onesmartvspool") return () => [SmartBot, ...samplePoolLineup(5)];
  if (name === "allvariants") return () => _.sampleSize(Object.values(variantClasses), 6);
  const [kind, variant] = name.split(":");
  if (kind === "mix") {
    const k = parseInt(variant, 10);
    if (!(k >= 0 && k <= 5)) throw new Error(`mix:<k> needs 0 <= k <= 5, got "${name}"`);
    return () => [...samplePoolLineup(k), ..._.times(5 - k, () => SimpleBot), ...samplePoolLineup(1)];
  }
  const vcls = variant ? variantClasses[variant] : undefined;
  if (vcls) {
    if (kind === "variant") return () => oneAmong(vcls, SmartBot);
    if (kind === "variantvssimple") return () => oneAmong(vcls, SimpleBot);
  }
  throw new Error(
    `Unknown bot lineup "${name}". Fixed: ${Object.keys(botLineups).join(", ")}; ` +
    `sampled: pool, onesmartvspool, allvariants, variant:<Name>, variantvssimple:<Name> ` +
    `(variants: ${Object.keys(variantClasses).join(", ")})`
  );
}

/** One concrete lineup (sampled lineups are drawn once). Used by the live server. */
export function getBotLineup(name: string = "allsimple"): BotClass[] {
  return lineupSampler(name)();
}
