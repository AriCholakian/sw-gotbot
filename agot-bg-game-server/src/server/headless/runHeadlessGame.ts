// src/server/headless/runHeadlessGame.ts
import { withSeed } from "./seededRandom";
import { v4 } from "uuid";
import _ from "lodash";
import EntireGame from "../../common/EntireGame";
import BotManager from "../bot/BotManager";
import SimpleBot from "../bot/SimpleBot";
import { createBotUser } from "../bot/BotUser";
import { seatBots, BotClass } from "../bot/seatBots";
import ActionGameState from "../../common/ingame-game-state/action-game-state/ActionGameState";
import { GameSettings } from "../../common/GameSettings";
import PlayerMusteringGameState, { PlayerMusteringType } from "../../common/ingame-game-state/westeros-game-state/mustering-game-state/player-mustering-game-state/PlayerMusteringGameState";
import GameEndedGameState from "../../common/ingame-game-state/game-ended-game-state/GameEndedGameState";

export interface RunHeadlessGameOptions {
  bots?: BotClass[];
  maxSteps?: number;
  /** Overrides on top of BASE_GAME_SETTINGS (e.g. to test with expansions). */
  settings?: Partial<GameSettings>;
  /** Seed for Math.random (decks, shuffles, bot randomness): same seed + bots = same game.
   *  Requires seededRandom to be imported first by the entry point. */
  seed?: number;
}

/**
 * Vanilla 6-player base game. GameSettings' own defaults are the Mother of
 * Dragons ones (vassals, Iron Bank, sea orders, gifting); the lobby switches
 * them off when a player picks the base game, but setting setupId directly
 * does not, so do it explicitly here.
 */
export const BASE_GAME_SETTINGS: Readonly<Partial<GameSettings>> = Object.freeze({
  setupId: "base-game",
  playerCount: 6,
  pbem: true,
  onlyLive: false,
  vassals: false,
  ironBank: false,
  seaOrderTokens: false,
  allowGiftingPowerTokens: false,
});

export interface HouseResult {
  houseId: string;
  bot: string;          // controller class name, e.g. "SmartBot"
  victoryPoints: number; // castles/strongholds held at game end
  supply: number;
  powerTokens: number;
  // Behaviour stats from the game log, for checking what a bot actually does.
  attacks: number;        // combats started as attacker
  attacksWon: number;
  defenses: number;       // combats as defender
  defensesHeld: number;
  capitalLost: boolean;   // capital held by someone else at game end
  units: number;          // units on the board at game end
  ships: number;
  ordersPlaced: Record<string, number>; // order category -> count over the game
  ordersByKind: Record<string, number>; // "<land|sea|port>:<category>[*]" -> count (* = starred)
  raidsWithoutTarget: number;  // Raid orders with nothing they could raid when revealed
  starCpMusters: number;       // starred Consolidate Power orders resolved as mustering
  siegeMustered: [number, number, number]; // siege engines mustered in rounds 1-3, 4-6, 7-10
}

export interface HeadlessGameResult {
  entireGame: EntireGame;
  finished: boolean;
  winnerHouseId: string | null;
  winnerBot: string | null;
  turn: number;
  steps: number;
  endState: string;     // leaf state name; useful when a game stalls
  stallReason: string | null;
  houses: HouseResult[];
}

export function runHeadlessGame(options: RunHeadlessGameOptions = {}): HeadlessGameResult {
  return withSeed(options.seed, () => runGame(options));
}

function runGame(options: RunHeadlessGameOptions): HeadlessGameResult {
  const bots =
    options.bots ?? [SimpleBot, SimpleBot, SimpleBot, SimpleBot, SimpleBot, SimpleBot];
  const maxSteps = options.maxSteps ?? 20000;

  const ownerId = "owner-proxy";
  const entireGame = new EntireGame(v4(), ownerId, "Headless Self-Play");
  entireGame.publicChatRoomId = "unused";
  Object.assign(entireGame.gameSettings, BASE_GAME_SETTINGS, options.settings ?? {});

  entireGame.firstStart();

  const owner = createBotUser(entireGame, ownerId, "Owner");
  const manager = new BotManager();

  seatBots(entireGame, manager, bots);

  // Every accepted client message produces at least one server message, so a
  // bot that "acts" without any server message going out sent something the
  // engine rejected. A few of those in a row means it's stuck in a loop.
  let serverMessages = 0;
  entireGame.onSendServerMessage = () => { serverMessages++; };

  entireGame.onClientMessage(owner, { type: "launch-game" });

  // Order mix per house: sampled once per round when orders are revealed.
  const ordersPlaced = new Map<string, Record<string, number>>();
  let countedTurn = -1;
  const ordersByKind = new Map<string, Record<string, number>>();
  const raidsWithoutTarget = new Map<string, number>();
  const starCpMusters = new Map<string, number>();
  const bump = (m: Map<string, Record<string, number>>, house: string, key: string) => {
    const rec = m.get(house) ?? {};
    rec[key] = (rec[key] ?? 0) + 1;
    m.set(house, rec);
  };
  const countOrders = () => {
    const ig = entireGame.ingameGameState;
    if (!ig || ig.game.turn === countedTurn || !entireGame.hasChildGameState(ActionGameState)) return;
    countedTurn = ig.game.turn;
    const board = entireGame.getChildGameState<ActionGameState>(ActionGameState).ordersOnBoard;
    for (const [region, order] of board.entries) {
      const owner = region.getController();
      if (!owner) continue;
      const cat = order.type.constructor.name.replace("OrderType", "");
      bump(ordersPlaced, owner.id, cat);
      bump(ordersByKind, owner.id, `${region.type.id}:${cat}${order.type.starred ? "*" : ""}`);
      if (cat === "Raid") {
        // Same reach rule as ResolveSingleRaidOrderGameState.getRaidableRegions.
        const canHit = ig.world.getNeighbouringRegions(region).some((n) =>
          n.getController() !== owner && board.has(n) &&
          (n.type.kind === region.type.kind || region.type.canAdditionalyRaid === n.type.kind));
        if (!canHit) raidsWithoutTarget.set(owner.id, (raidsWithoutTarget.get(owner.id) ?? 0) + 1);
      }
    }
  };
  const countStarCpMuster = () => {
    const leaf: any = entireGame.leafState;
    if (leaf instanceof PlayerMusteringGameState && leaf.type === PlayerMusteringType.STARRED_CONSOLIDATE_POWER) {
      starCpMusters.set(leaf.house.id, (starCpMusters.get(leaf.house.id) ?? 0) + 1);
    }
  };

  let steps = 0;
  let noProgressSteps = 0;
  let stallReason: string | null = null;
  while (!entireGame.ingameGameState?.isEndedOrCancelled && steps < maxSteps) {
    const before = serverMessages;
    countStarCpMuster();
    if (!manager.step(entireGame)) {
      stallReason = "no-bot-could-act";
      break;
    }
    steps++;
    countOrders();
    noProgressSteps = serverMessages === before ? noProgressSteps + 1 : 0;
    if (noProgressSteps >= 5) {
      stallReason = "rejected-actions";
      break;
    }
  }
  if (!stallReason && steps >= maxSteps) stallReason = "max-steps";
  if (stallReason) {
    // Name the bot(s) the game was waiting on, so stalls are attributable.
    try {
      const waiting = entireGame.leafState.getWaitedUsers()
        .map((u) => manager.controllerOf(u.id)?.constructor.name ?? u.id);
      stallReason += ` waiting on ${_.uniq(waiting).join(",") || "nobody"}`;
    } catch {
      // leaf state may not support getWaitedUsers
    }
  }

  const ingame = entireGame.ingameGameState;
  const game = ingame?.game;
  const ended = ingame?.childGameState instanceof GameEndedGameState
    ? (ingame.childGameState as GameEndedGameState)
    : null;

  const botNameOf = (houseId: string) =>
    manager.controllerOf(`bot-${houseId}`)?.constructor.name ?? "unknown";

  const stats = new Map<string, { attacks: number; attacksWon: number; defenses: number; defensesHeld: number }>();
  const statOf = (id: string) => {
    if (!stats.has(id)) stats.set(id, { attacks: 0, attacksWon: 0, defenses: 0, defensesHeld: 0 });
    return stats.get(id)!;
  };
  const siege = new Map<string, [number, number, number]>();
  let logTurn = 0;
  let pendingAttack: { attacker: string; defender: string | null } | null = null;
  for (const log of ingame?.gameLogManager.logs ?? []) {
    const d: any = log.data;
    if (d.type === "turn-begin") logTurn = d.turn;
    else if (d.type === "player-mustered") {
      const n = _.sum((d.musterings as [string, { to: string }[]][]).map(([, ms]) => ms.filter((m) => m.to === "siege-engine").length));
      if (n > 0) {
        const rec = siege.get(d.house) ?? [0, 0, 0];
        rec[logTurn <= 3 ? 0 : logTurn <= 6 ? 1 : 2] += n;
        siege.set(d.house, rec);
      }
    } else if (d.type === "attack") pendingAttack = { attacker: d.attacker, defender: d.attacked };
    else if (d.type === "combat-result" && pendingAttack) {
      const a = statOf(pendingAttack.attacker);
      a.attacks++;
      if (d.winner === pendingAttack.attacker) a.attacksWon++;
      if (pendingAttack.defender) {
        const df = statOf(pendingAttack.defender);
        df.defenses++;
        if (d.winner === pendingAttack.defender) df.defensesHeld++;
      }
      pendingAttack = null;
    }
  }

  const houses: HouseResult[] = game
    ? game.houses.values.map((h) => {
        const units = game.world.getUnitsOfHouse(h);
        const capital = game.world.regions.values.find((r) => r.superControlPowerToken === h);
        return {
          houseId: h.id,
          bot: botNameOf(h.id),
          victoryPoints: game.getVictoryPoints(h),
          supply: h.supplyLevel,
          powerTokens: h.powerTokens,
          ...statOf(h.id),
          capitalLost: capital ? capital.getController() !== h : false,
          units: units.length,
          ships: units.filter((u) => u.type.id === "ship").length,
          ordersPlaced: ordersPlaced.get(h.id) ?? {},
          ordersByKind: ordersByKind.get(h.id) ?? {},
          raidsWithoutTarget: raidsWithoutTarget.get(h.id) ?? 0,
          starCpMusters: starCpMusters.get(h.id) ?? 0,
          siegeMustered: siege.get(h.id) ?? [0, 0, 0],
        };
      })
    : [];

  return {
    entireGame,
    finished: ended != null,
    winnerHouseId: ended?.winner.id ?? null,
    winnerBot: ended ? botNameOf(ended.winner.id) : null,
    turn: game?.turn ?? 0,
    steps,
    endState: entireGame.leafState.constructor.name,
    stallReason: ended ? null : stallReason,
    houses,
  };
}
