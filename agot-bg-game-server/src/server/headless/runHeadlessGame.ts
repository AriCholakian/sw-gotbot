// src/server/headless/runHeadlessGame.ts
import { v4 } from "uuid";
import _ from "lodash";
import EntireGame from "../../common/EntireGame";
import BotManager from "../bot/BotManager";
import SimpleBot from "../bot/SimpleBot";
import { createBotUser } from "../bot/BotUser";
import { seatBots, BotClass } from "../bot/seatBots";
import ActionGameState from "../../common/ingame-game-state/action-game-state/ActionGameState";
import GameEndedGameState from "../../common/ingame-game-state/game-ended-game-state/GameEndedGameState";

export interface RunHeadlessGameOptions {
  bots?: BotClass[];
  maxSteps?: number;
}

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
  const bots =
    options.bots ?? [SimpleBot, SimpleBot, SimpleBot, SimpleBot, SimpleBot, SimpleBot];
  const maxSteps = options.maxSteps ?? 20000;

  const ownerId = "owner-proxy";
  const entireGame = new EntireGame(v4(), ownerId, "Headless Self-Play");
  entireGame.publicChatRoomId = "unused";
  entireGame.gameSettings.pbem = true;
  entireGame.gameSettings.onlyLive = false;
  entireGame.gameSettings.playerCount = 6;
  entireGame.gameSettings.setupId = "base-game";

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
  const countOrders = () => {
    const ig = entireGame.ingameGameState;
    if (!ig || ig.game.turn === countedTurn || !entireGame.hasChildGameState(ActionGameState)) return;
    countedTurn = ig.game.turn;
    for (const [region, order] of entireGame.getChildGameState<ActionGameState>(ActionGameState).ordersOnBoard.entries) {
      const owner = region.getController();
      if (!owner) continue;
      const rec = ordersPlaced.get(owner.id) ?? {};
      const cat = order.type.constructor.name.replace("OrderType", "");
      rec[cat] = (rec[cat] ?? 0) + 1;
      ordersPlaced.set(owner.id, rec);
    }
  };

  let steps = 0;
  let noProgressSteps = 0;
  let stallReason: string | null = null;
  while (!entireGame.ingameGameState?.isEndedOrCancelled && steps < maxSteps) {
    const before = serverMessages;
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
  let pendingAttack: { attacker: string; defender: string | null } | null = null;
  for (const log of ingame?.gameLogManager.logs ?? []) {
    const d: any = log.data;
    if (d.type === "attack") pendingAttack = { attacker: d.attacker, defender: d.attacked };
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
