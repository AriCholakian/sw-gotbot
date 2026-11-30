"""Per-seat trajectory bookkeeping and GAE for the AGoT env.

Each (env index, house) has its own trajectory. The env reports reward events
{house, reward, done}: a reward belongs to that house's most recent decision
(shaping accrued since then, or the terminal win reward). A decision's
bootstrap value is the value estimate at that house's *next* decision, or 0
at the end of the game. Transitions whose next value isn't known yet stay
open and carry over to the next rollout, so no data is discarded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Step:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    reward: float = 0.0
    next_value: float | None = None  # None until known
    done: bool = False


@dataclass
class Trajectory:
    steps: list[Step] = field(default_factory=list)


class RolloutStore:
    def __init__(self, gamma: float, lam: float):
        self.gamma, self.lam = gamma, lam
        self.open: dict[tuple[int, str], Trajectory] = {}
        self.closed: list[Trajectory] = []

    def apply_events(self, env: int, events: list[dict]) -> None:
        for ev in events:
            traj = self.open.get((env, ev["house"]))
            if traj is None or not traj.steps:
                continue
            last = traj.steps[-1]
            last.reward += ev["reward"]
            if ev["done"]:
                last.next_value = 0.0
                last.done = True
                self.closed.append(traj)
                del self.open[(env, ev["house"])]

    def add_decision(self, env: int, house: str, obs, mask, action: int, logp: float, value: float) -> None:
        traj = self.open.setdefault((env, house), Trajectory())
        if traj.steps:
            traj.steps[-1].next_value = value  # bootstrap previous decision with this one's value
        traj.steps.append(Step(obs, mask, action, logp, value))

    def build_batch(self) -> dict[str, np.ndarray] | None:
        """GAE over all complete transitions; open tails carry over to the next rollout."""
        segments: list[list[Step]] = [t.steps for t in self.closed]
        carry: dict[tuple[int, str], Trajectory] = {}
        for key, traj in self.open.items():
            complete = [s for s in traj.steps if s.next_value is not None]
            if complete:
                segments.append(complete)
            carry[key] = Trajectory([s for s in traj.steps if s.next_value is None])
        self.closed, self.open = [], carry

        steps: list[Step] = []
        advantages: list[float] = []
        for seg in segments:
            adv = np.zeros(len(seg), dtype=np.float32)
            running = 0.0
            for i in range(len(seg) - 1, -1, -1):
                s = seg[i]
                delta = s.reward + self.gamma * s.next_value - s.value
                running = delta + (0.0 if s.done else self.gamma * self.lam * running)
                adv[i] = running
            steps.extend(seg)
            advantages.extend(adv.tolist())
        if not steps:
            return None
        adv = np.asarray(advantages, dtype=np.float32)
        values = np.asarray([s.value for s in steps], dtype=np.float32)
        return {
            "obs": np.stack([s.obs for s in steps]),
            "mask": np.stack([s.mask for s in steps]),
            "action": np.asarray([s.action for s in steps], dtype=np.int64),
            "logp": np.asarray([s.logp for s in steps], dtype=np.float32),
            "value": values,
            "adv": adv,
            "ret": adv + values,
        }
