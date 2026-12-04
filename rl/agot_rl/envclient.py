"""Client for the TypeScript env server (src/server/rl/envServer.ts).

Each EnvProcess runs K games in one Node process. VecEnv drives several
processes: step() sends actions to all of them first (they step in parallel)
and then collects the results.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GAME_SERVER_DIR = Path(__file__).resolve().parents[2] / "agot-bg-game-server"
ENV_SERVER_JS = GAME_SERVER_DIR / "build/headless/src/server/rl/envServer.js"


@dataclass
class Batch:
    obs: np.ndarray        # float32 [N, obsDim]
    masks: np.ndarray      # bool    [N, actDim]
    houses: list           # acting house per env
    kinds: list            # decision kind per env
    events: list           # per env: list of {house, reward, done}
    episodes: list         # per env: finished-episode summary or None
    agent_houses: list     # per env: houses of the env's agent seats, seat order (seat 0 first)


class EnvProcess:
    def __init__(self, envs: int = 16, agents: int = 1, opponents: str = "pool", seed: int = 1, shaping: float = 0.1,
                 rank_reward: float = 0.0, mid_shaping: float = 0.0, agent_house: str = "", export_dir: str = "",
                 order_mode: str = "fixed"):
        args = ["node", str(ENV_SERVER_JS), "--envs", str(envs), "--agents", str(agents),
                "--opponents", opponents, "--seed", str(seed), "--shaping", str(shaping),
                "--rank-reward", str(rank_reward), "--mid-shaping", str(mid_shaping), "--order-mode", order_mode]
        if agent_house:
            args += ["--agent-house", agent_house]
        if export_dir:
            args += ["--export-dir", str(Path(export_dir).resolve())]
        env = {k: v for k, v in os.environ.items()}
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=GAME_SERVER_DIR, env=env)
        self.n = envs
        self.spec = self._request({"cmd": "spec"})
        self.obs_dim, self.act_dim = self.spec["obsDim"], self.spec["actDim"]

    # -- framing
    def _write(self, payload: bytes) -> None:
        self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()

    def _read(self) -> bytes:
        head = self.proc.stdout.read(4)
        if len(head) < 4:
            raise EOFError("env server closed")
        (n,) = struct.unpack("<I", head)
        return self.proc.stdout.read(n)

    def _request(self, msg: dict) -> dict:
        self._write(json.dumps(msg).encode())
        return json.loads(self._read())

    # -- split send/receive so several processes can step in parallel
    def send_reset(self) -> None:
        self._write(b'{"cmd":"reset"}')

    def send_step(self, actions: np.ndarray) -> None:
        self._write(json.dumps({"cmd": "step", "actions": [int(a) for a in actions]}).encode())

    def receive(self) -> Batch:
        header = json.loads(self._read())
        obs = np.frombuffer(self._read(), dtype=np.float32).reshape(self.n, self.obs_dim)
        masks = np.frombuffer(self._read(), dtype=np.uint8).reshape(self.n, self.act_dim).astype(bool)
        return Batch(obs, masks, header["houses"], header["kinds"], header["events"], header["episodes"],
                     header.get("agentHouses") or [[] for _ in range(self.n)])

    def set_config(self, **cfg) -> dict:
        return self._request({"cmd": "config", **cfg})

    def close(self) -> None:
        try:
            self._write(b'{"cmd":"close"}')
        except (BrokenPipeError, OSError):
            pass
        self.proc.wait(timeout=10)


@dataclass
class ProcSpec:
    """A group of identical env processes.

    agents seats are played by the learner (its decisions are trained on);
    snapshots more seats are played by frozen past versions of it (decisions
    not trained on); the rest come from the opponents lineup.
    """
    count: int
    envs: int = 24
    agents: int = 6
    snapshots: int = 0
    opponents: str = "pool"
    shaping: float = 0.1
    rank_reward: float = 0.0
    mid_shaping: float = 0.0
    agent_house: str = ""   # "", "rotate" or a house id (first agent seat)
    export_dir: str = ""    # save finished games for the web UI
    order_mode: str = "fixed"  # "fixed" | "choose" | "intent" (see AgotEnv.ts OrderMode)

    @property
    def label(self) -> str:
        """Lineup name for statistics: the bot lineup, or snap:k for k past-self seats plus pool bots."""
        if self.snapshots:
            assert self.opponents == "pool", "snapshot seats are only combined with pool bots"
            return f"snap:{self.snapshots}"
        return self.opponents


class VecEnv:
    """Several env processes, possibly with different configs (specs), stepped together."""

    def __init__(self, processes: int = 0, envs_per_process: int = 16, specs: list[ProcSpec] | None = None, seed: int = 1, **kw):
        if specs is None:
            specs = [ProcSpec(count=processes, envs=envs_per_process, **kw)]
        self.procs: list[EnvProcess] = []
        self.proc_spec: list[ProcSpec] = []
        for spec in specs:
            for _ in range(spec.count):
                i = len(self.procs)
                self.procs.append(EnvProcess(envs=spec.envs, agents=spec.agents + spec.snapshots, opponents=spec.opponents,
                                             seed=seed + 1000 * i, shaping=spec.shaping,
                                             rank_reward=spec.rank_reward, mid_shaping=spec.mid_shaping,
                                             agent_house=spec.agent_house, export_dir=spec.export_dir,
                                             order_mode=spec.order_mode))
                self.proc_spec.append(spec)
        self.obs_dim, self.act_dim = self.procs[0].obs_dim, self.procs[0].act_dim
        self.spec = self.procs[0].spec
        self.n = sum(p.n for p in self.procs)
        # Which spec each env index belongs to (for per-opponent statistics).
        self.env_spec: list[ProcSpec] = [s for p, s in zip(self.procs, self.proc_spec) for _ in range(p.n)]

    def _collect(self) -> Batch:
        parts = [p.receive() for p in self.procs]
        return Batch(
            np.concatenate([b.obs for b in parts]),
            np.concatenate([b.masks for b in parts]),
            sum((b.houses for b in parts), []),
            sum((b.kinds for b in parts), []),
            sum((b.events for b in parts), []),
            sum((b.episodes for b in parts), []),
            sum((b.agent_houses for b in parts), []),
        )

    def reset(self) -> Batch:
        for p in self.procs:
            p.send_reset()
        return self._collect()

    def step(self, actions: np.ndarray) -> Batch:
        k = 0
        for p in self.procs:
            p.send_step(actions[k:k + p.n])
            k += p.n
        return self._collect()

    def set_mid_shaping(self, x: float) -> None:
        """Change the midgame shaping scale in every env (between steps only)."""
        for p in self.procs:
            p.set_config(midShaping=float(x))

    def close(self) -> None:
        for p in self.procs:
            p.close()
