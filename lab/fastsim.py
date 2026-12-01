"""Fast, referee-faithful bout runner for strategy search.

Physics, servos, referee and observations are the kit's own code (duckfight.engine.Duel,
vendor.actuator.Servos, referee.Referee). Only two things change, neither touching numerics:
  * ONNX inference skips the per-call threading.Timer guard (one thread spawned per call);
  * name lookups done every step in Duel.observation are cached.
`check_identity()` proves bit-identical verdicts/elapsed/contact against the official evaluator.

Fighters can be (a) any ONNX file, (b) a Python commander driving a frozen walker ONNX
(`CommanderPolicy`) — used for fast search, then compiled to ONNX for the official check.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

KIT = Path(__file__).resolve().parents[1] / "duckfight-sumo"
sys.path.insert(0, str(KIT / "src"))

from duckfight.config import HOME, Rules, robot_directory  # noqa: E402
from duckfight.engine import Duel  # noqa: E402
from duckfight.match import round_seed  # noqa: E402
from duckfight.policy import HoldPolicy, OnnxPolicy, commands  # noqa: E402
from duckfight.scene import build_arena  # noqa: E402

POLICIES = KIT / "policies"


class FastOnnx:
    """Same session options as OnnxPolicy, no Timer thread per call."""

    def __init__(self, path):
        ref = OnnxPolicy(Path(path))
        self.session, self.width, self.scale, self.home = ref.session, ref.width, ref.scale, ref.home
        self.input_name, self.output_name = ref.input_name, ref.output_name
        self.name = Path(path).stem

    def act(self, obs):
        return self.session.run([self.output_name], {self.input_name: obs[None].astype(np.float32)})[0][0]


_WALKERS: dict[str, FastOnnx] = {}


def walker(name: str) -> FastOnnx:
    if name not in _WALKERS:
        _WALKERS[name] = FastOnnx(POLICIES / f"{name}.onnx")
    return _WALKERS[name]


class CommanderPolicy:
    """sumo_v1 fighter = python commander(obs72) -> (vx, vy, yaw) -> frozen walker(obs61)."""

    width = 72

    def __init__(self, commander, walker_name="alpha_walking"):
        self.commander = commander
        self.walker = walker(walker_name)
        self.scale, self.home = self.walker.scale, self.walker.home
        self.name = getattr(commander, "name", "commander")

    def act(self, obs):
        vx, vy, yaw = self.commander(obs)
        w = np.zeros(61, dtype=np.float32)
        w[:48] = obs[:48]
        w[48], w[49], w[50] = vx, vy, yaw
        return self.walker.act(w)


class FastDuel(Duel):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        m = self.model
        self._gyro = [m.sensor(r.prefix + "imu_ang_vel").adr[0] for r in self.arena.robots]
        self._vadr = [
            int(m.jnt_dofadr[m.joint(r.prefix + "trunk_base_freejoint").id]) for r in self.arena.robots
        ]

    def observation(self, side, elapsed, fighting):
        r, opponent = self.arena.robots[side], self.arena.robots[1 - side]
        policy = self.policies[side]
        own, other = self.location(side), self.location(1 - side)
        command = commands(self.strategies[side], own, other, elapsed, fighting, self.rules.radius)
        if policy.width == 72:
            command[:] = 0
        obs = np.empty(policy.width, dtype=np.float32)
        gyro = self._gyro[side]
        rotation = self.data.xmat[r.trunk].reshape(3, 3)
        obs[0:3] = self.data.sensordata[gyro : gyro + 3]
        obs[3:6] = rotation.T @ np.array([0, 0, -1])
        obs[6:20] = self.data.qpos[r.qpos] - policy.home
        obs[20:34] = self.prev_vel[side]
        obs[34:48] = self.last_actions[side]
        obs[48:61] = command
        if policy.width == 72:
            c, s = math.cos(own[2]), math.sin(own[2])
            yaw_inv = np.array([[c, s], [-s, c]])
            xy = self.data.qpos[r.free : r.free + 2]
            other_xy = self.data.qpos[opponent.free : opponent.free + 2]
            v = self.data.qvel[self._vadr[side] :][:2]
            ov = self.data.qvel[self._vadr[1 - side] :][:2]
            heading = other[2] - own[2]
            obs[61:63] = yaw_inv @ (other_xy - xy)
            obs[63:65] = yaw_inv @ (ov - v)
            obs[65:67] = [math.sin(heading), math.cos(heading)]
            obs[67:69] = yaw_inv @ -xy
            obs[69] = self.rules.radius - np.linalg.norm(xy)
            obs[70] = max(0, 1 - elapsed / self.rules.time_limit)
            obs[71] = self.data.xmat[opponent.trunk].reshape(3, 3)[2, 2]
        return obs


# ---------------------------------------------------------------- per-process arena cache
_ARENAS: dict = {}


def arena_for(rules: Rules):
    key = (rules.radius, rules.spawn_fraction)
    if key not in _ARENAS:
        _ARENAS[key] = build_arena(robot_directory(), rules)
    return _ARENAS[key]


def make_rules(radius=0.5, time_limit=30.0):
    return Rules(radius=radius, time_limit=time_limit, max_rounds=1, wins_to_take_match=1)


@dataclass
class Entrant:
    """kind: 'onnx' (path), 'hold', or 'cmd' (commander spec dict for strategies.build)."""

    kind: str
    ref: object = None
    strategy: str = "chase"  # app tactic, used only by 61-input policies

    def load(self):
        if self.kind == "hold":
            return HoldPolicy()
        if self.kind == "onnx":
            return FastOnnx(self.ref)
        if self.kind == "cmd":
            from strategies import build

            return build(self.ref)
        raise ValueError(self.kind)


def bout(a: Entrant, b: Entrant, seed: int, sides=(0, 1), radius=0.5, time_limit=30.0, trace=False):
    """Play one bout exactly like evaluation.evaluate. Returns a dict from A's point of view."""
    rules = make_rules(radius, time_limit)
    arena = arena_for(rules)
    ent = (a, b)
    pols = [ent[i].load() for i in sides]
    game = FastDuel(arena, pols, [ent[i].strategy for i in sides], rules, round_seed(seed, 0))
    a_side = sides.index(0)
    # light run loop (no replay arrays) with optional trace of A's edge margin / opp distance
    elapsed, verdict, min_opp_margin = 0, None, 9.0
    radius_ = rules.radius
    while verdict is None:
        verdict, elapsed, _ = game.step(elapsed)
        if verdict is not None and verdict.reason == "simulation_fault":
            break
        oxy = game.data.qpos[arena.robots[1 - a_side].free : arena.robots[1 - a_side].free + 2]
        m = radius_ - math.hypot(oxy[0], oxy[1])
        if m < min_opp_margin:
            min_opp_margin = m
    winner = None if verdict.winner is None else sides[verdict.winner]
    res = 1.0 if winner == 0 else 0.0 if winner == 1 else 0.5
    if verdict.reason == "simulation_fault":
        res = None
    return {
        "seed": seed,
        "a_side": a_side,
        "reason": verdict.reason,
        "elapsed": round(float(elapsed), 6),
        "score": res,
        "winner": winner,
        "contact_s": game.metrics["contact_seconds"],
        "steps": game.metrics["physics_steps"],
        "opp_min_margin": float(min_opp_margin),
    }


def check_identity(seeds=(1, 2, 3)):
    """Compare against the kit's evaluator on rookie vs velstand/counter, both sides."""
    from duckfight.evaluation import evaluate
    from duckfight.policy import PolicySpec

    rookie = str(KIT / "examples/baselines/rookie-starter.onnx")
    vel = str(POLICIES / "velstand.onnx")
    rep = evaluate(robot_directory(), (PolicySpec(rookie), PolicySpec(vel, "counter")),
                   make_rules(), list(seeds))
    ok = True
    for ref in rep["bouts"]:
        sides = tuple(ref["entrants_by_side"])
        mine = bout(Entrant("onnx", rookie), Entrant("onnx", vel, "counter"), ref["seed"], sides)
        same = (mine["reason"] == ref["reason"] and abs(mine["elapsed"] - ref["elapsed"]) < 1e-9
                and mine["winner"] == ref["winner"]
                and mine["contact_s"] == ref["metrics"]["contact_seconds"]
                and mine["steps"] == ref["metrics"]["physics_steps"])
        ok &= same
        print(ref["seed"], sides, ref["reason"], ref["elapsed"], ref["metrics"]["contact_seconds"],
              "|", mine["reason"], mine["elapsed"], mine["contact_s"], "OK" if same else "MISMATCH")
    return ok


if __name__ == "__main__":
    import time

    os.chdir(KIT)
    t = time.time()
    print("identity:", check_identity())
    print("wall", time.time() - t)
