"""Ground fighters: fall on purpose, then move the joints in an open-loop rhythm.

action_j(t) = bias_j + amp_j * sin(2*pi*freq*t + phase_j), t = elapsed seconds (from obs[70]).
Targets = home + action (same as every kit policy). Optional `start`: before that time we send
`pre` (zeros = home pose, which topples on its own after ~1.2 s, like the kit's hold).

Usage:
  python ground.py probe            # hand-written patterns vs the panel + kinematics
Library: ground_params(...), build_ground(p) -> cached ONNX path.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
from search import BASE_PANEL, entrant  # noqa: E402

JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
          "head_pitch", "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
          "right_knee", "right_ankle"]
CACHE = LAB / "cache"
CACHE.mkdir(exist_ok=True)
WALKER = F.KIT / "policies/alpha_walking.onnx"


def build_model(p: dict) -> onnx.ModelProto:
    bias = np.asarray(p["bias"], np.float32).reshape(1, 14)
    amp = np.asarray(p["amp"], np.float32).reshape(1, 14)
    phase = np.asarray(p["phase"], np.float32).reshape(1, 14)
    w = 2 * math.pi * float(p["freq"])
    T = 30.0
    inits = [numpy_helper.from_array(x, n) for x, n in (
        (bias, "bias"), (amp, "amp"), (phase, "phase"), (np.array([70], np.int64), "i70"),
        (np.array([[T]], np.float32), "T"), (np.array([[1.0]], np.float32), "one"),
        (np.array([[w]], np.float32), "w"), (np.array([[float(p.get("start", 0.0))]], np.float32), "start"),
        (np.asarray(p.get("pre", [0.0] * 14), np.float32).reshape(1, 14), "pre"))]
    nodes = [
        helper.make_node("Gather", ["observation", "i70"], ["tf"], axis=1),
        helper.make_node("Sub", ["one", "tf"], ["el0"]),
        helper.make_node("Mul", ["el0", "T"], ["elapsed"]),
        helper.make_node("Mul", ["elapsed", "w"], ["wt"]),
        helper.make_node("Add", ["wt", "phase"], ["arg"]),
        helper.make_node("Sin", ["arg"], ["s"]),
        helper.make_node("Mul", ["s", "amp"], ["osc"]),
        helper.make_node("Add", ["osc", "bias"], ["act"]),
        helper.make_node("Less", ["elapsed", "start"], ["early"]),
        helper.make_node("Where", ["early", "pre", "act"], ["actions"]),
    ]
    graph = helper.make_graph(nodes, "ground", [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72])],
                              [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 14])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    meta = {x.key: x.value for x in onnx.load(str(WALKER)).metadata_props}
    meta.update({"duckfight_contract": "sumo_v1", "commander": "ground", "walking_policy": "none",
                 "commander_parameters": json.dumps(p, sort_keys=True)})
    for k, v in meta.items():
        e = model.metadata_props.add()
        e.key, e.value = k, str(v)
    onnx.checker.check_model(model)
    return model


def build_ground(p: dict) -> str:
    h = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    path = CACHE / f"ground-{h}.onnx"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        onnx.save(build_model(p), str(tmp))
        tmp.replace(path)
    return str(path)


def z14():
    return [0.0] * 14


def pattern(**kw):
    p = {"bias": z14(), "amp": z14(), "phase": z14(), "freq": 1.5, "start": 0.0}
    for name, (b, a, ph) in kw.pop("joints", {}).items():
        i = JOINTS.index(name)
        p["bias"][i], p["amp"][i], p["phase"][i] = b, a, ph
    p.update(kw)
    return p


PI = math.pi
PATTERNS = {
    "hold(kit)": None,
    "zeros": pattern(),
    "kick": pattern(freq=1.5, joints={
        "left_hip_pitch": (0, 1.0, 0), "left_knee": (0, 1.0, PI / 2),
        "right_hip_pitch": (0, 1.0, PI), "right_knee": (0, 1.0, 3 * PI / 2)}),
    "spin": pattern(freq=1.5, joints={
        "left_hip_yaw": (0, 1.0, 0), "right_hip_yaw": (0, 1.0, 0),
        "left_hip_roll": (0, 0.6, PI / 2), "right_hip_roll": (0, 0.6, PI / 2)}),
    "flail": pattern(freq=2.0, joints={
        "left_hip_yaw": (0, 0.8, 0), "left_hip_roll": (0, 0.6, 1), "left_hip_pitch": (0, 1.2, 2),
        "left_knee": (0, 1.2, 3), "left_ankle": (0, 0.8, 4), "neck_pitch": (0, 0.8, 5),
        "right_hip_yaw": (0, 0.8, 3), "right_hip_roll": (0, 0.6, 4), "right_hip_pitch": (0, 1.2, 5),
        "right_knee": (0, 1.2, 0), "right_ankle": (0, 0.8, 1)}),
    "slowsweep": pattern(freq=0.6, joints={
        "left_hip_pitch": (0.3, 1.2, 0), "right_hip_pitch": (0.3, 1.2, 0),
        "left_hip_yaw": (0, 0.8, PI / 2), "right_hip_yaw": (0, 0.8, -PI / 2)}),
}


def ent(name):
    if name == "hold(kit)":
        return F.Entrant("hold", None, "idle")
    return F.Entrant("onnx", build_ground(PATTERNS[name]), "chase")


EXTRA = {"hunter-stand": str(LAB / "baselines/hunter-stand.onnx"),
         "hunter-g19c0": str(LAB / "baselines/archive/hunter-g19c0.onnx")}


def opp_ent(o):
    if o in EXTRA:
        return F.Entrant("onnx", EXTRA[o], "chase")
    return entrant(BASE_PANEL[o])


def job(a):
    name, opp, seed, sd, rad = a
    r = F.bout(ent(name), opp_ent(opp), seed, sd, rad)
    r["tag"] = (name, opp, rad)
    return r


def kinematics(name, seed=4242, radius=1.0):
    """Our trunk travel and spin over 30 s against hold (which falls and lies still)."""
    from duckfight.match import round_seed
    rules = F.make_rules(radius, 30.0)
    arena = F.arena_for(rules)
    pols = [ent(name).load(), F.Entrant("hold", None, "idle").load()]
    g = F.FastDuel(arena, pols, ["chase", "idle"], rules, round_seed(seed, 0))
    el, v, k = 0.0, None, 0
    x0 = None
    yaw_prev, yaw_tot, rmax, ups = None, 0.0, 0.0, []
    while v is None:
        v, el, _ = g.step(el)
        k += 1
        x, y, yaw = g.location(0)
        if x0 is None:
            x0 = (x, y)
        if yaw_prev is not None:
            d = (yaw - yaw_prev + math.pi) % (2 * math.pi) - math.pi
            yaw_tot += d
        yaw_prev = yaw
        rmax = max(rmax, math.hypot(x - x0[0], y - x0[1]))
        ups.append(g.data.xmat[arena.robots[0].trunk].reshape(3, 3)[2, 2])
    return {"verdict": str(v), "elapsed": round(el, 2), "travel_max": round(rmax, 3),
            "turns": round(yaw_tot / (2 * math.pi), 2), "up_end": round(float(ups[-1]), 2),
            "fell_at": next((round(i * 0.02, 2) for i, u in enumerate(ups) if u < 0.5), None)}


def probe(seeds=6, first=9300, workers=10, names=None):
    names = names or list(PATTERNS)
    opps = list(BASE_PANEL) + list(EXTRA)
    for n in names:
        if PATTERNS[n] is not None:
            build_ground(PATTERNS[n])
    print("kinematics vs a lying hold, r=1.0 (travel = max distance from start, turns = net trunk rotations)")
    for n in names:
        print(f"  {n:11s}", kinematics(n), flush=True)
    jobs = [(n, o, s, sd, rad) for n in names for o in opps for s in range(first, first + seeds)
            for sd in ((0, 1), (1, 0)) for rad in (0.5, 1.0)]
    print(len(jobs), "bouts", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(job, jobs, chunksize=2))
    print(f"\n{'pattern':11s} " + " ".join(f"{o[:10]:>10s}" for o in opps) + "   total W/D/L")
    out = {}
    for n in names:
        rs = [r for r in res if r["tag"][0] == n]
        cells = []
        for o in opps:
            ro = [r for r in rs if r["tag"][1] == o]
            w = sum(r["score"] == 1 for r in ro)
            l_ = sum(r["score"] == 0 for r in ro)
            cells.append(f"{w:>3d}/{len(ro) - w - l_:>2d}/{l_:<2d}")
        w = sum(r["score"] == 1 for r in rs)
        l_ = sum(r["score"] == 0 for r in rs)
        out[n] = {"w": w, "l": l_, "n": len(rs)}
        print(f"{n:11s} " + " ".join(f"{c:>10s}" for c in cells) + f"   {w}/{len(rs) - w - l_}/{l_}")
    (LAB / "runs/ground_probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        probe()
