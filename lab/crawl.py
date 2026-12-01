"""Prone locomotion: learn a crawl gait and a spin gait with CEM, then a steering ground fighter.

Gait = open-loop rhythm on the 14 joints: a_j(t) = bias_j + amp_j * sin(dir * w t + phase_j).
Tests run alone in a big ring (radius 3 m, opponent is the kit hold 3 m away, lying still).

  python crawl.py gait crawl --gens 30      # maximise consistent travel in the body frame
  python crawl.py gait spin  --gens 30      # maximise net yaw rotation with little travel
  python crawl.py seek                      # steering fighter vs a lying hold + quick panel
Outputs in runs/crawl/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402

OUT = LAB / "runs/crawl"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = LAB / "cache"
CACHE.mkdir(exist_ok=True)
WALKER = F.KIT / "policies/alpha_walking.onnx"
# joint limits are generous in the model; keep targets within +-1.6 rad of home
AMP_MAX, BIAS_MAX = 1.4, 1.0
DIM = 14 * 3 + 1  # bias, amp, phase, freq


def vec_to_gait(v):
    v = np.asarray(v, float)
    return {"bias": np.clip(v[0:14], -BIAS_MAX, BIAS_MAX).round(4).tolist(),
            "amp": np.clip(v[14:28], 0.0, AMP_MAX).round(4).tolist(),
            "phase": np.mod(v[28:42], 2 * math.pi).round(4).tolist(),
            "freq": float(np.clip(v[42], 0.3, 6.0).round(4))}


def gait_to_vec(g):
    return np.array(g["bias"] + g["amp"] + g["phase"] + [g["freq"]], float)


# ------------------------------------------------------------------ ONNX builder
class B:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def c(self, v, dt=np.float32):
        self.n += 1
        name = f"k{self.n}"
        self.inits.append(numpy_helper.from_array(np.asarray(v, dt), name))
        return name

    def op(self, kind, *ins, **at):
        self.n += 1
        name = f"{kind.lower()}{self.n}"
        self.nodes.append(helper.make_node(kind, list(ins), [name], **at))
        return name

    def field(self, i):
        return self.op("Gather", "observation", self.c([i], np.int64), axis=1)


def osc(b, g, t, direction, amp_scale=1.0, freq_scale=1.0):
    """bias + amp_scale*amp*sin(direction*freq_scale*w*t + phase) -> [1,14]."""
    w = 2 * math.pi * g["freq"] * freq_scale
    amp = (np.asarray(g["amp"]) * amp_scale).tolist()
    arg = b.op("Add", b.op("Mul", b.op("Mul", t, direction), b.c([[w]])), b.c([g["phase"]]))
    return b.op("Add", b.op("Mul", b.op("Sin", arg), b.c([amp])), b.c([g["bias"]]))


def angle_of(b, x, y):
    r = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", x, x), b.op("Mul", y, y)), b.c([[1e-8]])))
    return b.op("Mul", b.c([[2.0]]), b.op("Atan", b.op("Div", y, b.op("Add", b.op("Add", r, x), b.c([[1e-6]])))))


def wrap(b, a):
    return b.op("Sub", a, b.op("Mul", b.c([[2 * math.pi]]), b.op("Round", b.op("Div", a, b.c([[2 * math.pi]])))))


def build_model(p: dict) -> onnx.ModelProto:
    """p: {'mode': 'open', 'gait': g} or {'mode': 'seek', 'crawl': g, 'spin': g, 'theta': rad,
    'a_th': rad, 'spin_sign': +-1, 'start': s}."""
    b = B()
    tf = b.field(70)
    t = b.op("Mul", b.op("Sub", b.c([[1.0]]), tf), b.c([[30.0]]))
    one = b.c([[1.0]])
    if p["mode"] == "seek3":
        # Symmetric fighter: the mirrored gaits turn / drift the other way.
        ox, oy, cx, cy, m = b.field(61), b.field(62), b.field(67), b.field(68), b.field(69)
        dx, dy = b.op("Sub", ox, cx), b.op("Sub", oy, cy)
        dn = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", dx, dx), b.op("Mul", dy, dy)), b.c([[1e-6]])))
        ux, uy = b.op("Div", dx, dn), b.op("Div", dy, dn)
        k = b.c([[p["k_push"]]])
        tx, ty = b.op("Add", ox, b.op("Mul", k, ux)), b.op("Add", oy, b.op("Mul", k, uy))
        m_lim = b.c([[p["m_edge"]]])
        dist = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", ox, ox), b.op("Mul", oy, oy)), b.c([[1e-8]])))
        m_lim = b.op("Where", b.op("Less", dist, b.c([[p["d_close"]]])), b.c([[p["m_close"]]]), m_lim)
        danger = b.op("Less", m, m_lim)
        tx, ty = b.op("Where", danger, cx, tx), b.op("Where", danger, cy, ty)
        # heading of the average crawl direction (normal and mirror differ only by the sign of y)
        db = np.array([p["db"][0], 0.0, p["db"][2]])
        db = db / (np.linalg.norm(db) + 1e-9)
        r20 = b.op("Mul", b.field(3), b.c([[-1.0]]))
        r21 = b.op("Mul", b.field(4), b.c([[-1.0]]))
        r22 = b.op("Mul", b.field(5), b.c([[-1.0]]))
        n = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", r21, r21), b.op("Mul", r22, r22)), b.c([[1e-6]])))
        d0, d2 = b.c([[float(db[0])]]), b.c([[float(db[2])]])
        hx = b.op("Sub", b.op("Mul", n, d0), b.op("Div", b.op("Mul", b.op("Mul", r22, r20), d2), n))
        hy = b.op("Div", b.op("Mul", b.op("Mul", r21, d2), b.c([[-1.0]])), n)
        a = wrap(b, b.op("Sub", angle_of(b, tx, ty), angle_of(b, hx, hy)))
        # spin: target on the left (a > 0) -> the gait that turns left
        left_spin, right_spin = (p["spin"], mirror_gait(p["spin"])) if p["spin_left"] else (mirror_gait(p["spin"]), p["spin"])
        sa, sf = p.get("spin_amp", 1.0), p.get("spin_freq", 1.0)
        ls_act, rs_act = osc(b, left_spin, t, one, sa, sf), osc(b, right_spin, t, one, sa, sf)
        gy = b.field(4)  # projected gravity y: which flank we lie on
        if p.get("spin_gy"):
            # lying on the other flank than the one the spin was learned on: its mirror turns the other way
            sflip = b.op("Less", b.op("Mul", gy, b.c([[float(p["spin_gy"])]])), b.c([[0.0]]))
            ls_act, rs_act = b.op("Where", sflip, rs_act, ls_act), b.op("Where", sflip, ls_act, rs_act)
        spin_act = b.op("Where", b.op("Less", b.c([[0.0]]), a), ls_act, rs_act)
        if p.get("spin_one_way"):
            spin_act = ls_act  # the pivot only turns left from the fight pose: always turn left
        # crawl: blend the left-drifting and right-drifting crawls by the target angle
        def steered(gait, left, ang, amp, freq):
            lg, rg = (gait, mirror_gait(gait)) if left else (mirror_gait(gait), gait)
            wl = b.op("Max", b.op("Min", b.op("Add", b.c([[0.5]]), b.op("Mul", b.c([[p["k_steer"]]]), ang)), b.c([[1.0]])), b.c([[0.0]]))
            gl, gr = osc(b, lg, t, one, amp, freq), osc(b, rg, t, one, amp, freq)
            if p.get("crawl_gy"):
                cflip = b.op("Less", b.op("Mul", gy, b.c([[float(p["crawl_gy"])]])), b.c([[0.0]]))
                gl, gr = b.op("Where", cflip, gr, gl), b.op("Where", cflip, gl, gr)
            return b.op("Add", gr, b.op("Mul", wl, b.op("Sub", gl, gr)))

        crawl_act = steered(p["crawl"], p["crawl_left"], a, p.get("crawl_amp", 1.0), p.get("crawl_freq", 1.0))
        th = b.c([[p["a_th"]]])
        if "a_th_close" in p:
            # no pivot while tangled with the opponent, unless we are near the edge
            safe_close = b.op("And", b.op("Less", dist, b.c([[p["d_close"]]])),
                              b.op("Less", b.c([[p.get("m_safe", 0.12)]]), m))
            th = b.op("Where", safe_close, b.c([[p["a_th_close"]]]), th)
        if "a_th_edge" in p:
            # near the edge, crawl back towards the centre instead of spinning in place
            th = b.op("Where", danger, b.c([[p["a_th_edge"]]]), th)
        turning = b.op("Less", th, b.op("Abs", a))
        act = b.op("Where", turning, spin_act, crawl_act)
        if "push" in p:
            # Contact mode with the dedicated push gait (from the push drill), steered by its own
            # crawl direction (push_db) and its mirror.
            pdb = np.array([p["push_db"][0], 0.0, p["push_db"][2]])
            pdb = pdb / (np.linalg.norm(pdb) + 1e-9)
            pd0, pd2 = b.c([[float(pdb[0])]]), b.c([[float(pdb[2])]])
            phx = b.op("Sub", b.op("Mul", n, pd0), b.op("Div", b.op("Mul", b.op("Mul", r22, r20), pd2), n))
            phy = b.op("Div", b.op("Mul", b.op("Mul", r21, pd2), b.c([[-1.0]])), n)
            ap_ = wrap(b, b.op("Sub", angle_of(b, tx, ty), angle_of(b, phx, phy)))
            push_act = steered(p["push"], p.get("push_left", False), ap_, 1.0, 1.0)
            in_contact = b.op("Less", dist, b.c([[p.get("d_push", 0.25)]]))
            push_ok = b.op("And", in_contact, b.op("Less", b.op("Abs", ap_), b.c([[p["a_th"]]])))
            act = b.op("Where", push_ok, push_act, act)
    elif p["mode"] == "seek2":
        ox, oy, cx, cy, m = b.field(61), b.field(62), b.field(67), b.field(68), b.field(69)
        # unit vector from the ring centre to the opponent (in our yaw frame)
        dx, dy = b.op("Sub", ox, cx), b.op("Sub", oy, cy)
        dn = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", dx, dx), b.op("Mul", dy, dy)), b.c([[1e-6]])))
        ux, uy = b.op("Div", dx, dn), b.op("Div", dy, dn)
        k = b.c([[p["k_push"]]])
        tx, ty = b.op("Add", ox, b.op("Mul", k, ux)), b.op("Add", oy, b.op("Mul", k, uy))
        # edge safety: too close to the edge -> head for the centre instead
        m_lim = b.c([[p["m_edge"]]])
        if "d_close" in p:
            # in contact with the opponent: accept a smaller edge margin, to push it out
            dist = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", ox, ox), b.op("Mul", oy, oy)), b.c([[1e-8]])))
            m_lim = b.op("Where", b.op("Less", dist, b.c([[p["d_close"]]])), b.c([[p["m_close"]]]), m_lim)
        danger = b.op("Less", m, m_lim)
        tx, ty = b.op("Where", danger, cx, tx), b.op("Where", danger, cy, ty)
        if "db" in p:
            # R = Rz(yaw) Q, yaw = atan2(R10, R00) (the observation frame). Q follows from the
            # third row of R, r3 = -projected_gravity: row2 = (0, R22, -R21)/n,
            # row1 = (n, -R21 R20/n, -R22 R20/n), n = sqrt(R21^2 + R22^2).
            r20 = b.op("Mul", b.field(3), b.c([[-1.0]]))
            r21 = b.op("Mul", b.field(4), b.c([[-1.0]]))
            r22 = b.op("Mul", b.field(5), b.c([[-1.0]]))
            n = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", r21, r21), b.op("Mul", r22, r22)), b.c([[1e-6]])))
            d0, d1, d2 = (b.c([[float(v)]]) for v in p["db"])
            hx = b.op("Add", b.op("Mul", n, d0), b.op("Div", b.op("Sub", b.c([[0.0]]),
                      b.op("Add", b.op("Mul", b.op("Mul", r21, r20), d1), b.op("Mul", b.op("Mul", r22, r20), d2))), n))
            hy = b.op("Div", b.op("Sub", b.op("Mul", r22, d1), b.op("Mul", r21, d2)), n)
            heading = angle_of(b, hx, hy)
        else:
            heading = b.c([[p["theta"]]])
        a = wrap(b, b.op("Sub", angle_of(b, tx, ty), heading))
        if p.get("one_way"):
            sgn = one  # the spin gait turns the same way whatever the time direction
        else:
            sgn = b.op("Mul", b.op("Sign", a), b.c([[float(p["spin_sign"])]]))
        turning = b.op("Less", b.c([[p["a_th"]]]), b.op("Abs", a))
        act = b.op("Where", turning, osc(b, p["spin"], t, sgn, p.get("spin_amp", 1.0), p.get("spin_freq", 1.0)),
                   osc(b, p["crawl"], t, one, p.get("crawl_amp", 1.0), p.get("crawl_freq", 1.0)))
    elif p["mode"] == "demo_seq":
        # demo: crawl, then the pivot between t0 and t1, then crawl again (open loop)
        inwin = b.op("And", b.op("Less", b.c([[float(p["t0"])]]), t), b.op("Less", t, b.c([[float(p["t1"])]])))
        act = b.op("Where", inwin, osc(b, p["spin"], t, one), osc(b, p["crawl"], t, one))
    elif p["mode"] == "open":
        act = osc(b, p["gait"], t, b.c([[float(p.get("dir", 1.0))]]))
    else:
        ox, oy = b.field(61), b.field(62)
        # angle of the opponent in our yaw frame, minus our crawl direction
        r = b.op("Sqrt", b.op("Add", b.op("Add", b.op("Mul", ox, ox), b.op("Mul", oy, oy)), b.c([[1e-8]])))
        ang = b.op("Mul", b.c([[2.0]]), b.op("Atan", b.op("Div", oy, b.op("Add", b.op("Add", r, ox), b.c([[1e-6]])))))
        a = b.op("Sub", ang, b.c([[p["theta"]]]))
        # wrap to [-pi, pi]: a - 2pi*round(a/2pi)
        a = b.op("Sub", a, b.op("Mul", b.c([[2 * math.pi]]), b.op("Round", b.op("Div", a, b.c([[2 * math.pi]])))))
        sgn = b.op("Mul", b.op("Sign", a), b.c([[float(p.get("spin_sign", 1.0))]]))
        turning = b.op("Less", b.c([[p["a_th"]]]), b.op("Abs", a))
        act = b.op("Where", turning, osc(b, p["spin"], t, sgn), osc(b, p["crawl"], t, one))
    early = b.op("Less", t, b.c([[float(p.get("start", 0.0))]]))
    b.nodes.append(helper.make_node("Where", [early, b.c(np.zeros((1, 14))), act], ["actions"]))
    graph = helper.make_graph(b.nodes, "crawl", [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72])],
                              [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 14])], b.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    meta = {x.key: x.value for x in onnx.load(str(WALKER)).metadata_props}
    meta.update({"duckfight_contract": "sumo_v1", "commander": f"crawl-{p['mode']}", "walking_policy": "none",
                 "commander_parameters": json.dumps(p, sort_keys=True)})
    for k, v in meta.items():
        e = model.metadata_props.add()
        e.key, e.value = k, str(v)
    onnx.checker.check_model(model)
    return model


def build(p: dict) -> str:
    h = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    path = CACHE / f"crawl-{h}.onnx"
    if not path.exists():
        tmp = path.with_suffix(f".{h}.tmp")
        onnx.save(build_model(p), str(tmp))
        tmp.replace(path)
    return str(path)


# ------------------------------------------------------------------ solo measurement
def inject(g, snap):
    """Put robot 0 in a recorded state (pose1s.py snapshot), keeping its spawn x, y."""
    import mujoco
    r = g.arena.robots[0]
    fq = int(r.free)
    fd = int(g.model.jnt_dofadr[g.model.joint(r.prefix + "trunk_base_freejoint").id])
    q = np.array(snap["free_qpos"])
    g.data.qpos[fq + 2:fq + 7] = q[2:7]
    g.data.qpos[r.qpos] = snap["joint_qpos"]
    g.data.qvel[fd:fd + 6] = snap["free_qvel"]
    g.data.qvel[r.dof] = snap["joint_qvel"]
    g.prev_vel[0] = np.array(snap["prev_vel"])
    g.last_actions[0] = np.array(snap["last_actions"], dtype=np.float32)
    mujoco.mj_forward(g.model, g.data)


def solo(p: dict, seed: int, seconds=12.0, radius=3.0, t0=2.0, snap=None):
    """Body-frame travel (vector sum), world travel, net yaw turns, between t0 and seconds.
    With snap: start from that recorded fight state at time snap['t'] and run `seconds` from there."""
    from duckfight.match import round_seed
    start = float(snap["t"]) if snap else 0.0
    if snap:
        t0, seconds = start + 0.5, start + 6.5
    from duckfight.referee import Verdict
    rules = F.make_rules(radius, 30.0)  # keep the 30 s clock (obs[70]); stop at `seconds` below
    arena = F.arena_for(rules)
    pols = [F.FastOnnx(build(p)), F.Entrant("hold", None, "idle").load()]
    g = F.FastDuel(arena, pols, ["chase", "idle"], rules, round_seed(seed, 0))
    g.referee.check = lambda xy, el_: (Verdict(None, "timeout") if el_ >= seconds - 1e-9 else None)
    if snap:
        inject(g, snap)
    el, v = start, None
    prev = None
    bx = by = 0.0
    path = 0.0
    yaw_tot = 0.0
    start_xy = None
    trunk = arena.robots[0].trunk
    nvert = nall = 0
    db = np.zeros(3)
    legs = 0.0  # signed travel along the head->feet axis (-z of the trunk) projected on the floor
    h0 = None   # feet direction at the start of the measured window (fixed reference)
    hprev, hturn = None, 0.0  # accumulated rotation of the feet direction (rad)
    while v is None:
        v, el, _ = g.step(el)
        x, y, yaw = g.location(0)
        if el >= t0:
            # yaw (and the observation frame) is only meaningful while the trunk x-axis stays
            # roughly horizontal; count the time it points up/down and ignore yaw then.
            xz = abs(float(g.data.xmat[trunk][6]))
            vert = xz > 0.7
            nvert += vert
            nall += 1
            if prev is not None:
                dx, dy = x - prev[0], y - prev[1]
                Rm = np.asarray(g.data.xmat[trunk]).reshape(3, 3)
                db += Rm.T @ np.array([dx, dy, 0.0])
                hx, hy = -Rm[0, 2], -Rm[1, 2]
                hn = math.hypot(hx, hy)
                if hn > 0.3:  # feet axis roughly horizontal (lying)
                    legs += (dx * hx + dy * hy) / hn
                    ha = math.atan2(hy, hx)
                    if hprev is not None:
                        hturn += (ha - hprev + math.pi) % (2 * math.pi) - math.pi
                    hprev = ha
                c, s = math.cos(yaw), math.sin(yaw)
                bx += c * dx + s * dy
                by += -s * dx + c * dy
                path += math.hypot(dx, dy)
                if not vert:
                    yaw_tot += (yaw - prev[2] + math.pi) % (2 * math.pi) - math.pi
            else:
                start_xy = (x, y)
                Rm0 = np.asarray(g.data.xmat[trunk]).reshape(3, 3)
                h0 = np.array([-Rm0[0, 2], -Rm0[1, 2]])
                h0 = h0 / (np.linalg.norm(h0) + 1e-9)
            prev = (x, y, yaw)
    world = math.hypot(prev[0] - start_xy[0], prev[1] - start_xy[1])
    dur = seconds - t0
    return {"body": math.hypot(bx, by) / dur, "theta": math.atan2(by, bx), "world": world / dur,
            "path": path / dur, "turns": yaw_tot / (2 * math.pi) / dur, "xvert": nvert / max(1, nall),
            "db": (db / (np.linalg.norm(db) + 1e-9)).round(4).tolist(), "legs": legs / dur,
            "forward": float((np.array([prev[0] - start_xy[0], prev[1] - start_xy[1]]) @ h0) / dur) if h0 is not None else 0.0,
            "feet_turn": hturn / (2 * math.pi) / dur,
            "verdict": v.reason}


SNAPS = None


def solo_job(a):
    key, p, seed = a[:3]
    snap = a[3] if len(a) > 3 else None
    try:
        r = solo(p, seed, snap=snap)
    except Exception as e:  # noqa: BLE001
        r = {"body": 0.0, "theta": 0.0, "world": 0.0, "path": 0.0, "turns": 0.0, "verdict": f"err {e}"}
    r["key"] = key
    return r


def fitness(kind, rs):
    if kind == "forward":
        # straight-line distance travelled along the INITIAL feet direction; turning is punished hard
        fw = [r.get("forward", 0.0) for r in rs]
        turn = [abs(r.get("feet_turn", 0.0)) for r in rs]
        return float(np.mean(fw) - 0.5 * np.std(fw) - 0.5 * np.mean(turn))
    if kind == "legs":
        # speed towards the feet (head->feet axis on the floor), consistent across seeds
        ls = [r.get("legs", 0.0) for r in rs]
        return float(np.mean(ls) - 0.5 * np.std(ls) - 0.03 * np.mean([abs(r["turns"]) for r in rs]))
    if kind == "crawl":
        # straight-line travel (world displacement), same body-frame direction across seeds
        th = [r["theta"] for r in rs]
        agree = abs(np.mean(np.exp(1j * np.array(th))))
        ok = 1 - np.mean([r.get("xvert", 0) for r in rs])
        return float(np.mean([r["world"] for r in rs]) * agree * ok - 0.05 * np.mean([abs(r["turns"]) for r in rs]))
    # spin: net turns per second (same sign across seeds), little travel
    tr = [r["turns"] for r in rs]
    same = np.sign(tr[0]) * np.mean(tr) if all(np.sign(x) == np.sign(tr[0]) for x in tr) else 0.0
    ok = 1 - np.mean([r.get("xvert", 0) for r in rs])
    return float(abs(same) * ok**2 - 0.5 * np.mean([r["world"] for r in rs]))


def gait_search(kind, gens, pop, seeds, workers, init=None, tag="", seed=0, hours=None, snaps=None):
    rng = np.random.default_rng((123 if kind == "crawl" else 456) + 1000 * seed)
    deadline = time.time() + hours * 3600 if hours else None
    lo = np.array([-BIAS_MAX] * 14 + [0.0] * 14 + [0.0] * 14 + [0.3])
    hi = np.array([BIAS_MAX] * 14 + [AMP_MAX] * 14 + [2 * math.pi] * 14 + [3.0])
    mean = (lo + hi) / 2
    mean[0:14] = 0.0
    mean[14:28] = 0.6
    mean[42] = 1.2
    std = (hi - lo) * 0.3
    if init is not None:
        mean, std = gait_to_vec(init), (hi - lo) * 0.12
    best = (-1e9, None, None)
    log = open(OUT / f"{kind}{tag}_log.jsonl", "a")
    with ProcessPoolExecutor(workers) as ex:
        for g in range(gens):
            if deadline and time.time() > deadline:
                break
            t = time.time()
            vecs = [mean] + [np.clip(mean + std * rng.standard_normal(DIM), lo, hi) for _ in range(pop - 1)]
            gaits = [vec_to_gait(v) for v in vecs]
            ps = [{"mode": "open", "gait": gt} for gt in gaits]
            for p in ps:
                build(p)
            if snaps:
                jobs = [(i, ps[i], 7000 + s, snaps[s % len(snaps)]) for i in range(pop) for s in range(seeds)]
            else:
                jobs = [(i, ps[i], 7000 + s) for i in range(pop) for s in range(seeds)]
            res = {}
            for r in ex.map(solo_job, jobs, chunksize=1):
                res.setdefault(r["key"], []).append(r)
            fit = np.array([fitness(kind, res[i]) for i in range(pop)])
            order = np.argsort(-fit)
            elite = order[: max(4, pop // 5)]
            wts = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
            wts /= wts.sum()
            ev = np.array([vecs[i] for i in elite])
            nm = (wts[:, None] * ev).sum(0)
            var = (wts[:, None] * (ev - nm) ** 2).sum(0)
            mean = 0.2 * mean + 0.8 * nm
            std = np.clip(np.sqrt(0.4 * std**2 + 0.6 * var), (hi - lo) * 0.02, (hi - lo) * 0.4)
            i0 = order[0]
            if fit[i0] > best[0]:
                best = (float(fit[i0]), gaits[i0], res[i0])
            line = {"gen": g, "secs": round(time.time() - t, 1), "best_fit": float(fit[i0]),
                    "mean_fit": float(fit.mean()), "best": res[i0], "gait": gaits[i0]}
            log.write(json.dumps(line) + "\n")
            log.flush()
            r0 = res[i0][0]
            print(f"{kind} gen {g} {line['secs']}s best={fit[i0]:.4f} (body {r0['body']:.3f} m/s, world {r0['world']:.3f}, "
                  f"turns {r0['turns']:+.3f}/s) mean={fit.mean():.4f}", flush=True)
            (OUT / f"{kind}{tag}_best.json").write_text(json.dumps({"fit": best[0], "gait": best[1], "res": best[2]}, indent=1))
    return best


def seek_params(crawl_best, spin_best, a_th=0.5):
    """Steering fighter from the two learned gaits. spin_sign maps 'opponent on my left' to the
    spin direction that turns left (sign of the spin gait's measured turns)."""
    sp = spin_best["res"]
    turns = float(np.mean([r["turns"] for r in sp]))
    th = float(np.angle(np.mean(np.exp(1j * np.array([r["theta"] for r in crawl_best["res"]])))))
    return {"mode": "seek", "crawl": crawl_best["gait"], "spin": spin_best["gait"], "theta": round(th, 4),
            "a_th": a_th, "spin_sign": 1.0 if turns > 0 else -1.0}


def seek_job(a):
    from ground import opp_ent
    p, opp, seed, sd, rad = a
    r = F.bout(F.Entrant("onnx", build(p), "chase"), opp_ent(opp), seed, sd, rad)
    r["tag"] = (opp, rad)
    return r


def seek_eval(p, seeds=4, first=9500, workers=10, label="seek"):
    from ground import EXTRA
    from search import BASE_PANEL
    build(p)
    opps = list(BASE_PANEL) + list(EXTRA)
    jobs = [(p, o, s, sd, rad) for o in opps for s in range(first, first + seeds) for sd in ((0, 1), (1, 0))
            for rad in (0.5, 1.0)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(seek_job, jobs, chunksize=2))
    rows = {}
    for o in opps:
        for rad in (0.5, 1.0):
            ro = [r for r in res if r["tag"] == (o, rad)]
            w = sum(r["score"] == 1 for r in ro)
            l_ = sum(r["score"] == 0 for r in ro)
            rows[f"{o}@{rad}"] = (w, len(ro) - w - l_, l_)
    W = sum(v[0] for v in rows.values())
    L = sum(v[2] for v in rows.values())
    print(f"{label}: total W{W} D{len(res) - W - L} L{L} over {len(res)}")
    for o in opps:
        a5, a1 = rows[f"{o}@0.5"], rows[f"{o}@1.0"]
        print(f"   {o:14s} r0.5 W{a5[0]} D{a5[1]} L{a5[2]} | r1.0 W{a1[0]} D{a1[1]} L{a1[2]}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("kind", nargs="?")
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--init", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--snaps", default=None, help="pose1s snapshots json: start every trial from a recorded fight state")
    a = ap.parse_args()
    if a.cmd == "seek":
        cb = json.loads((OUT / "crawl_best.json").read_text())
        sb = json.loads((OUT / "spin_best.json").read_text())
        for d in (1.0, -1.0):
            r = solo({"mode": "open", "gait": sb["gait"], "dir": d}, 7000)
            print(f"spin gait dir {d:+.0f}: turns {r['turns']:+.3f}/s travel {r['world']:.3f} m/s")
        p = seek_params(cb, sb)
        (OUT / "seek_params.json").write_text(json.dumps(p, indent=1))
        seek_eval(p)
        return
    if a.cmd == "gait":
        init = json.loads(Path(a.init).read_text())["gait"] if a.init else None
        snaps = None
        if a.snaps:
            allsnaps = json.loads(Path(a.snaps).read_text())
            # diverse picks: different opponents / seeds / sides
            snaps = allsnaps[::max(1, len(allsnaps) // a.seeds)][: a.seeds]
        gait_search(a.kind, a.gens, a.pop, a.seeds, a.workers, init, a.tag, a.seed, a.hours, snaps)


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ left/right mirror
# Leg joints: swap left/right and negate (home pose and yaw ranges are mirrored that way).
# Head: pitch joints unchanged, yaw and roll negated.
_LEG = [(0, 9), (1, 10), (2, 11), (3, 12), (4, 13)]


def mirror_gait(g):
    b, a, ph = list(g["bias"]), list(g["amp"]), list(g["phase"])
    nb, na, nph = b[:], a[:], ph[:]
    for l, r in _LEG:
        for src, dst in ((l, r), (r, l)):
            nb[dst] = -b[src]
            na[dst] = a[src]
            nph[dst] = (ph[src] + math.pi) % (2 * math.pi)
    for j in (7, 8):  # head_yaw, head_roll
        nb[j] = -b[j]
        nph[j] = (ph[j] + math.pi) % (2 * math.pi)
    return {"bias": [round(x, 4) for x in nb], "amp": na, "phase": [round(x, 4) for x in nph], "freq": g["freq"]}


def build_switch(p_first: dict, p_then: dict, t_switch: float) -> onnx.ModelProto:
    """One ONNX: policy A until t_switch seconds, then policy B (both read the same observation)."""
    from onnx import compose
    ma = compose.add_prefix(build_model(p_first), "a/", rename_inputs=False)
    mb = compose.add_prefix(build_model(p_then), "b/", rename_inputs=False)
    nodes = list(ma.graph.node) + list(mb.graph.node)
    inits = list(ma.graph.initializer) + list(mb.graph.initializer)
    extra = [numpy_helper.from_array(np.array([70], np.int64), "sw_i70"),
             numpy_helper.from_array(np.array([[1.0]], np.float32), "sw_one"),
             numpy_helper.from_array(np.array([[30.0]], np.float32), "sw_T"),
             numpy_helper.from_array(np.array([[float(t_switch)]], np.float32), "sw_t")]
    nodes += [helper.make_node("Gather", ["observation", "sw_i70"], ["sw_tf"], axis=1),
              helper.make_node("Sub", ["sw_one", "sw_tf"], ["sw_e"]),
              helper.make_node("Mul", ["sw_e", "sw_T"], ["sw_el"]),
              helper.make_node("Less", ["sw_el", "sw_t"], ["sw_early"]),
              helper.make_node("Where", ["sw_early", "a/actions", "b/actions"], ["actions"])]
    graph = helper.make_graph(nodes, "switch", [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72])],
                              [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 14])], inits + extra)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    meta = {x.key: x.value for x in onnx.load(str(WALKER)).metadata_props}
    meta.update({"duckfight_contract": "sumo_v1", "commander": "switch", "walking_policy": "none",
                 "commander_parameters": json.dumps({"first": p_first, "then": p_then, "t_switch": t_switch}, sort_keys=True)})
    for k, v in meta.items():
        e = model.metadata_props.add()
        e.key, e.value = k, str(v)
    onnx.checker.check_model(model)
    return model
