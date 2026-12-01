"""Parametric sumo commander compiled straight to a self-contained sumo_v1 ONNX.

What is searched is byte-for-byte what would be submitted: commander ops + frozen walker in one
graph, contract metadata set, no external data. Only standard ONNX ops (opset of the walker).

Commander ("hunter"), all in the robot's own yaw frame:
  o  = opponent rel. position (61,62)    ov = opponent rel. velocity (63,64)
  c  = vector to ring centre (67,68)     m  = own margin to edge (69)
  tf = time fraction left (70)           up = opponent up-axis z (71)
  u  = (o - c)/|o - c|  outward unit vector through the opponent
  R  = m + |c| (ring radius)             om = R - |o - c|  (opponent margin)
  push target  T = o + k_push*u + k_lead*ov + k_side*perp(u)
  danger       m < m_danger and m < om + danger_rel   -> T = c + esc_flank*perp(c)
  heading err  a = atan2(Ty, Tx)
  yaw          clip(g_yaw*a, ±yaw_max), lifted to >= yaw_turn when |a| > a_turn (walker deadband)
  speed        speed + boost if (om < boost_margin or up < fall_up or tf < late)
  vx           spd*clip(cos a, floor, 1); vx_turn when |a| > a_turn
  vy           lat * spd * sin a
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

LAB = Path(__file__).resolve().parent
KIT = LAB.parent / "duckfight-sumo"
CACHE = LAB / "cache"

# name: (low, high, default)
SPACE = {
    "k_push": (-0.05, 0.25, 0.08),
    "k_lead": (0.0, 0.6, 0.1),
    "k_side": (-0.15, 0.15, 0.0),
    "m_danger": (0.0, 0.25, 0.08),
    "danger_rel": (-0.15, 0.15, 0.0),
    "esc_flank": (-1.0, 1.0, 0.0),
    "g_yaw": (0.5, 5.0, 2.0),
    "yaw_max": (0.6, 3.0, 1.5),
    "a_turn": (0.4, 2.6, 1.2),
    "yaw_turn": (1.0, 3.0, 1.6),
    "speed": (0.3, 0.9, 0.6),
    "floor": (0.0, 1.0, 0.5),
    "vx_turn": (0.0, 0.5, 0.0),
    "boost": (0.0, 0.4, 0.1),
    "boost_margin": (0.0, 0.3, 0.1),
    "fall_up": (-1.0, 0.9, 0.5),
    "late": (0.0, 0.6, 0.2),
    "lat": (-0.5, 1.0, 0.3),
}
NAMES = list(SPACE)
LOW = np.array([SPACE[n][0] for n in NAMES])
HIGH = np.array([SPACE[n][1] for n in NAMES])
DEFAULT = np.array([SPACE[n][2] for n in NAMES])
WALKERS = ("alpha_walking", "velstand")


def to_params(vec, walker="alpha_walking", family="hunter1"):
    names, low, high = {"hunter2": (NAMES2, LOW2, HIGH2), "hunter3": (NAMES3, LOW3, HIGH3)}.get(
        family, (NAMES, LOW, HIGH))
    vec = np.clip(np.asarray(vec, dtype=float), low, high)
    p = {n: round(float(v), 5) for n, v in zip(names, vec)}
    p["walker"] = walker
    if family != "hunter1":
        p["family"] = family
    return p


class G:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def c(self, value, dtype=np.float32):
        self.n += 1
        name = f"cmd/k{self.n}"
        self.inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, *inputs, **attrs):
        self.n += 1
        name = f"cmd/{kind.lower()}{self.n}"
        self.nodes.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name

    # arithmetic helpers on [1,1] tensors
    def add(self, a, b): return self.op("Add", a, b)
    def sub(self, a, b): return self.op("Sub", a, b)
    def mul(self, a, b): return self.op("Mul", a, b)
    def div(self, a, b): return self.op("Div", a, b)
    def k(self, v): return self.c([[v]])
    def where(self, cond, a, b): return self.op("Where", cond, a, b)
    def less(self, a, b): return self.op("Less", a, b)
    def lor(self, a, b): return self.op("Or", a, b)
    def land(self, a, b): return self.op("And", a, b)
    def abs(self, a): return self.op("Abs", a)
    def sqrt(self, a): return self.op("Sqrt", a)
    def clip(self, a, lo, hi): return self.op("Max", self.op("Min", a, self.k(hi)), self.k(lo))
    def norm(self, x, y):
        return self.sqrt(self.add(self.add(self.mul(x, x), self.mul(y, y)), self.k(1e-8)))
    def atan2(self, y, x):
        # 2*atan(y / (r + x)); r + x >= 0, tiny epsilon avoids 0/0 for a target dead behind.
        r = self.norm(x, y)
        return self.mul(self.k(2.0), self.op("Atan", self.div(y, self.add(self.add(r, x), self.k(1e-6)))))


def commander(g: G, obs: str, p: dict):
    def field(i):
        return g.op("Gather", obs, g.c([i], np.int64), axis=1)

    ox, oy, ovx, ovy = field(61), field(62), field(63), field(64)
    cx, cy, m, tf, up = field(67), field(68), field(69), field(70), field(71)
    dx, dy = g.sub(ox, cx), g.sub(oy, cy)
    d = g.norm(dx, dy)
    ux, uy = g.div(dx, d), g.div(dy, d)
    cn = g.norm(cx, cy)
    om = g.sub(g.add(m, cn), d)
    # push target
    tx = g.add(g.add(ox, g.mul(g.k(p["k_push"]), ux)), g.mul(g.k(p["k_lead"]), ovx))
    ty = g.add(g.add(oy, g.mul(g.k(p["k_push"]), uy)), g.mul(g.k(p["k_lead"]), ovy))
    # perpendicular offset (rotate u by +90deg: (-uy, ux))
    tx = g.add(tx, g.mul(g.k(-p["k_side"]), uy))
    ty = g.add(ty, g.mul(g.k(p["k_side"]), ux))
    # escape target near our own edge
    danger = g.land(g.less(m, g.k(p["m_danger"])), g.less(m, g.add(om, g.k(p["danger_rel"]))))
    ex = g.add(cx, g.mul(g.k(-p["esc_flank"]), g.div(cy, cn)))
    ey = g.add(cy, g.mul(g.k(p["esc_flank"]), g.div(cx, cn)))
    tx, ty = g.where(danger, ex, tx), g.where(danger, ey, ty)
    a = g.atan2(ty, tx)
    absa = g.abs(a)
    turning = g.less(g.k(p["a_turn"]), absa)
    yaw = g.clip(g.mul(g.k(p["g_yaw"]), a), -p["yaw_max"], p["yaw_max"])
    sign = g.op("Sign", a)
    lifted = g.mul(sign, g.op("Max", g.abs(yaw), g.k(p["yaw_turn"])))
    yaw = g.where(turning, lifted, yaw)
    r = g.norm(tx, ty)
    cos_a, sin_a = g.div(tx, r), g.div(ty, r)
    hot = g.lor(g.lor(g.less(om, g.k(p["boost_margin"])), g.less(up, g.k(p["fall_up"]))),
                g.less(tf, g.k(p["late"])))
    spd = g.where(hot, g.k(p["speed"] + p["boost"]), g.k(p["speed"]))
    vx = g.mul(spd, g.clip(cos_a, p["floor"], 1.0))
    vx = g.where(turning, g.k(p["vx_turn"]), vx)
    vy = g.mul(g.mul(spd, g.k(p["lat"])), sin_a)
    proprio = g.op("Gather", obs, g.c(list(range(48)), np.int64), axis=1)
    return proprio, vx, vy, yaw


# ---------------------------------------------------------------- hunter2 (research-informed)
# Distances are fractions of the ring radius R. Ideas: centre-side staging then radial push
# (univector / "get behind the ball"), velocity lead with horizon tau = |o|/0.35, rear/side
# approach bias (walker cannot reverse, slow lateral), matador tangent escape at our edge,
# deadband-aware forward floor, aggression scaling by opponent fall / time left.
SPACE2 = {
    "d_push": (-0.1, 0.5, 0.15),      # push point beyond opponent, x R
    "d_stage": (0.0, 0.6, 0.2),       # staging point on centre side, x R
    "k_detour": (0.0, 0.8, 0.3),      # lateral detour while staging, x R
    "blend_thr": (-0.5, 0.95, 0.3),   # cos(me->opp, outward) above which we push
    "blend_sharp": (1.0, 20.0, 6.0),
    "tau_max": (0.0, 2.0, 0.5),       # velocity lead horizon (s)
    "k_rear": (-0.3, 0.6, 0.1),       # bias toward opponent's back, x R
    "m_danger": (0.0, 0.5, 0.15),     # own margin (x R) that triggers escape
    "danger_rel": (-0.3, 0.3, 0.0),
    "c_close": (-0.2, 0.4, 0.05),     # closing speed (m/s) that triggers matador
    "matador": (0.0, 1.0, 0.5),       # 1 = tangent dodge, 0 = straight to centre
    "g_yaw": (0.5, 5.0, 2.0),
    "yaw_max": (0.6, 3.0, 1.5),
    "a_turn": (0.4, 2.6, 1.2),
    "yaw_turn": (1.1, 3.0, 1.6),
    "speed": (0.3, 0.9, 0.6),
    "vx_min": (0.0, 0.5, 0.3),        # forward floor while walking (deadband)
    "floor": (0.0, 1.0, 0.5),
    "vx_turn": (0.0, 0.5, 0.0),
    "boost": (0.0, 0.4, 0.1),
    "boost_margin": (0.0, 0.6, 0.2),  # opponent margin (x R) that triggers boost
    "fall_up": (-1.0, 0.9, 0.5),
    "late": (0.0, 0.6, 0.2),
    "lat": (-0.5, 1.0, 0.3),
}
NAMES2 = list(SPACE2)
LOW2 = np.array([SPACE2[n][0] for n in NAMES2])
HIGH2 = np.array([SPACE2[n][1] for n in NAMES2])
DEFAULT2 = np.array([SPACE2[n][2] for n in NAMES2])


def commander2(g: G, obs: str, p: dict):
    def field(i):
        return g.op("Gather", obs, g.c([i], np.int64), axis=1)

    ox, oy, ovx, ovy = field(61), field(62), field(63), field(64)
    sh, ch = field(65), field(66)
    cx, cy, m, tf, up = field(67), field(68), field(69), field(70), field(71)
    cn = g.norm(cx, cy)
    R = g.add(m, cn)
    dx, dy = g.sub(ox, cx), g.sub(oy, cy)
    d = g.norm(dx, dy)
    ux, uy = g.div(dx, d), g.div(dy, d)              # outward through opponent
    om = g.sub(R, d)                                  # opponent margin
    dist = g.norm(ox, oy)
    # lead: o + ov * tau, tau = clip(|o|/0.35, 0, tau_max)
    tau = g.clip(g.div(dist, g.k(0.35)), 0.0, max(p["tau_max"], 1e-6))
    lx, ly = g.add(ox, g.mul(ovx, tau)), g.add(oy, g.mul(ovy, tau))
    # blend: cos between me->opp (o) and outward u
    cosb = g.div(g.add(g.mul(ox, ux), g.mul(oy, uy)), dist)
    w = g.op("Sigmoid", g.mul(g.k(p["blend_sharp"]), g.sub(cosb, g.k(p["blend_thr"]))))
    omw = g.sub(g.k(1.0), w)
    # push point and staging point (scaled by R)
    pxp = g.add(lx, g.mul(g.mul(g.k(p["d_push"]), R), ux))
    pyp = g.add(ly, g.mul(g.mul(g.k(p["d_push"]), R), uy))
    sxp = g.sub(lx, g.mul(g.mul(g.k(p["d_stage"]), R), ux))
    syp = g.sub(ly, g.mul(g.mul(g.k(p["d_stage"]), R), uy))
    # detour around the side we are already on: side = sign(cross(o, u))
    side = g.op("Sign", g.sub(g.mul(ox, uy), g.mul(oy, ux)))
    det = g.mul(g.mul(g.k(p["k_detour"]), R), side)
    sxp = g.add(sxp, g.mul(det, g.op("Neg", uy)))
    syp = g.add(syp, g.mul(det, ux))
    tx = g.add(g.mul(w, pxp), g.mul(omw, sxp))
    ty = g.add(g.mul(w, pyp), g.mul(omw, syp))
    # rear bias: opponent forward vector in own frame = (cos h, sin h)
    kr = g.mul(g.k(-p["k_rear"]), R)
    tx, ty = g.add(tx, g.mul(kr, ch)), g.add(ty, g.mul(kr, sh))
    # danger near our own edge -> centre, or matador tangent dodge when opponent closes in
    danger = g.land(g.less(m, g.mul(g.k(p["m_danger"]), R)),
                    g.less(m, g.add(om, g.mul(g.k(p["danger_rel"]), R))))
    closing = g.op("Neg", g.div(g.add(g.mul(ox, ovx), g.mul(oy, ovy)), dist))
    charge = g.less(g.k(p["c_close"]), closing)
    px_, py_ = g.op("Neg", g.div(cy, cn)), g.div(cx, cn)           # tangent (perp to centre dir)
    tsign = g.op("Sign", g.add(g.add(g.mul(px_, ovx), g.mul(py_, ovy)), g.k(1e-6)))
    tsign = g.op("Neg", tsign)                                       # dodge away from its motion
    mx = g.add(g.mul(g.k(1.0 - p["matador"]), cx), g.mul(g.mul(g.k(p["matador"]), tsign), px_))
    my = g.add(g.mul(g.k(1.0 - p["matador"]), cy), g.mul(g.mul(g.k(p["matador"]), tsign), py_))
    ex = g.where(charge, mx, cx)
    ey = g.where(charge, my, cy)
    tx, ty = g.where(danger, ex, tx), g.where(danger, ey, ty)
    # steering with deadband-aware modes
    a = g.atan2(ty, tx)
    turning = g.less(g.k(p["a_turn"]), g.abs(a))
    yaw = g.clip(g.mul(g.k(p["g_yaw"]), a), -p["yaw_max"], p["yaw_max"])
    lifted = g.mul(g.op("Sign", a), g.op("Max", g.abs(yaw), g.k(p["yaw_turn"])))
    yaw = g.where(turning, lifted, yaw)
    r = g.norm(tx, ty)
    cos_a, sin_a = g.div(tx, r), g.div(ty, r)
    hot = g.lor(g.lor(g.less(om, g.mul(g.k(p["boost_margin"]), R)), g.less(up, g.k(p["fall_up"]))),
                g.less(tf, g.k(p["late"])))
    spd = g.where(hot, g.k(p["speed"] + p["boost"]), g.k(p["speed"]))
    vx = g.op("Max", g.mul(spd, g.clip(cos_a, p["floor"], 1.0)), g.k(p["vx_min"]))
    vx = g.where(turning, g.k(p["vx_turn"]), vx)
    vy = g.mul(g.mul(spd, g.k(p["lat"])), sin_a)
    proprio = g.op("Gather", obs, g.c(list(range(48)), np.int64), axis=1)
    return proprio, vx, vy, yaw


# ---------------------------------------------------------------- hunter3 = hunter1 + contact/fallen
# Trace insight: a hard first impact topples the opponent near the centre; then our walker climbs
# onto the lying body and falls. hunter3 adds an approach speed near contact and a separate
# push point / speed / stand-off when the opponent is down.
SPACE3 = dict(SPACE)
SPACE3.update({
    "contact_dist": (0.05, 0.45, 0.2),   # m, below this the close-in speed applies
    "close_speed": (0.3, 0.9, 0.6),      # speed when close and opponent upright
    "down_up": (-0.5, 0.9, 0.5),         # opponent up-axis below this = down
    "down_push": (-0.2, 0.3, 0.05),      # push point offset beyond a downed opponent
    "down_speed": (0.0, 0.9, 0.4),       # speed vs downed opponent (< ~0.25 = stand still)
    "down_standoff": (0.0, 0.4, 0.0),    # stop advancing when closer than this to a downed opponent
})
NAMES3 = list(SPACE3)
LOW3 = np.array([SPACE3[n][0] for n in NAMES3])
HIGH3 = np.array([SPACE3[n][1] for n in NAMES3])
DEFAULT3 = np.array([SPACE3[n][2] for n in NAMES3])


def commander3(g: G, obs: str, p: dict):
    def field(i):
        return g.op("Gather", obs, g.c([i], np.int64), axis=1)

    ox, oy, ovx, ovy = field(61), field(62), field(63), field(64)
    cx, cy, m, tf, up = field(67), field(68), field(69), field(70), field(71)
    dx, dy = g.sub(ox, cx), g.sub(oy, cy)
    d = g.norm(dx, dy)
    ux, uy = g.div(dx, d), g.div(dy, d)
    cn = g.norm(cx, cy)
    om = g.sub(g.add(m, cn), d)
    dist = g.norm(ox, oy)
    down = g.less(up, g.k(p["down_up"]))
    kpush = g.where(down, g.k(p["down_push"]), g.k(p["k_push"]))
    tx = g.add(g.add(ox, g.mul(kpush, ux)), g.mul(g.k(p["k_lead"]), ovx))
    ty = g.add(g.add(oy, g.mul(kpush, uy)), g.mul(g.k(p["k_lead"]), ovy))
    tx = g.add(tx, g.mul(g.k(-p["k_side"]), uy))
    ty = g.add(ty, g.mul(g.k(p["k_side"]), ux))
    danger = g.land(g.less(m, g.k(p["m_danger"])), g.less(m, g.add(om, g.k(p["danger_rel"]))))
    ex = g.add(cx, g.mul(g.k(-p["esc_flank"]), g.div(cy, cn)))
    ey = g.add(cy, g.mul(g.k(p["esc_flank"]), g.div(cx, cn)))
    tx, ty = g.where(danger, ex, tx), g.where(danger, ey, ty)
    a = g.atan2(ty, tx)
    turning = g.less(g.k(p["a_turn"]), g.abs(a))
    yaw = g.clip(g.mul(g.k(p["g_yaw"]), a), -p["yaw_max"], p["yaw_max"])
    lifted = g.mul(g.op("Sign", a), g.op("Max", g.abs(yaw), g.k(p["yaw_turn"])))
    yaw = g.where(turning, lifted, yaw)
    r = g.norm(tx, ty)
    cos_a, sin_a = g.div(tx, r), g.div(ty, r)
    hot = g.lor(g.less(om, g.k(p["boost_margin"])), g.less(tf, g.k(p["late"])))
    base = g.where(g.less(dist, g.k(p["contact_dist"])), g.k(p["close_speed"]), g.k(p["speed"]))
    spd = g.where(hot, g.add(base, g.k(p["boost"])), base)
    spd = g.where(down, g.k(p["down_speed"]), spd)
    halt = g.land(down, g.less(dist, g.k(p["down_standoff"])))
    spd = g.where(halt, g.k(0.0), spd)
    vx = g.mul(spd, g.clip(cos_a, p["floor"], 1.0))
    vx = g.where(turning, g.k(p["vx_turn"]), vx)
    vy = g.mul(g.mul(spd, g.k(p["lat"])), sin_a)
    if "self_up" in p:
        # Our own up-axis z is -obs[5] (projected gravity). When we are down, a walking command
        # only makes the walker crawl; cut it so we stop drifting towards the edge.
        own_up = g.mul(field(5), g.k(-1.0))
        me_down = g.less(own_up, g.k(p["self_up"]))
        vx = g.where(me_down, g.k(0.0), vx)
        vy = g.where(me_down, g.k(0.0), vy)
        yaw = g.where(me_down, g.k(0.0), yaw)
    proprio = g.op("Gather", obs, g.c(list(range(48)), np.int64), axis=1)
    return proprio, vx, vy, yaw


def build_model(p: dict) -> onnx.ModelProto:
    walker_path = KIT / "policies" / f"{p['walker']}.onnx"
    model = onnx.load(walker_path)
    model = onnx.compose.add_prefix(model, "walker/")
    g = G()
    fam = p.get("family", "hunter1")
    fn = {"hunter2": commander2, "hunter3": commander3}.get(fam, commander)
    proprio, vx, vy, yaw = fn(g, "observation", p)
    g.nodes.append(
        helper.make_node(
            "Concat", [proprio, vx, vy, yaw, g.c(np.zeros((1, 10)))], [model.graph.input[0].name], axis=1
        )
    )
    original = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(g.nodes + original)
    model.graph.initializer.extend(g.inits)
    del model.graph.input[:]
    model.graph.input.append(helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72]))
    meta = {i.key: i.value for i in model.metadata_props}
    meta.update(duckfight_contract="sumo_v1", commander=p.get("family", "hunter1"), walking_policy=walker_path.name,
                commander_parameters=json.dumps(p, sort_keys=True))
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    return model


def key(p: dict) -> str:
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]


def path_for(p: dict) -> Path:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{key(p)}.onnx"
    if not path.exists():
        tmp = path.with_suffix(f".{np.random.randint(1e9)}.tmp")
        onnx.save_model(build_model(p), tmp)
        tmp.replace(path)
    return path


def build(p: dict):
    from fastsim import FastOnnx

    return FastOnnx(path_for(p))


def export(p: dict, out: Path):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    onnx.save_model(build_model(p), out)
    return out
