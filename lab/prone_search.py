"""Fight-level CEM for the all-prone fighter (crawl.py 'seek2' mode). Resumable.

Opponents: standing panel + kit hold (falls and lies inert) + 'inert after fall' versions of
standing bots (they walk normally, then send the home pose once their trunk tips over).
Fitness = mean score (hold and inert bots weighted x2) + shaping for pushing the opponent
towards the edge (opp_min_margin), so pushing a lying body out has a gradient.

  python prone_search.py --gens 20 --pop 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import crawl as C  # noqa: E402
import fastsim as F  # noqa: E402
from search import BASE_PANEL, entrant  # noqa: E402

SYM = "--sym" in sys.argv
SPINUSE = "--spinuse" in sys.argv  # learn to use the fast spin module (crawl gait fixed)
PIVOT = "--pivot" in sys.argv  # with --spinuse: the spin is the combat pivot (turns left from the crawl pose)
PUSHUSE = "--pushuse" in sys.argv  # learn to use the push gait (from the push drill) in contact
LEVERS = "--levers" in sys.argv  # 0.5 m tuning with the analysis levers (pivot gates, contact range)
if SYM and "--gait" not in sys.argv and not SPINUSE and not PUSHUSE and not LEVERS:
    sys.argv.append("--gait")
OUT = LAB / ("runs/prone8_new" if (LEVERS and "--push-levers" in sys.argv) else "runs/prone7_levers" if LEVERS else "runs/prone5_push" if PUSHUSE else "runs/prone6_pivot" if PIVOT else "runs/prone4_spin" if SPINUSE else ("runs/prone3" if SYM else ("runs/prone2" if "--gait" in sys.argv else "runs/prone")))
PUSHER = "--pusher" in sys.argv  # specialist: only lying / inert opponents
if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)


class InertAfterFall:
    """Wrap a policy: once its own trunk up-axis < 0.5, it sends zeros (home pose) forever."""

    def __init__(self, inner):
        self.inner = inner
        self.width, self.scale, self.home = inner.width, inner.scale, inner.home
        self.down = False

    def act(self, obs):
        if not self.down and -float(obs[5]) < 0.5:
            self.down = True
        if self.down:
            return np.zeros(14, dtype=np.float32)
        return self.inner.act(obs)

    def __getattr__(self, k):
        return getattr(self.inner, k)


@dataclass
class InertEntrant(F.Entrant):
    def load(self):
        return InertAfterFall(F.Entrant(self.kind, self.ref, self.strategy).load())


STAND = [o for o in BASE_PANEL if o != "hold"]
INERT = ["rookie", "alpha_chase", "vel_pressure"]
OPPS = STAND + ["hold"] + [f"{o}~inert" for o in INERT]
WEIGHT = {o: (2.0 if (o == "hold" or o.endswith("~inert")) else 1.0) for o in OPPS}


def opp_ent(o):
    if o.endswith("~inert"):
        k, ref, strat = BASE_PANEL[o[:-6]]
        return InertEntrant(k, ref, strat)
    return entrant(BASE_PANEL[o])


# ---- search space (fight-level knobs on top of the learned gaits)
SPACE = {
    "a_th": (0.15, 1.6, 0.5),              # spin when the target is further off than this
    "k_push": (-0.05, 0.35, 0.08),         # aim this far behind the opponent (away from centre)
    "m_edge": (0.05, 0.4, 0.25),           # closer than this to the edge -> head for the centre
    "crawl_amp": (0.4, 1.3, 0.7),
    "crawl_freq": (0.6, 1.5, 1.0),
    "spin_amp": (0.5, 1.3, 1.0),
    "spin_freq": (0.6, 1.5, 1.0),
}
if "--gait" in sys.argv:
    SPACE["d_close"] = (0.0, 0.45, 0.2)    # opponent closer than this -> contact mode
    SPACE["m_close"] = (0.0, 0.3, 0.08)    # edge margin accepted in contact mode
if SYM:
    SPACE["k_steer"] = (0.3, 6.0, 3.0)     # crawl blend gain: left-drifting vs right-drifting crawl
if SPINUSE:
    SPACE["d_close"] = (0.0, 0.45, 0.2)
    SPACE["m_close"] = (0.0, 0.3, 0.08)
    SPACE["spin_amp"] = (0.25, 1.2, 0.7)   # weaker spin may stop it rolling from flank to flank
    SPACE["spin_freq"] = (0.5, 1.5, 1.0)
    SPACE["spin_gy_on"] = (-1.0, 1.0, 0.0)   # > 0: swap the spin with its mirror on the other flank
    SPACE["crawl_gy_on"] = (-1.0, 1.0, 0.3)  # > 0: same for the crawl blend
if PIVOT:
    SPACE["spin_amp"] = (0.4, 1.2, 1.0)
    del SPACE["spin_gy_on"]
    SPACE["oneway_on"] = (-1.0, 1.0, 0.5)    # > 0: always pivot left (the mirror does not turn right on this flank)
if LEVERS:
    SPACE["m_edge"] = (0.05, 0.3, 0.245)
    SPACE["d_close"] = (0.05, 0.35, 0.155)   # contact range
    SPACE["m_close"] = (0.0, 0.25, 0.065)    # edge margin accepted in contact
    SPACE["a_th_close"] = (0.6, 3.3, 1.01)   # pivot threshold in contact (>= pi: never pivot)
    SPACE["a_th_edge"] = (0.6, 3.3, 1.01)    # pivot threshold near the edge (>= pi: never pivot)
    SPACE["m_safe"] = (0.03, 0.2, 0.12)      # contact gate only applies when our margin is above this
    if "--push-levers" in sys.argv:
        SPACE["d_push"] = (0.1, 0.5, 0.4)    # push gait trigger distance
    SPACE["crawl_amp"] = (0.3, 1.2, 1.0)
    SPACE["crawl_freq"] = (0.6, 1.4, 1.0)
if PUSHUSE:
    SPACE["d_close"] = (0.0, 0.45, 0.2)
    SPACE["m_close"] = (0.0, 0.3, 0.08)
    SPACE["d_push"] = (0.05, 0.45, 0.2)      # opponent closer than this (and in front) -> push gait
    SPACE["crawl_gy_on"] = (-1.0, 1.0, 0.0)
NAMES = list(SPACE)
LO = np.array([SPACE[n][0] for n in NAMES])
HI = np.array([SPACE[n][1] for n in NAMES])


GLO = np.array([-C.BIAS_MAX] * 14 + [0.0] * 14 + [0.0] * 14 + [0.3])
GHI = np.array([C.BIAS_MAX] * 14 + [C.AMP_MAX] * 14 + [2 * math.pi] * 14 + [3.0])


def to_params(v, gaits):
    v = np.asarray(v, float)
    if len(v) > len(NAMES):  # steering knobs + crawl gait vector
        gaits = dict(gaits)
        gv = np.clip(v[len(NAMES):], GLO, GHI)
        gaits["crawl"] = C.vec_to_gait(gv)
        v = v[: len(NAMES)]
    v = np.clip(v, LO, HI)
    if SYM or SPINUSE or PUSHUSE or LEVERS:
        p = {"mode": "seek3", "crawl": gaits["crawl"], "spin": gaits["spin"], "spin_left": True,
             "crawl_left": False, "db": gaits["db"]}
    else:
        p = {"mode": "seek2", "crawl": gaits["crawl"], "spin": gaits["spin"], "spin_sign": 1.0, "one_way": True,
             "theta": 0.0, "db": gaits["db"]}
    p.update({n: round(float(x), 4) for n, x in zip(NAMES, v)})
    if SPINUSE and not PIVOT:
        p["spin_gy"] = 1.0 if p.pop("spin_gy_on") > 0 else 0.0
        p["crawl_gy"] = -1.0 if p.pop("crawl_gy_on") > 0 else 0.0
    if PIVOT:
        p["spin_one_way"] = bool(p.pop("oneway_on") > 0)
        p["crawl_gy"] = -1.0 if p.pop("crawl_gy_on") > 0 else 0.0
    if PUSHUSE:
        p["crawl_gy"] = -1.0 if p.pop("crawl_gy_on") > 0 else 0.0
    if "push" in gaits:
        p.update({"push": gaits["push"], "push_db": gaits["push_db"], "push_left": False})
        p.setdefault("d_push", gaits.get("d_push", 0.4))
    if gaits.get("spin_one_way"):
        p["spin_one_way"] = True
    return p


def solo_db(gait):
    """Crawl direction in the 3D body frame for this gait (needed by the gravity-based heading)."""
    return C.solo({"mode": "open", "gait": gait}, 7000)["db"]


def job(a):
    cid, p, opp, seed, sd, rad = a
    r = F.bout(F.Entrant("onnx", C.build(p), "chase"), opp_ent(opp), seed, sd, rad)
    r["cid"], r["opp"], r["rad"] = cid, opp, rad
    return r


def fit(rs):
    num = sum(WEIGHT[r["opp"]] * (0.0 if r["score"] is None else r["score"]) for r in rs)
    den = sum(WEIGHT[r["opp"]] for r in rs)
    sw = 0.1
    if "--gait" in sys.argv or SPINUSE or PUSHUSE or LEVERS:
        sw = 0.25  # pushing lying bodies towards the edge matters most here
    thr = 0.2 if LEVERS else 0.3  # at 0.5 m the spawn margin is 0.25: no free bonus
    shaping = np.mean([max(0.0, thr - r["opp_min_margin"]) / thr for r in rs])
    return num / den + sw * shaping, num / den


def load_gaits():
    cb = json.loads((C.OUT / "crawl_best.json").read_text())
    sb = json.loads((C.OUT / "spin_best.json").read_text())
    r = C.solo({"mode": "open", "gait": cb["gait"]}, 7000)
    return {"crawl": cb["gait"], "spin": sb["gait"], "db": r["db"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--gait", action="store_true")
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--pusher", action="store_true")
    ap.add_argument("--spinuse", action="store_true")
    ap.add_argument("--pivot", action="store_true")
    ap.add_argument("--levers", action="store_true")
    ap.add_argument("--push-levers", action="store_true")
    ap.add_argument("--radius", type=float, default=None, help="fix the ring radius (tournament: 0.5)")
    ap.add_argument("--pushuse", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    a = ap.parse_args()
    sp = OUT / "state.json"
    deadline = time.time() + a.hours * 3600
    if sp.exists():
        st = json.loads(sp.read_text())
        gaits = st["gaits"]
        print("resume gen", st["gen"], flush=True)
    else:
        gaits = None if a.init else load_gaits()
        mean = np.array([SPACE[n][2] for n in NAMES])
        std = (HI - LO) * 0.22
        if a.init:
            ip = json.loads(Path(a.init).read_text())
            gaits = {"crawl": ip["crawl"], "spin": ip["spin"], "db": ip["db"]}
            if "push" in ip:
                gaits.update({"push": ip["push"], "push_db": ip["push_db"], "d_push": ip.get("d_push", 0.4)})
            if ip.get("spin_one_way"):
                gaits["spin_one_way"] = True
            mean = np.array([ip.get(n, SPACE[n][2]) for n in NAMES])
            std = (HI - LO) * 0.12
        if a.gait:
            mean = np.concatenate([mean, C.gait_to_vec(gaits["crawl"])])
            std = np.concatenate([std, (GHI - GLO) * 0.05])
        st = {"gen": 0, "gaits": gaits, "mean": mean.tolist(), "std": std.tolist(), "best": None}
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(31 + 1000 * a.seed + st["gen"])
    with ProcessPoolExecutor(a.workers) as ex:
        while st["gen"] < a.gens and time.time() < deadline:
            g, t0 = st["gen"], time.time()
            mean, std = np.array(st["mean"]), np.array(st["std"])
            lo_v = np.concatenate([LO, GLO]) if a.gait else LO
            hi_v = np.concatenate([HI, GHI]) if a.gait else HI
            vecs = [mean] + [np.clip(mean + std * rng.standard_normal(len(mean)), lo_v, hi_v) for _ in range(a.pop - 1)]
            cands = {f"g{g}c{i}": to_params(v, gaits) for i, v in enumerate(vecs)}
            if a.gait:
                for (c, p), db in zip(cands.items(), ex.map(solo_db, [p["crawl"] for p in cands.values()])):
                    p["db"] = db
            for p in cands.values():
                C.build(p)
            seed = 30000 + 10 * g
            rad = a.radius if a.radius else (0.5 if g % 2 == 0 else 1.0)
            if PUSHER:
                pick = [str(x) for x in rng.choice([f"{o}~inert" for o in INERT], size=2, replace=False)]
            else:
                pick = list(rng.choice(STAND, size=3, replace=False)) + [str(rng.choice([f"{o}~inert" for o in INERT]))]
            tuples = [(o, seed, sd, rad) for o in pick for sd in ((0, 1), (1, 0))]
            radii = (a.radius, a.radius) if a.radius else (0.5, 1.0)
            tuples += [("hold", seed + 1 + j, sd, r) for sd in ((0, 1), (1, 0)) for j, r in enumerate(radii)]
            jobs = [(c, p, o, s, sd, r) for c, p in cands.items() for (o, s, sd, r) in tuples]
            res = {c: [] for c in cands}
            for r in ex.map(job, jobs, chunksize=1):
                res[r["cid"]].append(r)
            scored = sorted(cands, key=lambda c: -fit(res[c])[0])
            elite = scored[: max(4, a.pop // 4)]
            ev = np.array([vecs[int(c.split("c")[-1])] for c in elite])
            wts = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
            wts /= wts.sum()
            nm = (wts[:, None] * ev).sum(0)
            var = (wts[:, None] * (ev - nm) ** 2).sum(0)
            mean = 0.3 * mean + 0.7 * nm
            lo_all = np.concatenate([LO, GLO]) if a.gait else LO
            hi_all = np.concatenate([HI, GHI]) if a.gait else HI
            span = hi_all - lo_all
            std = np.clip(np.sqrt(0.5 * std**2 + 0.5 * var), span * 0.02, span * 0.35)
            b = scored[0]
            f, m = fit(res[b])
            per = {}
            for r in res[b]:
                per.setdefault(r["opp"], []).append(r["score"] or 0.0)
            line = {"gen": g, "secs": round(time.time() - t0, 1), "best": b, "fit": f, "mean_score": m,
                    "per_opp": {k: float(np.mean(v)) for k, v in per.items()},
                    "reasons": [r["reason"] for r in res[b]], "params": cands[b]}
            with open(OUT / "log.jsonl", "a") as fh:
                fh.write(json.dumps(line) + "\n")
            hold_w = sum(r["score"] == 1 for r in res[b] if r["opp"] == "hold")
            print(f"gen {g} {line['secs']}s r={rad} best={b} fit={f:.3f} score={m:.3f} hold_wins={hold_w}/4 "
                  f"per={ {k: round(v, 2) for k, v in line['per_opp'].items()} }", flush=True)
            st["gen"], st["mean"], st["std"] = g + 1, mean.tolist(), std.tolist()
            st["best"] = {"id": b, "params": cands[b], "fit": f}
            (OUT / "best.json").write_text(json.dumps(st["best"], indent=1))
            sp.write_text(json.dumps(st))
    print("done", flush=True)


if __name__ == "__main__":
    main()
