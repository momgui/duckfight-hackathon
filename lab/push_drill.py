"""Push drill: learn a crawl gait that shoves a lying, inert robot (the kit hold) as far as possible.

Big ring (radius 3 m, no edge in play), both robots start 0.30 m apart (spawn_fraction forced to 0.05
for the drill only). Our fighter is the symmetric prone controller (crawl.py seek3) aiming straight at
the mass; the gait under optimisation is its crawl. Fitness = how far the mass moves away from us
between t=2 s (it has fallen by then) and t=10 s, averaged over seeds.

  python push_drill.py --gens 30 --pop 32 --workers 10
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import crawl as C  # noqa: E402
import fastsim as F  # noqa: E402

OUT = LAB / "runs/push_drill"
if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [8100, 8101, 8102]
GLO = np.array([-C.BIAS_MAX] * 14 + [0.0] * 14 + [0.0] * 14 + [0.3])
GHI = np.array([C.BIAS_MAX] * 14 + [C.AMP_MAX] * 14 + [2 * math.pi] * 14 + [6.0])


def drill_rules(T=10.0):
    r = F.make_rules(3.0, 30.0)  # keep the 30 s clock (obs[70]); run() stops the trial at T
    object.__setattr__(r, "spawn_fraction", 0.05)  # drill only: start 0.30 m apart
    return r


def fighter(gait, spin, db):
    return {"mode": "seek3", "crawl": gait, "spin": spin, "spin_left": True, "crawl_left": False, "db": db,
            "k_push": 0.0, "m_edge": 0.0, "d_close": 0.0, "m_close": 0.0, "a_th": 1.2, "k_steer": 3.0}


COMBAT = "--combat" in sys.argv  # crawl to the mass with the fight crawl, then the candidate push gait at contact


def combat_fighter(gait, push_db, base, d_push=0.30):
    """The real fight controller (g12c15 crawl + spin), the candidate as its contact push gait;
    edge logic off (big ring), aim straight at the mass."""
    q = dict(base)
    q.update({"push": gait, "push_db": push_db, "push_left": False, "d_push": d_push,
              "k_push": 0.0, "m_edge": 0.0, "m_close": 0.0})
    return q


def run(p, seed, T=10.0):
    from duckfight.match import round_seed
    rules = drill_rules(T)
    arena = F.arena_for(rules)
    pols = [F.FastOnnx(C.build(p)), F.Entrant("hold", None, "idle").load()]
    g = F.FastDuel(arena, pols, ["chase", "idle"], rules, round_seed(seed, 0))
    from duckfight.referee import Verdict
    g.referee.check = lambda xy, el_: (Verdict(None, "timeout") if el_ >= T - 1e-9 else None)
    el, v = 0.0, None
    x2 = None
    me_end = None
    while v is None:
        v, el, _ = g.step(el)
        if x2 is None and el >= 2.0:
            x2 = g.location(1)[:2]
    ox, oy, _ = g.location(1)
    mx, my, _ = g.location(0)
    # push direction: from our start (-x) to its start (+x)
    disp = ox - x2[0]
    return {"disp": float(disp), "lat": float(abs(oy - x2[1])), "contact_gap": float(math.hypot(ox - mx, oy - my))}


def job(a):
    i, p, seed = a
    try:
        r = run(p, seed)
    except Exception as e:  # noqa: BLE001
        r = {"disp": 0.0, "lat": 0.0, "contact_gap": 9.0, "err": str(e)}
    r["i"] = i
    return r


def db_job(gait):
    return C.solo({"mode": "open", "gait": gait}, 7000)["db"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--init", default="runs/finalists/sym_seed.json")
    ap.add_argument("--hours", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--combat", action="store_true")
    ap.add_argument("--base", default="runs/finalists/sym_g12c15.json")
    ap.add_argument("--d-push", type=float, default=0.30)
    a = ap.parse_args()
    ip = json.loads(Path(a.init).read_text())
    ip = ip.get("fighter", ip)
    spin = ip["spin"]
    mean = C.gait_to_vec(ip["crawl"])
    base = json.loads(Path(a.base).read_text()) if a.combat else None
    std = (GHI - GLO) * 0.10
    rng = np.random.default_rng(99 + 1000 * a.seed)
    deadline = time.time() + a.hours * 3600
    best = (-1e9, None)
    with ProcessPoolExecutor(a.workers) as ex:
        for gen in range(a.gens):
            if time.time() > deadline:
                break
            t0 = time.time()
            vecs = [mean] + [np.clip(mean + std * rng.standard_normal(len(mean)), GLO, GHI) for _ in range(a.pop - 1)]
            gaits = [C.vec_to_gait(v) for v in vecs]
            dbs = list(ex.map(db_job, gaits))
            if a.combat:
                ps = [combat_fighter(gt, db, base, a.d_push) for gt, db in zip(gaits, dbs)]
            else:
                ps = [fighter(gt, spin, db) for gt, db in zip(gaits, dbs)]
            for p in ps:
                C.build(p)
            res = {}
            for r in ex.map(job, [(i, ps[i], s) for i in range(a.pop) for s in SEEDS], chunksize=1):
                res.setdefault(r["i"], []).append(r)
            fit = np.array([np.mean([r["disp"] for r in res[i]]) - 0.3 * np.std([r["disp"] for r in res[i]])
                            for i in range(a.pop)])
            order = np.argsort(-fit)
            elite = order[: max(4, a.pop // 4)]
            w = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
            w /= w.sum()
            ev = np.array([vecs[i] for i in elite])
            nm = (w[:, None] * ev).sum(0)
            var = (w[:, None] * (ev - nm) ** 2).sum(0)
            mean = 0.25 * mean + 0.75 * nm
            std = np.clip(np.sqrt(0.5 * std**2 + 0.5 * var), (GHI - GLO) * 0.02, (GHI - GLO) * 0.3)
            i0 = order[0]
            if fit[i0] > best[0]:
                best = (float(fit[i0]), ps[i0])
            line = {"gen": gen, "secs": round(time.time() - t0, 1), "best_fit": float(fit[i0]),
                    "mean_fit": float(fit.mean()), "best_disp": [r["disp"] for r in res[i0]], "fighter": ps[i0]}
            with open(OUT / "log.jsonl", "a") as fh:
                fh.write(json.dumps(line) + "\n")
            print(f"gen {gen} {line['secs']}s best push {fit[i0]*100:.1f} cm (seeds {[round(d*100,1) for d in line['best_disp']]}) "
                  f"mean {fit.mean()*100:.1f} cm", flush=True)
            (OUT / "best.json").write_text(json.dumps({"fit": best[0], "fighter": best[1]}, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
