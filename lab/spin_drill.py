"""Spin drill: learn a spin gait that works from the crawl pose, as in a real fight.

Each trial (big ring, robot alone): crawl 0-3 s (falls and settles in the fight pose), candidate
spin 3-7 s, crawl again 7-9 s. Fitness per trial:
  turn rate during the spin (independent heading: the most horizontal body axis), signed by the
  flank we lie on (so the mirror reliably gives the other direction)
  x (share of the spin time spent on the starting flank)^2
  x min(1, crawl speed after / crawl speed before)
Fitness = mean over seeds - std over seeds (consistency).

  python spin_drill.py --tag _a --init runs/crawl/spin_fast.json --hours 0.33 --workers 5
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

OUT = LAB / "runs/spin_drill"
OUT.mkdir(parents=True, exist_ok=True)
CRAWL = json.loads((LAB / "runs/finalists/sym_g12c15.json").read_text())["crawl"]
SEEDS = [7300, 7301, 7302, 7303]
GLO = np.array([-C.BIAS_MAX] * 14 + [0.0] * 14 + [0.0] * 14 + [0.3])
GHI = np.array([C.BIAS_MAX] * 14 + [C.AMP_MAX] * 14 + [2 * math.pi] * 14 + [6.0])
T_SPIN0, T_SPIN1, T_END = 3.0, 7.0, 9.0


class Seq:
    """crawl, then the candidate spin, then crawl again (open loop, same oscillator formula)."""

    def __init__(self, spin_gait):
        self.ps = [F.FastOnnx(C.build({"mode": "open", "gait": CRAWL})),
                   F.FastOnnx(C.build({"mode": "open", "gait": spin_gait}))]
        self.width, self.scale, self.home = self.ps[0].width, self.ps[0].scale, self.ps[0].home

    def act(self, obs):
        t = (1 - float(obs[70])) * 30.0  # real clock: time_limit is 30 s
        return self.ps[1 if T_SPIN0 <= t < T_SPIN1 else 0].act(obs)


def heading(R):
    ax = R[:, 2] if abs(R[2, 2]) < abs(R[2, 1]) else R[:, 1]
    return math.atan2(ax[1], ax[0])


def trial(spin_gait, seed):
    from duckfight.match import round_seed
    from duckfight.referee import Verdict
    rules = F.make_rules(3.0, 30.0)  # keep the 30 s clock (obs[70]); stop the trial at T_END below
    arena = F.arena_for(rules)
    g = F.FastDuel(arena, [Seq(spin_gait), F.Entrant("hold", None, "idle").load()], ["chase", "idle"], rules,
                   round_seed(seed, 0))
    g.referee.check = lambda xy, el: (Verdict(None, "timeout") if el >= T_END - 1e-9 else None)
    tr = arena.robots[0].trunk
    el, v = 0.0, None
    prev, turns, same, n, flank0 = None, 0.0, 0, 0, None
    pos = {}
    while v is None:
        v, el, _ = g.step(el)
        R = np.asarray(g.data.xmat[tr]).reshape(3, 3)
        gy = -R[2, 1]
        for k in (1.5, 3.0, 7.5, 9.0):
            if k not in pos and el >= k - 1e-9:
                pos[k] = g.location(0)[:2]
        if T_SPIN0 <= el < T_SPIN1:
            if flank0 is None:
                flank0 = 1.0 if gy >= 0 else -1.0
            h = heading(R)
            if prev is not None:
                turns += (h - prev + math.pi) % (2 * math.pi) - math.pi
            prev = h
            same += (gy * flank0 > 0)
            n += 1
    rate = turns / (2 * math.pi) / (T_SPIN1 - T_SPIN0)
    vb = math.dist(pos[3.0], pos[1.5]) / 1.5
    va = math.dist(pos[9.0], pos[7.5]) / 1.5
    return {"rate": rate, "signed": rate * (flank0 or 1.0), "same": same / max(1, n),
            "crawl_ratio": va / max(vb, 1e-3), "flank0": flank0}


def job(a):
    i, gait, seed = a
    try:
        r = trial(gait, seed)
    except Exception as e:  # noqa: BLE001
        r = {"rate": 0.0, "signed": 0.0, "same": 0.0, "crawl_ratio": 0.0, "flank0": 0, "err": str(e)}
    r["i"] = i
    return r


def score(rs):
    vals = [r["signed"] * r["same"] ** 2 * min(1.0, r["crawl_ratio"]) for r in rs]
    return float(np.mean(vals) - np.std(vals)), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--hours", type=float, default=0.33)
    ap.add_argument("--sign", type=float, default=0.0, help="+1/-1 to force the turn direction, 0 = learn it")
    ap.add_argument("--freq-scale", type=float, default=1.0, help="multiply the init gait frequency")
    a = ap.parse_args()
    rng = np.random.default_rng(500 + a.seed)
    if a.init:
        mean = C.gait_to_vec(json.loads(Path(a.init).read_text())["gait"])
        mean[42] = min(6.0, mean[42] * a.freq_scale)
        std = (GHI - GLO) * 0.12
    else:
        mean = (GLO + GHI) / 2
        mean[0:14] = 0.0
        mean[14:28] = 0.6
        mean[42] = 1.2
        std = (GHI - GLO) * 0.3
    deadline = time.time() + a.hours * 3600
    sgn = a.sign
    best = (-1e9, None, None)
    with ProcessPoolExecutor(a.workers) as ex:
        g = 0
        while time.time() < deadline:
            t0 = time.time()
            vecs = [mean] + [np.clip(mean + std * rng.standard_normal(len(mean)), GLO, GHI) for _ in range(a.pop - 1)]
            gaits = [C.vec_to_gait(v) for v in vecs]
            for gt in gaits:
                C.build({"mode": "open", "gait": gt})
            res = {}
            for r in ex.map(job, [(i, gaits[i], s) for i in range(a.pop) for s in SEEDS], chunksize=1):
                res.setdefault(r["i"], []).append(r)
            if sgn == 0:  # learn the direction from the first generation's best |score|
                sgn = 1.0 if max(range(a.pop), key=lambda i: abs(np.mean([r["signed"] for r in res[i]]))) is not None and \
                    np.mean([r["signed"] for r in res[max(range(a.pop), key=lambda i: abs(np.mean([r['signed'] for r in res[i]])))]]) >= 0 else -1.0
            fits = []
            for i in range(a.pop):
                rs = [dict(r, signed=r["signed"] * sgn) for r in res[i]]
                fits.append(score(rs)[0])
            fits = np.array(fits)
            order = np.argsort(-fits)
            elite = order[: max(4, a.pop // 4)]
            w = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
            w /= w.sum()
            ev = np.array([vecs[i] for i in elite])
            nm = (w[:, None] * ev).sum(0)
            var = (w[:, None] * (ev - nm) ** 2).sum(0)
            mean = 0.25 * mean + 0.75 * nm
            std = np.clip(np.sqrt(0.5 * std**2 + 0.5 * var), (GHI - GLO) * 0.02, (GHI - GLO) * 0.3)
            i0 = order[0]
            rs0 = res[i0]
            if fits[i0] > best[0]:
                best = (float(fits[i0]), gaits[i0], rs0)
            line = {"gen": g, "secs": round(time.time() - t0, 1), "best_fit": float(fits[i0]), "mean_fit": float(fits.mean()),
                    "sign": sgn, "best": rs0, "gait": gaits[i0]}
            with open(OUT / f"log{a.tag}.jsonl", "a") as fh:
                fh.write(json.dumps(line) + "\n")
            print(f"gen {g} {line['secs']}s best={fits[i0]:.3f} tour/s utiles | rotation {[round(r['rate'], 2) for r in rs0]} "
                  f"même flanc {[round(r['same'], 2) for r in rs0]} rampement après {[round(r['crawl_ratio'], 2) for r in rs0]}",
                  flush=True)
            (OUT / f"best{a.tag}.json").write_text(json.dumps({"fit": best[0], "gait": best[1], "res": best[2], "sign": sgn},
                                                               indent=1))
            g += 1
    print("done", flush=True)


if __name__ == "__main__":
    main()
