"""Experiment: behaviour when the opponent is down (and when we are down).

Variants of hunter-g19c0 rebuilt in the hunter3 family. Fast runner (referee-identical).
  python exp_down.py --seeds 6 --hold-seeds 20
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
import strategies as S  # noqa: E402
from search import BASE_PANEL, entrant  # noqa: E402

G19 = json.loads((LAB / "runs/finalists/v1_top0.json").read_text())
G19 = G19.get("params", G19)
G19 = G19.get("best_params", G19)


def h3(**kw):
    p = {k: v for k, v in G19.items()}
    p.update({"family": "hunter3", "contact_dist": 0.05, "close_speed": p["speed"],
              "down_up": p["fall_up"], "down_push": p["k_push"],
              "down_speed": p["speed"] + p["boost"], "down_standoff": 0.0})
    p.update(kw)
    return p


VARIANTS = {
    "g19c0": dict(G19),
    "h1eq": h3(),
    "stand": h3(down_speed=0.0),
    "standoff": h3(down_speed=0.4, down_standoff=0.25),
    "slowpush": h3(down_speed=0.32, down_push=0.10),
    "h1eq+self": h3(self_up=0.5),
    "stand+self": h3(down_speed=0.0, self_up=0.5),
    "standoff+self": h3(down_speed=0.4, down_standoff=0.25, self_up=0.5),
    "slowpush+self": h3(down_speed=0.32, down_push=0.10, self_up=0.5),
}


def job(a):
    name, opp, seed, sides, radius = a
    r = F.bout(F.Entrant("cmd", VARIANTS[name]), entrant(BASE_PANEL[opp]), seed, sides, radius)
    r["tag"] = (name, opp, radius)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--hold-seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=9100)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    names = a.only or list(VARIANTS)
    for n in names:
        S.path_for(VARIANTS[n])
    jobs = []
    for n in names:
        for opp in BASE_PANEL:
            k = a.hold_seeds if opp == "hold" else a.seeds
            for s in range(a.first_seed, a.first_seed + k):
                for sd in ((0, 1), (1, 0)):
                    for rad in (0.5, 1.0):
                        jobs.append((n, opp, s, sd, rad))
    print(len(jobs), "bouts", flush=True)
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs, chunksize=2))
    print(f"done in {time.time() - t:.0f}s", flush=True)
    out = {}
    print(f"{'variant':15s} | {'hold r0.5':>14s} {'hold r1.0':>14s} | {'panel r0.5':>16s} {'panel r1.0':>16s} | worst-opp")
    for n in names:
        row = {}
        cells = []
        for opp_set in ("hold", "panel"):
            for rad in (0.5, 1.0):
                rs = [r for r in res if r["tag"][0] == n and r["tag"][2] == rad
                      and ((r["tag"][1] == "hold") == (opp_set == "hold"))]
                w = sum(r["score"] == 1 for r in rs)
                l_ = sum(r["score"] == 0 for r in rs)
                d = len(rs) - w - l_
                sc = (w + d / 2) / len(rs)
                row[f"{opp_set}@{rad}"] = {"w": w, "d": d, "l": l_, "score": sc}
                cells.append(f"{sc:.3f} {w:>2d}/{d:>2d}/{l_:<2d}")
        per = {}
        for opp in BASE_PANEL:
            per[opp] = float(np.mean([r["score"] or 0 for r in res if r["tag"][0] == n and r["tag"][1] == opp]))
        row["per_opp"] = per
        worst = min(per, key=per.get)
        out[n] = row
        print(f"{n:15s} | {cells[0]:>14s} {cells[1]:>14s} | {cells[2]:>16s} {cells[3]:>16s} | {worst} {per[worst]:.2f}")
    dest = LAB / "runs/exp_down.json"
    dest.write_text(json.dumps(out, indent=1))
    print("saved", dest)


if __name__ == "__main__":
    main()
