"""Final selection: large re-evaluation on unseen seeds + round-robin between finalists.

  python final_eval.py --cands name=path.json ... --seeds 8 --first-seed 7000
Writes runs/final/report.json and prints a ranking. Fast runner (referee-identical).
"""

import argparse
import itertools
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

ROOK = str(F.KIT / "examples/baselines/rookie-starter.onnx")


def load(path):
    d = json.loads(Path(path).read_text())
    for k in ("params", "best_params"):
        if k in d:
            d = d[k]
    return d


def ent(x):
    if isinstance(x, dict):
        return F.Entrant("cmd", x)
    if x == "rookie":
        return F.Entrant("onnx", ROOK, "chase")
    return entrant(BASE_PANEL[x])


def job(a):
    tag, me, opp, seed, sides, radius = a
    r = F.bout(ent(me), ent(opp), seed, sides, radius)
    r["tag"] = tag
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=str(LAB / "runs/final"))
    a = ap.parse_args()
    cands = {}
    for c in a.cands:
        n, p = c.split("=", 1)
        cands[n] = load(p)
        S.path_for(cands[n])
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    jobs = []
    for n, p in cands.items():
        for on in BASE_PANEL:
            for s in seeds:
                for sd in ((0, 1), (1, 0)):
                    for rad in (0.5, 1.0):
                        jobs.append(((n, on, rad), p, on, s, sd, rad))
    names = list(cands) + ["rookie"]
    for x, y in itertools.combinations(names, 2):
        for s in seeds:
            for sd in ((0, 1), (1, 0)):
                for rad in (0.5, 1.0):
                    jobs.append((("H2H", x, y, rad), cands.get(x, x), cands.get(y, y), s + 500, sd, rad))
    print(len(jobs), "bouts", flush=True)
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs, chunksize=2))
    print(f"done in {time.time() - t:.0f}s", flush=True)
    rep = {"seeds": seeds, "panel": {}, "h2h": {}}
    for n in cands:
        rows = {}
        for rad in (0.5, 1.0):
            rs = [r for r in res if r["tag"][0] == n and r["tag"][2] == rad]
            w = sum(r["score"] == 1 for r in rs)
            l_ = sum(r["score"] == 0 for r in rs)
            per = {on: float(np.mean([r["score"] or 0 for r in rs if r["tag"][1] == on])) for on in BASE_PANEL}
            rows[str(rad)] = {"w": w, "d": len(rs) - w - l_, "l": l_, "score": (w + (len(rs) - w - l_) / 2) / len(rs),
                              "worst": min(per.values()), "per_opp": per}
        rep["panel"][n] = rows
    for x, y in itertools.combinations(names, 2):
        for rad in (0.5, 1.0):
            rs = [r for r in res if r["tag"][0] == "H2H" and r["tag"][1] == x and r["tag"][2] == y and r["tag"][3] == rad]
            w = sum(r["score"] == 1 for r in rs)
            l_ = sum(r["score"] == 0 for r in rs)
            rep["h2h"][f"{x} vs {y} @ {rad}"] = {"w": w, "d": len(rs) - w - l_, "l": l_}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print("\nPANEL (11 opponents x seeds x 2 sides)")
    for n, rows in rep["panel"].items():
        r5, r1 = rows["0.5"], rows["1.0"]
        print(f"  {n:14s} r0.5 {r5['score']:.3f} (W{r5['w']} D{r5['d']} L{r5['l']}, worst {r5['worst']:.2f})"
              f" | r1.0 {r1['score']:.3f} (W{r1['w']} D{r1['d']} L{r1['l']}, worst {r1['worst']:.2f})")
    print("\nHEAD TO HEAD (W/D/L for the first named)")
    for k, v in rep["h2h"].items():
        print(f"  {k:40s} W{v['w']} D{v['d']} L{v['l']}")


if __name__ == "__main__":
    main()
