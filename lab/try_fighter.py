"""Fast panel evaluation of one fighter (params JSON or ONNX file).

  python try_fighter.py runs/search1/best.json --seeds 5 --radius 0.5 1.0
  python try_fighter.py my.onnx --opps vel_pressure rookie --seeds 3
Prints per-opponent W/D/L. Uses the referee-identical fast runner, 10 processes.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
from search import BASE_PANEL, entrant  # noqa: E402


def load_fighter(arg):
    path = Path(arg)
    if path.suffix == ".onnx":
        return F.Entrant("onnx", str(path.resolve()))
    data = json.loads(path.read_text())
    params = data.get("params", data)
    return F.Entrant("cmd", params)


def job(a):
    me, on, spec, seed, sides, radius = a
    r = F.bout(me, entrant(spec), seed, sides, radius)
    r.update(opp=on, radius=radius)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fighter")
    ap.add_argument("--opps", nargs="*", default=list(BASE_PANEL))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=9000)
    ap.add_argument("--radius", type=float, nargs="*", default=[0.5])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    me = load_fighter(a.fighter)
    if me.kind == "cmd":
        import strategies as S

        S.path_for(me.ref)
    jobs = [(me, on, BASE_PANEL[on], s, sd, rad) for on in a.opps for rad in a.radius
            for s in range(a.first_seed, a.first_seed + a.seeds) for sd in ((0, 1), (1, 0))]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs))
    print(f"{len(res)} bouts in {time.time() - t:.0f}s")
    tot = [0, 0, 0]
    for rad in a.radius:
        print(f"\nradius {rad}")
        for on in a.opps:
            rs = [r for r in res if r["opp"] == on and r["radius"] == rad]
            w = sum(r["score"] == 1 for r in rs)
            l_ = sum(r["score"] == 0 for r in rs)
            d = len(rs) - w - l_
            tot = [tot[0] + w, tot[1] + d, tot[2] + l_]
            print(f"  {on:15s} W{w:3d} D{d:3d} L{l_:3d}   score {(w + d / 2) / len(rs):.2f}")
    n = sum(tot)
    print(f"\nTOTAL W{tot[0]} D{tot[1]} L{tot[2]}  score {(tot[0] + tot[1] / 2) / n:.3f}")


if __name__ == "__main__":
    main()
