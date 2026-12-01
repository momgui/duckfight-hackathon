"""Forward drill: learn the fastest STRAIGHT crawl towards the feet, in the real fight sequence.

Each trial (radius 0.5 m, real opponent present, referee disabled so the trial runs to the end):
  0-1 s : g12c15 exactly (so the robot falls into the true fight pose, servos included)
  1-7 s : the candidate crawl gait, open loop
Score = straight-line distance travelled from t=1.5 s to t=7 s along the feet direction measured
at t=1.5 s, per second, minus 0.5 x std over trials, minus 0.5 x |rotation of the feet direction|
in turns/s. No state injection: what is trained is what happens in a real bout.

  python forward_drill.py --init runs/crawl/crawl_best.json --hours 0.25 --workers 5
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

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import crawl as C  # noqa: E402
import fastsim as F  # noqa: E402

OUT = LAB / "runs/forward_drill"
OUT.mkdir(parents=True, exist_ok=True)
G12 = json.loads((LAB / "runs/finalists/sym_g12c15.json").read_text())
T_SW, T0, T_END = 1.0, 1.5, 7.0
TRIALS = [("hold", 21000), ("hold", 21001), ("hunter-stand", 21002), ("rookie", 21003), ("hold", 21004), ("vel_pressure", 21005)]
GLO = np.array([-C.BIAS_MAX] * 14 + [0.0] * 14 + [0.0] * 14 + [0.3])
GHI = np.array([C.BIAS_MAX] * 14 + [C.AMP_MAX] * 14 + [2 * math.pi] * 14 + [6.0])


def build_switch_path(gait):
    h = hashlib.sha1(json.dumps(gait, sort_keys=True).encode()).hexdigest()[:16]
    path = C.CACHE / f"fwd-{h}.onnx"
    if not path.exists():
        tmp = path.with_suffix(f".{h}.tmp")
        onnx.save(C.build_switch(G12, {"mode": "open", "gait": gait}, T_SW), str(tmp))
        tmp.replace(path)
    return str(path)


def opp(name):
    if name == "hold":
        return F.Entrant("hold", None, "idle")
    if name == "hunter-stand":
        return F.Entrant("onnx", str(LAB / "baselines/hunter-stand.onnx"), "chase")
    from ground import opp_ent
    return opp_ent(name)


def trial(gait_path, opp_name, seed):
    from duckfight.match import round_seed
    from duckfight.referee import Verdict
    # time_limit MUST stay 30 s: the policies read the clock from obs[70] = 1 - elapsed / time_limit.
    rules = F.make_rules(0.5, 30.0)
    arena = F.arena_for(rules)
    oe = opp(opp_name)
    g = F.FastDuel(arena, [F.FastOnnx(gait_path), oe.load()], ["chase", oe.strategy], rules, round_seed(seed, 0))
    g.referee.check = lambda xy, el: (Verdict(None, "timeout") if el >= T_END - 1e-9 else None)  # drill: no ring-out, stop at T_END
    tr = arena.robots[0].trunk
    el, v = 0.0, None
    p0 = h0 = None
    prev, turn = None, 0.0
    while v is None:
        v, el, _ = g.step(el)
        if el < T0:
            continue
        R = np.asarray(g.data.xmat[tr]).reshape(3, 3)
        hx, hy = -R[0, 2], -R[1, 2]
        ha = math.atan2(hy, hx)
        if p0 is None:
            p0 = np.array(g.location(0)[:2])
            h0 = np.array([hx, hy]) / (math.hypot(hx, hy) + 1e-9)
        if prev is not None:
            turn += (ha - prev + math.pi) % (2 * math.pi) - math.pi
        prev = ha
    p1 = np.array(g.location(0)[:2])
    dur = T_END - T0
    return {"forward": float((p1 - p0) @ h0 / dur), "turn": turn / (2 * math.pi) / dur,
            "net": float(np.linalg.norm(p1 - p0) / dur)}


def job(a):
    i, path, o, s = a
    try:
        r = trial(path, o, s)
    except Exception as e:  # noqa: BLE001
        r = {"forward": 0.0, "turn": 0.0, "net": 0.0, "err": str(e)}
    r["i"] = i
    return r


def score(rs):
    fw = [r["forward"] for r in rs]
    return float(np.mean(fw) - 0.5 * np.std(fw) - 0.5 * np.mean([abs(r["turn"]) for r in rs]))


def evaluate(gait, workers=5):
    path = build_switch_path(gait)
    with ProcessPoolExecutor(workers) as ex:
        rs = list(ex.map(job, [(0, path, o, s) for o, s in TRIALS]))
    return score(rs), rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--hours", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    if a.baseline:
        for f in a.init.split(","):
            gt = json.loads(Path(f).read_text())["gait"]
            sc, rs = evaluate(gt, a.workers)
            print(f"{Path(f).stem:24s} score {sc*100:5.1f} | en ligne droite vers l'avant {[round(r['forward']*100, 1) for r in rs]} cm/s"
                  f" | rotation {[round(r['turn'], 2) for r in rs]} tour/s", flush=True)
        return
    rng = np.random.default_rng(4242)
    mean = C.gait_to_vec(json.loads(Path(a.init).read_text())["gait"])
    std = (GHI - GLO) * 0.10
    deadline = time.time() + a.hours * 3600
    best = (-1e9, None, None)
    gen = 0
    with ProcessPoolExecutor(a.workers) as ex:
        while time.time() < deadline:
            t0 = time.time()
            vecs = [mean] + [np.clip(mean + std * rng.standard_normal(len(mean)), GLO, GHI) for _ in range(a.pop - 1)]
            gaits = [C.vec_to_gait(v) for v in vecs]
            paths = [build_switch_path(gt) for gt in gaits]
            res = {}
            for r in ex.map(job, [(i, paths[i], o, s) for i in range(a.pop) for o, s in TRIALS], chunksize=1):
                res.setdefault(r["i"], []).append(r)
            fits = np.array([score(res[i]) for i in range(a.pop)])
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
            if fits[i0] > best[0]:
                best = (float(fits[i0]), gaits[i0], res[i0])
            line = {"gen": gen, "secs": round(time.time() - t0, 1), "best_fit": float(fits[i0]), "mean_fit": float(fits.mean()),
                    "best": res[i0], "gait": gaits[i0]}
            with open(OUT / f"log{a.tag}.jsonl", "a") as fh:
                fh.write(json.dumps(line) + "\n")
            print(f"gen {gen} {line['secs']}s best={fits[i0]*100:.1f} | avant {[round(r['forward']*100, 1) for r in res[i0]]} cm/s"
                  f" | rotation {[round(r['turn'], 2) for r in res[i0]]} tour/s", flush=True)
            (OUT / f"best{a.tag}.json").write_text(json.dumps({"fit": best[0], "gait": best[1], "res": best[2]}, indent=1))
            gen += 1
    print("done", flush=True)


if __name__ == "__main__":
    main()
