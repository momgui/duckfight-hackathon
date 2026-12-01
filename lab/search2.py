"""Search v2: research-informed noisy optimisation for the hunter2 commander. Resumable.

* Common random numbers: every candidate in a rung plays the same (opponent, seed, side, radius).
* Successive halving (Hyperband-style): POP on a short rung, the top survive to longer rungs.
* Noisy CEM (Szita & Lorincz 2006): weighted elite update + decaying extra variance + floor.
* Running elite archive (anti winner's curse): elites are re-evaluated on fresh seeds every
  generation; ranked by a lower confidence bound mean - 0.5/sqrt(n).
* Robust fitness: mean + lam*worst-opponent mean + annealed edge-pressure shaping (Bansal 2018).
* PFSP-style opponent sampling for the first rung: weight (1-p)^2 + floor (AlphaStar 2019).
* League: archive champion joins the panel every LEAGUE_EVERY generations (last 4 kept).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import strategies as S  # noqa: E402
from search import BASE_PANEL, job  # noqa: E402

FAMILY = "hunter2"
NAMES, LOW, HIGH, DEFAULT = S.NAMES2, S.LOW2, S.HIGH2, S.DEFAULT2
if "--family" in sys.argv and sys.argv[sys.argv.index("--family") + 1] == "hunter3":
    FAMILY = "hunter3"
    NAMES, LOW, HIGH, DEFAULT = S.NAMES3, S.LOW3, S.HIGH3, S.DEFAULT3
SPAN = HIGH - LOW


def lcb(entry):
    n = max(1, entry["n"])
    return entry["sum"] / n - 0.5 / np.sqrt(n)


def stats(rs, panel_names, shaping_w):
    sc = [0.0 if r["score"] is None else r["score"] for r in rs]
    per = {}
    for r, s in zip(rs, sc):
        per.setdefault(r["opp"], []).append(s)
    per_m = {k: float(np.mean(v)) for k, v in per.items()}
    shaping = np.mean([max(0.0, 0.3 - r["opp_min_margin"]) / 0.3 for r in rs])
    mean = float(np.mean(sc))
    worst = min(per_m.values())
    return mean + 0.15 * worst + shaping_w * shaping, mean, per_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LAB / "runs/search2"))
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--gens", type=int, default=500)
    ap.add_argument("--league-every", type=int, default=6)
    ap.add_argument("--validate-every", type=int, default=6)
    ap.add_argument("--init", default=None)
    ap.add_argument("--family", default="hunter2")
    ap.add_argument("--init-std", type=float, default=0.25)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = out / "state.json"
    deadline = time.time() + a.hours * 3600
    if sp.exists():
        st = json.loads(sp.read_text())
        print("resume gen", st["gen"], flush=True)
    else:
        mean = DEFAULT.copy()
        if a.init:
            init = json.loads(Path(a.init).read_text())
            init = init.get("params", init)
            init = init.get("best_params", init)
            mean = np.array([init.get(n, DEFAULT[i]) for i, n in enumerate(NAMES)])
        p0 = 0.5
        if a.init:
            p0 = 0.8 if init.get("walker") == "alpha_walking" else 0.2
        st = {"gen": 0, "mean": mean.tolist(), "std": (SPAN * a.init_std).tolist(), "p_alpha": p0,
              "pfsp": {}, "archive": {}, "league": {}, "hall": []}
    rng = np.random.default_rng(777 + st["gen"])

    def panel_now():
        p = dict(BASE_PANEL)
        for n, prm in st["league"].items():
            p[n] = ("cmd", prm, "chase")
        return p

    with ProcessPoolExecutor(a.workers) as ex:
        while st["gen"] < a.gens and time.time() < deadline:
            g, t0 = st["gen"], time.time()
            panel = panel_now()
            names = list(panel)
            shaping_w = 0.05 * max(0.0, 1 - g / 30)
            mean, std = np.array(st["mean"]), np.array(st["std"])
            # ----- candidates
            cands, vecs = {}, {}
            for i in range(a.pop):
                v = mean.copy() if i == 0 else np.clip(mean + std * rng.standard_normal(len(mean)), LOW, HIGH)
                w = ("alpha_walking" if st["p_alpha"] >= 0.5 else "velstand") if i == 0 else (
                    "alpha_walking" if rng.random() < st["p_alpha"] else "velstand")
                cid = f"g{g}c{i}"
                cands[cid], vecs[cid] = S.to_params(v, w, FAMILY), v
            for p in cands.values():
                S.path_for(p)
            # ----- rung tuples (common random numbers)
            base_seed = 20000 + 100 * g
            pf = np.array([(1 - st["pfsp"].get(n, 0.5)) ** 2 + 0.1 for n in names])
            pf /= pf.sum()
            r1_opps = list(rng.choice(names, size=min(6, len(names)), replace=False, p=pf))
            rad_a = 0.5 if g % 2 == 0 else 1.0
            rad_b = 1.0 if rad_a == 0.5 else 0.5
            rungs = [
                [(o, base_seed, sd, rad_a) for o in r1_opps for sd in ((0, 1), (1, 0))],
                [(o, base_seed + 1, sd, rad_a) for o in names for sd in ((0, 1), (1, 0))],
                [(o, base_seed + 2, sd, rad_b) for o in names for sd in ((0, 1), (1, 0))],
            ]
            keep = [a.pop, 12, 5]
            results = {c: [] for c in cands}
            alive = list(cands)
            for k, tuples in enumerate(rungs):
                alive = alive[: keep[k]]
                jobs = [(c, cands[c], o, panel[o], s, sd, rad) for c in alive for (o, s, sd, rad) in tuples]
                for r in ex.map(job, jobs, chunksize=1):
                    results[r["cand"]].append(r)
                if k == 0:  # PFSP stats from the broad rung
                    for o in r1_opps:
                        sc = [x["score"] or 0.0 for c in alive for x in results[c] if x["opp"] == o]
                        st["pfsp"][o] = 0.7 * st["pfsp"].get(o, 0.5) + 0.3 * float(np.mean(sc))
                alive.sort(key=lambda c: -stats(results[c], names, shaping_w)[0])
            # ----- archive: add top-3 of this gen, re-evaluate top archived on fresh tuples
            for c in alive[:3]:
                f, m, _ = stats(results[c], names, 0)
                st["archive"][c] = {"params": cands[c], "sum": m * len(results[c]), "n": len(results[c])}
            arch = sorted(st["archive"], key=lambda c: -lcb(st["archive"][c]))[:6]
            st["archive"] = {c: st["archive"][c] for c in arch}
            fresh = [(o, base_seed + 3, sd, rad) for o in names for sd in ((0, 1), (1, 0)) for rad in (0.5, 1.0)]
            jobs = [(c, st["archive"][c]["params"], o, panel[o], s, sd, rad)
                    for c in arch[:4] for (o, s, sd, rad) in fresh]
            for r in ex.map(job, jobs, chunksize=1):
                e = st["archive"][r["cand"]]
                e["sum"] += 0.0 if r["score"] is None else r["score"]
                e["n"] += 1
            # ----- noisy CEM update from the ranked survivors (rung>=2)
            elite = alive[:5] + [c for c in sorted(results, key=lambda c: -stats(results[c], names, shaping_w)[0])
                                 if c not in alive[:5] and len(results[c]) > len(rungs[0])][:1]
            ev = np.array([vecs[c] for c in elite])
            wts = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
            wts /= wts.sum()
            nm = (wts[:, None] * ev).sum(0)
            var = (wts[:, None] * (ev - nm) ** 2).sum(0)
            extra = (0.08 * SPAN) ** 2 * max(0.0, 1 - g / 40)
            mean = 0.3 * mean + 0.7 * nm
            std = np.clip(np.sqrt(0.5 * std**2 + 0.5 * var + extra), 0.03 * SPAN, 0.35 * SPAN)
            af = np.mean([cands[c]["walker"] == "alpha_walking" for c in elite])
            st["p_alpha"] = float(np.clip(0.6 * st["p_alpha"] + 0.4 * af, 0.1, 0.9))
            st["mean"], st["std"] = mean.tolist(), std.tolist()
            top = arch[0]
            te = st["archive"][top]
            best = alive[0]
            f, m, per = stats(results[best], names, 0)
            line = {"gen": g, "secs": round(time.time() - t0, 1), "gen_best": best, "gen_best_mean": m,
                    "gen_best_per_opp": per, "arch_top": top, "arch_top_mean": te["sum"] / te["n"],
                    "arch_top_n": te["n"], "arch_top_lcb": lcb(te), "p_alpha": st["p_alpha"],
                    "pfsp": st["pfsp"], "arch_top_params": te["params"]}
            with open(out / "log.jsonl", "a") as fh:
                fh.write(json.dumps(line) + "\n")
            print(f"gen {g} {line['secs']}s best={m:.3f} archive_top={top} mean={te['sum']/te['n']:.3f} "
                  f"n={te['n']} lcb={lcb(te):.3f} pA={st['p_alpha']:.2f}", flush=True)
            (out / "best.json").write_text(json.dumps({"id": top, "params": te["params"],
                                                       "mean": te["sum"] / te["n"], "n": te["n"]}, indent=1))
            st["gen"] = g + 1
            if st["gen"] % a.league_every == 0:
                st["league"][f"champ2_g{g}"] = te["params"]
                while len(st["league"]) > 4:
                    st["league"].pop(next(iter(st["league"])))
                print("   league:", list(st["league"]), flush=True)
            sp.write_text(json.dumps(st))
    print("done", flush=True)


if __name__ == "__main__":
    main()
