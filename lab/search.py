"""Overnight autonomous strategy search (cross-entropy method + league), resumable.

Each generation: sample POP commanders, compile each to the exact sumo_v1 ONNX, play every
candidate against the opponent panel (both sides, common seeds), update the sampling
distribution from the elite. Every VALIDATE_EVERY generations the current mean and best
candidates are scored on a fixed validation set (both radii, unseen seeds) -> hall of fame.
Every LEAGUE_EVERY generations the best validated commander joins the opponent panel.

State and logs live in --out; rerunning with the same --out resumes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
import strategies as S  # noqa: E402

VEL, ALP = str(F.POLICIES / "velstand.onnx"), str(F.POLICIES / "alpha_walking.onnx")
ROOK = str(F.KIT / "examples/baselines/rookie-starter.onnx")
OPPD = LAB / "opponents"

BASE_PANEL = {
    "vel_pressure": ("onnx", VEL, "pressure"),
    "vel_counter": ("onnx", VEL, "counter"),
    "vel_chase": ("onnx", VEL, "chase"),
    "alpha_pressure": ("onnx", ALP, "pressure"),
    "alpha_counter": ("onnx", ALP, "counter"),
    "alpha_chase": ("onnx", ALP, "chase"),
    "hold": ("hold", None, "idle"),
    "rookie": ("onnx", ROOK, "chase"),
    "pilot": ("onnx", str(OPPD / "pilot.onnx"), "chase"),
    "rookie_aggr": ("onnx", str(OPPD / "rookie_aggr.onnx"), "chase"),
    "make_default": ("onnx", str(OPPD / "make_default.onnx"), "chase"),
}


def entrant(spec):
    kind, ref, strat = spec
    return F.Entrant(kind, ref, strat)


def job(args):
    cand_id, p, opp_name, opp_spec, seed, sides, radius = args
    try:
        r = F.bout(F.Entrant("cmd", p), entrant(opp_spec), seed, sides, radius)
    except Exception as e:  # a broken candidate scores zero, never crashes the run
        r = {"score": 0.0, "reason": f"error:{type(e).__name__}", "opp_min_margin": 1.0, "elapsed": 0}
    r.update(cand=cand_id, opp=opp_name, radius=radius)
    return r


def fitness(results):
    scores = [0.0 if r["score"] is None else r["score"] for r in results]
    shaping = [max(0.0, 0.3 - r["opp_min_margin"]) / 0.3 for r in results]
    return float(np.mean(scores) + 0.05 * np.mean(shaping)), float(np.mean(scores))


def run_jobs(ex, jobs):
    return list(ex.map(job, jobs, chunksize=1))


def evaluate_set(ex, cands, panel, seeds, radii):
    jobs = [
        (cid, p, on, os_, s, sd, rad)
        for cid, p in cands.items()
        for on, os_ in panel.items()
        for s in seeds
        for sd in ((0, 1), (1, 0))
        for rad in radii
    ]
    res = run_jobs(ex, jobs)
    out = {}
    for cid in cands:
        rs = [r for r in res if r["cand"] == cid]
        f, s = fitness(rs)
        per = {}
        for on in panel:
            sc = [r["score"] or 0.0 for r in rs if r["opp"] == on]
            per[on] = round(float(np.mean(sc)), 3)
        wins = sum(r["score"] == 1.0 for r in rs)
        losses = sum(r["score"] == 0.0 for r in rs)
        out[cid] = {"fitness": f, "score": s, "per_opp": per, "w": wins, "l": losses,
                    "d": len(rs) - wins - losses, "n": len(rs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LAB / "runs/search1"))
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seeds-per-gen", type=int, default=2)
    ap.add_argument("--validate-every", type=int, default=5)
    ap.add_argument("--league-every", type=int, default=10)
    ap.add_argument("--hours", type=float, default=7.5)
    ap.add_argument("--init", default=None, help="json file with initial params (mean)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    deadline = time.time() + args.hours * 3600

    if state_path.exists():
        st = json.loads(state_path.read_text())
        print("resuming at gen", st["gen"], flush=True)
    else:
        mean = S.DEFAULT.copy()
        p_alpha = 0.5
        if args.init:
            init = json.loads(Path(args.init).read_text())
            mean = np.array([init[n] for n in S.NAMES])
            p_alpha = 0.8 if init.get("walker") == "alpha_walking" else 0.2
        st = {"gen": 0, "mean": mean.tolist(), "std": ((S.HIGH - S.LOW) * 0.25).tolist(),
              "p_alpha": p_alpha, "league": {}, "hall": [], "best_val": None}

    panel = dict(BASE_PANEL)
    for name, p in st["league"].items():
        panel[name] = ("cmd", p, "chase")
    val_seeds = [5000, 5001, 5002]
    rng = np.random.default_rng(1234 + st["gen"])
    span = S.HIGH - S.LOW

    with ProcessPoolExecutor(args.workers) as ex:
        while st["gen"] < args.gens and time.time() < deadline:
            g = st["gen"]
            t0 = time.time()
            mean, std = np.array(st["mean"]), np.array(st["std"])
            radius = 1.0 if g % 3 == 2 else 0.5
            seeds = [100 + g * args.seeds_per_gen + i for i in range(args.seeds_per_gen)]
            cands, vecs = {}, {}
            for i in range(args.pop):
                if i == 0:
                    v = mean.copy()  # always re-test the mean
                else:
                    v = np.clip(mean + std * rng.standard_normal(len(mean)), S.LOW, S.HIGH)
                w = "alpha_walking" if rng.random() < st["p_alpha"] else "velstand"
                if i == 0:
                    w = "alpha_walking" if st["p_alpha"] >= 0.5 else "velstand"
                cid = f"g{g}c{i}"
                cands[cid] = S.to_params(v, w)
                vecs[cid] = v
            for p in cands.values():  # compile once in the parent so workers just load
                S.path_for(p)
            res = evaluate_set(ex, cands, panel, seeds, [radius])
            ranked = sorted(res, key=lambda c: -res[c]["fitness"])
            elite = ranked[: args.elite]
            ev = np.array([vecs[c] for c in elite])
            weights = np.log(args.elite + 0.5) - np.log(np.arange(1, args.elite + 1))
            weights /= weights.sum()
            new_mean = (weights[:, None] * ev).sum(0)
            new_std = np.sqrt((weights[:, None] * (ev - new_mean) ** 2).sum(0))
            mean = 0.3 * mean + 0.7 * new_mean
            std = np.clip(0.5 * std + 0.5 * new_std, 0.03 * span, 0.35 * span)
            alpha_frac = np.mean([cands[c]["walker"] == "alpha_walking" for c in elite])
            st["p_alpha"] = float(np.clip(0.6 * st["p_alpha"] + 0.4 * alpha_frac, 0.1, 0.9))
            st["mean"], st["std"] = mean.tolist(), std.tolist()
            best = ranked[0]
            log = {"gen": g, "radius": radius, "seeds": seeds, "secs": round(time.time() - t0, 1),
                   "best": best, "best_fit": res[best]["fitness"], "best_score": res[best]["score"],
                   "mean_cand_fit": res[f"g{g}c0"]["fitness"],
                   "pop_avg": float(np.mean([r["score"] for r in res.values()])),
                   "p_alpha": st["p_alpha"], "best_per_opp": res[best]["per_opp"],
                   "best_params": cands[best], "panel": list(panel)}
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(log) + "\n")
            print(f"gen {g} r={radius} {log['secs']}s best={res[best]['score']:.3f} "
                  f"mean_c={res[f'g{g}c0']['score']:.3f} pop={log['pop_avg']:.3f} pA={st['p_alpha']:.2f}",
                  flush=True)

            st["gen"] = g + 1
            if st["gen"] % args.validate_every == 0:
                vc = {"mean": S.to_params(mean, "alpha_walking" if st["p_alpha"] >= 0.5 else "velstand")}
                for c in elite[:3]:
                    vc[c] = cands[c]
                for p in vc.values():
                    S.path_for(p)
                vres = evaluate_set(ex, vc, BASE_PANEL, val_seeds, [0.5, 1.0])
                for cid, r in vres.items():
                    entry = {"gen": g, "id": cid, "params": vc[cid], **r}
                    st["hall"].append(entry)
                    with open(out / "hall.jsonl", "a") as f:
                        f.write(json.dumps(entry) + "\n")
                    print(f"   VAL {cid}: score={r['score']:.3f} W{r['w']}/D{r['d']}/L{r['l']}", flush=True)
                top = max(st["hall"], key=lambda e: e["score"])
                st["best_val"] = top
                (out / "best.json").write_text(json.dumps(top, indent=1))
                if st["gen"] % args.league_every == 0:
                    name = f"champ_g{g}"
                    st["league"][name] = top["params"]
                    if len(st["league"]) > 3:
                        st["league"].pop(next(iter(st["league"])))
                    panel = dict(BASE_PANEL)
                    for n, p in st["league"].items():
                        panel[n] = ("cmd", p, "chase")
                    print("   league:", list(st["league"]), flush=True)
            state_path.write_text(json.dumps(st))
    print("done", flush=True)


if __name__ == "__main__":
    main()
