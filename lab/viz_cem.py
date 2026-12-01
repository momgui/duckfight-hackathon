"""Data for the CEM evolution viewer: replay the best candidate of every generation.

  python viz_cem.py            -> runs/viz/cem_data.json
For the standing search (v1): every generation's best plays the same showcase bouts.
For the prone crawl search: every generation's best gait crawls alone in a 3 m ring.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
import strategies as S  # noqa: E402
from search import BASE_PANEL, entrant  # noqa: E402

OUT = LAB / "runs/viz"
OUT.mkdir(parents=True, exist_ok=True)
SHOW_OPPS = ["rookie", "alpha_pressure", "vel_counter", "hold"]
SHOW_SEED, SHOW_RAD = 5000, 0.5
EVERY = 2  # keep every 2nd policy step (25 Hz)


def record(pols, strategies, radius, seed, time_limit=30.0):
    from duckfight.match import round_seed
    rules = F.make_rules(radius, time_limit)
    arena = F.arena_for(rules)
    g = F.FastDuel(arena, pols, strategies, rules, round_seed(seed, 0))
    el, v, k = 0.0, None, 0
    frames = []
    while v is None:
        v, el, _ = g.step(el)
        if k % EVERY == 0:
            fr = []
            for i in (0, 1):
                x, y, yaw = g.location(i)
                up = float(g.data.xmat[arena.robots[i].trunk][8])
                fr += [round(float(x), 3), round(float(y), 3), round(float(yaw), 2), round(up, 2)]
            frames.append(fr)
        k += 1
    return {"frames": frames, "reason": v.reason, "winner": v.winner, "elapsed": round(el, 2)}


def stand_job(a):
    gen, params, opp = a
    me = F.Entrant("cmd", params).load()
    op = entrant(BASE_PANEL[opp]).load()
    r = record([me, op], ["chase", BASE_PANEL[opp][2]], SHOW_RAD, SHOW_SEED)
    r.update({"gen": gen, "opp": opp})
    return r


def crawl_job(a):
    gen, gait = a
    import crawl as C
    me = F.FastOnnx(C.build({"mode": "open", "gait": gait}))
    op = F.Entrant("hold", None, "idle").load()
    r = record([me, op], ["chase", "idle"], 3.0, 7000, time_limit=12.0)
    r.update({"gen": gen})
    return r


PRONE_OPPS = ["hold", "rookie~inert", "rookie", "alpha_chase", "vel_pressure"]


def prone_job(a):
    gen, params, opp = a
    import crawl as C
    import prone_search as P
    from search import BASE_PANEL as BP
    me = F.FastOnnx(C.build(params))
    op = P.opp_ent(opp).load()
    strat = BP[opp.replace("~inert", "")][2]
    r = record([me, op], ["chase", strat], SHOW_RAD, SHOW_SEED)
    r.update({"gen": gen, "opp": opp})
    return r


def prone_section(ex, run="prone3"):
    import crawl as C
    path = LAB / f"runs/{run}/log.jsonl"
    if not path.exists():
        return None
    log = [json.loads(x) for x in open(path)]
    for row in log:
        C.build(row["params"])
    res = list(ex.map(prone_job, [(row["gen"], row["params"], o) for row in log for o in PRONE_OPPS], chunksize=1))
    knobs = ["a_th", "k_push", "m_edge", "d_close", "m_close", "k_steer", "crawl_amp", "crawl_freq", "spin_amp", "spin_freq"]
    bounds = {"a_th": [0.15, 1.6], "k_push": [-0.05, 0.35], "m_edge": [0.05, 0.4], "d_close": [0.0, 0.45],
              "m_close": [0.0, 0.3], "k_steer": [0.3, 6.0], "crawl_amp": [0.4, 1.3], "crawl_freq": [0.6, 1.5],
              "spin_amp": [0.5, 1.3], "spin_freq": [0.6, 1.5]}
    gens = []
    for row in log:
        g = row["gen"]
        gens.append({"gen": g, "radius": 0.5 if g % 2 == 0 else 1.0, "best_fit": row["fit"],
                     "best_score": row["mean_score"], "per_opp": row["per_opp"],
                     "params": {k: row["params"][k] for k in knobs if k in row["params"]},
                     "bouts": {r["opp"]: {k: r[k] for k in ("frames", "reason", "winner", "elapsed")}
                               for r in res if r["gen"] == g}})
    return {"radius": SHOW_RAD, "seed": SHOW_SEED, "opps": PRONE_OPPS, "bounds": bounds, "gens": gens,
            "run": run}


def main():
    data = {}
    # ---- standing v1 search
    log = [json.loads(x) for x in open(LAB / "runs/search1/log.jsonl")]
    hall = {}
    hp = LAB / "runs/search1/hall.jsonl"
    if hp.exists():
        for x in open(hp):
            h = json.loads(x)
            g = h.get("gen")
            if g is not None and h.get("score") is not None:
                hall[g] = max(hall.get(g, 0.0), float(h["score"]))
    names, low, high = S.NAMES, S.LOW, S.HIGH
    for p in (row["best_params"] for row in log):
        S.path_for(p)
    jobs = [(row["gen"], row["best_params"], o) for row in log for o in SHOW_OPPS]
    # ---- prone crawl search (straight-line objective)
    clog_path = LAB / "runs/crawl/crawl_log.jsonl"
    clog = [json.loads(x) for x in open(clog_path)] if clog_path.exists() else []
    import crawl as C
    for row in clog:
        C.build({"mode": "open", "gait": row["gait"]})
    with ProcessPoolExecutor(6) as ex:
        sres = list(ex.map(stand_job, jobs, chunksize=1))
        cres = list(ex.map(crawl_job, [(row["gen"], row["gait"]) for row in clog], chunksize=1))
        prone = prone_section(ex)
    gens = []
    for row in log:
        g = row["gen"]
        gens.append({
            "gen": g, "radius": row["radius"], "best_fit": row["best_fit"], "best_score": row["best_score"],
            "mean_fit": row["mean_cand_fit"], "pop_avg": row["pop_avg"], "per_opp": row["best_per_opp"],
            "params": {n: row["best_params"][n] for n in names},
            "validation": hall.get(g),
            "bouts": {r["opp"]: {k: r[k] for k in ("frames", "reason", "winner", "elapsed")}
                      for r in sres if r["gen"] == g}})
    data["standing"] = {"radius": SHOW_RAD, "seed": SHOW_SEED, "opps": SHOW_OPPS,
                        "bounds": {n: [float(lo), float(hi)] for n, lo, hi in zip(names, low, high)},
                        "gens": gens}
    data["crawl"] = {"radius": 3.0, "gens": [{
        "gen": row["gen"], "best_fit": row["best_fit"], "mean_fit": row["mean_fit"],
        "world": row["best"][0]["world"], "turns": row["best"][0]["turns"],
        "freq": row["gait"]["freq"], "amp": row["gait"]["amp"],
        "bout": {k: r[k] for k in ("frames", "reason", "elapsed")}}
        for row in clog for r in cres if r["gen"] == row["gen"]]}
    if prone:
        data["prone"] = prone
    (OUT / "cem_data.json").write_text(json.dumps(data, separators=(",", ":")))
    print("saved", OUT / "cem_data.json", (OUT / "cem_data.json").stat().st_size, "bytes")


def pivot_job(a):
    gen, gait = a
    import spin_drill as SD
    op = F.Entrant("hold", None, "idle").load()
    r = record([SD.Seq(gait), op], ["chase", "idle"], 3.0, 7300, time_limit=SD.T_END)
    r.update({"gen": gen})
    return r


def add_pivot(tag="_fast"):
    """Add the spin-from-crawl-pose drill (spin_drill.py) to cem_data.json."""
    import crawl as C
    log = [json.loads(x) for x in open(LAB / f"runs/spin_drill/log{tag}.jsonl")]
    for row in log:
        C.build({"mode": "open", "gait": row["gait"]})
    with ProcessPoolExecutor(8) as ex:
        res = {r["gen"]: r for r in ex.map(pivot_job, [(row["gen"], row["gait"]) for row in log], chunksize=1)}
    path = OUT / "cem_data.json"
    data = json.loads(path.read_text())
    data["pivot"] = {"radius": 3.0, "window": [3.0, 7.0], "gens": [{
        "gen": row["gen"], "best_fit": row["best_fit"], "mean_fit": row["mean_fit"],
        "turns": float(np.mean([abs(r["rate"]) for r in row["best"]])),
        "same": float(np.mean([r["same"] for r in row["best"]])),
        "crawl_ratio": float(np.mean([r["crawl_ratio"] for r in row["best"]])),
        "freq": row["gait"]["freq"], "amp": row["gait"]["amp"],
        "bout": {k: res[row["gen"]][k] for k in ("frames", "reason", "elapsed")}} for row in log]}
    path.write_text(json.dumps(data, separators=(",", ":")))
    print("pivot gens:", len(data["pivot"]["gens"]), "size", path.stat().st_size)


if __name__ == "__main__" and sys.argv[1:2] == ["pivot"]:
    add_pivot()

if __name__ == "__main__" and sys.argv[1:2] not in (["spin"], ["pivot"]):
    main()


def spin_job(a):
    gen, gait = a
    import crawl as C
    me = F.FastOnnx(C.build({"mode": "open", "gait": gait}))
    op = F.Entrant("hold", None, "idle").load()
    r = record([me, op], ["chase", "idle"], 3.0, 7100, time_limit=12.0)
    r.update({"gen": gen})
    return r


def add_spin(tag="_refine"):
    """Add the spin search to an existing cem_data.json (no other replays recomputed)."""
    import crawl as C
    log = [json.loads(x) for x in open(LAB / f"runs/crawl/spin{tag}_log.jsonl")]
    for row in log:
        C.build({"mode": "open", "gait": row["gait"]})
    with ProcessPoolExecutor(8) as ex:
        res = {r["gen"]: r for r in ex.map(spin_job, [(row["gen"], row["gait"]) for row in log], chunksize=1)}
    path = OUT / "cem_data.json"
    data = json.loads(path.read_text())
    data["spin"] = {"radius": 3.0, "gens": [{
        "gen": row["gen"], "best_fit": row["best_fit"], "mean_fit": row["mean_fit"],
        "turns": float(np.mean([r["turns"] for r in row["best"]])),
        "world": float(np.mean([r["world"] for r in row["best"]])),
        "freq": row["gait"]["freq"], "amp": row["gait"]["amp"],
        "bout": {k: res[row["gen"]][k] for k in ("frames", "reason", "elapsed")}} for row in log]}
    path.write_text(json.dumps(data, separators=(",", ":")))
    print("spin gens:", len(data["spin"]["gens"]), "size", path.stat().st_size)


if __name__ == "__main__" and sys.argv[1:2] == ["spin"]:
    import numpy as np  # noqa: F811
    add_spin()
