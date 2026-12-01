"""Why do we lose / draw? Instrumented bouts at the tournament radius (0.5 m).

  python diag.py --fighter prone=runs/finalists/sym_g12c15.json --fighter stand=baselines/hunter-stand.onnx \
                 --seeds 8 --workers 5
Writes runs/diag/<name>.jsonl (one line per bout: outcome, contact, falls, edge margins, loss cause,
draw class, controller-mode shares for prone fighters, a 5 Hz trajectory) and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import crawl as C  # noqa: E402
import fastsim as F  # noqa: E402

OUT = LAB / "runs/diag"
OUT.mkdir(parents=True, exist_ok=True)
R = 0.5
CONTACT = 0.25  # trunk distance below which the two robots are in contact (prone bodies are long)


def opp_list():
    from ground import EXTRA
    from search import BASE_PANEL
    return list(BASE_PANEL) + list(EXTRA) + ["rookie~inert", "alpha_chase~inert", "vel_pressure~inert"]


def opp_entrant(o):
    sys.argv = [sys.argv[0], "--sym"]
    import prone_search as P
    from ground import opp_ent
    return P.opp_ent(o) if o.endswith("~inert") else opp_ent(o)


def prone_mode(p, obs):
    """Replicate the seek3 decision from the observation (for prone fighters)."""
    if not isinstance(p, dict) or p.get("mode") != "seek3":
        return None
    ox, oy, cx, cy, m = (float(obs[i]) for i in (61, 62, 67, 68, 69))
    dx, dy = ox - cx, oy - cy
    dn = math.hypot(dx, dy) + 1e-6
    tx, ty = ox + p["k_push"] * dx / dn, oy + p["k_push"] * dy / dn
    dist = math.hypot(ox, oy)
    m_lim = p["m_close"] if dist < p["d_close"] else p["m_edge"]
    danger = m < m_lim
    if danger:
        tx, ty = cx, cy
    db = np.array([p["db"][0], 0.0, p["db"][2]])
    db /= np.linalg.norm(db) + 1e-9
    r20, r21, r22 = -float(obs[3]), -float(obs[4]), -float(obs[5])
    n = math.sqrt(r21 * r21 + r22 * r22 + 1e-6)
    hx = n * db[0] - r22 * r20 * db[2] / n
    hy = -r21 * db[2] / n
    a = math.atan2(ty, tx) - math.atan2(hy, hx)
    a = (a + math.pi) % (2 * math.pi) - math.pi
    if "push" in p and dist < p.get("d_push", 0.25) and abs(a) < p["a_th"]:
        return "pousse"
    if abs(a) > p["a_th"]:
        return "pivote_bord" if danger else "pivote"
    return "fuit_bord" if danger else "rampe"


def bout(job):
    name, spec, opp, seed, sides = job
    from duckfight.match import round_seed
    rules = F.make_rules(R, 30.0)
    arena = F.arena_for(rules)
    me = F.FastOnnx(spec) if isinstance(spec, str) else F.FastOnnx(C.build(spec))
    op_e = opp_entrant(opp)
    op = op_e.load()
    pols = [me, op] if sides == (0, 1) else [op, me]
    strat = ["chase", op_e.strategy] if sides == (0, 1) else [op_e.strategy, "chase"]
    g = F.FastDuel(arena, pols, strat, rules, round_seed(seed, 0))
    a = 0 if sides == (0, 1) else 1  # our physical side
    rob = arena.robots
    el, v, k = 0.0, None, 0
    first_contact = None
    contact_t = 0.0
    fall = {"me": None, "opp": None}
    minm = {"me": 9.0, "opp": 9.0}
    edge_t = {"me": 0.0, "opp": 0.0}
    modes = {}
    traj = []
    hist = []  # (t, my_margin, opp_margin, dist, contact, my_up, opp_up, my_speed)
    prev_xy = None
    dt = 0.02
    while v is None:
        obs = g.observation(a, el, True)
        mode = prone_mode(spec, obs)
        v, el, _ = g.step(el)
        k += 1
        mx, my, _ = g.location(a)
        ox, oy, _ = g.location(1 - a)
        up_me = float(g.data.xmat[rob[a].trunk][8])
        up_op = float(g.data.xmat[rob[1 - a].trunk][8])
        d = math.hypot(ox - mx, oy - my)
        m_me, m_op = R - math.hypot(mx, my), R - math.hypot(ox, oy)
        sp = 0.0 if prev_xy is None else math.hypot(mx - prev_xy[0], my - prev_xy[1]) / dt
        prev_xy = (mx, my)
        c = d < CONTACT
        if c:
            contact_t += dt
            if first_contact is None:
                first_contact = el
        for who, up in (("me", up_me), ("opp", up_op)):
            if fall[who] is None and up < 0.5:
                fall[who] = round(el, 2)
        minm["me"], minm["opp"] = min(minm["me"], m_me), min(minm["opp"], m_op)
        edge_t["me"] += dt * (m_me < 0.1)
        edge_t["opp"] += dt * (m_op < 0.1)
        if mode:
            modes[mode] = modes.get(mode, 0) + 1
        hist.append((el, m_me, m_op, d, c, up_me, up_op, sp))
        if k % 10 == 0:
            traj.append([round(el, 1), round(mx, 3), round(my, 3), round(ox, 3), round(oy, 3), round(up_me, 2), round(up_op, 2),
                         mode or ""])
    winner = v.winner
    score = None if v.reason in ("simulation_fault",) else (0.5 if winner is None else (1.0 if winner == a else 0.0))
    rec = {"fighter": name, "opp": opp, "seed": seed, "side": a, "score": score, "reason": v.reason,
           "elapsed": round(el, 2), "first_contact": None if first_contact is None else round(first_contact, 2),
           "contact_s": round(contact_t, 2), "fall_me": fall["me"], "fall_opp": fall["opp"],
           "min_margin_me": round(minm["me"], 3), "min_margin_opp": round(minm["opp"], 3),
           "edge_s_me": round(edge_t["me"], 2), "edge_s_opp": round(edge_t["opp"], 2),
           "end_up_me": round(hist[-1][5], 2), "end_up_opp": round(hist[-1][6], 2),
           "modes": {m: round(n * dt, 2) for m, n in modes.items()}, "traj": traj}
    # loss cause: who was near us during the last second before we went out?
    if score == 0.0 and v.reason == "ringout":
        last = [h for h in hist if h[0] >= el - 1.0]
        rec["loss_contact_last1s"] = round(sum(h[4] for h in last) * dt, 2)
        rec["loss_cause"] = "poussé" if rec["loss_contact_last1s"] > 0.2 else "sorti seul"
        rec["loss_my_up"] = round(float(np.mean([h[5] for h in last])), 2)
        rec["loss_opp_up"] = round(float(np.mean([h[6] for h in last])), 2)
        rec["loss_mode_last1s"] = None
    if score == 0.5:
        opp_down = hist[-1][6] < 0.5
        me_down = hist[-1][5] < 0.5
        if contact_t < 0.5:
            cls = "jamais au contact"
        elif opp_down and minm["opp"] > 0.15:
            cls = "adversaire au sol, pas rapproché du bord"
        elif opp_down:
            cls = "adversaire au sol, rapproché du bord sans sortir"
        elif minm["opp"] > 0.15:
            cls = "adversaire debout, contact sans le pousser au bord"
        else:
            cls = "adversaire debout, poussé au bord sans sortir"
        rec["draw_class"] = cls
        rec["draw_me_down"] = me_down
    if score == 1.0:
        rec["win_opp_down_at_exit"] = hist[-1][6] < 0.5
        rec["win_contact_last1s"] = round(sum(h[4] for h in hist if h[0] >= el - 1.0) * dt, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fighter", action="append", required=True, help="name=path(.onnx or params .json)")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    fighters = {}
    for f in a.fighter:
        n, path = f.split("=", 1)
        if path.endswith(".json"):
            d = json.loads((LAB / path).read_text())
            d = d.get("params", d)
            C.build(d)
            fighters[n] = d
        else:
            fighters[n] = str(LAB / path)
    opps = opp_list()
    jobs = [(n, s, o, seed, sd) for n, s in fighters.items() for o in opps
            for seed in range(a.first_seed, a.first_seed + a.seeds) for sd in ((0, 1), (1, 0))]
    print(len(jobs), "combats", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(bout, jobs, chunksize=2))
    for n in fighters:
        rs = [r for r in res if r["fighter"] == n]
        with open(OUT / f"{n}.jsonl", "w") as fh:
            for r in rs:
                fh.write(json.dumps(r) + "\n")
        w = sum(r["score"] == 1 for r in rs)
        l_ = sum(r["score"] == 0 for r in rs)
        print(f"{n}: V{w} N{len(rs) - w - l_} D{l_} sur {len(rs)}", flush=True)
    print("saved in", OUT)


if __name__ == "__main__":
    main()
