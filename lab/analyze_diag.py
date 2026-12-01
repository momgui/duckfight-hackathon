"""Aggregate runs/diag/*.jsonl into a cause breakdown (printed + runs/diag/summary.json)."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "runs/diag"


def pct(n, d):
    return f"{n}/{d} ({100 * n / max(1, d):.0f} %)"


def med(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else round(float(np.median(xs)), 2)


def analyse(name):
    rs = [json.loads(x) for x in open(D / f"{name}.jsonl")]
    n = len(rs)
    W = [r for r in rs if r["score"] == 1]
    Dr = [r for r in rs if r["score"] == 0.5]
    L = [r for r in rs if r["score"] == 0]
    out = {"n": n, "W": len(W), "D": len(Dr), "L": len(L)}
    print(f"\n===== {name} : {len(W)} V / {len(Dr)} N / {len(L)} D sur {n} combats (rayon 0,5 m)")
    # per opponent
    per = defaultdict(lambda: [0, 0, 0])
    for r in rs:
        per[r["opp"]][0 if r["score"] == 1 else 1 if r["score"] == 0.5 else 2] += 1
    out["per_opp"] = dict(per)
    print("par adversaire (V/N/D):", {k: "/".join(map(str, v)) for k, v in per.items()})
    # losses
    lc = Counter(r.get("loss_cause", r["reason"]) for r in L)
    out["loss_causes"] = dict(lc)
    print("DÉFAITES, cause:", {k: pct(v, len(L)) for k, v in lc.items()})
    print("   défaites par adversaire:", dict(Counter(r["opp"] for r in L)))
    print("   défaites: nous au sol à la sortie", pct(sum(r.get("loss_my_up", 1) < 0.5 for r in L), len(L)),
          "| adversaire au sol à la sortie", pct(sum(r.get("loss_opp_up", 1) < 0.5 for r in L), len(L)))
    print("   défaites: instant médian", med([r["elapsed"] for r in L]), "s ; notre chute médiane", med([r["fall_me"] for r in L]),
          "s ; temps au bord (<10 cm) médian", med([r["edge_s_me"] for r in L]), "s")
    # draws
    dc = Counter(r.get("draw_class") for r in Dr)
    out["draw_classes"] = dict(dc)
    print("NULS, type:", {k: pct(v, len(Dr)) for k, v in dc.items()})
    for cls in dc:
        sub = [r for r in Dr if r.get("draw_class") == cls]
        print(f"   [{cls}] adversaires: {dict(Counter(r['opp'] for r in sub))}; contact médian {med([r['contact_s'] for r in sub])} s;"
              f" marge adverse mini médiane {med([r['min_margin_opp'] for r in sub])} m; nous au sol {pct(sum(r['draw_me_down'] for r in sub), len(sub))}")
    # wins
    if W:
        print("VICTOIRES: adversaire au sol à la sortie", pct(sum(r.get("win_opp_down_at_exit", False) for r in W), len(W)),
              "; instant médian", med([r["elapsed"] for r in W]), "s; premier contact médian", med([r["first_contact"] for r in W]), "s")
    # falls
    def first_faller(r):
        fm, fo = r["fall_me"], r["fall_opp"]
        if fm is None and fo is None:
            return "personne"
        if fo is None or (fm is not None and fm < fo):
            return "nous d'abord"
        return "adversaire d'abord"
    for lab, grp in (("V", W), ("N", Dr), ("D", L)):
        print(f"qui tombe en premier [{lab}]:", dict(Counter(first_faller(r) for r in grp)))
    # prone controller modes
    if any(r["modes"] for r in rs):
        def share(grp):
            tot = Counter()
            for r in grp:
                tot.update(r["modes"])
            s = sum(tot.values())
            return {k: f"{100 * v / s:.0f} %" for k, v in tot.most_common()} if s else {}
        out["modes"] = {lab: share(grp) for lab, grp in (("V", W), ("N", Dr), ("D", L))}
        print("PILOTAGE (part du temps):", out["modes"])
        # in-contact modes
        print("   temps au contact médian [V/N/D]:", med([r["contact_s"] for r in W]), med([r["contact_s"] for r in Dr]),
              med([r["contact_s"] for r in L]))
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in D.glob("*.jsonl"))
    res = {n: analyse(n) for n in names}
    (D / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
