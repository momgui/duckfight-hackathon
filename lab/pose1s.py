"""Capture and analyse the state of a prone fighter after 1 s of a real fight (radius 0.5 m).

  python pose1s.py capture   -> runs/pose1s/snapshots.json (one snapshot per seed/opponent)
The snapshot can be injected into a solo trial (crawl.py solo(..., snap=...)) so a gait can be
optimised from the exact fight pose.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import crawl as C  # noqa: E402
import fastsim as F  # noqa: E402

OUT = LAB / "runs/pose1s"
OUT.mkdir(parents=True, exist_ok=True)


def free_dof(model, robot):
    j = model.joint(robot.prefix + "trunk_base_freejoint").id
    return int(model.jnt_dofadr[j])


def capture(p, opp_name, seed, sides=(0, 1), t_snap=1.0, radius=0.5):
    sys.argv = [sys.argv[0], "--sym"]
    import prone_search as P
    from ground import opp_ent
    from duckfight.match import round_seed
    rules = F.make_rules(radius, 30.0)
    arena = F.arena_for(rules)
    op_e = P.opp_ent(opp_name) if opp_name.endswith("~inert") else opp_ent(opp_name)
    me = F.FastOnnx(C.build(p))
    pols = [me, op_e.load()] if sides == (0, 1) else [op_e.load(), me]
    strat = ["chase", op_e.strategy] if sides == (0, 1) else [op_e.strategy, "chase"]
    g = F.FastDuel(arena, pols, strat, rules, round_seed(seed, 0))
    a = 0 if sides == (0, 1) else 1
    r = arena.robots[a]
    el = 0.0
    while el < t_snap - 1e-9:
        v, el, _ = g.step(el)
        if v is not None:
            return None
    fq = int(r.free)
    fd = free_dof(g.model, r)
    R = np.asarray(g.data.xmat[r.trunk]).reshape(3, 3)
    x, y, yaw = g.location(a)
    snap = {
        "opp": opp_name, "seed": seed, "side": a, "t": round(el, 3),
        "free_qpos": g.data.qpos[fq:fq + 7].tolist(),
        "joint_qpos": g.data.qpos[r.qpos].tolist(),
        "free_qvel": g.data.qvel[fd:fd + 6].tolist(),
        "joint_qvel": g.data.qvel[r.dof].tolist(),
        "prev_vel": np.asarray(g.prev_vel[a]).tolist(),
        "last_actions": np.asarray(g.last_actions[a]).tolist(),
        # analysis
        "margin": round(radius - math.hypot(x, y), 4),
        "trunk_z": round(float(g.data.qpos[fq + 2]), 4),
        "gravity_body": (-R[2]).round(3).tolist(),      # projected gravity, = obs[3:6]
        "up": round(float(R[2, 2]), 3),
        "flank": "gauche (gy>0)" if -R[2, 1] > 0 else "droit (gy<0)",
        "speed": round(float(np.linalg.norm(g.data.qvel[fd:fd + 2])), 3),
        "joints_minus_home": (g.data.qpos[r.qpos] - me.home).round(3).tolist(),
    }
    return snap


def main():
    p = json.loads((LAB / "runs/finalists/sym_g12c15.json").read_text())
    snaps = []
    for opp in ("hold", "rookie", "vel_pressure", "alpha_chase"):
        for seed in (12000, 12001, 12002):
            for sides in ((0, 1), (1, 0)):
                s = capture(p, opp, seed, sides)
                if s:
                    snaps.append(s)
    (OUT / "snapshots.json").write_text(json.dumps(snaps, indent=1))
    m = np.array([s["margin"] for s in snaps])
    z = np.array([s["trunk_z"] for s in snaps])
    gb = np.array([s["gravity_body"] for s in snaps])
    jn = np.array([s["joints_minus_home"] for s in snaps])
    print(f"{len(snaps)} instantanés à t=1 s (g12c15, rayon 0,5 m)")
    print(f"marge au bord: médiane {np.median(m)*100:.1f} cm (min {m.min()*100:.1f}, max {m.max()*100:.1f})")
    print(f"hauteur du tronc: médiane {np.median(z)*100:.1f} cm ; vitesse médiane {np.median([s['speed'] for s in snaps])*100:.1f} cm/s")
    print(f"gravité vue par le robot (x, y, z): médiane {np.median(gb, axis=0).round(2)} ; écart-type {gb.std(axis=0).round(3)}")
    from collections import Counter
    print("flanc:", dict(Counter(s["flank"] for s in snaps)))
    names = C.JOINTS if hasattr(C, "JOINTS") else [str(i) for i in range(14)]
    print("angles des articulations par rapport au repos (médiane, rad):")
    print("   ", dict(zip(["hanche G lacet", "hanche G roulis", "hanche G tangage", "genou G", "cheville G", "cou", "tête tangage",
                           "tête lacet", "tête roulis", "hanche D lacet", "hanche D roulis", "hanche D tangage", "genou D",
                           "cheville D"], np.median(jn, axis=0).round(2).tolist())))
    print(f"dispersion des angles entre instantanés (écart-type moyen): {jn.std(axis=0).mean():.3f} rad")


if __name__ == "__main__":
    main()
