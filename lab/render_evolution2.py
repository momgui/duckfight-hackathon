"""3D clips (MuJoCo offscreen) comparing base vs final modules: crawl speed (left) and spin speed (right).

  python render_evolution2.py   -> runs/media/evo2_*.npy + runs/media/evo2.json
Crawl: forward-drill situation (real 30 s clock, ring 0.5 m, kit hold, referee off): g12c15 for 1 s,
then the crawl alone. Spin: spin-drill situation (real clock): crawl 0-3 s into the fight pose,
the spin gait 3-7 s, crawl again. Compose with make_gifs2.py.
"""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import fastsim as F  # noqa: E402
import forward_drill as FD  # noqa: E402
import spin_drill as SD  # noqa: E402

OUT = LAB / "runs/media"
OUT.mkdir(parents=True, exist_ok=True)
W, H, FPS = 360, 270, 15
EVERY = round(50 / FPS)


def heading(R):
    ax = R[:, 2] if abs(R[2, 2]) < abs(R[2, 1]) else R[:, 1]
    return math.atan2(ax[1], ax[0])


def crawl_game(gait, seed=21000, t_end=6.0):
    from duckfight.match import round_seed
    from duckfight.referee import Verdict
    rules = F.make_rules(0.5, 30.0)
    arena = F.arena_for(rules)
    g = F.FastDuel(arena, [F.FastOnnx(FD.build_switch_path(gait)), F.Entrant("hold", None, "idle").load()],
                   ["chase", "idle"], rules, round_seed(seed, 0))
    g.referee.check = lambda xy, el: (Verdict(None, "timeout") if el >= t_end - 1e-9 else None)
    return arena, g


def spin_game(gait, seed=7300, t_end=7.6):
    from duckfight.match import round_seed
    from duckfight.referee import Verdict
    rules = F.make_rules(3.0, 30.0)
    arena = F.arena_for(rules)
    g = F.FastDuel(arena, [SD.Seq(gait), F.Entrant("hold", None, "idle").load()], ["chase", "idle"], rules,
                   round_seed(seed, 0))
    g.referee.check = lambda xy, el: (Verdict(None, "timeout") if el >= t_end - 1e-9 else None)
    return arena, g


def run(make, gait, cam_cfg=None, t_from=0.0, spin_window=None):
    arena, g = make(gait)
    tr = arena.robots[0].trunk
    renderer = mujoco.Renderer(arena.model, H, W) if cam_cfg else None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if cam_cfg:
        cam.lookat[:] = cam_cfg["lookat"]
        cam.distance, cam.elevation, cam.azimuth = cam_cfg["distance"], cam_cfg["elevation"], cam_cfg["azimuth"]
    frames, turns, pts = [], [], []
    el, v, k, prev, tot = 0.0, None, 0, None, 0.0
    while v is None:
        v, el, _ = g.step(el)
        x, y, _ = g.location(0)
        pts.append((el, x, y))
        if spin_window and spin_window[0] <= el < spin_window[1]:
            h = heading(np.asarray(g.data.xmat[tr]).reshape(3, 3))
            if prev is not None:
                tot += (h - prev + math.pi) % (2 * math.pi) - math.pi
            prev = h
        if renderer and el >= t_from and k % EVERY == 0:
            renderer.update_scene(g.data, cam)
            frames.append(renderer.render().copy())
            turns.append(abs(tot) / (2 * math.pi))
        k += 1
    return frames, turns, pts


def main():
    base_crawl = json.loads((LAB / "runs/crawl/crawl_g12c15.json").read_text())["gait"]
    best_crawl = json.loads((LAB / "runs/forward_drill/best_real.json").read_text())["gait"]
    base_spin = json.loads((LAB / "runs/finalists/sym_g12c15.json").read_text())["spin"]
    best_spin = json.loads((LAB / "runs/spin_drill/best_clock.json").read_text())["gait"]
    meta = {"fps": FPS, "w": W, "h": H, "tiles": {}}

    # crawl: one fixed camera framing both trajectories
    trajs = [np.array([(x, y) for _, x, y in run(crawl_game, gt)[2]]) for gt in (base_crawl, best_crawl)]
    allp = np.concatenate(trajs)
    lo, hi = allp.min(0), allp.max(0)
    c = (lo + hi) / 2
    span = float(np.max(hi - lo))
    d = trajs[1][-1] - trajs[1][0]
    cam = {"lookat": np.array([c[0], c[1], 0.0]), "distance": 0.45 + 0.95 * span, "elevation": -62.0,
           "azimuth": float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0}
    for name, gt in (("crawl_base", base_crawl), ("crawl_best", best_crawl)):
        frames, _, pts = run(crawl_game, gt, cam)
        p0, p1 = np.array(pts[0][1:]), np.array(pts[-1][1:])
        np.save(OUT / f"evo2_{name}.npy", np.stack(frames))
        s, rs = FD.evaluate(gt)
        meta["tiles"][name] = {"frames": len(frames), "speed_cm_s": round(float(np.mean([r["forward"] for r in rs])) * 100, 1),
                               "travel_m": round(float(np.linalg.norm(p1 - p0)), 2)}
        print(name, meta["tiles"][name], flush=True)

    # spin: camera centred on where the pivot starts (t = 3 s), close-up
    for name, gt in (("spin_base", base_spin), ("spin_best", best_spin)):
        _, _, pts = run(spin_game, gt)
        at3 = min(pts, key=lambda p: abs(p[0] - 3.0))
        cam = {"lookat": np.array([at3[1], at3[2], 0.03]), "distance": 0.62, "elevation": -72.0, "azimuth": 90.0}
        frames, turns, _ = run(spin_game, gt, cam, t_from=1.6, spin_window=(3.0, 7.0))
        np.save(OUT / f"evo2_{name}.npy", np.stack(frames))
        rs = [SD.trial(gt, sd) for sd in SD.SEEDS]
        meta["tiles"][name] = {"frames": len(frames), "turns": [round(t, 3) for t in turns], "t0": 1.6,
                               "rate": round(float(np.mean([abs(r["rate"]) for r in rs])), 2)}
        print(name, {k: v for k, v in meta["tiles"][name].items() if k != "turns"}, "final turns", round(turns[-1], 2), flush=True)
    (OUT / "evo2.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
