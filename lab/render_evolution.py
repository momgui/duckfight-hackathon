"""Render 3D clips (MuJoCo offscreen) of the best crawl of several generations of the speed search.

  python render_evolution.py            -> runs/media/gen<N>.npy (uint8 frames) + runs/media/meta.json
Each clip replays the forward drill situation (real 30 s clock, ring 0.5 m, kit hold opponent,
referee off): g12c15 for the first second, then that generation's best crawl. The camera follows
our duck. Frames are composed into a GIF by make_gifs.py (needs Pillow).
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

OUT = LAB / "runs/media"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 360, 270
T_END, FPS = 6.0, 15


def trajectory(gait, seed=21000):
    """First pass: where does our duck go (to frame a fixed camera)."""
    from duckfight.match import round_seed
    from duckfight.referee import Verdict
    rules = F.make_rules(0.5, 30.0)
    arena = F.arena_for(rules)
    g = F.FastDuel(arena, [F.FastOnnx(FD.build_switch_path(gait)), F.Entrant("hold", None, "idle").load()],
                   ["chase", "idle"], rules, round_seed(seed, 0))
    g.referee.check = lambda xy, el: (Verdict(None, "timeout") if el >= T_END - 1e-9 else None)
    el, v, pts = 0.0, None, []
    while v is None:
        v, el, _ = g.step(el)
        pts.append(g.location(0)[:2])
    return np.array(pts)


def render_clip(gait, seed=21000, fixed=None):
    from duckfight.match import round_seed
    from duckfight.referee import Verdict
    path = FD.build_switch_path(gait)
    rules = F.make_rules(0.5, 30.0)
    arena = F.arena_for(rules)
    g = F.FastDuel(arena, [F.FastOnnx(path), F.Entrant("hold", None, "idle").load()], ["chase", "idle"], rules,
                   round_seed(seed, 0))
    g.referee.check = lambda xy, el: (Verdict(None, "timeout") if el >= T_END - 1e-9 else None)
    renderer = mujoco.Renderer(arena.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 1.1, -38.0, 135.0
    tr = arena.robots[0].trunk
    frames, el, v, k = [], 0.0, None, 0
    every = round(50 / FPS)
    look = None
    start_xy = None
    while v is None:
        v, el, _ = g.step(el)
        x, y, _ = g.location(0)
        if start_xy is None:
            start_xy = (x, y)
        target = np.array([x, y, 0.06])
        look = target if look is None else 0.85 * look + 0.15 * target  # smooth follow
        if fixed is not None:
            look = fixed["lookat"]
            cam.distance, cam.elevation, cam.azimuth = fixed["distance"], -62.0, fixed["azimuth"]
        if k % every == 0:
            cam.lookat[:] = look
            renderer.update_scene(g.data, cam)
            frames.append(renderer.render().copy())
        k += 1
    dist = math.hypot(x - start_xy[0], y - start_xy[1])
    return np.stack(frames), dist


def main():
    log = [json.loads(x) for x in open(LAB / "runs/forward_drill/log_real.jsonl")]
    picks = ["base", 0, 15, len(log) - 1]
    base_gait = json.loads((LAB / "runs/crawl/crawl_g12c15.json").read_text())["gait"]  # crawl before speed optimisation
    base_score, base_res = FD.evaluate(base_gait)
    gaits = {gi: (base_gait if gi == "base" else log[gi]["gait"]) for gi in picks}
    meta = {"fps": FPS, "w": W, "h": H, "curve": [r["best_fit"] for r in log], "clips": [],
            "base": {"score": base_score, "speed_cm_s": round(float(np.mean([r["forward"] for r in base_res])) * 100, 1)}}
    trajs = [trajectory(gaits[gi]) for gi in picks]
    allp = np.concatenate(trajs)
    lo, hi = allp.min(0), allp.max(0)
    centre = (lo + hi) / 2
    span = float(np.max(hi - lo))
    d = trajs[-1][-1] - trajs[-1][0]
    fixed = {"lookat": np.array([centre[0], centre[1], 0.0]), "distance": 0.45 + 0.95 * span,
             "azimuth": float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0}  # travel goes left to right
    for gi in picks:
        frames, dist = render_clip(gaits[gi], fixed=fixed)
        np.save(OUT / f"gen{gi}.npy", frames)
        fw = (float(np.mean([r["forward"] for r in base_res])) if gi == "base"
              else float(np.mean([r["forward"] for r in log[gi]["best"]])))
        meta["clips"].append({"gen": gi, "speed_cm_s": round(fw * 100, 1), "file": f"gen{gi}.npy", "frames": len(frames),
                              "travel_m": round(dist, 2)})
        print(f"gen {gi}: {len(frames)} images, vitesse en ligne droite {fw*100:.1f} cm/s, déplacement total {dist:.2f} m", flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
