"""Render highlight bouts of the winner in 3D (MuJoCo offscreen), exactly as recorded by diag.py.

  python render_highlights.py   -> runs/media/hl_<name>.npy + runs/media/highlights.json
The bout is replayed with the same seed and sides; the referee verdict is held for 0.8 s after the
ring-out so the clip shows the opponent landing outside. make_highlights.py composes the GIFs.
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))
import diag as D  # noqa: E402
import fastsim as F  # noqa: E402

OUT = LAB / "runs/media"
OUT.mkdir(parents=True, exist_ok=True)
W, H, FPS = 480, 360, 20
WINNER = str(LAB / "submissions/prone-pc2-push.onnx")
HIGHLIGHTS = [
    {"name": "trap_pilot", "opp": "pilot", "seed": 15001, "t0": 0.0,
     "title": "The trap", "sub": "pilot charges, trips over our lying duck and falls out (3.9 s)"},
    {"name": "push_lying", "opp": "vel_pressure~inert", "seed": 15002, "t0": 4.0,
     "title": "Pushing a fallen robot out", "sub": "velstand falls at 2.8 s and lies still: our duck shoves it over the line"},
    {"name": "rookie", "opp": "rookie", "seed": 15003, "t0": 0.0,
     "title": "Against the kit's starter", "sub": "the rookie trips over us and goes out (5.2 s)"},
    {"name": "vs_hunter_stand", "opp": "hunter-stand", "seed": 15000, "t0": 7.5,
     "title": "Against our own standing champion", "sub": "hunter-stand ends up on the floor, then out (12.7 s)"},
]


def draw_ring(scene, radius=0.5, n=96, width=0.006, rgba=(0.95, 0.76, 0.19, 1.0)):
    """Add the yellow boundary line (the MuJoCo model only has a floor; the app draws the ring itself)."""
    rgba = np.array(rgba, dtype=np.float32)
    for i in range(n):
        if scene.ngeom >= scene.maxgeom:
            return
        a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
        p0 = np.array([radius * np.cos(a0), radius * np.sin(a0), 0.002])
        p1 = np.array([radius * np.cos(a1), radius * np.sin(a1), 0.002])
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, p0, p1)
        scene.ngeom += 1


def render(h):
    from duckfight.match import round_seed
    rules = F.make_rules(0.5, 30.0)
    arena = F.arena_for(rules)
    oe = D.opp_entrant(h["opp"])
    g = F.FastDuel(arena, [F.FastOnnx(WINNER), oe.load()], ["chase", oe.strategy], rules, round_seed(h["seed"], 0))
    check = g.referee.check
    state = {"verdict": None, "t": None}

    def held(xy, el):
        v = check(xy, el)
        if v is not None and state["verdict"] is None:
            state["verdict"], state["t"] = v, el
        if state["verdict"] is not None:
            return state["verdict"] if el >= state["t"] + 0.8 else None
        return None

    g.referee.check = held
    renderer = mujoco.Renderer(arena.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.0]
    cam.distance, cam.elevation, cam.azimuth = 1.35, -62.0, 90.0
    frames, times, el, v, k = [], [], 0.0, None, 0
    every = round(50 / FPS)
    while v is None:
        v, el, _ = g.step(el)
        if el >= h["t0"] and k % every == 0:
            renderer.update_scene(g.data, cam)
            draw_ring(renderer.scene)
            frames.append(renderer.render().copy())
            times.append(round(el, 2))
        k += 1
    return np.stack(frames), times, state


def main():
    meta = {"fps": FPS, "w": W, "h": H, "clips": []}
    for h in HIGHLIGHTS:
        frames, times, st = render(h)
        np.save(OUT / f"hl_{h['name']}.npy", frames)
        v = st["verdict"]
        meta["clips"].append(dict(h, file=f"hl_{h['name']}.npy", times=times, exit=st["t"],
                                  winner=None if v is None else v.winner, reason=None if v is None else v.reason))
        print(f"{h['name']}: {len(frames)} images, sortie à {st['t']} s, vainqueur côté {None if v is None else v.winner} ({None if v is None else v.reason})", flush=True)
    (OUT / "highlights.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
