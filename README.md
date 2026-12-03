# DuckFight Hackathon: the robot that fights lying down

**Team Guido ([Guillaume Mombellet](https://github.com/momgui) & [Eduardo Cobos Fernandez](https://github.com/educob23)): 1st place out of 6 teams** at the DuckFightClub tournament of the Physical AI Builders Day (AI Tinkerers Paris × apidays, PAIR(ED) Summit, 1 December 2026).

*Version française : [README.fr.md](README.fr.md)*

Two simulated bipedal ducks (MuJoCo) fight in a circular ring of radius 0.5 m. A bout lasts 30 s; you win by pushing the opponent out, and time-out is a draw. Each team submits one ONNX policy: 72 observations in, 14 joint targets out (`sumo_v1` contract).

Our winning fighter, [`lab/submissions/prone-pc2-push.onnx`](lab/submissions/prone-pc2-push.onnx), does not walk: **it throws itself to the ground at the start and fights lying down**. It crawls, pivots and pushes with joint rhythms learned by evolutionary search (cross-entropy method, CEM).

![Highlights: our prone duck in the official DuckFightClub viewer](docs/media/app_highlights.gif)

*Three real bouts of the winner (`prone-pc2-push`) against `pilot` at the tournament setting (0.5 m ring, 30 s), recorded from the official DuckFightClub viewer: ring-outs at 3.4 s, 4.5 s and 9.7 s. Single clips: [1](docs/media/app_fight1.gif), [2](docs/media/app_fight3.gif), [3](docs/media/app_fight2.gif). Analysis renders from MuJoCo (trap, push-out of a fallen robot, vs rookie, vs hunter-stand): [compilation](docs/media/highlights.gif).*

## Tournament

| Round | Fighter | Result |
|---|---|---|
| Round 1 (12:00) | [`prone-g6c9`](lab/submissions/prone-g6c9.onnx): first prone fighter | **1st of 4** |
| Round 2 (17:00) | [`prone-pc2-push`](lab/submissions/prone-pc2-push.onnx): same fighter + symmetric gaits + a dedicated push gait | **won against 2 teams** |

How we went from one to the other: [docs/LINEAGE.md](docs/LINEAGE.md). Every result: [docs/RESULTS.md](docs/RESULTS.md).
Winners announced by the organizer: [LinkedIn post](https://www.linkedin.com/posts/nicolasgrenie_have-you-ever-seen-a-robot-duck-try-grappling-ugcPost-7533831363460771841-fHio/).

## Team

Built together, during the whole day, by **Guillaume Mombellet** ([@momgui](https://github.com/momgui)) and **Eduardo Cobos Fernandez** ([@educob23](https://github.com/educob23)).

## How the winner works

1. **Fall on purpose.** At the start, the duck drops to the ground: a low centre of mass, and standing opponents that charge tend to trip over it.
2. **Rhythmic gaits.** Each joint follows `bias + amplitude × sin(2π f t + phase)`. Three gaits are learned separately: **crawl**, **pivot in place**, **push**.
3. **Symmetry for free.** Swapping left and right and flipping joint signs gives the mirror gait, which turns or drifts exactly the other way. We learn one side and get the other.
4. **Steering from gravity.** Lying down, the robot's usual forward axis means nothing; the crawl direction is recomputed from gravity as seen by the robot (observations 3 to 5).
5. **Switch gaits on the situation.** Angle to the target, margin to the edge and distance to the opponent decide between crawl, pivot and push (push below 0.40 m for the winner).

## Evolution in motion

Two modules of the prone duck, optimised by evolutionary search (cross-entropy method) in real fight conditions (real 30 s clock), each shown before and after optimisation:

- **left, crawl speed** (`lab/forward_drill.py`): each trial replays the true first second of a bout, then the crawl runs on its own. The base bot is the crawl our prone fighter used before this optimisation.
- **right, spin speed** (`lab/spin_drill.py`): the duck first crawls into its fight pose, then pivots in place from 3 s to 7 s. The base pivot is the one our prone fighter used before.

![Base vs last generation: crawl speed (left) and spin speed (right)](docs/media/evolution.gif)

![Base vs last generation](docs/media/evolution_chart.png)

Crawl: 8 → 51 cm/s straight ahead (×7). Spin: 0.03 → 0.93 turn/s from the fight pose (×31), without rolling to the other flank. In the crawl drill the referee is off, so the duck keeps crawling past the ring; the other lying robot is the kit's `hold`. Regenerate: `lab/render_evolution2.py` (MuJoCo offscreen rendering, kit environment) then `python3 lab/make_gifs2.py` (Pillow).

## How we chose (and what we learned)

- **We never trusted training scores.** Candidates were compared with the kit's official evaluator, on seeds never used in training, from both starting sides. The final fighter beat our Round-1 fighter 8–4, our best standing fighter 12–2 and the kit baselines (10–3, 8–4).
- **Matchups are rock-paper-scissors.** A fighter optimized directly on fights beat ours 6–2, but lost to a spinning hybrid that ours beat 6–2. We picked the most robust fighter across opponents, not the winner of a single duel.
- **Lying down, you almost never lose**, and falling is double-edged: it causes our rare losses but also most of our wins (the opponent trips over us).
- **Mind the clock.** Prone fighters read time from observation 70 and assume 30 s; our drills used shorter bouts, so gaits ran 2.5 to 4 times too fast during training. Fixed after the tournament (see [README.fr.md](README.fr.md#après-le-tournoi--modules-corrigés)).

## Repository map

```
README.md / README.fr.md    this page (EN / FR)
docs/
  LINEAGE.md                from the Round-1 fighter to the Round-2 winner, step by step
  RESULTS.md                official-evaluator results and head-to-head duels
  journal/                  working notes written during the event (FR)
lab/
  README.md                 map of the lab: what each script does
  fastsim.py ...            core modules: simulator, fighters, searches, drills, evaluation
  experiments/              one-off comparison and debugging scripts
  submissions/              exported fighters (.onnx) + README: role and source of each file
  baselines/ opponents/     reference fighters and sparring partners
  runs/                     search logs and parameters + README index
```

`lab/provenance.py` reads the parameters stored inside any exported fighter and finds the run that produced it.

## Reproduce

```bash
git clone https://github.com/momgui/duckfight-hackathon.git
cd duckfight-hackathon
git clone --branch v0.2.0 --depth 1 https://github.com/picsoung/duckfight-sumo.git
cd duckfight-sumo && uv sync --locked && uv run duckfight fetch-baselines && cd ..
```

The lab expects the kit (version 0.2.0, the tournament version) in `duckfight-sumo/` at the root. From `lab/`:

```bash
../duckfight-sumo/.venv/bin/python fastsim.py        # the fast simulator matches the official judge
../duckfight-sumo/.venv/bin/python cmp05.py          # compare fighters at the tournament radius
../duckfight-sumo/.venv/bin/python provenance.py     # where each exported fighter comes from
cd ../duckfight-sumo && uv run duckfight validate ../lab/submissions/prone-pc2-push.onnx
```

Rebuilding the winner from its parameters is described in [docs/LINEAGE.md](docs/LINEAGE.md#rebuild-the-winner).

## Licence and credits

- Kit, simulator and walking networks: [picsoung/duckfight-sumo](https://github.com/picsoung/duckfight-sumo), Apache 2.0. Our standing ONNX files embed the kit's `alpha_walking` network (see [`NOTICE`](NOTICE)).
- Code in this repository: Apache 2.0.
- Developed with Claude Code.
