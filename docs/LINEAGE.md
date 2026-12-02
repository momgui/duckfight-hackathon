# From the Round-1 fighter to the Round-2 winner

All files are in `lab/`. `provenance.py` confirms every link below: the parameters embedded in each ONNX are identical to the JSON listed as its source.

## Timeline of the day (fighters uploaded to the tournament desk)

| Time | File | What it is |
|---|---|---|
| 10:29 | `guido-v1` (not in this repo) | Safety fallback: the kit's scripted commander + walking network, 5 tuned parameters (speed 0.5, turn gain 2.4, turn limit 0.85, edge margin 0.07, alignment floor 0). Chosen among 4 variants on 18 bouts against the kit opponents. |
| 11:02 | `hunter-stand.onnx` | Our best standing fighter (CEM-tuned commander in front of the walking network). |
| 11:28 | **`prone-g6c9.onnx`** | **First prone fighter, selected for Round 1 → 1st of 4.** |
| ~16:00 | **`prone-pc2-push.onnx`** | **Selected for Round 2 → won against 2 teams.** |

## The lineage of the winner

| Step | Source (in `lab/`) | How it was produced | What changed |
|---|---|---|---|
| 0. Round-1 fighter | `runs/finalists/prone_g6c9.json` → `submissions/prone-g6c9.onnx` (`e3e7cccf…`) | `prone_search.py`: CEM on real bouts against a panel (standing bots, kit `hold`, bots that go inert once down). Generation 6, candidate 9 (`runs/prone/`). | Mode `seek2`: one crawl gait, one spin gait used in one direction, steering (angle threshold `a_th` 0.64, push gain `k_push` 0.16, edge margin `m_edge` 0.29). |
| 1. Symmetry | `runs/finalists/sym_seed.json` → `runs/finalists/sym_g12c15.json` → `submissions/prone-sym-g12c15.onnx` (`c30318d5…`) | g6c9 converted to mode `seek3`, then `prone_search.py --sym` (`runs/prone3/`), generation 12, candidate 15. | Mirror gaits: the duck can crawl and pivot to both sides. New steering terms (`k_steer` 2.97, close-range distance `d_close` 0.15 and margin `m_close` 0.07); `a_th` 1.01, `m_edge` 0.25. |
| 2. Push drill | `runs/pc2_push/best.json` (→ `submissions/pousseur-exercice.onnx`) | `push_drill.py --init runs/finalists/sym_seed.json --seed 7 --pop 32` on a second machine, stopped at generation 165. | A dedicated **push gait**: shove a lying, inert robot (kit `hold`) as far as possible in 10 s. Fitness = mean − 0.3 × std over 3 seeds (rewards consistent pushes): from −1–13 cm to **46 cm**. |
| 3. Push in the fight sequence | `runs/pc2_push_combat/best.json` | `push_drill.py --combat --d-push 0.40 --init runs/pc2_push/best.json --base runs/finalists/sym_g12c15.json --seed 13 --pop 32 --hours 0.4` | The duck approaches with the g12c15 crawl and switches to the push gait **below 0.40 m**: fitness **0.513 (≈ 51 cm)**. A restart from this best did worse (0.40), so we kept it. |
| 4. Export | `submissions/prone-pc2-push.onnx` (`90584166…`) | `crawl.build(best["fighter"])` | The exact fighter of step 3. |
| 5. Selection | `docs/RESULTS.md` | Duels with the official evaluator on unseen seeds | Beat `prone-g6c9` 8–4, `hunter-stand` 12–2, a spinning hybrid 6–2, rookie 10–3, velstand 8–4. Lost 2–6 to `prone-pousse-pc2-combat` (below), but that fighter loses to the spinning hybrid: we kept the most robust. |

**Two facts worth knowing about the winner** (visible in its parameters):
- The push drill turns the edge logic off (`k_push = m_edge = m_close = 0` in `push_drill.combat_fighter`, to aim straight at the mass in a big ring), and the exported winner keeps those zeros: **it has no edge retreat**.
- The drill bouts lasted 10 s while fighters read the clock assuming 30 s (observation 70), so the push gait was learned at the wrong tempo. It won anyway; the clock was fixed after the tournament (`runs/push_clock/`).

## The other candidate of the afternoon

`submissions/prone-pousse-pc2-combat.onnx` (`f75d33a3…`) comes from `runs/pc2_fight/best.json`: `prone_search.py --sym --pushuse --init runs/finalists/pushuse_init.json --seed 11 --pop 24`, i.e. the **whole** prone fighter optimized on real bouts (not only the push gait). Its population score plateaued at 0.67 after ~20 generations. It beats the winner head-to-head (6–2) but loses to the spinning hybrid (3–5).

## Rebuild the winner

From `lab/`, with the kit installed:

```bash
../duckfight-sumo/.venv/bin/python -c "
import json, shutil, crawl as C
p = json.load(open('runs/pc2_push_combat/best.json'))['fighter']
shutil.copy(C.build(p), 'prone-pc2-push-rebuilt.onnx')"
../duckfight-sumo/.venv/bin/python provenance.py prone-pc2-push-rebuilt.onnx submissions/prone-pc2-push.onnx
```

Both files must report the same parameters and source; `cd ../duckfight-sumo && uv run duckfight validate ../lab/prone-pc2-push-rebuilt.onnx` must answer `"valid": true`.
