# One-off experiments

Scripts written during the event to compare candidates, debug or profile. They are kept for traceability; the reusable code is in `lab/`. **Run them from `lab/`** (they read `runs/...` with relative paths), e.g. `../duckfight-sumo/.venv/bin/python experiments/cmp_push.py`. Their first line puts `lab/` on the import path.

| Script | What it does |
|---|---|
| `quick_prone.py` | First prone fighters: grid over steering parameters around the learned crawl and spin gaits (mode `seek2`). |
| `cmp_prone.py` | Compare candidates of the first prone search (`runs/prone/`), including g6c9 (Round-1 fighter). |
| `quick_sym.py` | Turn g6c9 into the symmetric mode `seek3` and test steering variants. |
| `cmp_sym.py` | Compare candidates of the symmetric search (`runs/prone3/`), including g12c15. |
| `fixstart.py`, `fixprone.py`, `quickfix05.py` | Variants of g12c15 / hunter-stand with fixes at the start of the bout, near the edge and at 0.5 m. |
| `cmp_fastspin.py`, `cmp_spinuse.py` | Plug a faster spin gait into g12c15 / compare the spin-use search (`runs/prone4_spin/`). |
| `cmp_pivot.py` | Plug the pivot gait from `spin_drill.py` into g12c15. |
| `cmp_push.py`, `cmp_pushcombat.py` | Plug the push gait from the second PC (`runs/pc2_push/`, `runs/pc2_push_combat/`) into g12c15. |
| `cmp_pushonnx.py`, `confirm_push.py`, `official_push.py` | Re-evaluate the Round-2 winner `submissions/prone-pc2-push.onnx` (fast simulator, then official evaluator). |
| `confirm_fight.py` | Re-evaluate `submissions/prone-pousse-pc2-combat.onnx` (the other second-PC candidate). |
| `cmp_levers.py`, `cmp_new.py`, `assemble.py` | Post-tournament: assemble the clock-fixed modules and compare re-tuned versions (`runs/prone7_levers/`, `runs/prone8_new/`). |
| `ref_rookie.py` | Official-evaluator table of the kit's rookie-starter (writes `submissions/rookie-starter-reference.md`). |
| `probe_walker.py`, `probe2.py` | Measure how the kit's walking networks respond to constant commands (dead zone below ~0.25 m/s and ~1.1 rad/s). |
| `trace.py` | Print a bout step by step (edge margin, distance to the opponent). |
| `bench_speed.py`, `par_test.py`, `prof2.py`, `profile_bout.py` | Speed and profiling of the simulator (single bout, parallel workers, cProfile). |
