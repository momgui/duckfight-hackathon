# Index of runs

Parameters and logs of every search, in chronological order. `log.jsonl` = one line per generation, `best.json` = best candidate, `state.json` = resumable search state. `provenance.py` links each exported fighter to the file below that holds its parameters.

| Folder / file | Produced by | Content |
|---|---|---|
| `search1/`, `v1_*.json` | `search.py` | Standing fighters (CEM + league) → hunter-g19c0. |
| `search2/`, `search3/` | `search2.py` | Standing fighters, second search (noisy CEM, elite archive). |
| `finalists/` | by hand | **Parameters of every fighter we kept**: `prone_g6c9.json` (Round 1), `sym_seed.json`, `sym_g12c15.json`, `v4_stand.json` (hunter-stand), starting points for later searches. |
| `crawl/` | `crawl.py gait ...` | Crawl and spin gaits learned alone in a big ring. |
| `prone/` | `prone_search.py` | First prone fighter search (mode `seek2`); generation 6, candidate 9 = **prone-g6c9**. |
| `prone2/` | `prone_search.py` | Second run of the `seek2` prone search. |
| `prone3/` | `prone_search.py --sym` | Symmetric fighter (mode `seek3`); generation 12, candidate 15 = **g12c15**. |
| `prone4_spin/`, `prone6_pivot/`, `prone7_levers/`, `prone8_new/` | `prone_search.py --spinuse / --pivot / --levers ...` | Later variants (spin use, pivot, extra steering levers, post-tournament assembly). |
| `pc2_push/` | `push_drill.py` (second PC) | Push gait on an inert robot: 46 cm. |
| `pc2_push_combat/` | `push_drill.py --combat --d-push 0.40` (second PC) | Push gait inside the fight sequence: 0.513. **Source of the Round-2 winner.** |
| `pc2_fight/` | `prone_search.py --sym --pushuse` (second PC) | Whole prone fighter optimized on bouts → `prone-pousse-pc2-combat.onnx`. |
| `forward_drill/`, `spin_drill/`, `push_clock/` | `forward_drill.py`, `spin_drill.py`, `push_drill.py` | Post-tournament modules re-learned with the 30 s clock. |
| `diag/` | `diag.py`, `analyze_diag.py` | Telemetry of 512 bouts and the breakdown of losses and draws. |
| `pose1s/`, `exp_down.json`, `ground_probe.json` | `pose1s.py`, `exp_down.py`, `ground.py` | State after 1 s of a real bout; behaviour when a robot is down; first ground tests. |
| `viz/` | `viz_cem.py` | Data and page of the CEM evolution viewer (`cem-evolution.html`). |
| `final/`, `final.out` | `final_eval.py` | Large re-evaluation and round-robin of finalists. |
| `*.log`, `*.out`, `*_cands.json` | various | Console output of the runs above; candidate lists used by `experiments/`. |
