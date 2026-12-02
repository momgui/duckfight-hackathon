# Exported fighters

Every `.onnx` here is a complete `sumo_v1` policy (72 → 14), ready for `uv run duckfight validate` and the tournament desk. Sources were matched automatically with `../provenance.py` (the parameters stored in each ONNX are identical to the JSON listed). SHA-256 shortened to 12 characters; run `provenance.py` for the full hashes.

## Tournament fighters

| File | Role | Source (in `lab/`) | SHA-256 |
|---|---|---|---|
| **`prone-pc2-push.onnx`** | **Round 2 (17:00): winner** | `runs/pc2_push_combat/best.json` | `90584166e0a8` |
| **`prone-g6c9.onnx`** | **Round 1 (12:00): 1st of 4** | `runs/finalists/prone_g6c9.json` | `e3e7cccfd863` |
| `hunter-stand.onnx` | Best standing fighter (also the team baseline in `baselines/`) | `runs/finalists/v4_stand.json` | `f707ce6e749f` |

## Steps and candidates of the prone fighter

| File | Role | Source | SHA-256 |
|---|---|---|---|
| `prone-sym-g12c15.onnx` | Symmetric version of g6c9 (step 1 of the lineage) | `runs/finalists/sym_g12c15.json` | `c30318d55c30` |
| `pousseur-exercice.onnx` | Push gait from the push drill, alone (step 2) | `runs/pc2_push/best.json` | `eac9e950d0ca` |
| `prone-pousse-contact40.onnx` | g12c15 + drill push gait below 40 cm | `runs/pc2_push/fight_cands.json` | `f323c6b703ee` |
| `prone-pousse-combat40.onnx` | g12c15 + combat push gait below 40 cm | `runs/pc2_push_combat/fight_cands.json` | `59e62783ea24` |
| `prone-pousse-pc2-combat.onnx` | Whole prone fighter optimized on bouts (second PC); beats the winner 6–2 but loses to GD14 | `runs/pc2_fight/best.json` | `f75d33a390a8` |
| `prone-pivot-combat.onnx` | g12c15 + pivot gait | `runs/finalists/pivot_init.json` | `715d20c21137` |
| `prone-spin-optimise.onnx` | Spin-use search, final mean | `runs/prone4_spin/cands.json` | `ba9d4436b02c` |
| `prone-spin-rapide-flanc.onnx` | Fast spin with flank detection | `runs/prone3/fastspin_cands.json` | `da70e3068301` |
| `prone-spin-rapide-brut.onnx` | Fast spin, raw (very aggressive, often rings itself out) | not found in `runs/` | `9e6a8e520621` |
| `centre-simple.onnx` | Simple variant that heads for the centre | `runs/finalists/centre_simple.json` | `941fdfde9695` |

## Standing fighters

| File | Role | Source | SHA-256 |
|---|---|---|---|
| `hunter-g19c0.onnx` | First standing fighter (night before), previous baseline | `runs/search1/best.json` | `2cde95200adf` |

## Demo files (videos, not for fighting)

| File | What it shows | SHA-256 |
|---|---|---|
| `demo-rampe-jambes.onnx`, `demo-rampe-jambes-v2.onnx`, `demo-rampe-avant-v3.onnx` | Crawling toward the opponent's legs | `b958de751a7c`, `3966918a682b`, `4a74468a3d8c` |
| `pivot-demo-alterne.onnx`, `pivot-demo-rampe-pivote.onnx` | Scripted sequences: alternate pivots, crawl then pivot (mode `demo_seq`) | `ddc9a4e7324c`, `95a9e22ae8ab` |
| `spin-seul-rapide.onnx` | The fast spin gait alone (mode `open`) | `282e3f97f9e6` |

## Reports

`*-report.md`: official-evaluator tables written by `finalize.py` (hunter-g19c0, hunter-stand, prone-g6c9, prone-sym-g12c15). `rookie-starter-reference.md`: the kit's starter on the same bouts. `*.sha256`: full fingerprints of the tournament files.
