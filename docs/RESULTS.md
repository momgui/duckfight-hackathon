# Results

All bouts at the tournament settings: ring radius 0.5 m (unless stated), 30 s, both starting sides. "Official evaluator" = the kit's unmodified `duckfight.evaluation.evaluate` (`uv run duckfight evaluate`). Score = (wins + 0.5 × draws) / bouts.

## 1. Official evaluator, 7 opponents (seeds 601–605, 70 bouts)

| Fighter | Type | Wins | Draws | Losses | Head-to-head vs hunter-stand |
|---|---|---|---|---|---|
| **prone-pc2-push** (winner) | prone | **34** | 25 | 11 | **5 W / 4 D / 1 L** |
| prone-sym-g12c15 | prone | 33 | 28 | 9 | 2 W / 8 D / 0 L |
| hunter-stand | standing | 49 | 18 | 3 | — |
| rookie-starter (kit) | standing | 3 | 121 | 16 | (140 bouts, radii 0.5 and 1 m) |

In the fast simulator, on 160 identical bouts at 0.5 m against 16 opponents (including robots that go inert once down), the winner scores 0.728 (90 W / 53 D / 17 L) vs 0.691 for prone-sym-g12c15.

## 2. Head-to-head duels used to pick the Round-2 fighter (official evaluator, unseen seeds)

Fighter A vs fighter B, A's wins – B's wins (draws).

| Seeds | Duel | Result |
|---|---|---|
| 401–404 (8 bouts) | prone-g6c9 vs guido-v1 | 6–0 (2) |
| | prone-g6c9 vs guido-v3 | 6–1 (1) |
| | hunter-stand vs guido-v1 | 7–0 (1) |
| | hunter-stand vs guido-v3 | 0–0 (8) |
| | hunter-stand vs prone-g6c9 | 1–2 (5) |
| | guido-v1 vs guido-v3 | 1–2 (5) |
| | **prone-pc2-push vs prone-g6c9** | 2–2 (4) |
| | **prone-pc2-push vs hunter-stand** | 4–1 (3) |
| 405–412 (16 bouts) | **prone-pc2-push vs prone-g6c9** | **6–2 (8)** |
| | **prone-pc2-push vs hunter-stand** | **8–1 (7)** |
| | prone-g6c9 vs hunter-stand | 4–3 (9) |
| 413–420 (16 bouts) | prone-pc2-push vs prone-pousse-pc2-combat | 2–6 (8) |
| | prone-pc2-push vs velstand (counter) | 8–4 (4) |
| | prone-pc2-push vs rookie-starter | 10–3 (3) |
| 431–438 (16 bouts) | **prone-pc2-push vs GD14** | **6–2 (8)** |
| | prone-pousse-pc2-combat vs GD14 | 3–5 (8) |
| | prone-pousse-pc2-combat vs prone-spin-rapide-brut | 4–3 (9) |
| | prone-pousse-pc2-combat vs prone-g6c9 | 3–0 (13) |

Totals for the winner: vs prone-g6c9 **8–4 (12)** and vs hunter-stand **12–2 (10)** over 24 bouts; no policy fault, no void.

`guido-v1` is the conservative standing fallback described in [LINEAGE.md](LINEAGE.md) and `guido-v3` another fallback variant built that morning; GD14 is a hybrid built during the event (`prone-spin-rapide-brut` with an edge guard that hands control to `prone-g6c9` when our margin to the edge drops below 0.14 m). These three files are not in the repository.

**Reading.** The matchups are circular: prone-pousse-pc2-combat > prone-pc2-push > GD14 > prone-pousse-pc2-combat. No fighter beats all others, so we submitted the one that won the most matchups against the widest range of opponents (prone and standing). With 16–24 bouts per duel, a single 6–2 is suggestive, not proof; the decision rests on the accumulation.

## 3. Kit test of the prone variants (seeds 301–312, 3 opponents, 72 bouts)

Measured in a parallel session during the event, against velstand (counter), alpha_walking (pressure) and rookie-starter.

| Fighter | W / L / D | Score |
|---|---|---|
| hunter-stand | 45 / 4 / 23 | 0.785 |
| prone-g6c9 | 39 / 2 / 31 | 0.757 |
| GD14 | 47 / 4 / 21 | 0.799 |
| prone-spin-rapide-brut | 43 / 18 / 11 | 0.674 (its losses are self ring-outs) |

## 4. After the tournament

See [README.fr.md](../README.fr.md#après-le-tournoi--modules-corrigés): clock-corrected crawl (50 cm/s), pivot (0.92 turn/s) and push (48.6 cm) modules; once re-tuned at 0.5 m the new assembly reaches 0.677, still below the tournament winner (0.766 on the same bouts).
