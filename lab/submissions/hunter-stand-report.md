# hunter-stand

- SHA-256: `f707ce6e749f48d93ded52b68736a128931644769a4ee44428b1d97368ed15ea`
- Taille : 800746 octets
- validate : True, inference 0.262 ms
- Paramètres : `{"a_turn": 0.46917, "boost": 0.13944, "boost_margin": 0.04761, "close_speed": 0.6048, "contact_dist": 0.05, "danger_rel": -0.08006, "down_push": -0.01276, "down_speed": 0.0, "down_standoff": 0.0, "down_up": 0.6096, "esc_flank": -0.97496, "fall_up": 0.6096, "family": "hunter3", "floor": 0.35357, "g_yaw": 3.2847, "k_lead": 0.02674, "k_push": -0.01276, "k_side": -0.00974, "lat": 0.3921, "late": 0.23604, "m_danger": 0.06351, "speed": 0.6048, "vx_turn": 0.06154, "walker": "alpha_walking", "yaw_max": 1.31087, "yaw_turn": 1.58352}`
- Évaluateur officiel `duckfight.evaluation.evaluate`, 30 s, graines [601, 602, 603, 604, 605], deux côtés

| Rayon | Adversaire | V | N | D | Annulés | Sorties de ring |
|---|---|---|---|---|---|---|
| 0.5 | velstand/pressure | 8 | 1 | 1 | 0 | 9 |
| 0.5 | velstand/counter | 10 | 0 | 0 | 0 | 10 |
| 0.5 | alpha/pressure | 7 | 3 | 0 | 0 | 7 |
| 0.5 | alpha/chase | 10 | 0 | 0 | 0 | 10 |
| 0.5 | hold | 0 | 10 | 0 | 0 | 0 |
| 0.5 | rookie-starter | 6 | 3 | 1 | 0 | 7 |
| 0.5 | rookie_aggr | 8 | 1 | 1 | 0 | 9 |
| 0.5 | BASELINE hunter-g19c0 | 1 | 8 | 1 | 0 | 2 |
| 1.0 | velstand/pressure | 0 | 9 | 1 | 0 | 1 |
| 1.0 | velstand/counter | 9 | 1 | 0 | 0 | 9 |
| 1.0 | alpha/pressure | 0 | 10 | 0 | 0 | 0 |
| 1.0 | alpha/chase | 9 | 1 | 0 | 0 | 9 |
| 1.0 | hold | 0 | 10 | 0 | 0 | 0 |
| 1.0 | rookie-starter | 1 | 9 | 0 | 0 | 1 |
| 1.0 | rookie_aggr | 0 | 10 | 0 | 0 | 0 |
| 1.0 | BASELINE hunter-g19c0 | 0 | 10 | 0 | 0 | 0 |
| | **Total (7 adversaires, hors baseline)** | **68** | **68** | **4** | | |
