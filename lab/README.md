# DuckFight lab

## Map

Run everything from `lab/` with the kit's Python: `alias dpy=../duckfight-sumo/.venv/bin/python`.

| Group | Files | Purpose |
|---|---|---|
| Simulator | `fastsim.py`, `fastservo.py`, `test_fastservo.py` | Fast bout runner, bit-identical to the official judge on control bouts (`dpy fastsim.py` checks it). |
| Fighters → ONNX | `strategies.py` (standing), `crawl.py` (prone), `ground.py` (first ground tests) | Turn a parameter dict into a complete `sumo_v1` ONNX: what we test is what we submit. |
| Fight-level searches (CEM) | `search.py`, `search2.py` (standing), `prone_search.py` (prone) | Optimize a whole fighter on real bouts against a panel of opponents. Resumable (`state.json`). |
| Drills (one skill at a time) | `forward_drill.py`, `spin_drill.py`, `push_drill.py` | Learn a single gait: crawl straight, pivot in place, push a lying robot. |
| Evaluation & export | `try_fighter.py`, `cmp05.py`, `final_eval.py`, `finalize.py`, `fuzz.py`, `provenance.py` | Quick panel tests, comparison at 0.5 m, round-robin, export + **official** evaluator, robustness to extreme inputs, origin of an exported fighter. |
| Analysis | `diag.py`, `analyze_diag.py`, `pose1s.py`, `exp_down.py`, `viz_cem.py` | Why we lose or draw (telemetry), state after 1 s, behaviour when a robot is down, CEM evolution viewer. |
| `experiments/` | 28 one-off scripts | Comparisons and debugging done during the event; see [`experiments/README.md`](experiments/README.md). |
| `submissions/` | exported fighters | Role, source and fingerprint of each file: [`submissions/README.md`](submissions/README.md). |
| `runs/` | logs and parameters | Which run produced what: [`runs/README.md`](runs/README.md). |
| `baselines/`, `opponents/` | reference fighters | Team baseline (hunter-stand) and sparring partners that mimic other teams. |

The story of the winning fighter is in [`../docs/LINEAGE.md`](../docs/LINEAGE.md).

## Notes (français)

### Labo DuckFight : banc de test rapide et recherche de stratégie

Tout se lance depuis `lab/` avec le Python du kit :

```bash
cd lab
```

```bash
alias dpy=../duckfight-sumo/.venv/bin/python
```

### Les pièces

| Fichier | Rôle |
|---|---|
| `fastsim.py` | Simulateur rapide. Il réutilise tels quels la physique, les servos, le juge et les observations du kit, mais retire le thread créé à chaque inférence et met en cache des recherches par nom. `dpy fastsim.py` le compare à l'évaluateur officiel (contrôle au bit près). |
| `strategies.py` | Commandants paramétriques compilés en ONNX `sumo_v1` complet, réseau de marche inclus : ce qu'on teste est ce qu'on dépose. Famille `hunter1` (18 paramètres) et famille `hunter2` (24 paramètres, inspirée de la littérature). |
| `search.py` | Recherche v1 : méthode d'entropie croisée, 11 adversaires, ligue de champions. Sorties dans `runs/search1/`. |
| `search2.py` | Recherche v2, détaillée plus bas. Sorties dans `runs/search2/`. |
| `try_fighter.py` | Évaluation rapide d'un fighter (JSON de paramètres ou `.onnx`) contre les adversaires. |
| `finalize.py` | Exporte le fighter, le valide, puis l'évalue avec l'évaluateur **officiel** du kit et écrit le tableau pour la note. |
| `fuzz.py` | Envoie 20 000 observations extrêmes : aucune sortie ne doit être NaN ou infinie. |
| `opponents/` | Variantes du starter, comme celles qu'on peut attendre des autres équipes. |

La recherche v2 combine plusieurs techniques :
- les mêmes graines et adversaires pour tous les candidats d'une génération ;
- l'élimination des candidats par paliers ;
- une méthode d'entropie croisée « bruitée » ;
- une archive d'élites réévaluées, classées par borne basse de confiance ;
- un tirage qui privilégie les adversaires difficiles, comme AlphaStar ;
- une ligue de nos propres champions.

### Ce qu'on a appris sur le jeu

- **Zone morte du réseau de marche.** Le robot reste immobile si on lui demande d'avancer à moins d'environ 0,25 m/s, ou de tourner sur place à moins d'environ 1,1 rad/s. Il ne recule pas, et sa vitesse réelle plafonne vers 0,3–0,4 m/s.
- **Pourquoi le starter fait match nul.** Il se fige dès que sa cible passe derrière lui, car il envoie une rotation seule de ±0,8. La tactique « counter » de l'app reste aussi presque toujours sous le seuil : cet adversaire est quasi immobile.
- **Contact sans victoire.** Le contact arrive en moins de 1,5 s, mais sans poussée dirigée vers le bord, tout finit en nul.

### Commandes types

```bash
dpy try_fighter.py runs/search2/best.json --seeds 5 --radius 0.5 1.0
```

```bash
dpy try_fighter.py ../duckfight-sumo/examples/baselines/rookie-starter.onnx --seeds 5
```

```bash
dpy finalize.py runs/search2/best.json --name hunter2-v1 --seeds 601 602 603 604 605
```

```bash
dpy fuzz.py submissions/hunter2-v1.onnx
```

Relancer ou reprendre une recherche (elle repart de `state.json`) :

```bash
dpy search2.py --out runs/search2 --hours 2 --workers 10
```

Partir d'un fighter existant :

```bash
dpy search2.py --out runs/search2b --init runs/search2/best.json --hours 2
```

Pour revoir un combat à l'écran : `uv run duckfight serve` dans `duckfight-sumo/`, puis « Upload .onnx » avec le fichier de `submissions/`.

### Débit

Sur ce Mac (M4, 10 cœurs), le débit est d'environ 2,9 combats/s quand la machine est libre. Il baisse quand d'autres projets tournent en même temps.
