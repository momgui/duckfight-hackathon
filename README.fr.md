# DuckFight Hackathon : le robot qui se bat couché

**Équipe Guido ([Guillaume Mombellet](https://github.com/momgui) et [Eduardo Cobos Fernandez](https://github.com/educob23)) : 1ʳᵉ place sur 6 équipes** au DuckFightClub Physical AI Hackathon (AI Tinkerers Paris, 1ᵉʳ décembre 2026).

*English version: [README.md](README.md)*

| Round | Fighter | Résultat |
|---|---|---|
| Round 1 (12 h) | [`prone-g6c9`](lab/submissions/prone-g6c9.onnx), notre premier robot couché | **1ᵉʳ sur 4** |
| Round 2 (17 h) | [`prone-pc2-push`](lab/submissions/prone-pc2-push.onnx) : le même, avec des rythmes symétriques et un rythme de poussée dédié | **victoire contre 2 équipes** |

Annonce des gagnants par l'organisateur : [post LinkedIn](https://www.linkedin.com/posts/nicolasgrenie_have-you-ever-seen-a-robot-duck-try-grappling-ugcPost-7533831363460771841-fHio/).

Le passage de l'un à l'autre : [docs/LINEAGE.md](docs/LINEAGE.md). Tous les résultats : [docs/RESULTS.md](docs/RESULTS.md).

**Équipe.** Guillaume Mombellet ([@momgui](https://github.com/momgui)) et Eduardo Cobos Fernandez ([@educob23](https://github.com/educob23)), qui ont travaillé ensemble toute la journée.

Le tournoi oppose deux canards bipèdes simulés (MuJoCo) dans un ring circulaire de 0,5 m de rayon. Un combat dure 30 s, on gagne en faisant sortir l'adversaire, et la fin du temps donne un nul. Chaque équipe dépose une seule politique ONNX (72 observations en entrée, 14 consignes d'articulation en sortie, contrat `sumo_v1`).

Notre fighter gagnant, [`lab/submissions/prone-pc2-push.onnx`](lab/submissions/prone-pc2-push.onnx), ne marche pas : **il se jette au sol dès le départ et se bat couché**. Il rampe, pivote et pousse avec des rythmes d'articulations appris par recherche évolutionnaire.

![Moments forts : notre canard couché dans le visualiseur officiel DuckFightClub](docs/media/app_highlights.gif)

*Trois vrais combats du vainqueur (`prone-pc2-push`) contre `pilot`, dans les conditions du tournoi (ring de 0,5 m, 30 s), enregistrés depuis le visualiseur officiel DuckFightClub : sorties à 3,4 s, 4,5 s et 9,7 s. Rendus d'analyse MuJoCo (piège, poussée d'un robot tombé, contre le starter, contre hunter-stand) : [compilation](docs/media/highlights.gif).*

## Résultats

Juge officiel du kit (`duckfight.evaluation.evaluate`), rayon 0,5 m, graines 601 à 605, les deux côtés, 7 adversaires (70 combats) :

| Fighter | Type | Victoires | Nuls | Défaites | Face-à-face contre hunter-stand |
|---|---|---|---|---|---|
| **prone-pc2-push** (vainqueur) | couché | **34** | 25 | 11 | **5 V / 4 N / 1 D** |
| prone-sym-g12c15 | couché | 33 | 28 | 9 | 2 V / 8 N / 0 D |
| hunter-stand | debout | 49 | 18 | 3 | — |
| rookie-starter (fourni par le kit) | debout | 3 | 121 | 16 | (sur 140 combats, rayons 0,5 et 1 m) |

En simulation sur 160 combats identiques à 0,5 m, contre 16 adversaires (dont des robots qui deviennent inertes une fois tombés), le vainqueur fait 0,728 (90 V / 53 N / 17 D) contre 0,691 pour prone-sym-g12c15.

## Ce qu'on a construit

Tout est dans [`lab/`](lab/) ; le kit officiel n'est pas copié ici (voir « Reproduire »).

- **Un simulateur rapide, fidèle au juge** (`fastsim.py`) : mêmes physique, servos, juge et observations que le kit, bit pour bit sur les combats de contrôle, environ 3 fois plus rapide, en parallèle sur tous les cœurs.
- **Fighter debout** (`strategies.py`, `search.py`) : un commandant paramétrique compilé en ONNX devant le réseau de marche du kit, réglé par méthode d'entropie croisée (CEM) sur environ 25 000 combats. Il contourne la zone morte du réseau de marche (rien ne bouge sous 0,25 m/s ou 1,1 rad/s).
- **Fighter couché** (`crawl.py`, `prone_search.py`) : le robot tombe, puis chaque articulation suit une oscillation `biais + amplitude × sin(2π f t + phase)`. Trois rythmes sont appris séparément :
  - **ramper** (`crawl.py gait`, `forward_drill.py`) ;
  - **pivoter sur place** (`spin_drill.py`) ;
  - **pousser** une masse inerte (`push_drill.py`).

  Un pilotage choisit entre eux à partir des observations (angle vers la cible, marge au bord, contact).
- **La symétrie.** Échanger gauche et droite et inverser le signe des articulations donne le rythme miroir, qui tourne ou dévie exactement dans l'autre sens (+0,51 / −0,51 tour/s). On en apprend un côté, et l'autre est gratuit.
- **Un cap qui marche couché.** Une fois au sol, le cap habituel du robot (son axe avant) n'a plus de sens. La direction de rampement est recalculée à partir de la gravité vue par le robot (observations 3 à 5).
- **Une étude des défaites par télémétrie** (`diag.py`, `analyze_diag.py`, `runs/diag/`) : 512 combats instrumentés, causes classées et chiffrées, relecture indépendante par plusieurs agents.
- **Un visualiseur d'évolution CEM** (`viz_cem.py`, `runs/viz/cem-evolution.html`) : le meilleur candidat de chaque génération rejoue le même combat, vu de dessus.
- **Un second PC** pour paralléliser les entraînements (`README_PC2.md`).

## Ce qu'on a appris

1. **Couché, on ne perd presque jamais.** Un robot qui reste au sol fait trébucher les adversaires qui foncent, et la plupart des équipes ont des robots qui foncent. Sur 312 combats, un robot simplement couché n'a perdu aucune fois.
2. **La chute est à double tranchant.** Notre robot couché tombe en arrière, à 5 cm du bord, dans 100 % des combats. C'est la cause de toutes ses défaites, mais aussi de la majorité de ses victoires : l'adversaire debout trébuche sur lui et sort.
3. **Un module doit être appris dans la situation où il servira.** Un rythme appris en partant d'un robot debout qui tombe ne marche plus quand il démarre depuis la position couchée du combat.
4. **Attention à l'horloge.** Les fighters couchés lisent le temps dans l'observation 70 (`1 − temps écoulé / durée du combat`) et supposent 30 s. Nos exercices d'entraînement utilisaient des durées plus courtes, donc les rythmes battaient 2,5 à 4 fois trop vite pendant l'apprentissage. C'est ce qui empêchait la plupart des modules de marcher une fois branchés en combat. Corrigé en fin de journée, en gardant toujours une durée de 30 s : rampement droit à 50 cm/s, pivot à 0,92 tour/s, poussée à 48 cm.
5. **Brancher un module ne suffit pas** : il faut réoptimiser le pilotage autour de lui, en vrais combats.

Les notes de travail : [`docs/journal/2026-11-30_rapport-nuit.md`](docs/journal/2026-11-30_rapport-nuit.md) (fighter debout, nuit précédente) et [`docs/journal/2026-11-30_plan-1er-decembre.md`](docs/journal/2026-11-30_plan-1er-decembre.md).

## Après le tournoi : modules corrigés

Une fois l'erreur d'horloge corrigée (durée d'essai toujours à 30 s), les trois modules du robot couché ont été réentraînés dans les vraies conditions de combat :

| Module | Exercice | Résultat |
|---|---|---|
| Rampement vers les jambes | `forward_drill.py` (vraie première seconde de combat, vrais adversaires) | **50 cm/s en ligne droite**, rotation quasi nulle |
| Pivot depuis la position couchée | `spin_drill.py` | **0,92 tour/s**, sans changer de flanc |
| Poussée en situation de combat | `push_drill.py --combat` | **48,6 cm** de recul d'une masse inerte |

Assemblé tel quel, le nouveau robot sort plus de robots au sol mais sort souvent lui-même du cercle (0,547 sur 96 combats à 0,5 m). Après 21 générations de réoptimisation du pilotage à 0,5 m (`prone_search.py --sym --levers --push-levers --radius 0.5`), il passe à 0,677, avec 11 défaites au lieu de 37. Il reste derrière le vainqueur du tournoi (0,766 sur les mêmes combats). Résultats dans `lab/runs/forward_drill/`, `lab/runs/spin_drill/`, `lab/runs/push_clock/` et `lab/runs/prone8_new/`.

## L'évolution en images

Deux modules du canard couché, optimisés par recherche évolutionnaire (méthode d'entropie croisée) dans les vraies conditions de combat (horloge de 30 s), avant et après optimisation :

- **à gauche, la vitesse de rampement** (`lab/forward_drill.py`) : chaque essai rejoue la vraie première seconde d'un combat, puis le rampement seul. Le bot de base est le rampement qu'utilisait notre robot couché avant cette optimisation.
- **à droite, la vitesse de rotation** (`lab/spin_drill.py`) : le canard rampe d'abord jusqu'à sa position de combat, puis pivote sur place de 3 à 7 s. Le pivot de base est celui qu'utilisait notre robot couché.

![Base et dernière génération : vitesse de rampement (gauche) et de rotation (droite)](docs/media/evolution.gif)

![Base et dernière génération](docs/media/evolution_chart.png)

Rampement : de 8 à 51 cm/s en ligne droite (×7). Rotation : de 0,03 à 0,93 tour/s depuis la position de combat (×31), sans rouler sur l'autre flanc. Dans l'exercice de rampement, l'arbitre est désactivé, d'où le canard qui sort du ring ; l'autre robot couché est le `hold` du kit.

## Reproduire

```bash
git clone https://github.com/momgui/duckfight-hackathon.git
cd duckfight-hackathon
git clone --branch v0.2.0 --depth 1 https://github.com/picsoung/duckfight-sumo.git
cd duckfight-sumo && uv sync --locked && uv run duckfight fetch-baselines && cd ..
```

Le labo attend le kit (version 0.2.0, celle du tournoi) dans `duckfight-sumo/` à la racine. Depuis `lab/` :

```bash
../duckfight-sumo/.venv/bin/python fastsim.py
```

```bash
../duckfight-sumo/.venv/bin/python cmp05.py
```

```bash
../duckfight-sumo/.venv/bin/python provenance.py
```

```bash
cd ../duckfight-sumo && uv run duckfight validate ../lab/submissions/prone-pc2-push.onnx
```

La première commande vérifie que le simulateur rapide reproduit le juge officiel. La deuxième compare plusieurs fighters à 0,5 m. La troisième retrouve, pour chaque fighter exporté, le run qui l'a produit. La quatrième valide le fighter gagnant. Le mode d'emploi du labo est dans [`lab/README.md`](lab/README.md).

## Licence et crédits

- Kit, simulateur et réseaux de marche : [picsoung/duckfight-sumo](https://github.com/picsoung/duckfight-sumo), licence Apache 2.0. Nos fichiers ONNX debout intègrent le réseau de marche `alpha_walking` du kit (voir [`NOTICE`](NOTICE)).
- Code de ce dépôt : licence Apache 2.0.
- Développé avec Claude Code.
