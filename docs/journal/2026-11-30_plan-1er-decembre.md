# DuckFightClub : plan pour le 1er décembre

## 1. En cinq lignes

- **Ce qu'on livre.** Un seul `.onnx` autonome : 72 valeurs en entrée, 14 en sortie, contrat `sumo_v1`, 32 Mo au maximum, réseau de marche inclus. S'y ajoutent une courte description de la stratégie et un tableau de résultats.
- **Deadline.** 15:45 CET. Elle vient de l'organisateur, pas du kit.
- **Comment on gagne.** Uniquement par sortie de ring : le tronc doit rester 100 ms au-delà de la ligne jaune. Un temps écoulé donne un nul. Il n'y a ni points ni victoire par chute.
- **Constat clé.** Le fighter de départ fait **1 victoire, 23 nuls, 0 défaite** sur 24 combats. Le contact s'établit à chaque fois en moins de 1,5 s, mais personne ne sort.
- **Le levier.** Transformer le contact en sortie de ring : pousser l'adversaire *vers le bord*, et cesser de reculer vers le centre dès qu'on approche du bord.

## 2. Déjà fait ce soir

- Kit cloné dans `duckfight-sumo/`, en version 0.2.0. Dépendances installées, avec le groupe dev.
- `fetch-baselines` exécuté : `policies/alpha_walking.onnx` et `policies/velstand.onnx` sont là.
- `uv run pytest` : 104 tests passent. `rookie-starter.onnx` est validé.
- `uv run duckfight serve` fonctionne sur http://127.0.0.1:8000, et l'exhibition se lance.
- Benchmark du starter disponible dans `duckfight-sumo/runs/bench-*.json`.

À vérifier avant de dormir : ton **compte GitHub** fonctionne. C'est lui qui sert à se connecter au competition desk https://duckfight.club/club/.

## 3. Comprendre le jeu

**Arène.** Le rayon est mesuré jusqu'au bord extérieur de la ligne jaune. Les robots partent face à face, à mi-chemin entre le centre et le bord : 0,25 m du centre dans une arène de 0,5 m. Il n'y a pas de murs.

**Observations utiles à notre commandant**, exprimées dans notre propre repère, avec x vers l'avant :

| Index | Contenu |
|---|---|
| 61–62 | Position de l'adversaire par rapport à nous (m) |
| 63–64 | Vitesse relative de l'adversaire |
| 65–66 | sin/cos de son orientation relative |
| 67–68 | Vecteur vers le centre du ring |
| 69 | Rayon moins notre distance au centre, donc **notre marge avant le bord** (négative si on est dehors) |
| 70 | Fraction de temps restant |
| 71 | Adversaire debout (1) ou retourné (−1) |

**Adversaires disponibles en local :**
- `velstand` et `alpha_walking`, avec une tactique de l'app : pressure (vitesse 0,55), counter (approche prudente, 0,25 × cos de l'angle), chase, retreat, hold. La logique est dans `src/duckfight/policy.py:150-170`.
- `hold`, un robot immobile. Au test du 25 novembre, **le starter perd contre lui**.
- `rookie-starter.onnx`, en miroir. Ce match donne toujours un nul, car il est déterministe et symétrique : inutile de le relancer.

**Pourquoi le starter ne gagne pas** (`examples/make_fighter.py:66-108`). Il fonce droit sur l'adversaire. Dès que *sa propre* marge passe sous `edge_margin` (0,12 m), il vise le centre (lignes 69-71). Dans une arène de 0,5 m, il abandonne donc chaque poussée au moment où elle allait réussir.

**Ce qu'on peut changer.** Le commandant est un petit graphe ONNX, écrit à la main en Python avec des opérations Gather, Where, Less, Clip, etc. Il fabrique des commandes de marche (vx, vy, rotation) pour le réseau de marche figé. Il n'a pas de mémoire : chaque décision ne dépend que de l'observation du moment. Le contrat interdit les entrées d'état récurrent.

## 4. Plan horaire (début vers 9:30, marge de 45 min avant 15:45)

| Heure | Palier | Objectif |
|---|---|---|
| 9:30–10:00 | 0 | Infos officielles : rayon, durée, format, adversaires et règles de dépôt. Créer ou rejoindre l'équipe sur le competition desk. |
| 10:00–10:45 | **1 : un fighter déposé** | Générer un premier fighter avec des paramètres ajustés (par exemple `edge_margin` plus petit et `speed` 0.55). Le valider, l'évaluer et **le déposer**. On a ainsi un dépôt valide quoi qu'il arrive. |
| 10:45–13:00 | **2 : un commandant plus malin** | Copier `make_fighter.py` dans `runs/my_fighter.py` et y coder les idées A à C ci-dessous. Une évaluation rapide après chaque changement, sur une grille de 4 adversaires et 5 graines. |
| 13:00–13:30 | Pause | Pendant ce temps, lancer en arrière-plan la recherche CPU (`train_fighter`) avec le nouveau commandant. |
| 13:30–14:45 | **3 : optimisation et robustesse** | Ajuster les paramètres sur plusieurs adversaires, puis faire une évaluation finale sur des **graines jamais utilisées**, aux rayons 0,5 m **et** 1 m. |
| 14:45–15:00 | Gel | Copier le `.onnx` final, calculer son SHA-256, le valider, puis le déposer. **Le capitaine sélectionne la version.** |
| 15:00–15:45 | Marge | Note de projet sur la plateforme AI Tinkerers : stratégie, ce qu'on a changé et tableau de résultats. |

## 5. Idées de stratégie (de la plus rentable à la plus coûteuse)

Toutes se codent dans une **copie** de `examples/make_fighter.py`. Ne jamais toucher au juge, à la physique ni aux observations.

- **A. Ne plus reculer bêtement.** Le gain est probablement le plus fort, et c'est à peu près 10 lignes.
  - Calculer la marge de l'adversaire : rayon (= obs[69] + |obs[67:69]|) moins la distance entre l'adversaire et le centre, soit |obs[61:63] − obs[67:69]|.
  - Ne battre en retraite que si **notre** marge est faible **et** plus faible que la sienne. S'il est plus près du bord que nous, on continue à pousser.
  - À modifier : `near_edge` (ligne 69).
- **B. Pousser vers l'extérieur, pas tout droit.**
  - Au lieu de viser l'adversaire, viser un point un peu derrière lui, sur l'axe centre → adversaire : cible = o + k·(o − c)/|o − c|, avec o = obs[61:63] et c = obs[67:69].
  - On arrive ainsi côté centre, et la poussée l'envoie vers le bord.
  - Paramètre à régler : k, entre 0,05 et 0,15 m.
  - À modifier : `target_x` et `target_y` (lignes 70-71).
- **C. Accélérer quand c'est le moment.** Pousser à la vitesse maximale (0,6) dans trois cas :
  - l'adversaire est tombé (obs[71] < 0,5) ;
  - il est près du bord ;
  - il reste moins de 30 % du temps (obs[70] < 0,3).
  
  Un nul ne rapporte rien, donc autant prendre des risques en fin de combat. À modifier : `forward_speed` (ligne 107).
- **D. Choisir le réseau de marche.** Comparer `--walker policies/velstand.onnx` et `policies/alpha_walking.onnx` avec le même commandant.
- **E. Rendre la recherche CPU utile.** Dans une copie de `examples/train_fighter.py`, deux changements :
  - **la fitness :** elle vaut aujourd'hui 0,5 par nul pour tout le monde, donc la recherche ne voit aucune différence. Il faut récompenser la sortie de ring ou la marge finale de l'adversaire (lignes 37-46) ;
  - **les graines :** passer de 2 à 5-8 graines d'entraînement, et à plusieurs adversaires.
- **F. Pour plus tard.** Un réseau de neurones sumo entraîné par PPO demande un GPU NVIDIA, et le kit n'en fournit pas l'environnement. Ce n'est pas réaliste dans la journée.

## 6. Protocole de mesure

- **Toujours passer les réglages explicitement** (`--radius`, `--time-limit`) et ne jamais mélanger des scores obtenus avec des réglages différents.
- **Graines.**
  - Pour développer : 1 à 10.
  - Pour l'évaluation finale : **601 et au-delà**, jamais utilisées pour choisir.
  - 101 à 103 sont déjà grillées par le test du 25 novembre.
- **Grille d'adversaires.** velstand en counter, velstand en pressure, alpha_walking en pressure, `hold`, et le rookie de départ. `evaluate` joue automatiquement chaque graine des deux côtés.
- **Coût mesuré sur ce Mac** (10 cœurs, dont 4 rapides) :
  - environ 1 s par combat ;
  - 4 évaluations en parallèle (une par adversaire) prennent environ 30 s pour 80 combats ;
  - `train_fighter` : utiliser `--workers 4`. Au-delà, on ne gagne rien.
- **Annoncer un progrès seulement** sur au moins 10 graines réservées, des deux côtés, avec le décompte complet victoires / nuls / défaites.

Tableau à remplir pour la note de projet :

| Fighter | Adversaire | Rayon / durée | Graines | V | N | D | Sorties de ring |
|---|---|---|---|---|---|---|---|
| rookie (référence) | velstand counter | 0,5 m / 30 s | 1-3 ×2 | 1 | 5 | 0 | 1 |
| rookie (référence) | velstand pressure | 0,5 m / 30 s | 1-3 ×2 | 0 | 6 | 0 | 0 |
| rookie (référence) | alpha pressure | 0,5 m / 30 s | 1-3 ×2 | 0 | 6 | 0 | 0 |
| le nôtre | … | … | 601-610 ×2 | | | | |

## 7. Pièges

- **Deux dépôts distincts :**
  1. l'ONNX sur le competition desk, où le **capitaine doit sélectionner la version** ;
  2. la note de projet sur la plateforme AI Tinkerers.
  
  N'en faire qu'un, c'est un dépôt incomplet.
- **Fichier à déposer :** le `.onnx` seul. Pas de ZIP ni de `.pt`, et pas de poids externes.
- **Ne pas fixer `action_scale` deux fois** : une fois dans les métadonnées et une fois dans le graphe.
- **Ce qui fait perdre une manche :** une sortie qui contient NaN ou Inf, une exception, ou une inférence de plus de 200 ms. Garder le commandant léger : le starter met 0,2 ms par inférence.
- **Pas d'écrasement :** `evaluate` refuse un fichier de sortie existant, et `train_fighter` un dossier existant. Utiliser des noms uniques (v1, v2…).
- **Lancement de `train_fighter` :** `uv run python -m examples.train_fighter`, sous forme de module. `python examples/train_fighter.py` plante.
- **Stratégie de notre robot :** `--a-strategy` est ignoré pour un fighter `sumo_v1`. Seule celle de l'adversaire compte.
- **Port occupé :** si le 8000 est pris, utiliser `uv run duckfight serve --port 8001`.

## 8. Commandes utiles

Tout se lance depuis le dossier `duckfight-sumo` :

```bash
cd ./duckfight-sumo
```

```bash
uv run duckfight serve
```

```bash
uv run python -m examples.make_fighter --walker policies/alpha_walking.onnx --speed 0.55 --turn-gain 2 --turn-limit 0.8 --edge-margin 0.05 --alignment-floor 0 --output runs/v1.onnx
```

```bash
uv run duckfight validate runs/v1.onnx
```

```bash
uv run duckfight evaluate --a runs/v1.onnx --b policies/velstand.onnx --b-strategy counter --radius 0.5 --time-limit 30 --seeds 1 2 3 4 5 --output runs/v1-velstand-counter.json
```

```bash
uv run python -m examples.train_fighter --generations 5 --population 8 --workers 4 --train-seeds 1 2 3 4 5 --test-seeds 601 602 603 604 605 --radius 0.5 --time-limit 30 --output runs/train-v1
```

```bash
cp runs/v1.onnx runs/SUBMITTED.onnx && shasum -a 256 runs/SUBMITTED.onnx
```

## 9. À confirmer sur place

- Le rayon et la durée officiels du tournoi, le format (élimination directe ?) et la règle de départage en cas de nul.
- L'heure limite exacte et l'ouverture de la division sur le competition desk.
- Si le travail doit être fait pendant l'événement : le guide de dépôt demande « le travail fait pendant l'événement ».
- La machine et le budget de calcul de l'organisateur, pour vérifier que l'inférence reste sous les 20 ms par pas.
