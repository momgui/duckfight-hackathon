# Entraîner la poussée du robot couché sur un second PC

Ce dossier contient le kit DuckFight et notre labo. Le second PC lance un **exercice de poussée** : notre robot couché démarre à 30 cm d'un robot qui tombe et reste inerte (le hold du kit), dans une grande arène sans bord. Pendant 10 s, il doit le pousser le plus loin possible. La recherche (méthode d'entropie croisée) règle les 43 paramètres du rythme de rampement pour maximiser la distance dont la masse recule, sur 3 graines.

Référence : notre rampement actuel ne fait reculer la masse que de −1 à 13 cm en 8 s.

## 1. Installer (une fois)

Il faut `uv` : https://docs.astral.sh/uv/getting-started/installation/

```bash
cd duckfight-sumo
uv sync --locked
```

## 2. Lancer l'exercice de poussée (environ 1 h)

Depuis le dossier `lab` :

macOS / Linux :

```bash
../duckfight-sumo/.venv/bin/python push_drill.py --init runs/finalists/sym_seed.json --out runs/pc2_push --seed 7 --gens 300 --pop 32 --workers 8 --hours 1
```

Windows (PowerShell) :

```powershell
..\duckfight-sumo\.venv\Scripts\python.exe push_drill.py --init runs/finalists/sym_seed.json --out runs/pc2_push --seed 7 --gens 300 --pop 32 --workers 8 --hours 1
```

- `--workers` : mets le nombre de cœurs du PC moins 1 ou 2.
- `--hours` : l'exercice s'arrête de lui-même après cette durée.
- Chaque génération affiche une ligne : `best push 23.4 cm` = distance moyenne dont le meilleur rythme a fait reculer la masse.

## 2 ter. Réentraîner la poussée en situation de combat (à lancer maintenant, environ 1 h)

Le rythme de l'étape 2 pousse très bien (47 cm) quand il démarre d'un robot debout qui tombe, mais seulement 10 à 26 cm quand il s'enclenche au contact après le rampement, comme en vrai combat. Cette version de l'exercice reproduit le combat : le robot rampe jusqu'à la masse avec le rampement du fighter, puis le rythme candidat s'enclenche au contact (moins de 40 cm).

macOS / Linux :

```bash
../duckfight-sumo/.venv/bin/python push_drill.py --combat --d-push 0.40 --init runs/pc2_push/best.json --base runs/finalists/sym_g12c15.json --out runs/pc2_push_combat --seed 13 --gens 300 --pop 32 --workers 8 --hours 1
```

Windows (PowerShell) :

```powershell
..\duckfight-sumo\.venv\Scripts\python.exe push_drill.py --combat --d-push 0.40 --init runs/pc2_push/best.json --base runs/finalists/sym_g12c15.json --out runs/pc2_push_combat --seed 13 --gens 300 --pop 32 --workers 8 --hours 1
```

Rapporte le dossier `lab/runs/pc2_push_combat/` (surtout `best.json` et `log.jsonl`).

## 2 bis. Entraîner le robot de combat avec la poussée (environ 1 h)

Le rythme de poussée appris à l'étape 2 est branché sur le robot couché : il s'enclenche au contact de l'adversaire. Cette recherche règle le pilotage du robot de combat pour qu'il s'en serve bien (quand pousser, où viser, marges au bord, force de direction, prise en compte du flanc), en vrais combats contre des robots debout, hold et des robots inertes une fois tombés.

macOS / Linux :

```bash
../duckfight-sumo/.venv/bin/python prone_search.py --sym --pushuse --init runs/finalists/pushuse_init.json --out runs/pc2_fight --seed 11 --gens 300 --pop 24 --workers 8 --hours 1
```

Windows (PowerShell) :

```powershell
..\duckfight-sumo\.venv\Scripts\python.exe prone_search.py --sym --pushuse --init runs/finalists/pushuse_init.json --out runs/pc2_fight --seed 11 --gens 300 --pop 24 --workers 8 --hours 1
```

Chaque génération affiche une ligne : `score` = score en combat du meilleur candidat (1 = gagne tout, 0,5 = nuls), `hold_wins` = victoires contre hold. Le rayon alterne entre 0,5 m et 1 m d'une génération à l'autre. Rapporte le dossier `lab/runs/pc2_fight/` (surtout `log.jsonl` et `state.json`).

## 3. Rapporter le résultat

Copie le dossier `lab/runs/pc2_push/` (surtout `best.json` et `log.jsonl`) sur le Mac, dans `lab/runs/`. Claude branchera ce rythme « poussée » sur le robot couché (il servira au contact de l'adversaire), puis le testera en combat et au juge officiel sur le Mac.

Les simulations ne sont pas identiques au bit près d'une machine à l'autre (la physique est chaotique) : les tendances sont valables, mais le verdict final se fait sur le Mac.
