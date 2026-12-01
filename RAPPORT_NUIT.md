# Rapport de la nuit : fighter de base et banc de test

## En bref

- **Fighter prêt à déposer :** `lab/submissions/hunter-g19c0.onnx` (800 Ko).
  - SHA-256 : `2cde9520…f841b`
  - `duckfight validate` répond `valid: true`. Contrat `sumo_v1`, inférence en 0,3 ms.
  - Aucune des 20 000 observations extrêmes testées ne produit de valeur invalide (NaN ou infini).
- **Résultat avec le juge officiel non modifié** (`duckfight.evaluation.evaluate`) : graines jamais utilisées (601 à 605), deux côtés, rayons 0,5 m et 1 m, 7 adversaires, soit 140 combats.

| | Victoires | Nuls | Défaites |
|---|---|---|---|
| starter de départ (`rookie-starter.onnx`) | 3 | 121 | 16 |
| **notre fighter `hunter-g19c0`** | **67** | **66** | **7** |

- **En face-à-face contre le starter**, sur 16 combats à 0,5 m : 8 victoires, 7 nuls, 1 défaite.
- Le détail par adversaire est dans `lab/submissions/hunter-g19c0-report.md` et `lab/submissions/rookie-starter-reference.md`.

## Ce qui a été construit (dossier `lab/`, mode d'emploi dans `lab/README.md`)

1. **Un simulateur rapide, fidèle au juge** (`fastsim.py`).
   - Il réutilise tels quels la physique, les servos, le juge et les observations du kit. Seules deux choses changent : le thread créé à chaque inférence est retiré, et des recherches par nom sont mises en cache.
   - Sur les combats de contrôle, il reproduit le juge **au bit près** : même verdict, même instant de fin, même temps de contact.
   - Débit : environ 2,9 combats/s quand la machine est libre.
2. **Des commandants compilés directement en ONNX complet**, réseau de marche inclus (`strategies.py`). Ce qu'on teste est exactement ce qu'on dépose.
3. **Trois recherches automatiques**, menées toute la nuit malgré une machine chargée par d'autres sessions :
   - **v1 (gagnante).** Méthode d'entropie croisée sur 18 paramètres, 20 générations, contre 11 adversaires, avec une ligue de nos propres champions.
   - **v2.** Commandant inspiré des papiers (se placer côté centre avant de pousser, réflexe matador), avec l'élimination des candidats par paliers et une archive d'élites. Trop lente à converger en partant de zéro, je l'ai arrêtée.
   - **v3.** La v1 plus des réglages « au contact » et « adversaire au sol ». Elle se défend bien (0,68), mais reste en dessous de la v1 en finale.
4. **La finale** (`final_eval.py`).
   - 4 finalistes, chacun contre les 11 adversaires sur 8 graines jamais vues, aux deux rayons et des deux côtés.
   - Un tournoi en face-à-face entre finalistes et starter.
   - Au total, 1 728 combats. `hunter-g19c0` arrive premier aux deux rayons, avec le moins de défaites.

## Ce qu'on a compris du jeu

- **Zone morte du réseau de marche.** Le robot reste immobile si on lui demande d'avancer à moins d'environ 0,25 m/s, ou de tourner sur place à moins d'environ 1,1 rad/s. Il ne recule pas, et sa vitesse plafonne vers 0,3–0,4 m/s.
- **Pourquoi le starter fait match nul.** Il envoie une rotation seule de 0,8 quand sa cible est derrière lui : il se fige. La tactique « counter » de l'app est quasi immobile pour la même raison.
- **Ce que fait notre fighter**, avec les paramètres de `hunter-g19c0`, réseau de marche `alpha_walking` :
  - il fonce, en vitesse commandée à 0,60, plus 0,14 près du bord adverse ou en fin de combat ;
  - il tourne fort (gain 3,3) et sort de la zone morte en tournant à au moins 1,58 rad/s ;
  - il ne bat en retraite que dans les 6 derniers centimètres, en s'échappant sur le côté.
- **Un adversaire renversé est difficile à sortir.** Nos robots le renversent souvent au centre, puis lui marchent dessus et tombent parfois.

## Points faibles, à travailler aujourd'hui

1. **Contre le robot immobile `hold`** : 0 victoire, 3 défaites à 0,5 m. Le scénario est celui décrit plus haut, adversaire renversé puis piétiné. Pistes :
   - ralentir au contact ;
   - adopter une conduite spécifique quand l'adversaire est au sol (obs[71]).
   
   La v3 contient déjà ces réglages ; il reste à les optimiser plus longtemps.
2. **À 1 m contre les adversaires agressifs** (pressure, starter, rookie_aggr) : presque uniquement des nuls. 30 s ne suffisent pas pour sortir un adversaire qui pousse en retour dans une grande arène. La recherche a passé 2/3 du temps sur l'arène de 0,5 m.
3. **Réglages officiels inconnus.** Si le rayon officiel est annoncé, relancer la recherche **uniquement** à ce rayon :

```bash
cd lab && ../duckfight-sumo/.venv/bin/python search.py --out runs/search1 --hours 2 --workers 10
```

(Cette commande reprend la v1 là où elle s'est arrêtée. Pour un seul rayon, il faut modifier la ligne `radius = ...` dans `search.py`.)

## Dépôt (rappel)

1. **Competition desk** : déposer `lab/submissions/hunter-g19c0.onnx`, puis **le capitaine sélectionne la version**.
2. **Plateforme AI Tinkerers** : la note de projet, avec la stratégie et le tableau ci-dessus.

**À vérifier sur place :** le guide de dépôt parle de « travail fait pendant l'événement ». Le fighter et les outils ont été préparés cette nuit. Vérifie avec les organisateurs que c'est accepté, et sinon présente-le comme ce qu'il est.

## Coût

- **Quota hebdomadaire du compte :** 11 % hier soir, 35 % ce matin. La hausse vient aussi de tes autres sessions, qui puisent dans le même quota. La limite de 50 % est respectée.
- **Calcul :** environ 25 000 combats simulés, sur le processeur de ton Mac.
