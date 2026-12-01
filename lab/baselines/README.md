# Baseline de l'équipe

Baseline actuelle : `hunter-stand.onnx` (paramètres dans `hunter-stand.json`), depuis le 1er décembre 2026 au matin.
- SHA-256 : `f707ce6e749f48d93ded52b68736a128931644769a4ee44428b1d97368ed15ea`
- Juge officiel, graines 601 à 605, deux côtés, rayons 0,5 m et 1 m, 7 adversaires : 68 victoires, 68 nuls, 4 défaites.
- Différence avec la précédente : s'arrête quand l'adversaire est au sol, au lieu d'accélérer et de trébucher dessus.

Un nouveau fighter ne remplace la baseline que s'il fait mieux qu'elle au juge officiel. `finalize.py` le fait aussi jouer contre la baseline.

Ancienne baseline : `archive/hunter-g19c0.onnx` (67 victoires, 66 nuls, 7 défaites).
