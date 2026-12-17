# Physique des groupes compacts : calculs du rapport du 15 décembre 2026

Ces scripts produisent tous les nombres et toutes les figures de [PAPER_II_RAPPORT_PHYSIQUE_20261215.md](../../docs/PAPER_II_RAPPORT_PHYSIQUE_20261215.md). Ils sont exploratoires et ne modifient ni le manuscrit ni `src/cores`.

| Élément | Contenu |
|---|---|
| `run_main.sh` | Reconstruit les nombres et les figures (dix minutes environ) |
| `run_probes.sh` | Relance les premières explorations, pistes abandonnées comprises (dix minutes environ) |
| `scripts/` | Un fichier par question ; l'annexe A du rapport donne la correspondance |
| `scripts/t1_*.py`, `scripts/t2_*.py` | Tests ajoutés après le commit `c8c6ea3`, absents du rapport : morphologie et extinction comparées à masse égale |
| `scripts/t3_other_groups.py` | Tests sur la version du 15 décembre (modèle de halo), absents du rapport : 35 autres groupes compacts, champ, isolement, intérieur et extérieur du groupe, spirales éteintes. Figure `figures/t3_masse_champ.pdf` |
| `scripts/t4_version_16dec.py` | Tests sur la version du 16 décembre, absents du rapport : comparaison sans le rayon projeté comme dans les études publiées, témoins de même isolement, intérieur et extérieur du groupe avec placebo, âge des satellites massifs éteints, galaxies en transition |
| `scripts/t5_velocities.py` | Test du 17 décembre, absent du rapport : les écarts de vitesse à la BGG des petits satellites de CG sont-ils ceux d'un excès de galaxies vues en projection ? Repris dans l'article (Sect. 4.1) par `src/cores/stellar_mass.py`, bloc `velocity` |
| `scripts/t6_velocity_power.py` | Sensibilité du test précédent, absente de l'article : écarts de vitesse attendus si des intrus lointains ou des satellites en première chute remplaçaient une partie des satellites de CG (estimations simplifiées) |
| `logs/` | Sortie de chaque script |
| `results.json` | Nombres utilisés dans le rapport et les figures |
| `figures/` | Figures du rapport |
| `work/` | Fichiers intermédiaires (environ 3 Go), ignorés par git |

Lancer depuis la racine du dépôt :

```bash
bash exploration/cg_physics/run_main.sh
```

Le catalogue parent est lu dans `CG_Gals_old` ; la variable `LIM_TEMPEL` permet d'indiquer un autre chemin.
