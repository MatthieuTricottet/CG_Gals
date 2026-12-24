# Paper II · Les satellites proches de la BGG forment-ils encore des étoiles ?

Relecture du [manuscrit du 24 décembre 2026 à 13 h 12](https://github.com/MatthieuTricottet/CG_Gals/blob/1b9122c0c4b3c5e3c77b123a931014914f60a24a/output/paper/paper.pdf) · [Figure de contrôle](../output/bgg_isolation/bgg_isolation.pdf) · [Calculs](../audit/bgg_isolation.py)

## Décision proposée

**Je garderais le papier et je resserrerais sa question sur les CG partageant la BGG de leur groupe hôte.** À masse stellaire et masse de halo comparables, la proximité projetée de cette galaxie prédit-elle aussi bien la fraction passive dans les configurations compactes que dans les groupes ordinaires ?

Parmi les 116 satellites de faible masse dont l’hôte et la BGG sont identifiés, **97 forment encore des étoiles, contre environ 82 attendus** aux mêmes positions projetées dans le modèle de référence. En tenant aussi compte du premier voisin brillant, on en attend environ 85. Chez les galaxies encore actives, le décalage moyen de log sSFR est de +0,034 dex [−0,033, +0,101] après ce dernier ajustement. L’observation concerne d’abord la proportion de galaxies encore actives. Elle ne donne guère d’indice d’une flambée générale de formation stellaire.

Je donnerais le premier rôle aux **110 CG identifiés intégralement** pour cette question précise, en présentant dès le premier tableau les **50 reconstruits** et le **total de 160**. La restriction est proposée après examen des résultats. L’indiquer et conserver l’analyse combinée dans le résumé éviteraient de donner l’impression d’avoir sélectionné la pente la plus favorable. La limite de $10^{10}\,M_\odot$ reste exploratoire. La conclusion sur un effet propre de la compacité doit rester ouverte.

## 1. Que signifie « centré » ?

Le §2.1 impose déjà que le membre le plus lumineux du CG soit celui de l’hôte, selon les magnitudes absolues $M_r$ de Lim–Tempel. J’ai repris les identifiants de galaxies, les appartenances et les rangs de luminosité. Trois définitions méritent d’être distinguées.

| Condition vérifiée | Résultat dans les 110 | Conséquence |
|---|---:|---|
| Un seul hôte, même BGG en $M_r$, tous les membres dans la fenêtre de trois magnitudes | 110 | Définition principale, 75 CG du volume principal et 35 de l’extension |
| La BGG est aussi la centrale désignée par Lim | 109 | Seule exception, HMCG 288. Ses trois satellites classés sont massifs. Accord pour 875 des 898 témoins |
| Le premier rang est aussi le même en magnitude apparente HMCG | 109 | Seule exception, HMCG 292. Les trois critères réunis laissent 108 CG |

Dans les 110, **108** fournissent des satellites classés et **75** en fournissent sous la coupure de masse. Ces deux nombres proviennent de la disponibilité des mesures. Leur égalité avec d’autres effectifs du tableau est fortuite. Exiger la centrale Lim des deux côtés donne −10,2 ± 6,8 points après ajustement sur le voisinage. Exiger aussi le même rang apparent pour les CG donne −10,3 ± 6,8. Le rang de luminosité n’est donc pas l’incertitude dominante.

La BGG fournit une origine commune aux rayons projetés. Le barycentre de lumière et le minimum du potentiel sont deux autres notions de centre ([Skibba et al.](https://arxiv.org/abs/1001.4533), [Lange et al.](https://arxiv.org/abs/1705.05043)). La distance médiane BGG–barycentre vaut $0,175\,r_{200c}$ dans les 108 CG et $0,257\,r_{200c}$ chez les témoins. Exiger moins de $0,2\,r_{200c}$ de chaque côté ne laisse que 73 satellites de faible masse et donne −6,5 ± 8,5 points. Cette coupure sélectionne aussi la distribution de lumière qui définit le cœur. Je ne la retiendrais pas.

**Remplacement au §2.1** — “We use the common BGG as the origin of projected radii. Its position need not coincide with the minimum of the halo potential.”

Dans les 50 reconstruits, la BGG manque chez Lim pour 30 CG et les membres retrouvés se répartissent entre plusieurs hôtes pour 17 CG. Ces catégories se recoupent. Pour 13 CG, les membres retrouvés sont dans un seul hôte dont la centrale Lim est la BGG adoptée. Ce contrôle partiel ne rétablit pas l’identification de tous les membres. Les 50 renseignent sur la sélection spectroscopique et la reconstruction des hôtes. Ils doivent rester visibles.

### Pourquoi les 97 restants ne mesurent pas l’effet du décentrage

| Motif d’exclusion | CG | Compagnons passifs / classés à faible masse |
|---|---:|---:|
| Plusieurs hôtes identifiés | 46 | 11/51 |
| Reconstruction non retenue | 30 | 17/33 |
| Un hôte, autre BGG | 17 | 8/15 |
| Un hôte, même BGG, autre coupure | 4 | 4/4 |
| Ensemble | 97 | 40/103 |

Les quatre derniers sont HMCG 173, 217 et 354, avec au moins un membre hors de la fenêtre en $M_r$, et 306, dont la BGG dépasse la limite apparente dans Lim–Tempel. Seuls **12 des 17** CG à BGG différente ont des compagnons classés de faible masse. Le contraste entre les 160 et les 97 mêle des populations très différentes.

Je garderais au §4.4 le test uniforme sur les 257, en parlant de *companions* lorsque l’hôte est incertain. Le passage de −13,6 ± 7,0 à −4,8 ± 6,6 points utilise le rang apparent HMCG, DR16, le rayon en kpc et aucune masse de halo. Il renseigne sur la portée du résultat. Il ne faut pas le raccorder numériquement au −11,1 du modèle principal. Les 160 y fournissent 146 compagnons de faible masse, contre 150 dans l’analyse principale.

## 2. Mesurer deux distances différentes

- $R_\perp/r_{200c}$ situe **le satellite** dans l’hôte. Je garderais cette coordonnée dans le modèle radial.
- $D_\perp=D_A(z_{\rm BGG})\,\theta_{\min}$, en **kpc propres projetés**, mesure le voisinage du cœur. Le minimum porte sur les galaxies Tempel hors cœur avec $M_r\leq M_{r,\rm BGG}+3$ et $c|\Delta z|/(1+z_{\rm BGG})\leq 1000$ km/s. Les vitesses servent au filtrage. Cette mesure ne fournit pas une séparation spatiale à trois dimensions.

Le cœur exclu est le CG entier ou la BGG et les trois satellites éligibles les plus proches pour les témoins. La règle HMCG de $3\theta_G$ est centrée sur le plus petit cercle englobant, avec un seuil apparent et une vitesse médiane de référence. Sa taille croît avec celle du groupe. Remplacer la variable d’environnement dans l’analyse laisse intacte la sélection angulaire du catalogue parent.

| Population | Hôtes mesurés | Médiane par hôte (intervalle interquartile), kpc | Médiane par satellite de faible masse, kpc |
|---|---:|---:|---:|
| CG identifiés | 108 | 484 (320–694) | 489 |
| CG reconstruits | 47 | 480 (311–666) | 502 |
| Ensemble des CG | 155 | 480 (319–692) | 493 |
| Groupes ordinaires | 898 | 440 (266–701) | 352 |
| Dont témoins satisfaisant le critère local de Hickson | 202 | 779 (530–1 148) | 715 |

**Le choix des témoins change l’environnement auquel on compare les CG.** Les groupes riches, plus représentés lorsqu’on compte les satellites, ont souvent un voisin plus proche. La similarité des deux médianes par hôte n’établit aucune équivalence des distributions. En imposant la règle angulaire aux témoins, on sélectionne au contraire des groupes nettement plus isolés sur l’échelle physique.

Dans **60/108 CG** et **385/898 témoins**, le premier voisin appartient au même hôte Lim. Le terme *isolation of the core* est donc important. Pour examiner l’isolement de l’hôte, j’ai aussi retiré les membres connus du même groupe Lim. Les médianes deviennent 793 et 661 kpc, le contraste à faible masse vaut −10,7 ± 6,6 points dans les CG identifiés. Les galaxies sans appartenance connue restent candidates. Une classification externe certaine demanderait davantage d’information.

Le satellite témoin lui-même définit parfois la distance (120/1 555 à faible masse). L’exclure dans ce cas donne −8,34 points au lieu de −8,39 dans l’ensemble. Limiter les témoins aux membres des quartets donne −7,61 ± 6,94. Il reste souhaitable de montrer les quartets des deux côtés, avec une définition identique du cœur.

## 3. Ce que le voisinage change

$\Delta f_Q$ désigne la fraction passive des CG moins celle des témoins standardisée aux propriétés des satellites de CG, en points de pourcentage. Les incertitudes ± sont des demi-largeurs d’intervalles nominaux à 95 %, avec corrélations intra-hôte. Les deux classes sont ajustées séparément.

| Sélection | Passifs / classés | Sans $D_\perp$ | Avec $D_\perp$ en kpc |
|---|---:|---:|---:|
| Faible masse, identifiés | 19/116 | −13,3 ± 6,7 | −10,8 ± 6,8 |
| Faible masse, reconstruits | 10/34 | −3,6 ± 16,2 | −0,4 ± 15,7 |
| Faible masse, ensemble | 29/150 | −11,1 ± 6,7 | −8,4 ± 6,7 |
| Forte masse, identifiés | 151/199 | +7,4 ± 6,3 | +10,1 ± 6,3 |
| Forte masse, reconstruits | 57/86 | −4,8 ± 10,8 | −2,2 ± 10,9 |
| Forte masse, ensemble | 208/285 | +3,8 ± 5,9 | +6,5 ± 5,9 |

Le code actuel ajuste $\log_{10}(D_\perp/r_{200c})$ et son carré, avec plafonnement à 6 rayons. J’ai vérifié ces distances hôte par hôte, puis étendu la recherche au-delà du plafond et ajusté $\log_{10}(D_\perp/\mathrm{kpc})$ et son carré. À faible masse, on passe de −8,23 à −8,39 points. Avec les deux rayons en kpc on trouve −8,68. La masse de halo est déjà contrôlée, ce qui lie étroitement ces variantes.

**Dans le modèle combiné, le voisinage déplace les deux classes presque parallèlement**, de +2,70 et +2,68 points. Le contraste forte moins faible masse passe de +14,89 à +14,87 points. La variation appariée vaut −0,02 [−2,03, +1,99]. L’écart ajusté est de +20,87 points chez les identifiés et de −1,78 chez les reconstruits. Cette différence entre voies de sélection demeure la principale difficulté pour généraliser une tendance en masse. Le modèle continu du §3.4 donne déjà une séparation plus faible. Les données ne fixent aucune masse de transition.

### Le contrôle le plus contraignant pour l’interprétation

J’ai ajouté aux quatre tolérances du papier (0,18 dex en masse stellaire, 0,008 en redshift, 0,25 dex en masse de halo et 0,20 dex en rayon réduit) une tolérance exploratoire de 0,20 dex en $D_\perp$. Chaque satellite doit avoir des témoins dans 3 à 10 hôtes distincts. **À l’intérieur de chaque ligne, les galaxies des CG sont exactement les mêmes** avant et après. Le vivier et le classement des témoins changent.

| Satellites de faible masse | Sans contrainte sur $D_\perp$ | Avec contrainte | Variation appariée |
|---|---:|---:|---:|
| 78/116 des identifiés | −14,27 [−23,19, −5,06] | −6,56 [−15,50, +2,67] | +7,72 [+1,71, +14,13] |
| 97/150 de l’ensemble | −11,09 [−19,75, −1,99] | −3,65 [−12,44, +5,07] | +7,44 [+1,98, +13,01] |

Pour les 97, 19,6 % des satellites sont passifs. La référence passe de 30,7 % à 23,2 %. La moyenne géométrique de $D_\perp$ des témoins passe de 320 à 440 kpc, contre 454 pour les CG. Leur richesse moyenne en logarithme se rapproche également de celle des CG. En ajustant le modèle aux mêmes 97 cibles et à tous les témoins, on trouve −7,59 ± 8,06 points. Les deux méthodes laissent une plage commune importante de valeurs plausibles.

Sur 150 satellites, 131 ont déjà des témoins avant la nouvelle contrainte et 97 après. **Les 53 sans comparaison complète se trouvent à un rayon médian de 74 kpc, contre 146 kpc pour les autres.** C’est précisément au plus près de la BGG que la comparaison devient difficile. Pour 0,15 et 0,30 dex, il reste respectivement 90 et 113 cibles et les contrastes sont de −1,3 et −4,9 points. Les intervalles reposent sur 3 999 tirages de poids exponentiels communs par hôte, appariements fixés. Ils ne couvrent ni la sélection initiale ni l’incertitude sur les hôtes reconstruits.

Ajouter d’abord la richesse réduit la variation attribuée à $D_\perp$ à +1,13 ± 1,38 point. Exiger symétriquement $D_\perp>250$, 500 ou 750 kpc laisse 134, 70 ou 35 satellites, avec des contrastes respectifs de −6,0 ± 7,0, −4,7 ± 10,6 et −10,7 ± 16,9 points. **Je publierais la distance continue et le contrôle par appariement.** Aucune de ces coupures ne s’impose comme frontière physique.

Les 131 cibles ci-dessus autorisent les témoins des deux tranches de luminosité de BGG. En respectant la séparation du §4.6, on retrouve ses **130** cibles initiales. L’ajout de la tolérance en distance en garde 88. Sur ces mêmes 88, le contraste passe de −9,33 à −2,61 [−11,78, +6,64] points. Pour les seuls CG identifiés, 70 des 116 cibles restent comparables et le contraste passe de −11,83 à −5,72 [−15,23, +4,22]. Ce calcul, cohérent avec l’appariement du manuscrit, serait mon choix pour le tableau de contrôle.

## 4. Révision du récit

1. **Introduction et §2.** Annoncer la comparaison radiale et le rôle de la BGG. Donner immédiatement les nombres emboîtés, de 257 à 160 puis 110 + 50. Définir les deux distances avant tout résultat. Remonter le test de la Fig. 3 sur la reconstruction à côté du premier résultat en masse.
2. **Résultats.** Ouvrir sur le nombre de galaxies actives et le profil radial. Enchaîner sur leur sSFR, aujourd’hui au §4.1. Raccourcir le détour initial par les morphologies et les cœurs de taille comparable. La coexistence dans 55 des 84 CG est une illustration physique utile, avec 56,3 attendus par réattribution des étiquettes. Elle n’apporte pas de preuve supplémentaire de l’arrivée récente de satellites.
3. **Table 2, Fig. 4, §3.6 et §4.6.** Distinguer distance ajustée, appariement direct et sélection angulaire. Remplacer *at the same distance* par *after accounting for projected neighbour distance* avec l’unité. Supprimer *account for about a quarter* et *disappears only with the angular rule*. Les intervalles des deux ouvertures fixes incluent aussi zéro. Recalculer les cases de morphologie et leurs incertitudes avant de changer les unités dans la figure du manuscrit.
4. **Discussion et conclusion.** Raccourcir le catalogue de tests. Garder la différence des pentes en masse et la comparaison aux 97 comme limites explicites. Au §3.4, écrire que la différence de pente persiste quand tous les satellites sont présents dans Lim. Cette expérience ne permet pas de neutraliser toute la sélection spectroscopique. Conserver le test physique précis du §4.7 sur les catalogues simulés.

### Résumé proposé pour la version resserrée

**Context.** Satellite quenching becomes more common towards the centres of galaxy groups. Compact groups (CGs) bring several galaxies close together in projection and impose an isolation criterion whose aperture depends on group size.

**Aims.** We ask how often low-mass satellites near the brightest group galaxy (BGG) are still forming stars, and how the answer depends on the environment of the compact core.

**Methods.** We identify 110 nearby CGs whose members belong to a single catalogue group with the same BGG. We analyse 50 further CGs with reconstructed membership separately and in combination. We compare satellites with those in 898 ordinary groups, accounting for stellar mass, redshift, estimated halo mass and projected group-centric radius. Our division at $10^{10}\,M_\odot$ is exploratory.

**Results.** Below this mass, 97 of 116 satellites in the fully identified sample are forming stars, compared with about 82 expected from ordinary groups. The quenched fraction is lower by 13.3 ± 6.7 percentage points (95% intervals), or 10.8 ± 6.8 points after accounting for the projected distance to the nearest bright galaxy outside the core. The corresponding deficits in the combined sample are 11.1 ± 6.7 and 8.4 ± 6.7 points. Direct matching on neighbour distance leaves many of the innermost satellites without counterparts and yields a smaller, uncertain deficit. The rise in the quenching contrast with stellar mass seen in fully identified CGs is absent from the reconstructed sample.

**Conclusions.** The excess of star-forming companions relative to the ordinary radial trend comes with little evidence for enhanced specific star formation among active galaxies. A small projected distance to the BGG alone does not establish how long a satellite has been exposed to the inner halo.

### Dernier paragraphe proposé

> In compact groups with an identified host, most low-mass satellites are still forming stars even where the ordinary radial trend predicts a larger passive population. Those still forming stars have specific rates close to those of their ordinary counterparts. A satellite seen near the BGG may be approaching its first pericentre or lie much farther out along the line of sight. Either can limit its past exposure to dense intragroup gas. Applying the same selection to mock catalogues would distinguish these possibilities by comparing true radii first and, at fixed true radius, the time since infall. The observations alone do not require a change in the rate at which satellites lose their gas.

## Reproduction

Depuis la racine du dépôt, avec les données et sorties de cette version présentes, exécuter les commandes suivantes. Le premier calcul relit le catalogue historique Lim–Tempel au chemin par défaut du projet ou via la variable d’environnement LIM_TEMPEL. Sans ce fichier, la ventilation des 97 et le contrôle indépendant des rangs ne sont pas régénérés.

```sh
PYTHONPATH=.:src .venv_clean/bin/python audit/bgg_isolation.py
MPLBACKEND=Agg .venv_clean/bin/python audit/plot_bgg_isolation.py
PYTHONPATH=.:src .venv_clean/bin/python -m pytest -q tests/test_bgg_isolation.py
```

Les [centres](../output/bgg_isolation/centres.csv) couvrent les 160 CG. Les [hôtes mesurés](../output/bgg_isolation/hosts.csv) couvrent les 155 CG et les 898 témoins. Voir aussi la [sélection](../output/bgg_isolation/selection.csv), les [distances](../output/bgg_isolation/distances.csv), les [ajustements](../output/bgg_isolation/fits.csv), les [appariements](../output/bgg_isolation/direct.csv) et les [contrastes en masse et en sSFR](../output/bgg_isolation/interactions.csv). Dans les ajustements, la valeur « d » désigne la métrique en kpc, « paper » la métrique réduite plafonnée. Les colonnes suffixées « _95 » sont des demi-largeurs. Une ligne « within » dans les appariements impose la même tranche de luminosité de BGG.
