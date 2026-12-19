# Groupes compacts, Paper II : analyse physique et propositions

15 décembre 2026. Cette analyse porte sur la version locale de la branche `paper-ii-cores`. Je n'ai modifié ni le manuscrit ni la chaîne d'analyse. Les nouveaux calculs sont dans [exploration/cg_physics](../exploration/cg_physics/README.md).

*Conventions : « CG » désigne un groupe compact, « BGG » la galaxie la plus lumineuse du groupe, « éteint » une galaxie qui ne forme presque plus d'étoiles. Sauf mention contraire, les satellites sont les membres à moins de 3 magnitudes de la BGG, comme dans le papier. Les écarts de fractions sont en points de pourcentage (« points »). Les erreurs sont à 1σ, sauf mention contraire. Les numéros de ligne renvoient à [paper_template.tex](../src/paper_template/paper_template.tex).*

## 1. L'essentiel

Le papier est rigoureux, mais son vrai sujet est devenu le choix des témoins. Sa conclusion est que l'excès de galaxies de type précoce disparaît face à des cœurs de même taille. C'est une leçon de méthode. La physique reste dans la Discussion, au conditionnel.

Les catalogues du dépôt permettent pourtant de répondre aux deux questions que se pose un lecteur : qu'est-ce qu'un groupe compact, et que fait-il à ses galaxies ? J'ai programmé les tests nécessaires. Ils donnent trois réponses.

1. **Un groupe compact est un arrangement passager des satellites d'un groupe ordinaire.** On en trouve 309 parmi 2269 groupes hôtes. En replaçant au hasard les satellites selon leur profil radial moyen, on en attend 297 ± 15.
2. **Cette phase est trop brève pour transformer les galaxies.** Selon un modèle d'orbites, elle dure environ 0,8 Gyr et nous la voyons 0,3 Gyr après son début. L'extinction d'un satellite prend plus de 2 Gyr.
3. **Ses satellites se distinguent par l'isolement du groupe, pas par sa compacité.** À masse stellaire égale, les satellites des cœurs isolés sont moins souvent éteints, de 8 ± 1,5 points. L'écart atteint 11 ± 2 points sous 10¹⁰ M☉. La compacité n'a pas d'effet détectable (+1,5 ± 1,5 point).

Ces trois résultats se tiennent. La compacité change en moins de 1 Gyr. L'environnement à l'échelle de 0,5 à 1 Mpc met 2 à 5 Gyr à changer, le temps de le traverser à 200–300 km/s. Une extinction qui prend plus de 2 Gyr ne peut garder la trace que du second.

La correction la plus urgente touche le résumé : à haute masse, le déficit de formation stellaire des 75 CG n'est pas confirmé par 78 autres groupes compacts (section 3.1).

Je recommande de construire le papier autour de ces trois résultats (section 5). La comparaison actuelle en devient le point de départ. Tout ce que j'ajoute est exploratoire et devra être refait dans la chaîne officielle avant publication.

## 2. Ce qui est solide et qu'il faut garder

- **Les CG sont bien les cœurs de leurs hôtes.** Parmi les 57 CG inclus dans un hôte plus riche, 54 sont exactement la BGG et ses plus proches voisines.
- **L'excès de galaxies E dépend des témoins.** Il passe de +12,4 points face aux quartets ordinaires à +1,5 point face aux cœurs de même taille. J'ai relancé toute la chaîne : elle redonne les mêmes nombres, et les 27 tests passent.
- **Les cœurs témoins sont compacts, mais rarement isolés** : 26 sur 138 passent le critère d'isolement. Le papier le signale sans l'exploiter. C'est pourtant le germe du résultat principal.
- **Le déficit de satellites éteints sous 10¹⁰ M☉ est réel.** Je le retrouve dans d'autres groupes compacts, en spectres (−10,0 ± 4,5 points) et en couleurs (−12,5 ± 3,8).

## 3. À corriger, par ordre d'importance

### 3.1 Le changement de signe à haute masse n'est pas confirmé

*Résumé (l. 225), § 3.4, § 4.2 (l. 471), conclusion 5 (l. 507).*

Au-dessus de 10¹⁰ M☉, les satellites des 75 CG montrent moins souvent une forte émission Hα que des satellites ordinaires comparables. J'ai refait la mesure sur 78 autres groupes compacts : 34 du catalogue HMCG, hors de la limite en volume, et 44 qui passent les mêmes critères sans y figurer. Le déficit n'y est pas.

| Écart CG − satellites ordinaires | Les 75 CG | 78 autres groupes |
|---|---|---|
| Hα fort, ≥ 10¹⁰ M☉ (points) | −11,1 ± 4,4 | +4,1 ± 5,5 |
| log sSFR, ≥ 10¹⁰ M☉ (dex) | −0,17 ± 0,08 | +0,11 ± 0,10 |
| Fraction éteinte, ≥ 10¹⁰ M☉ (points) | +8,5 ± 4,0 | −3,6 ± 5,2 |
| Fraction éteinte, < 10¹⁰ M☉ (points) | −19,0 ± 6,1 | −10,0 ± 4,5 |

La moyenne pondérée des deux jeux n'est pas significative à haute masse (Hα : −5,1 ± 3,5 points). La différence ne vient pas de BGG plus faibles : avec la même limite de luminosité que le papier, les autres groupes donnent encore +7,3 ± 7,7. À basse masse, en revanche, les deux jeux concordent.

**À faire :** ne garder que la basse masse dans le résumé et la conclusion, et présenter la haute masse comme non confirmée. Supprimer l'explication par l'appauvrissement en gaz (l. 471), qui n'a plus d'objet.

![Figure 1](../exploration/cg_physics/figures/fig1_replication.png)

**Figure 1.** Écart entre satellites de CG et satellites ordinaires de mêmes masse, distance projetée, luminosité de BGG et redshift. Disques pleins : les 75 CG. Cercles ouverts : 78 autres groupes compacts à z ≤ 0,045. Barres à 95 %.

### 3.2 Un sSFR plus élevé n'est pas une formation stellaire dopée

*§ 3.4, § 4.2 (l. 469).*

Le contraste de +0,31 dex à basse masse se lit comme une activité renforcée. Ce n'est pas le cas : les satellites de CG qui forment des étoiles sont sur la séquence principale du champ (écart moyen 0,00 ± 0,04 dex). Le contraste vient seulement d'une proportion plus faible de galaxies éteintes. Il faut l'écrire, car les deux lectures mènent à des physiques opposées.

### 3.3 Les 138 cœurs testent l'isolement, pas la compacité

*Résumé, § 4.3 (l. 477).*

Parmi ces cœurs, 114 passent le critère de brillance de surface, mais 26 seulement celui d'isolement. Comparer les CG à ces cœurs revient donc surtout à comparer des cœurs isolés à des cœurs qui ne le sont pas. Le texte dit que la comparaison ne peut pas séparer la géométrie de l'environnement. Un test croisé le peut (section 4.3).

### 3.4 « L'isolement favorise les hôtes pauvres » est incomplet

*Résumé, l. 401, conclusion 4.*

C'est vrai, mais l'effet persiste à richesse égale (−9,0 ± 2,2 points sous 10¹⁰ M☉). De plus, un voisin qui appartient à un autre groupe compte autant qu'un membre de l'hôte. La richesse ne suffit donc pas à décrire ce que l'isolement sélectionne.

### 3.5 Il n'est pas nécessaire d'attendre des simulations

*§ 4.3 (l. 483).*

Le texte réserve la question des alignements fortuits aux catalogues simulés. Les données y répondent déjà en partie, par le test d'abondance (section 4.1) et les vitesses (section 4.2). Les simulations restent utiles pour une autre question : l'origine de l'effet d'isolement.

### 3.6 Des groupes compacts figurent parmi les témoins

*Annexe A (l. 535).*

Le papier dit en annexe que 21 des 138 cœurs satisfont les quatre critères HMCG. Ce sont des groupes compacts selon sa propre définition. Sans les hôtes de ce type, le contraste en galaxies E passe de +1,5 ± 4,0 à +0,1 ± 4,2 points. La conclusion ne change pas, mais il faut le dire dans le texte principal, ou les exclure.

### 3.7 Sous 10¹⁰ M☉, des galaxies passives manquent

*§ 2.4, § 3.4.*

À masse stellaire égale, une galaxie passive est moins lumineuse qu'une galaxie active et sort plus tôt de l'intervalle de 3 magnitudes. Environ un tiers seulement des satellites de basse masse sont au-dessus de la limite de complétude des passives (23/63 pour les CG, 41/123 pour les cœurs). Le biais touche les deux côtés de la même façon, mais les fractions éteintes affichées sont trop basses. Dans la partie complète de l'échantillon élargi, l'effet d'isolement ne disparaît pas (−15,9 ± 4,0 points).

### 3.8 Points plus courts

- **Galaxy Zoo.** Il manque une classe pour 3 % des satellites de CG et 10 % de ceux des cœurs (8/234 contre 43/420 parmi ceux de masse connue, p = 0,001). Onze satellites de cœurs n'ont aucun vote, aucun dans les CG : la récupération par DR7 est incomplète et doit être terminée.
- **Variables du modèle.** La masse de halo du catalogue de Lim se déduit presque entièrement de la luminosité de la BGG (r = −0,96, l. 403) : elle n'ajoute rien. La luminosité et la dispersion de vitesses de la configuration dépendent des galaxies étudiées elles-mêmes. Je propose trois variables plus physiques : la luminosité de la BGG, la distance projetée et le nombre de voisins à moins de 0,5 Mpc.
- **Limite en volume.** Elle n'est pas nécessaire. Le critère r_b ≤ 14,77 place la limite de 3 magnitudes à r = 17,77, la limite spectroscopique du SDSS, à tout redshift. Sans elle, l'échantillon passe de 75 à 190 CG. Il faut alors une limite de masse qui suive le redshift, pour ne pas perdre les passives.
- **Figure 4b.** Le dernier point des CG est à 100 % sans barre d'erreur, parce que le bootstrap ne varie plus quand toutes les galaxies sont éteintes. Utiliser un intervalle binomial.
- **Introduction.** Elle rappelle que les CG paraissent 300 fois trop denses pour leur fraction de spirales (Mamon 1986, l. 234), puis n'y revient jamais. La section 4.6 propose une réponse.

## 4. À ajouter : les résultats nouveaux

L'échantillon élargi compte 2269 groupes hôtes du catalogue Lim–Tempel, avec r_BGG ≤ 14,77, au moins quatre membres à moins de 3 magnitudes et z < 0,09. Les couleurs g−r servent à classer les satellites éteints partout ; elles donnent la même classe que les spectres dans 84 % des cas. Les spectres (MPA-JHU) servent de contrôle à z ≤ 0,045.

### 4.1 Les groupes compacts sont aussi nombreux que le hasard le prévoit

**Test.** Pour chaque hôte, je garde les galaxies, leurs magnitudes et leurs vitesses. Je tire seulement leurs positions : un azimut au hasard et une distance au centre prise dans le profil des hôtes semblables. J'applique ensuite les quatre critères HMCG, avec les voisins des autres groupes.

**Résultat.** 309 configurations observées, 297 ± 15 attendues. L'accord tient aussi par multiplicité : 230, 57, 16, 4 et 2 groupes de quatre à huit galaxies, pour 231, 47, 13, 4 et 1 attendus. Si je garde les distances observées et ne tire que les azimuts, j'en attends 304 ± 10 : les satellites ne sont pas regroupés en paquets. Une population supplémentaire de groupes denses dépasserait difficilement 14 % du total (95 %).

**Objection attendue.** Le profil moyen contient déjà les CG. Si je les en retire, les données dépassent l'attente d'un facteur 1,40. Mais 96 univers fictifs, construits sans groupes compacts particuliers, donnent la même chose (1,30 ± 0,09). L'excès vient du retrait, pas de la nature.

**Sens physique.** Il n'est pas nécessaire d'invoquer une population à part. C'est l'idée de Mamon (1986), vérifiée ici sur des groupes réels avec les critères complets. « Au hasard » ne veut pas dire « en projection seulement » : dans le modèle de la section 4.2, un tiers des satellites sont en réalité à plus de deux fois leur distance projetée. Les autres sont bien dans le cœur du halo.

**À creuser.** Le seul écart apparaît dans les hôtes de quatre membres exactement : 48 observés pour 34 ± 6 attendus. C'est là que de vrais groupes denses et isolés pourraient se cacher. Vu le nombre de tranches testées, ce n'est qu'un indice.

![Figure 2](../exploration/cg_physics/figures/fig2_abondance.png)

**Figure 2.** Nombre d'hôtes contenant une configuration de type Hickson (points rouges) et nombre attendu si les satellites ordinaires sont placés au hasard (bandes grises, ± 1σ).

### 4.2 Une phase courte, vue peu après son début

**Test.** Je place les satellites sur des orbites dans des haloes NFW à l'équilibre. Leurs vitesses sont calées sur les satellites ordinaires seulement. Je cherche ensuite quand chaque hôte passe les critères HMCG.

**Résultat.** Sans aucun réglage sur les CG, le modèle en prédit 277 (309 observés) et un écart de vitesse médian à la BGG de 162 km/s (170 observés). La phase compacte dure 0,76 Gyr (intervalle à 68 % : 0,27–1,84) et nous la voyons 0,33 Gyr après son début (0,07–1,13).

**Sens physique.** Un satellite attend 2 à 4 Gyr dans un groupe avant de s'éteindre, puis s'éteint en moins de 0,8 Gyr ([Wetzel et al. 2013](https://arxiv.org/abs/1206.3571)). Fusionner avec la BGG prend typiquement 3,5 Gyr pour une paire de masses comparables, selon la formule de [Kitzbichler & White (2008)](https://arxiv.org/abs/0804.1965). La phase compacte est donc trop courte pour produire des galaxies éteintes ou elliptiques. Même en cumulant les passages répétés, le surcroît de temps passé en phase compacte n'est que de 0,9 Gyr sur les 4 derniers.

On peut ainsi transformer un résultat nul en mesure. Avec une exposition prudente de 0,6 Gyr et à richesse égale, la phase compacte éteint au plus 7 % des satellites encore actifs par Gyr, en plus du rythme ordinaire. Elle transforme au plus 13 % des autres galaxies en E par Gyr. Sans fixer la richesse, ces limites (95 %) montent à 18 % et 23 %.

**Dans le papier.** La figure 5 du manuscrit devient une lecture d'horloges : Hα réagit en 10 Myr et peut suivre la phase compacte, alors que Dₙ4000 et la morphologie ne le peuvent pas.

**Limite.** Le halo est statique, sans friction dynamique, fusion ni chute de nouvelles galaxies. Selon les hypothèses, le modèle prédit de 218 à 415 CG, mais la durée bouge peu (0,52 à 0,72 Gyr avant recalage des vitesses). Elle rejoint la durée de vie d'environ 1 Gyr trouvée dans les simulations ([Hickson 1997](https://ned.ipac.caltech.edu/level5/Sept01/Hickson/Hickson7.html)).

![Figure 3](../exploration/cg_physics/figures/fig3_horloges.png)

**Figure 3.** Durée de la phase compacte selon le modèle d'orbites, comparée aux temps de transformation et à la mémoire des traceurs. Barres : intervalles à 68 % ou fourchettes publiées.

### 4.3 C'est l'isolement qui compte, pas la compacité

**Test.** Je prends le quartet central de chaque hôte (la BGG et ses trois plus proches voisines). Je note s'il est compact (brillance de surface ≤ 26,33) et s'il est isolé (aucune voisine brillante à moins de trois rayons). Les quatre combinaisons existent en nombre suffisant : 1148 hôtes ni compacts ni isolés, 596 compacts seulement, 293 isolés seulement, 232 les deux.

| Satellites éteints, < 10¹⁰ M☉ (couleurs) | Cœur non isolé | Cœur isolé |
|---|---|---|
| Cœur lâche | 27 % (1207 galaxies) | 18 % (368) |
| Cœur compact | 37 % (316) | 23 % (202) |

Les cœurs compacts ont des satellites plus proches du centre, donc plus souvent éteints. Je compare donc à masse, distance projetée, luminosité de BGG et redshift fixés, puis en fixant aussi la richesse de l'hôte.

| Effet sur la fraction éteinte (points) | Compact | Compact, richesse fixée | Isolé | Isolé, richesse fixée |
|---|---|---|---|---|
| Quartet, toutes masses (1) | +1,5 ± 1,5 | −0,9 ± 1,6 | **−7,9 ± 1,5** | **−5,2 ± 1,6** |
| Quartet, < 10¹⁰ M☉, couleurs | +2,8 ± 2,3 | +0,8 ± 2,4 | **−10,8 ± 2,0** | **−9,0 ± 2,2** |
| Quartet, < 10¹⁰ M☉, spectres | −0,4 ± 2,7 | −2,6 ± 2,8 | **−9,7 ± 2,4** | **−7,8 ± 2,6** |
| Membres faibles (2), couleurs | +6,8 ± 1,9 | +3,0 ± 2,0 | −6,7 ± 2,2 | −4,7 ± 2,2 |
| Membres faibles (2), spectres | +10,4 ± 2,9 | +4,9 ± 3,1 | −6,1 ± 3,2 | −3,7 ± 3,2 |

*(1) En couleur, pour les satellites assez massifs pour rester dans l'échantillon même s'ils étaient passifs. (2) Membres à plus de 3 magnitudes sous la BGG, de moins de 10¹⁰ M☉ et à moins de 300 kpc. Ces galaxies ne servent nulle part ailleurs.*

**Ce que cela veut dire.** Face à des galaxies du champ de mêmes masse et redshift, les satellites de basse masse des cœurs non isolés montrent un excès de galaxies éteintes de 15 ± 1 points. Dans les cœurs isolés, il n'est que de 7 ± 2 points (en spectres : 15 ± 1,5 et 5 ± 2). Un groupe isolé a donc éteint deux à trois fois moins de ses satellites.

**L'effet est robuste.** Il existe pour les cœurs compacts (−17,5 ± 4,3) comme pour les cœurs lâches (−7,0 ± 2,5), dans les 764 hôtes du papier (−9,6 ± 3,4) et dans les autres (−10,9 ± 2,5). Là où les passives sont complètes, il se voit à z ≤ 0,045 (−9,4 ± 2,0) et au-delà (−5,4 ± 2,3). Il garde le même signe pour des rayons d'isolement de deux à cinq fois celui du groupe (−5 à −11 points). Les galaxies d'arrière-plan n'ont aucun effet (figure 4c). Un second programme, écrit à part avec une autre coupure en couleur, donne −11,1 ± 2,2.

**D'autres galaxies le confirment en partie.** Chez les membres faibles, l'isolement joue dans le même sens, avec une amplitude plus petite. La compacité y compte aussi, mais deux fois moins à richesse égale : les cœurs compacts vivent dans des hôtes plus riches.

**Il paraît plus fort dans les petits groupes.** Voici l'effet de l'isolement sur tous les membres de moins de 10¹⁰ M☉, à moins de 300 kpc, là où les passives sont complètes :

| Luminosité de la BGG | Richesse médiane | Couleurs | Spectres |
|---|---|---|---|
| Brillante (M_r < −22,4) | 10 | −6,3 ± 3,9 | −4,3 ± 5,5 |
| Moyenne | 6 | −17,4 ± 4,7 | −17,9 ± 5,2 |
| Peu lumineuse (M_r > −21,8) | 4 | −23,5 ± 4,4 | −19,6 ± 4,6 |

La tendance atteint 2,9σ en couleurs et 2σ en spectres. Je l'ai trouvée en cours de route, et la comparaison directe entre CG et groupes ordinaires ne la montre pas (−7 ± 5, −16 ± 4 et −6 ± 5 points, des BGG brillantes aux plus faibles). C'est donc un indice à confirmer. Il compte pour le papier, car la limite en volume (M_r ≤ −21,81) écarte justement les petits groupes.

**Les CG suivent la même règle.** Leurs satellites de basse masse sont éteints aussi souvent que ceux des cœurs isolés mais lâches (écart +2,1 ± 4,3 points). Être compact en plus d'être isolé ne change rien.

**Et la morphologie ?** La fraction de galaxies E augmente avec la compacité (+5,1 ± 2,2 points) et baisse avec l'isolement (−5,7 ± 2,0). Les deux effets disparaissent à richesse égale (+1,2 ± 2,3 et −2,2 ± 2,1). C'est compatible avec le Paper III, qui trouve −5,8 points pour l'isolement, avec un large intervalle [−14,4 ; +2,7].

![Figure 4](../exploration/cg_physics/figures/fig4_isolement.png)

**Figure 4.** (a) Effet d'être compact et d'être isolé, à masse, distance, luminosité de BGG et redshift fixés. (b) Fraction éteinte selon le nombre de voisins brillants à moins de 1 Mpc. (c) Effet des voisins du même hôte, d'un autre groupe et de l'arrière-plan. (d) Les deux effets selon la luminosité de la BGG, pour les membres de moins de 10¹⁰ M☉. Symboles pleins : couleurs ; ouverts : spectres (c, d). Barres à 95 % (a, c, d) et à 1σ (b).

### 4.4 D'où vient l'effet d'isolement ?

C'est la question la plus intéressante pour la suite. J'ai testé cinq explications.

| Explication | Test | Verdict |
|---|---|---|
| Faux membres, vus en projection | Il faudrait 60 % de galaxies du champ en plus parmi les satellites des cœurs isolés. On y en attend 6 %, deux fois moins que dans les autres cœurs | Écarté |
| Halo moins massif | À luminosité de BGG égale, la dispersion de vitesses des hôtes isolés est la même (−0,02 ± 0,03 dex) | Explique 1 à 4 points sur 11 |
| Voisinage d'un amas | Je retire les hôtes à moins de 5 Mpc d'un groupe de plus de 10^13,5 M☉ | Écarté : l'effet reste de −10,1 ± 2,5 points |
| Environnement plus vide | Entre 1 et 3 Mpc, 32 % de voisines de basse masse en moins, et moins souvent rouges (−5,2 ± 1,2 points ; arrière-plan : −0,9 ± 1,4) | Indice réel, mais partiel |
| Assemblage plus tardif | Écart de magnitude presque identique à richesse égale ; BGG à peine plus bleue (−0,014 ± 0,004 mag) | Non tranché |

**La masse du halo ne suffit pas.** Parmi les hôtes sans autre membre à moins de 1 Mpc, la dispersion de vitesses est presque la même avec ou sans voisin d'un autre groupe (163 ± 5 et 153 ± 7 km/s). La fraction éteinte, elle, passe de 34 ± 4 % à 19 ± 2 %. L'estimation « 1 à 4 points » suppose que la fraction éteinte suit la masse du halo comme elle suit la richesse.

**Ce n'est pas qu'une affaire d'arrivées récentes.** L'effet est le même chez les satellites lents et rapides (−15 ± 3 et −14 ± 3 points en couleurs). La vitesse projetée ne date toutefois l'arrivée que grossièrement.

**L'environnement diffère au-delà du groupe.** Les cœurs isolés vivent dans des régions plus vides jusqu'à 5 Mpc au moins. Autour des cœurs lâches, les galaxies voisines sont elles-mêmes moins souvent rouges ; autour des cœurs compacts, ce n'est pas établi. Mais tenir compte du nombre de voisines entre 1 et 3 Mpc ne réduit pas l'effet sur les satellites (−10,6 ± 2,1).

Ce lien à grande distance est connu sous le nom de conformité galactique ([Kauffmann et al. 2013](https://arxiv.org/abs/1209.3306)). Sa portée est discutée, parce que quelques amas massifs peuvent le produire ([Sin et al. 2017](https://arxiv.org/abs/1702.08460)). Ici, retirer leur voisinage ne change rien.

**Hypothèse à tester.** Les satellites des cœurs isolés auraient passé moins de temps dans un halo massif, soit parce que l'hôte s'est assemblé tard, soit parce que ses satellites arrivent directement du champ. La dépendance en luminosité de BGG irait dans ce sens : un grand halo éteint ses satellites quel que soit son voisinage, alors que dans un petit groupe leur passé compte davantage. Les modèles semi-analytiques vont aussi dans ce sens. La plupart des CG s'y assemblent tard ([Díaz-Giménez et al. 2021](https://arxiv.org/abs/2103.00036)). Ceux-là sont de préférence des groupes non inclus dans un plus grand ([Taverna et al. 2023](https://arxiv.org/abs/2311.06721)), et leurs étoiles se forment plus tard ([Zandivarez et al. 2023](https://arxiv.org/abs/2309.16764)).

**Réserve.** Un voisin « d'un autre groupe » peut être un fragment du même halo, mal séparé par l'algorithme de groupes. Seules des simulations permettront de le savoir.

### 4.5 L'extinction suit le halo, les marées suivent le voisin proche

**L'extinction.** Parmi tous les rayons essayés, de 0,1 à 3 Mpc, c'est le nombre de voisins à moins de 0,5 Mpc qui prédit le mieux l'extinction d'un satellite de basse masse. C'est la taille du halo. À l'échelle d'un CG, vers 0,1 Mpc, ce nombre n'apprend rien. Cœurs compacts et cœurs lâches suivent la même relation (figure 4b).

**Les marées.** Une galaxie active avec une voisine à moins de 30 kpc forme 1,5 fois plus d'étoiles que la normale (+0,17 ± 0,04 dex). L'effet tombe à +0,060 ± 0,025 dex entre 30 et 60 kpc, puis s'annule. Notre méthode sait donc détecter une interaction quand il y en a une.

**Pourquoi les CG n'en montrent pas.** Dans les 75 CG, un satellite sur cinq a une voisine à moins de 30 kpc en projection. Le modèle d'orbites en prédit 14 % en projection, mais 3 % seulement dans l'espace. L'excès moyen attendu n'est que de 0,02 dex, indétectable. Le cliché du groupe compact plein d'interactions vient surtout de la projection.

**Limite.** Ces 3 % sont une borne basse : le modèle ignore les sous-structures. Dans le cône simulé du Paper III, les paires lentes sont plus souvent réelles.

![Figure 5](../exploration/cg_physics/figures/fig5_echelles.png)

**Figure 5.** (a) Capacité du nombre de voisins à prédire l'extinction, selon le rayon où on les compte ; bandes : tailles à 68 % des CG et des haloes hôtes. (b) Excès de formation stellaire selon la distance du plus proche voisin, barres à 95 %. (c) Distance du plus proche voisin dans les CG, en projection et dans l'espace.

### 4.6 Une réponse à l'énigme de densité de 1986

J'ai calculé la densité apparente de la même façon pour tous les objets, comme si chaque configuration était sphérique. Les CG ont 54 ± 3 % de satellites E. Les quartets ordinaires de même densité apparente en ont 54 ± 3 %. Les CG ne s'écartent donc pas de la relation des groupes ordinaires. L'énigme tient sans doute à la comparaison de densités mesurées à des échelles différentes.

![Figure 6](../exploration/cg_physics/figures/fig6_densite.png)

**Figure 6.** Fraction de satellites E selon la densité apparente. Les deux points colorés sont légèrement décalés en abscisse pour la lisibilité.

## 5. À améliorer : le récit

### 5.1 Titre et question

Le titre actuel pose une bonne question, mais le papier n'y répond pas. Proposition :

> **Compact groups as a short-lived phase of ordinary groups: isolation, not compactness, marks their satellites**

### 5.2 Plan proposé, dans la limite de 12 + 8 pages

| Section | Contenu | Figures | Pages |
|---|---|---|---|
| 1. Introduction | Les deux questions ; l'idée de Mamon (1986) et ce qu'en disent les modèles | – | 1 |
| 2. Données | Version resserrée de la section actuelle | Fig. 1 actuelle | 2 |
| 3. D'où viennent les CG ? | Identité avec les cœurs, test d'abondance | Rapport, fig. 2 | 1,25 |
| 4. Combien de temps durent-ils ? | Orbites, horloges, taux limites | Rapport, fig. 3 | 1,5 |
| 5. Compacité ou isolement ? | Contraste actuel en E, puis test croisé | Fig. 2 actuelle ; rapport, fig. 4 | 2,25 |
| 6. Quelle échelle agit ? | Halo, marées | Rapport, fig. 5 | 1,25 |
| 7. Discussion | Origine de l'isolement, modèles, densité | – | 1 |
| 8. Conclusions et références | | – | 1,75 |

### 5.3 Ce qui peut quitter le texte principal

- **Les 39 contrastes secondaires et les 14 interactions** : une phrase dans le texte, les tableaux en annexe.
- **Les groupes entiers ou inclus** (§ 3.5 et 4.4) : la section dit elle-même qu'elle ne conclut pas. Le test croisé traite mieux la même question.
- **L'effet de la multiplicité** (fin du § 3.2) : 21 groupes riches ne permettent pas de conclure. Annexe.
- **Les 150 sélections de cœurs** : une phrase et un renvoi.

### 5.4 Résumé proposé (en anglais, provisoire)

> **Context.** Compact groups look like ideal places for galaxies to interact and stop forming stars, yet most of them lie inside ordinary groups.
> **Aims.** We ask whether compact groups are a distinct population, and which of their two defining criteria, compactness or isolation, is linked to the properties of their satellites.
> **Methods.** We search 2269 SDSS host groups for configurations that meet the Hickson criteria and compare their number with random draws from the radial profile of ordinary satellites. We follow satellites along orbits in equilibrium haloes. We then compare satellites at fixed stellar mass, redshift, projected radius, and luminosity of the brightest galaxy in cores that are compact, isolated, both, or neither.
> **Results.** We find 309 compact configurations where random draws predict 297 ± 15. In the orbit model, a compact phase lasts 0.8 Gyr and is observed 0.3 Gyr after it starts, less than the 2–4 Gyr that satellites spend in a group before quenching. The early-type excess of 75 compact groups falls from +12.4 points against ordinary quartets to +1.5 points against cores of similar size. Compactness has no detectable link with the quenched fraction (+1.5 ± 1.5 points), whereas satellites of isolated cores are less often quenched (−7.9 ± 1.5 points, and −10.8 ± 2.0 points below 10¹⁰ M☉), whether or not the core is compact. Relative to field galaxies of the same mass, isolated cores have quenched two to three times fewer of their low-mass satellites. The quenched fraction follows the number of bright neighbours within about 0.5 Mpc, including those of other groups. Star formation is enhanced only in galaxies with a neighbour within about 60 kpc.
> **Conclusions.** Compact groups are the short-lived, dense tail of ordinary groups. What sets their satellites apart is the isolation of the group, not its compactness.

## 6. Limites et pistes fermées

**Limites**

- **Tout est exploratoire.** J'ai mené une quarantaine de séries de tests. L'effet d'isolement (5σ) survit à une correction pour une centaine d'essais ; les effets plus faibles, non.
- **Sous 10¹⁰ M☉ et au-delà de z = 0,045, l'isolement ne montre rien** (−1,0 ± 3,0 points). La plupart des passives de cette masse y sont trop faibles pour être retenues. L'effet réapparaît aux masses où elles sont complètes.
- **Couleurs et spectres divergent sur un point.** Sous 10¹⁰ M☉, les groupes de type CG absents du catalogue HMCG montrent moins de satellites éteints en couleurs (−19,9 ± 5,4 points, 69 galaxies) mais pas en spectres (−0,5 ± 7,5, 43 galaxies). Les CG du catalogue, eux, montrent le déficit dans les deux cas.
- **Le modèle d'orbites est simple** (section 4.2).
- **Comparaison aux simulations.** Dans les modèles semi-analytiques, 35 à 50 % des CG sont réellement denses ([Díaz-Giménez et al. 2020](https://arxiv.org/abs/1911.12888)). Environ la moitié sont des structures denses incluses dans un plus grand groupe, un tiers des alignements fortuits, et 10 % des groupes denses isolés ([Taverna et al. 2022](https://arxiv.org/abs/2201.08358)). C'est compatible avec des cœurs de halo ordinaires, mais le papier devra le discuter.

**Piste ouverte : la vallée verte.** Les satellites de CG sont moins souvent en transition entre formation stellaire et extinction : 12 % contre 17 %, avec le même signe dans trois échantillons disjoints (3,5σ au total). Soit moins de galaxies s'y éteignent en ce moment, soit elles traversent cette phase plus vite. Les galaxies post-sursaut ne tranchent pas : aucune sur 222, pour une seule attendue. Je ne l'ai pas creusé.

**Pistes fermées**

- **Densité locale et morphologie** : un signal dans Galaxy Zoo, absent des deux autres classifications. Abandonné.
- **Sous-groupes froids et liés** : les vitesses dans les CG sont celles des satellites ordinaires à même distance (+0,008 ± 0,018 dex).
- **Cœur compact avec un seul voisin extérieur**, piste du Paper III : +6,0 ± 6,2 points en galaxies E. Non confirmé.

## 7. Suite proposée

1. **Choisir le récit, et la frontière avec le Paper III.** Celui-ci traite déjà l'isolement et la morphologie en partant du groupe hôte. L'extinction peut aller dans l'un ou dans l'autre, pas dans les deux. Je la mettrais dans le Paper II.
2. **Faire les corrections de la section 3.** Elles valent quel que soit le récit retenu.
3. **Porter les trois résultats dans `src/cores`**, avec leurs tests. Aucune donnée nouvelle n'est nécessaire : le catalogue parent et les couleurs sont déjà sur la machine.
4. **Compléter les spectres et Galaxy Zoo** pour les 115 CG hors de la limite en volume. Il faut un téléchargement, donc un accord préalable.
5. **Tester l'origine de l'isolement** dans le cône simulé du Paper III : à masse de halo égale, les cœurs isolés sont-ils plus jeunes, et leurs satellites arrivés plus tard ?
6. **Inscrire la prédiction dans le Paper IV** avant d'ouvrir les données DESI. Son test (ii) compare déjà voisins intérieurs et extérieurs pour la morphologie. Il suffit d'y ajouter la fraction éteinte sous 10¹⁰ M☉. Prédiction : environ −10 points dans les cœurs isolés, aucun effet de la compacité à richesse égale.

## Annexe A. Journal des analyses

Tous les tests sont listés, y compris les nuls et les pistes abandonnées. Les scripts sont dans [scripts](../exploration/cg_physics/scripts), leurs sorties dans [logs](../exploration/cg_physics/logs).

**Vérification du papier**

| Question | Résultat | Script |
|---|---|---|
| La chaîne officielle redonne-t-elle les mêmes nombres ? | Oui, à l'identique ; 27 tests passent | `src/cores/run.py` |
| Que devient le contraste sans les témoins de type CG ? | E : +0,1 ± 4,2 au lieu de +1,5 ± 4,0. Éteints : −2,0 ± 3,8 au lieu de −2,1 ± 3,6 | `p20_quick` |
| Les classes Galaxy Zoo manquent-elles également des deux côtés ? | Non : 8/234 (CG) et 43/420 (cœurs), p = 0,0013 | `p20_quick`, `p21_chk` |
| Les passives sont-elles complètes sous 10¹⁰ M☉ ? | Non : 23/63 (CG) et 41/123 (cœurs) au-dessus de la limite | `p12_completeness`, `p12b` |
| Le déficit à basse masse tient-il avec tous les membres plus lumineux que M_r = −18,81 ? | Oui : −0,83 ± 0,37 en log-cotes, +0,23 ± 0,09 dex en sSFR | `p8d_mass` |
| La richesse porte-t-elle ce déficit ? | En grande partie entre les 75 CG et les 138 cœurs : −0,83 ± 0,35 en log-cotes devient −0,24 ± 0,37 à richesse fixée. L'échantillon élargi tranche mieux (section 4.3) | `p8e_host` |
| Les cœurs isolés du papier ressemblent-ils aux CG ? | Oui : 8/32 et 12/63 éteints sous 10¹⁰ M☉, contre 37/91 dans les cœurs non isolés | `p33_paper` |

**Abondance et orbites**

| Question | Résultat | Script |
|---|---|---|
| Combien de CG dans les 764 hôtes du papier ? | 112 observés, 104,0 ± 9,9 attendus | `p1c_expected` |
| Et dans les 2269 hôtes ? | 309 observés, 297,0 ± 15,3 attendus ; azimuts seuls : 304,2 ± 9,6 | `p14_abund` |
| Le test est-il circulaire ? | Non : rapport 0,994 ± 0,050 dans les univers fictifs, 1,04 observé | `p1e_null`, `p14b_null` |
| Le choix du profil compte-t-il ? | Non : de 103 à 104 attendus selon quatre variantes | `p1d_robust` |
| Les hypothèses du modèle d'orbites comptent-elles ? | De 218 à 415 CG prédits, durées de 0,52 à 0,72 Gyr (neuf variantes) | `p2c_orbit`, `p19_orbvar` |
| Et après recalage des vitesses sur les satellites ordinaires ? | 277 CG, durée 0,76 Gyr, âge 0,33 Gyr | `p27_vscale` |
| Les CG contiennent-ils un sous-groupe froid ? | Non : +0,008 ± 0,018 dex (309 hôtes) et −0,037 ± 0,042 (les 75). Un système lié donnerait environ −0,10 | `p26_dv`, `p26b_dv` |

**Une loi unique, puis la densité locale**

| Question | Résultat | Script |
|---|---|---|
| La loi radiale des satellites ordinaires prédit-elle les CG ? | Éteints : oui (résidu +0,3 [−5,9 ; +5,9]). E : résidu +5,6 [+0,3 ; +12,2], absent de DS18 (+3,8) et de Sérsic (+1,4) | `p9_law`, `p9b_law` |
| La densité locale fixe-t-elle la morphologie ? | Galaxy Zoo : 3,8σ. DS18 : 0,7σ. Sérsic : −0,2σ. Abandonné | `p10_local`, `p10b_check`, `p10c_check`, `p10d_placebo` |
| Quelle part des galaxies actives du champ est éteinte, sous 10¹⁰ M☉ ? | 0,08 (CG), 0,29 (cœurs), 0,32 (satellites ordinaires à moins de 150 kpc) | `p5_eff`, `p5b_eff` |
| Les CG suivent-ils la relation entre densité et morphologie ? | Oui : 54 ± 3 % de E, comme les quartets ordinaires de même densité | `p20_quick` |

**Réplication sur d'autres groupes**

| Question | Résultat | Script |
|---|---|---|
| Les 38 groupes de type CG des 764 hôtes montrent-ils la dépendance en masse ? | Non : pente de sSFR +0,02 ± 0,11, contre −0,29 ± 0,09 pour les 75 | `p11_repl` |
| Le déficit à basse masse existe-t-il en couleurs ? | Oui : −12,5 ± 3,8 points (205 groupes) | `p13_ext`, `p15_low` |
| Et en spectres ? | −7,1 ± 4,5 avec les masses de Lim, −10,0 ± 4,5 avec celles du MPA | `p15b_spec`, `p39_highmass` |
| Le déficit à haute masse existe-t-il ? | Non : Hα +4,1 ± 5,5, et +7,3 ± 7,7 à luminosité de BGG comparable | `p39_highmass` |
| La formation stellaire est-elle dopée ? | Non : 0,000 ± 0,038 dex par rapport à la séquence principale (51 satellites) | `p6_ms` |

**Compacité ou isolement**

| Question | Résultat | Script |
|---|---|---|
| Lequel des deux critères compte ? | L'isolement (tableaux de la section 4.3) | `p17_2x2`, `p18_scale` |
| L'effet tient-il dans les sous-échantillons ? | Toujours négatif, de −1,0 ± 3,0 à −16,0 ± 3,9 points | `p25_stress` |
| Un programme indépendant le retrouve-t-il ? | Oui : −11,1 ± 2,2 | `check_independent` |
| Les CG diffèrent-ils des cœurs isolés lâches ? | Non : +2,1 ± 4,3 (couleurs), +2,7 ± 5,1 (spectres) | `p32_scale` |
| Quels voisins comptent (log-cotes par dex) ? | Même hôte +0,80 ± 0,25, autre groupe +0,77 ± 0,21, arrière-plan −0,10 ± 0,27 | `p30_inout`, `p31_closure` |
| Pourquoi l'effet disparaît-il au-delà de z = 0,045 ? | Les passives de basse masse manquent | `p37_redshift` |
| D'autres galaxies le confirment-elles ? | En partie (section 4.3) | `p8c_faint`, `p40_faint` |
| L'effet dépend-il de la BGG ? | Indice à 2,9σ en couleurs et 2σ en spectres, non retrouvé dans les CG seuls | `p40_faint`, `p42_bggcg` |
| Quel est l'excès sur le champ, sous 10¹⁰ M☉ ? | +15,4 ± 1,1 (non isolés) et +7,0 ± 1,6 (isolés) ; spectres : +14,7 ± 1,5 et +5,3 ± 1,9 | `p41_interlopers` |
| Isolement et compacité changent-ils la formation stellaire des galaxies actives ? | Non : +0,025 ± 0,021 et +0,020 ± 0,026 dex. Au-dessus de 10¹⁰ M☉, les cœurs compacts donnent +0,122 ± 0,041 dex, non creusé | `p22_fast` |

**Origine de l'isolement**

| Question | Résultat | Script |
|---|---|---|
| Des faux membres expliquent-ils l'effet ? | Non : 60 % nécessaires, 6 % attendus, et des vitesses identiques (−2 ± 4 % de galaxies projetées en plus) | `p41_interlopers` |
| Les satellites rapides portent-ils l'effet ? | Non : −15,1 ± 2,8 (lents) et −13,5 ± 2,6 (rapides) en couleurs, −11,2 ± 3,5 et −15,4 ± 3,1 en spectres | `p41_interlopers` |
| Les halos isolés sont-ils moins massifs ? | À peine : dispersion −0,018 ± 0,025 dex, ou −0,049 ± 0,023 à moins de 500 kpc | `p29_halo` |
| De combien la richesse change-t-elle la fraction éteinte ? | +24,7 ± 5,2 points par dex, à luminosité de BGG fixée | `p35_why_iso` |
| Les hôtes isolés se sont-ils assemblés plus tard ? | Écart de magnitude +0,046 ± 0,028 à richesse fixée ; BGG plus bleue de 0,014 ± 0,004 mag | `p35_why_iso` |
| Leur environnement est-il différent ? | 32 % de voisines de basse masse en moins entre 1 et 3 Mpc, 22 % entre 3 et 5 Mpc | `p36_surround` |
| Des amas voisins expliquent-ils l'effet ? | Non : −10,1 ± 2,5 sans eux | `p38_clusters` |

**Échelle, marées et temps**

| Question | Résultat | Script |
|---|---|---|
| À quel rayon les voisins prédisent-ils l'extinction ? | Maximum à 500 kpc, en couleurs comme en spectres | `p32_scale` |
| Jusqu'où les marées agissent-elles ? | +0,175 ± 0,044 dex à moins de 30 kpc, +0,060 ± 0,025 entre 30 et 60, +0,018 ± 0,019 entre 60 et 100 | `p23_pairs` |
| Les voisins proches le sont-ils vraiment ? | Distance médiane 77 kpc en projection, 154 kpc dans l'espace (modèle) | `p24_enc` |
| Quel taux maximal de transformation ? | Section 4.2 | `p28_rates` |
| En combien de temps les CG fusionnent-ils ? | 3,5 Gyr (1,5–6,4) pour une paire majeure avec la BGG | `p34_misc` |
| Y a-t-il des galaxies post-sursaut ? | 0/222 (CG), 3/389 (cœurs), 12/2420 (ordinaires) | `p20_quick` |
| Et des galaxies en transition ? | Déficit en log-cotes de −0,64 ± 0,24 (les 75), −0,73 ± 0,37 (autres HMCG) et −0,37 ± 0,26 (autres groupes de type CG) | `p21_chk` |

## Annexe B. Reproduire

Depuis la racine du dépôt :

```bash
bash exploration/cg_physics/run_main.sh
```

La commande reconstruit en dix minutes environ tous les nombres (`results.json`) et toutes les figures à partir des catalogues. Le catalogue parent est lu dans `CG_Gals_old` ; la variable `LIM_TEMPEL` permet d'indiquer un autre chemin. Les premières explorations se relancent ensuite avec `run_probes.sh`, en dix minutes également. Les fichiers intermédiaires (environ 3 Go) vont dans `work/`, que git ignore.
