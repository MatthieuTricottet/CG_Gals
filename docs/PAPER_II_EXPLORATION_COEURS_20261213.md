# Papier II · Base de travail pour une version « CG et cœurs de groupes »

**Exploration SDSS des 12 et 13 décembre 2026.** Document de reprise pour une future branche de `CG_Gals`. Le I est publié. Les choix ci-dessous restent ouverts pour les II, III et IV.

**Question centrale.** Les satellites de groupes compacts ont-ils des propriétés distinctes de celles des satellites des régions centrales de groupes ordinaires de même compacité ? La réponse dépend-elle du fait que le CG constitue tout son hôte ou seulement une partie ?

**Point de départ proposé.** Une seule comparaison dans les figures principales, 75 CG entiers contre 138 cœurs ordinaires. Une figure d’ouverture explique le passage du 4C large aux cœurs resserrés. Une section séparée traite l’isolement. Le disque à 200 kpc vérifie ce qui change si l’on sélectionne des satellites à rayon fixé.

**Résultat à expliquer.** Sur les mêmes 75 CG, l’excès ajusté de satellites de classe E passe de **+12,4 à +1,5 point** quand on resserre le témoin. En tenant aussi compte de la richesse et de la masse de l’hôte, il passe de **+12,3 à +7,5 points**. L’équivalence des populations et l’effet propre de la compacité restent à établir.

[Choix à trancher](#choix) · [Sélection et témoins](#selection) · [Résultats](#resultats) · [Isolement](#isolement) · [Plan de reprise](#reprise) · [Contrôle exécutable](#controle)

<a id="choix"></a>

## 1. Décisions à prendre avant de rédiger

| Question | Option de travail | Ce qui ferait changer de choix |
|---|---|---|
| Que compare-t-on ? | Toutes les galaxies mesurées des configurations, en distinguant BGG et satellites. Résultat principal sur les satellites. | Pour une question purement radiale, privilégier les satellites à 200 kpc des deux côtés. |
| Faut-il garder quatre membres ? | Inclure les CG5 et CG6. Équilibrer la multiplicité locale dans les tranches de taille pour rendre les configurations comparables. | Garder les seuls quartets comme vérification de continuité avec le I. |
| Quels témoins afficher ? | 4B uniquement pour justifier le choix initial. 4C étendu pour montrer le rôle de la sélection. Puis un seul témoin principal. | Faire intervenir les groupes ordinaires entiers de 4 à 6 membres dans la section sur l’isolement. |
| Quel ajustement privilégier ? | Afficher côte à côte le modèle du II et le modèle incluant le contexte de l’hôte. | Documenter le recouvrement en richesse avant de choisir celui qui porte la conclusion. |
| Que signifie isolé ? | Le CG est l’intégralité de son hôte Lim–Tempel. | Tester aussi l’absence de tout autre membre dans les trois magnitudes. Ce choix double le nombre de CG dits isolés. |

<a id="selection"></a>

## 2. Reconstruire les populations

### 2.1 Du catalogue HMCG aux 75 CG

- Repartir de [la table D.1](../results/referee_tests_20261117/inputs/EugeTableD1.dat) et [des identifiants des membres](../results/referee_tests_20261117/inputs/gal_in_SDSSCG18_ObjID.dat). Conserver uniquement `flag == 0`. Rejeter le groupe entier si un membre manque dans Lim–Tempel. Conserver la multiplicité du catalogue.
- Sur 462 HMCG, 406 sans alerte, 294 entièrement identifiés, 108 dans le volume du I (474 galaxies), 84 dans un seul hôte (362 galaxies, 82 hôtes), 77 avec la même BGG, 75 avec tous les membres à ΔMᵣ ≤ 3 de cette BGG. Les 75 occupent 75 hôtes distincts.
- Les hôtes de contrôle doivent avoir au moins quatre membres éligibles dans l’hôte entier. Écarter Lim 3688 comme dans le II. Le contrôle par identifiants des hôtes du I se fait avec [PC_Gals.csv](../data/PC_Gals.csv).
- Conserver les limites machine du I. Sur les CG, appliquer `0.005 < z_BGG < 0.04523611624766476` et `max(M_BGG, M_plus_faible − 3) < −21.80843402307318`. Pour le parent, bornes inclusives sur la BGG et au moins trois satellites à ΔMᵣ ≤ 3. Le redshift de chaque satellite ne sert pas de coupe individuelle.
- La grille de 200 redshifts en progression géométrique du I donne le même optimum après extension. La recherche fine à z ≈ 0,045335 ajoute un seul groupe et trois satellites à 200 kpc au stade des 77 centrés. Les arrondis 0,0452 et −21,81 conservent les 108 CG mais retirent quatre hôtes parents et neuf satellites témoins à 200 kpc.
- L’identification intégrale parmi les groupes sans alerte atteint 80 % des quartets, 56 % des quintettes et 55 % des sextettes. Documenter cette perte avant de généraliser aux CG riches.

| Membres catalogués | Dans le volume | Un seul hôte | Même BGG | Sélection finale | Satellites finaux |
|---|---:|---:|---:|---:|---:|
| 4 | 78 | 62 | 56 | 54 | 162 |
| 5 | 21 | 18 | 17 | 17 | 68 |
| 6 | 7 | 4 | 4 | 4 | 20 |
| 7 ou 8 | 2 | 0 | 0 | 0 | 0 |
| **Total** | **108** | **84** | **77** | **75** | **250** |

### 2.2 Pourquoi sortir 4B après l’ouverture

Avant toute exclusion des hôtes témoins, reconstruire dans chaque hôte deux listes de longueur N. Comparer les ensembles complets d’`objid` avec le CG. Prendre soit les N galaxies éligibles les plus brillantes, soit la BGG et les N−1 satellites éligibles les plus proches en projection.

| Population pour ce test d’identité | CG | Proximité | Luminosité |
|---|---:|---:|---:|
| Parmi les 84 non scindés, hôte plus grand que le CG | 75 | 63 | 20 |
| Parmi ces 75, plus de N membres éligibles | 66 | 54 | 11 |
| Parmi ces 66, BGG commune et tous les membres admissibles | 57 | 54 | 11 |

Le test justifie le choix des voisins proches. Il dépend déjà de la sélection géométrique des CG. **Les 75 et 66 de ce tableau ne sont pas les 75 CG finaux et leurs 66 non-isolés.** Dans la sélection finale, neuf non-isolés ont uniquement des compagnons supplémentaires plus faibles que la limite de trois magnitudes.

### 2.3 Construire le contrôle principal

1. Partir de 765 hôtes, puis 764 après retrait de Lim 3688. Le 4C historique retenait 703 quartets après exclusion au niveau des membres du quartet. Pour la variante étudiée, exclure tout hôte partageant un membre identifié avec l’un des 462 HMCG, même signalé ou scindé. Il reste **622 hôtes**, dont les RG4 ordinaires.
2. Trier les membres éligibles par distance projetée à la BGG. Énumérer les listes BGG + N−1 premiers voisins, sans saut. Dans chaque hôte on peut s’arrêter à différents N. Retenir au plus **une configuration par hôte**.
3. Définir la taille par la **moyenne arithmétique** des N(N−1)/2 séparations projetées en kpc physiques au redshift moyen de la configuration. Calculer séparément le rayon maximal à la BGG. Cosmologie du I, H₀ = 67,8 et Ωₘ = 0,308. Pas de cercle circonscrit. La médiane des tailles des 75 CG est de 153,55 kpc. Le II historique prenait la **médiane des six paires** de chaque quartet.
4. Appliquer les maxima observés des CG, environ 233,93 kpc pour la moyenne et 323,71 kpc pour le rayon. Recalculer les maxima sans arrondi. On trouve 415 configurations de N ≥ 4, dont 339 à N = 4, 5 ou 6, dans 179 hôtes.
5. Maximiser le nombre d’hôtes par programmation linéaire en nombres entiers. Répartir les marges de N et de taille par plus forts restes. Dans chaque case N × taille, accepter l’entier inférieur ou supérieur à l’effectif théorique. À effectif maximal, minimiser la distance de Wasserstein d’ordre 1 entre les distributions continues de taille. Aucune propriété morphologique, masse stellaire ou disponibilité de mesure dans cette optimisation.
6. Regrouper les satellites des trois multiplicités pour les modèles principaux. Les cases servent à la construction du témoin. L’appariement individuel et les analyses par N sont des vérifications séparées.

| Séparation moyenne | CG4 / CG5 / CG6 | Cœurs 4 / 5 / 6 |
|---|---:|---:|
| < 100 kpc | 9 / 2 / 0 | 17 / 3 / 0 |
| 100 à < 150 kpc | 20 / 6 / 0 | 37 / 11 / 0 |
| 150 à < 200 kpc | 21 / 8 / 4 | 39 / 15 / 7 |
| ≥ 200 kpc | 4 / 1 / 0 | 7 / 2 / 0 |
| **Total** | **54 / 17 / 4** | **100 / 31 / 7** |

### 2.4 Pourquoi 138 témoins alors que plusieurs centaines sont disponibles ?

70 des 75 CG ont une taille sous 200 kpc. Pour reproduire cette proportion sur 450 hôtes, il faudrait 420 cœurs de cette taille. Seuls 137 hôtes permettent une telle configuration de quatre à six membres sous les deux plafonds. Le rapport d’effectifs n’a pas été fixé à deux.

| Règle | Hôtes | Détail |
|---|---:|---|
| N seul, taille libre | 600 ou 622 | Proportions exactes 432/136/32 ou arrondies 448/141/33 |
| N seul sous les plafonds | 150 ou 179 | Exact ou arrondi |
| Taille seule sous les plafonds | 147 | N ≥ 4, quotas arrondis |
| N et taille équilibrés séparément | 147 | 106/33/8 |
| **N dans chaque tranche de taille** | **138** | **459 satellites, taille médiane 151,09 kpc** |
| Taille seule, minimum abaissé à 3 ou 2 | 313 ou 476 | À 476, au moins 337 paires ou triplets |
| Tous les satellites à R ≤ 200 kpc de la BGG | 447 | 854 satellites. 211 hôtes avec un seul voisin, 138 avec deux, 98 avec au moins trois |

Les 509 hôtes du premier essai à 200 kpc excluaient les hôtes des 78 CG4. L’exclusion étendue aux 108 CG donne 481 hôtes, celle des 462 HMCG donne 447. Les 196 satellites CG à 200 kpc de l’audit des 77 centrés deviennent 194 après la restriction aux 75 CG. Ces variantes se recouvrent et ne doivent pas être empilées.

<a id="resultats"></a>

## 3. Repères pour valider la nouvelle analyse

### Morphologie des satellites

- GZ1 E parmi E/S, uniquement satellites avec masse connue. La classe E inclut des lenticulaires. Récupérer les votes DR7 selon [la règle du II](../src/gz1_recovery.py). Conserver les identifiants SDSS en entiers de 64 bits ou chaînes exactes.
- Sur 250 satellites CG, 234 ont une masse et 226 aussi une classe E/S. Sur 459 témoins, 420 et 377 respectivement, ces derniers dans 135 hôtes. **121/226 = 53,5 % contre 201/377 = 53,3 %**. Examiner les classes manquantes parmi les masses disponibles, 8/234 contre 43/420.
- Régression logistique sur indicatrice CG, log masse stellaire, z, log luminosité totale et dispersion de vitesse par la méthode des écarts pondérés (*gapper*). Calculer les deux dernières sur tous les membres. Moyenner la différence prédite sur les covariables des CG. Erreurs groupées par hôte Lim physique. Unité des écarts binaires en points de pourcentage, sens CG moins témoin, IC à 95 %.

| Étape | Écart E | IC |
|---|---:|---:|
| II de départ, 62 CG4 et 703 contrôles 4C | +14,4 | +7,3 à +21,5 |
| Même étude dans la fenêtre commune 94–219 kpc | +4,8 | −4,6 à +14,1 |
| Même étude à 150 kpc de séparation médiane, pentes distinctes | +4,0 | −5,3 à +13,3 |
| 54 CG4 admissibles et 622 contrôles 4C sans HMCG | +15,7 | +7,9 à +23,5 |
| 75 CG et mêmes 622 contrôles 4C | +12,4 | +6,2 à +18,6 |
| 75 CG et mêmes 622 hôtes, proportions de N arrondies, taille libre | +12,6 | +6,4 à +18,6 |
| **75 CG et 138 cœurs** | **+1,5** | **−6,5 à +9,4** |
| 75 CG et 622 contrôles 4C, avec richesse et masse de halo | +12,3 | +6,2 à +18,4 |
| 75 CG et 138 cœurs, avec richesse et masse de halo | +7,5 | −1,5 à +16,5 |

**Comparer les différences directement.** Sur 3 999 tirages communs des hôtes physiques, à CG fixés, passer du 4C nettoyé aux 138 cœurs modifie le contraste de −11,0 [−16,1 à −5,7]. Avec le contexte dans les deux modèles, le changement devient −4,8 [−11,5 à +1,8]. Changer uniquement N dans les 622 hôtes donne +0,15 [−0,96 à +1,28]. La sélection en taille modifie aussi les hôtes disponibles.

**Richesse locale et richesse de l’hôte.** Distinguer N de la configuration, le nombre de membres éligibles dans l’hôte entier (médianes 6 contre 10) et son effectif total. Avec la masse de halo seule, +1,7 point. Avec le logarithme du nombre éligible seul, +7,4. Vérifier le recouvrement avant d’interpréter un modèle conditionnel.

**Sensibilités à reproduire.**

- Cinq sélections sous plafonds, +1,5 à +2,9 points. Sur 150 sélections alternatives aux mêmes quotas croisés, médiane +2,1 et centiles 5–95 de +0,4 à +3,9. Ce dernier intervalle décrit le choix des témoins, sans mesurer l’incertitude d’échantillonnage.
- Pondération exacte des cases +1,3. Un poids égal par hôte +3,1. Sans voisin de la configuration à moins de 55 secondes d’arc +2,6. Extension aux 84 non scindés +1,1.
- Quartets seuls +9,4 [−0,7 à +19,5]. Quintettes et sextettes −13,0 [−24,6 à −1,4]. Interaction nominale p = 0,0024, sensible au choix des témoins et du classifieur. Vérification exploratoire sur 21 CG riches, dont quatre sextettes.
- À rayon individuel fixé, remplacer luminosité et dispersion de configuration par luminosité de la BGG, masse du halo et log distance individuelle à la BGG. Avec ce modèle, +1,9 pour les 138 cœurs, +3,1 pour les 476 témoins de taille comparable et +4,1 [−3,2 à +11,4] pour le disque de 200 kpc. Le disque apporte 172 satellites CG classés et 719 témoins classés dans 73 et 405 hôtes.

### Autres observables

| Satellites | Ancien CG4–4C complet | 75 CG et 138 cœurs | IC du nouvel écart |
|---|---:|---:|---:|
| DS18, T ≤ 0 | +12,7 | −1,0 | −9,7 à +7,7 |
| Sérsic, n > 2,5 | +7,6 | +1,2 | −5,9 à +8,4 |
| Fraction éteinte Q à morphologie fixée | +1,6 | +0,2 | −5,9 à +6,3 |
| Hα forte, morphologie et ouverture fixées, par spectre | −4,8 | −4,5 | −11,1 à +2,0 |
| Log rayon effectif Simard en dex | −0,003 | +0,027 | −0,012 à +0,065 |

Conserver pour la comparaison la frontière Q du II, la courbure de la relation masse–taille et les diagnostics de jointure des raies par `specobjid`. Pour les BGG, l’écart GZ1 est de −0,9 [−14,4 à +12,5]. Aucun des 64 contrastes secondaires du témoin principal ne passe la correction de Benjamini–Hochberg à 5 % (q minimal de 0,105). Tenir les indices BPT, Hα à masse intermédiaire, couleurs et vitesses en vérification. La reprise n’a pas régénéré chaque annexe historique.

<a id="isolement"></a>

## 4. Isolement et généralisation des RG4

Isolé signifie que les N galaxies constituent l’intégralité de l’hôte Lim–Tempel. Le catalogue ne garantit pas l’absence de voisins physiques. L’analogue ordinaire est un hôte entier de 4, 5 ou 6 membres tous dans les trois magnitudes. Parmi les 138 cœurs, 12 proviennent de ces hôtes, dont un groupe entier et onze sous-ensembles. Attribuer ces 12 hôtes aux groupes entiers **uniquement dans l’étude à quatre populations**.

| Population | N = 4/5/6 | Hôtes | E parmi E/S | Taille médiane |
|---|---:|---:|---:|---:|
| CG isolés | 6/2/1 | 9 | 9/28 = 32,1 % | 141 kpc |
| CG non isolés | 48/15/3 | 66 | 112/198 = 56,6 % | 154 kpc |
| Groupes ordinaires entiers | 54/27/21 | 102 | 96/331 = 29,0 % | 405 kpc |
| Cœurs ordinaires disjoints | 89/30/7 | 126 | 192/347 = 55,3 % | 153 kpc |

- Calculer **(CG isolés − autres CG) − (groupes ordinaires entiers − cœurs)**. Les deux écarts bruts valent −24,4 et −26,3 points. Leur différence vaut +1,9 [−13,5 à +15,7] sur 9 999 tirages d’hôtes. Après ajustement masse et z, −2,3 [−15,8 à +11,3]. Vérifier aussi les fractions par groupe et DS18.
- Reproduire le rapport 6/2/1 des isolés permet de garder 81 témoins sans pondération (54/18/9), ou les 102 avec pondération (28,2 % de E). Seuls deux des 102 se situent dans la plage de taille des neuf CG isolés, 118 à 194 kpc. Aucun RG4 n’est sous 200 kpc. La comparaison simultanée à N et taille identiques manque de support.
- Apparier chaque groupe ordinaire entier à un sous-ensemble dans un autre hôte, même N, taille à 0,08 dex près, sans remise. Sur 102 paires autour de 405 kpc, 29,0 % contre 39,4 %, soit −10,4 [−18,6 à −2,2]. Après ajustement masse et z, −5,3 [−13,6 à +3,1]. Chez les CG, neuf paires seulement. Le résultat varie avec le choix des partenaires.
- À 200 kpc, l’interaction ajustée atteint −22,3 [−40,6 à −3,9], sur seulement 21 satellites classés dans les neuf CG isolés. p nominal de 0,024, p de Holm de 0,178 sur 12 tests de rayons et d’indicateurs. En autorisant des membres additionnels plus faibles que la limite, 18 CG deviennent « entiers » et l’interaction tombe à −6,6 [−24,2 à +10,9]. **Piste à valider**.
- Distinguer ce test de l’analyse intra-hôte. Dans les 66 hôtes des CG non isolés, l’odds ratio de classe E pour l’appartenance au CG passe de 2,03 à 1,50 [0,93 à 2,41] après ajout du rayon. Un seul hôte présente des plages radiales qui se chevauchent entre satellites éligibles classés.

<a id="reprise"></a>

## 5. Ordre de travail pour la future branche

**État de départ.** `main` à `a4548ef2bf08` lors de la rédaction de cette note. Le répertoire de travail contenait aussi des modifications du manuscrit, du gel et des contrôles de soumission. Le seul commit ne restitue pas cet état. La [relecture de novembre](PAPER_II_RELECTURE_20261120.md) mentionne un ancien repère à 175 kpc. La comparaison de décembre part de la version à 150 kpc.

### Première passe · données et tests

- [ ] Choisir le point de départ Git en préservant les travaux en cours et ce Markdown. Conserver les [résultats historiques](../results/referee_freeze_20261120/SUMMARY_FREEZE.md) accessibles pour les tests de continuité.
- [ ] Généraliser [la construction](../src/sample_construction.py) et [l’identité des objets](../src/identity.py). Séparer identifiants HMCG, hôtes Lim et galaxies. Enregistrer pour chaque membre le rôle, N, la richesse éligible et totale, la géométrie, le motif d’exclusion et les poids éventuels.
- [ ] Tester les identités avec l’annexe ci-dessous, les quotas, le non-réemploi d’un hôte, l’absence de CG dans les témoins et les dénominateurs par observable. Garder les sélections et les tests indépendants de la disponibilité des classes E/S.
- [ ] Adapter [les contrastes](../src/primary_contrasts.py), [les appariements](../src/matched_controls.py) et [l’analyse intra-hôte](../src/host_controlled.py). Sauvegarder les contrastes standardisés et leurs différences avec rééchantillonnage commun. Contrôler les classes prédominante et enchâssée avec le seuil de 50 % de la luminosité de l’hôte.
- [ ] Reprendre les diagnostics de couverture, les variantes de classification, les jointures spectrales et l’incertitude due aux neuf isolés. Distinguer analyse principale, sensibilités et explorations après examen des résultats.

### Deuxième passe · structure possible du II

| Emplacement | Contenu et figure proposée |
|---|---|
| Introduction et sélection | Rappeler pourquoi le I fixait N. Tableau d’identité des membres proximité/luminosité. Quitter 4B après cette démonstration. |
| Données | Diagramme 462 → 75 et 765 → 622 → 138. Montrer les distributions de N, de taille et de richesse d’hôte. |
| Résultat central | Figure des écarts E à CG fixés, du 4C large aux cœurs resserrés, avec et sans ajustement d’hôte. |
| Propriétés des galaxies | Deux populations par graphique. Séparer BGG et satellites. Montrer morphologie, formation stellaire et taille. |
| Isolement | Une figure spécifique avec les quatre fractions et la distribution des tailles des groupes entiers. |
| Annexes et discussion | Quartets seuls, disques, variantes de N, appariements, données manquantes, indices secondaires. Réserver les affirmations d’équivalence à un test avec marge justifiée. |

- [ ] Créer les sorties propres à cette variante avant d’adapter [la lecture des valeurs gelées](../src/freeze_values.py), [le modèle du manuscrit](../src/paper_template/paper_template.tex), [le supplément](../src/paper_template/online_supplement_template.tex) et [les contrôles de soumission](../src/submission_checks.py). Éviter les constantes à quatre membres et les valeurs anciennes reprises silencieusement.
- [ ] Vérifier [la configuration](../src/config.py). Le mode `RENDER_PAPER_ONLY = True` ne recalcule pas l’analyse. Après intégration, suivre le [README](../README.md), exécuter les tests et vérifier chiffres, figures, légendes et renvois sur les sorties générées. Modifier les sources Jinja, jamais le TeX généré à la main.
- [ ] Pour III et IV, transmettre les listes, les définitions de rayon et de richesse, les critères d’isolement et les règles d’exclusion. Vérifier la frontière en z avec le IV, notamment Lim 1701. Les résultats ci-dessus concernent le SDSS du II. Aucun test DESI dans cette exploration.

### Retrouver les calculs exploratoires sur la machine de travail

Le chemin local des essais est `~/.codex/visualizations/2026/12/12/01a2697d-324b-7190-8933-7c199cbfe793/`. Les éléments suivants sont hors Git. L’annexe restitue la sélection principale à partir du dépôt seul.

| Sous ce répertoire | Utilité |
|---|---|
| `discussion_controles.md`, `choix_temoins/choix.md` | Premiers disques, place de RG4 et variantes du II historique |
| `multiplicite/` | `note.md`, `richesses.py`, `geometrie.py`, `registre_hmcg.csv`, `coupes.csv`, `coincidences.csv` |
| `multiplicite/proportions/` | `note.md`, `proportions.py`, `verification.py`, `listes_membres.csv`, `selection_NTX_138.csv` |
| `multiplicite/bilan_II/` | `bilan.md` et ordre des calculs, `etapes.csv`, `bootstrap.csv`, `ajustements.csv`, `comparaisons_satellites.csv`, `batterie.csv`, `echecs.csv`, `morphologie.pdf` |
| `multiplicite/isolement/` | `note.md` et ordre des calculs, `registre_hotes.csv`, `maxima.csv`, `comparaison.csv`, `appariements.csv`, `rayons_variantes.csv`, `isolement.pdf` |

La reconstruction de la sélection initiale des 462 HMCG nécessite le catalogue Lim–Tempel complet (`LIM_TEMPEL` dans `richesses.py`). Les diagnostics DS18 utilisent le cache local `~/.cache/cg_gals_audit/`. Pour la reprise, utiliser `pc_valide.pkl` et `groupes.pkl` si l’on repart des tables intermédiaires de décembre. L’ancien `pc.pkl` est à écarter. Porter les calculs nécessaires dans la branche et conserver la provenance des entrées avant diffusion.

<a id="controle"></a>

## Annexe · Contrôle de reprise sur les données du dépôt

Le bloc ci-dessous contient la réalisation exacte retenue en décembre. Les clés 4, 5 et 6 donnent la multiplicité. Les listes `cg_ids` désignent des numéros HMCG, les listes `coeur_ids` des hôtes Lim. L’empreinte porte sur les triplets population, hôte et identifiant de galaxie des 922 membres, BGG comprises.

À exécuter depuis la racine avec le Python de l’environnement du projet. Lecture seule. Il vérifie les identités, les dénominateurs, les fractions E et quatre modèles de référence à listes fixées. La reconstruction des coupes, l’optimisation et les rééchantillonnages restent des étapes distinctes.

<details>
<summary>Afficher le bloc Python et les identifiants de référence</summary>

```python
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import angular_separation
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, str(Path("src").resolve()))
import gz1_recovery as gz

cg_ids = {
    4: [
        25, 28, 33, 42, 52, 61, 63, 73, 80, 82, 84, 99,
        101, 106, 112, 117, 121, 128, 131, 142, 147, 154, 158, 165,
        175, 188, 197, 204, 206, 207, 214, 231, 239, 259, 265, 271,
        276, 293, 303, 309, 315, 316, 322, 323, 333, 341, 360, 369,
        373, 374, 386, 393, 394, 405,
    ],
    5: [
        32, 37, 40, 58, 92, 94, 111, 126, 189, 282, 297, 308,
        319, 325, 350, 385, 403,
    ],
    6: [
        144, 159, 343, 370,
    ],
}
coeur_ids = {
    4: [
        3, 6, 27, 33, 40, 61, 71, 106, 129, 157, 174, 200,
        226, 260, 292, 307, 351, 412, 428, 444, 483, 484, 510, 526,
        567, 581, 583, 624, 626, 637, 699, 708, 716, 801, 805, 844,
        871, 889, 1004, 1005, 1118, 1122, 1133, 1286, 1296, 1300, 1301, 1443,
        1466, 1480, 1701, 1729, 1746, 1747, 1754, 1756, 2018, 2025, 2041, 2070,
        2071, 2072, 2077, 2078, 2080, 2084, 2093, 2494, 2499, 2514, 2543, 2995,
        3018, 3030, 3113, 3131, 3143, 3867, 3959, 4008, 4012, 4013, 4032, 4051,
        4816, 5143, 5151, 5253, 5265, 5303, 5310, 5326, 5328, 5332, 6978, 7158,
        7184, 7185, 7327, 11108,
    ],
    5: [
        50, 85, 99, 100, 131, 191, 202, 403, 446, 479, 482, 521,
        576, 726, 727, 864, 885, 1145, 1492, 1494, 1737, 1740, 2055, 2067,
        2074, 2091, 2530, 2539, 3951, 5206, 5208,
    ],
    6: [
        13, 79, 242, 244, 350, 640, 711,
    ],
}
empreinte = "04226263274b445a660b5779fc48cfadebb39e0bc31aac45dbfeec98bfd7e2dc"

def index(par_n):
    return {ident: n for n, ids in par_n.items() for ident in ids}

base = Path("results/referee_tests_20261117/inputs")
liens = pd.read_csv(base / "gal_in_SDSSCG18_ObjID.dat", sep=r"\s+", header=None,
                    usecols=[0, 7], dtype={7: "int64"}).rename(columns={0: "cg", 7: "objid"})
pc = pd.read_csv("data/PC_Gals.csv", dtype={"objid": "int64"}).query("Group != 3688").copy()
assert pc.objid.is_unique and pc.Group.nunique() == 764
pc["entier"] = pc.groupby("Group").objid.transform("size")
pc["admis"] = pc.M_r <= pc.M_BGG + 3
pc["touche"] = pc.objid.isin(liens.objid).groupby(pc.Group).transform("any")
angle = angular_separation(*np.deg2rad(pc[["RA", "Dec", "RA_BGG", "Dec_BGG"]].to_numpy().T))
cosmo = FlatLambdaCDM(H0=67.8, Om0=0.308, Tcmb0=2.7255, Neff=3.15)
pc["r"] = angle * cosmo.angular_diameter_distance(pc.Yang_z_CMB_group.to_numpy()).to_value("kpc")
votes = pd.read_pickle("data/processed_sample.pkl")["SDSS_withAGN"]
votes = votes[["objid", "p_E", "p_S"]].drop_duplicates("objid")
pc = gz.recover_frame(pc.merge(votes, on="objid", how="left", validate="1:1"))
pc["classe"] = gz._vote_class(pc.p_E, pc.p_S)
cg = liens[liens.cg.isin(index(cg_ids))].merge(pc, on="objid", validate="1:1")
cg["n"] = cg.cg.map(index(cg_ids))
assert cg.groupby("cg").size().to_dict() == index(cg_ids)
assert cg.Group.nunique() == 75 and cg.groupby("cg").Group.nunique().eq(1).all()
assert cg.admis.all() and cg.rank_M.eq(1).sum() == 75
t = pc[pc.admis & ~pc.touche].sort_values(["Group", "r", "objid"]).copy()
t["rang"] = t.groupby("Group").cumcount() + 1
t["n"] = t.Group.map(index(coeur_ids))
coeurs = t[t.rang <= t.n].copy()
assert coeurs.groupby("Group").size().to_dict() == index(coeur_ids)
assert t.Group.nunique() == 622 and coeurs.Group.nunique() == 138
assert set(cg.Group).isdisjoint(t.Group)
lignes = sorted(f"{cas},{x.Group},{x.objid}" for cas, df in [("CG", cg), ("NTX_138", coeurs)]
                for x in df.itertuples())
assert sha256("\n".join(lignes).encode()).hexdigest() == empreinte

rg = t[t.entier.between(4, 6) & t.entier.eq(t.groupby("Group").objid.transform("size"))]
disjoints = coeurs[~coeurs.Group.isin(rg.Group)]
assert rg.Group.nunique() == 102 and disjoints.Group.nunique() == 126

def bilan(df):
    sat = df[df.rank_M > 1]
    obs = sat[sat.lgm_tot_p50.between(5, 14) & sat.classe.isin(["E", "S"])]
    return (sat.Group.nunique(), len(sat), len(obs), int(obs.classe.eq("E").sum()))

assert bilan(cg) == (75, 250, 226, 121)
assert bilan(coeurs) == (138, 459, 377, 201)
assert bilan(cg[cg.n == cg.entier]) == (9, 31, 28, 9)
assert bilan(cg[cg.n < cg.entier]) == (66, 219, 198, 112)
assert bilan(rg) == (102, 375, 331, 96)
assert bilan(disjoints) == (126, 422, 347, 192)
assert bilan(cg[cg.r <= 200]) == (73, 194, 172, 97)
assert bilan(t[t.r <= 200]) == (447, 854, 719, 360)
print("Identités, effectifs et fractions E vérifiés.")

import statsmodels.api as sm
from scipy.special import expit
from utils.stats_utils import V_disp_gapper

def ecart_e(temoin, contexte=False):
    v = pd.concat([cg.assign(CG=1), temoin.assign(CG=0)], ignore_index=True)
    # Calcul sur tous les membres avant de limiter aux satellites mesurés.
    g = v.groupby("Group")
    v["logL"] = np.log10(g.Lum.transform("sum"))
    v["sigma"] = v.Group.map(g.z.apply(lambda z: V_disp_gapper(z.to_frame("z"))))
    cols = ["lgm_tot_p50", "z", "logL", "sigma"]
    if contexte:
        v["logN"] = np.log10(v.Group.map(pc.groupby("Group").admis.sum()))
        v["halo"] = v.Group.map(pd.read_csv("data/PC_Groups.csv").set_index("Group").lMass_200)
        cols += ["logN", "halo"]
    v = v[(v.rank_M > 1) & v.lgm_tot_p50.between(5, 14) & v.classe.isin(["E", "S"])]
    x = sm.add_constant(v[["CG", *cols]]).astype(float)
    reg = sm.GLM(v.classe.eq("E").astype(float), x, family=sm.families.Binomial())
    fit = reg.fit(cov_type="cluster", cov_kwds={"groups": v.Group})
    def prediction(i):
        a = x[v.CG == 1].assign(CG=i).to_numpy()
        p = expit(a @ fit.params.to_numpy())
        return p.mean(), (p * (1 - p)) @ a / len(p)
    p1, g1 = prediction(1)
    p0, g0 = prediction(0)
    d = 100 * (p1 - p0)
    grad = 100 * (g1 - g0)
    se = np.sqrt(grad @ fit.cov_params().to_numpy() @ grad)
    return np.round([d, d - 1.96 * se, d + 1.96 * se], 2)

large = t[t.rang <= 4]
for echantillon, contexte, attendu in [
    (large, False, [12.43, 6.22, 18.63]),
    (coeurs, False, [1.46, -6.45, 9.37]),
    (large, True, [12.30, 6.18, 18.41]),
    (coeurs, True, [7.49, -1.48, 16.47]),
]:
    resultat = ecart_e(echantillon, contexte)
    print(echantillon.Group.nunique(), contexte, resultat)
    assert np.allclose(resultat, attendu, atol=0.015)
```

</details>
