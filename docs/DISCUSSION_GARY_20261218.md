# Discussion avec Gary : article II, version du 17 décembre 2026

Version discutée : `output/paper/paper.pdf` (9 pages, 3 figures ; commit `41773e8`, plus deux paragraphes ajoutés à la Sect. 4.2 le 17 décembre). Q = éteinte, E = type précoce (Galaxy Zoo, lenticulaires comprises). Écarts en points, CG moins groupes ordinaires, intervalles à 95 %.

## 1. Le résultat

Les satellites massifs des CG ressemblent à ceux du centre des groupes ordinaires. Les petits satellites, non : ils sont moins souvent éteints que leur position projetée ne le laisse attendre.

| Satellites | CG | Attendu à la même position | Écart |
|---|---|---|---|
| Moins de 10¹⁰ M☉, 75 CG | 20,0 % (12/60) | 34,2 % | −14,2 [−24,3 ; −4,0] |
| Moins de 10¹⁰ M☉, 35 autres CG | 12,5 % (7/56) | 28,2 % | −15,7 [−24,4 ; −7,0] |
| Plus de 10¹⁰ M☉, 75 CG | 76,7 % (125/163) | 70,6 % | +6,0 [−1,0 ; +13,0] |
| Plus de 10¹⁰ M☉, 35 autres CG | 72,2 % (26/36) | 64,8 % | +7,4 [−6,4 ; +21,3] |

À basse masse, le même déficit apparaît aussi sous les valeurs −15,2 et −13,9 (deux façons de réunir les échantillons). À l'oral, s'en tenir à −14 et −16.

## 2. La réponse à sa question de mardi

*Pour quels M₂₀₀c et r/r₂₀₀c les satellites des CG ressemblent-ils à ceux des groupes ordinaires ?* C'est la figure 2 (75 CG).

- **Plus de 10¹⁰ M☉ : à moins de 0,2 r₂₀₀c, quelle que soit la masse du halo.** Q = 77–78 % et E = 57–66 % dans ces cellules, contre 77 % et 61 % dans les CG.
- **Moins de 10¹⁰ M☉ : pas au centre.** Q = 39–54 % à moins de 0,2 r₂₀₀c, contre 20 % dans les CG. On retrouve 20 % plus loin, par exemple à 0,4–0,8 r₂₀₀c pour 13 ≤ log M₂₀₀c < 13,4. Seuls 7 des 60 petits satellites des CG s'y trouvent.
- Les cellules centrales à basse masse ne contiennent que 18 à 33 satellites ordinaires.
- Le rayon est **projeté**. Le r₃D qu'il demande n'est pas mesurable sans catalogues simulés.

*Est-ce déjà fait ?* En partie, mais aucun des deux articles les plus proches n'isole les petits satellites à rayon fixé. La Sect. 4.2 le dit maintenant.

- [Zheng et al. 2022](https://arxiv.org/abs/2112.07871) apparient masse stellaire, z et R/R₁₈₀ par tranche de masse de halo. À rayon apparié, la fraction éteinte des satellites est la même dans les groupes compacts et non compacts. Ils font toutefois la moyenne sur toutes les masses stellaires. La même moyenne masque notre déficit : −15,2 sous 10¹⁰ M☉, mais −3,7 [−9,5 ; +2,1] pour tous les satellites sous 10^10,5 M☉.
- Dans leurs halos les moins massifs, les groupes compacts ont moins de galaxies éteintes, mais cela vient surtout des **centrales** (leur fig. 7 : environ 52 % contre 62 %). Pour les satellites à rayon apparié, l'écart est faible (environ 28 % contre 31 %). Ne pas le présenter comme une détection antérieure de notre résultat.
- [Montaguth et al. 2026](https://arxiv.org/abs/2512.16542) : à l'intérieur de R₂₀₀, les CG non isolés ont plus de galaxies éteintes que leur structure hôte, sauf dans la tranche de masse stellaire la plus basse, où les deux fractions sont voisines (environ 31 % et 28 %). Cette tranche monte jusqu'à 2 × 10¹⁰ M☉. Ils n'apparient pas le rayon à l'intérieur de R₂₀₀.

Les pourcentages de ces deux articles sont lus sur leurs figures. Ce qui reste propre à notre article : la séparation en masse stellaire à position et masse de halo fixées, et le changement de comportement vers 10¹⁰ M☉.

## 3. À corriger par rapport au message de mardi

| Écrit le 15 décembre | Ce que dit l'article maintenant |
|---|---|
| La morphologie suit la compacité, indépendamment de l'isolement | L'excès de E tombe de +12,4 à +1,5 quand on apparie la taille. Mais à basse masse, les quartets ordinaires isolés ont aussi moins de E : −7,5 [−13,6 ; −1,4] |
| L'extinction à basse masse suit l'isolement, indépendamment de la taille | Les quartets isolés ont moins de Q (−8,1 [−14,5 ; −1,6]), mais autant en moins pour E. L'isolement n'agit donc pas spécifiquement sur la formation stellaire |

## 4. Ses objections probables, de la plus à la moins sérieuse

**« Tout vient du rayon. »** Vrai pour les 75 CG : sans le rayon, l'écart n'est que de −4,5 [−14,4 ; +5,4]. Le résultat est bien « moins éteints *que leur rayon projeté ne le suggère* ». Il tient avec le rayon en kpc (−13,9), un autre centre (−11,8), la richesse en plus (−11,9) et un appariement direct (−14,0).

**« C'est de la projection. »** Son terrain (Mamon 1986, Mamon et al. 2010).
- Il faudrait 79 % d'intrus ayant la fraction éteinte du champ, ou 46 % si aucun n'était éteint.
- Les écarts de vitesse à la BGG ne sont pas plus grands que dans les groupes ordinaires (−0,07 [−0,17 ; +0,03] en unités de v₂₀₀c). Le déficit est même plus fort chez les satellites lents (−22,5) que chez les rapides (−8,3).
- À concéder : les intrus proches et les satellites en première chute peuvent avoir de faibles vitesses. Ce test ne les exclut pas.

**« La coupure à 10¹⁰ a été choisie après coup. »** Oui, et l'article le dit. Elle a ensuite été appliquée telle quelle aux 35 autres CG, avec le même résultat. Ils viennent toutefois du même relevé et du même catalogue de groupes. Avec une coupure à 9,8 ou 10,2, le déficit reste net pour l'ensemble, pas pour les 75 CG seuls.

**« Les petites galaxies éteintes passent sous la limite en luminosité. »** Avec une limite en masse propre à chaque groupe, l'écart est de −18,2 [−30,7 ; −5,6] pour l'ensemble (54 satellites). Pour les 75 CG seuls, il ne reste que 22 satellites et l'intervalle contient zéro.

**« Et les S0 ? »** (sa remarque de septembre). L'accord en morphologie dépend du critère. Pour les mêmes 52 petits satellites : −1,3 avec Galaxy Zoo, −8,3 avec T ≤ 0, −9,7 avec l'indice de Sérsic. Ne pas dire que la morphologie est inchangée.

**« L'isolement explique-t-il le déficit ? »** Face aux hôtes à quartet isolé, l'écart se réduit à −4,4 [−13,1 ; +4,3]. Cela ne prouve pas l'égalité.

## 5. Ce qui a changé depuis la version d'Overleaf

- Le sujet principal était la morphologie. C'est maintenant l'extinction en fonction de la masse stellaire.
- 62 CG de quatre galaxies → 75 CG de quatre à six, plus 35 CG à BGG moins lumineuse.
- Les trois échantillons de contrôle sont remplacés par les cœurs appariés, tous les satellites ordinaires et le champ.
- Sortis de l'article : BGG, tailles, AGN, classes de Zheng & Shen. Il en avait demandé plusieurs. L'ancienne version est conservée (étiquette `pre-paper-ii-cores`), ainsi que la version longue de ce matin (`15fceaf`).

## 6. Ce qu'il faut obtenir de lui

1. **Le sujet.** Est-il d'accord pour centrer l'article sur l'extinction des satellites et laisser de côté BGG, AGN et tailles ?
2. **La projection.** Faut-il des catalogues simulés dans cet article ? Proposition : non, tant que le titre et les conclusions parlent de rayons projetés. Les simulations changeraient l'interprétation, pas la mesure.
3. **L'interprétation.** Un cœur évolué qui accrète encore de petits satellites (Sect. 4.6) lui paraît-il défendable, ou faut-il s'arrêter au constat ?

## 7. Détails de forme qu'il avait déjà signalés (corrigés le 18 décembre)

- Figure 3 : cadre complet. Comme dans la figure 2, Q et E ont la même encre, en carrés pleins et en ronds vides. Le rouge ne désigne plus que les CG, et le bleu les groupes ordinaires.
- « GZ1 » a disparu des trois figures et de leurs légendes. Il reste dans le texte et les annexes.
- Titres des tableaux sans point final : « Sample sizes », « Quenched fractions at fixed position », « Low-mass comparisons in the main sample », « Direct matching on common targets ».
