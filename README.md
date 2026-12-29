# CG_Gals — Are galaxies in compact groups special? (Paper II)

Analysis pipeline and manuscript source for *"Are galaxies in compact groups
special? Projected radius and the excess of massive quenched early types"* (Tricottet & Mamon, in prep.), the companion paper to
[Tricottet, Mamon & Díaz-Giménez 2025, A&A 699, A329](https://doi.org/10.1051/0004-6361/202451713)
(Paper I).

## Short Paper II (branch `codex/paper-ii-short`, December 2026)

The long version is archived at commit `15fceaf` on `paper-ii-cores`.
The analysis covers 160 compact groups (CGs), including 110 matched in full
to a Lim–Tempel host and 50 with reconstructed membership. Of the 444
classified satellites in 159 CGs, 160 of 292 massive satellites are both
quenched and early type, and 122 of 152 low-mass satellites form stars. The
division at 10^10 solar masses is exploratory. The ordinary reference starts
with 980 hosts. Removing 65 with a potentially misidentified brightest
group galaxy (BGG) leaves 915, of which 911 contribute classified satellites.

With halo mass and radius in the model, the excess of massive quenched early
types is +5.9 ± 6.2 percentage points (nominal 95% interval). Adding the
neighbour distance gives +8.9 ± 6.2. The parent comparison includes all 257
unflagged HMCGs in the redshift window and uses proper kpc without halo masses.
Among 446 classified massive companions in 223 CGs, 236 are quenched early types
(+4.0 ± 5.5 points at fixed radius, +6.9 ± 5.4 with the neighbour distance).
The estimates differ between the 177 complete and 80 incomplete Lim–Tempel
matches. With both distances the low-mass quenching contrast is −7.8 ± 6.7
points in the primary sample and −0.7 ± 6.4 in the parent sample. The parent
comparison includes the primary CGs and is therefore not an independent
replication.

Since 29 December 2026 the samples include the SDSS measurements that our main
DR16 query leaves out: MPA-JHU values from other spectra of the same galaxies
and Galaxy Zoo 1 votes found by photometric identifier. They add nine classified
satellites to the primary sample and 62 companions to the parent sample.

The projected radius locates each satellite in its host. The proper
projected distance to the first bright galaxy outside the core describes
the neighbourhood, which may include members of the same host. Direct
matching on both distances leaves many of the innermost satellites without
counterparts. The [isolation audit](docs/PAPER_II_BGG_ISOLEMENT_20261224.md)
and [morphology audit](docs/PAPER_II_MORPHOLOGIE_20261224.md) document
these checks and the separate BGG comparison.

To rebuild the satellite analysis, figures and PDF from the cached catalogues
and the existing survey calibration, run these commands from the repository root.

```bash
./.venv_clean/bin/python -m src.cores.run --paper
PYTHONPATH=.:src ./.venv_clean/bin/python audit/consistency_gate.py
```

The manuscript is in `output/paper/paper.pdf`. Edit the Jinja template
`src/paper_template/paper_template.tex` or the computations in `src/cores/`.
The rendered TeX and the published-format figures are generated files.

The matched-core comparison uses the satellites of 75 compact
groups of four to six galaxies (HMCG catalogue of Díaz-Giménez et al. 2018;
non-split, sharing the BGG of their Lim–Tempel host, all members within
3 mag of the BGG) with ordinary-group **cores**: the BGG and its N−1 nearest
eligible companions, in 622 Lim–Tempel groups that share no galaxy with any
of the 462 HMCG systems.

| Sample | Definition | Configurations |
|---|---|---|
| CGs | HMCG systems with N = 4/5/6 (54/17/4) | 75 (250 satellites) |
| Extension | fainter BGGs outside the Paper I magnitude cut, N = 4/5 (31/4) | 35 (109 satellites) |
| Recovered CGs | HMCG systems recovered after an incomplete Lim–Tempel match | 50: 36 main, 14 extension (181 satellites) |
| Matched cores | one core per group, N within size bins matched by integer programming | 138 (459 satellites) |
| Broad cores | BGG + 3 nearest eligible companions in every pool group | 622 |
| Whole ordinary groups | pool groups with 4–6 eligible members, fainter members allowed | 370 |
| Disjoint cores | matched cores outside the 370 whole ordinary groups | 105 |

The code lives in `src/cores/` (`registry.py` HMCG funnel, `selection.py`
cores and ILP, `models.py` standardised contrasts and bootstraps,
`analysis.py` galaxy properties and sensitivity checks, `environment.py`
local isolation and distances to other groups, `halo.py` projected radii and
halo masses, `stellar_mass.py` the fainter extension and field comparison,
`completed.py` the sample of 160 CGs with which the paper runs that analysis,
`joint.py` the two main contrasts and sensitivity to missing morphologies,
`neighbourhood.py` the neighbour distances and direct matching,
`within_cg.py` the comparison within hosts, `host_membership.py` the
exploratory tests in Appendix C, `one_criterion.py` the ordinary cores that
meet only one HMCG criterion, `primary_checks.py` the role of radius, host and
group properties, `other_spectra.py` the SDSS measurements that the main DR16
query leaves out, and `figures.py` the manuscript figures and the diagnostic plots).

The individual stages can also be run separately.

```bash
./.venv_clean/bin/python -m src.cores.run        # output/cores/results.json + CSV tables (~2 min)
./.venv_clean/bin/python -m src.cores.figures    # output/cores/figures/*.pdf
./.venv_clean/bin/python -m src.main             # renders the paper (RENDER_PAPER_ONLY)
```

`python -m src.cores.run --quick` uses 199 bootstrap draws for fast checks;
`--rebuild-registry` rebuilds `data/hmcg_registry.csv` from the HMCG inputs and
the full Lim–Tempel catalogue (`LIM_TEMPEL`, default
`../CG_Gals_old/data/Lim-Tempel_Gals.csv`). The selection is checked against
the December 2026 reference fingerprint (`data/cores_reference_20261213.json`).
The design is documented in `docs/PAPER_II_EXPLORATION_COEURS_20261213.md`.
The template reads `output/cores/results.json` as the context key `K`.
The previous four-member version of the manuscript (CG4 against Control4B,
Control4C and RG4) is preserved at tag `pre-paper-ii-cores`. Its online
supplement (`src/paper_template/online_supplement_template.tex`) describes that
version only and is no longer built (`BUILD_SUPPLEMENT = False` in
`src/config.py`).

Conventions of the cores revision: a configuration is *whole* when no other
member of its Lim–Tempel host lies within three magnitudes of the BGG (fainter
members allowed, since the volume is complete only for eligible members); the
stricter definition without any other member is a sensitivity test.
The preliminary morphology comparison uses the same 75 CGs first against all 622 quartets,
then against quartets in the 138 selected hosts and finally against the
selected cores of those hosts. A common bootstrap uses 3,999 draws.

The exploratory matched-core stellar-mass analysis is stored under `mass_split` in
`output/cores/results.json`. Its 14 satellite interactions have their own
Benjamini–Hochberg correction, separate from the 39 secondary mean contrasts.
The continuous fits use all measured satellites. The diagnostic plot `fig_cores_mass_interactions.pdf` shows predicted
CG minus core differences from log stellar mass 9.5 to 11, holding the other
CG covariates fixed, with pointwise host-clustered 95% intervals. The two
points in each panel are separate fits below and above log stellar mass 10
(the upper bin includes 10), plotted at the median CG mass in each fit.
This division was chosen after inspection. The same host weights in both
bins give bootstrap intervals for differences of contrasts. Checks of the
signs across 150 selections and at fixed richness are in
`sensitivity.random_selections.activity` and `sensitivity.richness_pairs`.
The `bpt` block distinguishes restricting the sample to four lines with
S/N ≥ 3 from requiring both AGN-like line ratios and strong Hα emission.

Exploratory comparisons use separate selections for quartets and richer
systems, with marginal multiplicity and size quotas and the same 3,999 host
draws. A split of the original 138 cores is retained as a diagnostic.

`src/cores/hickson.py` applies the four HMCG criteria (compactness, isolation,
velocity concordance, flux limit) to every configuration. Isolation counts the
other members of the host (Tempel apparent magnitudes) and the galaxies of
other groups in the Lim catalogue (`data/SDSS(L) galaxy.dat`, r-band
luminosities), with a 0.3 mag tolerance on the three-magnitude range that
brings 56 of the 57 embedded CGs and all 18 whole CGs into agreement with the
catalogue. Only 26 of the 138 matched cores pass the isolation test.
Matching after isolation gives 21 cores out of 46 configurations in 43 hosts.
Those 21 cores share 15 host and multiplicity combinations with the 21 cores
passing all four tests among the original 138. In the direct richness check, the two sides have equal
multiplicity, a size difference of at most 0.08 dex and a richness difference
of zero or at most one. Matched host IDs are in
`sensitivity.richness_pairs` in the cores JSON. All paired contrasts require
at least one satellite with mass and GZ1 class on each side. The ordinary
group comparison has 206 assignments, all with complete pairs. The stricter
definition of whole groups retains 102 ordinary groups.

### The 160 CGs of the paper

Of 257 unflagged HMCGs in the redshift window, 80 have an incomplete
Lim–Tempel match. In 74, at least one member is absent from Lim itself.
In six, every CG member is individually listed in Lim and Tempel. Paper I
removed a whole Lim host if any member lacked a Tempel counterpart, even
outside the CG. Three of these six are recovered. The optional
`audit/check_lim_tempel.py` checks both the historical table and the effect
of reintroducing partially observed comparison hosts. The reconstruction in `completed.py` uses HMCG redshifts,
Tempel absolute magnitudes where available and a halo mass calibration
based on BGG luminosity and the magnitude gap. An approximate membership
test, a cut on the magnitude span and a search for brighter neighbours
retain 50 CGs. `data/hmcg_restored.csv` gives the outcome for each of the 257
(rebuilt with `--rebuild-registry`). The ordinary hosts whose BGG has a
brighter neighbour that Lim et al. lack are left out (65 of 980), and so are the
single galaxies of the field in the same case.

The `completed` block of `output/cores/results.json` has the keys of
`stellar_mass`, plus `halo` (main sample) and:

* `selection`: how many CGs and members were lost and recovered, and how often the rule agrees with Lim et al.;
* `samples`: headline contrasts for the CGs matched in full, the recovered ones and both;
* `radial_effect` compares the same massive satellites before adding either distance (`without`), at fixed projected radius (`radial`) and with the neighbour distance as well (`distance`). The primary fit retains halo mass. The parent fit and its two subsets by catalogue coverage omit halo mass and use radii in kpc. The changes `radius_shift` and `distance_shift` subtract the preceding fit, pairing the contributions of each host. `neighbour_only` and `radius_after_neighbour` reverse the order to check the attenuation due to projected radius. Figure 2 displays all three steps of the original sequence for both partitions of the parent sample. `primary_low` holds the low-mass contrasts without any distance. The comparison `incomplete_minus_complete` accounts for the shared ordinary controls.
* `heterogeneity` compares slopes against a shared ordinary prediction. The intervals include ordinary-fit uncertainty. Permutations and single-CG deletions condition on that prediction. `satellites_in_lim` repeats the slopes for the recovered CGs whose satellites are all in Lim, `conservative` for those kept by `conservative_recovery`.
* `variants`: the same headline when each choice of the recovery changes;
* `unmeasured` gives missing-data scenarios at a fixed ordinary expectation, retaining measured masses and predicting missing masses from luminosity. `to_close` counts the additional quenched satellites that would erase the low-mass deficit at fixed radius, `to_close_distance` after adjustment for the neighbour distance.
* `active_low` and `inner_low` compare the log sSFR of star-forming low-mass satellites and the quenched fractions inside half the halo radius.
* `physical` uses `neighbourhood.py` for projected distances in proper kpc. It includes separate and pooled fits, joint early-type and quenched fractions, and fixed-target direct matching within each BGG luminosity range. `inner` repeats the fit inside half the halo radius, and `direct.model` applies the fit to the targets of the direct match (`model_unmatched` to the others). `self_count` and `self_count_high` count the ordinary satellites that are their own nearest neighbour below and above the mass division. `leave` and `leave_high` use the next neighbour for them. `auto` gives the excess of massive quenched early types with three morphological classifications, for the CGs matched in full in the main volume. `dn4000` compares the 4000 Å break of all massive quenched early types, known for all but one of them, and `dn4000.halpha` does so for early types with weak Hα emission. `dn4000.young` counts those with a break below 1.55. `medians` gives the median neighbour distance per satellite on either side of the mass division, whereas the medians in `groups` count each host once. `ordinary_trend` gives the predicted fraction of massive quenched early types in ordinary groups alone at the quartiles of the neighbour distance, with and without the host richness. `richness` adds the host richness to the fits of massive quenched early types. `roles` uses `host_contrasts.py` to subtract the BGG contrast from the massive satellite contrast with host covariance retained.
* `physical.weights` and `parent_sample.weights` (`group_weights.py`) repeat the contrasts with equal weight per satellite (`satellites`) and per group (`groups`), without (`radial`) and with the neighbour distance (Table B.9). `hosts` describes the ordinary hosts with one and with at least eight massive satellites. `companions` separates the CGs with a single classified massive satellite (`single`) from the others (`several`) and repeats the group-weighted contrasts without the former (`without_single`). `physical.weights_kpc` is the group-weighted excess of the primary sample with the covariates of the parent sample, which has no halo mass.
* `physical.pooled.{low,high}.direct.support` reports the number of comparable hosts, radial coverage, covariate balance and fits on matched and unmatched targets. The restricted fits count each distinct matched control once. In both the primary and parent samples, `direct.radial_controls` counts distinct controls matched without neighbour distance to the targets retained with it. Direct matching gives each target unit weight, split among its matches. `unmatched_by_radius` describes the targets without a match inside and outside x = 0.15, and `far_ordinary` checks the ordinary model where neighbours are distant.
* `physical.pooled.{low,high}.direct.tolerances` repeats the direct match with other tolerances on the neighbour distance (Table B.5).
* `joint` compares the low-mass quenched fraction and the high-mass quenched early-type fraction, using paired host influences for changes in model and catalogue selection. It includes uniform DR16 fits, stricter membership cuts, missing-morphology assignments, a four-state multinomial fit (Table B.1) and the joint radial contrasts in Table B.2. `quenched_by_class` separates low-mass quenched spirals from quenched early types. `early_types` compares the fraction of early types at high mass without (`radial`) and with the neighbour distance. The `spirals` and `among_quenched` blocks give the quenched fraction among spirals and the early-type fraction among quenched galaxies. `association` tests the CG × quenching interaction in the early-type model. `spiral_difference` compares the active and quenched spiral contrasts using their joint multinomial covariance. The same diagnostics are available under `parent_sample`.
* `thresholds` varies the lower mass cut or the sSFR threshold separately in the two massive samples, using both distances.
* `radius` reports the paired shift from adding projected radius at fixed sample membership. `distance_checks` varies the radial law, restricts both samples to quartets, checks the apparent magnitude cut on the Tempel scale or drops the CG that shares a Lim host with another one (`no_overlap`).
* `within_cg.paired.joint` counts CGs with both a star-forming low-mass companion and a massive quenched early type. Its exact expectation and variance condition on the counts in each mass and BGG luminosity range.
* `neighbours` retains the earlier comparison using distance in units of r200c, capped at six halo radii. `beyond_r200` keeps systems without a bright neighbour inside r200c on both sides.
* `unselected_hmcg` repeats the comparison at fixed radius in kpc for all 257 HMCGs. `left_out` holds the 97 CGs outside the sample, divided into the 46 whose members are all identified but split over several Lim hosts (`only_multi`) and the 51 others (`not_multi`, including 21 failed reconstructions with multiple known hosts), `selected_minus_left_out` their difference with the 160, and `same_dispersion` this difference among CG satellites at fixed velocity dispersion.
* `parent_sample` adds the neighbour distance to the comparison in kpc and extends it to massive quenched early types. The 160 primary CGs and 97 others partition the same parent sample as the 177 CGs with no member missing from the Lim–Tempel catalogue (`complete`) and the 80 with missing members (`incomplete`). The suffixes `_complete` and `_incomplete` subdivide `selected` and `left_out`. A CG with no missing member can span multiple Lim hosts. Six of the 80 have all their members in Lim but lose a host at the Tempel cross-match. `classes` fits the four combinations of quenching and morphology for the massive companions (Table B.1), and `early_types` is defined as in `joint`. `colour` compares the g−r colour of massive quenched early types, which is known for all of them. `surface_brightness` splits the CGs at their median group surface brightness, and `next_neighbour` replaces the distance of the ordinary satellites that are their own nearest neighbour.
* `parent_sample.checks` varies the stellar-mass cut, the requirement for Lim non-centrals, and the availability of measurements for **all** companions before the mass cut. `centre_only` compares CGs missing only the apparently brightest member in Lim with those that miss none. Each difference is with minus without missing members, with shared controls. `same_composition` instead compares CG companions alone, standardised to the CGs with no missing member. `measurement` repeats this at fixed g−r colour and with weak Hα emission in place of a low sSFR. `changed` counts the companions that change class with Hα.
* `parent_sample.factorial` compares CG companions alone with the parent covariates, fitting a separate intercept for each of the four combinations of selection and coverage. Table B.10 reports other minus primary and missing minus no missing member after averaging predictions over the same companions. The interaction is the difference of coverage contrasts in percentage points. The `colour` fit also includes g−r.
* `parent_sample.trend.slopes.conditional` conditions on each CG's quenched count. Only the 146 CGs with both active and quenched companions contribute. Both this and the preceding comparison use `parent_coverage.py`.
* `parent_sample.trend` (`parent_trend.py`) follows quenching with stellar mass in the CGs without and with missing members. `contrasts` gives both sets against one ordinary reference below and above 10¹⁰ M☉. `slopes` compares CG companions with one another: the difference per dex (with minus without missing members) in the slope of the log odds of quenching, for all CGs, the primary sample (`selected`), the others (`left_out`), the CGs with every companion measured (`measured`) and those where only the brightest member is missing from Lim (`centre_only`). `halpha` repeats this with weak Hα emission (equivalent width above −3 Å) in place of a low sSFR. `without_one` is the range when one CG is left out. `bins` holds the points of Figure 5.
* `parent_sample.direct` uses three to ten distinct ordinary hosts per target. The tolerances are in `calipers`. The match in kpc uses absolute BGG magnitude in place of halo mass. `radial` omits neighbour distance and `radial_same` does so for the same targets as the five-variable match. The paired change and the differences between CGs with and without missing members share host bootstrap draws. `noncentral` rematches Lim non-centrals on both sides.
* `parent_sample.missing` separates GZ1 assignments with known quenching status from photometric predictions for objects lacking both a mass and an sSFR, whether or not they have a GZ1 class. The photo fit uses measured ordinary satellites. Its intervals condition on the predicted values. `photo.check` compares predicted and observed joint fractions in measured CG companions. `photo.all_joint` is the difference between the two sets of CGs if every companion added in those with missing members is a quenched early type. `photo.all_but_spirals` does the same but keeps the GZ1 spirals, which cannot be quenched early types (`spirals` counts those added in the CGs with missing members).
* `magnitude_limit` (`completeness.py`) puts back the 11 CGs dropped whole because one member lies just beyond the three-magnitude limit, and counts satellites within 3.0 or 2.7 mag on both sides. `scan` repeats this for common limits from 3.0 to 2.5 mag, and `edge` gives the share of low-mass satellites within 0.15 mag of the limit in our photometry, in that of the HMCG (`own`) and after putting the CGs back (`completed`). `retained` gives the counts added after each satellite cut. `selection.audit` compares the reconstruction criteria with catalogue selection on the CGs with no missing member.
* `colour` (`completeness.py`) gives the satellites without a measured sSFR the quenched probability of ordinary satellites with the same colour and luminosity, and repeats the slopes of `heterogeneity`. `satellites_in_lim` does this for the recovered CGs whose satellites are all in Lim, and `no_colour` counts the satellites without a colour.
* `common_quartets` uses the same Tempel photometry and neighbour search on both sides. The compact targets are held fixed before and after each ordinary veto. The `common_low` and `common_r100` blocks hold the CG targets fixed across angular and halo-scaled apertures (0.72 and 1.0 r200c respectively). The latter reports the angular minus fixed shift for both mass ranges. In each row of Table B.8, `high.joint` gives the excess of massive quenched early types without (`radial`) and with the neighbour distance, and by direct matching (`direct`). These matches omit neighbour distance and require the same BGG luminosity range, with all other tolerances unchanged.
* `one_criterion` (`one_criterion.py`) compares the CG satellites of both samples with those of the central quartets of ordinary groups, by the HMCG criteria that they meet (Sect. 3.6, Figure 1 and Table B.11). The `compact` quartets meet the surface brightness limit but not the isolation criterion, the `isolated` ones do the reverse, and those of `neither` meet none. `all` uses every ordinary satellite. `both` has the few quartets that meet the two. They are not typical, because the hosts of HMCGs are not ordinary groups, and no other block uses them. Each reference has its counts below (`low`) and above (`high`) the mass division, with the median radius, richness (BGG included) and neighbour distance per satellite and the share of CG satellites with more distant neighbours than 95% of its own (`cg_beyond`). It also has four contrasts at fixed radius: massive quenched early types (`joint`), massive quenched galaxies (`Q`), massive early types (`E`) and low-mass quenched galaxies (`low_Q`). `difference` is the contrast with the isolated reference minus that with the compact one, pairing the CG satellites. `effects` compares the ordinary quartets that meet one criterion with those that meet neither. `additive` compares the CGs with the sum of the two effects in log odds. `strict` applies the isolation criterion down to 3.0 mag, `distance` adds the neighbour distance, `checks` has direct matching and equal weight per group, and `same_brightness` adds the surface brightness of the group.
* `primary_checks` (`primary_checks.py`) looks for the origin of the excess in the primary sample. `by_radius` gives the ordinary fractions in bins of radius and halo mass at the stellar masses and redshifts of the CG satellites, with the counts of the latter (`cg`, `cg_events`). `inside_outside` compares the satellites inside and outside the 110 CGs matched in full, each set with ordinary satellites at its own radii (`all`), and repeats this for the hosts that have both (`shared`). The latter block also has equal weight per group, the range when one host is left out (`without_one`), the number of hosts where the two sets overlap in radius (`overlapping`) and the satellites in the six hosts that have the most outside (`largest`). For massive satellites, `without_rich` keeps CG hosts with at most 20, 15, 12 and 10 eligible galaxies in turn, leaving the ordinary sample unchanged. `compact_hosts` compares the inside-minus-outside differences for CGs (`cg_difference`) and for ordinary hosts with a compact, non-isolated quartet (`difference`). Both use the remaining ordinary hosts as the reference. `change` subtracts the second difference from the first. `group_trends` gives the slope per dex of the log odds in CGs with surface brightness, size, velocity dispersion and crossing time, relative to the ordinary fit.
* `other_spectra` (`other_spectra.py`) shows how far the contrasts of massive quenched early types depend on the measurements that the main DR16 query leaves out, for the `primary` and `parent` samples. `main_query` repeats them without the galaxies that owe a value to the two SDSS extracts described under *External data caches*. `predicted` instead adds the galaxies with a GZ1 class but no usable sSFR. Measured masses are kept, and ordinary satellites of the same colour and luminosity give the others and the quenched fractions. `all_quenched` assumes that every early type added in this way to the 80 CGs with missing members is quenched. `calibration`, `agreement` and `census` describe the predictions, the raw and debiased votes, the number of additions, the spectra of the galaxies that still lack an sSFR and the predicted galaxies whose class rests on raw votes (`predicted_from_raw_votes`).
* `surface_brightness.high` repeats the contrast of massive quenched early types without the satellites whose light their CG needs to meet the surface brightness limit. `referee_checks.bgg_conformity.change_high` gives the change of this contrast on adding the mass and quenching status of the BGG.
* `conservative_recovery` excludes recovered systems split over several known Lim hosts or with all members individually present in Lim.
* `matched_cores` and `sound_cores`: the matched-core comparison with the recovered CGs added, or without the cores in hosts with a wrong BGG.

The tables `output/cores/completed_*.csv` list the 160 CGs (`groups`), their 444
classified satellites (`satellites`), the distance from each BGG to its nearest
bright neighbour (`neighbours`), quartet radii and nearest vetoing neighbour
distances (`quartet_vetoes`), the outcome of the two HMCG criteria for the
quartets of ordinary groups (`ordinary_quartets`), the satellites inside and
outside the CGs matched in full (`host_satellites`) and the figure data. In
`completed_neighbours.csv`,
`distance_kpc` measures the uncapped proper projected distance to the
bright galaxy identified by `neighbour_objid` (64-bit integer), and
`second_kpc` the distance to the next one. The flag
`internal` is undefined for reconstructed hosts. The legacy `distance`
is in units of r200c. Infinity indicates no detection within the search radius.
Hosts of recovered CGs have the negative HMCG number.

The template takes every halo result from `completed`. The matched-core
results come from the 75 CGs matched in full. The sections below describe the
same analysis for the 110 CGs matched in full (`stellar_mass` and `halo`
blocks), and their counts refer to this smaller sample.

### Stellar mass, projected radius and the field

The 75 CGs in the Paper I volume define the main sample. The matched-core
selection and the halo map use only this sample. A separate set of 35 CGs
with fainter BGGs comes from 436 additional hosts. The extension has its
own pool of 358 ordinary hosts. See `output/cores/extension.csv` for all
144 members, including BGGs and satellites without joint measurements.

For the 110 CGs matched in full, the main and additional samples contribute
60 + 57 low-mass and 163 + 37 higher-mass satellites. `stellar_mass.main`,
`.extension` and `.combined` report the separate fits and a pooled fit with
a catalogue indicator. The mass division was chosen after inspection.

### Parent companion catalogue

`output/cores/completed_parent.csv` contains all 882 companions of the 257 CGs
and the 5201 eligible ordinary satellites before any measurement cut. Read
`objid` and the nullable `centre_objid` as 64-bit integers. Negative `host`
values are the HMCG number with a minus sign, positive ones are ordinary hosts.
The parent redshift cut uses the brightest member by absolute magnitude, while
the centre for R and D is the brightest in apparent HMCG r. The duplicate of
the brightest member of HMCG 181 is excluded. Both IDs are masked in the
neighbour search. For CG companions, `selected` marks the primary sample,
`complete` the CGs with no member missing from the Lim–Tempel catalogue, `centre_in_lim` the presence of the apparent
centre, `same_centre` agreement between rankings, `nlim` the number of known
Lim hosts and `sep_arcsec` the minimum angular separation within the CG.
The flags `in_lim` and `central` refer to the individual galaxy on either side.

`mass` and `log_ssfr` are base-10 logarithms in solar masses and inverse
years. `M_r` and `colour` give Tempel absolute magnitude and g−r, and
`ew_halpha` the Hα equivalent width in Å (negative in emission). `common.halpha_width` takes
it from the SDSS table and fills the gaps with the line table of the Paper I catalogue. `mu` is the
surface brightness of the CG in mag arcsec⁻² (blank for ordinary groups).
`radius_kpc` and `distance_kpc` are projected proper distances. `next_kpc`
differs from `distance_kpc` only where an ordinary satellite is itself the
nearest neighbour, and then gives the distance to the next one. `log_r` and
`ld` are their base-10 logarithms. A blank D identifies an ordinary host
without classified satellites in the comparison. `classified` requires
stellar mass and both DR16 classifications. `Q`, `E` and `joint` mark quenching,
early type and their intersection. `new_spectrum` marks the galaxies that take
their mass and sSFR from another spectrum than the main DR16 query, and
`new_votes` those whose votes were found by photometric identifier. The table contains the covariates for
the main fits and matches. The following call also reads the HMCG and Tempel
catalogues for the brightness and environment checks.

```python
import pandas as pd
from src.cores import parent_sample

rows = pd.read_csv("output/cores/completed_parent.csv", float_precision="round_trip",
                   dtype={"objid": "int64", "centre_objid": "Int64"})
parent = parent_sample.compare(rows)
```

In `completed.parent_sample`, `weight_checks` gives equal weight to groups
on each side in turn and compares groups with one massive companion and
classifications for all companions. `trend.brightness` counts Tempel spectrum
identifiers for companions without an sSFR and repeats the fits after omitting
companions brighter than HMCG r = 14.5. The changes use paired estimates
clustered by host. `density` counts Tempel galaxies, including CG members,
within 1 proper Mpc of the HMCG centre and ±1000 km/s of the brightest
apparent member in its rest frame. The full pipeline also computes
`primary_overlap` by matching the primary and parent samples by SDSS ID.
It computes `trend.ordinary` from the classified DR16 controls using the same
model for the mass dependence of quenching as for CG companions. A host is
flagged if a Tempel galaxy absent from Lim is at most three magnitudes fainter
than the BGG, within its projected r200c and less than 1000 km/s away in
rest-frame velocity. This search establishes proximity only. The original
spline fit to the primary controls remains in `completed.heterogeneity.incomplete_hosts`.

### Manuscript tables and figures

Table 2 uses the primary sample in `completed`. The first row
of each mass range omits both distances (`radial_effect.primary`
and `radial_effect.primary_low`). Both mass ranges
compare the fractions of quenched satellites, early types and quenched early
types on the same galaxies. The CGs matched in full and the recovered CGs have
separate rows. Figure 2 shows
the wider split between CGs with and without missing members.
Figure 1 gives the excess of massive quenched early types in both samples for
each choice of ordinary satellites. Its first three rows use all of them, with
equal weight per satellite (`radial_effect`, `joint.high.radial`,
`physical.pooled.high.joint` and `parent_sample.all.high`), with equal weight
per group (`physical.weights`, `parent_sample.weights`) and by direct matching
(`physical.pooled.high.direct`, `parent_sample.direct`). The last three use the
central quartets in `one_criterion`, at fixed radius only.
Figure 2 and Tables B.6 and B.7 use `completed.parent_sample` for the
two partitions of the 257 HMCGs and the checks on missing measurements.
Table B.1 gives the four classes of massive satellites in the primary and
parent samples (`joint.multinomial` and `parent_sample.classes`). Table B.2
separates the BGG luminosity ranges and the two routes into the sample. Tables
B.4 and B.5 give the balance after matching and the sensitivity to the
neighbour-distance tolerance. Three rows of Table B.7 vary the measurements: the
main DR16 query alone, predicted classes (both in `other_spectra.parent`) and
photometric estimates (`parent_sample.missing.photo`). Table B.11 uses
`one_criterion`.

Figure 3 uses `output/cores/completed_mass_field.csv`, for quenched galaxies
(`outcome` `Q`) and quenched early types (`joint`). The file also holds the
early-type fraction (`E`). The top panels show observed CG fractions and a
smooth ordinary prediction, with the matched field. The bottom panels give CG minus ordinary residuals
in percentage points with host-clustered intervals. Figure 5 has the same
format for quenched companions of the parent sample, in the 177 CGs with no
missing member and the 80 with missing members. It uses
`completed.parent_sample.trend.bins`.

In Figure 4, the blue squares are ordinary predictions at each radial bin's
CG covariates (`local`, `local_lo`, `local_hi` in the `cg_bin` records of
`completed_radial_profile.csv`). The curve holds the covariate distribution
fixed across radii. Panel (a) shows quenched satellites (`outcome` `Q`) and
panel (b) quenched early types (`joint`). The file also has `Q` at high mass. The middle panels show the fraction of satellites with
direct matches. The grid in halo mass and radius (`completed_halo_cells.csv`) is no
longer in the paper. `python -m src.cores.figures --all` still draws it.

### Parallel calculations for the 110 CGs matched in full

The `stellar_mass.within_cg` block uses the fitted probabilities and host
influences from the corresponding smooth fit for 110 CGs. `output/cores/within_cg.csv` lists the 317 CG
satellites with both measurements. Read `objid` as a 64-bit integer.
`extra` marks the extension, `upper` the high-mass range and `mixed` the
64 CGs with both ranges. `pQ` and `pE` are individual probabilities on [0,1].
The paired analysis gives each of these CGs equal weight on both sides.
The Q minus E contrast retains the cross-outcome and cross-mass covariance.
The coexistence expectation conditions on observed Q counts by catalogue
and mass range, and on each host's two counts. Its finite-population
variance includes the covariance of distinct hosts under reassignment.

`completed.isolation.direct` is no longer in the paper. The analogous calculation for 110
CGs uses `stellar_mass.isolation.direct`. Both require matches in three
distinct hosts with isolated quartets, then find matches for those same
targets among all hosts. `matched_isolated` records this common support
in the satellite table. `fixed_ssfr` uses a fixed threshold of 10⁻¹¹ yr⁻¹,
`available_ssfr` retains measured satellites without GZ1, and
`isolation.strict_rich` adds richness and restores the three-magnitude veto.

### Host membership and other selection checks

Appendix C uses `completed.membership` for the 160 systems. The corresponding
block for the 110 CGs matched in full is `stellar_mass.membership`. Each
CG is classified by the other members of its host before requiring galaxy
measurements. The `other_members` column in `completed_satellites.csv` distinguishes
`none`, `fainter_only` (all additional members more than three magnitudes
fainter than the BGG) and `eligible` (at least one within that limit).
This differs from the isolation test within three CG radii. The `rows` block
includes CG counts, median BGG redshift, median gapper velocity dispersion
in km/s and the raw counts for Table C.1. The `low` and `high` comparisons
average observed minus predicted fractions over satellites, clustering by
host and retaining the covariance from the shared Figure 3 fit. The separate
`different_bgg` block checks feasibility outside the 110 CGs. It excludes
both BGGs and matches within the host without replacement to satellites
outside all HMCGs, using the mass and log-radius tolerances in `halo.py`.

Three further blocks of `completed` support the discussion. `radius`
repeats the pooled quenching fit with and without the radial terms in the
stellar mass ranges of published comparisons that do not match projected
radius. `isolation.isolated_hosts` keeps the CG satellites but restricts the
ordinary hosts to those whose central quartet is locally isolated, and
`isolated_shift` gives the resulting change of each contrast.
`velocity` asks whether projection could produce the low-mass quenching
deficit. `speed` is the CG minus ordinary difference in the mean absolute
line-of-sight offset from the BGG, in units of the circular velocity at r₂₀₀c
(`speed_main` and `speed_extension` treat the two catalogues separately), and
`beyond` the difference in the share of offsets above that velocity, in
points. `slow` and `fast` repeat the quenching contrast on either side of the
median offset of the CG satellites (`cut`). In `completed`, `interlopers`
gives the share of these satellites that would have to be projected field
galaxies to produce the whole deficit at fixed neighbour distance (`field`),
or the share if none of them were quenched. The test is sensitive to unrelated galaxies beyond about
eight virial radii and to first infall through the inner halo. It does not
detect nearer interlopers, whose offsets resemble those of satellites.

`output/cores/visual_check.csv` lists the seven low-mass satellites of the
75 main CGs classified E in GZ1 and star-forming by total sSFR. The unit
is the HMCG identifier, RA and Dec are in degrees and the SDSS object ID
is a 64-bit integer. The inspection list leaves classifications unchanged.

### Compactness, local isolation and proximity to other groups

The diagnostic figure `fig_cores_environment.pdf` compares four disjoint populations. All have a projected distance
D₄ ≥ 1.5 Mpc to the nearest other Lim group with at least four catalogue
members and |c Δz| ≤ 1,000 km/s. Local isolation is measured separately by
the absence of another bright galaxy within three times the enclosing radius
in the reconstructed HMCG test. This galaxy can belong to the same host.

The 59 CGs and 67 non-isolated compact cores are compared with 27 locally
isolated and 91 non-isolated whole ordinary groups of mean pair separation
400–600 kpc. The selection, sensitivities and host-clustered estimates are
in `output/cores/results.json` under `environment`. The table
`output/cores/environment.csv` lists the 244 hosts, their nearest group,
local isolation, the presence of a disqualifying neighbour within the
same host and the isolation aperture in kpc and in units of r₂₀₀c. The diagnostic figure uses
`environment.paired`. In each stellar mass bin, both the counts and the
adjusted contrasts require satellite status, a GZ1 E/S class and an sSFR.
The low-mass cut is log₁₀(M★/M☉) < 10. The results with separate measurement
requirements remain available in the JSON.

The halo map uses all 75 CGs and the full pool of 622 ordinary
groups, without a D₄ cut. This original sample has 223 CG satellites and
3,706 ordinary satellites. The paper uses the corresponding `completed.halo`
calculation for 111 CGs and 603 ordinary groups, with 317 and 3,558 classified
satellites, respectively. All radii are projected. The two comparisons
answer different questions.

* The main comparison uses `halo.low` and `halo.high` to predict ordinary fractions at
  the stellar mass, BGG redshift, halo mass and projected R/r₂₀₀c of each
  CG satellite. Host-level scores account for shared hosts across outcomes
  and mass bins. Other keys check physical radii, an alternative centre,
  direct matching and changes in the stellar mass cut.
* The grid in halo mass and radius is a diagnostic figure, no longer in the paper. It uses
  the scaled rows of `output/cores/completed_halo_cells.csv`, and `halo_cells.csv` holds those of the 75 CGs. Each
  ordinary cell is compared to the full CG sample in its stellar mass bin
  after standardising stellar mass and BGG redshift. The column `cg_inside`
  counts actual CG satellites in the cell. The CSV also contains the grid in
  kpc. Similar fractions do not establish equivalence or a unique location.

The analysis fits the central-quartet models separately in the main catalogue
and in 436 additional hosts with fainter BGGs. The latter use sSFRs from
`common.dr16`, i.e. `SDSS_withAGN` in the processed sample with its gaps filled. Coverage and sSFR estimates differ
between the catalogues. The member data in `data/supplementary_hosts.csv.gz`
allow an offline run. To regenerate this subset from the full Lim–Tempel
file, use `python -m src.cores.run --rebuild-supplement` with the same
`LIM_TEMPEL` setting as for the registry. The original host exclusions apply.
The `environment.neighbours` results distinguish bright neighbours in the
same host, outside the host, or both. The `ordinary_halo` fits exclude
hosts sharing any member with an HMCG in each catalogue.

After rendering, check the manuscript and analysis together with

```bash
PYTHONPATH=.:src .venv_clean/bin/python audit/consistency_gate.py
PYTHONPATH=.:src .venv_clean/bin/python -m pytest -q
```

## Repository layout

```
CG_Gals/
├── data/                 # input catalogues (CG4, controls, parent PC, caches)
│   └── attic/            # retired files — never read by code
├── src/                  # analysis pipeline
│   ├── cores/            # Paper II cores revision (samples, models, figures)
│   ├── main.py           # entry point: analyses + paper rendering
│   ├── config.py         # paths, flags (REBUILD_SAMPLE, RENDER_PAPER_ONLY, ...)
│   ├── identity.py       # canonical objid/group identity layer
│   ├── sample_construction.py  # Control4C regeneration from PC_Gals
│   ├── primary_contrasts.py    # CG4 vs each control (primary inference)
│   ├── matched_controls.py     # deduplicated matching + group-level primary
│   ├── host_controlled.py      # within-host CG-member experiment
│   ├── paper_template/   # Jinja2 LaTeX template (A&A)
│   └── utils/            # shared helpers
├── audit/                # 2026 statistical-audit records and verification
├── analysis/gary_r2/     # 2026-09 revision-round diagnostics and checks
├── results/diagnostics/  # read-only diagnostic tables + diagnostics_gary_r2.json
├── tests/                # pytest suite (identity, samples, inference, render)
├── output/               # generated results.json, figures, paper/
└── notebooks/            # exploratory notebooks (not part of the pipeline)
```

## Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or requirements.lock for exact pins
python audit/run_full_pipeline.py      # analyses + paper from cached sample
python audit/run_full_pipeline.py --rebuild   # additionally rebuild the
                                              # processed sample (SDSS query,
                                              # falls back to the cache)
pytest                                 # invariants and render smoke tests
```

`python -m src.main` honours the flags in `src/config.py`
(`RENDER_PAPER_ONLY = True` renders the paper from the existing JSON without
re-running analyses). The paper is compiled to `output/paper/paper.pdf`
with pdfLaTeX, the `microtype` package and BibTeX. The online supplement
is built only when `BUILD_SUPPLEMENT` is set. Every stochastic step uses a
fixed, documented seed. `output/results.json` and `output/results_build.json` retain the legacy
calibration and diagnostics. The full pipeline then runs the satellite
analysis and builds the manuscript from `output/cores/results.json`.

Paths resolve from the checkout containing `src/config.py`. For an unusual
layout, set `CG_GALS_ROOT` to an absolute checkout path containing `src/` and
`data/`; the value is validated at import time. `audit/run_full_pipeline.py`
always pins this variable to its own checkout so it cannot read another copy.

## External data caches

The galaxy-size analysis (`src/size_data.py`, `src/size_analysis.py`) uses two
external catalogues fetched on first run and cached under `data/`:

- **SDSS DR16 Petrosian and seeing columns** (`data/sdss_size_columns.csv`):
  `petroR50_r`, `petroR90_r`, their uncertainties, `petroRad_r`, the field
  seeing `psfWidth_r`, and the DR7 cross-match identifier `dr7objid`.
- **Simard et al. (2011, ApJS 196, 11) structural subset**
  (`data/simard2011_subset.csv`): pure-Sérsic half-light radii and indices
  from VizieR `J/ApJS/196/11`, with a CDS FTP fallback into
  `data/simard2011_raw/` (gitignored).

- **MPA-JHU 4000-Å break** (`data/galspecindx_dr12.csv`): `d4000_n` and
  its uncertainty from DR12 `galSpecIndx`, keyed by the stored DR12
  `specObjID` (`src/spectral_indices.py`); descriptive use only. It covers
  the quartets of Paper I. On 26 December 2026 we asked SDSS for the 638
  other massive quenched early types of the 160 CGs and their controls
  (`data/galspecindx_dr12_quenched_early.csv`). That second file holds a
  single class of galaxies. Never use it to compare classes.
- **Other SDSS spectra** (`data/sdss_dr16_other_spectra.csv`): every DR16
  spectrum within 3 arcsec of the galaxies that lack a stellar mass or an sSFR
  in `processed_sample.pkl`, with their MPA-JHU values where they exist. It
  covers the Paper I catalogue, the additional hosts and the members of the 257
  CGs (1,611 galaxies). `processed_sample.pkl` holds only galaxies whose primary
  spectrum has both MPA-JHU values and Galaxy Zoo votes of its own.
- **Galaxy Zoo 1 votes by photometric identifier**
  (`data/sdss_dr16_gz1_votes.csv`): raw and debiased votes of all galaxies of the
  same catalogues, measured or not.

  `common.dr16` and `common.parent_catalogue` fill the gaps of the two older
  sources with these files and never change an existing value. Call them with
  `complete=False` for the former state. We queried SDSS for both files on 29
  December 2026. `python -m src.cores.other_spectra` repeats the queries and
  overwrites the files. No other step needs the network for them.

All fetches are idempotent: once the caches cover the sample's identifiers,
reruns are fully offline. The SDSS spectroscopic sample itself is cached in
`data/processed_sample.pkl`.

## Verification

`audit/verify_findings.py` re-checks every defect identified by the 2026
statistical audit against the current data, code and outputs
(`--write-md` refreshes `audit/FINDINGS_raw.md`; the curated record is
`audit/FINDINGS.md`). Open questions for the authors are tracked in
`OPEN_QUESTIONS.md`.
