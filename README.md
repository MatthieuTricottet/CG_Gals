# CG_Gals — Are galaxies in compact groups special? (Paper II)

Analysis pipeline and manuscript source for *"Are galaxies in compact groups
special?"* (Tricottet & Mamon, in prep.), the companion paper to
[Tricottet, Mamon & Díaz-Giménez 2025, A&A 699, A329](https://doi.org/10.1051/0004-6361/202451713)
(Paper I).

## Short Paper II (branch `codex/paper-ii-short`, December 2026)

The long version is archived at commit `15fceaf` on `paper-ii-cores`.
We compare satellite quenching and morphology around a common brightest
group galaxy (BGG). In the 110 CGs fully identified in Lim–Tempel, 97 of
116 low-mass satellites form stars, and 118 of 199 massive satellites
are both quenched and early type. The split at 10^10 solar masses is
exploratory. The manuscript also reports 50 CGs with reconstructed
membership and the combined sample of 435 classified satellites in 155
of the 160 systems. The two catalogue selections give different trends.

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
`within_cg.py` the comparison within hosts, `host_membership.py` the
exploratory tests in Appendix C, and `figures.py` the
manuscript figures and the diagnostic plots).

The individual stages can also be run separately.

```bash
./.venv_clean/bin/python -m src.cores.run        # output/cores/results.json + CSV tables (~1 min)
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
group comparison has 206 assignments and 205 complete pairs. The stricter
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
* `heterogeneity` compares slopes against a shared ordinary prediction. The intervals include ordinary-fit uncertainty. Permutations and single-CG deletions condition on that prediction. `satellites_in_lim` repeats the slopes for the recovered CGs whose satellites are all in Lim, `conservative` for those kept by `conservative_recovery`.
* `variants`: the same headline when each choice of the recovery changes;
* `unmeasured` gives missing-data scenarios at a fixed ordinary expectation, retaining measured masses and predicting missing masses from luminosity.
* `active_low` and `inner_low` compare the log sSFR of star-forming low-mass satellites and the quenched fractions inside half the halo radius.
* `physical` uses `neighbourhood.py` for projected distances in proper kpc. It includes separate and pooled fits, joint early-type and quenched fractions, and fixed-target direct matching within each BGG luminosity range. `inner` repeats the fit inside half the halo radius, and `direct.model` applies the fit to the targets of the direct match (`model_unmatched` to the others). `roles` uses `host_contrasts.py` to subtract the BGG contrast from the massive satellite contrast with host covariance retained.
* `neighbours` retains the earlier comparison using distance in units of r200c, capped at six halo radii. `beyond_r200` keeps systems without a bright neighbour inside r200c on both sides.
* `unselected_hmcg` repeats the comparison at fixed radius in kpc for all 257 HMCGs. `left_out` holds the 97 CGs outside the sample, divided into the 46 split over several Lim hosts (`only_multi`) and the 51 others (`not_multi`), `selected_minus_left_out` their difference with the 160, and `same_dispersion` this difference among CG satellites at fixed velocity dispersion.
* `magnitude_limit` (`completeness.py`) puts back the 11 CGs dropped whole because one member lies just beyond the three-magnitude limit, and counts satellites within 3.0 or 2.7 mag on both sides.
* `colour` (`completeness.py`) gives the satellites without a measured sSFR the quenched probability of ordinary satellites with the same colour and luminosity, and repeats the slopes of `heterogeneity`.
* `common_quartets` uses the same Tempel photometry and neighbour search on both sides. The compact targets are held fixed before and after each ordinary veto. The `common_low` block also fixes targets across apertures.
* `conservative_recovery` excludes recovered systems split over several known Lim hosts or with all members individually present in Lim.
* `matched_cores` and `sound_cores`: the matched-core comparison with the recovered CGs added, or without the cores in hosts with a wrong BGG.

The tables `output/cores/completed_*.csv` list the 160 CGs (`groups`), their 435
classified satellites (`satellites`), the distance from each BGG to its nearest
bright neighbour (`neighbours`), quartet radii and nearest vetoing neighbour
distances (`quartet_vetoes`) and the figure data. In `completed_neighbours.csv`,
`distance_kpc` measures the uncapped proper projected distance to the
bright galaxy identified by `neighbour_objid` (64-bit integer). The flag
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

Table 2 compares quenching below and above log₁₀(M★/M☉) = 10. The halo
fits use the same satellites for quenching and GZ1 morphology. The main and
additional samples contribute 60 + 56 low-mass and 163 + 36 higher-mass
satellites. `stellar_mass.main`, `.extension` and `.combined` in
`output/cores/results.json` report the separate fits and a pooled fit with
a catalogue indicator. The mass division was chosen after inspection.

Figure 1 uses `output/cores/mass_field.csv`. The rows labelled `both`
compare the 315 CG satellites with predictions from a continuous fit to
4,787 ordinary satellites, and with 60 stellar mass and redshift matches
per satellite in single-member Lim groups. The latter must pass the
relative luminosity cut for that CG. This field proxy is distinct from
Hickson isolation. The five plotted bins and the two broad summaries use
the same fit per outcome. The figure draws `cg` with its 95% interval
(`cg_lo`, `cg_hi`), `ordinary` with the uncertainty of the fit alone
(`ordinary_fit_lo`, `ordinary_fit_hi`) and `field`. The CG minus reference
differences and their intervals are in the same table (`ordinary_d`,
`ordinary_lo`, `ordinary_hi` and the `field_` columns) but are not drawn. The rows labelled `same_SDSS` repeat the
comparison with a common source for all measurements. Appendix B describes
uncertainty estimates, including reuse of field matches. The per-catalogue
field offsets are under `stellar_mass.field.Q.by_catalogue` and its E analogue.

Figure 2 shows the quenched fraction against projected halo radius, and
Figure B.1 maps the ordinary comparisons in projected halo radius and mass.
Figure 4 (`fig_cores_references.pdf`) uses `completed.physical`
for quenched, early-type and joint fractions, always on the same galaxies
within each row and mass range. The first three rows compare the fully
matched, recovered and combined samples to ordinary satellites at fixed
neighbour distance in kpc. The fourth row uses direct matches for 70
low-mass and 136 massive satellites in the fully matched sample.
The curves in Figure 1 use a single smooth fit across stellar mass.

The `stellar_mass.within_cg` block reuses the fitted probabilities and host
influences of Figure 1. `output/cores/within_cg.csv` lists the 315 CG
satellites with both measurements. Read `objid` as a 64-bit integer.
`extra` marks the extension, `upper` the high-mass range and `mixed` the
63 CGs with both ranges. `pQ` and `pE` are individual probabilities on [0,1].
The paired analysis gives each of these CGs equal weight on both sides.
The Q minus E contrast retains the cross-outcome and cross-mass covariance.
The coexistence expectation conditions on observed Q counts by catalogue
and mass range, and on each host's two counts. Its finite-population
variance includes the covariance of distinct hosts under reassignment.

Table B.3 uses `isolation.direct`. Require matches in three
distinct hosts with isolated quartets, then find matches for those same
targets among all hosts. `matched_isolated` records this common support
in the satellite table. `fixed_ssfr` uses a fixed threshold of 10⁻¹¹ yr⁻¹,
`available_ssfr` retains measured satellites without GZ1, and
`isolation.strict_rich` adds richness and restores the three-magnitude veto.

Appendix C uses `stellar_mass.membership`. Before requiring satellite
measurements, classify each of the 110 CGs by the other members of its
entire Lim host. The `other_members` column in `within_cg.csv` distinguishes
`none`, `fainter_only` (all additional members more than three magnitudes
fainter than the BGG) and `eligible` (at least one within that limit).
This differs from the isolation test within three CG radii. The `rows` block
includes CG counts, median BGG redshift, median gapper velocity dispersion
in km/s and the raw counts for Table C.1. The `low` and `high` comparisons
average observed minus predicted fractions over satellites, clustering by
host and retaining the covariance from the shared Figure 1 fit. The separate
`different_bgg` block checks feasibility outside the 110 CGs. It excludes
both BGGs and matches within the host without replacement to satellites
outside all HMCGs, using the mass and log-radius tolerances in `halo.py`.

Three further blocks of `stellar_mass` support the discussion. `radius`
repeats the pooled quenching fit with and without the radial terms in the
stellar mass ranges of published comparisons that do not match projected
radius. `isolation.isolated_hosts` keeps the CG satellites but restricts the
ordinary hosts to those whose central quartet is locally isolated,
`isolated_shift` gives the resulting change of each contrast, and `dn4000`
compares the 4000 Å break of massive quenched satellites.
`velocity` asks whether projection could produce the low-mass quenching
deficit. `speed` is the CG minus ordinary difference in the mean absolute
line-of-sight offset from the BGG, in units of the circular velocity at r₂₀₀c
(`speed_main` and `speed_extension` treat the two catalogues separately), and
`beyond` the difference in the share of offsets above that velocity, in
points. `slow` and `fast` repeat the quenching contrast on either side of the
median offset of the CG satellites (`cut`). `interlopers` is the share of
these satellites that would have to be projected field galaxies to produce
the whole deficit. The test is sensitive to unrelated galaxies beyond about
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
groups, without a D₄ cut (111 CGs and 603 groups in the paper). The common sample has 223 CG satellites and
3,623 ordinary satellites. All radii are projected. The two comparisons
answer different questions.

* The main comparison uses `halo.low` and `halo.high` to predict ordinary fractions at
  the stellar mass, BGG redshift, halo mass and projected R/r₂₀₀c of each
  CG satellite. Host-level scores account for shared hosts across outcomes
  and mass bins. Appendix B also checks physical radii, an alternative centre,
  direct matching and changes in the stellar mass cut.
* Figure B.1 uses the scaled rows of `output/cores/completed_halo_cells.csv`, and `halo_cells.csv` holds those of the 75 CGs. Each
  ordinary cell is compared to the full CG sample in its stellar mass bin
  after standardising stellar mass and BGG redshift. The column `cg_inside`
  counts actual CG satellites in the cell. The CSV also contains the grid in
  kpc. Similar fractions do not establish equivalence or a unique location.

The analysis fits the central-quartet models separately in the main catalogue
and in 436 additional hosts with fainter BGGs. The latter use sSFRs from
`SDSS_withAGN` in the processed sample. Coverage and sSFR estimates differ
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
(pdflatex + bibtex required; the online supplement only when
`BUILD_SUPPLEMENT` is set). Every
stochastic step uses a fixed, documented
seed; `output/results.json` and `output/results_build.json` retain the legacy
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
  `specObjID` (`src/spectral_indices.py`); descriptive use only.

All fetches are idempotent: once the caches cover the sample's identifiers,
reruns are fully offline. The SDSS spectroscopic sample itself is cached in
`data/processed_sample.pkl`.

## Verification

`audit/verify_findings.py` re-checks every defect identified by the 2026
statistical audit against the current data, code and outputs
(`--write-md` refreshes `audit/FINDINGS_raw.md`; the curated record is
`audit/FINDINGS.md`). Open questions for the authors are tracked in
`OPEN_QUESTIONS.md`.
