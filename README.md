# CG_Gals — Are galaxies in compact groups special? (Paper II)

Analysis pipeline and manuscript source for *"Are galaxies in compact groups
special?"* (Tricottet & Mamon, in prep.), the companion paper to
[Tricottet, Mamon & Díaz-Giménez 2025, A&A 699, A329](https://doi.org/10.1051/0004-6361/202451727)
(Paper I).

## Cores revision (branch `paper-ii-cores`, December 2026)

The current manuscript compares galaxies rather than groups, so it no longer
fixes the multiplicity to four. It compares the satellites of 75 compact
groups of four to six galaxies (HMCG catalogue of Díaz-Giménez et al. 2018;
non-split, sharing the BGG of their Lim–Tempel host, all members within
3 mag of the BGG) with ordinary-group **cores**: the BGG and its N−1 nearest
eligible companions, in 622 Lim–Tempel groups that share no galaxy with any
of the 462 HMCG systems.

| Sample | Definition | Configurations |
|---|---|---|
| CGs | HMCG systems with N = 4/5/6 (54/17/4) | 75 (250 satellites) |
| Matched cores | one core per group, N within size bins matched by integer programming | 138 (459 satellites) |
| Broad cores | BGG + 3 nearest eligible companions in every pool group | 622 |
| Whole ordinary groups | pool groups with 4–6 eligible members, fainter members allowed | 370 |
| Disjoint cores | matched cores outside the 370 whole ordinary groups | 105 |

The code lives in `src/cores/` (`registry.py` HMCG funnel, `selection.py`
cores and ILP, `models.py` standardised contrasts and bootstraps,
`analysis.py` galaxy properties and sensitivity checks, `environment.py`
local isolation and distances to other groups, `figures.py` the seven figures).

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
The main comparison uses the same 75 CGs first against all 622 quartets,
then against quartets in the 138 selected hosts and finally against the
selected cores of those hosts. A common bootstrap uses 3,999 draws.

The exploratory stellar-mass analysis is stored under `mass_split` in
`output/cores/results.json`. Its 14 satellite interactions have their own
Benjamini–Hochberg correction, separate from the 39 secondary mean contrasts.
The continuous fits use all measured satellites. The figure shows predicted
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

### Compactness, local isolation and proximity to other groups

Figure 6 compares four disjoint populations. All have a projected distance
D₄ ≥ 1.5 Mpc to the nearest other Lim group with at least four catalogue
members and |c Δz| ≤ 1,000 km/s. Local isolation is measured separately by
the absence of another bright galaxy within three times the enclosing radius
in the reconstructed HMCG test. This galaxy can belong to the same host.

The 59 CGs and 67 non-isolated compact cores are compared with 27 locally
isolated and 91 non-isolated whole ordinary groups of mean pair separation
400–600 kpc. The selection, sensitivities and host-clustered estimates are
in `output/cores/results.json` under `environment`. The table
`output/cores/environment.csv` lists the 244 hosts and their neighbours.
The figure gives observed counts alongside adjusted contrasts, referenced
to the CG satellites with measurements for each outcome. The low-mass cut
is log₁₀(M★/M☉) < 10. Similar estimates do not establish equivalence.

Appendix F fits the central-quartet models separately in the main catalogue
and in 436 additional hosts with fainter BGGs. The latter use sSFRs from
`SDSS_withAGN` in the processed sample. Coverage and sSFR estimates differ
between the catalogues. The member data in `data/supplementary_hosts.csv.gz`
allow an offline run. To regenerate this subset from the full Lim–Tempel
file, use `python -m src.cores.run --rebuild-supplement` with the same
`LIM_TEMPEL` setting as for the registry. The original host exclusions apply.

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
seed; `output/results.json` and `output/results_build.json` are regenerated
by the pipeline and feed the Jinja2 template — never edit
`output/paper/paper.tex` by hand.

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
