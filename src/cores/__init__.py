"""Paper II revision built on compact groups of four to six galaxies and ordinary-group cores.

The package replaces the fixed-quartet comparison of the first Paper II draft
(CG4 against Control4B, Control4C and RG4) with:

* the 75 non-split HMCG compact groups of four to six members whose members are
  all Lim--Tempel members of one host, share its BGG and lie within three
  magnitudes of it (``registry``);
* ordinary-group cores built around the host BGG from its nearest eligible
  companions, selected by integer linear programming so that their
  multiplicity is balanced within bins of mean projected pair separation
  (``selection``);
* standardised galaxy-level contrasts with host-clustered errors and common
  host-bootstrap differences (``models``);
* an isolation study comparing whole compact groups, other compact groups,
  whole ordinary groups and disjoint cores (``analysis``);
* the halo analysis after reconstructing CGs with incomplete Lim–Tempel
  matches and cleaning the ordinary reference
  (``completed``). The manuscript takes every halo result from this block and
  keeps the compact groups matched in full for the matched cores only.

Run ``python -m src.cores.run`` from the repository root.  The run writes
``output/cores/results.json`` and the figures under ``output/cores/figures``;
``src/generate_report.py`` exposes the JSON to the manuscript template as ``K``.
"""
