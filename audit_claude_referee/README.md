# Independent referee audit (2026-09-27)

Scripts are independent of `src/` (only data files are read). Run from this folder with
Python >= 3.10, numpy, pandas, scipy, statsmodels, scikit-learn, astropy. Each `aN_*.py`
writes its console output to the matching `aN_*output.txt`.

| Script | Report item |
|---|---|
| ac_common.py | shared loader (recomputes GZ1 classes, gapper sigma_v, quartet L, physical Lim id) |
| a1_samples_table4_splits.py | Table 1 counts, Table 4 refit, 16 split groups, Lim 3688, interlopers |
| a2_missing_ssfr.py, a2b_boss_duplicates.py | 394 missing sSFR rows: provenance, recoverability, MAR test |
| a2c_fibre_collisions.py | 55" crowding: quartet-only vs full Lim DR7 catalogue; refits |
| a2d_extreme_bounds.py | Table B.1 bounds; adjusted-model extreme assignments |
| a3_matching.py | Table 5 group match, galaxy-level match (App. G), algorithmic sensitivity |
| a3c_within_host.py, a9_pooled_match_host_dm3.py | within-host clogit replication + specification audit |
| a3d_radius_in_table4.py | BGG-centric radius as covariate in the between-sample models |
| a4a_gmm_kitagawa.py, a4b_quench_fixed_morph.py, a8_text_claims.py | sSFR boundary, -11 cut, Kitagawa (incl. mass-stratified), Q at fixed morphology+mass |
| a4c_halpha.py, a4d_halpha_early_types.py, a4e_whan.py | strong-Halpha deficit: reproduction and physical decomposition |
| a5_sizes.py | Simard sizes, GIM2D-bound fits, completeness/IPW/imputation bounds |
| a6_sigma_v_eiv.py, a7_fragility_isolated_tidal.py | sigma_v reliability, SIMEX, Table-5 fragility, isolated CGs |
| a7b_tidal_only.py, a7c_cluster_bootstrap.py | tidal-index entanglement; cluster bootstrap of Table 4 |
