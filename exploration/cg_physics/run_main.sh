#!/bin/bash
# Rebuilds every number and figure of the report from the catalogues (empty work/ included). Usage: bash run_main.sh [python]
cd "$(dirname "$0")/scripts" || exit 1
PY=${1:-../../../.venv_clean/bin/python}; mkdir -p ../logs ../work; export PYTHONDONTWRITEBYTECODE=1
for s in hostkin p6_ms p5b_eff p8b_low ext p13_ext p14_abund p14b_null p15_low p15b_spec p16a_flags p16_why p17a_flags p17_2x2 p18_scale p25_stress p30_inout p31_closure p32_scale \
         p19_orbvar p24_enc p27_vscale p22_fast p23_pairs p28_rates p26b_dv p29_halo p33_paper p34_misc p35_why_iso p36_surround p37_redshift p38_clusters p39_highmass p40_faint p41_interlopers p42_bggcg check_independent final_numbers figures t1_mass_or_property t2_large_sample t3_other_groups t4_version_16dec; do
  t0=$(date +%s); if "$PY" $s.py > ../logs/$s.txt 2> ../logs/$s.err; then r=ok; else r=FAILED; fi
  [ -s ../logs/$s.err ] && [ $r = ok ] && rm ../logs/$s.err; [ -f ../logs/$s.err ] && [ ! -s ../logs/$s.err ] && rm ../logs/$s.err
  echo "$s $r $(( $(date +%s) - t0 )) s"
done
