#!/bin/bash
# First, exploratory probes (annex of the report, failed leads included). Run after run_main.sh. Usage: bash run_probes.sh [python]
cd "$(dirname "$0")/scripts" || exit 1
PY=${1:-../../../.venv_clean/bin/python}; mkdir -p ../logs ../work; export PYTHONDONTWRITEBYTECODE=1
for s in p1_poisson p1b_cgcount p1c_expected p1d_robust p1e_null p2_profile p2a_vel p2b_cal p2c_orbit p2d_ana p2e_gal p5_eff p7_kin p8_ram p8c_faint p8d_mass p8e_host p9_law \
         p10_local p9b_law p10b_check p10c_check p10d_placebo p11_repl p12_completeness p12b p20_quick p21_chk p26_dv; do
  t0=$(date +%s); if "$PY" $s.py > ../logs/$s.txt 2> ../logs/$s.err; then r=ok; else r=FAILED; fi
  [ -s ../logs/$s.err ] && [ $r = ok ] && rm ../logs/$s.err; [ -f ../logs/$s.err ] && [ ! -s ../logs/$s.err ] && rm ../logs/$s.err
  echo "$s $r $(( $(date +%s) - t0 )) s"
done
