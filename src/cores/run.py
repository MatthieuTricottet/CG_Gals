"""Run the Paper II cores analysis: ``python -m src.cores.run [--rebuild-registry] [--quick] [--paper]``."""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from . import analysis as A
from . import models as M
from .environment import environment
from .halo import halo_comparison
from .stellar_mass import mass_comparison
from .completed import completed_comparison
from . import registry as R
from .common import OUT, ROOT, SEED, Z_MAX, M_LIM, parent_catalogue


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return _clean(obj.to_dict("records"))
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-registry", action="store_true")
    parser.add_argument("--rebuild-supplement", action="store_true", help="refresh disjoint low-z host sample")
    parser.add_argument("--quick", action="store_true", help="fewer bootstrap draws (development only)")
    parser.add_argument("--paper", action="store_true", help="also regenerate figures, TeX and the paper PDF")
    args = parser.parse_args(argv)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pc = parent_catalogue()
    reg = R.load_registry(rebuild=args.rebuild_registry)
    P = A.Populations(pc, reg)
    sys.path.insert(0, str(ROOT / "src"))
    import freeze_values

    freeze = freeze_values.load()
    boot = M.CommonBootstrap(pc.host, n_draws=199 if args.quick else 3999)
    res = dict(
        meta=dict(seed=SEED, z_max=Z_MAX, m_lim=M_LIM, n_boot=boot.n, n_boot_isolation=9999, quick=args.quick),
        funnel=R.funnel(reg),
        identity=R.identity_test(reg),
    )
    res["selection"] = A.selection_summary(P)
    print("selection", round(time.time() - t0, 1), flush=True)
    res["rules"] = A.selection_rules(P)
    print("rules", round(time.time() - t0, 1), flush=True)
    res["coverage"] = A.coverage(P)
    res["ladder"] = A.morphology_ladder(P, freeze, boot)
    print("ladder", round(time.time() - t0, 1), flush=True)
    res["context"] = A.host_context(P)
    res["multiplicity"] = A.multiplicity(P, boot)
    print("multiplicity", round(time.time() - t0, 1), flush=True)
    alternatives = A.alternative_selections(P)
    res["sensitivity"] = A.sensitivity(P, alternatives)
    print("sensitivity", round(time.time() - t0, 1), flush=True)
    res["radial"] = A.radial_models(P)
    hist = A.historical_samples(pc)
    res["properties"] = A.property_battery(P, hist)
    res["bgg"] = A.bgg_contrasts(P)
    print("properties", round(time.time() - t0, 1), flush=True)
    res["isolation"] = A.isolation(P)
    res["within_host"] = A.within_host(P)
    res["internal"] = A.internal_trends(P)
    print("isolation", round(time.time() - t0, 1), flush=True)
    res["hickson"], hick = A.hickson_criteria(P)
    res["environment"], groups, extra, quartets = environment(P, hick, args.rebuild_supplement)
    groups.to_csv(OUT / "environment.csv", index=False, float_format="%.8g")
    res["halo"], cells = halo_comparison(P)
    cells.to_csv(OUT / "halo_cells.csv", index=False, float_format="%.8g")
    res["stellar_mass"], field, extension, inspection, targets, radial_prof, radial_dist = mass_comparison(
        P, reg, extra, quartets,
        log_ml=round(res["environment"]["visibility"]["log_ml"], 2),
        log_ml_p84=round(res["environment"]["visibility"]["log_ml_p84"], 2),
        hick=hick,
    )
    targets.to_csv(OUT / "within_cg.csv", index=False, float_format="%.12g")
    field.to_csv(OUT / "mass_field.csv", index=False, float_format="%.9g")
    extension.to_csv(OUT / "extension.csv", index=False, float_format="%.10g")
    inspection.to_csv(OUT / "visual_check.csv", index=False, float_format="%.12g")
    radial_prof.to_csv(OUT / "radial_profile.csv", index=False, float_format="%.9g")
    radial_dist.to_csv(OUT / "radial_distribution.csv", index=False, float_format="%.9g")
    # Halo analysis after recovering CGs with incomplete Lim–Tempel matches.
    res["completed"], tables, _ = completed_comparison(
        P, reg, extra, quartets, res["stellar_mass"]["log_ml"], res["stellar_mass"]["log_ml_p84"], hick,
        rebuild=args.rebuild_registry,
    )
    for name, table in tables.items():
        # Preserve the matching coordinates of the parent sample at full precision.
        table.to_csv(OUT / f"completed_{name}.csv", index=False, float_format=None if name == "parent" else "%.9g")
    print("completed", round(time.time() - t0, 1), flush=True)
    res["mass_split"] = A.mass_split(P, boot)
    res["bpt"] = A.bpt_checks(P)
    res["identification"] = A.identification_losses(reg)
    res["gz1_composition"] = A.morphology_composition(P)
    print("hickson", round(time.time() - t0, 1), flush=True)

    # Galaxy-level tables for figures and the CDS-style deposit.
    keep = ["objid", "host", "unit", "n", "rk", "sat", "dm", "rmax", "R", "r", "mass", "z", "logL", "sigma", "Nelig", "Ntot", "halo", "E", "DS", "ell", "s0", "sersic", "Q", "ha", "sim", "petro", "lssfr", "iso"]
    frames = []
    for key, df in [("CG", P.cg), ("core", P.cores), ("broad4", P.broad), ("whole_ordinary", P.rg)]:
        frames.append(df[keep].assign(population=key))
    pd.concat(frames).to_csv(OUT / "galaxies.csv", index=False, float_format="%.6g")
    hcols = ["host", "rg_arcsec", "mu", "ratio", "ratio_tol", "compact", "isolated", "hmcg_like"]
    P.core_configs.merge(hick["cores"][hcols], on="host", how="left", validate="1:1").to_csv(
        OUT / "core_configurations.csv", index=False, float_format="%.6g")
    hcg = pd.concat([hick["cg_whole"], hick["cg_embedded"]])[["unit", *hcols[1:]]]
    P.targets.merge(hcg, on="unit", how="left", validate="1:1").to_csv(
        OUT / "cg_configurations.csv", index=False, float_format="%.6g")
    P.prefixes.to_csv(OUT / "candidate_configurations.csv", index=False, float_format="%.6g")
    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1) + "\n")
    print("written", OUT / "results.json", round(time.time() - t0, 1))
    if args.paper:
        from . import figures
        from .. import generate_report

        figures.main()
        generate_report.generate_report()
    return res


if __name__ == "__main__":
    main()
