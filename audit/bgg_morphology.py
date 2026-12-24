"""Exploratory Paper II morphology audit. Run PYTHONPATH=.:src .venv_clean/bin/python audit/bgg_morphology.py.

Use the same galaxies and halo scores as the quenching audit. E is the
Galaxy Zoo early-type class, DS is T<=0, sersic is n_g>2.5. The latter two
are only compared in the main luminosity range on shared observations.
The BGG test uses uniform DR16 masses and votes among satellite-sample hosts.
The contrast sign is always compact minus ordinary. Intervals are nominal.
"""

import numpy as np
import pandas as pd

from audit import bgg_isolation as iso
from src.cores import halo, host_contrasts, stellar_mass as sm
from src.cores.common import DATA, parent_catalogue

JOINT = ["early_passive", "early_active", "spiral_passive", "spiral_active"]


def populations(frame):
    yield "catalogue", frame[frame.host > 0]
    yield "recovered", frame[(frame.host < 0) | (frame.cg == 0)]
    yield "pooled", frame


def contrast_rows(data, sample, method, columns, outcomes, bgg=False):
    """Retain the covariance between mass intervals and between Q and E."""
    scores = {}
    total = {}
    groups = (
        {"all": data}
        if bgg
        else {"low": data[data.mass < 10], "high": data[data.mass >= 10]}
    )
    for mass, sub in groups.items():
        targets = sub[sub.cg == 1]
        total[mass] = dict(
            n=len(targets),
            hosts=targets.host.nunique(),
            controls=len(sub) - len(targets),
        )
        scores[mass] = {y: sm._diff(sub, y, columns) for y in outcomes}
        if "E" in outcomes and "Q" in outcomes:
            scores[mass]["E_minus_Q"] = halo._difference(
                scores[mass]["E"], scores[mass]["Q"]
            )
        if "s0" in outcomes and "ell" in outcomes:
            scores[mass]["s0_minus_ell"] = halo._difference(
                scores[mass]["s0"], scores[mass]["ell"]
            )
        for y, score in scores[mass].items():
            events = int(targets[y].sum()) if y in outcomes else None
            yield dict(
                sample=sample,
                method=method,
                mass=mass,
                outcome=y,
                events=events,
                **total[mass],
                **halo._interval(score),
            )
    if not bgg:
        for y, score in scores["high"].items():
            gap = halo._difference(score, scores["low"][y])
            yield dict(
                sample=sample,
                method=method,
                mass="high_minus_low",
                outcome=y,
                **halo._interval(gap),
            )


def direct_rows(frame, sample):
    for mass, sub in (
        ("low", frame[frame.mass < 10]),
        ("high", frame[frame.mass >= 10]),
    ):
        a, b = sub[sub.cg == 1], sub[sub.cg == 0]
        for within in (True, False):
            pre = iso.pairs(sub, None, within)
            post = iso.pairs(sub, 0.20, within)
            ok = post.sum(1) > 0
            assert np.all(pre[ok].sum(1) > 0)
            for outcome in ["E", "Q", *JOINT]:
                result = iso.paired_ci(a[ok], b, pre[ok], post[ok], outcome=outcome)
                yield dict(
                    sample=sample,
                    mass=mass,
                    within=within,
                    outcome=outcome,
                    n=len(a[ok]),
                    total=len(a),
                    hosts=a[ok].host.nunique(),
                    events=int(a.loc[ok, outcome].sum()),
                    **result,
                )


def calculate():
    bgg, core, t, ordinary, *_ = iso.samples()
    hosts, v = iso.enrich(bgg, core, t, ordinary)
    v["ld"] = np.log10(v.d)
    v["ld2"] = v.ld**2
    v["early_passive"] = v.E * v.Q
    v["early_active"] = v.E * (1 - v.Q)
    v["spiral_passive"] = (1 - v.E) * v.Q
    v["spiral_active"] = (1 - v.E) * (1 - v.Q)
    assert v[JOINT].sum(axis=1).eq(1).all()
    physical = sm.COMBINED + ["ld", "ld2"]
    models, matched = [], []
    for name, p in populations(v):
        for method, cols in (
            ("radial", sm.COMBINED),
            ("kpc", physical),
            ("kpc_richness", physical + ["logN"]),
        ):
            models.extend(
                contrast_rows(p, name, method, cols, ["E", "Q", "early_passive"])
            )
        models.extend(contrast_rows(p, name, "kpc_given_Q", physical + ["Q"], ["E"]))
        models.extend(contrast_rows(p, name, "kpc_given_E", physical + ["E"], ["Q"]))
        matched.extend(direct_rows(p, name))

    full = v[v.host > 0]
    for key, p in (
        ("central_id", full[full.agrees]),
        ("quartets", full[full.core & (full.n == 4)]),
    ):
        models.extend(contrast_rows(p, key, "kpc", physical, ["E", "Q"]))
    pc = parent_catalogue().set_index("objid")
    shared = (
        v[v.extra == 0]
        .join(pc[["DS", "sersic", "ell", "s0"]], on="objid")
        .dropna(subset=["DS", "sersic", "ell", "s0"])
    )
    for name, p in populations(shared):
        if name == "recovered":
            continue
        for method, cols in (
            ("shared_main", halo.SCALED),
            ("shared_main_kpc", halo.SCALED + ["ld", "ld2"]),
        ):
            models.extend(
                contrast_rows(
                    p, name, method, cols, ["E", "DS", "sersic", "ell", "s0", "Q"]
                )
            )

    # No satellite radius for the BGG itself. One row per host.
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index(
        "objid"
    )
    comparisons, centers = host_contrasts.compare_samples(v, hosts, sdss)
    rows = []
    for sample, comparisons_by_host in comparisons.items():
        for scope, result in comparisons_by_host.items():
            rows.append(
                dict(
                    sample=sample,
                    scope=scope,
                    **{
                        f"{arm}_{key}": val
                        for arm in ("cg", "ordinary", "satellite", "bgg", "difference")
                        for key, val in result[arm].items()
                    },
                    covariance=result["covariance"],
                )
            )
    for name, p in populations(centers):
        for method, cols in (
            ("bgg", ["mass", "m2", "z", "halo", "extra"]),
            ("bgg_kpc", ["mass", "m2", "z", "halo", "extra", "ld", "ld2"]),
        ):
            models.extend(contrast_rows(p, name, method, cols, ["E"], bgg=True))
    return pd.DataFrame(models), pd.DataFrame(matched), pd.DataFrame(rows)


def main():
    m, d, roles = calculate()
    # Check the manuscript's GZ1 contrasts before adding D, including the sign.
    baseline = m.query("method=='radial' and outcome=='E' and mass!='high_minus_low'")
    np.testing.assert_allclose(
        baseline.estimate, [0.3, 7, 1, -2.2, 0.5, 4.1], atol=0.051
    )
    assert list(baseline.n) == [116, 199, 34, 86, 150, 285]
    for metric in ("matched_before", "matched_after"):
        cells = d.pivot(
            index=["sample", "mass", "within"], columns="outcome", values=metric
        )
        np.testing.assert_allclose(cells[JOINT].sum(axis=1), 0, atol=1e-10)
        np.testing.assert_allclose(cells.E, cells.early_passive + cells.early_active)
        np.testing.assert_allclose(cells.Q, cells.early_passive + cells.spiral_passive)
    iso.DEST.mkdir(exist_ok=True, parents=True)
    roles.to_csv(
        iso.DEST / "satellite_minus_bgg.csv", index=False, float_format="%.10g"
    )
    m.to_csv(iso.DEST / "morphology.csv", index=False, float_format="%.10g")
    d.to_csv(iso.DEST / "morphology_direct.csv", index=False, float_format="%.10g")
    print(m.query("outcome=='E' and method=='kpc'").round(2).to_string(index=False))
    print(d.query("outcome=='E' and within").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
