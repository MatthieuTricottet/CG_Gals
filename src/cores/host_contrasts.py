"""Compare CG minus ordinary morphology contrasts for massive satellites and BGGs.

The two outcome models standardise to their respective CG samples. Subtract
the influence vectors by host *before* estimating the variance of their
difference. Satellite radius is defined only for the satellite model.
"""

import numpy as np
import pandas as pd

from . import halo, stellar_mass as sm

BGG_TERMS = ["mass", "m2", "z", "halo", "extra", "ld", "ld2"]
SAT_TERMS = sm.COMBINED + ["ld", "ld2"]


def compare_roles(satellites, centers, *, shared=False):
    """Compare two standardised population contrasts, allowing partial host overlap."""
    assert centers.host.is_unique
    assert not satellites.objid.isin(centers.objid).any()
    assert satellites.objid.is_unique and satellites.host.notna().all()
    sat = satellites.loc[satellites.mass >= 10]
    common = pd.Index(sat.host.unique()).intersection(centers.host)
    assert sat.groupby("host").cg.nunique().max() == 1
    assert (
        sat.groupby("host").cg.first().loc[common]
        == centers.set_index("host").cg.loc[common]
    ).all()
    if shared:
        sat = sat[sat.host.isin(common)]
        centers = centers[centers.host.isin(common)]
    s = sm._diff(sat, "E", SAT_TERMS)
    b = sm._diff(centers, "E", BGG_TERMS)
    paired = halo._difference(s, b)
    result = dict(
        satellite=halo._interval(s),
        bgg=halo._interval(b),
        difference=halo._interval(paired),
        covariance=float(s[1].reindex(common) @ b[1].reindex(common)),
    )
    for flag, name in [(1, "cg"), (0, "ordinary")]:
        group = sat[sat.cg == flag]
        bg = centers[centers.cg == flag]
        result[name] = dict(
            satellites=len(group),
            satellite_hosts=group.host.nunique(),
            bggs=len(bg),
            common_hosts=int(bg.host.isin(common).sum()),
        )
    return result


def compare_samples(satellites, hosts, sdss):
    """Use DR16 for all BGGs and the paper's joint sample for satellites."""
    centers = sm._sdss(hosts.reset_index(), sdss).dropna(subset=["E", "mass"]).copy()
    centers["cg"] = centers.cg.astype(int)
    centers["extra"] = centers.host.map(satellites.groupby("host").extra.first())
    centers["ld"] = np.log10(centers.d)
    centers["ld2"] = centers.ld**2
    uniform = sm.halo_terms(
        sm._sdss(satellites, sdss).dropna(subset=["E", "Q", "mass"])
    )
    out = {}
    for key in ["catalogue", "pooled"]:

        def sample(frame):
            return frame[frame.host > 0] if key == "catalogue" else frame

        c, v = sample(centers), sample(satellites)
        out[key] = dict(
            all=compare_roles(v, c),
            shared=compare_roles(v, c, shared=True),
            shared_dr16=compare_roles(sample(uniform), c, shared=True),
        )
    return out, centers
