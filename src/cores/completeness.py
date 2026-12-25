"""What the CG sample leaves out: groups lost at the magnitude limit and satellites without spectra.

A CG with one member more than three magnitudes fainter than its BGG is dropped whole, whereas an
ordinary group loses only that satellite. ``magnitude_limit`` puts these CGs back and counts the
satellites within the same range on both sides.

Galaxies without an SDSS spectrum have no measured sSFR. ``with_colour_classes`` gives them the
quenched probability of measured ordinary satellites with the same colour and luminosity.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from . import halo as H, hickson as HK, models as M, stellar_mass as SM
from .common import DELTA_MAG
from .host_contrasts import SAT_TERMS

LIMITS = {"3.0": DELTA_MAG, "2.7": DELTA_MAG - HK.TOLERANCE}
EDGE = 0.15  # width of the last magnitude bin, where CG satellites are scarce
COLOURS = (0.0, 1.3)  # g - r of plausible galaxies


def magnitude_limit(t, added, kpc, gap):
    """Low- and high-mass contrasts within each range of ``LIMITS``, without and with the CGs ``added``.

    ``t`` and ``added`` hold satellites. ``kpc`` gives the distance of each host to its nearest bright
    neighbour and ``gap`` the magnitude of each satellite relative to its BGG.
    """

    def complete(frame):
        ld = np.log10(frame.host.map(kpc))
        frame = frame.assign(gap=frame.objid.map(gap), ld=ld, ld2=ld**2, joint=frame.Q * frame.E)
        assert frame[["gap", "ld", "joint"]].notna().all().all()
        return frame

    def contrasts(frame):
        radial, distance = (SM._contrasts(frame, cols) for cols in (SM.COMBINED, SAT_TERMS))
        out = {side: dict(n=radial[side]["n"], events=radial[side]["events"], radial=radial[side]["Q"],
                          distance=distance[side]["Q"]) for side in ("low", "high")}
        out["high"]["joint"] = H._interval(SM._diff(frame[frame.mass >= 10], "joint", SAT_TERMS))
        return out

    t, added = complete(t), complete(added[t.columns])
    both = pd.concat([t, added], ignore_index=True)
    assert both.objid.is_unique and (t.gap <= DELTA_MAG).all()
    low = {name: v[v.mass < 10] for name, v in [("cg", t[t.cg == 1]), ("ordinary", t[t.cg == 0]), ("added", added)]}
    return dict(
        added=dict(n=len(low["added"]), events=int(low["added"].Q.sum()), hosts=int(low["added"].host.nunique())),
        # Share of the low-mass satellites in the last bin before the limit.
        edge={k: float(100 * (low[k].gap > DELTA_MAG - EDGE).mean()) for k in ("cg", "ordinary")},
        sample={k: contrasts(t[t.gap <= limit]) for k, limit in LIMITS.items()},
        completed={k: contrasts(both[both.gap <= limit]) for k, limit in LIMITS.items()},
    )


def with_colour_classes(t, sky):
    """All satellites with a measured or a photometric class, and a summary by sample.

    Two fits to measured ordinary satellites, quadratic in M_r and g - r, give the stellar mass (linear)
    and the probability of being quenched (logistic). Measured values stay as they are.
    """

    s = sky.set_index("objid")
    t = t.assign(M_r=t.objid.map(s.absmag_r), colour=t.objid.map(s.mag_g - s.mag_r))
    t["colour"] = t.colour.where(t.colour.between(*COLOURS))
    t["measured"] = t.mass.notna() & t.Q.notna()
    a, b = t.M_r.to_numpy() + 21, (t.colour.to_numpy() - 0.7) / 0.1
    x = np.column_stack([np.ones(len(t)), a, b, a * a, b * b, a * b])
    fit = (t.cg.eq(0) & t.measured & t.colour.notna()).to_numpy()
    mass = np.linalg.lstsq(x[fit], t.mass[fit], rcond=None)[0]
    quenched = M.glm(x[fit], t.Q[fit].to_numpy(float), np.ones(fit.sum()))
    t["photo_mass"], t["photo_Q"] = x @ mass, expit(x @ quenched)
    use = t[t.measured | t.colour.notna()]
    out = SM.halo_terms(use.assign(mass=use.mass.fillna(use.photo_mass), Q=use.Q.fillna(use.photo_Q)))

    def census(v):
        massive = v[v.photo_mass >= 10]  # the same mass estimate for measured and unmeasured galaxies
        share = {k: float(100 * u.photo_Q.mean()) for k, u in [("measured", massive[massive.measured]),
                                                              ("unmeasured", massive[~massive.measured])]}
        return dict(n=len(v), unmeasured=int((~v.measured).sum()), added=int((~v.measured & v.colour.notna()).sum()),
                    massive=dict(measured=int(massive.measured.sum()), unmeasured=int((~massive.measured).sum())),
                    quenched=share)

    summary = {k: census(t[m]) for k, m in [("matched", (t.cg == 1) & (t.host > 0)), ("recovered", t.host < 0),
                                            ("ordinary", t.cg == 0)]}
    agree = (t.photo_Q[fit] > 0.5) == (t.Q[fit] > 0.5)
    return out, dict(**summary, agree=float(100 * agree.mean()), scatter=float((t.mass - t.photo_mass)[fit].std()))
