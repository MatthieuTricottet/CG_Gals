"""How much of the excess of massive quenched early types remains at fixed projected radius?

``primary_low`` holds the low-mass contrasts without any distance, for Table 2 alone.
"""

import numpy as np

from . import halo as H, neighbourhood, parent_sample, stellar_mass as SM


def _sequence(v, base, radial, distance):
    """Keep the same CG and ordinary satellites and pair changes by host."""
    without = SM._diff(v, "joint", base)
    radius = SM._diff(v, "joint", radial)
    both = SM._diff(v, "joint", distance)
    neighbour = SM._diff(v, "joint", base + ["ld", "ld2"])
    return dict(without=without, radial=radius, distance=both,
                neighbour_only=neighbour, radius_after_neighbour=H._difference(both, neighbour),
                radius_shift=H._difference(radius, without), distance_shift=H._difference(both, radius))


def compare(satellites, kpc, parent):
    """Primary fits retain halo mass. The parent fits use physical radii and omit halo mass.

    All models include stellar mass, BGG redshift and the BGG luminosity range.
    The two coverage subsets share the full ordinary reference at each step.
    """
    high = satellites[satellites.mass >= 10]
    ld = np.log10(high.host.map(kpc))
    assert np.isfinite(ld).all()
    high = high.assign(ld=ld, ld2=ld**2, joint=high.Q * high.E)
    base = H.HALO + ["extra"]
    primary = _sequence(high, base, SM.COMBINED, neighbourhood.COLUMNS)
    for y in ("Q", "E"):
        primary["without_" + y] = SM._diff(high, y, base)
    out = {"primary": dict(n=int(high.cg.sum()), **{key: H._interval(v) for key, v in primary.items()})}

    # Table 2 also gives the low-mass fractions before any adjustment for distance.
    low = satellites[satellites.mass < 10]
    low = low.assign(joint=low.Q * low.E)
    out["primary_low"] = dict(n=int(low.cg.sum()), **{key: H._interval(SM._diff(low, y, base)) for key, y in
                                                      (("without", "joint"), ("without_Q", "Q"), ("without_E", "E"))})

    massive = parent[parent.classified & (parent.mass >= 10)]
    ordinary = massive.cg.eq(0)
    scores = {}
    for name, frame in (("parent", massive), ("complete", massive[ordinary | massive.complete]),
                        ("incomplete", massive[ordinary | ~massive.complete])):
        scores[name] = _sequence(frame, H.MASS_Z + ["extra"], SM.KPC, parent_sample.DISTANCE)
        out[name] = dict(n=int(frame.cg.sum()), **{key: H._interval(v) for key, v in scores[name].items()})
    out["incomplete_minus_complete"] = {
        key: H._interval(H._difference(v, scores["complete"][key])) for key, v in scores["incomplete"].items()
    }
    return out
