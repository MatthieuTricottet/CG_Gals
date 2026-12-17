"""Theme test 5 (17 December 2026) - could projection explain the few quenched low-mass satellites?

If galaxies far in front of or behind the core were more common among the low-mass satellites of CGs, these satellites should show
larger velocity offsets from the BGG than ordinary satellites at the same positions, and the quenching deficit should sit among the
fast ones.  Same samples and halo model as the paper (through t3).  Galaxies outside the halo but within about eight virial radii have
offsets like those of satellites (Mamon, Biviano & Murante 2010) and are not detected by this test.  Exploratory: one definition of the
velocity offset, four summaries, all printed.  Now computed for the paper by src/cores/stellar_mass.py (block `velocity`).
"""
from pathlib import Path
exec(compile(Path(__file__).with_name('t3_other_groups.py').read_text().split('\nA, S, sdss, P = build()')[0], 't3_other_groups.py', 'exec'))      # definitions of t3 only, not its tests

A, S, sdss, P = build(); ALL = MODEL+['add']
S['dv'] = 299792.458*(S.z-S.zbg)/(1+S.zbg); S['v200'] = np.sqrt(4.30091e-6*10**S.halo/S.r200); S['u'] = S.dv.abs()/S.v200
S['logu'] = np.log10(np.hypot(S.dv, 30)/S.v200); S['fast'] = (S.u > 1).astype(float); S['above_half'] = (S.u > .5).astype(float)
both = S.dropna(subset=['E', 'Q', *MODEL]).copy(); t = pd.concat([both[both.cg == 1], both[~both.touch_hmcg]])


def fit(v, y, cols, binary):
    """CG minus ordinary at the positions of the CG satellites; a linear model for velocities, a logistic one for fractions."""
    r = M.fit(v.assign(**{'E' if binary else 'value': v[y].astype(float)}), 'E' if binary else 'value', cols, min_arm=5)
    return r, f"{r['estimate']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]"


print('\n1. Velocity offset from the BGG, |dv|/v200c, CG minus ordinary at the same positions')
for lab, v in (('M<10', t[t.mass < 10]), ('M>=10', t[t.mass >= 10])):
    for name, w, cols in (('both samples', v, ALL), ('main', v[v['add'] == 0], MODEL), ('extension', v[v['add'] == 1], MODEL)):
        c, o = w[w.cg == 1], w[w.cg == 0]
        print(f'   {lab:6s}{name:13s}n = {len(c)}/{len(o)}; median |dv| {c.dv.abs().median():.0f} and {o.dv.abs().median():.0f} km/s, |dv|/v200c {c.u.median():.2f} and {o.u.median():.2f}')
        print(f"         mean {fit(w, 'u', cols, False)[1]} | log10 {fit(w, 'logu', cols, False)[1]} dex | beyond v200c {fit(w, 'fast', cols, True)[1]} points | beyond v200c/2 {fit(w, 'above_half', cols, True)[1]} points")

print('\n2. Quenching contrast of the slow and fast halves (both samples; cut at the median of the CG satellites)')
for lab, v in (('M<10', t[t.mass < 10]), ('M>=10', t[t.mass >= 10])):
    cut = v[v.cg == 1].u.median()
    for name, w in (('slow', v[v.u <= cut]), ('fast', v[v.u > cut])):
        r, s = fit(w.drop(columns='E'), 'Q', ALL, True); print(f"   {lab:6s}{name}: {int(r['pos_cg'])}/{r['n_cg']} = {r['raw_cg']:.1f}%, CG minus ordinary {s} points (cut {cut:.2f} v200c)")
