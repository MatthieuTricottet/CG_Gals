"""Consistency gate for the rendered manuscript.

Run after a full pipeline run:

    python audit/consistency_gate.py

Checks that
1. no stale vocabulary survives in the rendered paper: no `passive`, no
   `p<10^{-6}`, no unrendered Jinja markers, and `-9999` only inside the two
   methods sentences that legitimately document the MPA-JHU missing-value
   flag;
2. the compact-group and core counts quoted in the paper match the galaxy
   table of the cores revision (output/cores/galaxies.csv, recomputed here,
   not read from the JSON) and the HMCG registry;
3. headline contrasts in the rendered TeX trace back to
   output/cores/results.json, and the core selection is the December 2026
   reference selection.

Exit code 0 = gate passed. Used by tests/test_consistency_gate.py.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import os
import re
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(BASE, "output", "paper", "paper.tex")
RESULTS = os.path.join(BASE, "output", "results.json")
BUILD = os.path.join(BASE, "output", "results_build.json")
CORES = os.path.join(BASE, "output", "cores", "results.json")

FAILURES: list[str] = []


def fail(message):
    FAILURES.append(message)
    print(f"[FAIL] {message}")


def ok(message):
    print(f"[ ok ] {message}")


def check_vocabulary(tex: str) -> None:
    lowered = tex.lower()
    if re.search(r"\[\s*[+-]?\d+\.\d+\s*,\s*[+-]?\d+\.\d+\s*\]", tex):
        fail("bracketed confidence limits found instead of signed offsets")
    if re.search(r"\^\{\+(\d+(?:\.\d+)?)\}_\{-\1\}", tex):
        fail("symmetric interval formatted with superscript/subscript instead of \\pm")
    n_passive = lowered.count("passive")
    if n_passive:
        fail(f"'passive' appears {n_passive} time(s) in the rendered paper")
    else:
        ok("no 'passive' in the rendered paper")

    n_tiny = len(re.findall(r"p[^a-zA-Z]{0,12}<\s*10\^\{-[5-9]\}", tex))
    if n_tiny or "10^{-6}" in tex:
        fail("a p<10^{-6}-style claim survives in the rendered paper")
    else:
        ok("no p<10^{-6}-style claims")

    # The whitelisted methods sentences that legitimately document the
    # MPA-JHU missing-value flag (author wording of 2026-07; update this
    # pattern in lockstep with any approved rephrasing).
    allowed_context = re.compile(
        r"-9999\\\)\s*(flags galaxies without a valid sSFR estimate"
        r"|in the SDSS have no valid sSFR estimate"
        r"|in the SDSS carry the MPA-JHU missing-value sentinel"
        r"|in the sSFR fields are sentinel values indicating that no valid"
        r"|as \\emph\{missing data\})"
        r"|values of \\\(-9999\\\) in the sSFR fields are sentinel values"
        r"|values of \\\(-9999\\\) are missing-value sentinels"
        r"|treat \\texttt\{specsfr\\_tot\\_p50\} \\\(= -9999\\\) as"
        r"|\\texttt\{sfr\\_tot\\_p50\} \\\(= -9999\\\), as \\emph"
        r"|including the \\\(-9999\\\) sentinel"
        # gary-r2 (2026-09) rephrasing of the classification and App. A sentences
        r"|\\\(-9999\\\) is the missing-value sentinel"
        r"|is the \\\(-9999\\\) sentinel"
    )
    for match in re.finditer(r"-9999", tex):
        window = tex[match.start() - 60 : match.end() + 80]
        if not allowed_context.search(window.replace("\n", " ")):
            fail(f"unexpected -9999 outside the documented methods sentences: "
                 f"...{window.strip()[:120]}...")
            break
    else:
        ok("-9999 appears only in the documented methods sentences")

    if "<<" in tex or "<%" in tex:
        fail("unrendered Jinja markers remain in paper.tex")
    else:
        ok("no unrendered Jinja markers")

    if re.search(r"\bn/a\b", tex):
        fail("'n/a' placeholder rendered into the paper")
    else:
        ok("no 'n/a' placeholders")


def check_sample_counts(tex: str) -> None:
    """Counts of the cores revision, recomputed from the galaxy table."""

    galaxies = pd.read_csv(os.path.join(BASE, "output", "cores", "galaxies.csv"))
    registry = pd.read_csv(os.path.join(BASE, "data", "hmcg_registry.csv"))
    cores_results = json.load(open(CORES))
    cg = galaxies[galaxies.population == "CG"]
    cores = galaxies[galaxies.population == "core"]
    broad = galaxies[galaxies.population == "broad4"]
    extra = pd.read_csv(os.path.join(BASE, "output", "cores", "extension.csv"))
    sample = cores_results["stellar_mass"]
    if extra.host.isin(galaxies.host).any() or extra.objid.isin(galaxies.objid).any():
        fail("fainter CGs overlap the main catalogue")
    paired = pd.concat([cg, extra]).dropna(subset=["mass", "E", "Q"])
    paired = paired[paired.sat == 1]
    audit = pd.read_csv(os.path.join(BASE, "output", "cores", "within_cg.csv"))
    if not audit.objid.is_unique or set(audit.objid) != set(paired.objid):
        fail("within-CG satellite IDs differ from those in the main and additional catalogues")
    # Reconstruct the categories before applying the satellite measurement cuts.
    units = pd.concat([cg.unit, extra.unit]).unique()
    groups = registry.set_index("cg").loc[units].set_index("host", verify_integrity=True)
    kind = pd.Series("eligible", index=groups.index)
    kind[groups.nelig.eq(groups.n)] = "fainter_only"
    kind[groups.ntot.eq(groups.n)] = "none"
    if not audit.host.map(kind).equals(audit.other_members):
        fail("other_members in within_cg.csv differs from the HMCG registry")
    membership = sample["membership"]
    table = tex.partition(r"\label{tab:membership}")[2].partition(r"\end{table}")[0]
    for key, label in [("none", "None"), ("fainter_only", "Fainter only"), ("eligible", "At least one eligible")]:
        row = membership["rows"][key]
        n_hosts = int(kind.eq(key).sum())
        cells = [label, str(n_hosts)]
        if row["hosts"] != n_hosts:
            fail(f"{key} host count differs from the HMCG registry")
        satellites = paired[paired.host.map(kind).eq(key)]
        for side, v in [("low", satellites[satellites.mass < 10]), ("high", satellites[satellites.mass >= 10])]:
            if row[side] != dict(n=len(v), hosts=v.host.nunique(), Q=v.Q.sum(), E=v.E.sum()):
                fail(f"{key} {side} counts differ from the galaxy tables")
            cells.extend(f"{int(v[y].sum())}/{len(v)}" for y in ("Q", "E"))
        if " & ".join(cells) not in table:
            fail(f"{key} counts missing from the membership table")
    mixed = paired[paired.mass.ge(10).groupby(paired.host).transform("nunique").eq(2)]
    low_active = set(mixed.loc[(mixed.mass < 10) & (mixed.Q == 0), "host"])
    high_quenched = set(mixed.loc[(mixed.mass >= 10) & (mixed.Q == 1), "host"])
    hosts = sample["within_cg"]["paired"]
    counts = {
        "CGs classified by host membership": (len(groups), membership["hosts"]),
        "CGs with classified satellites": (paired.host.nunique(), membership["measured"]),
        "CGs with both mass ranges": (mixed.host.nunique(), hosts["hosts"]),
        "CGs with both populations": (len(low_active & high_quenched), hosts["coexist"]),
        "fainter CGs": (extra.host.nunique(), sample["selection"]["hosts"]),
        "additional satellites": (extra.sat.sum(), sample["selection"]["eligible"]),
        "paired CG satellites": (len(paired), sample["continuous"]["n_cg"]),
        "compact groups": (int(cg.unit.nunique()), cores_results["funnel"]["total"]["final"]),
        "registry final systems": (int(registry["final"].sum()), cores_results["funnel"]["total"]["final"]),
        "compact-group satellites": (int((cg.sat == 1).sum()), cores_results["funnel"]["galaxies"]["final_satellites"]),
        "matched cores": (int(cores.host.nunique()), cores_results["selection"]["cores"]["hosts"]),
        "core satellites": (int((cores.sat == 1).sum()), cores_results["selection"]["cores"]["satellites"]),
        "broad-core groups": (int(broad.host.nunique()), cores_results["selection"]["control_hosts"]),
    }
    for name, (recomputed, reported) in counts.items():
        if recomputed != reported:
            fail(f"{name}: galaxy table gives {recomputed}, results.json {reported}")
        else:
            ok(f"{name} = {recomputed} matches the galaxy table")
        if not re.search(rf"\b{recomputed}\b", tex):
            fail(f"count {recomputed} ({name}) not found in paper.tex")
    ok("sample counts checked against the rendered text")


def check_headline_traceability(tex: str) -> None:
    res = json.load(open(CORES))

    def expect_signed(model, label, digits=1, section=tex):
        # Check the complete TeX expression. Compute offsets before rounding;
        # use \pm when symmetric at displayed precision, superscript/subscript otherwise.
        quantum = Decimal(1).scaleb(-digits)
        x, lo, hi = (Decimal(str(model[key])) for key in ("estimate", "low", "high"))
        estimate = format(x.quantize(quantum, rounding=ROUND_HALF_UP), "+f")
        up = format((hi - x).quantize(quantum, rounding=ROUND_HALF_UP), "f")
        dn = format((x - lo).quantize(quantum, rounding=ROUND_HALF_UP), "f")
        triple = rf"\({estimate}\pm{up}\)" if up == dn else rf"\({estimate}^{{+{up}}}_{{-{dn}}}\)"
        if triple not in section:
            fail(f"{label} = {triple} missing from paper.tex")
        else:
            ok(f"{label} = {triple}")

    ladder = res["ladder"]["models"]
    for key in ("cg75_broad", "cg75_cores", "cg75_same_hosts_4"):
        expect_signed(ladder[key], "early types, " + key)
    for key in ("rg_pairs", "cg_pairs"):
        pair = res["isolation"][key]
        model = pair["adjusted_mass_z"]
        if (pair["n_whole"], pair["n_partial"]) != (model["n_cg"], model["n_ctrl"]):
            fail(f"{key} uses different satellites for raw and adjusted estimates")
    if res["multiplicity"]["n_boot"] != res["ladder"]["n_boot"]:
        fail("multiplicity does not use the common host bootstrap")

    stellar = res["stellar_mass"]
    appendix = tex.partition(r"\label{app:open}")[2]
    membership = stellar["membership"]
    for key in ("combined", "none", "eligible", "difference"):
        expect_signed(membership["low"][key], f"host membership, low, {key}", section=appendix)
    for key in ("any", "eligible"):
        for y in ("Q", "E"):
            expect_signed(membership["high"][key][y], f"host membership, high, {key}, {y}", section=appendix)
    for catalogue in ("main", "extension"):
        for term in ("low", "high", "change"):
            expect_signed(stellar[catalogue][term]["Q"], f"stellar mass, {catalogue}, {term}")
        for mass, row in stellar["isolation"]["direct"][catalogue].items():
            for sample in ("same_targets", "isolated"):
                expect_signed(row[sample]["Q"], f"common targets, {catalogue}, {mass}, {sample}")
    for arm in ("low", "high"):
        row = stellar["field"]["Q"][arm]
        expect_signed(dict(estimate=row["field_d"], low=row["field_lo"], high=row["field_hi"]),
                      f"CG minus field, {arm} mass")
        expect_signed(res["mass_split"][arm]["Q"], f"matched cores, {arm} mass")
    for y in ("Q", "E"):
        expect_signed(stellar["field"][y]["change"], f"change vs smooth prediction, {y}")
    expect_signed(stellar["continuous"]["change"], "threshold-free mass interaction, with radius")
    expect_signed(stellar["continuous_no_radius"]["change"], "threshold-free mass interaction, without radius")
    for key in ("continuous", "continuous_no_radius"):
        row = stellar[key]
        expect_signed(
            dict(estimate=row["beta"], low=row["beta_low"], high=row["beta_high"]),
            f"threshold-free logit slope, {key}",
            2,
        )
    expect_signed(stellar["classes"]["Q_at_E"], "low-mass Q at fixed GZ1 class")
    expect_signed(stellar["morphology"]["Q_at_sersic"], "main low-mass Q at fixed Sersic")
    for y in ("DS", "sersic", "Q", "E"):
        expect_signed(stellar["morphology"]["shared_change"][y], f"shared morphology change, {y}")
    for key in ("combined_M_BGG", "main_M_BGG", "main_aperture", "main_no_close_bgg"):
        expect_signed(stellar["referee_checks"][key], f"referee check, {key}")
    expect_signed(stellar["low_subbins"]["mid"]["contrast"], "low-mass sub-bin 9.5-10.0")
    dn = res["mass_split"]["interactions"]["dn4000"]
    expect_signed(dict(estimate=dn["beta"], low=dn["beta_low"], high=dn["beta_high"]), "Dn4000 slope difference", 3)
    expect_signed(stellar["velocity"]["speed"], "velocity offset", 2)
    for key in ("slow", "fast"):
        expect_signed(stellar["velocity"][key], f"velocity, {key}")
    for key in ("main", "combined"):
        expect_signed(stellar[key]["visible"], f"visibility, {key}")
    expect_signed(stellar["combined"]["visible_p84"], "visibility 84th percentile, combined")
    for key in ("no_halo_kpc", "host_mass_kpc"):
        expect_signed(stellar[key]["low"], f"combined low mass, {key}")
        expect_signed(res["halo"]["low"][key]["Q"], f"main low mass, {key}")
    for key, row in stellar["radius"].items():
        expect_signed(row["without"], f"quenching without radial terms, {key}")
    for arm, y in (("low", "Q"), ("high", "Q"), ("high", "E")):
        expect_signed(stellar["isolation"]["isolated_hosts"][arm][y], f"isolated hosts, {arm}, {y}")
    expect_signed(stellar["isolation"]["both"]["difference"], "local isolation Q minus E")
    expect_signed(stellar["isolation"]["isolated_shift"]["low"]["Q"], "change of reference")
    expect_signed(stellar["morphology"]["active"], "sSFR among star-forming galaxies", 3)
    expect_signed(stellar["fixed_ssfr"]["low"]["Q"], "fixed threshold")
    expect_signed(stellar["available_ssfr"]["low"], "all measured sSFRs")
    paired = stellar["within_cg"]
    for term in ("low", "high", "change"):
        expect_signed(paired["paired"]["Q"][term], "within CGs, " + term)
    for key in ("paired", "satellites"):
        expect_signed(paired[key]["Q_minus_E"]["change"], "Q minus E, " + key)
    hk = res["hickson"]
    for name in ("cg_whole", "cg_embedded", "cores"):
        if hk[name]["n"] < hk[name]["isolated"] or hk[name]["isolated"] < hk[name]["isolated_strict"]:
            fail(f"HMCG isolation counts are inconsistent for {name}")
    cores = hk["cores"]
    if not re.search(rf"Only {cores['isolated']} of the {cores['n']} matched cores pass", tex):
        fail("isolated-core count not quoted in paper.tex")
    else:
        ok(f"{cores['isolated']} of {cores['n']} matched cores pass the HMCG isolation test")
    if not res["selection"]["reference"]["fingerprint_matches"]:
        fail("core selection differs from the December 2026 reference")
    else:
        ok("core selection matches the December 2026 reference fingerprint")


def main() -> int:
    if not os.path.exists(TEX):
        print("paper.tex not found; run the pipeline first")
        return 2
    tex = open(TEX).read()
    check_vocabulary(tex)
    check_sample_counts(tex)
    check_headline_traceability(tex)
    print()
    if FAILURES:
        print(f"CONSISTENCY GATE FAILED: {len(FAILURES)} problem(s)")
        return 1
    print("CONSISTENCY GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
