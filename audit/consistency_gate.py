"""Consistency gate for the rendered manuscript.

Run after a full pipeline run:

    python audit/consistency_gate.py

Checks that
1. no stale vocabulary survives in the rendered paper: no `passive`, no
   `p<10^{-6}`, no unrendered Jinja markers, and `-9999` only inside the two
   methods sentences that legitimately document the MPA-JHU missing-value
   flag;
2. the compact-group and core counts quoted in the paper match the galaxy
   tables (output/cores/galaxies.csv, extension.csv, completed_groups.csv and
   completed_satellites.csv, recomputed here, not read from the JSON), the HMCG
   registry and the table of restored HMCGs;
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
VOLUME_LIMIT = -21.808434  # M_r of the BGG that separates the main volume from the extension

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
    """Counts of the CGs and matched cores, recomputed from the galaxy tables."""

    def read(*path):
        return pd.read_csv(os.path.join(BASE, *path))

    galaxies, extra = read("output", "cores", "galaxies.csv"), read("output", "cores", "extension.csv")
    registry = read("data", "hmcg_registry.csv").set_index("cg")
    restored = read("data", "hmcg_restored.csv").set_index("cg")
    groups = read("output", "cores", "completed_groups.csv").set_index("cg", verify_integrity=True)
    satellites = read("output", "cores", "completed_satellites.csv")
    cores_results = json.load(open(CORES))
    sample = cores_results["completed"]
    cg = galaxies[galaxies.population == "CG"]
    cores = galaxies[galaxies.population == "core"]
    broad = galaxies[galaxies.population == "broad4"]
    if extra.host.isin(galaxies.host).any() or extra.objid.isin(galaxies.objid).any():
        fail("fainter CGs overlap the main catalogue")

    # The CGs matched in full come from the galaxy tables, the recovered ones from the restored catalogue.
    new = restored.index[restored.recovered]
    for name, expected in [("main", cg.unit), ("extension", extra.unit), ("recovered", new)]:
        if set(groups.index[groups["sample"].eq(name)]) != set(expected):
            fail(f"{name} CGs differ from their source table")
    if registry.flag.reindex(new).ne(0).any() or registry.all_found.reindex(new).any():
        fail("recovered CGs are flagged, or complete in the Lim--Tempel catalogue")
    full = pd.concat([cg, extra]).dropna(subset=["mass", "E", "Q"])
    full = full[full.sat == 1].set_index("objid").sort_index()
    paired = satellites[~satellites.unit.isin(new)].set_index("objid").sort_index()
    if not satellites.objid.is_unique or not full.index.equals(paired.index) or not (
            full[["Q", "E"]].astype(int).equals(paired[["Q", "E"]].astype(int))):
        fail("classified satellites of CGs matched in full differ from the galaxy tables")

    # Reconstruct the categories before applying the satellite measurement cuts.
    size = registry[["n", "nelig", "ntot"]].reindex(groups.index)
    size.loc[new] = restored.loc[new, ["n", "Nelig", "Ntot"]].to_numpy()
    kind = pd.Series("eligible", index=groups.index)
    kind[size.nelig.eq(size.n)] = "fainter_only"
    kind[size.ntot.eq(size.n)] = "none"
    if not satellites.unit.map(kind).equals(satellites.other_members):
        fail("other_members in completed_satellites.csv differs from the HMCG tables")
    membership = sample["membership"]
    table = tex.partition(r"\label{tab:membership}")[2].partition(r"\end{table}")[0]
    for key, label in [("none", "None"), ("fainter_only", "Fainter only"), ("eligible", "At least one eligible")]:
        row = membership["rows"][key]
        n_hosts = int(kind.eq(key).sum())
        cells = [label, str(n_hosts)]
        if row["hosts"] != n_hosts:
            fail(f"{key} host count differs from the HMCG tables")
        chosen = satellites[satellites.unit.map(kind).eq(key)]
        for side, v in [("low", chosen[chosen.mass < 10]), ("high", chosen[chosen.mass >= 10])]:
            if row[side] != dict(n=len(v), hosts=v.host.nunique(), Q=v.Q.sum(), E=v.E.sum()):
                fail(f"{key} {side} counts differ from the galaxy tables")
            cells.extend(f"{int(v[y].sum())}/{len(v)}" for y in ("Q", "E"))
        if " & ".join(cells) not in table:
            fail(f"{key} counts missing from the membership table")

    # Rows of the sample table and of the contrasts by origin.
    extension = groups["sample"].eq("extension")
    extension[new] = restored.M1[new] >= VOLUME_LIMIT
    contrasts = tex.partition(r"\label{tab:q}")[2].partition(r"\end{table*}")[0]
    table = tex.partition(r"\label{tab:sample}")[2].partition(r"\end{table}")[0]
    for name, side in [("Main CGs", ~extension), ("Additional CGs", extension)]:
        for label, chosen in [(name, side), ("matched in full", side & ~side.index.isin(new)), ("recovered", side & side.index.isin(new))]:
            v = satellites[satellites.unit.isin(chosen.index[chosen])]
            row = f"{label} & {chosen.sum()} & {int((groups.n[chosen] - 1).sum())} & {(v.mass < 10).sum()} & {(v.mass >= 10).sum()}"
            if row not in table:
                fail(f"sample table lacks the row {row}")
    for flag in (False, True):
        v = satellites[satellites.unit.isin(new).eq(flag)]
        for side in (v[v.mass < 10], v[v.mass >= 10]):
            if f"{int(side.Q.sum())}/{len(side)} & {100 * side.Q.mean():.1f}" not in contrasts:
                fail(f"quenched counts by origin missing from the contrast table (recovered: {flag})")

    mixed = satellites[satellites.mass.ge(10).groupby(satellites.host).transform("nunique").eq(2)]
    low_active = set(mixed.loc[(mixed.mass < 10) & (mixed.Q == 0), "host"])
    high_quenched = set(mixed.loc[(mixed.mass >= 10) & (mixed.Q == 1), "host"])
    hosts = sample["within_cg"]["paired"]
    selection = sample["selection"]
    counts = {
        "CGs in the halo analysis": (len(groups), selection["total"]),
        "CGs classified by host membership": (len(groups), membership["hosts"]),
        "CGs with classified satellites": (satellites.host.nunique(), membership["measured"]),
        "CGs with both mass ranges": (mixed.host.nunique(), hosts["hosts"]),
        "CGs with both populations": (len(low_active & high_quenched), hosts["coexist"]),
        "main CGs": (int((~extension).sum()), selection["main_hosts"]),
        "fainter CGs": (int(extension.sum()), selection["hosts"]),
        "main satellites": (int((groups.n[~extension] - 1).sum()), selection["main_satellites"]),
        "additional satellites": (int((groups.n[extension] - 1).sum()), selection["eligible"]),
        "recovered CGs": (len(new), selection["recovered"]),
        "incomplete Lim--Tempel matches": (int(restored.lost.sum()), selection["lost"]),
        "HMCGs with at least one member absent from Lim": (int((restored.missing > 0).sum()), selection["absent_lim"]),
        "unflagged HMCGs in the redshift range": (len(restored), sample["unselected_hmcg"]["n_total_clean"]),
        "HMCGs left out of the sample": (len(restored) - len(groups), sample["unselected_hmcg"]["n_left_out"]),
        "paired CG satellites": (len(satellites), sample["continuous"]["n_cg"]),
        "CGs matched in full": (int(cg.unit.nunique()), cores_results["funnel"]["total"]["final"]),
        "registry final systems": (int(registry["final"].sum()), cores_results["funnel"]["total"]["final"]),
        "satellites of CGs matched in full": (int((cg.sat == 1).sum()), cores_results["funnel"]["galaxies"]["final_satellites"]),
        "matched cores": (int(cores.host.nunique()), cores_results["selection"]["cores"]["hosts"]),
        "core satellites": (int((cores.sat == 1).sum()), cores_results["selection"]["cores"]["satellites"]),
        "broad-core groups": (int(broad.host.nunique()), cores_results["selection"]["control_hosts"]),
    }
    outside = sample["unselected_hmcg"]
    if selection["total"] + outside["n_dropped"] + outside["n_multi"] + outside["n_diff_bgg"] != len(restored):
        fail("the unflagged HMCGs inside and outside the sample do not add up")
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
        # A value that would round to zero keeps up to two more digits, as in the template.
        shown = next((q for q in (quantum, quantum / 10, quantum / 100) if x.quantize(q, rounding=ROUND_HALF_UP)), quantum)
        estimate = format(x.quantize(shown, rounding=ROUND_HALF_UP), "+f")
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

    stellar = res["completed"]  # the halo results of the paper use the sample with the recovered CGs
    appendix = tex.partition(r"\label{app:open}")[2]
    membership = stellar["membership"]
    for key in ("combined", "none", "eligible", "difference"):
        expect_signed(membership["low"][key], f"host membership, low, {key}", section=appendix)
    for key in ("any", "eligible"):
        for y in ("Q", "E"):
            expect_signed(membership["high"][key][y], f"host membership, high, {key}, {y}", section=appendix)
    contrasts = tex.partition(r"\label{tab:q}")[2].partition(r"\end{table*}")[0]
    recovered = tex.partition(r"\label{sec:recovered}")[2].partition(r"\subsection{")[0]
    for origin in ("published_clean", "recovered"):
        row = stellar["samples"][origin]
        for term in ("low", "high", "change"):
            for y in ("Q", "E"):
                expect_signed(row[term][y], f"{origin}, {term}, {y}", section=contrasts)
        key = "matched" if origin == "published_clean" else "recovered"
        expect_signed(stellar["heterogeneity"]["slope"][key], f"shared-reference logit slope, {origin}", 2, recovered)
    expect_signed(stellar["heterogeneity"]["slope"], "slope difference of the recovered CGs", 2, recovered)
    models = tex.partition(r"\label{app:models}")[2]
    expect_signed(stellar["heterogeneity"]["incomplete_hosts"], "slope difference of incomplete ordinary groups", 2, models)
    whole = stellar["heterogeneity"]["satellites_in_lim"]
    for where, section in (("Sect. 3.4", recovered), ("Appendix B", models)):
        expect_signed(whole, f"slope difference of recovered CGs with every satellite in Lim, {where}", 2, section)
    expect_signed(whole["recovered"], "slope of recovered CGs with every satellite in Lim", 2, models)
    selection = tex.partition(r"\label{app:selection}")[2].partition(r"\label{app:models}")[0]
    strict = stellar["conservative_recovery"]["continuous"]
    expect_signed(dict(estimate=strict["beta"], low=strict["beta_low"], high=strict["beta_high"]),
                  "conservative recovery, threshold-free slope", 2, selection)
    expect_signed(stellar["heterogeneity"]["conservative"]["recovered"],
                  "slope of the recovered CGs of the conservative check", 2, selection)
    expect_signed(stellar["active_low"], "specific star-formation rate among low-mass star-forming satellites", 3)
    expect_signed(stellar["inner_low"], "low-mass contrast at x < 0.5")
    expect_signed(stellar["matched"]["low"]["Q"], "direct low-mass matching in the pooled sample")
    common = models.partition(r"\label{tab:veto}")[2].partition(r"\end{table}")[0]
    paired = stellar["common_quartets"]["common_low"]
    expect_signed(paired["shift"], "paired shift between isolation apertures")
    for ap in ("angular", "r072"):
        expect_signed(paired[ap]["direct"]["Q"], f"direct match at both apertures, {ap}", section=models)
    expect_signed(stellar["conservative_recovery"]["low"]["Q"], "conservative recovery, low-mass contrast")
    for cut in ("strict", "relaxed"):
        apertures = stellar["common_quartets"][cut]
        for aperture, pair in apertures.items():
            for side in ("low", "high"):
                expect_signed(pair[side]["Q"], f"common quartet veto, {cut}, {aperture}, {side}", section=common)
    for catalogue in ("main", "extension", "combined"):
        for term in ("low", "high", "change"):
            expect_signed(stellar[catalogue][term]["Q"], f"stellar mass, {catalogue}, {term}", section=contrasts)
    for catalogue in ("main", "extension"):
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
        expect_signed(stellar["halo"]["low"][key]["Q"], f"main low mass, {key}")
    for key, row in stellar["radius"].items():
        expect_signed(row["without"], f"quenching without radial terms, {key}")
    abstract = tex.partition(r"\abstract")[2].partition(r"\keywords")[0]
    neighbours, outside = stellar["neighbours"], stellar["unselected_hmcg"]
    surroundings = tex.partition(r"\label{sec:isolation}")[2].partition(r"\section{Discussion}")[0]
    physical = stellar["physical"]
    full, pooled = physical["catalogue"], physical["pooled"]
    for key in ("catalogue", "pooled"):
        expect_signed(physical[key]["low"]["Q"], f"{key} low-mass contrast in kpc", section=abstract)
        expect_signed(physical[key]["high"]["joint"], f"{key} massive quenched early types", section=abstract)
    expect_signed(pooled["low"]["direct"]["Q"]["after"], "low-mass neighbour match", section=abstract)
    for key in ("selected", "all_257"):
        expect_signed(outside[key]["low"]["Q"], f"scope of the low-mass contrast, {key}", section=abstract)
    expect_signed(full["low"]["direct"]["Q"]["after"], "low-mass neighbour match, CGs matched in full", section=surroundings)
    expect_signed(pooled["low"]["inner"], "low-mass contrast at x < 0.5 with neighbour distance", section=surroundings)
    for key in ("model", "model_unmatched"):
        expect_signed(pooled["low"]["direct"][key], f"regression on the targets of the direct match, {key}",
                      section=surroundings)
    expect_signed(pooled["low"]["shift"], "shift with neighbour distance in kpc", section=surroundings)
    expect_signed(neighbours["beyond_r200"]["low"]["Q"], "no neighbour inside r200c on both sides", section=surroundings)
    expect_signed(neighbours["fixed"]["low"]["Q"], "scaled neighbour distance check", section=models)
    for term in ("low", "high", "change"):
        for y in ("Q", "E"):
            expect_signed(pooled[term][y], f"neighbour adjustment in kpc, {term}, {y}", section=contrasts)
    joint = surroundings.partition(r"\label{sec:joint}")[2]
    for key in ("all", "shared", "shared_dr16"):
        expect_signed(physical["roles"]["catalogue"][key]["difference"], f"satellite minus BGG, {key}",
                      section=models if key == "shared_dr16" else joint)
    for key in ("catalogue", "pooled"):
        expect_signed(physical[key]["high"]["direct"]["joint"]["after"],
                      f"{key} massive passive early types, direct", section=joint)
    expect_signed(pooled["change"]["E"], "mass dependence of morphology", section=joint)
    scope = tex.partition(r"\label{sec:visibility}")[2].partition(r"\subsection{")[0]
    for key in ("selected", "left_out", "only_multi", "not_multi", "all_257"):
        expect_signed(outside[key]["low"]["Q"], f"HMCGs at fixed radius in kpc, {key}", section=scope)
    for limit, row in stellar["magnitude_limit"]["completed"].items():
        for key in ("radial", "distance"):
            for section in (selection, scope)[: 2 if limit == "3.0" else 1]:
                expect_signed(row["low"][key], f"low-mass contrast within {limit} mag, {key}", section=section)
        expect_signed(row["high"]["joint"], f"massive quenched early types within {limit} mag", section=selection)
    for key in ("spectra", "slope"):
        expect_signed(stellar["colour"][key], f"slope difference of the recovered CGs, all satellites, {key}", 2, recovered)
    for arm in ("low", "high"):
        expect_signed(outside["selected_minus_left_out"][arm]["Q"], f"our CGs minus those left out, {arm}", section=scope)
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
