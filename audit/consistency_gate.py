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
   completed_satellites.csv and completed_parent.csv, recomputed here), the HMCG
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
    parent = sample["parent_sample"]
    census = read("output", "cores", "completed_parent.csv")
    companions = census[census.cg == 1]
    ids = -companions.host
    if not census.objid.is_unique or set(ids) != set(restored.index):
        fail("duplicated galaxy or missing CG in the parent sample")
    if not (companions.groupby(ids).size().reindex(restored.index) == restored.n - 1).all():
        fail("parent companion counts disagree with the deduplicated catalogue")
    if not (companions.complete.eq(~ids.map(restored.lost)) & companions.selected.eq(ids.isin(groups.index))).all():
        fail("parent selection or catalogue completeness differs from the group tables")
    classified = companions.dropna(subset=["mass", "Q", "E"])
    for key, keep in (("all", classified.cg == 1), ("complete", classified.complete),
                      ("incomplete", ~classified.complete), ("selected", classified.selected),
                      ("left_out", ~classified.selected)):
        for side, arm in (("high", classified.mass >= 10), ("low", classified.mass < 10)):
            u = classified[keep & arm]
            row = parent[key][side]
            events = (u.Q * u.E if side == "high" else u.Q).sum()
            if (len(u), u.host.nunique(), events) != (row["n"], row["hosts"], row["events"]):
                fail(f"incorrect denominator or count for {key} {side} in parent comparison")
    high = classified[classified.mass >= 10]
    events, hosts = int((high.Q * high.E).sum()), high.host.nunique()
    joint = f"{events} of {len(high)}"
    if (f"{len(high)} massive companions in {hosts} of the {companions.host.nunique()} CGs, {events} meet both criteria"
            not in tex.partition(r"\abstract")[2].partition(r"\keywords")[0]):
        fail("parent joint count missing from the abstract")
    if f"{joint} classified massive companions in {hosts} CGs" not in tex.partition(r"\label{sec:conclusion}")[2]:
        fail("parent joint count or contributing CG count missing from the conclusions")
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
    contrasts = tex.partition(r"\label{tab:radial}")[2].partition(r"\end{table*}")[0]
    table = tex.partition(r"\label{tab:sample}")[2].partition(r"\end{table}")[0]
    for name, side in [("Main CGs", ~extension), ("Additional CGs", extension)]:
        for label, chosen in [(name, side), ("matched in full", side & ~side.index.isin(new)), ("recovered", side & side.index.isin(new))]:
            v = satellites[satellites.unit.isin(chosen.index[chosen])]
            row = f"{label} & {chosen.sum()} & {int((groups.n[chosen] - 1).sum())} & {(v.mass < 10).sum()} & {(v.mass >= 10).sum()}"
            if row not in table:
                fail(f"sample table lacks the row {row}")
    totals = (f"Primary sample & {len(groups)} & {int((groups.n - 1).sum())} & "
              f"{(satellites.mass < 10).sum()} & {(satellites.mass >= 10).sum()}")
    if totals not in table:
        fail("primary sample row differs from group and satellite tables")
    selection = sample["selection"]
    total_hosts = selection["ordinary_hosts"] - selection["wrong_bgg_hosts"]
    if total_hosts != selection["pool_hosts"] + selection["ctrl_hosts"]:
        fail("ordinary host totals disagree across luminosity ranges")
    if sample["combined"]["hosts"] != selection["measured_hosts"] - selection["wrong_bgg_measured"]:
        fail("classified ordinary host count differs from the selection census")
    if f"Ordinary groups & {total_hosts} & " not in table:
        fail("pre-measurement ordinary host count missing from the sample table")
    headline = tex.partition(r"\label{tab:q}")[2].partition(r"\end{table*}")[0]
    for side, subset in (("low", satellites[satellites.mass < 10]), ("high", satellites[satellites.mass >= 10])):
        count_row = f"{len(subset)} & {int(subset.Q.sum())} & {int((subset.Q * subset.E).sum())} & "
        if f"Radius only & {count_row}" not in headline or f"Radius and neighbour distance & {count_row}" not in headline:
            fail(f"{side}: combined denominators or joint counts differ from the satellite table")
        direct = sample["physical"]["pooled"][side]["direct"]
        support = direct["support"]
        if sum(support["host_counts"]) != len(subset) or support["host_counts"][-1] != direct["n"]:
            fail(f"{side}: direct matches disagree with the host count distribution")
        if sum(row["matched"] for row in support["radial"]) != direct["n"]:
            fail(f"{side}: direct matches disagree with the radial coverage")
        row = f"{direct['n']} & {direct['Q']['events']} & {direct['joint']['events']} & "
        if headline.count(row) != 3:
            fail(f"{side}: the three matching comparisons need a common target sample")
    for flag in (False, True):
        v = satellites[satellites.unit.isin(new).eq(flag)]
        for side in (v[v.mass < 10], v[v.mass >= 10]):
            counts = f" & {len(side)} & {int(side.Q.sum())} & {int((side.Q * side.E).sum())} & "
            if counts not in headline:
                fail(f"joint counts by origin missing from the main table (recovered: {flag})")
            if f"{int(side.Q.sum())}/{len(side)} & {100 * side.Q.mean():.1f}" not in contrasts:
                fail(f"quenched counts by origin missing from the contrast table (recovered: {flag})")

    mixed = satellites[satellites.mass.ge(10).groupby(satellites.host).transform("nunique").eq(2)]
    low_active = set(mixed.loc[(mixed.mass < 10) & (mixed.Q == 0), "host"])
    high_quenched = set(mixed.loc[(mixed.mass >= 10) & (mixed.Q == 1), "host"])
    high_joint = set(mixed.loc[(mixed.mass >= 10) & (mixed.Q == 1) & (mixed.E == 1), "host"])
    massive = satellites[satellites.mass >= 10]
    alone = massive.groupby("host").host.transform("size").eq(1)
    lone, others = massive[alone], massive[~alone]
    companions = sample["physical"]["weights"]["companions"]
    hosts = sample["within_cg"]["paired"]
    if f"Of these {hosts['hosts']}, {hosts['joint']['coexist']} contain" not in tex:
        fail("coexistence of star-forming and quenched early-type satellites missing from paper")
    counts = {
        "CGs in the halo analysis": (len(groups), selection["total"]),
        "CGs classified by host membership": (len(groups), membership["hosts"]),
        "CGs with classified satellites": (satellites.host.nunique(), membership["measured"]),
        "CGs with both mass ranges": (mixed.host.nunique(), hosts["hosts"]),
        "CGs with a single classified massive satellite": (len(lone), companions["single"]["cgs"]),
        "quenched spirals among single massive satellites": (int((lone.Q * (1 - lone.E)).sum()), companions["single"]["quenched_spirals"]),
        "quenched spirals in the other CGs": (int((others.Q * (1 - others.E)).sum()), companions["several"]["quenched_spirals"]),
        "massive satellites in the other CGs": (len(others), companions["several"]["satellites"]),
        "CGs with low-mass SF and high-mass quenched early types": (len(low_active & high_joint), hosts["joint"]["coexist"]),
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
    contrasts = tex.partition(r"\label{tab:radial}")[2].partition(r"\end{table*}")[0]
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
    for where, section in (("catalogue comparison", recovered), ("Appendix B", models)):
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
            expect_signed(pair["high"]["joint"]["radial"], f"massive joint, common veto, {cut}, {aperture}", section=common)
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
    joint = tex.partition(r"\label{sec:joint}")[2].partition(r"\subsection{")[0]
    roles = tex.partition(r"\label{sec:mean}")[2].partition(r"\section{Discussion}")[0]
    physical = stellar["physical"]
    full, pooled = physical["catalogue"], physical["pooled"]
    headline = tex.partition(r"\label{tab:q}")[2].partition(r"\end{table*}")[0]
    selection_info = stellar["selection"]
    if not (0 <= abstract.find(str(selection_info["total"])) < abstract.find(str(selection_info["published"]))):
        fail("abstract should introduce all CGs before the catalogue subset")
    if f"all {outside['n_total_clean']} unflagged CGs" not in abstract:
        fail("parent HMCG sample missing from abstract")
    for side, outcome in (("low", "Q"), ("high", "joint")):
        endpoint = stellar["joint"][side]
        direct = pooled[side]["direct"]
        for key in ("pooled", "catalogue", "recovered"):
            expect_signed(physical[key][side][outcome], f"{key}, {side}, {outcome}", section=headline)
        for section in (abstract, headline):
            expect_signed(pooled[side][outcome], f"combined {side}, {outcome}", section=section)
            expect_signed(direct[outcome]["after"], f"direct {side}, {outcome}", section=section)
        for key in ("matched", "restricted"):
            expect_signed(direct["support"][key][outcome]["distance"], f"{side} matched targets, {key}", section=headline)
        for key in ("difference", "uniform_difference"):
            expect_signed(endpoint[key], f"{side}, catalogue comparison, {key}", section=joint)
        for key in ("linear_radius", "quadratic_radius", "quartets", "flux"):
            expect_signed(stellar["distance_checks"][key][side], f"{side}, sensitivity, {key}")
        for fit in ("strict", "uniform"):
            expect_signed(endpoint[fit], f"{side}, {fit} selection", section=selection)
    parent = stellar["parent_sample"]
    conclusions = tex.partition(r"\label{sec:conclusion}")[2].partition(r"\section*{Data availability}")[0]
    expect_signed(parent["incomplete"]["high"]["distance"], "massive joint, CGs with missing members", section=abstract)
    for section in (abstract, conclusions):
        expect_signed(stellar["joint"]["high"]["radial"], "massive joint without neighbour distance", section=section)
        expect_signed(parent["all"]["high"]["radial"], "massive joint without neighbour distance, parent sample", section=section)
    for block in (stellar["joint"]["multinomial"], parent["classes"]):
        for key, row in block.items():
            expect_signed(row, f"four classes, {key}", section=models)
    expect_signed(stellar["joint"]["high"]["shift"], "massive joint, neighbour adjustment", section=surroundings)
    for key in ("all_early", "all_spiral", "adverse", "favourable"):
        expect_signed(stellar["joint"]["missing"][key], f"missing morphology, {key}")
    expect_signed(pooled["low"]["direct"]["Q"]["shift"], "paired shift, direct low-mass match", section=surroundings)
    for key in ("below_10", "below_10.5"):
        expect_signed(stellar["radius"][key]["shift"], f"paired radial shift, {key}",
                      section=tex.partition(r"\label{sec:radius}")[2].partition(r"\label{sec:profile}")[0])
    for side in ("low", "high"):
        for section in (abstract, conclusions):
            expect_signed(parent["all"][side]["distance"], f"all unflagged CGs, {side} mass", section=section)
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
            expect_signed(pooled[term][y], f"neighbour adjustment in kpc, {term}, {y}",
                          section=(joint if y == "E" else surroundings) if term == "change" else headline)
    for key in ("all", "shared", "shared_dr16"):
        expect_signed(physical["roles"]["catalogue"][key]["difference"], f"satellite minus BGG, {key}",
                      section=models if key == "shared_dr16" else roles)
    for key in ("catalogue", "pooled"):
        expect_signed(physical[key]["high"]["direct"]["joint"]["after"],
                      f"{key} massive quenched early types, direct", section=joint)
    expect_signed(pooled["change"]["E"], "mass dependence of morphology", section=joint)
    for key in ("before", "shift"):
        expect_signed(pooled["high"]["direct"]["joint"][key], f"same massive satellites, {key}", section=joint)
    scope = tex.partition(r"\label{sec:visibility}")[2].partition(r"\subsection{")[0]
    parent_table = models.partition(r"\label{tab:parent}")[2].partition(r"\end{table*}")[0]
    checks = models.partition(r"\label{tab:parent_checks}")[2].partition(r"\end{table*}")[0]
    coverage = tex.partition(r"\label{sec:coverage}")[2].partition(r"\subsection{")[0]
    for key in ("only_multi", "not_multi"):
        expect_signed(outside[key]["low"]["Q"], f"HMCGs at fixed radius in kpc, {key}", section=scope)
    for key in ("selected", "left_out", "all_257"):
        expect_signed(outside[key]["low"]["Q"], f"HMCGs at fixed radius in kpc, {key}", section=parent_table)
    for name in ("all", "selected", "left_out", "complete", "incomplete"):
        for side in ("low", "high"):
            for key in ("radial", "distance"):
                expect_signed(parent[name][side][key], f"parent sample, {name}, {side}, {key}", section=parent_table)
    for key in ("complete", "incomplete"):
        expect_signed(parent[key]["high"]["distance"], f"massive joint, {key}", section=abstract)
        expect_signed(parent[key]["high"]["distance"], f"massive joint, {key}", section=conclusions)
    for key in ("Q", "E", "exclude_central"):
        expect_signed(parent["checks"][key]["all"], f"parent high mass, {key}", section=scope)
    for key in ("radial_same", "shift", "noncentral", "incomplete_minus_complete"):
        expect_signed(parent["direct"][key], f"parent direct, {key}", section=scope)
    for key in ("single", "split", "same_centre", "centre_only", "all_q", "all_classes", "noncentral"):
        expect_signed(parent["checks"][key]["difference"], f"parent sensitivity, {key}", section=checks)
    deficit = tex.partition(r"\label{sec:deficit}")[2].partition(r"\section{Conclusions}")[0]
    for arm in ("low", "high"):
        for key in ("ha_E_ap", "ha_no_agn_like"):
            expect_signed(res["mass_split"][arm][key], f"strong Halpha, {arm}, {key}", section=deficit)
    origin = tex.partition(r"\label{sec:origin}")[2].partition(r"\subsection{")[0]
    for name, sample in (("parent", parent), ("primary", stellar["joint"])):
        for key in ("radial", "distance"):
            expect_signed(sample["early_types"][key], f"massive early types, {name}, {key}", section=origin)
    expect_signed(parent["early_types"]["spirals"], "quenched fraction among massive spirals", section=origin)
    for name, row in (("low sSFR", physical["dn4000"]), ("weak Halpha", physical["dn4000"]["halpha"])):
        expect_signed(row, f"4000 A break of massive early types, {name}", 3, origin)
    expect_signed(parent["colour"], "colour of massive quenched early types", 3, origin)
    morphology = tex.partition(r"\label{sec:morphology}")[2].partition(r"\subsection{")[0]
    for key in ("E", "DS", "sersic", "s0_minus_ell"):
        expect_signed(physical["auto"][key], f"massive quenched early types by {key}", section=morphology)
    for key in ("bright", "faint", "difference"):
        expect_signed(parent["surface_brightness"][key], f"massive joint by surface brightness, {key}", section=origin)
    for key in ("colour", "halpha"):
        expect_signed(parent["checks"]["measurement"][key], f"missing members, {key}", section=coverage)
    # Equal weight per group helps one result and weakens the other. The text must give both.
    weights_table = models.partition(r"\label{tab:weights}")[2].partition(r"\end{table}")[0]
    for name, sample in (("primary", physical), ("parent", parent)):
        weights = sample["weights"]
        for scheme in ("satellites", "groups"):
            for key, row in weights[scheme]["distance"].items():
                expect_signed(row, f"weights, {name}, {scheme}, {key}", section=weights_table)
        for model in ("radial", "distance"):
            expect_signed(weights["groups"][model]["joint"], f"equal weight per group, {name}, {model}", section=surroundings)
        expect_signed(weights["groups"]["radial"]["joint"], f"equal weight per group, {name}", section=conclusions)
        expect_signed(weights["groups"]["distance"]["quenched_spiral"], f"quenched spirals per group, {name}", section=origin)
    per_group = physical["weights"]["groups"]["distance"]
    for key in ("low_Q", "Q", "Q_change"):
        expect_signed(per_group[key], f"equal weight per group, {key}", section=surroundings)
    expect_signed(per_group["low_Q"], "low-mass deficit with equal weight per group", section=conclusions)
    expect_signed(per_group["E_at_fixed_Q"], "early types at fixed quenching, equal weight per group", section=origin)
    expect_signed(physical["weights"]["companions"]["without_single"]["E_at_fixed_Q"],
                  "the same without CGs with a single massive satellite", section=origin)
    for model, row in physical["richness"].items():
        expect_signed(row, f"massive joint at fixed richness, {model}", section=surroundings)
    expect_signed(parent["next_neighbour"]["high"], "next neighbour, parent sample", section=models)
    for key in ("leave", "leave_high"):
        expect_signed(physical[key], f"next neighbour, {key}", section=models)
    for side in ("low", "high"):
        expect_signed(stellar["distance_checks"]["no_overlap"][side], f"without HMCG 335, {side}", section=selection)
    for row in parent["checks"]["cuts"].values():
        expect_signed(row, "alternative mass cut", section=models)
    for key in ("q_only", "all_early", "all_spiral", "adverse", "photo"):
        expect_signed(parent["missing"][key]["all"], f"missing measurements, {key}", section=models)
    for key in ("all_q", "all_classes", "centre_only"):
        expect_signed(parent["checks"][key]["difference"], f"coverage, {key}", section=coverage)
    expect_signed(parent["missing"]["photo"]["difference"], "photometric sensitivity", section=coverage)
    for key in ("incomplete_minus_complete", "left_out_incomplete_minus_complete"):
        expect_signed(parent[key]["high"], f"massive joint, {key}", section=scope)
    for name, key in (("left_out_complete", "distance"), ("left_out_complete", "radial"), ("left_out_incomplete", "distance")):
        expect_signed(parent[name]["high"][key], f"massive joint, {name}, {key}", section=scope)
    for key in ("radial", "distance"):
        for section in (selection, scope):
            expect_signed(stellar["magnitude_limit"]["completed"]["3.0"]["low"][key],
                          f"low-mass contrast within 3.0 mag, {key}", section=section)
    for side, outcome in (("low", "Q"), ("high", "joint")):
        for row in pooled[side]["direct"]["tolerances"]:
            expect_signed(row[outcome], f"direct match within {row['width']} dex, {side}", section=models)
    for key in ("spiral", "early", "difference"):
        expect_signed(stellar["joint"]["quenched_by_class"][key], f"low-mass quenched galaxies, {key}")
    for key in ("spectra", "slope"):
        expect_signed(stellar["colour"][key], f"slope difference of the recovered CGs, all satellites, {key}", 2, recovered)
    expect_signed(parent["selected_minus_left_out"]["low"], "primary CGs minus the others, low mass", section=scope)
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
