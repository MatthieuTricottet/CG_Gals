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

# The rows of tab:parent cross catalogue coverage with primary-sample selection.
# Columns within each block refer to the same DR16 comparison, even for the 160 CGs.
PARENT_BLOCKS = (
    ("With or without", "selected", "left_out", "all"),
    ("Without", "selected_complete", "left_out_complete", "complete"),
    ("With", "selected_incomplete", "left_out_incomplete", "incomplete"),
)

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
    included, complete = companions.selected, companions.complete
    for key, keep in (("all", companions.cg == 1), ("complete", complete), ("incomplete", ~complete),
                      ("selected", included), ("left_out", ~included),
                      ("selected_complete", included & complete), ("selected_incomplete", included & ~complete),
                      ("left_out_complete", ~included & complete), ("left_out_incomplete", ~included & ~complete)):
        if companions.loc[keep, "host"].nunique() != parent[key]["cgs"]:
            fail(f"incorrect CG count for {key} in parent comparison")
        measured = classified[keep.loc[classified.index]]
        for side, u in (("high", measured[measured.mass >= 10]), ("low", measured[measured.mass < 10])):
            row = parent[key][side]
            events = (u.Q * u.E if side == "high" else u.Q).sum()
            if (len(u), u.host.nunique(), events) != (row["n"], row["hosts"], row["events"]):
                fail(f"incorrect denominator or count for {key} {side} in parent comparison")
            if side == "high" and key in ("all", "complete", "incomplete"):
                name = "parent" if key == "all" else key
                if sample["radial_effect"][name]["n"] != len(u):
                    fail(f"incorrect number of massive companions for the {name} radial comparison")
    high = classified[classified.mass >= 10]
    mixed = classified[classified.groupby("host").Q.transform("nunique") == 2]
    conditional = parent["trend"]["slopes"]["conditional"]
    if (len(mixed), mixed.host.nunique()) != (conditional["n"], conditional["cgs"]):
        fail("conditional fit must use only CGs with both active and quenched companions")
    for key in ("low_Q", "high_Q", "high_joint"):
        row = parent["factorial"][key]
        v = classified[classified.mass < 10] if key == "low_Q" else high
        if (len(v), v.host.nunique()) != (row["n"], row["hosts"]):
            fail(f"{key}: selection and coverage comparison differs from the CG census")
    events, hosts = int((high.Q * high.E).sum()), high.host.nunique()
    if (f"{len(high)} massive companions in {hosts} of the {companions.host.nunique()} CGs, {events} are quenched early types"
            not in tex.partition(r"\abstract")[2].partition(r"\keywords")[0]):
        fail("parent joint count missing from the abstract")
    scope = tex.partition(r"\label{sec:visibility}")[2].partition(r"\subsection{")[0]
    if (f"Of {len(high)} classified massive companions in {hosts} of the {companions.host.nunique()} CGs, "
            f"{events} are quenched early types") not in scope:
        fail("parent joint count or contributing CG count missing from the results")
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
        key = "primary" if side == "high" else "primary_low"
        if sample["radial_effect"][key]["n"] != len(subset) or f"Without radius & {count_row}" not in headline:
            fail(f"{side}: satellite counts without radius differ from the satellite table")
        direct = sample["physical"]["pooled"][side]["direct"]
        support = direct["support"]
        if sum(support["host_counts"]) != len(subset) or support["host_counts"][-1] != direct["n"]:
            fail(f"{side}: direct matches disagree with the host count distribution")
        if sum(row["matched"] for row in support["radial"]) != direct["n"]:
            fail(f"{side}: direct matches disagree with the radial coverage")
        row = f"{direct['n']} & {direct['Q']['events']} & {direct['joint']['events']} & "
        if headline.count(row) != 1:
            fail(f"{side}: direct matching counts missing from the main table")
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
    primary = tex.partition(r"\label{sec:joint}")[2].partition(r"\subsection{")[0]
    if (f"{len(massive)} classified satellites" not in primary or
            f"from {massive.host.nunique()} of the {len(groups)} CGs" not in primary):
        fail("massive satellite count or contributing CG count missing from the primary results")
    alone = massive.groupby("host").host.transform("size").eq(1)
    lone, others = massive[alone], massive[~alone]
    companions = sample["physical"]["weights"]["companions"]
    hosts = sample["within_cg"]["paired"]
    appendix = tex.partition(r"\label{app:open}")[2].partition(r"\end{appendix}")[0]
    if (f"Of the {hosts['hosts']} CGs with classified satellites in both mass ranges, "
            f"{hosts['joint']['coexist']} contain") not in appendix:
        fail("coexistence of star-forming and quenched early-type satellites missing from Appendix C")
    counts = {
        "CGs in the halo analysis": (len(groups), selection["total"]),
        "CGs classified by host membership": (len(groups), membership["hosts"]),
        "CGs with classified satellites": (satellites.host.nunique(), membership["measured"]),
        "CGs with both mass ranges": (mixed.host.nunique(), hosts["hosts"]),
        "CGs with a single classified massive satellite": (len(lone), companions["single"]["cgs"]),
        "quenched spirals among single massive satellites": (int((lone.Q * (1 - lone.E)).sum()), companions["single"]["quenched_spirals"]),
        "CGs with low-mass SF and high-mass quenched early types": (len(low_active & high_joint), hosts["joint"]["coexist"]),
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
    counts |= {f"parent CGs with {name}": (int(restored.lost.eq(lost).sum()), parent[key]["cgs"])
               for name, lost, key in (("no missing member", False, "complete"), ("missing members", True, "incomplete"))}
    # These counts stay in the analysis, and the paper no longer quotes them.
    for name, recomputed, reported in (
            ("quenched spirals in the other CGs", int((others.Q * (1 - others.E)).sum()), companions["several"]["quenched_spirals"]),
            ("massive satellites in the other CGs", len(others), companions["several"]["satellites"]),
            ("CGs with both populations", len(low_active & high_quenched), hosts["coexist"])):
        if recomputed != reported:
            fail(f"{name}: galaxy table gives {recomputed}, results.json {reported}")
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
    census = pd.read_csv(os.path.join(BASE, "output", "cores", "completed_parent.csv"))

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

    def section(label, end=r"\subsection{", within=tex):
        return within.partition(rf"\label{{{label}}}")[2].partition(end)[0]

    ladder = res["ladder"]["models"]
    for key in ("rg_pairs", "cg_pairs"):
        pair = res["isolation"][key]
        model = pair["adjusted_mass_z"]
        if (pair["n_whole"], pair["n_partial"]) != (model["n_cg"], model["n_ctrl"]):
            fail(f"{key} uses different satellites for raw and adjusted estimates")
    if res["multiplicity"]["n_boot"] != res["ladder"]["n_boot"]:
        fail("multiplicity does not use the common host bootstrap")

    # The halo results of the paper use the sample with the recovered CGs.
    stellar = res["completed"]
    physical, parent, joint = stellar["physical"], stellar["parent_sample"], stellar["joint"]
    pooled, outside = physical["pooled"], stellar["unselected_hmcg"]
    abstract = tex.partition(r"\abstract")[2].partition(r"\keywords")[0]
    excess, scope, low_mass, missing = (
        section(f"sec:{name}") for name in ("joint", "visibility", "profile", "missing"))
    surroundings = section("sec:isolation", r"\section{")
    origin, coverage, previous = (section(f"sec:{name}") for name in ("origin", "coverage", "previous"))
    deficit = section("sec:deficit", r"\section{")
    conclusions = section("sec:conclusion", r"\section*{Data availability}")
    selection = section("app:selection", r"\label{app:models}")
    models = section("app:models", r"\label{app:open}")
    appendix = section("app:open", r"\end{document}")
    headline = section("tab:q", r"\end{table*}")
    contrasts, parent_table, checks = (section(f"tab:{name}", r"\end{table*}") for name in ("radial", "parent", "parent_checks"))
    veto, weights_table, tolerances, classes = (
        section(f"tab:{name}", r"\end{table}") for name in ("veto", "weights", "tolerance", "classes"))

    # Abstract, main table and conclusions.
    selected = stellar["selection"]
    if not (0 <= abstract.find(str(selected["total"])) < abstract.find(str(selected["published"]))):
        fail("abstract should introduce all CGs before the catalogue subset")
    if f"all {outside['n_total_clean']} CGs" not in abstract or "lacking redshifts" not in abstract:
        fail("parent HMCG sample or redshift flag missing from abstract")
    for side, outcome in (("low", "Q"), ("high", "joint")):
        direct = pooled[side]["direct"]
        for where in (abstract if side == "high" else low_mass, headline, conclusions):
            expect_signed(pooled[side][outcome], f"primary sample, {side}, {outcome}", section=where)
        expect_signed(direct[outcome]["after"], f"direct {side}, {outcome}", section=headline)
        parent_locations = (abstract, scope, conclusions) if side == "high" else (low_mass, conclusions)
        for where in parent_locations:
            expect_signed(parent["all"][side]["distance"], f"parent sample, {side}", section=where)
        for sample in ("pooled", "catalogue", "recovered"):
            for y in ("Q", "E", "joint"):
                expect_signed(physical[sample][side][y], f"{sample}, {side}, {y}", section=headline)
        for fit in ("strict", "uniform"):
            expect_signed(joint[side][fit], f"{side}, {fit} selection", section=selection)
        expect_signed(stellar["distance_checks"]["linear_radius"][side], f"{side}, linear radius", section=models)
        for row in direct["tolerances"]:
            expect_signed(row[outcome], f"direct match within {row['width']} dex, {side}", section=tolerances)

    # Compare successive adjustments on the same massive satellites.
    radius = stellar["radial_effect"]
    free_rows = [part.partition(r"\\")[0].split(" & ") for part in headline.split("Without radius & ")[1:]]
    if [len(row) for row in free_rows] != [6, 6]:
        fail("missing or malformed row without radius in the main table")
    else:
        for name, row in zip(("primary", "primary_low"), free_rows):
            for key, cell in zip(("without_Q", "without_E", "without"), row[3:]):
                expect_signed(radius[name][key], f"{name} satellites, {key}", section=cell)
    for key in ("complete", "incomplete"):
        expect_signed(radius[key]["radial"], f"massive joint at fixed radius, {key}", section=scope)
        expect_signed(parent[key]["high"]["distance"], f"massive joint, {key}", section=scope)
    for where in (abstract, excess, conclusions):
        expect_signed(radius["primary"]["without"], "massive joint without radius", section=where)
        expect_signed(joint["high"]["radial"], "massive joint without neighbour distance", section=where)
    for key, where in (("primary", excess), ("parent", scope)):
        expect_signed(radius[key]["radius_shift"], f"paired change after fitting radius, {key}", section=where)
        expect_signed(radius[key]["radius_after_neighbour"], f"radius after neighbour, {key}", section=models)
        expect_signed(stellar["thresholds"][key]["ssfr"]["-11.0"], f"fixed sSFR, {key}", section=selection)
    for where in (abstract, scope):
        expect_signed(radius["parent"]["without"], "massive joint without radius, parent", section=where)
    expect_signed(radius["incomplete_minus_complete"]["without"], "difference by missing members without radius", section=scope)

    # The massive quenched early types and their extension to the parent sample.
    for key in ("Q", "E", "joint"):
        expect_signed(pooled["high"][key], f"massive satellites, {key}", section=excess)
    expect_signed(physical["weights"]["groups"]["radial"]["joint"],
                  "equal group weights at fixed radius", section=conclusions)
    expect_signed(pooled["high"]["direct"]["joint"]["after"], "direct matching at high mass", section=excess)
    expect_signed(joint["missing"]["adverse"], "missing morphology, adverse case", section=excess)
    for where in (abstract, scope):
        expect_signed(parent["all"]["high"]["radial"], "parent sample without neighbour distance", section=where)
    expect_signed(parent["direct"], "parent sample, direct matching", section=scope)
    expect_signed(parent["checks"]["exclude_central"]["all"], "parent sample without centrals", section=scope)
    expect_signed(parent["incomplete_minus_complete"]["high"], "difference by missing members", section=scope)
    expect_signed(parent["left_out_incomplete_minus_complete"]["high"], "the same among the other CGs", section=scope)
    expect_signed(parent["left_out"]["low"]["distance"], "other CGs, low mass", section=low_mass)
    # Check each cell, not just the presence of the number somewhere in the table.
    # This catches a swap of the 177 and 80 CGs or of the two distance adjustments.
    body = parent_table.partition(r"\midrule")[2].partition(r"\bottomrule")[0]
    rows = [[cell.strip() for cell in line.partition(r"\\")[0].split("&")]
            for line in body.splitlines() if "&" in line]
    if len(rows) != 3 * len(PARENT_BLOCKS) or any(len(row) != 9 for row in rows):
        fail("missing or malformed rows in tab:parent")
    else:
        for index, (title, *keys) in enumerate(PARENT_BLOCKS):
            for offset, (label, name) in enumerate(zip(("Primary", "Other", "All"), keys)):
                cells = rows[3 * index + offset]
                sample = parent[name]
                if cells[:3] != [title if offset == 0 else "", label, str(sample["cgs"])]:
                    fail(f"wrong selection, coverage or CG count in tab:parent for {name}")
                for side, column in (("low", 3), ("high", 6)):
                    if cells[column] != str(sample[side]["n"]):
                        fail(f"wrong companion count in tab:parent for {name}, {side}")
                    for j, key in enumerate(("radial", "distance"), start=column + 1):
                        expect_signed(sample[side][key], f"parent sample, {name}, {side}, {key}", section=cells[j])
    baseline = checks.partition("All classified massive companions & ")[2].partition(r"\\")[0].split(" & ")
    if len(baseline) != 5:
        fail("missing or malformed baseline in tab:parent_checks")
    else:
        for key, column in (("complete", 0), ("incomplete", 2)):
            high = parent[key]["high"]
            if baseline[column] != str(high["n"]):
                fail(f"wrong massive companion count in tab:parent_checks for {key}")
            expect_signed(high["distance"], f"parent sensitivity, baseline, {key}", section=baseline[column + 1])
        expect_signed(parent["incomplete_minus_complete"]["high"], "parent sensitivity, baseline difference", section=baseline[4])
    for key in ("single", "split", "centre_only", "all_q", "all_classes", "noncentral"):
        expect_signed(parent["checks"][key]["difference"], f"parent sensitivity, {key}", section=checks)

    # The low-mass deficit.
    expect_signed(stellar["combined"]["low"]["Q"], "low-mass contrast at fixed radius", section=low_mass)
    expect_signed(pooled["low"]["E"], "low-mass early types", section=low_mass)
    for key in ("without", "shift"):
        expect_signed(stellar["radius"]["below_10"][key], f"radial adjustment, {key}", section=low_mass)
    expect_signed(stellar["inner_low"], "low-mass contrast at x < 0.5", section=low_mass)
    for arm, where in (("low", contrasts), ("high", low_mass)):
        row = stellar["field"]["Q"][arm]
        expect_signed(dict(estimate=row["field_d"], low=row["field_lo"], high=row["field_hi"]), f"CG minus field, {arm} mass",
                      section=where)
    for catalogue in ("main", "extension", "combined"):
        for term in ("low", "high", "change"):
            for y in ("Q", "E"):
                expect_signed(stellar[catalogue][term][y], f"{catalogue}, {term}, {y}", section=contrasts)
    for sample in ("published_clean", "recovered"):
        for term in ("low", "high", "change"):
            for y in ("Q", "E"):
                expect_signed(stellar["samples"][sample][term][y], f"{sample}, {term}, {y}", section=contrasts)

    # Stellar mass and missing members.
    trend = parent["trend"]
    expect_signed(pooled["change"]["Q"], "rise with stellar mass, primary sample", section=missing)
    row = stellar["continuous"]
    expect_signed(dict(estimate=row["beta"], low=row["beta_low"], high=row["beta_high"]), "threshold-free logit slope", 2, missing)
    for key in ("complete", "incomplete"):
        for side in ("low", "high"):
            expect_signed(trend["contrasts"][key][side], f"quenching, {key}, {side}", section=missing)
    expect_signed(trend["contrasts"]["complete"]["change"], "rise with stellar mass, no missing member", section=models)
    expect_signed(trend["contrasts"]["difference"]["change"], "difference between the two rises", section=missing)
    expect_signed(trend["slopes"]["all"], "slope difference, all", 2, missing)
    for key in ("selected", "left_out", "measured"):
        expect_signed(trend["slopes"][key], f"slope difference, {key}", 2, models)
    for key in ("all", "left_out"):
        expect_signed(trend["halpha"][key], f"slope difference with weak Halpha, {key}", 2, models)
    expect_signed(trend["slopes"]["centre_only"], "slope difference, only the brightest member missing", 2, models)
    conditional = trend["slopes"]["conditional"]
    expect_signed(conditional, "slope difference within CGs", 2, missing)
    if f"{conditional['n']} companions in the {conditional['cgs']} CGs" not in missing:
        fail("incorrect sample size for within-CG slope comparison")
    if trend["slopes"]["all"]["cgs"] != census[census.cg == 1].dropna(subset=["mass", "Q", "E", "ld"]).host.nunique():
        fail("the slope between CG companions uses other CGs than the parent table")

    # Surroundings, weights and isolation.
    expect_signed(joint["high"]["shift"], "massive joint, neighbour adjustment", section=surroundings)
    expect_signed(pooled["low"]["shift"], "low-mass quenching, neighbour adjustment", section=surroundings)
    expect_signed(pooled["low"]["direct"]["Q"]["after"], "direct matching at low mass", section=surroundings)
    expect_signed(stellar["isolation"]["isolated_hosts"]["low"]["Q"], "isolated ordinary groups", section=selection)
    for name, sample in (("primary", physical), ("parent", parent)):
        for scheme in ("satellites", "groups"):
            for key, row in sample["weights"][scheme]["distance"].items():
                expect_signed(row, f"weights, {name}, {scheme}, {key}", section=weights_table)
            expect_signed(sample["weights"][scheme]["radial"]["E"], f"weights without D, {name}, {scheme}, E", section=weights_table)
        for model in ("radial", "distance"):
            expect_signed(sample["weights"]["groups"][model]["joint"], f"equal weight per group, {name}, {model}", section=surroundings)
    expect_signed(physical["weights"]["groups"]["distance"]["low_Q"], "low-mass deficit, equal weight per group", section=surroundings)
    angular = stellar["common_quartets"]["strict"]["angular"]
    expect_signed(angular["before"]["low"]["Q"], "same CGs before ordinary isolation", section=surroundings)
    expect_signed(angular["low"]["shift"], "paired shift from ordinary isolation", section=surroundings)
    for side in ("low", "high"):
        shift = stellar["common_quartets"]["common_r100"][side]["shift"]
        expect_signed(shift, f"same CGs with two isolation apertures, {side}", section=models)
    for where in (surroundings, conclusions):
        expect_signed(angular["low"]["Q"], "common angular isolation, low mass", section=where)
    for cut in ("strict", "relaxed"):
        for aperture, pair in stellar["common_quartets"][cut].items():
            for side in ("low", "high"):
                expect_signed(pair[side]["Q"], f"common isolation cut, {cut}, {aperture}, {side}", section=veto)
            expect_signed(pair["high"]["joint"]["radial"], f"massive joint, common isolation cut, {cut}, {aperture}", section=veto)
            expect_signed(pair["high"]["joint"]["direct"], f"matched quartets, {cut}, {aperture}", section=veto)
    for arm, y in (("low", "Q"), ("high", "Q"), ("high", "E")):
        expect_signed(stellar["isolation"]["isolated_hosts"][arm][y], f"isolated hosts, {arm}, {y}", section=contrasts)
    for arm in ("low", "high"):
        field = stellar["field"]["joint"][arm]
        expect_signed(dict(estimate=field["field_d"], low=field["field_lo"], high=field["field_hi"]),
                      f"quenched early types against the field, {arm}", section=contrasts)

    # Matched cores and brightest galaxies in Appendix C.
    for key in ("cg75_broad", "cg75_cores"):
        expect_signed(ladder[key], "early types, " + key, section=appendix)
    cores_q = next(row for row in res["properties"]["rows"]
                   if row["comparison"] == "cores" and row["pop"] == "sat" and row["key"] == "Q")
    expect_signed(cores_q, "matched cores, all masses", section=appendix)
    for arm in ("low", "high"):
        expect_signed(res["mass_split"][arm]["Q"], f"matched cores, {arm} mass", section=appendix)
    expect_signed(physical["roles"]["catalogue"]["shared"]["difference"], "satellite minus BGG, shared hosts", section=appendix)

    # Discussion.
    for block in (joint["multinomial"], parent["classes"]):
        for key, row in block.items():
            expect_signed(row, f"four classes, {key}", section=classes)
    for key, block in (("active_spiral", "Star-forming"), ("quenched_spiral", "Quenched")):
        spiral = classes.partition(rf"\textit{{{block}}}")[2].partition("Spiral & ")[2].partition(r"\\")[0]
        expect_signed(parent["classes"][key], f"parent sample, {key}", section=spiral.rsplit("&", 1)[-1])
    expect_signed(parent["spiral_difference"], "active minus quenched spiral contrasts", section=origin)
    for sample in (joint, parent):
        row = sample["early_types"]["association"]
        if (rf"\({row['ratio']:.2f}\)" not in models or
                rf"\({row['low']:.2f}\)--\({row['high']:.2f}\)" not in models):
            fail("Q and E odds ratio or interval missing from the methods")
    for key, adjustment in (("radial", "without"), ("distance", "with")):
        block = weights_table.partition(rf"High mass, {adjustment} \(D_\perp\)")[2].partition(r"\multicolumn")[0]
        cells = block.partition("\nE & ")[2].partition(r"\\")[0].split(" & ")
        if len(cells) != 4:
            fail(f"missing or malformed early-type row in tab:weights, {key}")
        else:
            expect_signed(parent["early_types"][key], f"massive early types, {key}", section=cells[2])
    expect_signed(parent["surface_brightness"]["difference"], "massive joint by surface brightness", section=models)
    for key in ("E", "DS", "sersic"):
        expect_signed(physical["auto"][key], f"massive quenched early types by {key}", section=selection)
    expect_signed(pooled["high"]["e_given_q"], "early types at fixed quenching", section=origin)
    expect_signed(physical["weights"]["groups"]["distance"]["E_at_fixed_Q"], "the same with equal weight per group", section=origin)
    expect_signed(physical["weights"]["companions"]["without_single"]["E_at_fixed_Q"],
                  "the same without CGs that have one massive satellite", section=origin)
    expect_signed(physical["weights"]["groups"]["radial"]["joint"], "massive joint with equal weight per group", section=abstract)
    expect_signed(physical["dn4000"], "4000 A break of massive quenched early types", 3, origin)
    expect_signed(parent["colour"], "colour of massive quenched early types", 3, origin)
    expect_signed(parent["same_composition"]["free"], "massive companions, with minus without missing members", section=models)
    expect_signed(parent["checks"]["measurement"]["colour"], "the same at fixed colour", section=models)
    expect_signed(parent["checks"]["centre_only"]["difference"], "only the brightest member missing", section=coverage)
    expect_signed(parent["missing"]["photo"]["difference"], "photometric sensitivity", section=coverage)
    catalogue = section("tab:coverage", r"\end{table}")
    for outcome, block in parent["factorial"].items():
        for key, contrast in block["distance"]["contrasts"].items():
            expect_signed(contrast, f"CG-only fit, {outcome}, {key}", section=catalogue)
            if (outcome, key) in (("high_joint", "selection"), ("high_joint", "coverage")):
                expect_signed(contrast, f"CG-only discussion, {outcome}, {key}", section=coverage)
    expect_signed(parent["factorial"]["low_Q"]["distance"]["contrasts"]["selection"],
                  "low-mass quenching, other minus primary CGs", section=deficit)
    expect_signed(parent["factorial"]["high_joint"]["colour"]["contrasts"]["coverage"],
                  "coverage at fixed colour and selection", section=catalogue)
    expect_signed(parent["missing"]["photo"]["all_joint"], "photometric sensitivity, extreme case", section=models)
    check_new_comparisons(res["completed"], tex, section, expect_signed)
    ordinary = trend["ordinary"]
    expect_signed(ordinary, "quenching slopes for ordinary groups with DR16 measurements", 2, coverage)
    if not re.search(rf"\b{ordinary['hosts']} of (?:the )?{ordinary['total_hosts']}\b", coverage):
        fail("ordinary host count with a Tempel neighbour absent from Lim missing from the discussion")
    controls = census[census.cg.eq(0) & census.classified]
    if (ordinary["total_hosts"], ordinary["total_satellites"]) != (controls.host.nunique(), len(controls)):
        fail("ordinary quenching slopes do not use the classified parent controls")
    bright = trend["brightness"]
    expect_signed(bright["slope"], "quenching slopes excluding bright companions", 2, models)
    for key in ("joint", "joint_change"):
        expect_signed(bright[key], f"massive companions excluding bright galaxies, {key}", section=models)
    for key in ("ordinary_only", "cg_only"):
        fit = parent["weight_checks"][key]
        expect_signed(fit["radial"], f"equal group weights, {key}, radius only", section=models)
        expect_signed(fit["distance"], f"equal group weights, {key}, including neighbour distance", section=models)
    for key in ("base", "adjusted", "change"):
        expect_signed(parent["density"]["low"][key], f"1 Mpc counts and dispersion, {key}", section=selection)
    expect_signed(parent["density"]["le20"]["change"], "1 Mpc counts up to 20 galaxies", 2, selection)
    for key in ("without", "with"):
        expect_signed(stellar["radius"]["below_10.5"][key], f"quenching below 10.5, {key} radius", section=previous)
    expect_signed(radius["primary"]["without_Q"], "massive quenching before radius", section=previous)
    expect_signed(stellar["combined"]["high"]["Q"], "massive quenching after radius", section=previous)
    expect_signed(stellar["active_low"], "specific star-formation rate among low-mass star-forming satellites", 3, deficit)
    for arm in ("low", "high"):
        expect_signed(stellar["weak_halpha"][arm]["Q"], f"weak Halpha, {arm} mass", section=selection)
    expect_signed(stellar["classes"]["Q_at_E"], "low-mass quenching at fixed GZ1 class", section=deficit)
    limit = stellar["magnitude_limit"]["completed"]["3.0"]["low"]
    expect_signed(limit["distance"], "low-mass contrast within 3.0 mag", section=deficit)

    # Appendices.
    expect_signed(stellar["velocity"]["speed"], "velocity offset", 2, appendix)
    expect_signed(stellar["referee_checks"]["bgg_conformity"]["change"], "change with the BGG properties", 2, appendix)
    expect_signed(stellar["no_halo_kpc"]["low"], "low mass in kpc without halo mass", section=appendix)
    for key in ("radial", "distance"):
        expect_signed(limit[key], f"low-mass contrast within 3.0 mag, {key}", section=selection)
    for key in ("only_multi", "not_multi"):
        expect_signed(outside[key]["low"]["Q"], f"HMCGs at fixed radius in kpc, {key}", section=selection)
    expect_signed(stellar["combined"]["visible"], "visibility", section=selection)
    expect_signed(stellar["combined"]["visible_p84"], "visibility, 84th percentile", section=selection)
    expect_signed(stellar["fixed_ssfr"]["low"]["Q"], "fixed threshold", section=selection)
    for key in ("leave", "leave_high"):
        expect_signed(physical[key], f"next neighbour, {key}", section=models)
    expect_signed(parent["next_neighbour"]["high"], "next neighbour, parent sample", section=models)
    for row in parent["checks"]["cuts"].values():
        expect_signed(row, "alternative mass cut", section=models)
    expect_signed(parent["missing"]["adverse"]["all"], "missing measurements, adverse case", section=models)
    for group, row in parent["missing"]["photo"]["check"].items():
        for key in ("predicted", "observed"):
            if rf"\({row[key]:.1f}\%\)" not in models:
                fail(f"photometric calibration, {group}, {key}: {row[key]:.1f}% not quoted")
    for key in ("radial", "distance"):
        expect_signed(physical["richness"][key], f"massive joint with host richness, {key}", section=models)
    membership = stellar["membership"]
    for key in ("none", "eligible", "difference"):
        expect_signed(membership["low"][key], f"host membership, low, {key}", section=appendix)
    for y in ("Q", "E"):
        expect_signed(membership["high"]["any"][y], f"host membership, high, {y}", section=appendix)
    for key in ("satellite", "bgg"):
        expect_signed(physical["roles"]["catalogue"]["all"][key], f"early types, {key}", section=appendix)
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


def check_new_comparisons(x: dict, tex: str, section, expect_signed) -> None:
    """One HMCG criterion at a time, the main DR16 query alone, and the position in the host. Counts come from the tables."""
    criteria, coverage, conclusions = (
        section(f"sec:{name}", end) for name, end in (("criteria", r"\section{"), ("coverage", r"\subsection{"),
                                                      ("conclusion", r"\section*{Data")))
    models, appendix = section("app:models", r"\label{app:open}"), section("app:open", r"\end{document}")
    selection = section("app:selection", r"\label{app:models}")
    surroundings, abstract = section("sec:isolation"), tex.partition(r"\abstract")[2].partition(r"\keywords")[0]
    one, spectra, checks = x["one_criterion"], x["other_spectra"], x["primary_checks"]
    for name in ("compact", "isolated"):
        for y in ("joint", "low_Q"):
            expect_signed(one["primary"][name][y], f"CGs against {name} cores, {y}", section=criteria)
        for where, label in ((abstract, "abstract"), (conclusions, "conclusions")):
            expect_signed(one["primary"][name]["joint"], f"CGs against {name} cores, {label}", section=where)
        expect_signed(one["primary"]["effects"][name], f"{name} cores against those that meet neither criterion", section=criteria)
    expect_signed(one["primary"]["neither"]["joint"], "CGs against cores that meet neither criterion", section=criteria)
    for sample in ("primary", "parent"):
        expect_signed(one[sample]["difference"]["joint"], f"isolated minus compact reference, {sample}", section=criteria)
    expect_signed(one["primary"]["additive"], "excess over the additive prediction", section=criteria)
    expect_signed(one["parent"]["additive"], "the same in the parent sample", section=models)
    expect_signed(one["primary"]["both"]["joint"], "cores that meet both criteria", section=models)
    expect_signed(one["primary"]["same_brightness"]["joint"], "compact cores of equal surface brightness", section=models)
    split = checks["inside_outside"]["joint"]
    for zone in ("inside", "outside"):
        expect_signed(split["shared"][zone], f"satellites {zone} the CG, hosts with both", section=criteria)
        expect_signed(split["all"][zone], f"satellites {zone} the CG, all hosts", section=models)
        expect_signed(split["compact_hosts"][zone], f"satellites {zone} the compact quartet", section=models)
    expect_signed(split["shared"]["difference"], "inside minus outside the CG", section=criteria)
    expect_signed(split["shared"]["equal_weights"]["difference"], "the same with equal weight per group", section=criteria)
    for row in split["shared"]["without_rich"]:
        expect_signed(row["difference"], f"inside minus outside, at most {row['limit']} eligible galaxies", section=models)
    expect_signed(split["compact_hosts"]["difference"], "inside minus outside the compact quartet", section=models)
    expect_signed(split["compact_hosts"]["cg_difference"], "inside minus outside the CG, common reference", section=models)
    for where, label in ((criteria, "main text"), (conclusions, "conclusions")):
        expect_signed(split["compact_hosts"]["change"], f"CGs minus compact quartets, inside minus outside, {label}", section=where)
    expect_signed(checks["inside_outside"]["low_Q"]["shared"]["difference"], "inside minus outside the CG, low mass", section=criteria)
    for key in ("surface_brightness", "size", "dispersion", "crossing_time"):
        expect_signed(checks["group_trends"]["joint"][key], f"trend with {key}", 2, models)
    expect_signed(checks["group_trends"]["low_Q"]["crossing_time"], "low-mass trend with crossing time", 2, section("sec:previous"))
    for key in ("fixed", "richness"):
        expect_signed(x["physical"]["ordinary_trend"][key], f"neighbour distance in ordinary groups, {key}", section=surroundings)
    for sample in ("primary", "parent"):
        expect_signed(spectra[sample]["main_query"]["all"]["radial"], f"main DR16 query alone, {sample}", section=selection)
    expect_signed(spectra["parent"]["predicted"]["difference"]["distance"], "coverage with predicted classes", section=coverage)
    expect_signed(spectra["parent"]["all_quenched"]["distance"], "the same with all early types quenched", section=models)
    expect_signed(x["parent_sample"]["missing"]["photo"]["all_but_spirals"], "extreme case that keeps the GZ1 spirals", section=models)
    expect_signed(x["surface_brightness"]["high"], "without satellites that make their CG bright", section=selection)
    expect_signed(x["referee_checks"]["bgg_conformity"]["change_high"], "BGG properties at high mass", 2, appendix)
    expect_signed(x["referee_checks"]["high_velocity"]["speed"], "velocity offset at high mass", 2, appendix)

    # Satellites of the ordinary quartets and of the hosts of the CGs, counted again.
    def read(name):
        return pd.read_csv(os.path.join(BASE, "output", "cores", name))

    parent, quartets, hosts = (read(f"completed_{name}.csv") for name in ("parent", "ordinary_quartets", "host_satellites"))
    massive = parent[parent.cg.eq(0) & parent.classified & parent.mass.ge(10)].merge(quartets[["objid", "compact", "isolated"]], on="objid")
    for name, keep in (("compact", massive.compact & ~massive.isolated), ("isolated", massive.isolated & ~massive.compact),
                       ("neither", ~massive.compact & ~massive.isolated), ("both", massive.compact & massive.isolated)):
        if one["parent"][name]["high"]["n"] != keep.sum():
            fail(f"wrong number of satellites in {name} cores")
    known = hosts[hosts[["mass", "Q", "E"]].notna().all(axis=1) & hosts.mass.ge(10)]
    shared = known[known.groupby("host").inside.transform("nunique") == 2]
    for zone, keep in (("inside", known.inside), ("outside", ~known.inside)):
        both = (shared.inside == (zone == "inside")).sum()
        if (split["all"][zone]["n"], split["shared"][zone]["n"]) != (keep.sum(), both):
            fail(f"wrong number of massive satellites {zone} the CGs")
        elif not re.search(rf"the {keep.sum()} (?:satellites )?{zone}", models) or not re.search(rf"\b{both} (?:satellites )?{zone}", models):
            fail(f"number of massive satellites {zone} the CGs missing from Appendix B")
    if split["shared"]["hosts"] != shared.host.nunique() or f"{shared.host.nunique()} have classified massive satellites both" not in criteria:
        fail("wrong number of hosts with massive satellites on both sides")
    companions, additions = parent[parent.cg.eq(1)], spectra["parent"]["census"]["all"]
    if additions["lacking"] != companions.Q.isna().sum():
        fail("wrong number of CG companions without an sSFR")
    added = companions.classified & (companions.new_spectrum | companions.new_votes)
    if additions["added"] != added.sum() or f"{added.sum()} of the {companions.classified.sum()} classified companions" not in selection:
        fail("wrong number of CG companions added to the main DR16 query")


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
