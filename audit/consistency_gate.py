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
    counts = {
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

    def expect_signed(model, label):
        if model is None:
            return
        for key in ["estimate", "low", "high"]:
            formatted = f"{model[key]:+.1f}"
            if formatted not in tex:
                fail(f"{label} {key} = {formatted} (cores results) not found in paper.tex")
                return
        ok(f"{label} = {model['estimate']:+.1f} traces to output/cores/results.json")

    ladder = res["ladder"]["models"]
    expect_signed(ladder["cg75_broad"], "CG vs broad cores, satellite E")
    expect_signed(ladder["cg75_cores"], "CG vs matched cores, satellite E")
    expect_signed(ladder["cg75_cores_context"], "CG vs matched cores with host context")
    expect_signed(res["ladder"]["bootstrap"]["broad_to_cores"], "broad-to-cores change")
    expect_signed(ladder["cg75_same_hosts_4"], "quartets of the selected hosts")
    expect_signed(ladder["cg75_same_hosts_4_context"], "quartets of the selected hosts, context")
    for key in ["broad_to_same_hosts_4", "same_hosts_4_to_cores"]:
        expect_signed(res["ladder"]["bootstrap"][key], key)
    iso = res["isolation"]["adjusted"]["mass_z"]["contrasts"]
    expect_signed(iso["cg_whole_minus_other"], "whole minus embedded CGs (mass, z)")
    expect_signed(iso["interaction"], "isolation difference of gaps (mass, z)")
    matched = res["isolation"]["paired_adjusted"]["contrasts"]
    expect_signed(matched["interaction"], "isolation difference of gaps on complete pairs")
    for key in ["rg_pairs", "cg_pairs"]:
        pair = res["isolation"][key]
        model = pair["adjusted_mass_z"]
        if (pair["n_whole"], pair["n_partial"]) != (model["n_cg"], model["n_ctrl"]):
            fail(f"{key} uses different satellites for raw and adjusted estimates")
        expect_signed(pair, key + " raw gap")
    mult = res["multiplicity"]
    expect_signed(mult["quartets"]["E"], "CG quartets vs separately matched core quartets")
    expect_signed(mult["richer"]["E"], "richer CGs vs separately matched richer cores")
    for key in ["richer_minus_quartets", "richer_minus_quartets_context"]:
        expect_signed(mult[key], key)
    if mult["n_boot"] != res["ladder"]["n_boot"]:
        fail("multiplicity does not use the common host bootstrap")
    hk = res["hickson"]
    expect_signed(hk["matched_isolated"]["E"], "CG vs isolated matched cores")
    expect_signed(hk["matched_isolated"]["E_context"], "CG vs isolated matched cores, context")
    expect_signed(res["mass_split"]["low"]["Q"], "quenched fraction below 10^10 Msun")
    environment = res["environment"]
    for mass in ("low", "high"):
        for y in ("E", "Q"):
            expect_signed(res["halo"][mass][y], f"halo comparison, {mass} mass, {y}")
            contrasts = environment["paired"][mass][y]["contrasts"]
            for other in ("cg_core", "cg_extended_iso"):
                expect_signed(contrasts[other], f"paired satellites, {mass} mass, {y}, {other}")
    expect_signed(res["halo"]["low"]["matched"]["Q"], "directly matched low-mass satellites")
    stellar = res["stellar_mass"]
    for catalogue in ("main", "extension", "combined"):
        for term in ("low", "high", "change"):
            expect_signed(stellar[catalogue][term]["Q"], f"stellar mass, {catalogue}, {term}")
    field = stellar["field"]["Q"]
    for mass in ("low", "high"):
        row = field[mass]
        expect_signed(dict(estimate=row["field_d"], low=row["field_lo"], high=row["field_hi"]),
                      f"CG minus field, {mass} mass")
    expect_signed(field["change"], "change vs smooth ordinary prediction")
    expect_signed(field["field_change"], "change vs single-member groups")
    expect_signed(stellar["isolation"]["both"]["difference"], "paired local-isolation Q minus E")
    for term, y in [("low", "Q"), ("high", "Q"), ("high", "E"), ("change", "Q")]:
        expect_signed(stellar["isolation"]["isolated_hosts"][term][y], f"isolated ordinary hosts, {term}, {y}")
    for mass, row in stellar["radius"].items():
        expect_signed(row["without"], f"quenching without radial terms, {mass}")
    for half in ("slow", "fast"):
        expect_signed(stellar["velocity"][half], f"quenching, {half} half of the low-mass satellites")
    for name in ("parent", "additional"):
        model = environment["neighbours"][name]["ordinary_halo"]
        for term in ("isolated", "far"):
            expect_signed(model[term], f"ordinary quartets, {name}, {term}")
    for key in ("E", "low_Q"):
        for comparison in ("cg_core", "cg_extended_iso", "cg_extended_other"):
            expect_signed(environment[key]["base"]["contrasts"][comparison], f"{key}, {comparison}")
    expect_signed(environment["low_Q"]["base"]["contrasts"]["interaction"], "local isolation difference of gaps")
    expect_signed(environment["quartets"]["additional"]["isolated"], "local isolation in additional quartets")
    expect_signed(res["bpt"]["strong_high"]["composite"], "massive composite strong emitters")
    for name in ("cg_whole", "cg_embedded", "cores"):
        if hk[name]["n"] < hk[name]["isolated"] or hk[name]["isolated"] < hk[name]["isolated_strict"]:
            fail(f"HMCG isolation counts are inconsistent for {name}")
    cores = hk["cores"]
    if not re.search(rf"Only {cores['isolated']} of the {cores['n']} matched cores pass", tex):
        fail("isolated-core count not quoted in paper.tex")
    else:
        ok(f"{cores['isolated']} of {cores['n']} matched cores pass the HMCG isolation test")
    props = {(r["comparison"], r["key"], r["pop"]): r for r in res["properties"]["rows"]}
    for key in ("ell", "s0"):
        for comp in ("cores", "broad"):
            expect_signed(props[(comp, key, "sat")], f"DS18 {key} vs {comp}")
    for key in ("0", "1"):
        expect_signed(res["sensitivity"]["richness_pairs"][key]["E"], "direct richness matching, tolerance " + key)
    expect_signed(res["sensitivity"]["richness_capped"]["8"]["E"], "cores in hosts with Nelig <= 8")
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
