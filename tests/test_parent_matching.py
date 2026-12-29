"""Host bootstrap and support for direct matches of massive HMCG companions."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores import neighbourhood as N, parent_matching as PM, parent_sample as PS
from src.cores.common import OUT


@pytest.fixture(scope="module")
def sample():
    # CGs 1 and 2 have identical control lists. CG 3 has only one admissible
    # host until D is dropped. CG 4 misses the BGG luminosity cut either way.
    frame = pd.DataFrame(
        [
            (-1, 10.00, 2.5, -22, 1, False),
            (-1, 10.00, 2.5, -22, 0, True),
            (-2, 10.00, 2.5, -22, 0, True),
            (-3, 10.00, 3.2, -22, 1, True),
            (-4, 10.00, 2.5, -23, 1, True),
            (-5, 9.99, 2.5, -22, 0, True),
            (1, 10.00, 2.5, -22, 1, True),
            (2, 10.00, 2.5, -22, 0, True),
            (3, 10.00, 2.5, -22, 1, True),
            (4, 10.00, 2.5, -22, 0, False),
            (5, 10.00, 3.2, -22, 1, True),
            (6, 9.99, 2.5, -22, 1, True),
        ],
        columns=["host", "mass", "ld", "M_BGG", "joint", "noncentral"],
    )
    frame.index = 3 * frame.index + 1
    frame = frame.assign(cg=(frame.host < 0).astype(int), zbg=0.03, log_r=2.0)
    return PM.diagnostics(frame, {-1, -4}, PS.CALIPERS, frame.noncentral)


def test_reused_controls_and_repeated_targets_cancel_in_the_difference(sample):
    a, b = sample["complete"], sample["incomplete"]
    assert (a["of"], a["n"], a["events"], a["hosts"]) == (3, 2, 1, 1)
    assert (b["of"], b["n"], b["events"], b["hosts"]) == (2, 1, 0, 1)
    assert a["low"] < 0 < a["high"]
    assert b["low"] < b["estimate"] < b["high"]
    # Shared control draws cancel exactly, and both companions of CG 1
    # always have the same weight. The gap is fixed in every draw.
    assert sample["incomplete_minus_complete"] == pytest.approx(dict(estimate=-50, low=-50, high=-50))


def test_removing_the_distance_caliper_rebuilds_matches_on_both_target_sets(sample):
    same = sample["radial_same"]
    radial = sample["radial"]
    assert (sample["n"], sample["of"], sample["controls"]) == (3, 5, 4)
    assert (radial["n"], radial["of"], radial["controls"]) == (4, 5, 5)
    assert sample["radial_controls"] == 5
    assert same["n"] == sample["n"] and same["events"] == sample["events"]
    assert sample["estimate"] == pytest.approx(100 * (1 / 3 - 2 / 4))
    assert radial["estimate"] == pytest.approx(100 * (2 / 4 - 3 / 5))
    assert same["estimate"] == pytest.approx(100 * (1 / 3 - 3 / 5))
    assert sample["shift"]["estimate"] == pytest.approx(10)
    assert sample["shift"]["low"] > 0


def test_noncentral_cut_applies_to_both_targets_and_controls(sample):
    x = sample["noncentral"]
    assert (x["n"], x["of"], x["events"], x["controls"]) == (2, 4, 0, 3)
    assert x["estimate"] == pytest.approx(-200 / 3)
    assert x["incomplete_minus_complete"] == pytest.approx(dict(estimate=0, low=0, high=0))


def test_pooled_bootstrap_agrees_with_original_match():
    # Different satellites from one ordinary host can serve different CGs.
    # One unused control host must have no effect on the bootstrap stream.
    a = pd.DataFrame(dict(host=[-1, -1, -2, -3], joint=[0, 1, 1, 1]))
    b = pd.DataFrame(dict(host=[1, 1, 2, 3, 4, 5], joint=[1, 0, 1, 0, 1, 0]))
    weights = np.array([[1, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 0], [0] * 6]) / 3
    kept = weights.sum(axis=1) > 0
    out = PM._matched(a, b, weights, kept, {-1})
    expected = N.paired_ci(a[kept], b, weights[kept], weights[kept], outcome="joint")
    assert (out["controls"], out["control_hosts"]) == (5, 4)
    for field, key in (("estimate", "matched_after"), ("low", "matched_after_lo"), ("high", "matched_after_hi")):
        assert out[field] == pytest.approx(expected[key])


def test_published_direct_matches_partition_the_parent_sample():
    parent = json.loads((OUT / "results.json").read_text())["completed"]["parent_sample"]
    d = parent["direct"]
    assert d["of"] == parent["all"]["high"]["n"]
    for row in (d, d["radial"], d["noncentral"]):
        for key in ("n", "events", "of", "hosts"):
            assert row[key] == row["complete"][key] + row["incomplete"][key]
        assert row["incomplete_minus_complete"]["estimate"] == pytest.approx(
            row["incomplete"]["estimate"] - row["complete"]["estimate"])
    for key in ("n", "events", "of", "hosts"):
        assert d[key] == d["radial_same"][key]
    for group in ("complete", "incomplete"):
        assert d[group]["of"] == parent[group]["high"]["n"]
    assert d["shift"]["estimate"] == pytest.approx(d["estimate"] - d["radial_same"]["estimate"])
    assert (d["radial"]["n"], d["n"], d["noncentral"]["n"]) == (428, 365, 309)
    assert (d["radial"]["controls"], d["radial_controls"], d["controls"]) == (1118, 1075, 899)
    assert (d["complete"]["n"], d["incomplete"]["n"]) == (266, 99)
    # Without the neighbour distance the difference between the two sets of CGs excludes zero. With it, fewer have matches.
    gap = d["incomplete_minus_complete"]
    assert d["radial"]["incomplete_minus_complete"]["high"] < 0 and gap["estimate"] < 0 < gap["high"] < 2
    gap = d["noncentral"]["incomplete_minus_complete"]
    assert gap["low"] < 0 < gap["high"]
    assert all(d[key]["low"] > 0 for key in ("radial", "radial_same", "shift", "noncentral"))
