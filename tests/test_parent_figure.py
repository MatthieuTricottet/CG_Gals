"""The two partitions of the parent catalogue share one row of pooled results."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores import halo, parent_figure, stellar_mass
from src.cores.common import OUT


@pytest.fixture(scope="module")
def parent():
    return json.loads((OUT / "results.json").read_text())["completed"]["parent_sample"]


def test_parent_contrasts_and_counts_share_rows(parent):
    fig = parent_figure._figure(parent)
    samples = [parent[key] for key in ("selected", "left_out", "all", "complete", "incomplete")]
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
    for ax, side in zip(fig.axes, ("low", "high"), strict=True):
        x0, x1 = ax.get_xlim()
        rows = [sample[side] for sample in samples]
        for artist, term, marker in zip(ax.containers, ("without", "radial", "distance"), ("^", "s", "o"), strict=True):
            centres, _, bars = artist.lines
            assert centres.get_marker() == marker
            np.testing.assert_allclose(centres.get_xdata(), [row[term]["estimate"] for row in rows])
            intervals = np.array(bars[0].get_segments())[:, :, 0]
            np.testing.assert_allclose(intervals, [[row[term]["low"], row[term]["high"]] for row in rows])
            assert x0 < intervals.min() < intervals.max() < x1
        upper, middle, lower = [artist.lines[0].get_ydata() for artist in ax.containers]
        assert np.all(upper > middle) and np.all(middle > lower) and np.all(np.diff(lower) < 0)
        np.testing.assert_allclose((upper + lower) / 2, middle)
        for y, row, sample in zip(middle, rows, samples, strict=True):
            labels = {text.get_text() for text in ax.texts if text.get_position()[1] == pytest.approx(y)}
            assert f"{row['events']}/{row['n']}" in labels
            if side == "low":
                assert str(sample["cgs"]) in labels


def test_contrasts_before_distances_keep_classified_targets_and_controls(parent):
    raw = pd.read_csv(OUT / "completed_parent.csv", float_precision="round_trip")
    t = raw[raw.classified]
    for key, keep in (("all", t.cg.eq(1)), ("selected", t.selected), ("left_out", ~t.selected),
                      ("complete", t.complete), ("incomplete", ~t.complete)):
        for side, outcome in (("low", "Q"), ("high", "joint")):
            v = t[(t.cg.eq(0) | keep) & t.mass.ge(10).eq(side == "high")]
            row = parent[key][side]
            assert row["n"] == v.cg.sum()
            score = stellar_mass._diff(v, outcome, halo.MASS_Z + ["extra"])
            assert row["without"] == pytest.approx(halo._interval(score), abs=1e-7)


def test_parent_pdf(parent, tmp_path):
    path = tmp_path / "parent.pdf"
    parent_figure.render(parent, path)
    assert path.read_bytes().startswith(b"%PDF-")
