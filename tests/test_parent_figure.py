"""The two partitions of the parent catalogue share one row of pooled results."""

import json

import numpy as np
import pytest

from src.cores import parent_figure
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
        for artist, term in zip(ax.containers, ("radial", "distance"), strict=True):
            centres, _, bars = artist.lines
            np.testing.assert_allclose(centres.get_xdata(), [row[term]["estimate"] for row in rows])
            intervals = np.array(bars[0].get_segments())[:, :, 0]
            np.testing.assert_allclose(intervals, [[row[term]["low"], row[term]["high"]] for row in rows])
            assert x0 < intervals.min() < intervals.max() < x1
        upper, lower = [artist.lines[0].get_ydata() for artist in ax.containers]
        assert np.all(upper > lower) and np.all(np.diff(lower) < 0)
        for y, row, sample in zip((upper + lower) / 2, rows, samples, strict=True):
            labels = {text.get_text() for text in ax.texts if text.get_position()[1] == pytest.approx(y)}
            assert f"{row['events']}/{row['n']}" in labels
            if side == "low":
                assert str(sample["cgs"]) in labels


def test_parent_pdf(parent, tmp_path):
    path = tmp_path / "parent.pdf"
    parent_figure.render(parent, path)
    assert path.read_bytes().startswith(b"%PDF-")
