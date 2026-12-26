"""Fig. 1 shows the primary sample, then the same matchable satellites under three references."""

import json

import numpy as np
import pytest

from src.cores import figures as F


@pytest.fixture
def drawn(tmp_path, monkeypatch):
    results = json.loads((F.OUT / "results.json").read_text())
    kept = []
    monkeypatch.setattr(F, "FIGURES", tmp_path)
    monkeypatch.setattr(F.plt, "close", kept.append)
    F.fig_references(results)
    monkeypatch.undo()
    yield kept[0], results["completed"]["physical"]["pooled"], tmp_path
    F.plt.close(kept[0])


def test_four_rows_with_one_heading_for_the_shared_satellites(drawn):
    fig, pooled, folder = drawn
    names = ["Primary sample", "All controls", "Matched controls", "Direct matching"]
    for ax, side in zip(fig.axes, ("low", "high"), strict=True):
        row, direct = pooled[side], pooled[side]["direct"]
        counts = [row["n"], direct["n"], direct["n"], direct["n"]]
        labels = [f"{name}  ({n})" if side == "low" else f"({n})" for name, n in zip(names, counts)]
        assert [t.get_text() for t in ax.get_yticklabels()] == labels
        expected = [[row[y], direct["support"]["matched"][y]["distance"], direct["support"]["restricted"][y]["distance"],
                     direct[y]["after"]] for y in ("Q", "E", "joint")]
        levels = ax.get_yticks()
        assert len(ax.containers) == 12 and np.all(np.diff(levels) < 0)
        x0, x1 = ax.get_xlim()
        for i, artist in enumerate(ax.containers):
            centre, _, bars = artist.lines
            value = expected[i % 3][i // 3]
            assert centre.get_xdata()[0] == pytest.approx(value["estimate"])
            assert abs(centre.get_ydata()[0] - levels[i // 3]) < .25
            low, high = bars[0].get_segments()[0][:, 0]
            assert (low, high) == pytest.approx((value["low"], value["high"])) and x0 < low < high < x1
        # The heading sits between the primary sample and the three rows that share satellites.
        headings = [t for t in ax.texts if t.get_text() == "Matchable satellites"]
        assert len(headings) == (side == "low")
        for heading in headings:
            assert levels[1] < heading.xy[1] < levels[0]
    assert (folder / "fig_cores_references.pdf").read_bytes().startswith(b"%PDF-")
