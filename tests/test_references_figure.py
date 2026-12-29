"""Fig. 1 shows how the excess of massive quenched early types depends on the ordinary satellites, in both samples."""

import json

import pytest

from src.cores import figures as F

LABELS = ["Equal weight per satellite", "Equal weight per group", "Direct matching",
          "Compact, not isolated", "Isolated, not compact", "Neither"]


def _expected(x):
    """Number of ordinary satellites and contrasts of each row, without a distance, with the radius, then with both."""
    pooled, parent = x["physical"]["pooled"]["high"], x["parent_sample"]
    matched = pooled["direct"]
    satellites = dict(primary=[x["radial_effect"]["primary"]["without"], x["joint"]["high"]["radial"], pooled["joint"]],
                      parent=[parent["all"]["high"][key] for key in ("without", "radial", "distance")])
    direct = dict(primary=(matched["support"]["controls"], matched["joint"]["before"], matched["joint"]["after"]),
                  parent=(parent["direct"]["controls"], parent["direct"]["radial_same"], parent["direct"]))
    out = {}
    for name, weights in (("primary", x["physical"]["weights"]), ("parent", parent["weights"])):
        one, (controls, *matching) = x["one_criterion"][name], direct[name]
        total = one["all"]["high"]["n"]
        out[name] = [(total, satellites[name]),
                     (total, [weights["groups"][key]["joint"] for key in ("radial", "distance")]),
                     (controls, matching)]
        out[name] += [(one[key]["high"]["n"], [one[key]["joint"]]) for key in ("compact", "isolated", "neither")]
    return out


@pytest.fixture
def drawn(tmp_path, monkeypatch):
    results = json.loads((F.OUT / "results.json").read_text())
    kept = []
    monkeypatch.setattr(F, "FIGURES", tmp_path)
    monkeypatch.setattr(F.plt, "close", kept.append)
    F.fig_references(results)
    monkeypatch.undo()
    yield kept[0], results["completed"], tmp_path
    F.plt.close(kept[0])


def test_each_row_shows_its_contrasts_and_counts(drawn):
    fig, x, folder = drawn
    for ax, (name, rows), cgs in zip(fig.axes, _expected(x).items(), (160, 257), strict=True):
        assert f"{cgs} CGs" in ax.get_title() and name in ax.get_title().lower()
        contrasts = [value for _, values in rows for value in values]
        assert len(ax.containers) == len(contrasts) == 10
        x0, x1 = ax.get_xlim()
        heights = []
        for artist, value in zip(ax.containers, contrasts):
            centre, _, bars = artist.lines
            low, high = bars[0].get_segments()[0][:, 0]
            assert (centre.get_xdata()[0], low, high) == pytest.approx([value[k] for k in ("estimate", "low", "high")])
            assert x0 < low < high < x1
            heights.append(centre.get_ydata()[0])
        assert heights == sorted(heights, reverse=True)
        # Each count, and in the left panel each label, stands level with the middle of its contrasts.
        written = {t.get_position()[1]: t.get_text() for t in ax.texts if t.get_text().isdigit()}
        labels = {t.get_position()[1]: t.get_text() for t in ax.texts if t.get_text() in LABELS}
        levels = sorted(written, reverse=True)
        assert [written[y] for y in levels] == [str(n) for n, _ in rows]
        if name == "primary":
            assert [labels[y] for y in levels] == LABELS
        else:
            assert not labels
        start = 0
        for level, (_, values) in zip(levels, rows):
            assert sum(heights[start:start + len(values)]) / len(values) == pytest.approx(level)
            start += len(values)
    assert (folder / "fig_cores_references.pdf").read_bytes().startswith(b"%PDF-")


def test_markers_tell_what_each_contrast_holds_fixed(drawn):
    """The legend, the markers of Fig. 1 and those of Fig. 2 agree. Central quartets have the radius fixed only."""
    fig, _, _ = drawn
    order = list(F.parent_figure.MARKERS)
    assert order == ["without", "radial", "distance"]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [F.parent_figure.MARKERS[key][3] for key in order]
    kinds = ["without", "radial", "distance", "radial", "distance", "radial", "distance", "radial", "radial", "radial"]
    for ax in fig.axes:
        assert [artist.lines[0].get_marker() for artist in ax.containers] == [F.parent_figure.MARKERS[key][0] for key in kinds]


def test_headings_separate_the_two_sets_of_ordinary_satellites(drawn):
    ax = drawn[0].axes[0]
    at = {t.get_text(): t.get_position()[1] for t in ax.texts}
    assert at["All ordinary satellites"] > at[LABELS[0]] and at[LABELS[2]] > at["Central quartets of ordinary groups"] > at[LABELS[3]]
