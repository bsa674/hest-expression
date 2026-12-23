import numpy as np
import pandas as pd
from matplotlib.collections import EllipseCollection
from matplotlib.figure import Figure

from hest_expression.plots import choose_map, plot_tissue_map


def test_choice_follows_the_rule_not_the_best_patient():
    scores = {"S0": [0.9, 0.8, 0.7], "S1": [0.2, 0.6, 0.4], "S2": [0.1, 0.0, -0.1]}
    results = pd.concat(
        pd.DataFrame({"test_slide": s, "gene": ["A", "B", "C"], "pearson": r})
        for s, r in scores.items()
    )
    assert choose_map(results) == ("S1", ["B", "C", "A"])


def test_map_draws_each_gene_at_its_spots_on_a_shared_scale(tmp_path, monkeypatch):
    row, col = np.mgrid[0:6, 0:4]
    coords = np.column_stack([row.ravel(), col.ravel()]) * 100
    rng = np.random.default_rng(0)
    measured, predicted = rng.random((2, 24, 3))
    spots = {
        "coords": coords,
        "genes": np.array(["A", "B", "C"]),
        "measured": measured,
        "predicted": predicted,
    }
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *_, **__: figures.append(fig))
    image = np.zeros((60, 40, 3), dtype=np.uint8)
    plot_tissue_map("S0", ["C", "A"], spots, image, 0.1, tmp_path / "x.png")

    axes = np.array(figures[0].axes[:6]).reshape(2, 3)
    for column, gene in ((1, 2), (2, 0)):
        drawn = []
        for ax, values in zip(axes[:, column], (measured, predicted), strict=True):
            (dots,) = [c for c in ax.collections if isinstance(c, EllipseCollection)]
            np.testing.assert_array_equal(dots.get_array(), values[:, gene])
            np.testing.assert_allclose(dots.get_offsets(), coords[:, ::-1] * 0.1)
            drawn.append(dots.get_clim())
        assert drawn[0] == drawn[1]
