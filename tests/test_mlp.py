import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.preprocessing import StandardScaler

from hest_expression.metrics import per_gene_pearson
from hest_expression.models import mlp
from hest_expression.plots import plot_comparison

PATIENTS = np.repeat(["A", "B", "C"], [250, 200, 150])


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(mlp, "BATCH", 32)
    monkeypatch.setattr(mlp, "LEARNING_RATES", (1e-3,))
    monkeypatch.setattr(mlp, "ALPHAS", (0.1,))


def make_data(n=600):
    x = np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32)
    # Different scales and offsets; the second gene has no linear signal.
    return x, np.column_stack([5 + 3 * x[:, 0], 1 + 0.1 * np.abs(x[:, 1])])


def test_learns_nonlinear_signal_and_predicts_in_target_units():
    x, y = make_data(900)
    model = mlp.fit_mlp(x[:600], y[:600], PATIENTS)
    predicted = model.predict(x[600:])
    assert (per_gene_pearson(y[600:], predicted) > 0.8).all()
    np.testing.assert_allclose(predicted.mean(axis=0), y[600:].mean(axis=0), rtol=0.1)


def test_same_seed_gives_same_model_and_other_seed_does_not():
    x, y = make_data()
    a, b, c = (mlp.fit_mlp(x, y, PATIENTS, seed).predict(x) for seed in (0, 0, 1))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_choosing_settings_fits_on_whole_training_patients_only(monkeypatch):
    x, y = make_data()
    scaled, trained = [], []
    fit, partial_fit = StandardScaler.fit, mlp.MLPRegressor.partial_fit

    def record_scaler(self, data, *args, **kwargs):
        scaled.append(len(data))
        return fit(self, data, *args, **kwargs)

    def record_network(self, data, target):
        trained.append(len(data))
        return partial_fit(self, data, target)

    monkeypatch.setattr(StandardScaler, "fit", record_scaler)
    monkeypatch.setattr(mlp.MLPRegressor, "partial_fit", record_network)
    mlp.choose_settings(x, y, PATIENTS, 0)
    # Every fold leaves out one patient of 250, 200 or 150 spots.
    assert set(scaled) == set(trained) == {350, 400, 450}


def test_comparison_matches_genes_by_name_and_counts_undefined(tmp_path, monkeypatch):
    ridge = pd.DataFrame(
        {
            "gene": ["G0", "G1", "G2"],
            "test_slide": "S0",
            "patient": "P0",
            "pearson": [0.1, 0.5, np.nan],
        }
    )
    # Reversed gene order must not change which dot is which.
    seeds = [ridge.assign(pearson=ridge["pearson"] + d)[::-1] for d in (0.1, 0.2, 0.3)]
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *_, **__: figures.append(fig))
    plot_comparison(ridge, seeds, ["ridge", "MLP"], tmp_path / "x.png")
    ax = figures[0].axes[0]
    dots = np.ma.filled(ax.collections[-1].get_offsets(), np.nan)
    np.testing.assert_allclose(dots[:2], [[0.1, 0.3], [0.5, 0.7]])
    assert "higher in 2 of 2" in ax.get_title(loc="left")
    assert "undefined: 1 of 3" in ax.get_title(loc="left")
