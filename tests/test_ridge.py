from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hest_expression.data.loader import Slide
from hest_expression.evaluate import (
    depth_reference,
    load_embeddings,
    run_folds,
    summarise,
)
from hest_expression.metrics import per_gene_pearson
from hest_expression.models.ridge import ALPHAS, choose_alpha, fit_ridge
from hest_expression.plots import plot_per_gene_pearson

N_FEATURES = 12


def make_data():
    """Four patients: G0 and G1 are linear in the features, G2 is noise."""
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(N_FEATURES, 2)) * 0.2
    slides, embeddings = [], []
    for i, n in enumerate([120, 90, 70, 60]):
        x = rng.normal(size=(n, N_FEATURES)).astype(np.float32)
        log_counts = np.column_stack([4 + x @ weights, rng.normal(4, 0.5, n)])
        counts = np.round(np.expm1(np.clip(log_counts, 0, None)))
        slides.append(
            Slide(
                slide_id=f"S{i}",
                patient_id=f"P{i}",
                patches_path=Path("unused"),
                barcodes=np.array([f"b{j}" for j in range(n)], dtype=object),
                coords=np.zeros((n, 2)),
                genes=["G0", "G1", "G2"],
                expression=np.log1p(counts).astype(np.float32),
                total_counts=counts.sum(axis=1) + rng.integers(0, 50, n),
            )
        )
        embeddings.append(x)
    return slides, embeddings


def test_pearson_known_answers():
    a = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]])
    b = np.array([[2, 4, 1], [4, 3, 3], [6, 2, 2], [8, 1, 4]])
    np.testing.assert_allclose(per_gene_pearson(a, b), [1, -1, 0.8])


@pytest.mark.parametrize("value", [0.0, 0.1])  # the mean of many 0.1s is inexact
def test_pearson_is_nan_for_a_constant_gene(value):
    varying = np.random.default_rng(0).normal(size=(1001, 2))
    constant = varying.copy()
    constant[:, 0] = value
    for pair in ((constant, varying), (varying, constant)):
        result = per_gene_pearson(*pair)
        assert np.isnan(result[0])
        assert result[1] == pytest.approx(1)


def test_planted_signal_is_recovered_and_noise_is_not():
    results, _ = run_folds(*make_data())
    assert len(results) == 4 * 3
    signal = results["gene"].isin(["G0", "G1"])
    assert (results["pearson"][signal] > 0.95).all()
    assert (results["pearson"][~signal].abs() < 0.4).all()


def fitted(model):
    scaler, ridge = model
    return [ridge.alpha, ridge.coef_, ridge.intercept_, scaler.mean_, scaler.scale_]


@pytest.mark.parametrize("changed", ["expression", "features"])
def test_test_patient_cannot_influence_its_own_model(changed):
    slides, embeddings = make_data()
    _, before = run_folds(slides, embeddings)
    rng = np.random.default_rng(1)
    if changed == "expression":
        counts = rng.integers(0, 500, slides[0].expression.shape)
        slides[0] = replace(
            slides[0],
            expression=np.log1p(counts).astype(np.float32),
            total_counts=counts.sum(axis=1),
        )
    else:
        embeddings[0] = rng.normal(50, 9, embeddings[0].shape).astype(np.float32)
    _, after = run_folds(slides, embeddings)

    for old, new in zip(fitted(before["S0"]), fitted(after["S0"]), strict=True):
        np.testing.assert_allclose(new, old, rtol=1e-9)
    # The same change must reach a model that trains on S0, or this proves nothing.
    assert not np.allclose(before["S1"][-1].coef_, after["S1"][-1].coef_)


def test_alpha_responds_to_noise():
    rng = np.random.default_rng(0)
    patients = np.repeat(["A", "B", "C"], 40)
    x = rng.normal(size=(120, 30))
    clean = fit_ridge(x, x[:, :2], patients)[-1].alpha
    noisy = fit_ridge(x, x[:, :2] + rng.normal(0, 5, (120, 2)), patients)[-1].alpha
    assert ALPHAS[0] <= clean < noisy


def test_alpha_matches_refitting_scikit_learn_at_every_alpha():
    rng = np.random.default_rng(3)
    patients = np.repeat(["A", "B", "C"], [50, 40, 30])
    x = rng.normal(2, 3, size=(120, 20))
    y = x[:, :4] + rng.normal(5, 12, (120, 4))
    scores = np.zeros(len(ALPHAS))
    for patient in "ABC":
        train = patients != patient
        for i, alpha in enumerate(ALPHAS):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            predicted = model.fit(x[train], y[train]).predict(x[~train])
            scores[i] += per_gene_pearson(y[~train], predicted).mean()
    best = ALPHAS[scores.argmax()]
    assert ALPHAS[0] < best < ALPHAS[-1]
    assert choose_alpha(x, y, patients) == best


def test_choosing_alpha_scales_with_training_patients_only(monkeypatch):
    rng = np.random.default_rng(0)
    patients = np.repeat(["A", "B", "C"], [50, 40, 30])
    x = rng.normal(size=(120, 5))
    fitted_on = []
    fit = StandardScaler.fit

    def record(self, data, *args, **kwargs):
        fitted_on.append(np.array(data))
        return fit(self, data, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", record)
    choose_alpha(x, x[:, :2], patients)

    assert sorted(len(data) for data in fitted_on) == [70, 80, 90]
    for data in fitted_on:
        # Whole patients only: the one left out contributes no rows.
        seen = {p for p in "ABC" if (x[patients == p][0] == data).all(axis=1).any()}
        assert len(seen) == 2
        assert len(data) == np.isin(patients, list(seen)).sum()


def test_constant_gene_is_reported_not_dropped(tmp_path):
    slides, embeddings = make_data()
    expression = slides[0].expression.copy()
    expression[:, 2] = 0
    slides[0] = replace(slides[0], expression=expression)
    results, _ = run_folds(slides, embeddings)

    row = results[(results["test_slide"] == "S0") & (results["gene"] == "G2")]
    assert len(row) == 1
    assert row[["pearson", "reference"]].isna().all(axis=None)
    summary = summarise(results, "pearson")
    assert summary["nan"].to_dict() == {"S0": 1, "S1": 0, "S2": 0, "S3": 0, "all": 1}
    assert summary["genes"]["all"] == 12

    plot_per_gene_pearson(results, tmp_path / "figures/x.png")
    assert (tmp_path / "figures/x.png").stat().st_size > 0


def test_plot_shows_every_gene_for_every_patient(tmp_path, monkeypatch):
    results, _ = run_folds(*make_data())
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *_, **__: figures.append(fig))
    plot_per_gene_pearson(results, tmp_path / "x.png")

    axes = figures[0].axes
    assert len(axes) == 4
    labels = [label.get_text() for label in axes[0].get_yticklabels()]
    assert sorted(labels) == ["G0", "G1", "G2"]
    for ax in axes:
        assert [len(dots.get_offsets()) for dots in ax.collections[1:]] == [3, 3]


def test_reference_excludes_the_gene_itself():
    slide = make_data()[0][0]
    counts = np.round(np.expm1(slide.expression[:, 0]))
    # With no counts beyond the gene's own, nothing is left to correlate with.
    alone = replace(slide, expression=slide.expression[:, :1], total_counts=counts)
    assert np.isnan(depth_reference(alone)[0])

    others = np.log1p(slide.total_counts - counts)
    expected = np.corrcoef(slide.expression[:, 0], others)[0, 1]
    assert depth_reference(slide)[0] == pytest.approx(expected)


def test_embeddings_must_match_slide_barcodes(tmp_path):
    slides, embeddings = make_data()
    barcodes = slides[0].barcodes.astype(str)
    path = tmp_path / "S0.npz"
    np.savez(path, embeddings=embeddings[0], barcodes=barcodes)
    np.testing.assert_array_equal(load_embeddings(path, slides[0]), embeddings[0])

    np.savez(path, embeddings=embeddings[0], barcodes=barcodes[::-1])
    with pytest.raises(ValueError, match="barcodes do not match"):
        load_embeddings(path, slides[0])
