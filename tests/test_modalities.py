import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from hest_expression.data.loader import IDC_PATIENTS
from hest_expression.metrics import per_gene_pearson
from hest_expression.modalities import (
    leave_one_patient_out,
    moments,
    neighbour_means,
    shared_genes,
)
from hest_expression.models.ridge import fit_ridge
from hest_expression.plots import plot_modalities

N_X = 6


def make_patients(seed=0):
    """Columns: six features, two targets, one covariate z that drives target 1."""
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=(N_X, 2))
    patients = {}
    for i, n in enumerate([80, 70, 60, 50]):
        x = rng.normal(i, 1 + np.arange(N_X), size=(n, N_X))
        z = rng.normal(size=(n, 1))
        y = x @ beta + rng.normal(size=(n, 2)) * 3 + z * [0, 5]
        patients[f"P{i}"] = np.hstack([x, y, z])
    return patients


def evaluate(patients, added=(False,), split=N_X):
    by_patient = {
        p: moments(v, np.ones(N_X + 3), chunk=17) for p, v in patients.items()
    }
    blocks = [b for b in (np.arange(split), np.arange(split, N_X)) if len(b)]
    return leave_one_patient_out(by_patient, blocks, added, np.array([6, 7]), 8)


def test_matches_the_main_ridge_model():
    patients = make_patients()
    result = evaluate(patients).set_index("patient")
    for test, held_out in patients.items():
        train = np.vstack([v for p, v in patients.items() if p != test])
        ids = np.repeat(
            [p for p in patients if p != test],
            [len(v) for p, v in patients.items() if p != test],
        )
        model = fit_ridge(train[:, :N_X], train[:, 6:8], ids)
        predicted = model.predict(held_out[:, :N_X])
        assert result.loc[test, "alpha"].iloc[0] == model[-1].alpha
        np.testing.assert_allclose(
            result.loc[test, "pearson"], per_gene_pearson(held_out[:, 6:8], predicted)
        )
        # Partial correlation: Pearson between what z leaves unexplained.
        z = np.column_stack([np.ones(len(held_out)), held_out[:, 8]])

        def residual(v, z=z):
            return v - z @ np.linalg.lstsq(z, v, rcond=None)[0]

        np.testing.assert_allclose(
            result.loc[test, "partial"],
            per_gene_pearson(residual(held_out[:, 6:8]), residual(predicted)),
        )


def test_test_patient_cannot_influence_its_own_settings():
    patients = make_patients()
    before = evaluate(patients, (False, True), split=4)
    rng = np.random.default_rng(1)
    patients["P0"] = rng.permuted(patients["P0"], axis=0) * 4
    after = evaluate(patients, (False, True), split=4)
    chosen = ["alpha", "weight"]
    same = [d[d["patient"] == "P0"][chosen] for d in (before, after)]
    pd.testing.assert_frame_equal(*same)


@pytest.mark.parametrize("rng", [None, np.random.default_rng(0)])
def test_neighbours_are_adjacent_spots_without_the_spot_itself(rng):
    row, col = (a.ravel() for a in np.mgrid[0:3, 0:3])
    coords = np.vstack([np.column_stack([row, col]) * 100, [[9000, 9000]]])
    features = np.arange(10.0)[:, None]
    means = neighbour_means(features, coords, rng)
    assert means[9, 0] == 9  # isolated: keeps its own value
    if rng is None:
        assert means[4, 0] == 4  # mean of the eight around it
        assert means[0, 0] == np.mean([1, 3, 4])
    else:
        assert means[0, 0] != np.mean([1, 3, 4])


def test_shared_genes_leave_out_targets_and_controls(tmp_path):
    (tmp_path / "adata").mkdir()
    for i, slide_id in enumerate(IDC_PATIENTS):
        names = ["TARGET", "B", "A", "BLANK_1", "NegControlProbe_1", f"ONLY{i}"]
        slide = ad.AnnData(np.zeros((1, len(names))), var=pd.DataFrame(index=names))
        slide.write_h5ad(tmp_path / "adata" / f"{slide_id}.h5ad")
    assert shared_genes(tmp_path, ["TARGET"]) == ["A", "B"]


def test_plot_shows_every_gene_for_every_input(tmp_path, monkeypatch):
    genes = [f"G{i}" for i in range(6)]
    rows = [
        (features, panel, seed, patient, gene, 0.5)
        for features in ("H&E", "RNA", "H&E + RNA")
        for panel, seed in ((0, 0), (5, 0), (5, 1))
        for patient in ("a", "b")
        for gene in genes
        if features != "H&E" or panel == 0
    ]
    columns = ["features", "panel", "seed", "patient", "gene", "pearson"]
    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *_, **__: saved.append(fig))
    plot_modalities(pd.DataFrame(rows, columns=columns), tmp_path / "x.png")
    dots = saved[0].axes[0].collections
    assert sum(len(d.get_offsets()) == len(genes) for d in dots) == 3
