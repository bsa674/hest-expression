import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

from hest_expression.data.loader import IDC_PATIENTS, load_slide
from hest_expression.data.splits import patient_folds

IDC = Path(__file__).parents[1] / "data/raw/hest-bench/IDC"


def write_slide(root, *, barcodes=("c", "a"), shift=0, counts=None):
    """Three spots a, b, c; patches for two of them, in a different order."""
    (root / "patches").mkdir()
    (root / "adata").mkdir()
    (root / "var_50genes.json").write_text(json.dumps({"genes": ["G2", "G0"]}))
    row, col = np.array([10.5, 20.5, 30.5]), np.array([100.5, 200.5, 300.5])
    obs = pd.DataFrame(
        {"pxl_row_in_fullres": row, "pxl_col_in_fullres": col}, index=list("abc")
    )
    if counts is None:
        counts = np.arange(9, dtype=np.uint16).reshape(3, 3)
    var = pd.DataFrame(index=["G0", "G1", "G2"])
    ad.AnnData(counts, obs=obs, var=var).write_h5ad(root / "adata/TENX99.h5ad")
    with h5py.File(root / "patches/TENX99.h5", "w") as f:
        f["barcode"] = np.array(barcodes, dtype=object).reshape(-1, 1)
        f["coords"] = np.array([[30, 300], [10, 100]]) + shift
        f["img"] = np.zeros((2, 4, 4, 3), dtype=np.uint8)


def test_expression_follows_patch_and_gene_order(tmp_path):
    write_slide(tmp_path)
    slide = load_slide(tmp_path, "TENX99")
    assert slide.genes == ["G2", "G0"]
    np.testing.assert_allclose(slide.expression, np.log1p([[8, 6], [2, 0]]))
    np.testing.assert_array_equal(slide.total_counts, [21, 3])  # G1 counts too


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"barcodes": ("a", "c")}, ValueError, "positions disagree"),
        ({"shift": 5}, ValueError, "positions disagree"),
        ({"barcodes": ("a", "a")}, ValueError, "duplicate"),
        ({"barcodes": ("c", "missing")}, KeyError, "missing"),
        ({"barcodes": ("c",)}, ValueError, "differ in length"),
        ({"counts": np.full((3, 3), 0.5)}, ValueError, "raw counts"),
    ],
)
def test_bad_input_is_rejected(tmp_path, kwargs, error, match):
    write_slide(tmp_path, **kwargs)
    with pytest.raises(error, match=match):
        load_slide(tmp_path, "TENX99")


@pytest.mark.skipif(not IDC.exists(), reason="HEST-bench IDC not downloaded")
def test_real_slides_give_one_patient_per_fold():
    slides = [load_slide(IDC, s) for s in IDC_PATIENTS]
    n_spots = {s.slide_id: len(s.expression) for s in slides}
    assert n_spots == {
        "TENX99": 20761,
        "TENX95": 7760,
        "NCBI785": 4010,
        "NCBI783": 3005,
    }
    assert all(s.expression.shape[1] == 50 for s in slides)

    ids = np.repeat([s.slide_id for s in slides], list(n_spots.values()))
    patients = np.repeat([s.patient_id for s in slides], list(n_spots.values()))
    folds = patient_folds(ids, patients, 4)
    assert sorted(set(patients[test]).pop() for _, test in folds) == sorted(
        IDC_PATIENTS.values()
    )
    assert all(len(set(patients[test])) == 1 for _, test in folds)
