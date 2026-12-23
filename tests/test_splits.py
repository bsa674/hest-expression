import numpy as np
import pytest

from hest_expression.data.splits import patient_folds

# Patient P1 has two slides: the case a slide-only split would leak.
SLIDES = np.repeat(["S1", "S2", "S3", "S4", "S5"], 10)
PATIENTS = np.repeat(["P1", "P1", "P2", "P3", "P4"], 10)


@pytest.mark.parametrize("n_splits", [2, 4])
def test_no_patient_or_slide_in_both_train_and_test(n_splits):
    folds = patient_folds(SLIDES, PATIENTS, n_splits)
    assert len(folds) == n_splits
    for train, test in folds:
        assert len(train) and len(test)
        assert not set(PATIENTS[train]) & set(PATIENTS[test])
        assert not set(SLIDES[train]) & set(SLIDES[test])


def test_every_spot_is_tested_exactly_once():
    folds = patient_folds(SLIDES, PATIENTS, 4)
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested) == list(range(len(SLIDES)))


@pytest.mark.parametrize("missing", [None, float("nan"), "", " "])
def test_missing_patient_id_is_rejected(missing):
    with pytest.raises(ValueError, match="missing patient"):
        patient_folds(["S1", "S2"], ["P1", missing], 2)


def test_slide_with_two_patients_is_rejected():
    with pytest.raises(ValueError, match="more than one patient"):
        patient_folds(["S1", "S1"], ["P1", "P2"], 2)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        patient_folds(["S1", "S2"], ["P1"], 2)
