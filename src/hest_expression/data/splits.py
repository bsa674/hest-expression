from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def patient_folds(
    slides: Sequence[str], patients: Sequence[str], n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (train, test) spot indices per fold, with no patient in both.

    Takes one slide ID and one patient ID per spot. Two slides from one patient
    are not independent, so grouping by slide alone would leak.
    """
    if len(slides) != len(patients):
        raise ValueError("slides and patients must have the same length")
    spots = pd.DataFrame({"slide": list(slides), "patient": list(patients)})

    missing = spots["patient"].isna() | (spots["patient"].astype(str).str.strip() == "")
    if missing.any():
        raise ValueError(f"missing patient ID on slides {set(spots['slide'][missing])}")

    n_patients = spots.groupby("slide")["patient"].nunique()
    if (n_patients > 1).any():
        bad = list(n_patients.index[n_patients > 1])
        raise ValueError(f"slides with more than one patient: {bad}")

    return list(GroupKFold(n_splits).split(spots, groups=spots["patient"]))
