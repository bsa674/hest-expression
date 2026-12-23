import base64
import json

import numpy as np
import pandas as pd

from hest_expression.export_viz import slide_payload


def test_browser_values_match_the_right_gene_and_spot():
    rng = np.random.default_rng(0)
    measured, predicted = rng.normal(2, 1, (2, 12, 3))
    measured[:, 2] = predicted[:, 2] = 0  # constant, so its correlation is undefined
    row, col = np.mgrid[0:4, 0:3]
    spots = {
        "genes": np.array(["A", "B", "C"]),
        "coords": np.column_stack([row.ravel(), col.ravel()]) * 100,
        "measured": measured,
        "predicted": predicted,
    }
    # Results in another order than the spots file, to catch a join by position.
    fold = pd.DataFrame({"gene": ["C", "B", "A"], "pearson": [np.nan, 0.2, 0.1]})
    fold = fold.assign(patient="p", reference=0.0)
    image = np.zeros((40, 30, 3), dtype=np.uint8)
    slide = slide_payload(fold, spots, image, 0.1)

    json.dumps(slide, allow_nan=False)
    assert slide["pearson"] == [0.1, 0.2, None]
    assert (slide["x"][1], slide["y"][1], slide["step"]) == (10, 0, 10)
    low, high = map(np.array, slide["range"])
    for name, values in (("measured", measured), ("predicted", predicted)):
        data = np.frombuffer(base64.b64decode(slide[name]), np.uint8).reshape(3, 12)
        decoded = low + data.T / 255 * (high - low)
        assert (np.abs(decoded - values) <= (high - low) / 510 + 1e-5).all()
