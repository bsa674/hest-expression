"""Write a tiny random dataset laid out like HEST-bench IDC, for CI.

Usage: python tests/make_synthetic.py OUT
"""

import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from hest_expression.data.loader import IDC_PATIENTS

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
genes = [f"G{i}" for i in range(5)]
(root / "patches").mkdir(parents=True)
(root / "adata").mkdir()
(root / "var_50genes.json").write_text(json.dumps({"genes": genes[:4]}))
for slide_id in IDC_PATIENTS:
    row, col = (a.ravel() * 224 + 112 for a in np.mgrid[0:5, 0:4])
    n = len(row)
    barcodes = [f"spot{i}" for i in range(n)]
    adata = ad.AnnData(
        rng.poisson(5, (n, len(genes))).astype(np.uint16),
        obs=pd.DataFrame(
            {"pxl_row_in_fullres": row, "pxl_col_in_fullres": col}, index=barcodes
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.uns["spatial"] = {
        "ST": {
            "images": {"downscaled_fullres": np.full((112, 90, 3), 230, np.uint8)},
            "scalefactors": {"tissue_downscaled_fullres_scalef": 0.1},
        }
    }
    adata.write_h5ad(root / f"adata/{slide_id}.h5ad")
    with h5py.File(root / f"patches/{slide_id}.h5", "w") as f:
        f["barcode"] = np.array(barcodes, dtype=object).reshape(-1, 1)
        f["coords"] = np.column_stack([row, col])
        f["img"] = rng.integers(0, 256, (n, 224, 224, 3), dtype=np.uint8)
