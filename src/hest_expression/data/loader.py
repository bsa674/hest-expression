import json
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np

# From HEST_v1_1_0.csv. Labels like "patient 2" recur across studies, so each is
# prefixed with its source.
IDC_PATIENTS = {
    "TENX99": "10x-patient-1",
    "TENX95": "10x-patient-2",
    "NCBI785": "janesick-patient-4",
    "NCBI783": "janesick-patient-5",
}


@dataclass(frozen=True)
class Slide:
    """One slide. Row i of every array is image i of `img` in `patches_path`."""

    slide_id: str
    patient_id: str
    patches_path: Path
    barcodes: np.ndarray  # unique within a slide only
    coords: np.ndarray  # (row, col) in full-resolution pixels
    genes: list[str]
    expression: np.ndarray  # log1p counts, spots x genes
    total_counts: np.ndarray  # raw counts per spot over the full panel, not just genes


def load_slide(root: Path, slide_id: str) -> Slide:
    """Load one IDC slide, joining expression to image patches by barcode."""
    patient_id = IDC_PATIENTS[slide_id]
    genes = json.loads((root / "var_50genes.json").read_text())["genes"]
    patches_path = root / "patches" / f"{slide_id}.h5"
    with h5py.File(patches_path) as f:
        barcodes = f["barcode"].asstr()[:].ravel()
        coords = f["coords"][:]
        n_images = len(f["img"])
    if not n_images == len(barcodes) == len(coords):
        raise ValueError(f"{slide_id}: images, barcodes and coords differ in length")

    adata = ad.read_h5ad(root / "adata" / f"{slide_id}.h5ad")
    if len(set(barcodes)) != len(barcodes) or not adata.obs_names.is_unique:
        raise ValueError(f"{slide_id}: duplicate barcodes")
    # The files order spots differently; .loc-style indexing raises on a missing key.
    spots = adata[barcodes, genes]

    # Position checks the barcode join independently: patch coords are truncated
    # to whole pixels, so a correct match is always within one.
    position = spots.obs[["pxl_row_in_fullres", "pxl_col_in_fullres"]].to_numpy()
    if not (np.abs(coords - position) <= 1).all():
        raise ValueError(f"{slide_id}: patch and spot positions disagree")

    counts = spots.to_df().to_numpy()
    panel = adata[barcodes].to_df().to_numpy()  # every gene, including those in counts
    if (panel < 0).any() or (panel != np.round(panel)).any():
        raise ValueError(f"{slide_id}: expected raw counts, got transformed values")

    return Slide(
        slide_id=slide_id,
        patient_id=patient_id,
        patches_path=patches_path,
        barcodes=barcodes,
        coords=coords,
        genes=genes,
        expression=np.log1p(counts.astype(np.float32)),
        total_counts=panel.sum(axis=1, dtype=np.float64),
    )


def load_tissue_image(root: Path, slide_id: str) -> tuple[np.ndarray, float]:
    """Small H&E image of a slide, and its pixels per full-resolution pixel."""
    adata = ad.read_h5ad(root / "adata" / f"{slide_id}.h5ad", backed="r")
    spatial = adata.uns["spatial"]["ST"]
    scale = spatial["scalefactors"]["tissue_downscaled_fullres_scalef"]
    return spatial["images"]["downscaled_fullres"], float(scale)
