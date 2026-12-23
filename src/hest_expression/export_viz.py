import argparse
import base64
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.image import imsave
from sklearn.neighbors import NearestNeighbors

from hest_expression.data.loader import load_tissue_image
from hest_expression.manifest import REPO
from hest_expression.plots import choose_map


def _numbers(values: np.ndarray, digits: int = 4) -> list[float | None]:
    # NaN is not valid JSON; an undefined correlation becomes null.
    rounded = np.asarray(values, dtype=float).round(digits).tolist()
    return [None if math.isnan(v) else v for v in rounded]


def slide_payload(
    fold: pd.DataFrame, spots: Mapping[str, np.ndarray], image: np.ndarray, scale: float
) -> dict:
    """One slide for the browser. Expression is one byte per value, gene by gene.

    Decode with low + byte / 255 * (high - low), using that gene's `range`.
    """
    genes = [str(g) for g in spots["genes"]]
    fold = fold.set_index("gene").loc[genes]
    measured, predicted = spots["measured"], spots["predicted"]
    low = np.minimum(measured.min(axis=0), predicted.min(axis=0))
    high = np.maximum(measured.max(axis=0), predicted.max(axis=0))
    span = np.where(high > low, high - low, 1)
    xy = spots["coords"][:, ::-1] * scale  # (row, col) to (x, y) in image pixels
    step = np.median(NearestNeighbors(n_neighbors=1).fit(xy).kneighbors()[0])
    jpeg = io.BytesIO()
    imsave(jpeg, image, format="jpg")

    def encode(values: np.ndarray) -> str:
        scaled = np.round((values - low) / span * 255).astype(np.uint8)
        return base64.b64encode(scaled.T.tobytes()).decode()

    return {
        "patient": str(fold["patient"].iloc[0]),
        "genes": genes,
        "pearson": _numbers(fold["pearson"]),
        "reference": _numbers(fold["reference"]),
        "bias": _numbers((predicted - measured).mean(axis=0, dtype=np.float64)),
        "range": [_numbers(low, 6), _numbers(low + span, 6)],
        "colour": [_numbers(p) for p in np.percentile(measured, [1, 99], axis=0)],
        "x": _numbers(xy[:, 0], 2),
        "y": _numbers(xy[:, 1], 2),
        "step": float(step),
        "measured": encode(measured),
        "predicted": encode(predicted),
        "image": "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the data file for app/.")
    run = REPO / "data/processed/ridge-h-optimus-0"
    parser.add_argument("--run", type=Path, default=run, help="an evaluate output")
    parser.add_argument("--root", type=Path, default=REPO / "data/raw/hest-bench/IDC")
    parser.add_argument("--out", type=Path, default=REPO / "app/data.js")
    args = parser.parse_args()

    results = pd.read_csv(args.run / "per_gene.csv")
    slides = {}
    for slide_id, fold in results.groupby("test_slide", sort=False):
        with np.load(args.run / f"{slide_id}.npz") as spots:
            image, scale = load_tissue_image(args.root, slide_id)
            slides[slide_id] = slide_payload(fold, dict(spots), image, scale)
    slide_id, (_, median_gene, _) = choose_map(results)
    manifest = json.loads((args.run / "manifest.json").read_text())
    payload = {
        "run": args.run.name,
        "commit": manifest["git_commit"][:7],
        "start": [slide_id, median_gene],
        "slides": slides,
    }
    # A script, not JSON: browsers refuse to fetch files on a page opened from disk.
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    args.out.write_text(f"window.HEST={text};\n", encoding="utf-8")
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
