import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hest_expression.data.loader import IDC_PATIENTS, Slide, load_slide
from hest_expression.data.splits import patient_folds
from hest_expression.manifest import REPO, write_manifest
from hest_expression.metrics import per_gene_pearson
from hest_expression.models.ridge import ALPHAS, fit_ridge


def load_embeddings(path: Path, slide: Slide) -> np.ndarray:
    """Load embeddings, refusing any not row-aligned with the slide."""
    with np.load(path) as f:
        embeddings, barcodes = f["embeddings"], f["barcodes"]
    if len(embeddings) != len(barcodes) or not np.array_equal(
        barcodes, slide.barcodes.astype(str)
    ):
        raise ValueError(f"{path}: barcodes do not match slide {slide.slide_id}")
    return embeddings


def depth_reference(slide: Slide) -> np.ndarray:
    """Per-gene Pearson with log1p of the spot's counts over all other genes.

    A diagnostic for how much of a gene's variation is cell density or depth. It
    reads measured test expression, so it is not a competing predictor.
    """
    counts = np.round(np.expm1(slide.expression.astype(np.float64)))
    others = np.log1p(slide.total_counts[:, None] - counts)
    return per_gene_pearson(slide.expression, others)


def run_folds(
    slides: Sequence[Slide], embeddings: Sequence[np.ndarray]
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Leave one patient out. Return per-gene results and models by test slide."""
    n_spots = [len(s.expression) for s in slides]
    slide_ids = np.repeat([s.slide_id for s in slides], n_spots)
    patients = np.repeat([s.patient_id for s in slides], n_spots)
    features = np.concatenate(embeddings)
    targets = np.concatenate([s.expression for s in slides])
    by_id = {s.slide_id: s for s in slides}

    results, models = [], {}
    for train, test in patient_folds(slide_ids, patients, len(set(patients))):
        # Fails if a patient has two slides, which would need a per-patient metric.
        (slide_id,) = set(slide_ids[test].tolist())
        slide = by_id[slide_id]
        model = fit_ridge(features[train], targets[train], patients[train])
        models[slide_id] = model
        pearson = per_gene_pearson(targets[test], model.predict(features[test]))
        fold = {
            "gene": slide.genes,
            "test_slide": slide_id,
            "patient": slide.patient_id,
            "pearson": pearson,
            "reference": depth_reference(slide),
            "alpha": model[-1].alpha,
        }
        results.append(pd.DataFrame(fold))
    return pd.concat(results, ignore_index=True), models


def summarise(results: pd.DataFrame, column: str) -> pd.DataFrame:
    """Distribution over genes per test slide, and over all gene-slide pairs."""
    groups = {k: g[column] for k, g in results.groupby("test_slide", sort=False)}
    groups["all"] = results[column]
    rows = {
        name: {
            "genes": len(values),
            "nan": values.isna().sum(),
            "min": values.min(),
            "q1": values.quantile(0.25),
            "median": values.median(),
            "q3": values.quantile(0.75),
            "max": values.max(),
        }
        for name, values in groups.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    data = REPO / "data"
    parser = argparse.ArgumentParser(
        description="Leave-one-patient-out ridge on Phikon embeddings."
    )
    parser.add_argument("--root", type=Path, default=data / "raw/hest-bench/IDC")
    parser.add_argument("--embeddings", type=Path, default=data / "processed/phikon")
    parser.add_argument("--out", type=Path, default=data / "processed/ridge-phikon")
    args = parser.parse_args()

    slides = [load_slide(args.root, s) for s in IDC_PATIENTS]
    embeddings = [
        load_embeddings(args.embeddings / f"{s.slide_id}.npz", s) for s in slides
    ]
    results, models = run_folds(slides, embeddings)

    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "per_gene.csv", index=False, na_rep="NaN")
    seed = 0  # nothing here draws random numbers; recorded for the manifest
    config = {
        "alphas": ALPHAS.tolist(),
        "root": str(args.root),
        "embeddings": str(args.embeddings),
        "slides": list(IDC_PATIENTS),
    }
    write_manifest(args.out, "ridge-phikon-idc", config, seed)

    print("Chosen alpha per test slide:")
    for slide_id, model in models.items():
        alpha = model[-1].alpha
        edge = " (edge of grid)" if alpha in (ALPHAS[0], ALPHAS[-1]) else ""
        print(f"  {slide_id}: {alpha:.3g}{edge}")
    print("\nRidge: per-gene Pearson on log1p counts, within each test patient")
    print(summarise(results, "pearson").round(3).to_string())
    print("\nReference: Pearson with total counts of all other genes in the spot.")
    print("Uses measured test expression: a depth diagnostic, not a predictor.")
    print(summarise(results, "reference").round(3).to_string())


if __name__ == "__main__":
    main()
