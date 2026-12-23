import argparse
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hest_expression.data.loader import IDC_PATIENTS, Slide, load_slide
from hest_expression.data.splits import patient_folds
from hest_expression.manifest import REPO, write_manifest
from hest_expression.metrics import per_gene_pearson
from hest_expression.models import mlp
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
    slides: Sequence[Slide],
    embeddings: Sequence[np.ndarray],
    fit: Callable[..., Pipeline] = fit_ridge,
    chosen: Sequence[str] = ("alpha",),
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Leave one patient out. Return per-gene results and models by test slide.

    `chosen` names the attributes of the fitted model to record per fold.
    """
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
        model = fit(features[train], targets[train], patients[train])
        models[slide_id] = model
        pearson = per_gene_pearson(targets[test], model.predict(features[test]))
        fold = {
            "gene": slide.genes,
            "test_slide": slide_id,
            "patient": slide.patient_id,
            "pearson": pearson,
            "reference": depth_reference(slide),
            **{name: getattr(model[-1], name) for name in chosen},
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
        description="Leave-one-patient-out evaluation on frozen embeddings."
    )
    parser.add_argument("--model", choices=["ridge", "mlp"], default="ridge")
    parser.add_argument("--seed", type=int, default=0, help="no effect on ridge")
    parser.add_argument("--root", type=Path, default=data / "raw/hest-bench/IDC")
    parser.add_argument("--embeddings", type=Path, default=data / "processed/phikon")
    parser.add_argument("--out", type=Path, help="default: processed/MODEL-EMBEDDINGS")
    args = parser.parse_args()
    name = f"{args.model}-{args.embeddings.name}"
    out = args.out or data / "processed" / name

    slides = [load_slide(args.root, s) for s in IDC_PATIENTS]
    embeddings = [
        load_embeddings(args.embeddings / f"{s.slide_id}.npz", s) for s in slides
    ]
    if args.model == "ridge":
        fit, chosen = fit_ridge, ["alpha"]
        config = {"alphas": ALPHAS.tolist()}
    else:
        fit = partial(mlp.fit_mlp, seed=args.seed)
        chosen = ["learning_rate_init", "alpha", "n_iter_"]
        config = {
            "hidden": mlp.HIDDEN,
            "batch": mlp.BATCH,
            "max_epochs": mlp.MAX_EPOCHS,
            "learning_rates": mlp.LEARNING_RATES,
            "alphas": mlp.ALPHAS,
        }
    results, models = run_folds(slides, embeddings, fit, chosen)

    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "per_gene.csv", index=False, na_rep="NaN")
    for slide, features in zip(slides, embeddings, strict=True):
        np.savez(
            out / f"{slide.slide_id}.npz",
            barcodes=slide.barcodes.astype(str),
            coords=slide.coords,
            genes=slide.genes,
            measured=slide.expression,
            predicted=models[slide.slide_id].predict(features).astype(np.float32),
        )
    config |= {
        "root": str(args.root),
        "embeddings": str(args.embeddings),
        "slides": list(IDC_PATIENTS),
    }
    write_manifest(out, f"{name}-idc", config, args.seed)

    print("Chosen settings per test slide (check for values at the edge of the grid):")
    print(results.groupby("test_slide", sort=False)[chosen].first().to_string())
    print(f"\n{args.model}: per-gene Pearson on log1p counts, within each test patient")
    print(summarise(results, "pearson").round(3).to_string())
    print("\nReference: Pearson with total counts of all other genes in the spot.")
    print("Uses measured test expression: a depth diagnostic, not a predictor.")
    print(summarise(results, "reference").round(3).to_string())


if __name__ == "__main__":
    main()
