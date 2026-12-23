import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hest_expression.data.loader import IDC_PATIENTS, load_slide
from hest_expression.embed import LOADERS, REVISIONS
from hest_expression.evaluate import load_embeddings
from hest_expression.manifest import REPO, write_manifest
from hest_expression.models.ridge import fit_ridge


def linear_form(model: Pipeline) -> tuple[np.ndarray, np.ndarray]:
    """Weights and intercept that act on raw embeddings, with the scaler folded in."""
    scaler, ridge = model
    weights = ridge.coef_.T / scaler.scale_[:, None]
    return weights, ridge.intercept_ - scaler.mean_ @ weights


def main() -> None:
    data = REPO / "data"
    parser = argparse.ArgumentParser(
        description="Fit ridge on all four patients, for the API."
    )
    parser.add_argument("--root", type=Path, default=data / "raw/hest-bench/IDC")
    parser.add_argument("--embeddings", type=Path, default=data / "processed/phikon")
    parser.add_argument("--run", type=Path, help="default: processed/ridge-EMBEDDINGS")
    parser.add_argument("--out", type=Path, help="default: processed/model-EMBEDDINGS")
    args = parser.parse_args()
    run = args.run or data / "processed" / f"ridge-{args.embeddings.name}"
    out = args.out or data / "processed" / f"model-{args.embeddings.name}"

    # The API must embed new patches with the very weights used here.
    source = json.loads((args.embeddings / "manifest.json").read_text())["config"]
    if REVISIONS.get(source["model"]) != source["revision"]:
        raise ValueError(f"{args.embeddings}: made with a different model revision")
    (embedding,) = [k for k, (name, _) in LOADERS.items() if name == source["model"]]

    slides = [load_slide(args.root, s) for s in IDC_PATIENTS]
    features = [
        load_embeddings(args.embeddings / f"{s.slide_id}.npz", s) for s in slides
    ]
    targets = np.concatenate([s.expression for s in slides])
    patients = np.repeat(
        [s.patient_id for s in slides], [len(s.expression) for s in slides]
    )
    model = fit_ridge(np.concatenate(features), targets, patients)
    weights, intercept = linear_form(model)

    # No patient is left to test this model on. Its expected accuracy is that of
    # the leave-one-patient-out run, so those scores travel with it.
    genes = slides[0].genes
    results = pd.read_csv(run / "per_gene.csv")
    pearson = results.pivot(index="gene", columns="patient", values="pearson")
    held_out = pearson.loc[genes].mean(axis=1, skipna=False)

    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "model.npz",
        embedding=embedding,
        genes=genes,
        weights=weights,
        intercept=intercept,
        held_out_pearson=held_out,
    )
    config = {
        "embeddings": str(args.embeddings),
        "run": str(run),
        "slides": list(IDC_PATIENTS),
        "alpha": model[-1].alpha,
    }
    write_manifest(out, f"model-{embedding}-idc", config, seed=0)
    print(f"{out / 'model.npz'}: {len(genes)} genes, alpha {model[-1].alpha:g}")


if __name__ == "__main__":
    main()
