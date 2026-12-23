"""Does tissue context, or a second modality, add to H&E?

Ridge on blocks of features (H&E embedding, measured RNA of non-target genes, and
the mean of either over neighbouring spots), leaving one patient out.
"""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from hest_expression.data.loader import IDC_PATIENTS, load_slide
from hest_expression.evaluate import load_embeddings
from hest_expression.manifest import REPO, write_manifest
from hest_expression.models.ridge import ALPHAS

# Everything below was fixed before any result was seen.
# Ridge penalises all standardised features alike, so a few genes would drown among
# 1,536 embedding values. Added blocks are scaled by a weight chosen like alpha.
WEIGHTS = (0.3, 1.0, 3.0, 10.0)
COMPARISONS = {
    "H&E": ["image"],
    "H&E + neighbours": ["image", "image_near"],
    "H&E + random spots": ["image", "image_random"],
    "RNA": ["rna"],
    "RNA + neighbours": ["rna", "rna_near"],
    "H&E + RNA": ["image", "rna"],
    "H&E + RNA + neighbours": ["image", "image_near", "rna", "rna_near"],
}
PANEL_SIZES = (5, 10, 20, 50)
PANEL_SEEDS = (0, 1, 2)


@dataclass
class Moments:
    """Sums over one or more patients: all that ridge and Pearson need."""

    n: int
    total: np.ndarray
    outer: np.ndarray

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(
            self.n + other.n, self.total + other.total, self.outer + other.outer
        )

    def take(self, columns: np.ndarray) -> "Moments":
        return Moments(
            self.n, self.total[columns], self.outer[np.ix_(columns, columns)]
        )

    def scatter(self) -> np.ndarray:
        """Sums of products about the mean."""
        return self.outer - np.outer(self.total, self.total) / self.n


def moments(columns: np.ndarray, centre: np.ndarray, chunk: int = 4000) -> Moments:
    """Moments of one patient. `centre` is any constant; it only aids precision."""
    outer = np.zeros((columns.shape[1],) * 2)
    total = np.zeros(columns.shape[1])
    for start in range(0, len(columns), chunk):
        part = columns[start : start + chunk] - centre
        outer += part.T @ part
        total += part.sum(axis=0)
    return Moments(len(columns), total, outer)


def neighbour_means(
    features: np.ndarray, coords: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Mean over the up to eight adjacent spots, or over as many random spots.

    A spot with no neighbour keeps its own values.
    """
    nearest = NearestNeighbors().fit(coords)
    step = np.median(nearest.kneighbors(n_neighbors=1)[0])
    adjacent = nearest.radius_neighbors(radius=1.5 * step, return_distance=False)
    means = features.copy()
    for i, spots in enumerate(adjacent):
        if len(spots):
            if rng is not None:
                spots = rng.integers(0, len(features), len(spots))
            means[i] = features[spots].mean(axis=0)
    return means


def _ridge_path(
    train: Moments, x: np.ndarray, y: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Coefficients at every alpha: alphas x features x targets."""
    scatter = train.scatter()
    xx, xy = scatter[np.ix_(x, x)], scatter[np.ix_(x, y)]
    sd = np.sqrt(np.diag(xx) / train.n)
    factor = scale / np.where(sd > 0, sd, 1)
    values, vectors = np.linalg.eigh(xx * np.outer(factor, factor))
    projected = vectors.T @ (xy * factor[:, None])
    return np.stack(
        [
            factor[:, None] * (vectors @ (projected / (values + alpha)[:, None]))
            for alpha in ALPHAS
        ]
    )


def _score(
    scatter: np.ndarray, x: np.ndarray, y: np.ndarray, z: int, coefs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene Pearson, plain and after removing column z from both sides."""
    xx = scatter[np.ix_(x, x)]
    predicted_sd = np.sqrt(np.einsum("ij,ij->j", coefs, xx @ coefs))
    target_sd = np.sqrt(np.diag(scatter)[y])
    z_sd = np.sqrt(scatter[z, z])
    with np.errstate(invalid="ignore", divide="ignore"):
        yp = np.einsum("ij,ij->j", coefs, scatter[np.ix_(x, y)])
        yp = yp / (predicted_sd * target_sd)
        zp = scatter[z, x] @ coefs / (predicted_sd * z_sd)
        zy = scatter[z, y] / (target_sd * z_sd)
        partial = (yp - zp * zy) / np.sqrt((1 - zp**2) * (1 - zy**2))
    return yp, partial


def leave_one_patient_out(
    by_patient: Mapping[str, Moments],
    blocks: Sequence[np.ndarray],
    added: Sequence[bool],
    y: np.ndarray,
    z: int,
) -> pd.DataFrame:
    """Per-gene scores. Alpha and block weight are chosen without the test patient.

    `added` marks the blocks that the weight applies to.
    """
    x = np.concatenate(blocks)
    is_added = np.repeat(added, [len(b) for b in blocks])
    weights = WEIGHTS if any(added) else (1.0,)
    # Keep only the columns in use: features first, then targets, then z.
    keep = np.concatenate([x, y, [z]])
    by_patient = {p: m.take(keep) for p, m in by_patient.items()}
    scatters = {p: m.scatter() for p, m in by_patient.items()}
    x, y, z = np.arange(len(x)), len(x) + np.arange(len(y)), len(keep) - 1

    def fit(patients: Sequence[str], weight: float) -> np.ndarray:
        train = reduce(Moments.__add__, (by_patient[p] for p in patients))
        return _ridge_path(train, x, y, np.where(is_added, weight, 1.0))

    # Leaving out a test patient and then a validation patient fits the same model
    # as leaving them out in the other order, so each pair is fitted once.
    # inner[test, validation][weight, alpha] is the mean Pearson over genes.
    inner = {}
    for pair in combinations(by_patient, 2):
        rest = [p for p in by_patient if p not in pair]
        paths = [fit(rest, weight) for weight in weights]
        for test, validation in (pair, pair[::-1]):
            inner[test, validation] = [
                [
                    np.nanmean(_score(scatters[validation], x, y, z, coefs)[0])
                    for coefs in path
                ]
                for path in paths
            ]

    rows = []
    for test in by_patient:
        train = [p for p in by_patient if p != test]
        mean = np.mean([inner[test, v] for v in train], axis=0)
        w, a = np.unravel_index(np.nanargmax(mean), mean.shape)
        coefs = fit(train, weights[w])[a]
        pearson, partial = _score(scatters[test], x, y, z, coefs)
        rows.append(
            pd.DataFrame(
                {
                    "patient": test,
                    "target": np.arange(len(y)),
                    "pearson": pearson,
                    "partial": partial,
                    "alpha": ALPHAS[a],
                    "weight": weights[w],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def shared_genes(root: Path, targets: Sequence[str]) -> list[str]:
    """Genes measured on every slide, without the targets and control probes."""
    names = [
        set(ad.read_h5ad(root / "adata" / f"{s}.h5ad", backed="r").var_names)
        for s in IDC_PATIENTS
    ]
    controls = ("BLANK", "NegControl", "antisense", "Unassigned", "Deprecated")
    shared = set.intersection(*names) - set(targets)
    return sorted(g for g in shared if not g.startswith(controls))


def main() -> None:
    data = REPO / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data / "raw/hest-bench/IDC")
    parser.add_argument(
        "--embeddings", type=Path, default=data / "processed/h-optimus-0"
    )
    parser.add_argument("--out", type=Path, help="default: processed/modalities-NAME")
    args = parser.parse_args()
    out = args.out or data / "processed" / f"modalities-{args.embeddings.name}"

    rng = np.random.default_rng(0)
    raw: dict[str, np.ndarray] = {}
    genes: list[str] = []
    for slide_id in IDC_PATIENTS:
        slide = load_slide(args.root, slide_id)
        genes = genes or shared_genes(args.root, slide.genes)
        image = load_embeddings(args.embeddings / f"{slide_id}.npz", slide)
        adata = ad.read_h5ad(args.root / "adata" / f"{slide_id}.h5ad")
        counts = adata[slide.barcodes, genes].to_df().to_numpy()
        rna = np.log1p(counts.astype(np.float32))
        targets = np.expm1(slide.expression.astype(np.float64)).sum(axis=1)
        density = np.log1p(np.clip(slide.total_counts - targets, 0, None))
        blocks = {
            "image": image.astype(np.float32),
            "image_near": neighbour_means(image, slide.coords),
            "image_random": neighbour_means(image, slide.coords, rng),
            "rna": rna,
            "rna_near": neighbour_means(rna, slide.coords),
            "target": slide.expression,
            "density": density[:, None].astype(np.float32),
        }
        if slide.patient_id in raw:
            raise ValueError("expected one slide per patient")
        raw[slide.patient_id] = np.hstack(list(blocks.values()))
    ends = np.cumsum([b.shape[1] for b in blocks.values()])
    index = dict(zip(blocks, np.split(np.arange(ends[-1]), ends[:-1]), strict=True))
    centre = next(iter(raw.values())).mean(axis=0, dtype=np.float64)
    by_patient = {p: moments(raw.pop(p), centre) for p in list(raw)}
    y, z = index["target"], int(index["density"][0])

    results = []

    def run(name: str, chosen: Sequence[np.ndarray], added: Sequence[bool], **extra):
        scores = leave_one_patient_out(by_patient, chosen, added, y, z)
        results.append(scores.assign(features=name, **extra))
        per_patient = scores.groupby("patient", sort=False)[["pearson", "partial"]]
        print(name, extra, per_patient.mean().round(3).to_dict("list"), flush=True)

    for name, parts in COMPARISONS.items():
        # The first block keeps weight 1. RNA beside H&E, and context, are weighted;
        # with all four, only the RNA blocks are, to keep one weight to choose.
        four = len(parts) == 4
        added = [("rna" in p) if four else i > 0 for i, p in enumerate(parts)]
        run(name, [index[p] for p in parts], added, panel=0, seed=0)
    for seed in PANEL_SEEDS:
        order = np.random.default_rng(seed).permutation(index["rna"])
        for size in PANEL_SIZES:
            panel = order[:size]
            run("RNA", [panel], [False], panel=size, seed=seed)
            run(
                "H&E + RNA",
                [index["image"], panel],
                [False, True],
                panel=size,
                seed=seed,
            )

    table = pd.concat(results, ignore_index=True)
    table["gene"] = np.array(slide.genes)[table.pop("target")]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_gene.csv", index=False, na_rep="NaN")
    config = {
        "embeddings": str(args.embeddings),
        "root": str(args.root),
        "alphas": ALPHAS.tolist(),
        "weights": WEIGHTS,
        "comparisons": COMPARISONS,
        "panel_sizes": PANEL_SIZES,
        "panel_seeds": PANEL_SEEDS,
        "rna_genes": genes,
    }
    write_manifest(out, f"modalities-{args.embeddings.name}-idc", config, seed=0)


if __name__ == "__main__":
    main()
