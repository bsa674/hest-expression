import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import EllipseCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.neighbors import NearestNeighbors

from hest_expression.data.loader import load_tissue_image
from hest_expression.manifest import REPO
from hest_expression.metrics import per_gene_pearson

RIDGE, REFERENCE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
EXPRESSION = LinearSegmentedColormap.from_list(
    "expression", ["#e2ecf8", RIDGE, "#08254d"]
)


def plot_per_gene_pearson(
    results: pd.DataFrame, path: Path, label: str = "Ridge on Phikon embeddings"
) -> None:
    """One panel per held-out patient, one labelled row per gene, none left out."""
    genes = results.groupby("gene")["pearson"].median().sort_values().index
    rows = np.arange(len(genes))
    folds = list(results.groupby("test_slide", sort=False))

    size = (3.2 * len(folds) + 1, 0.19 * len(genes) + 2.4)
    fig = Figure(figsize=size, layout="constrained")
    axes = fig.subplots(1, len(folds), sharex=True, sharey=True, squeeze=False)[0]
    for ax, (slide_id, fold) in zip(axes, folds, strict=True):
        fold = fold.set_index("gene").loc[genes]
        pearson, reference = fold["pearson"], fold["reference"]
        ax.hlines(rows, pearson, reference, color=GRID, linewidth=1.5, zorder=1)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(pearson.median(), color=RIDGE, linewidth=1, linestyle="--", zorder=1)
        ridge_dots = ax.scatter(pearson, rows, s=30, color=RIDGE, zorder=3)
        reference_dots = ax.scatter(
            reference, rows, s=60, facecolor="none", edgecolor=REFERENCE, zorder=4
        )
        for row in rows[pearson.isna()]:
            ax.annotate(
                "ridge undefined",
                (0.99, row),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="center",
                fontsize=6.5,
                color=MUTED,
            )
        ax.set_title(
            f"{fold['patient'].iloc[0]} ({slide_id})\n"
            f"ridge median {pearson.median():.2f} (dashed), "
            f"IQR {pearson.quantile(0.25):.2f} to {pearson.quantile(0.75):.2f}\n"
            f"undefined: {pearson.isna().sum()} of {len(genes)} genes",
            fontsize=8.5,
            color=INK,
            loc="left",
        )
        ax.set_xlabel("Pearson r on log1p counts", fontsize=8.5, color=MUTED)
        ax.tick_params(length=0, labelsize=7.5, labelcolor=MUTED)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(rows, genes)
    axes[0].set_ylim(-0.8, len(genes) - 0.2)
    reference_label = (
        "Reference: total counts of the spot's other genes "
        "(uses measured expression; depth diagnostic, not a predictor)"
    )
    fig.legend(
        [ridge_dots, reference_dots],
        [label, reference_label],
        loc="outside upper left",
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def plot_comparison(
    baseline: pd.DataFrame,
    seeds: Sequence[pd.DataFrame],
    names: Sequence[str],
    path: Path,
) -> None:
    """One panel per held-out patient, one dot per gene, bars spanning seeds."""
    old, new = names
    pearson = pd.concat(seeds).groupby(["test_slide", "gene"])["pearson"]
    spread = pearson.agg(["min", "median", "max"])
    folds = list(baseline.groupby("test_slide", sort=False))

    fig = Figure(figsize=(3.2 * len(folds) + 0.6, 4.4), layout="constrained")
    axes = fig.subplots(1, len(folds), sharex=True, sharey=True, squeeze=False)[0]
    for ax, (slide_id, fold) in zip(axes, folds, strict=True):
        x = fold.set_index("gene")["pearson"]
        y = spread.loc[slide_id].loc[x.index]
        ax.axline((0, 0), slope=1, color=MUTED, linewidth=0.8, zorder=1)
        ax.vlines(x, y["min"], y["max"], color=RIDGE, linewidth=1, alpha=0.5, zorder=2)
        ax.scatter(
            x,
            y["median"],
            s=30,
            color=RIDGE,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        defined = x.notna() & y["median"].notna()
        better = (y["median"] > x)[defined].sum()
        ax.set_title(
            f"{fold['patient'].iloc[0]} ({slide_id})\n"
            f"median r: {old} {x.median():.2f}, {new} {y['median'].median():.2f}\n"
            f"{new} higher in {better} of {defined.sum()} genes\n"
            f"not shown, undefined: {(~defined).sum()} of {len(x)}",
            fontsize=8.5,
            color=INK,
            loc="left",
        )
        ax.set_xlabel(f"{old}, Pearson r", fontsize=8.5, color=MUTED)
        ax.set_aspect("equal")
        ax.tick_params(length=0, labelsize=7.5, labelcolor=MUTED)
        ax.spines[:].set_visible(False)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"{new}, Pearson r", fontsize=8.5, color=MUTED)
    runs = f"{new}: median and range of {len(seeds)} seeds. " if len(seeds) > 1 else ""
    fig.suptitle(
        "Each dot is one gene in one held-out patient, on log1p counts. "
        f"{runs}Above the diagonal, {new} is better.",
        fontsize=8.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def plot_modalities(results: pd.DataFrame, path: Path) -> None:
    """Every gene for each model input, and the effect of measuring fewer genes."""
    full = results[results["panel"] == 0]
    by_gene = full.groupby(["features", "gene"], sort=False)["pearson"].mean()
    names = list(full["features"].unique())
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1.35, 1])

    jitter = np.random.default_rng(0).uniform(-0.2, 0.2, full["gene"].nunique())
    for row, name in enumerate(names):
        values = by_gene[name]
        left.scatter(values, row + jitter, s=14, color=RIDGE, alpha=0.45, linewidth=0)
        left.vlines(values.mean(), row - 0.34, row + 0.34, color=INK, linewidth=2)
        left.annotate(
            f"{values.mean():.3f}",
            (1.01, row),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=8.5,
            color=INK,
        )
    left.set_yticks(range(len(names)), names)
    left.invert_yaxis()
    left.set_xlabel("Pearson r on log1p counts", fontsize=8.5, color=MUTED)
    left.set_title(
        "Each dot is one gene, averaged over four held-out patients.\n"
        "Bar and number: mean of all genes.",
        fontsize=8.5,
        color=INK,
        loc="left",
    )

    panels = results[results["panel"] > 0]
    means = panels.groupby(["features", "panel", "seed"])["pearson"].mean()
    spread = means.groupby(["features", "panel"]).agg(["min", "mean", "max"])
    sizes = sorted(panels["panel"].unique())
    x = np.arange(len(sizes))
    for name, color in (("H&E + RNA", RIDGE), ("RNA", REFERENCE)):
        y = spread.loc[name].loc[sizes]
        right.vlines(x, y["min"], y["max"], color=color, linewidth=1.5)
        right.plot(x, y["mean"], color=color, linewidth=2, marker="o", label=name)
    image = by_gene["H&E"].mean()
    right.axhline(image, color=MUTED, linewidth=1, linestyle="--", label="H&E alone")
    right.set_xticks(x, sizes)
    right.set_ylim(0, 0.8)
    right.set_xlabel("Number of other genes measured", fontsize=8.5, color=MUTED)
    right.set_ylabel("Mean Pearson r", fontsize=8.5, color=MUTED)
    right.set_title(
        "Small gene panels, chosen at random.\n"
        f"Mean and range of {panels['seed'].nunique()} draws.",
        fontsize=8.5,
        color=INK,
        loc="left",
    )
    right.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    for ax, axis in ((left, "x"), (right, "y")):
        ax.tick_params(length=0, labelsize=8.5, labelcolor=MUTED)
        ax.spines[:].set_visible(False)
        ax.grid(axis=axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def choose_map(results: pd.DataFrame) -> tuple[str, list[str]]:
    """Slide nearest the overall mean, and its best, median and worst genes.

    A fixed rule, so that the example shown is not picked for looking good.
    """
    means = results.groupby("test_slide")["pearson"].mean()
    slide_id = (means - means.mean()).abs().idxmin()
    fold = results[results["test_slide"] == slide_id].dropna(subset="pearson")
    genes = fold.sort_values("pearson", ascending=False)["gene"].tolist()
    return slide_id, [genes[0], genes[len(genes) // 2], genes[-1]]


def plot_tissue_map(
    slide_id: str,
    genes: Sequence[str],
    spots: Mapping[str, np.ndarray],
    image: np.ndarray,
    scale: float,
    path: Path,
) -> None:
    """H&E beside measured and predicted expression, one colour scale per gene."""
    xy = spots["coords"][:, ::-1] * scale  # (row, col) to (x, y) in image pixels
    columns = [list(spots["genes"]).index(g) for g in genes]
    measured, predicted = (spots[k][:, columns] for k in ("measured", "predicted"))
    pearson = per_gene_pearson(measured, predicted)
    # Spots sit on a regular grid; circles one step wide just touch.
    step = np.median(NearestNeighbors(n_neighbors=1).fit(xy).kneighbors()[0])
    (left, top), (right, bottom) = xy.min(axis=0) - step, xy.max(axis=0) + step

    n = len(genes) + 1
    width = 3.0
    height = width * (bottom - top) / (right - left)
    fig = Figure(figsize=(width * n, 2 * height + 1.35), layout="constrained")
    axes = fig.subplots(2, n)
    for ax in axes.flat:
        ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    axes[0, 0].imshow(image)
    axes[0, 0].set(xlim=(left, right), ylim=(bottom, top))
    axes[0, 0].set_title(f"H&E ({slide_id})", fontsize=9, color=INK, loc="left")
    axes[1, 0].set_visible(False)
    for j, gene in enumerate(genes):
        low, high = np.percentile(measured[:, j], [1, 99])
        for ax, values, kind in (
            (axes[0, j + 1], measured[:, j], "measured"),
            (axes[1, j + 1], predicted[:, j], "predicted"),
        ):
            dots = EllipseCollection(
                step,
                step,
                0,
                units="xy",
                offsets=xy,
                offset_transform=ax.transData,
                array=values,
                cmap=EXPRESSION,
                clim=(low, high),
                linewidth=0,
            )
            ax.add_collection(dots)
            title = f"{gene}, {kind}"
            if kind == "predicted":
                title += f" (r = {pearson[j]:.2f})"
            ax.set_title(title, fontsize=9, color=INK, loc="left")
        bar = fig.colorbar(
            dots,
            ax=axes[1, j + 1],
            location="bottom",
            shrink=0.8,
            aspect=30,
            extend="both",
        )
        bar.set_label("log1p counts", fontsize=8, color=MUTED)
        bar.ax.tick_params(length=0, labelsize=7.5, labelcolor=MUTED)
        bar.outline.set_visible(False)
    fig.suptitle(
        "Predictions for a patient the model never saw. Chosen by rule: the patient "
        "closest to the average score,\nand that patient's best, median and worst "
        "genes. Each gene has one colour scale for measured and predicted.",
        fontsize=9,
        color=INK,
        x=0.01,
        ha="left",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def main() -> None:
    ridge = REPO / "data/processed/ridge-phikon/per_gene.csv"
    figure = REPO / "reports/figures/ridge_phikon_per_gene.png"
    parser = argparse.ArgumentParser(description="Plot per-gene ridge results.")
    parser.add_argument("--results", type=Path, default=ridge)
    parser.add_argument("--out", type=Path, default=figure)
    parser.add_argument(
        "--against",
        type=Path,
        nargs="+",
        help="per_gene.csv, one per seed: compare --results with these instead",
    )
    parser.add_argument(
        "--names",
        nargs=2,
        default=["ridge", "MLP"],
        help="labels for --results and --against",
    )
    parser.add_argument(
        "--label",
        default="Ridge on Phikon embeddings",
        help="legend text of the per-gene figure",
    )
    parser.add_argument(
        "--map", action="store_true", help="tissue map from the run in --results"
    )
    parser.add_argument(
        "--modalities", action="store_true", help="--results is from modalities.py"
    )
    parser.add_argument("--root", type=Path, default=REPO / "data/raw/hest-bench/IDC")
    args = parser.parse_args()
    results = pd.read_csv(args.results)
    if args.map:
        slide_id, genes = choose_map(results)
        with np.load(args.results.parent / f"{slide_id}.npz") as spots:
            image, scale = load_tissue_image(args.root, slide_id)
            plot_tissue_map(slide_id, genes, spots, image, scale, args.out)
    elif args.modalities:
        plot_modalities(results, args.out)
    elif args.against:
        seeds = [pd.read_csv(path) for path in args.against]
        plot_comparison(results, seeds, args.names, args.out)
    else:
        plot_per_gene_pearson(results, args.out, args.label)


if __name__ == "__main__":
    main()
