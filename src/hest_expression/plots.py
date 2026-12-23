import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from hest_expression.manifest import REPO

RIDGE, REFERENCE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def plot_per_gene_pearson(results: pd.DataFrame, path: Path) -> None:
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
        ["Ridge on Phikon embeddings", reference_label],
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
    args = parser.parse_args()
    results = pd.read_csv(args.results)
    if args.against:
        seeds = [pd.read_csv(path) for path in args.against]
        plot_comparison(results, seeds, args.names, args.out)
    else:
        plot_per_gene_pearson(results, args.out)


if __name__ == "__main__":
    main()
