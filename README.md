# hest-expression

[![CI](https://github.com/bsa674/hest-expression/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/bsa674/hest-expression/actions/workflows/ci.yml)

Predicts spatial gene expression in breast cancer from H&E histology, using frozen pathology foundation models and the invasive ductal carcinoma (IDC) task of HEST-Benchmark.

![H&E image of a held-out breast cancer sample beside measured and predicted expression of three genes. Predictions follow the tissue structure for TACSTD2 and MS4A1, and fail for MUC6.](reports/figures/tissue_map_h_optimus_0.png)

*One held-out patient, chosen by rule as the one closest to the average score, with that patient's best, median and worst genes.*

Ridge regression on H-optimus-0 embeddings reaches a mean per-gene Pearson correlation of 0.61 in patients the model never saw, against 0.54 for Phikon embeddings. Of the 50 genes evaluated, 38 have a correlation above 0.5 when averaged over the four held-out patients, and 18 are above 0.5 in every patient.

## What this does not show

- **That most genes can be predicted from morphology.** The benchmark's 50 genes were chosen for their high variance across all its samples, so they say nothing about the rest of the transcriptome. Even among them, the four-patient average ranges from 0.10 (MUC6) to 0.90 (TACSTD2).
- **That the result generalises.** This is four patients with one cancer type. Performance varies widely between them, with means from 0.50 to 0.71.
- **That expression levels are accurate.** Pearson correlation measures whether the model finds where a gene is high or low, not how much of it there is. In the map above, TACSTD2 is predicted too low across much of the tissue despite a correlation of 0.87.
- **What the image models could do if trained for this task.** Both were used frozen, without fine-tuning.

Part of the signal may also be cell density. A spot's total count over all genes but the one in question, which is measured rather than predicted, has a median correlation of 0.41 with each gene.

## Results

Each patient is held out in turn. Values are Pearson correlations on log1p counts across the spots of the held-out patient, summarised over all 50 genes.

| Held-out sample | Spots | Phikon mean | H-optimus-0 mean | H-optimus-0 median (IQR) | H-optimus-0 range |
|---|---|---|---|---|---|
| TENX99 | 20,761 | 0.43 | 0.50 | 0.47 (0.33 to 0.69) | -0.05 to 0.91 |
| TENX95 | 7,760 | 0.57 | 0.66 | 0.71 (0.59 to 0.81) | -0.07 to 0.92 |
| NCBI785 | 4,010 | 0.51 | 0.57 | 0.65 (0.43 to 0.71) | 0.07 to 0.87 |
| NCBI783 | 3,005 | 0.64 | 0.71 | 0.78 (0.67 to 0.84) | 0.20 to 0.92 |
| **Mean of four** | | **0.54** | **0.61** | | |

![Per-gene Pearson correlation in each of four held-out patients, Phikon against H-optimus-0. Most genes lie above the diagonal, so H-optimus-0 is better.](reports/figures/ridge_phikon_vs_h_optimus_0.png)

The HEST-1k paper reports 0.533 for Phikon and 0.598 for H-optimus-0 on this task, using PCA followed by ridge regression. The unrounded values here are 0.538 and 0.610, without PCA.

A small neural network (one hidden layer) on Phikon embeddings scored 0.553 to 0.558 across three seeds, a small gain over ridge that did not appear in every patient. Its chosen settings were at the limits of the search grid, so it was not fully tuned.

## Does tissue context or RNA help?

The same patient-held-out ridge, with other inputs beside the H-optimus-0 embedding of the spot itself. "Neighbours" adds the mean over the adjacent spots, and "random spots" is its control: the mean over as many spots from anywhere on the slide. "RNA" is the measured expression of 230 other genes in the same spot. The 50 target genes are never inputs.

| Input | Mean Pearson | Range over patients | With total counts removed |
|---|---|---|---|
| H&E | 0.610 | 0.50 to 0.71 | 0.512 |
| H&E + neighbours | 0.617 | 0.50 to 0.72 | 0.522 |
| H&E + random spots | 0.613 | 0.50 to 0.72 | 0.517 |
| RNA | 0.697 | 0.57 to 0.78 | 0.620 |
| RNA + neighbours | 0.705 | 0.58 to 0.79 | 0.631 |
| H&E + RNA | 0.713 | 0.59 to 0.80 | 0.638 |
| H&E + RNA + neighbours | 0.715 | 0.59 to 0.80 | 0.642 |

![Left: per-gene correlation for seven model inputs, with means from 0.610 for H&E to 0.715 for H&E, RNA and neighbours together. Right: with 5 to 50 measured genes, H&E plus RNA scores above H&E alone, which scores about the same as 50 genes without H&E.](reports/figures/modalities_h_optimus_0.png)

- **Averaging the neighbours adds very little.** The gain is 0.007, and random spots already give 0.003. Each image patch is slightly wider than the distance between spots, so it already shows a strip of its neighbours. This tests only a plain average, not models that learn spatial structure.
- **RNA is the stronger input, and H&E adds a little to it.** Adding H&E raises the mean by 0.016, and by 0.005 to 0.022 in each patient.
- **H&E helps most when few genes are measured.** With 5 random genes, RNA alone scores 0.43 and H&E with RNA 0.63. It takes about 50 random genes to match H&E alone.
- **The signal is not only total transcript count.** The last column is the partial correlation given the spot's log1p total count over all genes except the 50 targets, a proxy for cell density. Every score drops by 0.07 to 0.10, and the order stays the same. This removes only a linear effect.

With four patients, differences of about 0.01 are weak evidence. RNA inputs come from the same measurement as the targets, so they share its technical effects, which H&E does not. The comparisons and settings were fixed before any result was seen, and the penalty and the weight of the added inputs were chosen without the test patient. That weight was often chosen at the edge of its range (0.3 to 10), and almost always at 10 for H&E with a small gene panel. Those scores may therefore be slightly low, and a wider range could change the small differences.

```bash
uv run python -m hest_expression.modalities
```

This takes about 40 minutes on a laptop CPU, and needs the H-optimus-0 embeddings from the quickstart.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The data is a 5.6 GB download.

```bash
uv sync
uv run pytest
uv run hf download MahmoodLab/hest-bench --repo-type dataset --include "IDC/*" --local-dir data/raw/hest-bench
uv run python -m hest_expression.embed --model h-optimus-0 --batch-size 16
uv run python -m hest_expression.evaluate --embeddings data/processed/h-optimus-0
```

H-optimus-0 is a 4.5 GB download. Accept its terms on [Hugging Face](https://huggingface.co/bioptimus/H-optimus-0) and run `uv run hf auth login` first. Embedding took about 25 minutes on a 6 GB laptop GPU. For Phikon, use `--model phikon` and `--embeddings data/processed/phikon`.

Results are written to `data/processed/ridge-h-optimus-0/per_gene.csv`. Each run also saves a manifest with its git commit, settings, seed and package versions.

## Explore the results

An interactive page shows the tissue beside measured and predicted expression for any of the 50 genes in any of the four patients. After the quickstart, build its data file and open `app/index.html` in a browser. It needs no server.

```bash
uv run python -m hest_expression.export_viz
```

## Run everything with Nextflow

[main.nf](main.nf) runs embedding, evaluation, figures, the interactive page and the model for the API as one workflow, and `-resume` repeats only what changed. It needs Linux, macOS or WSL2, with [Nextflow](https://www.nextflow.io/docs/latest/install.html) 26.04 or later, and the dataset from the quickstart.

```bash
uv sync
nextflow run . --models phikon,h-optimus-0
```

On Linux and WSL2 the locked environment installs the CPU version of PyTorch, so embedding there is slow, above all for H-optimus-0. It is faster to embed on Windows with an NVIDIA GPU first. To skip embedding, add `--embeddings data/processed` to use the embeddings already saved there. If WSL2 shares the project folder with Windows, first run `export UV_PROJECT_ENVIRONMENT=.venv-wsl` in the WSL2 shell, before `uv sync` and `nextflow run`. Otherwise `uv sync` may replace the Windows environment in `.venv` and its GPU version of PyTorch. Results go to `data/processed/nextflow`. CI runs the whole workflow on a small synthetic dataset; the results above were made with the separate commands.

## Prediction API

The API takes one H&E patch and returns the predicted log1p count of each gene, with that gene's mean correlation in held-out patients. Predictions below zero are returned as zero. It is a research demo, not a diagnostic tool. First embed and evaluate with Phikon, then fit the final model on all four patients:

```bash
uv run python -m hest_expression.export_model
uv run uvicorn hest_expression.api:app
curl --data-binary @patch.png -H "Content-Type: image/png" localhost:8000/predict
```

The patch must be a 224 × 224 pixel RGB image, PNG or JPEG, covering 112 × 112 µm as in HEST. To run it in Docker instead of `uvicorn`:

```bash
docker build -t hest-expression .
docker run -p 8000:8000 -v "$PWD/data/processed/model-phikon:/model:ro" hest-expression
```

The fitted model is not part of the image or this repository, because it is derived from the dataset. Phikon is downloaded when the container starts.

## Method

The data are four Xenium samples from four patients, with expression grouped into spots and each spot paired with a 112 × 112 µm image patch. Each patch is turned into a vector by a frozen image model: Phikon (768 values) or H-optimus-0 (1,536 values, run in half precision). Ridge regression then predicts the log1p counts of all 50 genes. Splits are by patient, so no patient appears in both training and test data. The ridge penalty is chosen by leaving out one training patient at a time, never using the test patient. The metric is the Pearson correlation for each gene within each held-out patient.

<details>
<summary>Repository layout</summary>

```text
src/hest_expression/
├── data/
│   ├── loader.py      # joins image patches to expression by barcode
│   └── splits.py      # patient-disjoint folds
├── models/
│   ├── ridge.py
│   └── mlp.py
├── embed.py           # image patches to embeddings
├── evaluate.py        # leave-one-patient-out evaluation
├── metrics.py         # per-gene Pearson correlation
├── manifest.py        # record of what produced each result
├── modalities.py      # tissue context and RNA beside H&E
├── export_viz.py      # data file for the interactive page
├── export_model.py    # final model for the API
├── api.py             # prediction API
└── plots.py
main.nf                # Nextflow workflow
Dockerfile             # prediction API
app/                   # interactive page, plain HTML and JavaScript
tests/
reports/figures/
```

</details>

## Licence and terms

The code is released under the [MIT licence](LICENSE), which does not cover the figures or the third-party tools in `.claude/skills/`, which carry their own licence files.

No raw data or model weights are included in this repository. The figures are derived from HEST-Benchmark data, including one H&E image. They are shared under the same CC BY-NC-SA 4.0 terms. HEST-1k and HEST-Benchmark are released under CC BY-NC-SA 4.0, Phikon under Owkin's non-commercial licence, and H-optimus-0 under Apache 2.0.

## Citation

- **HEST-1k and HEST-Benchmark:** Jaume et al. [HEST-1k: A Dataset for Spatial Transcriptomics and Histology Image Analysis](https://arxiv.org/abs/2406.16192). NeurIPS 2024. [Code](https://github.com/mahmoodlab/HEST).
- **Phikon:** Filiot et al. [Scaling Self-Supervised Learning for Histopathology with Masked Image Modeling](https://doi.org/10.1101/2023.07.21.23292757). medRxiv 2023.
- **H-optimus-0:** Saillard et al. [H-optimus-0](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0). Bioptimus, 2024.
