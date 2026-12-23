# Graph Report - hest-expression  (2026-12-23)

## Corpus Check
- 33 files · ~14,856 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 6, .nf 1, .config 1)

## Summary
- 354 nodes · 761 edges · 17 communities (10 shown, 7 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 15 edges (avg confidence: 0.88)
- Token cost: 534,102 input · 0 output

## Graph Freshness
- Built from commit: `6002599c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- modalities.py
- test_ridge.py
- api.py
- main.js
- plots.py
- embed.py
- steps
- numpy
- hest-expression
- hest-expression
- .mcp.json
- hest-expression

## God Nodes (most connected - your core abstractions)
1. `load_slide()` - 19 edges
2. `per_gene_pearson()` - 18 edges
3. `run_folds()` - 16 edges
4. `patient_folds()` - 16 edges
5. `write_manifest()` - 15 edges
6. `predict()` - 12 edges
7. `fit_ridge()` - 12 edges
8. `load_embeddings()` - 12 edges
9. `main()` - 12 edges
10. `leave_one_patient_out()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `test_linear_form_matches_the_fitted_pipeline()` --calls--> `linear_form()`  [INFERRED]
  tests/test_api.py → src/hest_expression/export_model.py
- `test_learns_nonlinear_signal_and_predicts_in_target_units()` --calls--> `per_gene_pearson()`  [INFERRED]
  tests/test_mlp.py → src/hest_expression/metrics.py
- `test_comparison_matches_genes_by_name_and_counts_undefined()` --calls--> `plot_comparison()`  [INFERRED]
  tests/test_mlp.py → src/hest_expression/plots.py
- `make_data()` --uses--> `Slide`  [INFERRED]
  tests/test_ridge.py → src/hest_expression/data/loader.py
- `test_linear_form_matches_the_fitted_pipeline()` --calls--> `fit_ridge()`  [INFERRED]
  tests/test_api.py → src/hest_expression/models/ridge.py

## Import Cycles
- None detected.

## Communities (17 total, 7 thin omitted)

### Community 0 - "modalities.py"
Cohesion: 0.09
Nodes (15): leave_one_patient_out(), fit(), run(), moments(), Moments, neighbour_means(), _ridge_path(), _score() (+7 more)

### Community 1 - "test_ridge.py"
Cohesion: 0.06
Nodes (29): patient_folds(), depth_reference(), run_folds(), summarise(), per_gene_pearson(), choose_settings(), fit_mlp(), _network() (+21 more)

### Community 2 - "api.py"
Cohesion: 0.07
Nodes (14): GenePrediction, health(), lifespan(), predict(), Prediction, read_patch(), client(), empty_profile() (+6 more)

### Community 3 - "main.js"
Cohesion: 0.11
Nodes (31): BLUE, choose(), drawAll(), drawCursor(), drawMaps(), drawScatter(), drawScatterCursor(), drawSpots() (+23 more)

### Community 4 - "plots.py"
Cohesion: 0.09
Nodes (14): choose_map(), plot_comparison(), plot_modalities(), plot_per_gene_pearson(), plot_tissue_map(), make_data(), small_grid(), test_choosing_settings_fits_on_whole_training_patients_only() (+6 more)

### Community 5 - "embed.py"
Cohesion: 0.08
Nodes (11): embed_images(), embed_patches(), load_h_optimus(), load_phikon(), main(), normalise(), _git(), write_manifest() (+3 more)

### Community 6 - "steps"
Cohesion: 0.09
Nodes (24): HF_HOME, NXF_VER, jobs, pipeline, test, name, on, permissions (+16 more)

### Community 7 - "numpy"
Cohesion: 0.10
Nodes (17): load_slide(), load_tissue_image(), Slide, load_embeddings(), main(), linear_form(), main(), main() (+9 more)

### Community 10 - "hest-expression"
Cohesion: 0.17
Nodes (11): Citation, Does tissue context or RNA help?, Explore the results, hest-expression, Licence and terms, Method, Prediction API, Quickstart (+3 more)

### Community 12 - "hest-expression"
Cohesion: 0.25
Nodes (7): Code style, Commands, Environment, graphify, hest-expression, Repo etiquette, Scientific constraints

## Knowledge Gaps
- **1 isolated node(s):** `hest-expression`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 150 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `predict()` connect `api.py` to `embed.py`, `numpy`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **What connects `hest-expression` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `modalities.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0873015873015873 - nodes in this community are weakly interconnected._
- **Why does `per_gene_pearson()` connect `test_ridge.py` to `modalities.py`, `plots.py`, `numpy`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Should `test_ridge.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06060606060606061 - nodes in this community are weakly interconnected._
- **Why does `run_folds()` connect `test_ridge.py` to `numpy`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Should `api.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06659619450317125 - nodes in this community are weakly interconnected._