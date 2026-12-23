# Graph Report - hest-expression  (2026-12-23)

## Corpus Check
- 33 files · ~14,741 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 6, .nf 1, .config 1)

## Summary
- 349 nodes · 752 edges · 20 communities (13 shown, 7 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 11 edges (avg confidence: 0.89)
- Token cost: 534,102 input · 0 output

## Graph Freshness
- Built from commit: `e01976a9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- numpy
- test_ridge.py
- api.py
- main.js
- plots.py
- embed.py
- steps
- loader.py
- patient_folds
- export_viz.py
- hest-expression
- test_mlp.py
- hest-expression
- .mcp.json
- hest-expression

## God Nodes (most connected - your core abstractions)
1. `load_slide()` - 19 edges
2. `per_gene_pearson()` - 18 edges
3. `patient_folds()` - 16 edges
4. `run_folds()` - 16 edges
5. `write_manifest()` - 15 edges
6. `load_embeddings()` - 12 edges
7. `main()` - 12 edges
8. `fit_ridge()` - 12 edges
9. `predict()` - 11 edges
10. `slide_payload()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `make_data()` --uses--> `Slide`  [INFERRED]
  tests/test_ridge.py → src/hest_expression/data/loader.py
- `test_manifest_records_commit_and_seed()` --calls--> `write_manifest()`  [EXTRACTED]
  tests/test_embed.py → src/hest_expression/manifest.py
- `test_real_slides_give_one_patient_per_fold()` --calls--> `patient_folds()`  [EXTRACTED]
  tests/test_loader.py → src/hest_expression/data/splits.py
- `test_normalise_scales_each_rgb_channel()` --calls--> `normalise()`  [EXTRACTED]
  tests/test_embed.py → src/hest_expression/embed.py
- `test_embeddings_must_match_slide_barcodes()` --calls--> `load_embeddings()`  [EXTRACTED]
  tests/test_ridge.py → src/hest_expression/evaluate.py

## Import Cycles
- None detected.

## Communities (20 total, 7 thin omitted)

### Community 0 - "numpy"
Cohesion: 0.12
Nodes (15): load_embeddings(), main(), main(), main(), write_manifest(), leave_one_patient_out(), fit(), main() (+7 more)

### Community 1 - "test_ridge.py"
Cohesion: 0.07
Nodes (21): depth_reference(), run_folds(), summarise(), linear_form(), per_gene_pearson(), choose_alpha(), fit_ridge(), test_linear_form_matches_the_fitted_pipeline() (+13 more)

### Community 2 - "api.py"
Cohesion: 0.07
Nodes (12): GenePrediction, health(), lifespan(), predict(), Prediction, read_patch(), client(), encode() (+4 more)

### Community 3 - "main.js"
Cohesion: 0.11
Nodes (31): BLUE, choose(), drawAll(), drawCursor(), drawMaps(), drawScatter(), drawScatterCursor(), drawSpots() (+23 more)

### Community 4 - "plots.py"
Cohesion: 0.08
Nodes (16): shared_genes(), choose_map(), plot_comparison(), plot_modalities(), plot_per_gene_pearson(), plot_tissue_map(), test_comparison_matches_genes_by_name_and_counts_undefined(), evaluate() (+8 more)

### Community 5 - "embed.py"
Cohesion: 0.08
Nodes (10): embed_images(), embed_patches(), load_h_optimus(), load_phikon(), main(), normalise(), _git(), test_embeddings_keep_file_order_across_batches() (+2 more)

### Community 6 - "steps"
Cohesion: 0.09
Nodes (24): HF_HOME, NXF_VER, jobs, pipeline, test, name, on, permissions (+16 more)

### Community 7 - "loader.py"
Cohesion: 0.16
Nodes (7): load_slide(), load_tissue_image(), Slide, test_bad_input_is_rejected(), test_expression_follows_patch_and_gene_order(), test_real_slides_give_one_patient_per_fold(), write_slide()

### Community 8 - "patient_folds"
Cohesion: 0.14
Nodes (9): patient_folds(), choose_settings(), fit_mlp(), _network(), test_every_spot_is_tested_exactly_once(), test_length_mismatch_is_rejected(), test_missing_patient_id_is_rejected(), test_no_patient_or_slide_in_both_train_and_test() (+1 more)

### Community 9 - "export_viz.py"
Cohesion: 0.24
Nodes (3): _numbers(), slide_payload(), test_browser_values_match_the_right_gene_and_spot()

### Community 10 - "hest-expression"
Cohesion: 0.17
Nodes (11): Citation, Does tissue context or RNA help?, Explore the results, hest-expression, Licence and terms, Method, Prediction API, Quickstart (+3 more)

### Community 11 - "test_mlp.py"
Cohesion: 0.27
Nodes (5): make_data(), small_grid(), test_choosing_settings_fits_on_whole_training_patients_only(), test_learns_nonlinear_signal_and_predicts_in_target_units(), test_same_seed_gives_same_model_and_other_seed_does_not()

### Community 12 - "hest-expression"
Cohesion: 0.25
Nodes (7): Code style, Commands, Environment, graphify, hest-expression, Repo etiquette, Scientific constraints

## Knowledge Gaps
- **1 isolated node(s):** `hest-expression`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 146 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `per_gene_pearson()` connect `test_ridge.py` to `numpy`, `plots.py`, `patient_folds`, `test_mlp.py`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **What connects `hest-expression` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.1207897793263647 - nodes in this community are weakly interconnected._
- **Why does `run_folds()` connect `test_ridge.py` to `numpy`, `loader.py`, `patient_folds`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Should `test_ridge.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07317073170731707 - nodes in this community are weakly interconnected._
- **Why does `load_slide()` connect `loader.py` to `numpy`, `embed.py`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **Should `api.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07396870554765292 - nodes in this community are weakly interconnected._