# Changelog

## [Unreleased]

### Fixed

- A branch that holds no model and that no merge reads is refused. A misspelled option such as `by_metadatta` was read as a second branch, so one model for all rows was trained in place of one model per group, without a message.
- A search that its host stops during a trial, for example with Ctrl-C, no longer stores this trial as failed. The resumed search evaluates it again and finds the same model as an uninterrupted one. The message counts the finished trials.

### Added

- The steps between a branch and its merge, or the end of the recipe, run on every branch: transforms, `y_processing`, `exclude`, `sample_augmentation` and several models, with `finetune_params` or a generator. Only plain models could follow a branch.
- The list of a group of `by_metadata` holds several models, `exclude`, `sample_augmentation`, `feature_augmentation`, `concat_transform` and other branches, which learn from the rows of the group. A model after the groups, without a merge, gives one model for each group.
- `{"branch": {"_or_": [...]}}` before a model gives one branch for each choice, with the name of the choice.
- `null` is a choice of `y_processing` and of the other steps that can be absent, and `y_processing_params` holds the parameters beside the class.
- An augmenter of `transformers` can have its own scope, `{"transformer": ..., "variation_scope": "batch"}`.
- `concat_transform` takes a `name`, and another `concat_transform` in its list or in the list of `feature_augmentation`.
- `proba` beside `"predictions"` in a merge holds for every branch, `na_policy: ignore` leaves the missing values to the operator, and `auto_transfer_preproc` takes `true` or the name of a preset.
- `SampleAugmentation::scope` gives the scope of one augmenter. `own_scopes` is in the step only when an augmenter has its own.
- `force_layout` beside a model passes to the library of the model. A transform still takes `2d` alone.
- `DslListedFolds::of_samples` places the folds of a file that names its samples.
- `refit` of a recipe takes a list of criteria, each with `top_k`, `ranking` (`rmsecv` or `mean_val`) and `metric`. A final
  fit that fails leaves the cross-validation and the other final models.
- A recipe without a model compiles without targets: its last transformation is the output.
- A model can follow the mean of the branches, and learns from this mean.
- The steps `exclusion_chart` (`color_by`, `n_components`, `partition`, `title`, `show_legend`), `augment_chart` and `augment_details_chart` (`max_samples`, `alpha_original`, `alpha_augmented`) take options. `DslChartStep` has them in `options`.

### Changed

- The values of a block of predictions, of targets or of class probabilities are one `Matrix`, shared between the steps
  that read it, in place of a list for each row. The JSON form is the same, and refuses rows of different widths when it is read.

- The results of a run are one typed store in the crate `dag-ml-results`: samples, models, folds, fits, evaluations and the
  choice of the run, with its scores, averages and Parquet files. Scores are computed in one place, and a score without a
  value has a reason: R² of equal measured values is no longer 0 or 1.
- A run with several numeric targets ranks its models by `rmse_scaled`: the mean of the errors of the targets, each one
  divided by the standard deviation of its training values. The units of a target no longer decide. Name `rmse` to keep the former rule.
- `NumericMatrix::values` is `Numbers`, which a copy of a view shares. It was a `Vec<f64>`.
- A stored model can leave out its samples: their names, groups, folds and measured values. It predicts as before, and a
  new training needs its own data.
- A metric of the host can rank the variants, choose the refits and lead a search. A recipe names it with what computes it,
  `{"metric": {"class": "python:lab.cost", "name": "cost", "params": {}}, "direction": "minimize"}`, and
  `DslTrainingRecipe::host_metrics` lists them.
- The test rows without a measured value have the weighted mean of the folds too.
- Repeated folds can choose another model. With a repeated cross-validation, random splits or folds of the user that hold
  a row out several times, each held-out prediction counts once in the score that ranks the variants, the refits and the
  trials, and repetitions have the mean of their scores. It is the validation report `cv`, and the score that the results
  show. The score of the mean prediction of each row is still in the report `avg`, and no longer chooses. Folds that hold
  each row out once give the same scores as before.

### Removed

- The results folder V2 and its functions `read_native_results_v2` and `write_native_results_v2`, in Rust and Python.
- The evidence of realizations and the capture of host searches: their types, schemas, fixtures and checks. No released
  package wrote or read them. The checkpoint of a search keeps its version 1.

## [0.13.1] - 2026-12-31

### ONNX regression

- Use `dag_ml_core::onnx_neural::inspect` with the `onnx-linear` feature to check an embedded dense ReLU regressor before inference. The new profile accepts ONNX IR 8, opset 18, a dynamic batch and optional feature standardization. Double-precision inputs keep their precision through standardization before conversion to float32.
- The check validates graph connections, dimensions and embedded parameters without running the network. The existing linear profile and C ABI are unchanged.

## [0.13.0] - 2026-12-30

### Recipes

- Cross-validation reuses the shared graph when comparing operator choices, so large grids run faster.
- Search fingerprints treat a whole number such as `8.0` and `8` alike. Choices keep their types when an operator receives them.
- `compile_training_request` and the CLI command `compile-training-request` turn a `dag-ml.pipeline-dsl.v1` recipe and data facts into a signed training request. The input schema is `dsl_training_recipe.v1.schema.json`.
- `compile_training_request_with` lets the host check operator parameters before signing. Use `compile_training_request_with_places` to locate chart inputs too.
- `compile_recipe_graph` builds a graph without loading rows. Use `node_columns` and `step_columns` to estimate widths before fitting.
- `DslTrainingRecipe::host_needs` lists work for the host, including dataset rules, transfer preprocessing and file-based folds. Record completed steps in `applied_steps`.
- `train_params` overrides model parameters in every fit. `refit_params` overrides settings for the final fit only.
- `na_policy: replace` on a preprocessing or model step replaces missing features with `fill_value` during fitting and prediction. The default is zero.
- `exclude` combines several filters with a shared `mode`. Use `tag` to mark rows without removing them.
- A training row without a target takes no part in a run, with a splitter, with declared folds or without folds. A warning counts these rows.
- `sample_augmentation` can balance copies by class, metadata group or numeric target interval. `random_state` makes the copies reproducible.
- Filters after an augmentation remove the copies of excluded rows as well as the originals.
- `rep_to_sources` and `rep_to_pp` put repeated scans side by side as sources or views. Place the step first or immediately after the split.

### Folds and splits

- `split` accepts `kfold`, `stratified_kfold`, `group_kfold`, `leave_one_out`, `leave_one_group_out` and `shuffle_split` without a host splitter.
- A `folds` step can specify a single holdout or folds with overlapping validation sets. `declared_fold_ids` names folds supplied by the host.
- With two splitters, the host uses the first to set aside test rows and the second to divide the remaining rows into folds.
- A recipe splitter takes precedence over a fixed `val` partition, which takes precedence over dataset folds. With a splitter, `val` becomes the test set only if none is declared.
- With no declared split, training alternates independent blocks between two folds. For group models it does this within each group.
- `group_by` or `group` names the grouping columns. `group_features` and `group_target` specify how to represent each group to the splitter.
- `refit_scope: fold_rows` limits the final fit to rows used by the split. `holdout_train` keeps the single validation fold out of the refit.
- `TrainingRequest::count_units_once` gives each row weight `1/n` for a unit with `n` rows in a fit and scores one prediction per unit. It requires sample weights and a common target within each unit.

### Search and selection

- The `ordered-python-v1` template profile supports seeded draws, weighted choices, constraints and paged expansion. Equal choices keep distinct positions.
- `common_rows` finds the rows predicted by every pipeline for ranking. If fewer than half the rows of the fullest pipeline overlap, the smallest set drops out and the comparison repeats.
- Top-level `tuning` searches pipelines and named steps together on the same folds. `StructureSearch` ranks completed trials by mean fold score and breaks ties by trial order.
- `execute_training_with_search` runs `finetune_params` inside each training fold and for the final fit. Several models can have searches, including a stack's base and final models.
- Trials of `finetune_params` share the validated plan and score predictions directly. They reuse preprocessing once per inner fold when the steps ignore the seed and their inputs and parameters stay fixed.
- Searches default to `n4m`. A Python host can use `engine: optuna`.
- A numeric pair in a tuple denotes a range, while a list gives choices. Use `["int", 1, 7, 2]` for a stepped range and `float_log` for a logarithmic one.
- `sampler: grid` visits each point once. Use `phases` to change samplers between trials.
- `tuning.score_sample_ids` reserves rows for scoring instead of using folds. Neither the trials nor the final fit learn from those rows.
- Interval objectives use `calibration_sample_ids` to set the radius at the requested `coverage`. Width alone needs no separate scoring rows.
- A host can resume searches with `SearchCheckpoint` or `ScopeHost::trials`. Saved trials must match the recipe, data, folds and search settings apart from `n_trials`.
- An operator failure or nonfinite prediction drops the whole variant from a comparison. Training stops if none succeed or if the refit fails.
- `execute_ranked_training` refits the best variant of each final model and can return the `top_k` pipelines from one cross-validation.
- `warm_start: true` with `warm_start_fold` starts the refit from that fold's weights. It requires a supported model without per-fold tuning or out-of-fold inputs.
- `TrainingSupport` distributes folds or candidates across workers. `RunCheckpoint` saves finished folds for a matching run.
- `observe_tasks` reports progress to a `RunListener`, which can stop a run before it produces an outcome.

### Branches, stacks and merges

- `by_source` applies separate steps to each instrument. A final model per source gives one candidate per source.
- `merge_sources` and `merge.sources` join all or selected sources by `concat`, `stack` or `dict`. `missing_source_policy: zero_with_indicator` adds a presence column per source.
- `by_metadata` supports a separate chain or model per group. `values` combines labels and `min_samples` sets the minimum group size.
- `by_filter` and `by_tag` route kept and flagged rows through different transforms. `merge: concat` puts the rows back together.
- Each source or metadata group can make its own generator choices.
- For group models, `unpredicted_rows` counts validation rows skipped because no fold could fit their group. Group models with `finetune_params` need training rows in every fold.
- `merge: predictions` trains the next model on out-of-fold predictions from the outer fold's training rows. Each stack can specify `inner_cv`.
- Classification stacks use the second class probability for two classes and all class probabilities for more classes. Every training fold must contain every class.
- Transforms between `merge: predictions` or `merge: all` and the final model learn from out-of-fold predictions.
- Prediction selectors can name earlier models with `names` or choose from `previous`. A branch `top_k` above the number of models selects them all with a warning.
- `merge: mean` ends a recipe with the mean prediction or the class with the highest mean probability. Each branch model contributes once.
- `test_aggregation` predicts new rows with fold models using `mean`, `weighted_mean` or `best_fold`. Omitting it uses models fitted on all training rows.
- For sources measured on different rows of one unit, a stack can use the unit's mean prediction or majority class from each source.
- A final `residual` step fits a learner to the base model's out-of-fold errors and adds its correction scaled by `lam` and `gate`. This requires regression.

### Metrics

- Regression selection adds measures including `sep`, `rpd`, `nrmse`, `pearson_r` and `spearman_r`. `bias` is descriptive only.
- Classification selection adds `specificity`, `precision`, `recall` and F1 variants. `roc_auc` and `log_loss` use class probabilities.
- A classifier can train on a single class. Its one probability column refers to that class.
- `classification_report` averages accuracy, balanced accuracy and weighted F1 across binary targets.
- `prediction_task: regression` omits classification scores from a graph's reports.
- `array_diagnostics` scores aligned arrays and validation folds with caller-supplied procedures.
- Rust and Python support conformal regression intervals for one target or simultaneous coverage across targets. With `unit_keys`, each specimen contributes its largest error.
- `calibrate_scores`, `class_scores` and `class_sets` support conformal class sets in Rust.

### Results and predictions

- `variant_records` reports choices, status and timing. `ScoreSet.failed_variants` records failed candidates and their errors.
- In memory, `fold_predictions` contains training, validation and test predictions for every scored variant, even for test rows without targets. The signed JSON omits these arrays.
- `diagnostics.fold_weights` gives each variant's fold contributions to `w_avg`.
- `test_rows_without_prediction` lists test rows a controller could not compute. Scores omit these rows.
- `NativeResultsView::aggregate` adds sample means, medians or votes over observed values. These rows do not affect selection.
- `PortablePredictorPackage::with_output` exposes a base model as an output. `influences` identifies fits and selections that contributed to it.
- `OpenPredictor` loads fitted states once for repeated `predict` and `replay` calls. Call `close` to release them.
- Replay outcomes v3 can carry `classification_probabilities`.
- Standalone prediction records support classification and regression with optional regression intervals.

### Formats and bindings

- DAG-ML reads only the training, replay, refit, score and prediction cache formats written by 0.13. Use 0.13 to regenerate older records.

- Sample, observation, group, repetition and target names accept 1 to 128 Unicode characters, including spaces. Blank names and control characters are refused.
- Native results v2 can link scores to reports with `dag-ml.score-links.v1`. `dag-ml.score-links.v2` adds `y_true_mask` and `dag-ml.score-links.v3` adds independent units.
- A false bit in `y_true_mask` marks an unobserved target stored as positive zero. Restore missing values before analysis.
- `dag-ml.refit-lineage.v1` links a refit that produced only an artifact to its validation evidence.
- `read_native_results_bytes` reads results from memory. Keep the default `compression` feature to read compressed `predictions.parquet`.
- The optional `onnx-linear` feature checks float32 ONNX `LinearRegressor` graphs with an optional `Scaler`. The caller runs inference.
- Python, R, WebAssembly, MATLAB/Octave and the CLI can expand ordered templates.
- The CLI's `--node-results-output` includes unselected variants.
- To report an operator failure, return `DAG_ML_STATUS_OPERATOR_FAILURE` (3) from C `invoke`, raise Python `OperatorFailure` or send `operator_failure` from JavaScript or a process adapter.

### Removed or renamed

- Replace `select.fold_candidates_top_k` with `select.top_k` and `select.diverse_fold_candidates` with `select.per_class.top_k`. Both accept `ascending` alongside `top_k`.
- Update references to unnamed list branches from `choice0` or `branch0` to `branch_0`, or supply `name` or `id`.
- Branch names cannot begin with `_` or use `by`, `by_tag`, `by_filter`, `by_metadata`, `by_source`, `parallel`, `n_jobs`, `target_policy` or `missing_source_policy`. Give routing options their own `steps`.
- Put each operator in its own step. A step containing only `name` or `_comment` is refused.
- Direct graph compilation rejects searches and selections it cannot preserve, including `_or_` beside `model` with `param` and generators inside a model or canonical step. Expand them with `ordered-python-v1` first.
- Signed training rejects unread keys even when false, null or empty. Put operator options inside `params` and `refit_scope` inside `split_invocation`.
- For signed training, replace `generation_strategy`, `generation_dimensions`, `generation_constraints`, `max_variants`, `variants` and `generators` with ordered generators.
- Signed training takes inputs from data facts. Use graph compilation for explicit `data_bindings` and `model_input`.
- Replace a `tuner` step or step-level `tuning` with model `finetune_params` or top-level `tuning`. Choose one search form and use `compile_training_request_with` with a host optimizer.
- In `finetune_params`, use `sampler` for `sample` and `approach: single` for `individual`. Move `n_jobs`, `storage`, `study_name` and `resume` to the host.
- Give searched steps unique names and each parameter one spelling. Remove duplicate paths such as `{"solver": {"tol": ...}}` and `solver__tol`, including conflicts between `model_params` and `train_params`.
- Put generator expressions in step `params` outside `finetune_params`. Omit `phases` instead of supplying an empty list.
- `refit` accepts a boolean or an object with positive `top_k`. Replace lists and `ranking` with a single refit setting and choose the metric under `selection`.
- Write `refit_params` as an object on a model only. Omit `use_all_partitions` or set it to `true`.
- Remove `fit_on_all: true`, `keep_in_oof: false` and `cascade_to_augmented: false` from training recipes. Validation rows stay in scores and excluded originals cannot train through copies.
- `force_layout` accepts only `2d`. Use a numeric `fill_value` only with `na_policy: replace` on `preprocessing` or `model`.
- In `sample_augmentation`, put augmenters under `transformers` and their parameters inside each operator. Unknown step options are refused.
- Balanced augmentation takes at most one of `target_size`, `max_factor` and `ref_percentage`. Keep `bins` between 2 and 1000.
- `_range_`, `_log_range_`, `_sample_` and the `operations` form of `concat_transform` reject unknown options. Use `step` for linear ranges and `num` for log ranges.
- A split cannot give conflicting parameters or different folds across candidates. Remove `ignore_repetition` because it cannot separate scans of one sample.
- A training recipe rejects `y_processing` or `exclude` after the last model. Move them before the model they affect.
- Remove unused `aggregate` settings and choose predictions through either `predictions` or `selectors`. Automatic merges require a preceding branch.
- Source merges reject `weights`, `preserve_source_info: false` and `on_incompatible` values other than `error`. Use `concat` for sources of unequal width.
- Use only `error`, `warn` or `skip` for merge `on_missing`. Stacks require `error` for missing predictions.
- Use `weighted_mean` within a prediction selector and the same metric for `metric` and `weight_metric`. For a terminal mean over all branches, use `merge: mean`.
- Ranking or weighting stack members requires exactly one validation score per model and fold for the chosen metric. Classifiers with incomplete probability columns must name their classes.
- Folds that separate linked samples are refused. An external test set may share a group with training, but may not share an origin or independent unit.
- Execution bundles write `execution_bundle.v3.schema.json` in place of v2. Initial full-refit packages move from v1 to v2 and the bundle inside `portable_refit_package.v3.schema.json` moves from v3 to v4.
- JSON fitted states use base64 in place of byte lists. Readers accept the preceding versions, and `without_states` and `from_json_beside` support separate binary storage.
- Rust `export_artifact_payload` returns `Option<StateBytes>` inside its result and `hydrate_artifact_payload` takes `&StateBytes`. Keep states alive until the controller releases them.
- Use `FittedStates` for `raw_artifact_payloads` and `raw_model_payloads`. Facet exports, validation, calibration and prediction take member maps of `StateBytes`.
- Rust hosts need a `Sync` implementation of `RuntimeDataProvider`. `RuntimeController::retain_run_resources` takes an optional variant ID after the run ID.
- `SplitInvocation::refit_sample_ids` and `ExecutionPlan::refit_sample_ids` return `Option<Vec<SampleId>>` in place of a borrowed slice.
- `generated_sample_id` takes a fourth argument, the zero-based copy number. `generated_sample_ids` requires one mixing entry per parent when supplied.
- `finalize_variant_scores` takes a final `failed_variants` vector. Pass an empty vector if all variants succeeded.
- `PipelineDslGeneratorConstraints.requires` and `exclude` take `Vec<Vec<String>>` in place of fixed pairs. Add `sources` to `PipelineDslMergeStep` literals.
- Add `stacking_features`, `keep_fold_model` and `warm_start_fold` to `NodeTask` literals and `rows_without_prediction` to `NodeResult`.
- Add `fold_id` to `RefitArtifactRecord` and `FacetStateMember` and `run_output_bindings` to `PortablePredictorPackage`.
- Add `fold_predictions`, `fold_searches`, `test_rows_without_prediction` and `variant_records` to `TrainingOutcome` and `failed_variants` to `ScoreSet`.
- Add `failed` and `variant_records` to `ResolvedRefitVariant` and `VariantSelection`. The latter also needs `measured`.
- Add `intervals` to `HostHpoSearchRequest` and `copies` to `HostHpoParameterBinding`.
- Add `classification_probabilities` to `OofAverageBlock`, `VariantValidationPredictions`, `TrainingReplayOutcome` and `PortableRefitReplayOutcomeV3`. `VariantValidationPredictions` also needs `unscored`.
- Supply `point_is_class_label` in `ClassificationProbabilityBlock`, `fold_weights` in `CrossFoldValidation` and `descriptive_regression` and `diagnostic_operand` in `ScoreMetricDescriptor`.
- `NativePredictionRow` literals need `aggregation`, `independent_units`, `score_links`, `scored_rows` and `y_true_mask`. Use `None` for absent fields.
- Extend exhaustive Rust matches for `DagMlError`, `ConformalError`, `RegressionMetricKind` and `RefitScope::FoldRows`.

### Results that change

- A model after an unmerged transform branch reads each branch's output because the compiler keeps preprocessing connected. Refit affected recipes that previously used raw inputs.
- Consecutive branches combine their choices even when a branch is named `metadata`, `mode` or `selector`, because those names can identify step lists.
- `merge: true` after duplication joins features because the merge follows the branch kind. Use `merge: predictions` to keep stacking models.
- After a branch, `merge: all` uses each branch's features once, so two model-only branches on five columns give 12 columns instead of 7 directly or 17 with an intervening transform. Use `predictions_plus_original` for predictions and one copy of the input.
- Branch positions in a merge follow written order because sorting branch names could select the wrong inputs.
- `include_original` puts original columns first in a feature merge, so models sensitive to column order can change.
- Shorthand `feature_augmentation` can change model inputs because later steps fit each view separately until a join. `add` transforms every view, `extend` the first and `replace` drops earlier views.
- A parameter beside `model` can change the fit because it overrides the same key in `params` and was previously ignored.
- `split` uses adjacent `params` and an embedded `fold_set`, so the splitter's defaults no longer replace the requested folds.
- Related samples stay in one block because a declared group no longer hides a shared origin or experimental unit.
- Numeric group names sort by value, so `2` precedes `10` and equal-sized groups can move between folds.
- Structural grids follow the ordered template rules, so `_requires_` needs every dependency and `_exclude_` removes only the exact set.
- `_grid_` and `_zip_` can produce more candidates because they expand generators inside parameter lists.
- `_range_: [0, 30, 0.1]` gives 301 values instead of 300 because rounding no longer drops the endpoint.
- Stack selection ranks models by their mean fold score because a single model could previously take several places with individual folds.
- Negative `r2` scores can give different weights because `normalized_weights` uses the `w_avg` rule instead of clipping each score to zero.
- Fold `r2` is absent for a single row or a constant target because the variance is zero. The previous values were 1.0 for exact predictions and 0.0 otherwise.
- Search, pruning, ranking and stack weights reject undefined fold `r2` because those scores cannot distinguish candidates. Use `rmse` or pooled out-of-fold `r2`.
- A classifier's fold score uses its decision because the class with the highest probability can differ. Repeated folds use the class of the mean probability or vote when some folds supply decisions alone.
- `proba_mean` aligns columns by class name because a missing class can occur anywhere in the class list.
- Probability sums allow an error of about 0.000345 instead of 0.000001 or 0.00000001 for partially available sources, to allow `float32` rounding.
- Cross-validation retains the fit that determined the rank because repeating a stochastic fit could publish different predictions.
- Native searches break score ties in favor of the earliest trial because several trials can reach the same optimum.

## [0.12.1] - 2026-12-19

Nested mixed joins now accept the existing `all` selector. This keeps the
branch's declared prediction order across CV, refit and replay. Every
producer needs complete inner validation evidence, even with
`on_missing: warn`. Existing `best` and `top_k` selections are unchanged.

The C conformance tests now locate Cargo's dynamic library across build
layouts, including Cargo 1.100. The C ABI and persisted schemas are unchanged.

## [0.12.0] - 2026-12-18

### Correction to resampled classification

When a sample occurs in multiple validation folds, CV with refit now
reports the same hard class vote used for selection. Earlier versions
could report a mean of class identifiers, including classes that no
estimator predicted. Hosts ranking separate runs by those scores could
select a different model. The Rust, CLI and Python paths use this rule for
accuracy and balanced accuracy when probabilities are absent. Rust also
supports F1 for selection. The CLI and Python selection options are unchanged.
The smallest class label wins a tie. Each validated sample counts once.

Re-run affected campaigns explicitly before comparing or selecting models.
Opening saved results leaves historical scores and fitted states intact.
Regression means and probability-based scoring retain their previous
semantics. The numerical correction requires a new minor release. C ABI,
wire formats and the `dag-ml-data` 0.3.1 contract peer remain unchanged.

## [0.11.0] - 2026-12-18

### Training and replay

- The process CLI now honors the signed fitted artifact policy during
  training. A portable request can produce a native portable binding where
  the previous CLI forced a host sidecar. Check the recorded load mode and
  required controller before replay. Existing packages keep their original
  bindings.
- A campaign can bind all external test inputs to one signed cohort
  fingerprint, or explicitly exclude an external test cohort. A mismatch
  fails before dispatch. Older campaigns without this metadata retain
  their prior behavior.
- On POSIX, a host can explicitly assign a separate approved executable
  to each controller for training and loaded replay. See the
  [training contracts](docs/TRAINING_CONTRACTS.md) for executable approval,
  isolated working directories and the limits of process isolation.
- Python type declarations now include the existing request signers.

The change in training output requires a new minor series. C ABI layouts,
symbols and shared data contracts are unchanged. This release retains the
published `dag-ml-data` 0.3.1 peer under [ADR-10](docs/adr/ADR-10-release-train.md).

## [0.10.0] - 2026-12-16

**0.9.0 was not released separately.** Its changes are included in 0.10.0.
The shared data contracts are unchanged, so this release uses the existing
`dag-ml-data` 0.3.1 contract peer under [ADR-10](docs/adr/ADR-10-release-train.md).

### Breaking changes to native execution

Fold HPO winners now carry a nonempty scalar parameter map. Replay checks
the declared dimensions, target paths, types and allowed values for each
completed proposal. Recreate studies whose evidence fails these checks.
Validation and refit keep separate training identities and winners.
See [native fold state](docs/contracts/README.md#native-fold-hpo-state-v1).

[Core 0.8](https://github.com/GBeurier/nirs4all-core) supplies the Methods
controllers, library selection, fitted-state inspection, replay and adapters.
Migrate Python calls to `nirs4all_core.methods`, Rust calls to
`nirs4all::methods` and JS imports to the `nirs4all/methods/` subpaths.
DAG-ML removes the native Cargo features, the C entry point
`dagml_methods_runtime_configure` and the CLI option `--methods-library`.
Use the Core CLI for native workflows. The staged selection entry points in
Python, WASM, C and the CLI accept generic requests only. Submit AOM recipes
to Core for lowering.

| Former spelling | DAG-ML 0.10 contract |
| --- | --- |
| `methods_hpo_resume_state` | `native_hpo_resume_state` |
| `methods_hpo_fold_state` | `native_fold_hpo_state` including the schema filename |
| `methods_abi` | `backend_abi` in studies and checkpoints, with the same ABI values |
| `methods_hpo_resumed_from_package_fingerprint` | `native_hpo_resumed_from_package_fingerprint` |
| `methods_hpo_operation` | `native_hpo_operation` in campaign metadata |
| `native_methods_hpo` | `native_hpo` in variant choices |
| `methods_build` and `methods_sequential_cpu_v1` | `build` and `sequential_cpu_v1` in parallel profiles |
| `methods_optimizer_feature_disabled` | The feature-specific error is gone. The retired-key diagnostic names `optimizer_unavailable`. |
| `n4m_procedure_result` | `procedure_result` on terminal ports |
| Procedure references restricted to `n4m:` | Namespaced `<namespace>:<id>` references admitted by the controller |

Native HPO runs and plans with terminal procedures have new fingerprints.
Readers reject retired fields in requests, outcomes and archives. Earlier
parallel checkpoints fail objective binding on resume. Start a new study.
Generic diagnostics no longer name Methods. Rust constructors for
`RuntimeHpoCampaignTask` must supply `target_controller_id`.

- Parallel host HPO no longer infers a declaration requirement from a typed
  operator alone when there is no topology contract. Manifest concurrency
  limits still apply. The SDK supplies a parallel declaration.
- In generic host HPO, Core controllers reject infeasible classifier and
  tensor PCA proposals at fit entry before fitting or scoring. Fixed plans
  retain preflight checks.
- Core verifies controller identity, version and operator before calling the
  single-holdout bank. WASM hosts supply their own controllers.

### Generic execution

Generic role execution on the general DSL route. Wire formats change, so this
is a minor release: 0.8 readers refuse documents that carry the new fields.

- Breaking: `RuntimeDataProvider` numeric view methods and types renamed to
  generic names (`numeric_view*`, `NumericView*`, `NumericMatrix`).
- Exact operator references match any reference declared by a registered
  controller manifest.
- **Splitter nodes.** A campaign `split_invocation` naming a controller is
  materialized by `materialize_training_split`: the controller returns fold
  indices through the generic `invoke_split` contract, DAG-ML maps them to
  sample identities, builds the FoldSet, refuses group, origin, overlap,
  duplicate and out-of-range leaks, and records a `split_record`. Core’s native
  `controller:n4m.splitter` requires an explicit seed where the method has one,
  and refuses grouped relations for a method without a groups input. The task
  and result wire formats are published as
  `split_controller_task.v1.schema.json` and
  `split_controller_result.v1.schema.json`, with the fixture
  `examples/fixtures/split/split_controller_contract.v1.json`. A materialized
  fold set declares no target-missing samples: a split controller that reads
  targets refuses missing ones (the native splitter does).
- **Holdout and train-only refit.** `split_invocation.refit_scope`
  (`full_train` default, or `holdout_train`) is new in `campaign_spec`.
  `holdout_train` requires exactly one resampled fold, or a split controller
  that materializes one; REFIT, its OOF joins, stacking capacity and influence
  scopes then read only that fold's training rows, in that fold's order.
  Selection scores the single holdout fold. `TrainingOutcome.holdout` reports
  the fold and whether it is an independent test (one variant, no tuner). That
  flag does not consider other consumers of the holdout predictions, such as a
  calibration fitted on them.
- **Fit-scope observations.** `NodeResult.lineage.fit_observation` records a
  sample filter's removed rows or an augmenter's generated rows. An appending
  augmenter must generate exactly one row per fit-view origin.
- **Appending augmentation.** Appending is declared by the augmenter: a
  controller manifest with the new capability `appends_samples` appends one
  generated row per fit-view origin under the policy pair
  `(sample_scope train_only, feature_scope none)`, with identities `aug:` +
  the first 32 hex digits of
  SHA-256(`dagml.generated_sample.v1\0` node `\0` origin [`\0` partner]).
  Only such a controller may report generated rows. Augmenters without the
  capability, including every existing host augmenter, keep their behaviour
  and composition whatever their policy pair.
  Generated rows are fitted only; scoring, validation and prediction rows are
  unchanged. Mixup appends with native parent lineage (partners always in the
  fit scope) and is refused for classifiers and in place. A sample filter, a
  second appending augmenter or a merge with non-augmented rows downstream of
  an appending augmenter is refused at plan time; the rule does not apply to
  in-place augmenters. The shared fixture
  in Core’s Methods test suite proves the same
  fitted population in Rust and JS/WASM.
- **Behaviour change for the native Methods augmenter.** The native
  `controller:n4m.augmenter` declares `appends_samples`, and its policy pair is
  now its mode: `(none, train_only)` perturbs the fit rows in place, and
  `(train_only, none)` appends one copy per origin, matching the nirs4all
  `sample_augmentation` semantics. In 0.8 it ignored the policy and always
  perturbed in place, so a compat `sample_augmentation` step (which writes
  `(train_only, none)`) on a native augmenter now fits the raw rows plus their
  generated copies. Every other pair, including the default, is refused
  before any Methods call.
- **Per-node timings.** `TrainingOutcome.node_timings` lists each controller
  call (node, phase, variant, fold) with DAG-ML's monotonic `elapsed_ns` and
  the optional controller-reported `operator_elapsed_ns`
  (`NodeResult.operator_elapsed_ns`; native Methods controllers time their n4m
  calls). Timings are excluded from outcome equality and fingerprints, and are
  not recorded on `wasm32-unknown-unknown`, which has no monotonic clock.
  They are serialized, so the bytes of a training outcome, of an initial-refit
  outcome and of native phase-result JSON differ between otherwise identical
  runs. Compare runs by `outcome_fingerprint` (and package or result
  fingerprints), never by hashing those bytes.
- **Conditional inputs.** Native Methods controllers read the ABI 2.29
  manifest `required_when` conditions and refuse a missing required target
  before routing.
- **JS controller.** `sourceOrder` is removed: Methods sees the fitting rows in
  scheduler view order.
- **One FoldSet admission.** New `admit_fold_set(fold_set, relations,
  policies)` admits every materialized, supplied or derived FoldSet once: at
  split materialization, data-envelope validation, every FIT_CV campaign
  entry, the native and host HPO entries, phase-scope overrides and inner CV.
  It merges the campaign and split leakage policies strictly (an unsafe
  allowance holds only when every policy grants it), requires a relation
  record for every fold sample when relations are present, checks groups
  against the relations, and separates every origin's descendants even when
  the origin itself is outside the fold. The capi/CLI host-HPO front-door
  checks and the duplicate Methods HPO checks are removed.
  `fold_set_from_split_result` takes the campaign policy.
  `SampleRelationSet::validate_against_fold_set` delegates to it.
- **External-test cohorts** refuse augmented members.
- **Masked targets.** Native role pipelines fit only rows whose targets are
  all observed and report target validity masks; supervised native sample
  filters judge observed rows only and pass masked rows unchanged. Prediction
  and transforms still cover every row.
- **R².** A constant target scores 1 for an exact prediction and 0 otherwise;
  every other metric value is unchanged.
- **Exact native references.** An exact Methods catalog reference never
  resolves to another controller.

## [0.8.3] - 2026-12-10

- Fix a private intra-doc link in the Rust documentation for procedure-only plans.

## [0.8.2] - 2026-12-10

- Include the five new WASM exports in the JavaScript input boundary inventory. The generated binding test exercises 832 input cases, including all 198 string parameters.

## [0.8.1] - 2026-12-10

- Fix the supervised-mixtures cross-reference in the Octave guide so the release documentation builds. This patch includes the DAG-ML 0.8 runtime, contracts and bindings.

## [0.8.0] - 2026-12-10

- Transfer dense input tensors and targets for the R DAG-ML workers and Octave role worker as little-endian binary64 files, with shape and SHA-256 verification. Stream source rows without copying the complete matrix in the launcher. Keep commands, schemas and mixed text metadata in the control configuration.
- Move the scientific Methods runs and reference comparisons to the Methods repository. DAG-ML retains its runtime adapters and synthetic procedure contract fixture.
- Refresh the runtime lockfiles to `serde_json` 1.0.157 and align the optional Methods binding locks with n4m 0.6.0.

- Results-only procedure archives also cover charts whose procedures bind input roles, with the same five content types. The DSL, controller manifests and record already carry the role bindings, the ordered role rows and relations, and the role input identities. Each role input's raw source is a `dataset` reference by its exact owner identity, linked `dataset_of` the record. No role value is stored. A cold re-fit rebuilds the role inputs from those sources, so the reproduction check refuses another value even when the outputs are bit-identical. The archive is re-fit-only, because paired roles are REFIT-only. The R binding gains `dagml_procedure_results_content_types()`, a mirror of `PROCEDURE_RESULTS_CONTENT_TYPES` checked against the JavaScript mirror by `bindings/js/procedure_results.test.mjs`. Additive: no schema, wire, fixture or ABI change.
- The WASM chart host (`dag-ml-wasm/n4m-procedure-chart`) routes the target `y` and the row-paired `labels`/`groups` roles. New options `targets` and `paired` (BigInt64Array values by sample ID) and `manifest(dagMl, inputPorts)` declare the chart's compiled input ports and admit, in `terminal_procedure_roles`, the procedures DAG-ML derives with only those roles; role view rows must equal the procedure rows in order, values are joined by sample ID and passed to Methods `runTyped(X, y, {labels, groups})` unconverted, and `role_sample_ids` is reported. New additive WASM exports `n4m_terminal_procedure_role_refs_json` and `execute_initial_full_refit_with_procedure_references_json` (the role-input map of the PyO3 `procedure_references_json`); `execute_initial_full_refit_json` and X-only manifests are unchanged. `benchmarks/cross_binding/qualification_drivers/wasm_procedure_chart_roles.mjs` in the Methods repository runs request-described role cases through the staged package and a Methods JS/WASM runtime, with exact-reproduction validation. No schema, wire or C ABI change.
- The R procedure profile (`examples/adapters/r_methods_multimodal_adapter.R`) routes the target `y` and the row-paired `labels`/`groups` roles that its manifest admits in `terminal_procedure_roles`, from configured `targets` (binary64) and `paired.<port>` (`int64-le`) sidecars joined by sample ID. Each int64 reaches the Methods R binding's `n4m_run_typed` as its exact signed decimal text, never through a double; role view rows must equal the procedure rows in order, and `role_sample_ids` and the role digests are reported and audited. A manifest that admits another role is refused. X-only charts are unchanged. `benchmarks/cross_binding/qualify_procedure_paired_roles_hosts.py` in the Methods repository gains the `r` host (identities and result fingerprints equal to the Python host, cold re-execution in fresh R processes, the missing-value refusal and the relabeled-partition reproduction refusal on R results) and an X-only chart check per host.
- Route row-paired signed int64 operands to model-free chart procedures. A chart terminal procedure can declare `role_inputs: {"labels": "<port>", "groups": "<port>"}` (the Methods first and second categorical operands, for example the two partitions of `diagnostics.adjusted_rand_index` or the term and strata of `diagnostics.permanova`). Each names a distinct raw Data input port with representation `sample_metadata` (the DSL compiler sets it) that holds one exact signed int64 value per procedure row. The paired input is supplied by requirement key through the existing role-input channel (`procedure_references_json` in PyO3, the new `ExplicitPhaseDataProvider::with_procedure_role_inputs` in Rust) with its own envelope and content identity; its rows must be exactly the REFIT procedure rows, in order, with the training relations, or the capture is refused before dispatch. The host reads the values by sample ID from the `data:<port>` view and reports `role_sample_ids.<role>` equal to `sample_ids` (checked by DAG-ML). The package and record list the paired inputs in `procedure_references` and `input_data_identities`, so an exact reproduction with other values is refused even when the outputs are bit-identical; a PREDICT replay on another cohort is refused before dispatch. `n4m_terminal_procedure_role_refs` now derives procedures whose inputs are only `y`, `target_domain`, `labels` and `groups`, and the reference Python host admits the target/paired-only procedures with exact `int64` operands (a binary64 source value is refused). The Octave procedure profile routes them too, from a closed `paired.<port>` source with an exact `int64-le` sidecar, passed to `n4m.procedure` as `aux` operands. `benchmarks/cross_binding/qualify_procedure_paired_roles_hosts.py` in the Methods repository qualifies the archived statistical diagnostic cases live in both hosts. New key values only: the `role_inputs`, `role_sample_ids` and `terminal_procedure_roles` schema enums add `labels` and `groups`, and the conformance pack pins are refreshed; other bytes and fingerprints are unchanged. Part of the minor 0.8.0.
- Route the supervised target `y` to model-free chart procedures. A chart terminal procedure can declare `role_inputs: {"y": "x"}`: the target role names the procedure's own input port, and the host reads the targets of exactly the procedure rows by sample ID, in their order, and reports them in `role_sample_ids.y` (equal to `sample_ids`, checked by DAG-ML). The target proof is the attested `target_content_fingerprint` of the input envelope in REFIT (captures and packages without it are refused) and an `external_test` predict cohort in PREDICT replay (an `inference` cohort is refused before dispatch). `y` combines with the reference role (`diagnostics.pls_monitoring` binds `y` and `target_domain`). `n4m_terminal_procedure_role_refs` now derives procedures whose only inputs are `y` and/or `target_domain`; a procedure that also accepts another input, even optionally, stays excluded. The reference Python host admits the target-only procedures and `pls_monitoring`. New key value only: the `role_inputs`, `role_sample_ids` and `terminal_procedure_roles` schema enums add `y` and the conformance pack pins are refreshed; X-only and reference-only bytes and fingerprints are unchanged. Part of the minor 0.8.0.
- The Octave procedure profile (`examples/adapters/octave_methods_roles_adapter.m`) routes the named roles a chart procedure declares and its manifest admits in `terminal_procedure_roles`: the target `y` (from a configured `targets` binary64 sidecar, by sample ID in the order of the `data:x` rows, refused for a row without a target) and the reference `target_domain` (from a configured `references` source per port, joined by sample ID on `data:<port>`, refused when it overlaps the procedure rows). It passes them to `n4m.procedure` as Methods `Y` and reference, reports `role_sample_ids` and audits the role digests. `benchmarks/cross_binding/qualify_procedure_roles_hosts.py` in the Methods repository runs the archived Methods target and reference cases of the named-role inventory live in the reference Python host and the Octave profile on one Methods library: an archived-scope REFIT on every row and a disjoint fit/evaluate split (REFIT on one half, `external_test` or `inference` PREDICT replay on the other), each equal to a direct Methods call, results-only bundles, a cold re-execution in a fresh process and role refusals. The archived ABI 2.26 fields are reported as expected measurements only. The Octave profile requires the Methods 1.6 typed procedure result API, which preserves a 1×1 `double_matrix` as a matrix. The qualifier checks exact result fingerprints between Python and Octave. No Rust, schema, wire or ABI change.
- The Octave Methods role adapter runs a retention recipe: an `N4mRolePipeline` operator of Methods sample filters only (no regressor or classifier). It must declare the `calibration_keep_mask` data port and neither a classification nor sample augmentations. In a packaged REFIT it fits the filters on the REFIT rows (missing values reach Methods unchanged when `allow_missing_features` is set), returns no prediction block and publishes the Methods fit keep mask on the fit sample IDs; the lifecycle audit records the ordered retained sample IDs. Its RAW record `dagml.methods.retention.v1` holds the recipe and no state, so replaying it is refused (the mask is a fact of the REFIT fit); FIT_CV, PREDICT and meta-model tasks are refused too. Recipes with an estimator are unchanged. No Rust, schema, wire or ABI change.
- The Octave Methods role adapter and `prepare_octave(row_inputs=...)` also accept `row_inputs.fold_ids = {sample_ids, values}`: the integer calibration fold vector of a fold-aware Methods selector, passed to the existing Methods `fold_ids` fit input (`RolePipeline.fit`, Methods ABI 2.26+). It is fit only: each FIT_CV and REFIT fit receives the values of its own fitting rows, joined by sample ID in DAG row order; no transform, data port or prediction receives it, and a target-free replay worker refuses it. A fitting row without a value, duplicate sample IDs, non-integer values and a `fold_ids` fit-input declaration are refused. The lifecycle audit records `fold_ids_sha256` of each fit. `external_parameter` keeps its transform behaviour. No Rust, schema, wire or ABI change.
- The Octave Methods role adapter and `prepare_octave(row_inputs=...)` accept per-sample transform inputs of one operator: `row_inputs.external_parameter = {sample_ids, values}`, the measured D of EPO (Methods ABI 2.28, `RolePipeline.transformWithInputs`), as a binary64 sidecar keyed by sample ID. A fit receives the values of its fitting rows; the transform data port receives those of its block rows, in REFIT and in a target-free replay. A sample ID without a value is refused. Row inputs are refused with sample augmentation and for meta-models. Predictions use the Methods predict of the fitted pipeline, which takes no D. Without `row_inputs` nothing changes.
- The Octave Methods role adapter accepts recipes with sample filters (a filter keeps no N4ME state: the adapter counts one state per stateful step at REFIT and hydration), and implements the reserved terminal data port `calibration_keep_mask`: in REFIT it returns the Methods `RolePipeline.fitKeepMask` (Methods ABI 2.27) of the fit as one `tabular_numeric` column (1 kept, 0 removed) on the fit sample IDs. It is refused in PREDICT, for meta-models and for augmented fits, where the mask is not a fact of the rows given. Other data ports keep the transformer-chain output.
- Run Methods splitter folds from GNU Octave. `examples/adapters/octave_methods_fold_set.m` calls the public `n4m.procedure` binding and writes its folds as a DAG-ML FoldSet: parameter types and the `y`/`groups` demands come from the live Methods manifest entry, non-finite X or Y values are refused, group labels reach Methods as first-seen integer codes and stay in `sample_groups`, folds keep the native order and a set that does not validate every sample exactly once is `resampled`. The new CLI command `run-process-dsl-fit-cv` and its Octave wrapper `dagml.fitCv` run FIT_CV only on one concrete DSL pipeline over its precomputed FoldSet and return the effective plan, node results, validation prediction blocks and per-fold scores. They never select, refit or average, so a single resampled holdout scores one fixed learner; several variants are refused. Additive: no existing command, output, schema, wire or ABI changes, and the Rust library crates are unchanged.
- Declare the content types of a results-only procedure archive: `dagml.initial_refit_procedure_record` (the record, kind `result`, identity `dagml_tcv1` = `record_fingerprint`), and four `recipe` parts linked `recipe_of` it, each with a `sha256.raw.v1` identity: `dagml.pipeline_dsl`, `dagml.controller_manifests`, `dagml.external_data_plan_envelope` (the V1 REFIT training envelope) and `dagml.training_sample_ids`, all version 1. They are `dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES` and the staged JavaScript mirror `dag-ml-wasm/procedure-results`, and are documented in `docs/contracts/initial-full-refit-v1.md`. They give no facet proof (`validate_owner_facet_bytes` returns `None`), so they are readable and admit no operation. Core used these five IDs provisionally; they are kept. The recipe parts are `recipe`, not `attachment`, because the facet relations refuse an `attachment` as the source of `recipe_of`. This is additive: no existing output, schema or ABI changes.
- Add the explicit `regression_report.population_rmse_ratios.per_target.v1` report profile to the single resampled holdout bank (linear and graph) for multi-target regression. It admits exactly one fixed candidate before any fit. Each named target gets the unchanged scalar v1 report, in `variants[i].target_reports`. Target names must be explicit, unique and in the same order on predictions and targets. Each target RMSE equals the native per-output RMSE bit for bit. The selection score is the native `dagml.metric.rmse@1` per-output mean, recomputed bit for bit. No pooled cross-target bias, R² or ratio is defined. The v1 profile still refuses several targets, and its results and bytes are unchanged. The new request enum value, the optional result field and the new `RegressionReportProfile` variant change the wire, the schema and the Rust API, and belong to the pending minor 0.8.0. The `ScoreSet` schemas and their DMD mirror are unchanged.
- **Breaking, requires 0.8.0:** Move the Methods integration to the `n4m` 0.6 series (Methods 1.6, ABI 2.26). `methods-optimizer` is now runtime-neutral and must be enabled through exactly one of `methods-runtime-dynamic` (the existing explicit-path route) or `methods-runtime-linked` (libn4m bound at link time). A linked build never opens, copies or configures a library file: `MethodsRuntime::linked()` attests the single mapped image, `configure` accepts only a path to that same file, and native facet inspection and replay re-verify it. `MethodsRuntime::identity()` reports the linkage, file, SHA-256, ABI, version, revision and build information in both modes. The Python wheel stays dynamic. n4m 0.6.0 is unpublished, so the tracked lockfiles are refreshed only after its crates.io release.
- Pass Octave Methods role-adapter source rows and targets as SHA-256-bound binary64 sidecars. Octave 10.3 `jsondecode` changed some fitted inputs by one ulp. Lifecycle audit records now include the digests of the effective matrices. Inline JSON configs are still accepted.
- Add typed terminal data outputs to the initial full-refit contract. A DSL `model` step can declare `data_output_ports`. An initial full-refit capture requests them, and a replay requests only the data outputs it selects, in REFIT and PREDICT `NodeTask.terminal_data_outputs`. The controller returns opaque data handles. Other runs request nothing, so an unselected port is neither computed nor retained. Artifact-facet replay serves prediction-only selections and refuses a data output selection at admission. The package binds them in `data_outputs`. The REFIT and cold-replay results of PyO3, the CLI, the C ABI and WASM return each output with its producer, phase, representation, ordered sample IDs and handle. Prediction-only packages, outcomes and tasks keep their bytes. The new optional fields are a wire and schema change, so the next release is the minor 0.8.0.
- Add terminal generic Methods procedures to the initial full-refit contract. A DSL `model` step can declare `terminal_procedures` (`n4m:<method_id>`, a declared terminal data port as input, parameters). Each one compiles to a `metric` port with representation `n4m_procedure_result`, and the reserved node metadata `terminal_procedures` keeps the declaration in the graph and plan fingerprints. Only initial full-refit captures and replays request them, in REFIT and PREDICT `NodeTask.terminal_procedures`. The host controller runs the procedure with its Methods binding and returns `NodeResult.procedure_results`: ordered typed outputs (`scalar`, `double_matrix`, `int_vector`, `int64_vector`, `string_vector`) for the input sample IDs. Portable method IDs must match `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$` and output names `^[A-Za-z_][A-Za-z0-9_.]*$`. `int64_vector` values above 2^53-1 are canonical decimal strings, so JS and R keep them exactly. `ControllerManifest.terminal_procedures` admits procedures; plan validation refuses a non-admitted procedure before dispatch. `n4m_terminal_procedure_refs` derives the X-only generic procedures from a Methods manifest. Each REFIT result gets a lossless `result_fingerprint` (IEEE-754 bits with the sign of zero, raw UTF-8, ordered typed outputs), and the package binds it in `procedure_outputs` before its fingerprint is computed. The REFIT outcome of PyO3, the CLI, the C ABI and WASM adds a separate, fingerprinted, results-only `procedure_record`. It carries the declared recipe (effective plan with controller identities, training rows), the data identities and the result digests, and holds no fitted state. One core validator checks a record alone, against its package, and against the record of a cold re-fit. It is exposed as Python/WASM `validate_initial_full_refit_procedure_record_json`, the additive C symbol `dagml_initial_full_refit_procedure_record_validate_json` and CLI `validate-procedure-record`. The digests prove integrity relative to a trusted package or re-fit; they are not signatures. Replay records the selected results in `replay_outcome.procedure_results`. All new fields are omitted when empty, so existing packages, outcomes, tasks, results and fingerprints keep their bytes. The schemas and conformance packs change, so this is part of the minor 0.8.0.
- Allow model-free terminal procedures on raw input. A DSL `chart` step, which fits nothing, can declare `terminal_procedures` on its raw Data input `x`. A chart procedure observes raw input only: its input must be directly bound by a data binding and fed by no edge. The DSL compiler, plan validation (and so a package's effective plan) and the procedure-only classification refuse a chart fed by another node. A plan in which every node is a chart and at least one procedure is bound is procedure-only. Its initial full-refit package and record publish no prediction output, artifact or payload: the core refuses a chart controller that emits fitted state. Instead of `data_identities`, they bind `input_data_identities`, one replay `ReplayDataIdentity` per data binding. The relation and data content must be attested; the target proof is kept only when the envelope attests one and is never replaced by a sentinel. The two identity lists are exclusive, and every other plan keeps the strict training identity with a target proof. The record validators compare `input_data_identities`. A fit-free package also replays in PREDICT without hydration; this replay is a self-referenced recomputation on the cohort, not a scoring of the cohort against the REFIT input, and it equals the REFIT result bit for bit only when both row orders match. The new optional field is omitted when empty, so existing packages and records keep their bytes. `benchmarks/cross_binding/qualify_raw_procedures_python.py` in the Methods repository qualifies archived raw-input Methods `.n4a` diagnostics live; the shared procedure fixture gains a `procedure_only` section. Wire change: 0.7.x readers refuse a procedure-only package or record (`deny_unknown_fields`), so this ships in the minor 0.8.0; the workspace version stays 0.7.1 until that release.
- Bind explicit reference roles to model-free chart procedures. A chart terminal procedure can declare `role_inputs: {"target_domain": "<port>"}`, naming a second raw Data input of the chart that is directly bound and fed by no edge; `target_domain` (Methods `X_target`) is the only routable role, and other roles, model procedures and a role port equal to the input port are refused at compile time. `ControllerManifest.terminal_procedure_roles` admits each procedure with its roles (`required`/`optional`); planning refuses an unadmitted role or an unbound required role, and `n4m_terminal_procedure_role_refs` derives the candidates from a Methods manifest. The PyO3 REFIT (`execute_phase_in_process(..., procedure_references_json=...)`) takes each reference population by requirement key: its own attested envelope and ordered sample IDs, distinct from the primary input and disjoint from the procedure rows by sample and origin. The chart task receives the reference rows on `data:<port>` and `role_inputs`; the host returns `role_sample_ids`. Results record `role_inputs` and `role_sample_ids` in their `result_fingerprint`; package and record add `procedure_references` and one input identity per binding. PREDICT replay (`replay_initial_full_refit_in_process(..., procedure_references=...)`) re-binds the recorded reference unchanged and scores the cohort against it, never pooled. The reference Python host admits LOF novelty, PCA reference QC and spectral reference QC, and excludes the row-paired `transfer_metrics`. `benchmarks/cross_binding/qualify_reference_procedures_python.py` in the Methods repository qualifies five archived `target_domain` Methods cases live, and the shared procedure fixture gains a `procedure_reference` section. The CLI process REFIT, C ABI, WASM and the R, Octave and WASM hosts do not bind references yet. All new fields are omitted when empty, so X-only bytes and fingerprints are unchanged; the wire and schema change ships in the minor 0.8.0.
- Run model-free terminal Methods procedures in the R and Octave host adapters. A `chart` controller manifest selects a procedure profile in `examples/adapters/octave_methods_roles_adapter.m` and `examples/adapters/r_methods_multimodal_adapter.R`: one SHA-256-bound binary64 source joined by sample ID, `NodeTask.terminal_procedures` answered with typed `NodeResult.procedure_results` in native order, no fit, artifact, prediction or target, and a `controller_version` read from the loaded Methods library. The R profile takes its typed results from the Methods R package (see the next entry). The Octave profile re-reads parameter numbers with the C parser and writes its own doubles, because Octave 10.3 `jsondecode` is not correctly rounded and `jsonencode` loses `-0`, tiny and huge values. `benchmarks/cross_binding/qualify_procedure_hosts_r_octave.py` in the Methods repository reruns the archived Python raw-input bundles in both hosts and requires the same `result_fingerprint` and `input_data_identities`, a cold results-only re-execution, a fit-free PREDICT replay and host refusals. Existing model profiles are unchanged.
- The R procedure profile of `examples/adapters/r_methods_multimodal_adapter.R` now takes its typed results from the Methods R package's own `n4m_run_typed()` (Methods 7381cf8e: native kind, shape and exact int64 text through the existing generic result C API) and its runtime identity from `n4m_version()`, `n4m_abi_version()` and `n4m_git_revision()`. The temporary transport `examples/adapters/r_methods_procedure_typed.c` and the `procedure_library` configuration key are removed; a Methods R package without `n4m_run_typed` is refused at start. JSON parameters reach Methods with their decoded R storage (arrays as doubles) and are not coerced; unknown names are refused before partial matching. `benchmarks/cross_binding/qualify_procedure_hosts_r_octave.py` in the Methods repository drops `--r-procedure-library` and gains an optional `--r-untyped-library` refusal control. Results, fingerprints and `controller_version` are unchanged.
- Run model-free terminal Methods procedures in WASM. The optional staged host `dag-ml-wasm/n4m-procedure-chart` (`N4mWasmProcedureChartController`) is the R/Octave chart profile for the synchronous `js_invoke` callback. It takes a loaded `@nirs4all/methods` module, the SHA-256 of its `n4m.wasm` and one raw `Float64Array` source joined by sample ID. It returns typed native results (from the Methods JS owner reader `NativeProcedure.runTyped()`, with `-0.0`, non-finite tokens and exact int64 text), a passthrough `x_out` handle and no fit, artifact, prediction or target. Its `controller_version` names the loaded WASM module. It refuses the same tasks as the R and Octave hosts and refuses an uncoerced parameter type. A lineage id beyond 128 bytes becomes its digest. Two additive WASM entry points keep owner texts exact, because JavaScript retypes `0.0` as `0`: `build_explicit_phase_plan_json` plans the exact DSL text through the new core `build_explicit_phase_plan` (shared with the PyO3 in-process phase, same plan id, training cohort, checks and messages), and the `execute_initial_full_refit_json` outcome adds `procedure_record_json`, the exact record text. `scripts/test_wasm_n4m_procedure_chart.mjs` checks the host with real Methods WASM on the typed fixture `examples/fixtures/training/explicit_phase_chart_recipe.v1.json`. Existing outputs, fingerprints and exports are unchanged; part of the minor 0.8.0.
- The Octave Methods role adapter can append Methods training sample augmentations. An `N4mRolePipeline` operator can declare closed `sample_augmentations`: `methodId`, exact `params` with an explicit `seed`, `variation_scope` `batch` or `sample` (`seed + i` per row), `count` 1, `selection` `"all"`, and `axis`. With `axis`, the declared `feature_axis` is passed in `nm`. In `FIT_CV` and `REFIT` the controller runs each augmenter through the public `n4m.procedure` binding on the fitting rows only. It appends rows named `<origin>::augmentation:<k>` that inherit their origin's targets, and fits the learner on both. Validation rows, predictions, PREDICT and data outputs never include generated rows. Methods refuses invalid parameters, missing or unused axes, and target-mixing augmenters such as Mixup. The lifecycle audit records each draw (origins, generated IDs, seeds, the exact declaration, the input digest and the generated rows as an exact binary64 sidecar). The following `fit` entry digests the combined matrix and targets. Generated rows stay local to the controller: DAG-ML and DMD do not register them. Operators without the key are unchanged.
- The Octave Methods role adapter can run a supervised two-parent Methods mixture (Mixup, LocalMixup) in `REFIT`. A `sample_augmentations` declaration with the new optional `"targets": "mixed"` key must be the only declaration of its operator, with `variation_scope` `batch`, `count` 1, `selection` `"all"`, no axis and an explicit seed. The controller makes one public `n4m.procedure` call with the training targets and `return_lineage`. Each generated row `<origin>::augmentation:1` keeps its origin as primary parent and the Methods partner row as second parent, including a row drawn as its own partner. It takes the Methods primary weight and mixed target, and the learner fits the training rows then the mixed rows with their mixed targets. The audit adds the partner IDs and indices and exact binary64 sidecars of the mixed targets and primary weights. `FIT_CV` is refused before any draw, because no multi-origin scheduler proves fold-local parents. A declared classification is also refused. Declarations without `targets`, or with `"targets": "inherited"`, are unchanged. No Rust, schema, wire or ABI change.
- Fix two Octave Methods role-adapter gaps found by `dag-ml-cli run-process-dsl-cv-refit-replay`. `describe` now declares `portable_artifact_bridge_v1`, the capability the CLI requires to export the RAW REFIT artifact; the earlier `portable_artifact_payloads_v1` name was not recognized. A PREDICT view with `sample_ids: null`, as sent by the CLI in-session replay, now selects every row of the named source in source order, as the R and Python adapters do. Fitting views must still list their rows.
- The Octave Methods role adapter can run a declared classification: `prepare_octave(..., classification={"class_labels": [...], "prediction_ports": [...]})`. Targets are one column of explicit class ids `0..k-1`, passed unchanged as the Methods `labels` fit input; the fitted or imported `classes()` must be exactly `0..k-1`. The scored `oof` port carries the `predictLabels` class ids, and each declared `probabilities` or `decision_scores` port carries `k` Methods columns named `<target>:<label>` in vocabulary order, with an explicit `producer_port`. The RAW wrapper `dagml.methods.classification.v1` binds the ordered `class_labels`, and hydration refuses another order. The R SDK controller implements the same contract. An initial full-refit replay carries only `oof`, and Archive V2 refuses the classification wrapper. Regressors keep the unchanged path and wrapper; no Rust, schema or ABI change.
- The Octave Methods role adapter exposes the Methods transformer-chain output through this contract, with exact binary64 host export and release. This replaces the earlier `transform_output` audit sidecar.
- The Octave Methods role adapter can declare the spectral axis of one source with `prepare_octave(..., feature_axis=...)`. The axis is an exact binary64 sidecar with an explicit unit and an explicit `fit_input` flag. The typed transform output then carries the axis and unit that Methods states for each fitted or hydrated step, read with `RolePipeline.stepFitResult`. A step that publishes no axis and is not column aligned is refused, as are a fit axis that differs bit for bit and a Methods library from before the coordinate contract. A step that takes the axis input must state its fit axis, and that axis's unit must come from the state (`fit_axis_unit`) or from this controller's own fit. A restored resampler or splice therefore refuses its typed cold output: neither the state nor the wrapper records the calibration unit. Its untyped replay is unchanged. Outputs without the declaration are unchanged.

## 0.7.1 - 2026-12-04

- Preserve the Methods 1.5 peer for ordinary WASM controller imports and use the explicit Ridge grid capability when supplied by the host.
- Validate text at the new WASM selection entry points before parsing recipes or calling a host.
- Include the nested stack guide in the documentation and correct the optional Methods test setup.

## 0.7.0 - 2026-12-04

- Add typed staged candidate selection with fold-set identity, per-category quotas, exact rescoring, and a final refit. The explicit Methods AOM recipes use this coordinator across C, Rust, Python, processes and WASM.
- Add nested stack selection with fit-scoped candidate grids, separate out-of-fold and final refits, and ordered joint-response output. Methods continues to own each estimator and affine export.
- Add executable host examples for the new profiles, including native Methods 1.6 supplied explicitly to the qualification bridge. The existing packaged Methods integration keeps its declared compatibility series.

## 0.6.0 - 2026-12-02

- Extend named input admission for opaque, provider-attested modalities. Keep the existing dense profile and its refusals. Data providers supply views and controllers implement the operators.
- Publish native score ranking descriptors with explicit report-only metrics and aliases, available from the Rust facade and the `score-metrics` CLI command.
- Share variant score labeling across hosts and index experimental-unit and source-availability lookups. Preserve scientific result identity and existing C vtables.
- Ship the passive JavaScript artifact inspector as `dag-ml-wasm/artifact-inspector`. It projects stored DAG content and preserves wide integer tokens for display.
- Qualify shared contracts against DMD 0.3.0 and retain the Methods 1.5 series. Update contributor, binding, workspace and research documentation.
- Include Windows Rscript launch, portable provenance filenames, explicit Windows fit-deadline diagnostics, and the patched Parquet 60.2 results writer from post-0.5.0 main.

## 0.5.0 - 2026-11-19

- Qualify the Methods 1.5 series: Rust consumers use the published `n4m` 0.5
  series, the optional Python `multimodal` extra requires
  `nirs4all-methods>=1.5.0,<1.6`, and packaged WASM host adapters declare the
  optional npm peer `@nirs4all/methods~1.5.0`.
- This is a numerical compatibility change from the previously qualified
  Methods 1.3 series: Methods 1.4 corrected near-constant-column autoscaling
  used by native role pipelines, including StandardScale and Ridge. Advancing
  the tested runtime cohort therefore requires a DAG-ML minor release even
  though its orchestration, public function signatures, schema and ABI symbols
  are unchanged.
  Existing scientific fixtures, declared algorithms and tolerances are retained.
- The native `methods-optimizer` runtime and portable-profile admission now
  require Methods ABI 2.24, matching the `n4m` 0.5 binding. Older ABI 2.22/2.23
  runtimes are explicitly refused; historical model artifact reader minima
  remain independent and unchanged.
- Methods 1.5 separately corrects Preflight PCA diagnostic score entry points;
  DAG-ML's native and multimodal PCA controllers use generic estimator roles
  instead and do not call those diagnostic entry points.
- Qualify shared contracts against DMD 0.2.17. W1/D4 release-byte receipts
  follow the package-version metadata; scientific fixture bytes are unchanged.

## 0.4.5 - Unreleased

- Add an opt-in classification mode to `N4mWasmSourceController`
  (`task: "classification"`, ordered `classLabels`). Heads must be Methods
  classifiers; nodes emit scored class ids on `oof` and vocabulary-ordered
  `predict_proba` rows on the auxiliary `probabilities` port; fits whose
  `classes()` differ from the declared vocabulary, y-supervised source steps and
  label inputs to a classification meta-model are refused. Classification
  payloads add `task` and `class_labels`. Regression mode, its payloads and
  outputs are unchanged (byte-identical outcomes, packages and replays).
- Regression mode now refuses a classifier-only Methods head (it previously
  fitted a classifier on continuous targets); valid regression recipes are
  unaffected. Consumers using `merge.source_ports` need dag-ml >= 0.4.5: older
  versions ignore the field and would merge the primary `oof` port.
- Pipeline DSL `merge` steps accept `source_ports` (as `merge_model` does) to
  consume a non-primary prediction port of a pending source; absent overrides
  keep the primary `oof` edges and the existing graph bytes.
- New native merge mode `fusion_proba_mean_label`: the renormalized mean of the
  branches' probability rows is emitted on the auxiliary `probabilities` port
  and its argmax column (lowest column on ties) as a scored class-id
  `prediction`, scored against the branches' label truth, so mean late fusion
  can be a `class_label` training output. Existing merge modes are unchanged.
  Purely additive: no schema, ABI or wire-format change.

## 0.4.4 - Unreleased

- Error messages no longer use the word "preflight", which users read as the
  separate nirs4all-preflight library. The native Methods HPO refusals now
  read "native Methods HPO availability check failed before data access" and
  "native Methods HPO lacks its validated descriptor"; internal invariant
  messages that a WASM panic could surface say "validated" instead of
  "preflighted". Messages only: identifiers, API names, schema fields, error
  codes and fixture keys are unchanged. No schema, ABI or wire format changes.

## 0.4.3 - Unreleased

- Accept multimodal classifier states written by Methods ABI 2.22 and later
  (nirs4all-methods 1.3.15+), whose nested `standard_scale` state records the
  integer `ddof`. The bounded N4MC validator accepted only
  `{with_mean, with_std}`, so the portable export of every multimodal
  classifier that scales a source failed with "classifier learned state differs
  from its signed recipe". The closed `standard_scaler` and `column_transformer`
  recipes sign population scaling: the validator accepts the two-parameter set
  from writers up to ABI 2.22 and `{with_mean, with_std, ddof=0}` from ABI 2.22
  on, and refuses any other `ddof`, a non-integer `ddof` or a set inconsistent
  with its writer ABI with a message naming the disagreement. Genuine Methods
  1.3.14, 1.3.15 and 1.3.18 states are retained as fixtures. No schema, ABI or
  wire format changes.
- The nirs4all-compat lowerer no longer drops a named branch silently. In
  `{"branch": {name: steps, ...}}` every key is a branch, including `mode`,
  `selector` and `metadata`, which were discarded: a source called `metadata`
  now keeps its branch. Lowering refuses, with the offending path, an
  option-shaped (non-list) value under those three names, a non-array
  `branches`, and a `branches` list mixed with named branches, whose siblings
  were discarded. Step options stay beside `branch`; other recipes lower
  unchanged.
- Align the independent Python classifier-state validator with the Rust one:
  writer-ABI minima instead of an exact ABI 2.17.0 writer, N4MM format 3 and
  the `ddof` rule above. Update binding tests that had drifted from the
  owner: the always-derived `controller:n4m.feature_join` spec and the
  terminal-predict owner-authority test, which now alters the source relation
  key as documented in `TRAINING_CONTRACTS`.
- Declare `n4m` at minor granularity (`0.4`) and the optional
  `nirs4all-methods` Python peer as `>=1.3,<2` (ADR-29); exact qualified
  versions stay in the lockfiles. The training-fixture byte-identity test
  excludes the recorded host-HPO capture. `cargo audit --deny unsound` fails
  on vulnerabilities and unsound advisories only; informational advisories
  such as the chrono `RUSTSEC-2026-0543` notice are reported without blocking.

## 0.4.0 - Unreleased

- Rename CLI ingress fixtures and generated test wrappers to avoid shadowing
  Python's standard-library `operator` module during adapter startup.

- Retire the obsolete local-machine qualification receipt as a publication
  prerequisite across Rust, Python, npm and immutable recovery. Its 0.3.44
  policy, receipt, verifier and logs remain historical evidence. Proportionate
  release qualification reuses accepted scientific work instead of rebuilding
  the old 58-command machine campaign: pooled DAG 921 / Core 108 suites and the
  accepted class, graph, augmentation, combination, E1 and F1 WORK evidence.
  Earlier gates used registry n4m 0.4.1 with the qualified ABI 2.22 library;
  F1 first qualified the selected ABI-22 binding source. Reusable release CI
  retains build, contract, ABI, packaging and smoke checks; it does not run
  `cargo test --workspace` or full Methods science and does not establish
  universal platform or historical performance coverage. Current extracted
  package qualification records its actual pass/skip counts separately.
- Move the Python macOS arm64 release wheel runner from retired `macos-14`
  to `macos-15`; other workflow toolchain/action versions are unchanged.

- Correct the opt-in `regression_report.population_rmse_ratios.v1` diagnostics:
  omit undefined constant-target R² and zero-RMSE ratios, retaining explicit
  reasons in optional owner report fields. RMSE selection, legacy report bytes
  and built-in R² remain unchanged; ScoreSet V1/V2 schemas gain additive fields.

- Breaking: `GroupKFoldSpec::split_with_target_missing` now takes explicit candidate
  `samples` before `sample_groups`; WASM `group_kfold_split_json` likewise takes
  `sample_ids_json` before `sample_groups_json`. Target-missing candidates need no
  group; any real groups supplied for them are ignored. Observed candidates still
  require groups, and group keys outside the candidate universe are refused.
- Replace public physical archive builders/validation with native artifact facets
  and selected native closures; Core owns the V1 byte container. Portable owner
  package schemas, fitted-state formats and recipe versions are unchanged.
- Remove the C exports `dagml_archive_v2_native_portable_payloads_json` and
  `dagml_archive_v3_native_refit_payloads_json`, plus the corresponding physical
  Python/WASM exports. Vtable/layout versions remain unchanged.
- Make the CLI development binding floor explicit at Rust n4m 0.4.1; Methods
  ABI 2.20 and the isolated historical oracle pins are unchanged.
- WASM: render a JavaScript `Error` from a host callback as `name: message`,
  without reading its `stack` (single-file builds put megabyte `data:` WASM
  URLs in stack frames). Other values render as before. New failed-trial
  checkpoints from an Error get a new fingerprint; stored ones are unchanged.

## 0.3.44 - 2026-11-02

- Declare target-missing samples outside the CV universe with `FoldSet.target_missing_sample_ids` (omitted when empty, so existing fold sets keep their bytes and fingerprints). These samples never train in FIT_CV or REFIT, are never validated, scored or used by SELECT, and stay eligible for PREDICT.
- Add `split_with_target_missing` to the native KFold, StratifiedKFold and GroupKFold splitters, plus `FoldSet::exclude_target_missing` for host-supplied fold sets; the WASM splitters take an optional target-missing id list, and `exclude_target_missing_json` is exported.
- Refuse unknown ids, all-missing universes, too few observed samples or groups, and folds left without validation or training samples with the structured `validation/target_missing_exclusion` error (code `0x0000_0006`).
- Enforce the declaration at result admission: a controller result that carries a target-missing sample in a train, train-pool or validation prediction, an aggregated or classification-probability block, an observation prediction, or a regression scoring target is refused (`scored_result`) before anything is stored or scored, whether or not the task had a data view. Observation rows and group/target units are resolved through the coordinator relations (groups follow the active grouping policy: the statistical relation-metadata key, else `group_id`); a scored unit without attested members, or made only of target-missing samples, is refused; group/target-level scoring of test or final predictions is refused while a declaration exists. An external-test (scored) predict cohort may not contain a declared sample on any view path; it is predicted through an inference cohort. Only test and final predictions may carry them.
- Carry the declaration into every nested inner fold set and the partitioned stacking REFIT folds, require Methods fold-HPO study folds to carry the root declaration (listed in `methods_hpo_fold_state.v1.schema.json`), give `NestedSelectionRequest` an optional `target_missing_sample_ids` (outer and inner folds are built over the target-observed samples), refuse plans whose fitting nodes combine a declaration with an all-observations fit view, and refuse unbounded (fold-less) training or validation views while a declaration exists.
- List the optional `partition_mode`, `train_exclusion` and `target_missing_sample_ids` fold set fields in the `campaign_spec`, `execution_plan` and `node_task` schemas. dag-ml-data 0.2.16 mirrors them; the shared `fold_set_target_missing_resampled.json` fixture pins the fingerprint parity in both repositories.

## 0.3.43 - 2026-10-29

- Score and select learned classification target domains natively per fold with a
  comparable macrofold summary, strict candidate-domain checks, and captured
  refit replay; preserve the stable fixed-domain path.
- Admit native Methods N4MM format 3 with ABI 2.20 and the published n4m 0.4.1
  binding; retain historical artifact readers as isolated qualification tools.
- Require the registry-backed dependency closure and exclude generated native
  Python extensions from source commits.


## 0.3.42 - 2026-10-20

- Add `nested_selection` (`execute_nested_selection`): nested grouped selection over a declared, finite candidate list for one single-target regression node. The coordinator first builds every fold set: the outer `GroupKFoldSpec` set, and one `GroupKFold` inner set inside each outer training pool. Only then does it call a controller.
  - It runs the FIT_CV of every candidate on the inner folds through the ordinary scheduler. It selects with `select_candidate` on pooled inner-OOF MSE, RMSE or MAE; ties go to the smallest candidate ID.
  - It refits the selected candidate on the outer training pool through a one-fold resampled FIT_CV, which predicts only that fold's validation rows.
  - The outcome returns the fold sets, per-scope candidate scores and decisions, one OOF row per sample with its target, and the pooled MSE, RMSE and MAE. Every metric that decides the selection or summarizes the OOF comes from a `NestedSelectionMetrics` provider (`execute_nested_selection_with_metrics`). DAG-ML keeps the plans, the comparison and the tie rule; `execute_nested_selection` uses the DAG-ML metric registry (`BuiltinNestedSelectionMetrics`).
  - Version 1 refuses masked (unobserved) references with `require_complete_targets`. Errors keep their taxonomy variant and name the outer fold and candidate.
  - Requested by nirs4all-preflight (`validation_probe.v1`).
- WASM: `execute_nested_selection_json(request, trusted manifests, envelope, controller callback, metrics callback?)` runs the same coordinator with JavaScript controllers in the same worker, for example `N4mWasmRegressionController` over Methods `RolePipeline`. `scripts/test_wasm_nested_selection.mjs` covers it on the Node and web packages with real Methods fits. It checks grouped folds, inner views confined to the outer training pool, each outer prediction equal to a direct fit of the selected recipe (1e-12), invariance of a scope to its outer-validation targets, and refusal before any controller call.
- Native tests use the Methods role controllers. They check that inner views never leave the outer training pool, that targets are carried through, that outer-validation targets cannot change their scope, that infeasible plans are refused before any data request, and that masked references are refused. No contract schema, C ABI or Python surface changes.
- Methods references move to v1.3.7 (`09495e52`, ABI 2.20): the WASM candidate workflow default ref and the local `methods-optimizer` integration helper documentation. The published `n4m` 0.4.0 Rust binding and the `multimodal` extra floor are unchanged.

## 0.3.41

- Reduce repeated built-in metric construction and validation during native scoring by reusing a validated immutable task.
- Preserve published metric fingerprints, public task/result checks, external-provider validation and refusal order.
- Add regression coverage for all seven built-in metric specifications and adversarial task/provider mutations.

## 0.3.40

- Reduce TCV1 canonicalization allocations for ASCII strings, borrowed values and object keys while preserving canonical bytes and validation.
- Stream stable JSON arrays and structures into one output buffer; preserve sorted map keys and serde JSON scalar encoding.
- Restore the output buffer after failed child serialization so custom serializers can recover and continue arrays, structs and enum variants.
- Share direct hexadecimal encoding across campaign, prediction and provenance hashes; preserve all hash bytes.
- Refresh the Python extension and current source-bound training/replay packs for this implementation.

## 0.3.37

- Preserve exact native u64 seed tokens in the Chrome Web Worker HPO smoke transport as in the Node workers.
- Keep pruning, OOF scoring and resume checks strict; retain the reviewed native implementations and external package versions.

## 0.3.36

- Repair the required Methods CLI Python dependency and R/Octave HPO wrapper smoke arguments.
- Preserve exact native u64 seed tokens in Node 20/22 WASM smoke and worker transports, keeping replay and pruning validation strict.
- Include the retained bug audit reports in documentation navigation and render local evidence paths without broken public links.
- Retain the reviewed 0.3.35 native implementations and published external dependencies; publish DAG-ML alone.

## 0.3.35

- Harden native validation, stable archive identities, replay alignment, resource bounds and HPO/lifecycle invariants covered by the DAG bug audit and re-audit regressions.
- Add the fixed native multimodal archive replay profile and preserve raw source contracts across Python, JS/WASM, R and Octave hosts.
- Bind native global and fold HPO resumes to the sealed immediate-parent package fingerprint without embedding recursive parent transport.
- Forward optional cohort authority through C data materialization callbacks while preserving the JSON emitted when it is absent.
- Refresh ABI/source conformance manifests for the reviewed source closure.
- Release DAG-ML alone; retain published external dependency versions and do not propagate the broader ADR-10 release train.

## 0.3.34

- Keep the verified Rust 1.85 runtime minimum and check the retained Core V2 oracle targets separately on Rust 1.88.
- Include the structural HPO/classification/Torch pages in the documentation navigation.
- Repair the named-input workspace fixtures and refresh the committed Python extension; preserve runtime contracts and scientific fixtures.
- Build the explicit Methods runtime from the qualified 1.3.2 source while retaining the published n4m 0.4.0 Rust binding.

## 0.3.33

- Coordinate typed multimodal regression/classification and learned late fusion with native grouped OOF, selection/refit and signed replay identities.
- Add bounded structural HPO, missing-source/partial-target masks, independent-unit influence/scoring and native GroupKFold browser exports.
- Preserve native HPO/phase-control identities across sorted JSON persistence; retain exact archive and resource validation.
- Require the released n4m 0.4.0 runtime binding; retain Core 0.4.0 only as the opaque V2 storage-test baseline.


All notable changes to `dag-ml` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Contract/wire-shape changes follow [ADR-02](docs/adr/ADR-02-schema-evolution-sla.md);
deprecations follow [ADR-14](docs/adr/ADR-14-deprecation-policy.md).

## [Unreleased]

### Fixed

- Use the published Core 0.4.3 archive test dependency in the extracted
  `dag-ml-core` package. Core 0.4.0 fails to compile against the currently
  resolved Data materialization request because it omits `predict_cohort`.
  Runtime dependencies and existing release tags remain unchanged.
- Keep extension freshness checks on the standalone PyO3 lockfile and runtime
  manifest tables. A dev-only dependency change rebuilds an identical binary;
  the guard no longer requires artificially changing that binary. Runtime
  dependency/source changes remain guarded, with dirty and committed tests.

## [0.3.32] - 2026-09-30

Release 0.3.31 was blocked before publication by a stale ABI snapshot package
version. This patch aligns that metadata; the C ABI header bytes are unchanged.

## [0.3.31] - 2026-09-30 (unpublished)

### Added

- Scheduler-selected provider views with stable identities and native campaign
  seeds, attested read receipts and fit witnesses, and generated CV/refit views
  for model and fitted-transform nodes through the Python in-process bridge.
- Sequential and candidate-local parallel host HPO with generated-view evidence,
  checkpointed trials and archive replay using the recorded fitted states.
- Durable native N4M host HPO CLI adapter and a Methods JS optimizer bridge for
  packaged ESM WASM; R and Octave host oracles are qualified separately.

### Fixed

- Keep next-patch development wheels distinct from published distributions while
  accepting checked-in candidates and keeping preparation tests release-safe.
- Refresh the committed Python extension and W1/D4 source-bound training packs.

## [0.3.30] - 2026-09-27

### Added

- `FoldSet.train_exclusion`: `relations` (default, unchanged) or `fold_local`,
  the fold-local train exclusion authority for FIT_CV requested by the nirs4all
  re-audit (R01). Under `fold_local` the fold `train_sample_ids` are
  authoritative for FIT_CV: relation-excluded samples listed in a fold train
  are trained on in that fold (the fold-train view carries
  `include_excluded: true`), so a host can fit
  supervised sample filters inside each fold instead of on the whole train set.
  Validation views are unchanged and the relation `excluded` bit still removes
  samples from the REFIT cohort and every non-fold-train fit. Applies to the
  callback scheduler and the callback-free Methods lane alike; nested inner fold
  sets inherit the mode. The field is omitted at its default, so existing fold
  sets serialize byte-identically and keep their fingerprints.

## [0.3.29] - 2026-09-27

### Added

- Native in-process Methods role lane: `run_cv_refit_methods_in_process` is the
  callback-free twin of `run_cv_refit_in_process`. Every node runs through the
  native Methods controllers derived from the configured libn4m's manifest;
  the campaign compilation, envelope views, variant SELECT, FIT_CV/REFIT and
  scoring are unchanged. Hosts supply identity-keyed rows once (against a
  target-bound envelope) and receive the REFIT records with their raw N4ME
  states. No Python operator callback is installed.
- Native n4m classifier nodes: they fit on the integral class ids of their
  single target column, predict class ids (scored by accuracy,
  balanced-accuracy and F1) and attest class probabilities on the report-only
  `train`/`train_pool` CV surfaces when the method defines them.
- `register_methods_native_controllers` / `methods_native_controller_ids`: the
  single callback-free Methods controller set (Methods PLS, Ridge and the n4m
  role estimators) shared by every callback-free entry point.

### Changed

- Require the published `n4m` 0.3.0 binding and a Methods ABI 2.14 runtime
  (Methods v1.2.0) for the `methods-optimizer` feature, so one process links a
  single n4m instance alongside nirs4all-core. ABI 2.13 runtimes are refused
  at configuration; N4ME states written by ABI 2.13 remain loadable.
- n4m model nodes score the host model surfaces: `validation`, `train` and
  `train_pool` in FIT_CV and `final` in REFIT, each with its targets.
- `execute_methods_training`, the portable full refit and Package V2/V3
  replay accept n4m role controllers besides Methods PLS/Ridge; host
  controller fallback stays forbidden.
- The role controllers read method types from the native manifest JSON, so
  ABI 2.14's per-parameter `recorded` flag and optional (`null` default) seeds
  are accepted.
- `int` parameters accept whole-number floats (DAG-ML's numeric generators
  emit binary64 values such as `3.0`); fractional values are still refused.
- Native REFIT artifact ids include the variant
  (`artifact:n4m:<node>:<variant>:refit`), so top-k REFIT states cannot
  collide.

## [0.3.28] - 2026-09-27

### Added

- Derive one controller spec per n4m role from the native Methods manifest
  (Rust, Python and WASM) and add manifest templates for `exclude`, `split` and
  `augmentation` nodes.
- Execute n4m transformer, selector, regressor and sample-filter estimators
  natively through generic role controllers with portable N4ME artifacts and a
  content-bound native estimator descriptor.

### Changed

- Require the published `n4m` 0.2.0 binding and a Methods ABI 2.13 runtime
  (Methods v1.1.0) for the `methods-optimizer` feature; older `libn4m`
  runtimes are refused at configuration. The per-method N4MM PLS/Ridge lane
  and its Archive V2/V3 contracts are unchanged.
- Register the generic role controllers alongside the native PLS/Ridge
  controllers in the Methods runtime registration and callback-free replay.

## [0.3.27] - 2026-09-24

### Added

- Qualify native CV, stacking, residual and multi-output pipeline replay across
  Python, R, Octave, Node and browser WASM hosts.
- Support portable RDS and MAT artifact sidecars and weighted F1 classification
  scoring in the core.

### Fixed

- Preserve ordered merge sources, independent prediction ports, fold-scoped
  stacked learners and attested OOF coverage during training and replay.
- Keep JS refit packages exact across the WASM boundary and publish Methods
  HPO OOF averages only with attested scores.

## [0.3.26] - 2026-09-21

### Added

- Carry explicit CPU-thread and GPU-device resource requests through native
  training, CV, selection, refit, host-HPO, the Python binding and the CLI
  without letting the coordinator inspect host tensors.
- Add a validated data-provider bootstrap contract and Python façade, including
  strict scope, handle and fingerprint checks.
- Extend native metric coverage for classification, masked multi-output
  regression and provider-defined metrics, with identity-safe aggregation.
- Add resumable host-HPO checkpoints, cancellation/failure evidence and strict
  objective/binding validation before callbacks execute.

### Fixed

- Preserve requested resources across nested scheduler contexts and reject
  malformed task results, resume histories and data-provider outputs before
  committing runtime state.

## [0.3.25] - 2026-09-05

### Fixed

- Rebuild the committed Python extension after the final release manifests so
  source imports and wheel builds execute the same nested-CV runtime.

## [0.3.24] - 2026-09-05

### Fixed

- Keep Methods HPO campaign provenance stable across downstream JSON map
  feature unification, retaining published default-build identities and all
  strict resume checks.
- Serialize concurrent native Results V2 writers, refuse replacement atomically,
  publish the manifest last, and roll back this writer's files on I/O errors.
- Make all registry publications depend on the complete same-SHA CI gate;
  refresh source-attestation packs without regenerating scientific fixtures.
- Align the advertised workspace MSRV to Rust 1.85, already required by the
  locked cross-repository test dependencies, and qualify the locked graph.

### Added

- Candidate `dafb8b6` adds an archive-bound, identity-validated
  multi-target conformal presentation projection. It presents already
  calibrated point/interval blocks without recalculating calibration,
  quantiles, or joins in the host.
- Native Methods replay now accepts N4MM format 1 raw PLS and format 2
  `SNV(ddof=0) -> Savitzky-Golay(mode=interp) -> PLS` artifacts. Format 2
  requires the ABI 2.5 typed pipeline descriptor and is refused rather than
  delegated to a Python fallback when its signed semantics do not match.
- Release patch 0.3.23: the native results crate and Python facade can read and
  write validated result files while preserving physical sample identities.
  Native Methods HPO now reports each scheduler-owned validation fold as step
  `0..N-1`, stops a candidate immediately when the native pruner decides, and
  checkpoints/resumes only through the official opaque `N4MOPT` state. The
  progressive route refuses absent, empty, resampled, non-partitioning or
  nested fold topologies before creating a tuner session. The Archive V2
  integration test keeps its explicit registry-only
  `nirs4all_archive_core = "=0.3.22"`
  baseline; it is not a claim of qualification against the release-train Core.
  Native N4MM and N4MOPT references now carry capability-derived Methods ABI
  minima (PLS 2.0+, optimizer checkpoints 2.2+, imported-linear/Ridge 2.3+),
  retain a narrow historical PLS dual-read, and fail closed before native
  materialization when the payload minimum and runtime capability disagree.

- Release patch 0.3.21: Python hosts can execute the strict callback-free
  Methods CV → REFIT → terminal PREDICT facade for raw numeric arrays with
  explicit IDs, one numeric target, no-shuffle KFold PLS and a separate X-only
  cohort. It preflights identities and feature widths before native execution,
  permits only ephemeral internal CV OOF scoring, refuses external OOF use and
  unsupported transforms/generators/HPO/calibration/groups/metadata, and
  returns frozen native V2 result and receipt objects bound to the terminal
  run. This patch introduces no C ABI or JSON-schema delta.

- Release patch 0.3.20: Python hosts can execute a closed CV → REFIT → terminal
  PREDICT replay for a V2 identity-attested external cohort. The core seals the
  bundle receipt, reuses only REFIT artifacts, and refuses selector errors,
  V1/targetless cohorts, OOF-dependent graphs, and observation/aggregation
  output paths before a host callback executes. This is a dag-ml-only patch
  under ADR-10: it introduces no paired dag-ml-data contract or C ABI delta and
  consumes the already synchronized V2 envelope.

- Release patch 0.3.19: native Methods Ridge stacking now retains its nested
  OOF/refit evidence and replays the selected portable model without a stale
  runtime handle.

- Release patch 0.3.18: the serial runtime now executes leakage-safe nested
  stacking OOF campaigns natively, retaining inner and outer fold evidence as
  distinct scheduler-owned resources.

- Release patch 0.3.15: promote callback-free native Methods Package V3 refit replay into the public DAG-ML runtime boundary for Core and Studio hosts.

- Release patch 0.3.14: native global OOF scoring now reconstructs each
  semantic unit across every validation fold before invoking the selected
  reducer and metric. The coordinator therefore makes a single attested
  selection decision over global sample/group/target units rather than
  averaging per-fold scores.

- Release patch 0.3.13: Python hosts can validate and replay target-bound
  native full-refit Package V3 contracts without a host callback. The native
  coordinator retains the exact refit recipe, portable Methods artifact
  closure and conformal presentation evidence; ZIP persistence remains owned
  by `nirs4all-core`.

### Fixed

- Native HPO resume merges the checkpoint's completed-trial prefix into the
  resumed evidence before validation and continuation. This preserves the
  official opaque `N4MOPT` state while preventing a valid completed prefix from
  being rejected or terminalized twice.
- Release patch 0.3.22: strict terminal Archive V2 persistence now emits a
  verified empty prediction-cache payload set when internal CV OOF evidence was
  intentionally discarded and the bundle and graph prove no external OOF
  requirement. It never invents nonempty OOF evidence or persists a terminal
  receipt; this is a dag-ml-only fix with no C ABI or JSON-schema delta.

- Release patch 0.3.17: conformal replay now verifies canonical independently
  rounded decimal endpoints while retaining the frozen report-only radius
  closure for historical evidence that does not carry point predictions.

- Release patch 0.3.16: TCV1 replay fingerprints now preserve their exact
  binary64 values across JSON serialization, including dynamic native Methods
  score values, so saved native packages reload and predict without a
  fingerprint drift.

- Release patch 0.3.9: target-free PREDICT replay retains the validated
  conformal intervals calibrated from the source training evidence.

- Release patch 0.3.8: conformal calibration fingerprints now stabilize their
  strict TCV1 float representation before signing, so native residuals remain
  self-validating after JSON serialization and replay.

- Release patch 0.3.7: the Python binding now exposes native conformal
  calibration attachment. The Rust coordinator derives and validates the full
  replay, cohort and provenance context; hosts supply only identity-keyed truth
  values and relationships.

- Release patch 0.3.6: the published Python Methods runtime now registers the
  native HPO controller alongside the PLS controller when an attested Methods
  HPO campaign requests it, preserving controller-owned scheduling, checkpoint
  and resume semantics.

- Release patch 0.3.5: public Python Methods PLS training and stateless native
  package replay now expose the portable runtime path without a host callback.

- Release patch 0.3.4: native training-loss role references are now attested
  in `TrainingRequest` and lowered into `ExecutionPlan` before FIT_CV/REFIT
  task construction.

- Release patch 0.3.3: Methods HPO now verifies the native runtime overlay
  before consulting host controller or provider state, preserving fail-closed
  behavior when native optimizer support is unavailable. This is a dag-ml-only
  hotfix; the pinned `dag-ml-data` contract is unchanged.

### Added

- ADR-20 and W0 JSON contracts for conformal calibration ownership,
  `ParameterPatch`, `OutputBinding`, `TrainingInfluenceManifest`, complete
  `TrainingOutcome`/`ReplayOutcome` payloads, and the existing execution-bundle
  and portable prediction-cache wire shapes.
- Canonical refit, no-refit, predict, class-probability, explain and conformal
  fixtures with TCV1 fingerprints, exact finite-sample rank/float-token
  goldens, leakage and stale-predictor refusals, and cross-contract semantic
  validation. The refit and no-refit fixtures retain a positive two-branch
  portable OOF cache, validated with an offline Draft 2020-12 registry and
  native-equivalent plan/requirement/cache/payload cross-links. Estimator
  validation now closes transitively over the predictor graph: selected variant
  leaf patches, per-node/per-fold FIT_CV lineage, per-node REFIT lineage,
  fit/selection influence, capability-driven artifacts and conformal predictor
  data/artifact bindings must agree exactly. This initial W0 fixture slice was
  contract-only; the same Unreleased line now also includes the native Rust
  conformal surface below.
- Native Rust split-conformal regression contracts and exact kernels for
  finite-sample ranks, marginal/joint calibration, tagged unbounded intervals,
  interval application and metrics. Public C, Python and WASM conformal
  bindings remain future work.
- Portable W0.6 contracts and positive/negative fixtures for four-role cohort
  manifests, identity-aligned conformal prediction blocks, conformal-specific
  metrics, domain assessments, explicit application decisions and three-mode
  robustness reports. They separate exchangeability assumptions, predictor
  state, calibrator state and coverage guarantees; bind recalibration to full
  calibration artifacts and disjoint identity closures; and require exact
  severity-zero/all-slice baselines, metric coordinates and provenance.
  Structural replacements now resolve against the baseline predictor closure
  and carry distinct plan, graph and selected-variant identities; recalibration
  diagnostics bind the exact scenario, binary64 severity and calibration input.
  The production point-only fixture uses label-free prediction-mean shift and
  explicitly carries no conformal evidence.
- Fixture-only numeric evidence now closes point predictions, interval
  midpoints, truth and conformal metrics one-to-one for marginal, joint and
  small-sample unbounded cases. Independent validators reconstruct empirical
  coverage, gap, mean/median width and Winkler score, and re-fingerprinted truth
  and translated-midpoint attacks fail at the intended numeric invariant. The
  resolved report matrix now contains 18 exact result/block/metric coordinates,
  while an additional valid structural case demonstrates explicit calibrator
  invalidation.
- Versioned conformal/robustness conformance pack with path-traversal refusal,
  sorted unique artifact paths, file-byte SHA-256 values and an omit-self TCV1
  checksum. The pack includes transitive calibration/output/influence
  contracts, exact rank and regression-metric reconstruction goldens, the
  independent Python semantic oracle, a frozen Philox4x32-10 counter oracle,
  and a locked isolated Rust oracle that proves TCV1 and restricted RFC
  8785/JCS remain distinct. CI runs the contract validator, conformal, RNG and
  cross-language Python suites, and the Rust oracle. The portable wire layer
  remains binding-neutral; native Rust conformal kernels now consume its
  semantics, while public C/Python/WASM conformal bindings are still pending.

## [0.2.0] - 2026-06-15

### Added
- `docs/adr/` — eighteen Phase-0 Architecture Decision Records fixing the
  contract for the nirs4all backend integration (compatibility ledger, schema
  evolution SLA, separation-branch semantics, tag/exclude masks, repetition-CV
  invariant, signal-type ownership, aggregation reducers, session persistence,
  docs stack, release train, error taxonomy, observability, process-adapter
  security, deprecation policy, GIL/async, artifact security, cutover/rollback,
  licensing). See `docs/adr/README.md`.
- `docs/adr/ADR-19-multisource-unit-vocabulary.md` (heterogeneous multi-source
  repetitions roadmap, phase D0) freezes the unit vocabulary
  (`physical_sample`, `source_sample`, `observation`, `combo`,
  `EntityUnitLevel`, `PredictionUnitId`, `ReductionPlan`, `RepresentationPlan`,
  `FitInfluencePolicy`), records that combos are relation-backed derived
  observations rather than a public `PredictionLevel`, gates the first-class
  public combo/source level behind a separate explicit public-contract
  decision, and adds the per-feature ADR-02 migration checklist. Vocabulary and
  ledger surfaced in `docs/COORDINATOR_SPEC.md`, `docs/ARCHITECTURE.md` and
  `docs/contracts/README.md`.
- Heterogeneous multi-source repetitions roadmap D1 extends coordinator
  relation records with `EntityUnitLevel`, optional unit/source/rep/combo
  provenance, component observation ids, sample influence weights, quality
  flags, deterministic relation fingerprinting, schema/conformance updates and
  an A=2/B=3/C=2 multisource fixture while keeping public prediction levels
  unchanged.
- Heterogeneous multi-source repetitions roadmap D2 adds optional unit-typed
  graph/DSL port metadata, relation edge contracts, broadcast/missingness edge
  policy fields and graph validation that rejects incompatible unit/alignment
  joins unless an explicit relation-backed adapter contract is declared.
- Heterogeneous multi-source repetitions roadmap D3 adds the optional
  `ReductionPlan` contract for reducer role/axis/unit/method metadata, exposes
  `robust_mean` and `exclude_outliers` reducer vocabulary, validates
  controller task/result plan echoes and supports relation-backed combo
  observation reductions to physical samples without adding public combo
  prediction levels.
- Heterogeneous multi-source repetitions roadmap D4 switches the default
  leakage split vocabulary to explicit `physical_sample`, adds optional OOF
  evaluation/refit/stacking selection contracts, and extends prediction-cache
  metadata with relation/reduction/evaluation lineage markers.
- Heterogeneous multi-source repetitions roadmap D5 adds optional
  `FitInfluencePolicy` contracts to model inputs and node tasks, explicit
  controller capabilities for sample weights/resampling/backend loss weights
  and missing masks, and node-result diagnostics so unsupported strict
  weighting fails while `auto` fallbacks are visible.
- Heterogeneous multi-source repetitions roadmap D6 adds representation and
  combination plan contracts for cartesian, sampled-cartesian, fixed-stack and
  padded/masked-stack data views, plus replay manifests and data-output
  provenance fields so hosts can materialize heterogeneous fusion views while
  the core validates only identities, fingerprints and policy metadata.
- Heterogeneous multi-source repetitions roadmap D7 adds representation
  compatibility reports for train/predict replay, explicit fallback severity
  and affected-count metadata, and bundle/data-output validation that rejects
  silent fixed-width, cartesian-count or late-fusion missingness mismatches.
- Heterogeneous multi-source repetitions roadmap D8 adds the final public
  surface audit and conformance-pack scenarios for A=2/B=3/C=2 multisource
  relations, sample-level late fusion, cartesian combo reduction, missing-source
  fallback, stacking OOF, invalid unit joins and row-vs-sample selection
  mismatch. The audit records that D1-D7 were additive JSON/Rust contract
  changes and did not add new C ABI, Python or WASM entry points.
- Heterogeneous multi-source repetitions roadmap D9 adds golden runtime
  fixtures for per-source aggregate, late fusion, full and sampled cartesian,
  fixed and padded/masked stack and combo-meta-post flows; runtime mock-run
  coverage through FitCv/OOF/Refit/Predict replay; and negative tests for
  relation replay drift, unit-join schema rejection, row-vs-sample selection,
  missing prediction-cache unit ids and missing fit-influence capability.
- Governance: `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `.github/` issue/PR templates, `CODEOWNERS`, `dependabot.yml`,
  `examples/README.md` audience matrix.
- Canonical `FoldSet` fingerprints exposed in Rust, Python and WASM bindings so
  OOF partitions can participate in replay and lineage checks.
- Shared `FoldSet` fixture and contract validation keep the canonical
  fingerprint byte-identical with `dag-ml-data` for the common JSON shape.
- Shared parity-oracle handoff manifest pins the first nirs4all-lite parity
  cases, fixtures, Python/WASM gates and invariants for the future consumer
  compatibility ledger.
- Python/WASM `contract_manifest_json()` exposes the versioned integration
  surface, supported contract ids, exported helper names and shared fixture
  digests for host/browser compatibility checks.
- ADR-11 structured error descriptors now expose stable `category`, `code`,
  `severity`, remediation hints and context in Rust, Python exception
  attributes, WASM error payloads and C ABI `DagMlError` refusals.
- Web-target WASM integration smoke composes `dag-ml` with sibling
  `dag-ml-data`, validates manifests/fold fingerprints, builds a coordinator
  data-plan envelope, compiles the nirs4all-compatible DSL fixture and builds a
  scheduler-ready execution plan.
- Python package facade now exposes validated contract wrappers
  (`PipelineDslSpec`, `GraphSpec`, `CampaignSpec`, `ControllerManifests`,
  `ExecutionPlan`, `FoldSet`) and typed compile/plan helpers on top of the
  stable JSON functions.
- Installed-wheel Python integration smoke composes `dag_ml` with
  `dag_ml_data` through the typed facades, builds a nirs4all-lite data-plan
  envelope, compiles the nirs4all-compatible DSL fixture and validates the
  resulting execution plan.
- Python wheel metadata smoke now validates built wheel name/version,
  `Requires-Python`, license files, `abi3` tag, native extension, stubs and
  `py.typed` before install smokes run.
- CI now gates Rust documentation with `RUSTDOCFLAGS="-D warnings" cargo doc`
  and runs a workspace package dry-run so publishability regressions fail
  before release.
- Sphinx/MyST documentation site scaffold (`docs/conf.py`, `docs/index.md`,
  `docs/installation.md`, `docs/requirements.txt`) now builds in CI with
  warnings denied, closing the ADR-09 local docs gate before hosted publishing.
- ADR-14 managed-debt lint (`scripts/check_deprecations.py`) now rejects
  unexplained production-path `TODO`/`FIXME` markers and unmanaged
  `#[deprecated]` attributes in CI.
- Public Rust doc coverage now has a ratcheted CI gate
  (`scripts/check_public_docs.py`), making the current docstring debt visible
  without claiming the final 95% target is complete.
- ADR-10 publish-plan check (`scripts/release/check_publish_plan.py`) validates
  workspace internal dependency pinning and runs `cargo publish --dry-run` for
  currently publishable root crates before release.
- CI now gates the declared Rust MSRV with `RUST_MSRV: "1.83.0"` and
  `cargo check --workspace --all-targets`.
- CI now gates Rust dependencies with pinned `cargo-audit` and
  `cargo audit --deny warnings`.
- Web-target WASM packages are packed with `wasm-pack pack` in CI after smoke
  loading, so npm tarball regressions are caught before release.
- WASM npm tarball dry-run metadata smoke validates package name/version,
  integrity, bundled-dependency absence and required published files for both
  local and cross-repo browser packages.
- WASM smokes now validate generated npm metadata (`package.json` name,
  version, JS entry, typings, packaged files and required TypeScript exports)
  against the Rust contract manifest.
- Release metadata validation now checks Cargo workspace inheritance, internal
  path-dependency versions, Python PEP 440 wheel version, `abi3-py311`, MSRV
  pins, MSRV-sensitive dependency pins, CI tool pins, required governance files
  and the Sphinx docs-site / managed-debt / publish-plan gates before release.
- Public C ABI header snapshot validation now locks `dag_ml.h` through a
  checked-in SHA-256 manifest so ABI changes are explicit in review.
- The shared conformance pack now requires the producer-side
  `dagmldata_coordinator_multi_target_arrow_json` symbol from `dag-ml-data`,
  so multi-output target export is an explicit integration capability.

### Fixed
- Workspace path dependencies now carry explicit SemVer requirements, so
  `cargo package --workspace --allow-dirty --no-verify` succeeds for all Rust
  crates instead of failing at publish packaging time.
- `crates/dag-ml-cli/tests/cli_contracts.rs` — formatting brought back under
  `cargo fmt --all --check` (the green gate now passes clean).
- Controller YAML parsing now uses `yaml_serde` instead of the RustSec-flagged
  `serde_yml/libyml` stack.

## [0.1.0-alpha.0] - 2026-05-29

Initial active core scaffold. Executable Rust crates with:

### Added
- **Graph** model + validation (acyclicity, port-kind contracts, parallel-level
  computation).
- **Plan** — `GraphPlan`, `CampaignSpec`, `ExecutionPlan`, `NodePlan`,
  `NodeTask`, `NodeResult`; variant enumeration, split invocation, phase
  schedules.
- **Runtime** — sequential and parallel schedulers (byte-for-byte identical
  outputs) over `(variant, fold)` scopes; `PredictionStore` joining OOF
  predictions by stable `sample_id`.
- **OOF / leakage safety** — `requires_oof` edge enforcement; train predictions
  refused as meta-model training features by default; identity-only fold
  assignments; augmentation-origin and group constraints.
- **Selection** — deterministic variant ranking from persisted OOF metrics.
- **Bundle / replay** — `ExecutionBundle` locking plan/data/artifact/controller
  fingerprints; file-backed artifact manifest and prediction-cache payloads
  with SHA-256 tamper detection.
- **Provenance** — W3C PROV, Workflow Run RO-Crate, and OpenLineage export
  derived from validated lineage.
- **Pipeline DSL compiler** — linear/branching/generation/augmentation; nirs4all
  JSON import.
- **C ABI** (`crates/dag-ml-capi`, `include/dag_ml.h`) — versioned controller,
  artifact-store, and prediction-cache vtables (v1/v2/v3 ownership lifecycle).
- **CLI** (`dag-ml-cli`) — graph/bundle/replay validation and smoke execution.
- 23 JSON Schemas in `docs/contracts/`, shared JSON-identical with
  `dag-ml-data` and validated by `scripts/validate_contracts.py`.

### Not yet implemented
- EXPLAIN phase executor (lineage/provenance export exists; per-node explain
  dispatch is scaffolded).
- Production host controllers beyond the sklearn / prospectr / mdatools
  references.
- Direct Python/YAML DSL frontends (JSON-only parser today).

[Unreleased]: https://github.com/GBeurier/dag-ml/compare/v0.3.30...HEAD
[0.3.30]: https://github.com/GBeurier/dag-ml/compare/v0.3.29...v0.3.30
[0.3.29]: https://github.com/GBeurier/dag-ml/compare/v0.3.28...v0.3.29
[0.3.28]: https://github.com/GBeurier/dag-ml/compare/v0.3.27...v0.3.28
[0.3.27]: https://github.com/GBeurier/dag-ml/compare/v0.3.26...v0.3.27
[0.3.26]: https://github.com/GBeurier/dag-ml/compare/v0.3.25...v0.3.26
[0.3.25]: https://github.com/GBeurier/dag-ml/compare/v0.3.24...v0.3.25
[0.3.24]: https://github.com/GBeurier/dag-ml/compare/v0.3.23...v0.3.24
[0.2.0]: https://github.com/GBeurier/dag-ml/releases/tag/v0.2.0
[0.1.0-alpha.0]: https://github.com/GBeurier/dag-ml/releases/tag/v0.1.0-alpha.0
