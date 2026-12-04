# Changelog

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
