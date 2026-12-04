# Methods regression controllers for JavaScript

Version `0.3.34` includes these adapters. The older `dag-ml-wasm@0.3.32`
package does not include them.

The Node and browser npm builds expose these optional subpaths:

```js
import { N4mWasmRegressionController } from "dag-ml-wasm/n4m-controller";
import { N4mWasmSourceController } from "dag-ml-wasm/n4m-source-controller";
import { N4mWasmHostOptimizer } from "dag-ml-wasm/n4m-optimizer";
```

Install `@nirs4all/methods` separately when using these adapters. DAG-ML's base
WASM API continues to work without this optional peer. Initialize both WASM
modules before constructing a controller.

`N4mWasmSourceController` is the separate `source_composition.v1` profile for
ordered source preprocessing, structural multiblock fit inputs and raw+OOF hybrid
heads. Its operator is `N4mSourcePipeline`, carrying ordered
`sourceOps:[{source_id,steps:[{methodId,params}]}]`, independent `sourceSchemas`,
the head `steps`, and an explicit `hybrid` flag. Each node's entire parameter map
is `{source_composition_v1: completeOperatorRecipe}`; the controller validates
this immutable declaration and never passes it to numerical head params.
`resolveSource({sourceId,sampleIds,task})` returns exact ordered sample IDs,
source feature names and a finite Float64 matrix. Source chains fit on the native
training identities only; a hybrid uses the exact inner-OOF prediction cohort.
The native method manifest determines whether post-transform block widths are
passed through the `blocks` fit input. Refit artifacts retain every source chain
state, source layout/order and head state. Existing regression v1/v2 and closed
U07 artifact meanings are unchanged. This profile refuses additional FIT_CV
`:test` prediction streams; cancellation of synchronous fitting belongs to the
host's worker lifecycle.

Source transformers use individual generic Methods estimators, not a predictor
RolePipeline: `methodClass`, `NativeEstimator.fit`/`transform`/`toN4me`, and
`NativeEstimator.fromN4me` for replay. The head remains a RolePipeline. The
manifest admits optional multisource numeric `x` and `x_original` ports;
prediction-only meta heads bind neither, and hybrid heads bind `x_original`.

## Source-composition classification (0.4.5)

`new N4mWasmSourceController({..., task: "classification", classLabels})`
opts into classification; the default `task: "regression"` and its payloads are
unchanged. `classLabels` is the ordered vocabulary (at least two unique strings)
and class id `i` names `classLabels[i]`, as the IO categorical target gives them.
`resolveTargets` returns one column of class ids. Every head's terminal Methods
role must be `classifier` (regression refuses a classifier-only head); a source
or head pre-step whose manifest requires a continuous `y` is refused, and class
ids reach a transform only when its manifest requires `labels`. After every fit
and hydration the head's `classes()` must equal `0..k-1`: a fit scope missing a
class or a wrong vocabulary is refused, never padded or reordered. Use
stratified folds (`stratified_kfold_split_json`, inner
`{kind: "stratified_kfold", strata}`) so each fit scope sees each class.

Each node emits scored class ids on `oof` and, when the head declares native
`predict_proba` (`pls_logistic`, `pls_qda`), vocabulary-ordered distributions on
the auxiliary `probabilities` port with columns `<target>:<label>`. Declare it on
such nodes with `prediction_output_ports: ["probabilities"]`. `regression_targets`
carries the class ids. Bind training outputs as
`{port_name: "oof", prediction_kind: "class_label", class_labels: [classLabels]}`
(select with `balanced_accuracy`, `maximize`) and optionally
`{port_name: "probabilities", prediction_kind: "class_probability",
output_order: "target_major_class_minor"}` to replay distributions. Payloads add
`task` and `class_labels`; hydration requires both to match the controller.

A classification stacking meta-model (`merge_model`) must route each base node
through `source_ports: {<node>: "probabilities"}`; it admits only `k`-wide
probability rows and refuses label inputs. Mean late fusion uses the native merge
`{kind: "merge", merge_mode: "fusion_proba_mean_label", output_as: "predictions",
source_ports: {<node>: "probabilities"}}`: the renormalized mean distribution is
its auxiliary `probabilities` output and the scored `prediction` output is its
argmax column as a class id (ties take the lowest id). Bind
`port_name: "prediction"` as the `class_label` output.
`scripts/test_wasm_n4m_source_classification.mjs <package> <methods-dist>` runs
single-source, early-fusion, probability-stacking and mean-fusion classification
through FIT_CV, balanced-accuracy selection, REFIT and no-fit package replay, and
the refusals above.

When a native fixed fusion merge binds fitted-training Final predictions,
declare graph/DSL merge metadata `refit_prediction_partition: "final"`. This
explicit REFIT mode consumes only current-invocation branch results and requires
every branch to contribute; mean/probability fusion requires identical sample
cohorts. It never substitutes stale Final store blocks or labels training rows
as Test. Default REFIT external-Test fusion and PREDICT Final fusion keep their
existing semantics. Fitted-training Final output is descriptive; selection still
uses native OOF evidence and retained-test metrics require fresh package replay.

A recognized native reduction output carries no fitted artifact of its own.
Its portable predictor retains the complete upstream closure and the exact
artifacts of every REFIT state emitter. Export accepts that root only when the
reduction is stateless and its own closure contains fitted upstream artifacts.
Package validation and replay still require all upstream inference state;
native reduction runs again on the branches' new-cohort predictions. A custom
or stateful prediction join cannot use this exemption.

Source builds must run `node scripts/stage_wasm_host_adapters.mjs <package-dir>`
after `wasm-pack build` to add the public modules and package exports. The
non-publishing Methods candidate workflow qualifies both targets; the npm
release workflow stages the same modules in its web package. The base WASM
conformance workflow retains its pinned training-pack authority bytes.

The controller calls native Methods `RolePipeline` for fitting, preprocessing,
prediction and fitted-state export/import. DAG-ML owns fold scheduling, nested
OOF, score calculation, HPO trial state and selection. The host resolves numeric
feature and target buffers by the native task's ordered sample IDs. It does not
implement its own CV loop.

```js
await methods.loadModule();
const controller = new N4mWasmRegressionController({
  methods,
  // Bind the model operators from the compiled graph. NodePlan omits them.
  operators: { "model:ridge": { type: "n4m:models.regularized.ridge" } },
  resolveFeatures: ({ view }) => data.resolveNumericRows(view),
  resolveTargets: ({ sampleIds }) => data.resolveTargetRows(sampleIds),
  targetNames: ["y"],
  digest: sha256Sync,
});
const manifests = [controller.manifest(dagMl)];
const optimizer = new N4mWasmHostOptimizer({
  Optimizer: methods.Optimizer, dagMl,
  space: { alpha: { kind: "float", low: 0.05, high: 2 } },
  options: { sampler: "sobol", pruner: "none", metric: "rmse",
    direction: "minimize", seed: 7 },
  objective: { graphFingerprint, dataFingerprint, targetNode: "model:ridge" },
  persist: snapshot => storage.replaceAtomically(snapshot),
});
try {
  const result = JSON.parse(dagMl.host_hpo_search_json(
    planJson, JSON.stringify(manifests), envelopeJson, requestJson,
    optimizer.committedJson ?? undefined,
    controller.callback, optimizer.callback,
  ));
} finally {
  optimizer.close();
  controller.close();
}
```

`resolveFeatures` and `resolveTargets` return synchronously:
`{sampleIds, matrix: {data: Float64Array, rows, cols}, featureNames?}`. Matrices
are finite and row-major. IDs must exactly match the requested order; duplicate,
missing or reordered IDs fail before fit. Targets have one column per declared
target name. Feature names, when supplied, must match the feature width.

For multiple bindings, blocks are ordered by binding key after removing the
operational phase suffix, and joined by matching
sample identities. Meta-models use the native task's `prediction_inputs`: nested
validation OOF for fitting and outer validation predictions for evaluation.
Refit separates validation OOF fit rows from `:refit` prediction rows;
prediction consumes `:predict` rows with the same feature names used at fit.
The controller rejects training/validation overlap and outer predictions used
as training features. A native `N4mRolePipeline` operator may declare `steps`
with `{class, params}` or `{methodId, params}`; searched node parameters apply
to the last step. Native Methods validates the recipe.

`FIT_CV` models are disposed after evaluation. `REFIT` retains the fitted model
and exports native N4ME states with a SHA-256-attested JSON wrapper. `PREDICT`
uses the retained handle or a freshly hydrated artifact, without fitting.
`artifactPayload(id)` returns a copy. The synchronous portable callback supports
export, hydration and release under bridge schema 1. Payload hashes, node
identity, parameter fingerprint and target names are checked on import.
Retained and hydrated handles are bound to the exact artifact ID and content hash.
Supply a synchronous lowercase SHA-256 digest function for refit/replay; the
browser's asynchronous `crypto.subtle.digest` cannot be passed directly.

Persist the complete optimizer snapshot atomically: it contains the sealed
DAG-ML checkpoint and native N4MOPT bytes. Resume with the same objective,
search space, options and warm-start contract. `persist` returning a Promise is
rejected; asynchronous storage needs an asynchronous orchestration adapter.

## Qualification and current scope

`scripts/test_wasm_n4m_controller.mjs` checks actual Methods Ridge fitting in
22 cases: adversarial IDs, early refusal, artifact/handle binding, multiple
input ordering, OOF-only meta refit and fitted-state replay with no additional fit.
`scripts/smoke_wasm_multimodal_methods_hpo.mjs` runs four independent numeric
projections (NIR, image, series and metadata) and a meta-model, three group-held
outer folds, two inner folds, native Methods Sobol proposals, and exact
resumed/continuous trial equality. It also captures the selected NIR source
estimator in a native archive and checks automatic hydration, prediction and
release in a fresh controller with fit forbidden. It then uses the generic
native training runtime to capture all four source estimators and the OOF-trained
meta-model in a complete native-portable predictor package. Fresh-controller
replay checks five hydrations, five predictions and five releases without fit,
including release after an injected failure. Tampered package/request content,
untrusted manifests and a parallel WASM scheduler are refused before callbacks.
These numerical data are test fixtures. Their relation identity is computed by
the native WASM binding and compared with the frozen native Python receipt.

`scripts/qualify_multimodal_methods_hpo_python.py` replays the same recorded
proposals through native Python callbacks and compares all trial and per-fold
scores, then independently fits the selected source estimator and checks its
prediction against native archive replay. This isolates scheduler/operator
parity; it does not qualify a new Python optimizer. It also hydrates the exact
five-model WASM package in a separate Python process, checks held-out prediction
parity and release of every native state while fit is forbidden.
`scripts/qualify_multimodal_methods_nirs4all.py` checks the
public SDK's corresponding four-source `by_source` pipeline, archive export
and replay with `RolePipeline.fit` forbidden. The existing Python API is
`from n4m.roles import RolePipeline`, usable as `{"model": pipeline}` in
`nirs4all.run(..., engine="dag-ml")`.

This regression controller consumes already resolved numeric projections.
Raw N-D encoders, classification, generated-view consumption attestations,
custom losses, residual targets, additional FIT_CV test streams and nonuniform
fit influence are not qualified
by it. Specialized task requirements are refused. The complete JSON predictor
package is distinct from Core Archive V2 `.n4a`: that closed ZIP profile accepts
only plugin-free `n4m_model` artifacts, not this controller's RolePipeline codec.
Core `.n4a` transport of this complete recipe, raw N-D encoders and corresponding
R/Octave multimodal controllers remain separate backlog work.

## Native training and detached replay

The root WASM module exposes `training_data_identity_json`,
`sample_relation_set_fingerprint_json`, `sign_training_request_json` and
`execute_training_json`. The latter consumes a signed generic `TrainingRequest`,
an envelope map keyed by `node_id.input_name`, and sample relations. The core
derives training influence, executes CV/SELECT/REFIT and captures RAW bytes.
Require `scheduler.kind="sequential"`, `cv_artifacts="discard"`,
`fitted_artifacts="portable_required"`, and null memory/time limits. Outputs
include exact `training_outcome_json` and `portable_predictor_package_json`
strings: preserve those bytes because parsing and reserializing u64 numbers
in JavaScript can invalidate their seals.

For inference, `attach_predict_cohort_to_envelope_json` derives V2 cohort
evidence from independently identified rows, `sign_training_replay_request_json`
seals the output/envelope authorization, and `replay_training_package_json`
validates the package against caller-trusted manifests before executing native
replay. No fitted handles are supplied: RAW payloads hydrate and release for
this invocation only. Host resolvers still own actual feature buffers.

Python has the same native training/replay contracts through
`dag_ml.execute_training(..., artifact_callback=...)` and
`dag_ml.replay_loaded_predictor_package_json(..., artifact_callback=...)`.
Its bridge uses `export` (return byte values), `hydrate` (return `HandleRef`),
and `release` (return `None`). Existing calls without RAW artifacts keep the
optional callback default. RAW coverage, content hashes and sizes are checked
generically in the core, even when the native Methods feature is disabled.

## Nested grouped selection

`execute_nested_selection_json(requestJson, manifestsJson, envelopeJson, controller.callback, metrics?)` runs `dag_ml_core::execute_nested_selection_with_metrics` in the browser. The optional synchronous `metrics(name, payloadJson)` callback receives `mse`, `rmse` or `mae` with `{"y_true", "y_pred"}` and returns a finite nonnegative number; it computes every selection and pooled metric (for example through Methods `statsRegressionScores`). Without it, the DAG-ML metric registry is used. Plans, comparison and tie rule stay in DAG-ML. The request names a graph template, a campaign template with data bindings, the target model node, the finite candidate list (parameter patches of that node), the sample groups, the outer and inner `GroupKFold` counts and the selection metric. DAG-ML builds every fold set first, runs the inner FIT_CV of each candidate, selects from pooled inner OOF only, then fits the winner on each outer training pool and predicts only its validation rows. The controller resolves rows by the task's sample IDs, as for host HPO. The outcome carries the fold sets, candidate scores, decisions and one OOF row per sample. Masked references are refused in version 1. `scripts/test_wasm_nested_selection.mjs` qualifies it with Methods PLS.


`execute_nested_stack_selection_json(requestJson, manifestsJson, envelopeJson,
controller.callback, metrics?)` applies the same selection to multiple base
branches. Pass `outer_folds` as the shared declared calibration partition,
`branches` as the nested selection requests with distinct target model nodes,
and `meta_node` and `target_name` for the one-target meta fit. Each branch has
its own candidate grid and inner split policy. The outcome records its
per-outer-fold choices, OOF predictions and a separate winner chosen over the
full calibration partition for deployment. `calibration` contains the
sample-aligned base OOF columns and targets. Fit the selected base models on
the full calibration rows and fit the meta model on this OOF matrix. At
prediction time assemble final base outputs in the order reported by
`calibration.features.columns`.


`select_parameters_for_full_fit_json(requestJson, foldsJson, manifestsJson,
envelopeJson, controller.callback, metrics?)` tunes one estimator under a
declared fit-scope partition. To tune the meta model, resolve its features
against `calibration.features` by sample ID and use the same calibration
targets. This selection uses only the supplied OOF table and fit folds.

To fit the selected deployable stack in a browser or Node worker, import
`refitMethodsNestedStack` from the package's `n4m-controller` export. Pass the
request and outcome of `execute_nested_stack_selection_json`, a synchronous
resolver for full-cohort raw features by branch and sample ID, and the final
meta Methods steps. The helper refits each selected base on its full cohort,
fits the meta pipeline on the OOF calibration columns, and returns a model
with `predict(queryIds, resolveFeatures)` and `close()`. Each branch must be
one Methods role pipeline node and predict one target. The resolver must
return matrices in the supplied identity order. The returned model owns its
Methods pipelines until closed.

For an affine stack with one common raw feature axis, `exportAffine()`
returns the coefficients and intercept from Methods' native stack
compression procedure. Each stage must expose an affine map. Staged
prediction remains available when a branch consumes a distinct raw view.

`prepareLinearRidgeStackRequest` prepares the default base strengths for the
shared raw feature source using DAG-ML's ordered inner fold planner and
Methods' 50-point centered-trace procedure. Use `prepareLinearRidgeCandidates`
on the resulting OOF design for the meta strengths. The Node witness accepts
`--default-grid` and, additionally, `--wide` for near-square or wide fits.

With strict AOM views, declare `aom_pop.aom_chain_fixed_fit` for every
branch and its descriptor arrays. The default grid lowers to that native
estimator's `param`, preserving its zero-padded Savitzky–Golay operators and
Gaussian density normalization. `contiguous_stack_folds_json` supplies the
alias's default outer partition for individual samples when no folds were
declared. Run the Node witness with `--full-default-bank` for all ten default
views and `LinearRidgeStackRegressor()` defaults. `predictBase` returns
held-out columns in the same order used for meta training.

`execute_nested_response_stack_selection_json` takes explicit response
names for jointly fitted regressors. Pass those names as `responseNames`
to `refitMethodsNestedStack` so branch and meta output columns retain that
order. The full MomentStack WASM witness uses the same script for joint and
single responses, according to the supplied receipt.

The optimizer snapshot uses `dagml.n4m.wasm-hpo.v2` with `committed_json` and `prepared_json` raw checkpoint strings. Persist these strings unchanged and pass `committedJson` to resume. The `committed` and `prepared` getters are inspection views; do not reserialize them for persistence or recovery. Version 1 snapshots are not accepted.
Pruning dispatchers receive `{kind, task, fold_index}` and must pass the raw `task` member text to the worker exports, for example `strictJson(payload, "task")`, because parsing and re-stringifying changes float tokens and fails candidate validation.

## Versioned recipe parameter

Controller version `1.1.0` adds the `pipeline_steps.v1` recipe profile. Opt in
with `controllerVersion: "1.1.0"`; the constructor's default remains `1.0.0`.
An `N4mRolePipeline` node may carry reserved parameter `pipeline_steps_v1`, a
nonempty array of steps using exactly one nonempty `class` or `methodId` and
an optional `params` object. The key is consumed before scalar node parameters
are merged into the last model step, and never reaches Methods. Fixed
`operator.steps`, if also supplied, must equal the reserved recipe. Other
operators and controller versions refuse the reserved key. The exported
`N4M_PIPELINE_STEPS_PARAM`, `N4M_PIPELINE_STEPS_PROFILE` and
`N4M_PIPELINE_STEPS_CONTROLLER_VERSION` constants and `N4mPipelineStepsV1Params`
type describe this boundary.

The complete reserved value participates in the existing native node parameter
fingerprint. The effective steps, after scalar parameters merge, are exported
in `dagml.methods.regression.v2` payloads with `controller_version: "1.1.0"`
and `recipe_profile: "pipeline_steps.v1"`. Hydration refuses other versions or
profiles, checks the node/parameter binding and validates the saved steps;
PREDICT compares them with the effective planned recipe before prediction.
Legacy version `1.0.0` keeps its v1 payload contract. There is no implicit payload
migration or Methods fitted-state format change.

The [single resampled holdout bank](SINGLE_HOLDOUT_BANK.md) uses this parameter
for chain-recipe × component generation inside one native FIT_CV + SELECT call.
Its selected graph is refitted through the existing initial-full-refit API on
KS-train IDs only, preserving Methods' greedy order, then replayed. Numerical
parity for the named banks remains an integration measurement.
