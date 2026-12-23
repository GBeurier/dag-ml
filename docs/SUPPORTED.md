# Supported operations

In 0.10, the coordinator validates fold membership and search evidence
for registered controllers. A nested stack trains its next stage on
identity-aligned out-of-fold predictions. A retained test row cannot
supply selection evidence. For terminal procedures, distinguish paired
inputs from disjoint reference populations. See the [state contract](contracts/README.md)
and [verification commands](https://github.com/GBeurier/dag-ml/blob/main/AGENT_OPERATIONS.md).

Read this matrix by operation and binding. A supported entry covers the
named route with its declared versions, profiles and controller capabilities.
Conformance entries exercise contracts with reference adapters or fixtures.
Experimental entries require the exact profiles described below. An em dash
indicates no standalone route documented here.

| Operation | Rust facade | C ABI | CLI | Python | JS/WASM | R | MATLAB/Octave |
|---|---|---|---|---|---|---|---|
| Validate graph, campaign and controller contracts | Supported | Supported | Supported | Supported | Supported | — | — |
| Compile serialized DSL and build a plan | Supported | Supported | Supported | Supported | Supported | Via CLI wrappers for named profiles | Via CLI for named profiles |
| Execute a validated plan with host controllers | Supported | Supported, vtables | Supported, JSONL | Supported, in-process | Supported, callbacks | Conformance, local phase callback | Conformance, MEX phase callback |
| Join OOF, score and select | Supported, typed evidence | Supported, typed helpers/runtime | Supported, named commands | Supported, native runtime | Supported, native runtime | Via named CLI campaign wrappers | Conformance, named adapter profiles |
| Export or inspect lineage and provenance | Supported | See shipped header | Supported, RO-Crate/PROV/OpenLineage export | See shipped facade | See shipped declarations | Via CLI | Via CLI |
| Execute CV → REFIT → PREDICT | Supported for admitted host/controller profiles | Supported for admitted profiles | Supported for admitted adapters | Supported for admitted profiles | Supported for admitted profiles | Via named CLI wrapper | Conformance, named adapter profiles |
| Cold replay | Supported for admitted native/host profiles | Supported for admitted contracts | Supported with exact host sidecars/handles | Supported for admitted native/host profiles | Supported for admitted profiles | Via CLI with host sidecars | Conformance, named adapter profiles |
| Native Results Parquet read/write | Supported, `dag-ml-results` | — | See CLI commands | Supported | — | — | — |
| EXPLAIN through host adapters | Experimental | Experimental | Experimental | Experimental | Experimental | — | — |

The source references are the [C ABI](ABI.md), [training contracts](TRAINING_CONTRACTS.md),
[replay contracts](TRAINING_REPLAY_CONTRACTS.md), [R guide](https://github.com/GBeurier/dag-ml/blob/main/docs/migration-nirs4all/R_BINDING_PARITY_AND_INTEROP.md)
and [Core](https://github.com/GBeurier/nirs4all-core). A binding that can
parse a contract or invoke a phase requires its own compatible data provider,
controller and artifact implementation to run an estimator.

## dag-ml-data Dependency

The current source integration targets the DAG-ML Data (DMD) 0.3 series.
CI resolves the exact peer in its contract-lockstep job, with a matching
branch when a paired contract change needs one. The paired validator checks
shared schemas and fixture bytes. The base integration includes:

- `CoordinatorDataPlanEnvelope` v1;
- `CoordinatorDataPlanEnvelope` v2 only for closed terminal PREDICT replay
  with an identity-attested `predict_cohort`;
- `FeatureFusionSelector` v1;
- `CoordinatorBranchView` v1;
- `FittedAdapterRef` v1 as a data-side replay/persistence contract;
- shared `FoldSet`, conformance pack and parity-oracle manifests.

The following `dag-ml-data` capabilities are required for release validation but
remain provider-specific at runtime:

- host-side execution of `branch_view` modes `by_metadata`, `by_tag` and
  `by_filter`;
- materialize/predict signal-type enforcement once `dag-ml` carries expected
  signal type through replay;
- production provider arenas beyond the in-memory conformance provider.

## Native result score links

With `manifest.score_links = "dag-ml.score-links.v1"`, every prediction
row carries a `score_links` object encoded in the Parquet UTF-8 column
of the same name. The keys match the displayed score roles (`train`,
`val`, `test`). Each value contains a `report` with the exact ScoreSet
key and a `purpose` of `measurement` or `model_selection`. For example,
the validation context displayed next to a final test prediction can be

```json
{"report":{"producer_node":"m","producer_port":"oof","variant_id":null,
"partition":"validation","fold_id":"avg","level":"sample"},"purpose":"model_selection"}
```

Resolve the complete key, retaining nulls. The row's fold label describes
its own prediction and may differ from the contextual report's fold.
The profile checks sample counts on array-backed primary measurements,
target order, producer identity and the exact displayed subset of metrics.
The publisher attests the pairing with its executed prediction blocks
and any selection role. Only validation reports may serve selection.
The profile neither recomputes scores nor establishes a selection decision.
Unlinked V2 directories omit both the manifest entry and the column.

## Narrow profiles

- The JSONL process adapter supports capability negotiation, timeouts, retries
  and worker pools. Task execution has no timeout by default.
  `--process-timeout-ms` sets a limit, with 0 disabling it. The sklearn and
  selected R operator adapters are conformance profiles.
- DAG-ML validates the trial prefix and prevents duplicate terminal transitions. [Core](https://github.com/GBeurier/nirs4all-core) owns native controllers, binary inspection and numerical execution.
- Provenance export and archive inspection validate evidence independently of
  execution. A fresh replay must also resolve controllers, feature views and
  fitted state for the requested operation.

### Comparing preprocessing branches

In the compatibility DSL, a duplication branch containing only transforms
can be followed by shared models and charts. For example, `[{"branch":[["SNV"],["MSC"]]},
{"model":"Ridge","params":{"alpha":1.5}}]` fits a separate Ridge producer
on each transformed output. CV, selection and refit see the same graph as
if each branch contained an explicit model. A model before the branch
remains independent. The [ordered example](../examples/pipeline_dsl_shared_branch_terminal.json)
uses a branch array to preserve declaration order. JSON object keys in the
compatibility DSL use canonical sorted order.

Use an explicit merge to combine features into one estimator. Put named
inputs, tuning and generation inside the individual branches. A shared
model cannot apply one explicit node ID to several producers. The
canonical DSL requires explicit consumer nodes for a feature-only branch.

### Ordered stacking model inputs

Set `metadata.stacking_features` to `ordered_v1` on a nested stacking
`merge_model`. A controller receives `NodeTask.stacking_features` alongside
the prediction inputs. Read the indicated delivery in its supplied order.

| Phase | Fit rows | Evaluation rows |
| --- | --- | --- |
| FIT_CV | `oof` from the parent's inner folds | `outer` from parent validation, optional `test` |
| REFIT | `oof` from the refit population | optional `refit` for the held-out test data |
| PREDICT | none | `predict` for the new cohort |

Each entry references a `key` in `prediction_inputs`. If present,
`row_indices` maps each row of the first source to its zero-based position
in this source. Apply it to all row-aligned fields, including masks and
presence. An omitted mapping preserves the original rows. An optional
zero-based `column` selects one column. Otherwise retain all columns.
The task does not repeat the prediction buffers.

Explicit DSL `sources` define column order. For named selection,
`metadata.stacking_branch_order` orders one selected candidate per declared
branch. Otherwise keys sort lexically before the delivery suffix is added.
Aggregation selectors define membership and reduction. Their declaration
order alone does not change the default key order. The optional
`metadata.stacking_column_projection` value
`binary_second_multiclass_first` selects column 1 for two-class inputs and
column 0 for wider inputs. Single-column predictions remain unchanged.
Masked inputs require all columns.

The scheduler rejects repeated or missing sample IDs, inconsistent source
schemas across deliveries, nonfinite values, invalid masks, and a test
sample in the fit population. A controller must consume the checked plan
when the recipe requests this profile. Keep the fitted feature schema
for replay and refuse incompatible inputs.

### Nested mixed feature joins

A duplication branch can set `metadata.retain_model_predictions` to keep
intermediate model outputs across later transforms. A mixed merge uses
`merge_mode: mixed`, `output_as: features`, `include_original_data: false`
and an ordered `metadata.feature_branches` list. Set
`metadata.stacking_oof_execution` to `nested_oof_v1` and
`metadata.prediction_feature_execution` to `native_oof_v1`. Each selector
names a branch, a metric and one of `best`, `{"top_k": k}` or `all`.
The `all` selector keeps every prediction in the branch's declared order.
It requires complete inner validation evidence for every producer, even
when `on_missing` is `warn`.

The scheduler ranks complete inner validation reports in each outer
training fold. The rank of a model comes from the mean of its fold scores,
not from one score over the pooled rows. Columns identify the rank slots
in selector order. The winning producers can differ between folds. At CV completion the scheduler
freezes the deployment producers from all inner reports for that variant.
REFIT uses their outer OOF predictions in that order. The Python and CLI
bundle paths retain the producer IDs in `mixed_columns` for replay.
With `on_missing: error` incomplete metric evidence fails selection.
With `warn` it excludes the affected candidate with a warning. Both policies
require all requested slots, complete OOF rows and matching sample identities
on the processed data ports. The host applies the fitted feature handles to
the requested identities and appends the blocks in port order.

## Version and signature changes

Package releases, C ABI layouts, recipe languages and persisted schemas have
independent versions. Update the corresponding signature snapshot and
contract evidence for public changes. Test affected consumers and retain the
documented readers and refusals for older payloads. An unsupported replay
schema version is refused before executing the replay.

## Rust compiler support

The pure control runtime, C ABI, Arrow IPC, WASM and validation CLI support Rust
1.85. Results storage/reading and its Python binding require Rust 1.88 to use
Arrow/Parquet 60 with patched ZSTD dependencies. ZSTD decoding remains supported;
it is not silently removed to make a security audit pass. Native Results JSON,
Parquet columns, prediction identities and public binding signatures are unchanged.
The isolated historical archive [oracle](https://github.com/GBeurier/nirs4all-core/tree/main/tools/historical-core-oracle) and its legacy audit live in Core.

## Ranking stored scores

Use `dag-ml-cli score-metrics` for JSON discovery or
`dag_ml::describe_score_metric(name)` in a Rust host. The descriptor identifies
the canonical name, recognized aliases, ranking objective and optional native
selection kind. For example, `log_loss` is minimized when ranking stored
scores. Its presence in the display catalog does not enable native probability
selection. Signed bias has no monotonic ranking direction. A custom metric
requires its producer's MetricSpec. Compare scores within the same evaluation
partition, units, target, reduction and averaging convention.
The normalized error names `nmse`, `nmae` and `nrmse` describe positive-scale error magnitudes. Negated scorer outputs require a separate metric definition.
