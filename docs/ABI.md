# C ABI

## Package 0.10.0 compatibility change

The C API no longer configures a native numerical runtime. Supply host
callbacks, or use Core for native execution. Staged selection accepts the
generic request only. Existing vtable layouts are unchanged.


## Package 0.4.0 compatibility change

Package 0.4.0 removes the physical archive builder exports
`dagml_archive_v2_native_portable_payloads_json` and
`dagml_archive_v3_native_refit_payloads_json`. Consumers must migrate to native
DAG artifact facets and the Core V1 container before upgrading. No compatibility
shim is provided. Controller, artifact-store, prediction-cache, data-provider
and tensor vtable/layout versions are unchanged; `dagml_version()` continues
to report the package version.

The ABI is designed around opaque host handles. Rust owns the control lifetime;
the host owns the underlying object behind each handle.

When a C entry point fails with a `DagMlError`, `error_out` carries the ADR-11
descriptor JSON shape: `category`, `code`, `severity`, `message`,
`remediation_hint` and `context`. Null-pointer and malformed-input preflight
errors still use the legacy human string because callers often branch on the
status code before parsing a payload.

## Current Scaffold

`crates/dag-ml-capi/include/dag_ml.h` exposes:

- version and string-free helpers;
- owned byte release helper for JSON outputs returned by Rust;
- owned row-major `DagMlF64Tensor` and column-major
  `DagMlF64ColumnarTensor` release helpers for Rust-allocated prediction
  buffers returned to host bindings;
- `dagml_graph_spec_contract_json` and `dagml_graph_validate_json` for
  GraphSpec contract discovery and graph validation before plan building;
- `dagml_model_input_spec_contract_json`,
  `dagml_model_input_spec_validate_json`, `dagml_data_plan_contract_json` and
  `dagml_data_plan_validate_json` for non-Rust bindings that need to exchange
  neutral data/model compatibility requests and data-planner answers;
- `dagml_controller_manifest_validate_json` and
  `dagml_controller_manifest_list_validate_json` so bindings can preflight
  controller manifests and registry uniqueness before plan building;
- custom aggregation-controller task/result contract discovery and validation,
  including result-vs-task checks that preserve requested sample/unit order,
  fold scope, prediction level and target names before a host aggregation
  controller result can be trusted by the coordinator;
- the generic controller vtable `invoke` path is also used for runtime custom
  aggregation dispatch: bindings receive an `AggregationControllerTask` JSON
  and return an `AggregationControllerResult` JSON, after which Rust validates
  the result against the exact task;
- `dagml_data_output_provenance_contract_json` and
  `dagml_data_output_provenance_validate_json` so bindings can discover the
  reserved `DataProviderViewSpec.extra` key and validate propagated data-view
  provenance before using it;
- `dagml_node_result_validate_for_task_json` so host bindings can preflight a
  controller-produced `NodeResult` against the exact `NodeTask` before handing
  the JSON back to the scheduler;
- `dagml_pipeline_dsl_contract_json` and `dagml_pipeline_dsl_validate_json` so
  bindings can discover and preflight the canonical `PipelineDslSpec` and
  serialized nirs4all-compatible list/dict DSL input profiles;
- `dagml_pipeline_dsl_compile_json` for pure compilation of that DSL input
  surface into canonical `GraphSpec` JSON, plus
  `dagml_pipeline_dsl_compile_artifact_json` when bindings also need the
  extracted `GenerationSpec` including coordinated override dimensions,
  validated shape-plan fragments, validated data-binding fragments, a campaign
  template and search-space fingerprint, and
  `dagml_pipeline_dsl_execution_plan_build_json` when bindings want the Rust
  planner to build a validated `ExecutionPlan` directly from DSL and controller
  manifests;
- `dagml_graph_parallel_levels_json` for deterministic node batches that
  bindings can use to prepare parallel schedulers;
- `dagml_execution_plan_build_json` for compiling graph/campaign/controller
  manifests into an `ExecutionPlan` while Rust owns planner validation;
- `dagml_execution_plan_schedule_json` for exporting deterministic
  phase/variant/fold node-level schedules from a compiled `ExecutionPlan`;
- selection policy/decision validation and candidate selection JSON helpers;
- sample-level and target/group aggregated prediction block conversion helpers
  that validate canonical JSON blocks and return contiguous row-major `double`
  buffers with explicit `rows`, `cols`, `len` and `capacity`;
- prediction-cache payload tensor export that validates a cache payload set
  against its bundle before returning contiguous row-major F64 values plus JSON
  metadata for requirement key, prediction level, block offsets, folds and
  sample/unit ids. The metadata JSON is versioned by
  `DAG_ML_PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_VERSION` and documented in
  `docs/contracts/prediction_cache_tensor_metadata.schema.json`;
- prediction-cache payload columnar tensor export that returns contiguous
  column-major F64 values with explicit `column_offsets`, versioned by
  `DAG_ML_PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_VERSION` and
  documented in
  `docs/contracts/prediction_cache_columnar_tensor_metadata.schema.json`;
- execution bundle validation, replay-envelope validation, replay-request
  validation and prediction-cache payload validation helpers;
- `dagml_research_provenance_export_json` for building the standards-facing
  `ResearchProvenanceExport` JSON over validated execution plans, bundles,
  optional lineage records, replay envelopes, prediction-cache manifests and
  artifact manifests; null pointer plus zero length denotes an omitted
  optional input;
- `dagml_openlineage_run_event_json` for building the same validated provenance
  evidence as an OpenLineage `RunEvent` JSON with explicit namespace and event
  time byte views;
- vtable replay execution helper that composes host controllers, host data
  provider, host artifact store and optional host prediction-cache store while
  Rust owns scheduling and validation;
- replay-request validation can optionally include an OOF prediction-cache
  payload set, which is required for OOF-dependent `REFIT` replay;
- `dagml_training_execute` retains a live outcome and controller/artifact handles;
  `dagml_training_result_portable_predictor_package_json` exports its signed,
  core-validated predictor package with explicit fitted-artifact and load modes.
  This bridge does not serialize host model bytes: `host_sidecar` artifacts still
  require the owning host's artifact store, while `native_portable` is accepted
  only when the artifact contract actually qualifies;
- mock replay execution helper that returns a JSON summary while exercising
  Rust-side data handle materialization, data view creation and artifact handle
  materialization;
- Arrow C Data `ArrowArray` and `ArrowSchema` structs for controller
  predictions and data-provider identity/target/feature exports;
- `DagMlControllerVTable` for host operator controllers, including generic
  `invoke` over `NodeTask`/`NodeResult` JSON and explicit returned-byte
  release. Controller vtable ABI v2 keeps borrowed `user_data` semantics; v3 is
  opt-in owned semantics where Rust calls `destroy(user_data)` after releasing
  controller-owned result handles. The planned multitask extension keeps the
  same ownership shape: an optional `invoke_batch` carries a validated
  `TaskBatchRequest` JSON and returns one logical `NodeResult` per member task
  plus optional parent batch provenance;
- `DagMlDataVTable` for host data providers, including `materialize`,
  `make_view`, `view_identity`, `target_arrow` and `feature_arrow`.
  `feature_arrow` remains ABI-compatible: hosts may receive either a plain
  feature-set id or a JSON fusion selector understood by `dag-ml-data`
  providers. The vtable uses the shared
  `DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION` macro and guarded
  `DagMlDataVTable` definition so `dag_ml.h` and `dag_ml_data.h` can be
  included together by bindings. Version 2 passes only `DataProviderViewSpec`
  JSON to `make_view`. A host may opt in with
  `DagMlDataVTable.abi_version` set to
  `DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION == 3` to receive the full
  `DataViewRequest` JSON, including scheduler-selected identities, `view_key`,
  and `view_seed`, without changing the C struct layout. This opt-in macro is
  declared by `dag_ml.h`; `dag_ml_data.h` continues to expose the shared v2
  provider. The top-level v3 shape is frozen in
  `docs/contracts/data_view_request.v3.schema.json`. The payload does not
  attest generated feature content by itself.
- `DagMlArtifactStoreVTable` for host replay artifact stores, returning typed
  `DagMlHandleRef` values for model/artifact handles. Artifact references are
  JSON-level Rust contracts with optional typed backend, URI, content
  fingerprint and plugin/version metadata; the ABI still transports them inside
  owned JSON payloads so C structs do not freeze a storage layout too early.
  Artifact-store vtable ABI v1 is borrowed; v2 is opt-in owned lifecycle with
  `destroy(user_data)` after materialized artifact handles are released.
- `DagMlPredictionCacheVTable` for host prediction-cache stores, including
  `load_blocks`, `materialize` and explicit returned-byte release.
  `load_blocks` is the single JSON load callback for replay prediction
  requirements: sample-level requirements return `PredictionBlock[]`, while
  target/group requirements return `AggregatedPredictionBlock[]` keyed by typed
  `PredictionUnitId` values. Rust selects and validates the expected block
  shape from the bundle requirement before materializing a prediction handle.
  Prediction-cache vtable ABI v1 is borrowed; v2 is opt-in owned lifecycle with
  `destroy(user_data)` after materialized prediction handles are released.
- `docs/contracts/process_adapter_description.schema.json` documents the
  required process-adapter `--describe` JSON used by CLI-managed host adapters.
  The C ABI exposes its schema version and schema id through
  `dagml_process_adapter_description_contract_json`.
  The CLI strictly decodes raw description JSON with the label `process adapter
  description` and refuses unknown fields. It still accepts repeated array entries,
  extra mode names, and identifiers or capability strings outside schema patterns;
  strict decoding does not imply complete schema validation.
- `docs/contracts/process_adapter_frame.schema.json` documents the
  `control_frames_v1` JSONL protocol used by persistent process adapters:
  coordinator `init`/`task`/`close` request frames and adapter
  `ack`/`result`/`error` response frames wrapping the published
  `NodeTask`/`NodeResult` contracts. The C ABI exposes the frame schema version
  and schema id through `dagml_process_adapter_frame_contract_json`.

The CLI process controller strictly decodes a one-shot NodeResult and each
whole persistent `control_frames_v1` response line using the external-contract
decoder. Invalid replies are runtime-validation failures labelled `process
adapter NodeResult` or `process adapter response frame`; invalid UTF-8 in a
persistent response is terminal. Unknown frame-envelope members are ignored by
the CLI, while the published schema forbids them: this is an open contract gap.
Even ignored members must contain strict JSON, including unique keys and
in-range integer tokens. A discarded close acknowledgement is not decoded.
- `docs/contracts/graph_spec.schema.json` documents the canonical graph JSON
  consumed by the planner and C ABI.
- `docs/contracts/model_input_spec.schema.json` and
  `docs/contracts/data_plan.schema.json` document the neutral data-shape
  contracts exchanged between controller descriptions, data planners and host
  bindings.

The vtables are intentionally small in this scaffold. They establish shape,
ownership and naming before full execution is implemented.

`DagMlStatusCode` is a fixed `uint32_t` ABI value rather than a C/Rust enum
boundary type. Unknown host status codes are treated as runtime validation
errors instead of being decoded as Rust enum discriminants.

A controller's `invoke` returns `DAG_ML_STATUS_OPERATOR_FAILURE` (3) when the operator
itself failed on the rows of the task, with the type and the text of its error in the
output bytes. In a comparison of several variants this variant is left out and the others
go on. Every other status stops the run.

Vtable `user_data` lifetime is explicit per ABI surface. Controller vtable v2 is
borrowed for backwards compatibility, while controller vtable v3 opts into
Rust-owned lifecycle and calls `destroy(user_data)` after handle release on drop.
Artifact-store and prediction-cache vtable v1 are also borrowed; their v2
surfaces opt into Rust-owned lifecycle with `destroy(user_data)` after
materialized handles are released. Data-provider vtables remain borrowed in the
current replay API because that ABI is shared with `dag-ml-data`. Rust releases
controller-result, data/view, replay-artifact and prediction-cache handles that
it receives or materializes through the vtables.

Replay and initial-full-refit execution accept borrowed controller, artifact-store
and prediction-cache vtables. They reject an owning vtable before creating a
wrapper; the caller retains all owners on every return. The phase-execution API
has the same borrowed-only contract. `dagml_training_execute` consumes readable
owned controller bindings through its all-or-nothing escrow, including on failure.
A null `user_data` is not an alias; an owning table's `destroy(NULL)` remains a
valid cleanup callback and is called once per table.

Result and data/view handles remain valid for the containing execution owner.
Training owners retain them until `dagml_training_result_free`; hosts should free
that result after completing attached replay/export. Reused handles are released
once. Callback handles are transferred only with `OK`; on a failure the host must
clean up handles it created. Returned JSON byte buffers must be valid and are
released through `release_bytes` on both success and error. Malformed successful
JSON cannot transfer handles that DAG-ML cannot decode, so its host callback owns
cleanup of those undiscoverable handles.

Zero-length optional JSON views mean omitted input, irrespective of the pointer.
A null pointer with positive length is invalid. Rust panics at status-returning
exports become `DAG_ML_STATUS_PANIC`; host callbacks must never unwind across C.

`DagMlF32Tensor` and `DagMlF32ColumnarTensor` use the same ownership and validated
shape rules as their F64 counterparts. Initial full refit accepts the explicit
training universe without selection/CV; its package and PREDICT helpers validate
the cohort before invoking controllers.
`dagml_initial_full_refit_procedure_record_validate_json` validates a results-only
terminal-procedure record alone, then against its package and a cold re-fit record
when given (zero length omits either). It is the C entry point of the shared core
validator; see [terminal procedures](contracts/initial-full-refit-v1.md#terminal-procedures). `dagml_select_stacking_*` validates fold
selection evidence; `dagml_align_named_source_rows_json` joins sources by identity.

`dagml_last_error_json` and `dagml_last_error_code` read the calling thread's last
recorded error. Success does not clear it. `dagml_init_tracing` installs tracing
once and does not change callback ownership. [Core](https://github.com/GBeurier/nirs4all-core) owns native controllers, binary inspection and numerical execution. Data-provider Arrow exports and the
controller `describe`, `clone_with`, `fit` and `predict` slots are reserved for
specialized adapters: this crate schedules through `invoke`, `materialize` and
`make_view` and does not currently call those reserved slots.

## Ownership Rules

| Object | Owner | Release path |
|---|---|---|
| Host data block | Host | `DataVTable.release` |
| Host controller result JSON | Host allocation returned through controller vtable | `ControllerVTable.release_bytes` |
| Host fitted model | Host | `ControllerVTable.release` |
| Host replay artifact handle | Host | `ArtifactStoreVTable.release` |
| Host prediction cache handle | Host | `PredictionCacheVTable.release` |
| Rust error string | Rust allocation returned through ABI | `dagml_string_free` |
| Rust JSON byte output | Rust allocation returned through ABI | `dagml_owned_bytes_free` |
| Rust row-major F64 tensor output | Rust allocation returned through ABI | `dagml_f64_tensor_free` |
| Rust column-major F64 tensor output | Rust allocation returned through ABI | `dagml_f64_columnar_tensor_free` |
| Rust row-major F32 tensor output | Rust allocation returned through ABI | `dagml_f32_tensor_free` |
| Rust column-major F32 tensor output | Rust allocation returned through ABI | `dagml_f32_columnar_tensor_free` |
| Native training result and retained resources | Rust | `dagml_training_result_free` |
| Process-local implementation registry | Rust | `dagml_local_implementation_registry_free` |
| Host JSON byte output | Host allocation returned through prediction-cache vtable | `PredictionCacheVTable.release_bytes` |
| Host local loss/metric result JSON | Host allocation returned through local implementation vtable | `DagMlLocalImplementationVTable.release_bytes` after DAG-ML copies it |
| Local loss/metric `user_data` | Host or binding runtime | Optional paired `retain`/`release`; one retained reference per successful registry entry |
| Arrow arrays | Producer of the Arrow array | Arrow C Data Interface release callback |
| JSON blobs | Caller-provided view unless returned as owned bytes | ABI-specific free function |

## Local Loss And Metric Callbacks

`DagMlLocalImplementationRegistry` is an opaque process-local registry scoped
to the binding id passed to `dagml_local_implementation_registry_create`.
Registration accepts a complete `LossReference` or `MetricReference` plus a v1
`DagMlLocalImplementationVTable`; descriptor resolution remains exact and loss
and metric semantic paths remain distinct. `invoke_training_loss` accepts only
`FIT_CV` or `REFIT` and returns a native execution attestation after the host
callback succeeds. Controllers should prefer
`dagml_local_implementation_registry_invoke_task_training_loss`: it selects a
zero-based active role from the exact native `NodeTask`, verifies that the
task's ordered requirements match its plan, and returns that task-owned
attestation only after callback success. Host runtimes that cannot route their
native arrays through the generic C callback use
`dagml_node_task_training_loss_binding` instead. It performs the same native
task validation and returns the exact role and task-owned attestation without
invoking a callback; the binding then resolves and executes its process-local
function on host-owned values. R and MATLAB/Octave pass the exact `NodeTask`
JSON emitted by DAG-ML to this validation-only boundary; they do not rebuild
the task from host objects whose scalar and single-element-array shapes may be
ambiguous.

`dagml_execution_plan_execute_phase_json` is the C ABI counterpart of the
binding-level phase scheduler surface. It accepts a validated `ExecutionPlan`,
an independently supplied trusted controller-manifest list, a run id/root seed,
one phase, and controller vtables. DAG-ML refuses execution before dispatch when
any embedded plan manifest is absent from, or differs from, the trusted runtime
manifests. It then runs the native sequential scheduler, emits exact `NodeTask`
JSON to the host callbacks, and validates each returned `NodeResult`. This
JSON-returning helper is meant for local binding callbacks and conformance
smokes. Its controller vtables must be borrowed and must not expose
release/destroy callbacks, because the function returns JSON rather than an
opaque object that keeps the registry alive. Workflows that need long-lived
native handles must use the opaque training/replay APIs that keep controller
registries alive.

`dagml_host_hpo_search_json` exposes non-durable host optimization through the
same Rust FIT_CV scheduler. The host supplies ask/tell/fail callbacks and a
factory that creates one opaque operator state per candidate. A candidate's
callbacks receive native `NodeTask` JSON and return validated `NodeResult` JSON;
DAG-ML owns fold execution, scoring and selection. `max_parallel_trials > 1`
starts bounded concurrent windows and tells the optimizer in trial order.
The candidate state is destroyed once after its worker completes. ABI v1
keeps its non-durable contract. `dagml_host_hpo_search_json_v2` adds a feedback
callback for native fold-score pruning decisions, pruned transitions, sealed
prepared terminals and checkpoint publication. It accepts a native resume
checkpoint and returns a `HostHpoSearchOutcome` with the updated checkpoint.
`dagml_host_hpo_checkpoint_recover_json` verifies a prepared terminal and
marks interrupted in-flight proposals failed without inventing scores. The
host remains responsible for persisting its optimizer state and pairing it
with these native records before the next call. The C/Rust conformance test
exercises overlap, pruning, ordered terminal callbacks, resume and recovery.

Host ask parameter documents and v2 feedback replies must be well-formed UTF-8
and strict TCV1 JSON, including unique object keys after NFC normalization and
numbers in the supported domain. Invalid documents are reported as status 2
with a runtime-validation descriptor identifying the ask parameters or feedback
operation. Reply buffers are copied and released before decoding. A rejected
intermediate report terminalizes the C ABI trial as failed, calls `fail`, and
publishes the failed checkpoint in both sequential and parallel execution. A
rejected `pruned` reply stops before checkpoint publication. If prepare fails,
recover from the committed and delivered prepared checkpoints; if checkpoint
publication fails, the delivered checkpoint can be resumed. WASM parallel
intermediate-report rejection instead rejects the search without a failed trial.
The CLI optimizer adapter applies the same strict JSON rules to every reply,
including initialization, and labels failures `HPO optimizer adapter reply`.
Browser tuning hosts must also preserve valid numeric tokens and checkpoint
identity across their adapter boundary; JavaScript stringification can turn a
finite floating-point value into an out-of-domain integer token. The queued
optimizer token and checkpoint relay migration must be coordinated with Core's
browser tuning binding before a release that changes that snapshot format.


The invocation request and result are strict JSON but intentionally
binding-defined: feature and autodiff tensors remain host-owned, so R, MATLAB,
C, or another native controller can pass handles or its own local task shape
through its trampoline. `release_bytes` is mandatory. Optional `retain` and
`release` callbacks must be supplied together and preserve native language
functions or environments until unregister, clear, or registry free. Host
exceptions, long jumps, and language unwinds must be caught by the binding
trampoline and converted to a DAG-ML status; crossing the C boundary is invalid.

## ABI Roadmap

1. Freeze `DagMlBytesView`, `DagMlOwnedBytes`, `DagMlF64Tensor`,
   `DagMlF64ColumnarTensor`, handle and status conventions.
2. Add schema coverage for the remaining execution-plan and bundle sub-blobs
   that are still Rust-implicit.
3. Add conformance tests that call the C ABI from a small C program.
4. Add C conformance tests that drive non-mock replay through the vtable
   surface.
5. Keep shared `dag-ml-data` header inclusion and vtable ABI conformance in CI.
6. Add host adapters for Python and native C++ controllers and artifact stores.
