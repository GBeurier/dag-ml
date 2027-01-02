# Initial full-refit package V2

`InitialFullRefitPackage` records one concrete REFIT over the entire supplied
training universe when a campaign has no splitter. It is a separate contract
from `PortablePredictorPackage` (CV training) and `PortableRefitPackageV3`
(a refit bound to a prior package and a new target request). No CV fold,
selection, OOF cache, parent bundle, or score is asserted by this package.

The native executor requires one plan variant, an explicit ordered list of
training sample IDs, complete sample relations, and feature and target content
fingerprints for every data binding. It checks the supplied order against the
provider's training order, and the sample set against the relations. The
package closes the effective plan, the content identities, output node/port
bindings, the training schema/plan envelope, execution seed/resources/scheduler,
and REFIT artifact inventory under TCV1 fingerprints. The envelope retains the
training relations while a new, separate V2 prediction cohort is attached for
replay. The package stores native artifact bytes as base64 in
`raw_artifact_payloads` or as binary members beside the JSON. A host artifact is
marked `HostSidecar` and needs its separately persisted sidecar for replay.
The package itself does not claim to contain host model bytes.

`InitialFullRefitPackage::without_samples` and
`PortablePredictorPackage::without_samples` give the form of a model in a file.
Its campaign metadata has the entry `without_samples`, which lists in words
what the recipe lost. It has no fold, no training relation, no training sample
ID and no influence entry, and its fingerprints are those of this content. It
predicts, explains and gives its intervals like the complete package. A fit
refuses its plan, and an `external_test` cohort is refused, because nothing can
show that its samples are new to the model.

In the CLI, `run-process-dsl-refit-phase --package-output PATH` executes and
writes the package; `--package-id` selects its ID. The outcome JSON includes
`initial_full_refit_package` and may retain actual final/test reports, but no
CV or selection score is invented. The
`validate-initial-full-refit-package PATH` command checks the closed package.
In PyO3, `execute_phase_in_process(..., phase="REFIT",
training_sample_ids=..., package_id=...)` returns the same package in its JSON
outcome; `validate_initial_full_refit_package_json` validates it. The public
Python wrapper exposes `InitialFullRefitPackage` for the same validation.
PyO3 `execute_phase_in_process(..., artifact_callback=...)` can also export
raw operator bytes into the package. The callback receives
`{"operation":"export","artifact_id":...}` and returns nonempty `bytes`.
`replay_initial_full_refit_in_process(..., artifact_callback=...)` sends the
existing `hydrate` and `release` requests to materialize those bytes in a
fresh Python process; an all-raw package needs no host-sidecar handles.

`run-process-initial-full-refit-predict` and
`replay_initial_full_refit_in_process` take the closed package, a separate V2
PREDICT cohort, exact host-sidecar artifact handles and explicit output IDs. Raw
native artifacts are hydrated from the package without external handles. The
native scheduler validates the requested terminal ports and provider cohort,
materializes the REFIT artifacts, and emits a fingerprinted replay outcome.
The host must resolve its own sidecar bytes into those invocation-local handles;
the package cannot claim to contain them. A missing artifact or a different
cohort fails before operator execution.
The CLI process-controller path can capture host sidecars. A one-shot operator
process exits before the core can request Raw bytes, so it cannot publish a
portable Raw artifact. A persistent JSONL adapter that declares
`control_frames_v1` and `portable_artifact_bridge_v1` can instead receive
`portable_artifact` frames for Raw export, hydration, and release. The CLI
routes export to the worker that produced the REFIT artifact and hydration to
the worker executing PREDICT. As with Rust, C, WASM, and PyO3 bindings, the
controller must implement these operations for its own artifact format; the
transport alone does not serialize arbitrary fitted models.

## Terminal data outputs

A `model` step can declare `data_output_ports`, for example
`[{"name": "x_transformed", "representation": "tabular_numeric"}]`. The step
then exposes a typed observation of its fitted operator, such as the output of
the transformer chain that precedes its learner. The core never reads,
computes or stores the values. They stay in a buffer owned by the controller
and are reached through a `HandleRef` of kind `data`.

- **Compile and plan.** Each entry becomes a Data output port of the model
  node. Port names share one namespace with its prediction ports. Other step
  kinds refuse the field. When a controller manifest declares output ports, it
  must implement a Data port with that name and representation.
- **Request.** Only an initial full-refit capture or replay selects terminal
  Data ports. The capture requests every port bound by the package. A replay
  requests only the data outputs named in its `output_ids`. The scheduler lists
  the selected ports of a model node in `NodeTask.terminal_data_outputs`, in
  REFIT and PREDICT only. FIT_CV tasks, campaigns, bundle replays and ordinary
  phase executions never carry the field. Fold-local fitted state is never
  exposed, and an unselected port is neither computed nor retained. The
  controller must return each requested port in `NodeResult.outputs` as a
  `data` or `data_view` handle that it owns. Otherwise the result is refused.
  The rows follow the task's primary data view: the training rows in REFIT and
  the cohort rows in PREDICT.
- **Package.** `InitialFullRefitPackage.data_outputs` binds each terminal port
  with the same `output_id`/`node_id`/`port_name` shape as `outputs`.
  The field is omitted when empty, so prediction-only packages keep their bytes
  and fingerprints. Package validation requires it to match the plan exactly.
- **REFIT result.** The REFIT outcome of every binding (PyO3, CLI, C ABI and
  WASM) adds `data_outputs` only when the package has some. Each entry is
  `{"output": InitialRefitDataOutput, "handle": HandleRef}`. The output records
  `output_id`, `node_id`, `port_name`, `phase`, the declared `representation`
  and the row `sample_ids`. Before returning it, the core checks the
  scheduler-derived view provenance (producer, phase, no fold) and requires
  `sample_ids` to equal the package `training_sample_ids` in order.
- **Replay.** Replay `output_ids` may name data outputs alone or together with
  predictions. The fingerprinted `replay_outcome.data_outputs` records only the
  typed output, never the invocation-local handle. Its `sample_ids` must equal
  the cohort `physical_sample_ids`. The top-level `data_outputs` pairs each
  selected output with its live handle. A prediction-only replay of a package
  with data outputs sends no request, so a controller without the Data port
  can serve it.
- **Artifact facets.** Facet replay (`FacetPredictRequest::InitialRefit`)
  returns only the prediction outcome and cannot carry a host handle. It
  serves prediction-only selections and refuses, at admission, any `output_ids`
  naming a data output. Use the initial full-refit replay call for those.

The host materializes and releases each handle through its own controller
channel, before it closes the worker that owns the buffer. A handle is valid
only for the invocation that produced it and is never package evidence.

## Terminal procedures

A `model` step can declare `terminal_procedures`: generic
procedures (diagnostics, utilities) run on one of its terminal data ports. A
`chart` step can declare them on its raw Data input instead (see
[Model-free procedures on raw input](#model-free-procedures-on-raw-input)). For
example:

```json
"data_output_ports": [{"name": "x_transformed", "representation": "tabular_numeric"}],
"terminal_procedures": [{"name": "hotelling_t2", "operator": "example:utilities.hotelling_t2",
                         "input_port": "x_transformed", "params": {"n_components": 3}}]
```

DAG-ML does not compute procedures and does not read feature values. The host
controller that owns the input buffer runs the procedure through its backend
binding. The core then validates the typed result, binds it to the stage and
dataset identity, and records it. The protocol reuses the terminal data output
selection described above.

- **Compile and plan.** Each entry becomes a `metric` output port named after
  the procedure, with cardinality `one` and representation
  `procedure_result`. The full declaration is stored under the reserved
  node metadata key `terminal_procedures`, so the graph and plan fingerprints
  cover the operator, the input port and the parameters. Compilation refuses:
  - a step that is not a `model` or `chart` step;
  - a blank or duplicate name;
  - a user-supplied `terminal_procedures` metadata key;
  - an operator outside `<namespace>:<procedure_id>`, where the namespace
    matches `^[a-z][a-z0-9_]*$` and the portable procedure ID
    matches `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$` and has at most 128
    bytes (no path, whitespace, uppercase or non-ASCII character);
  - an `input_port` that is not a declared Data output port of a model step,
    or the Data input port of a chart step.

  Graph validation checks graphs that are submitted directly. Each declaration
  in the metadata needs exactly one matching procedure port, and each procedure
  port needs exactly one declaration. Validation also checks the operator form
  and the input port. It refuses any edge that leaves a procedure port or its
  input port, because both are terminal. When a controller manifest declares output ports, it must
  implement each procedure port. One `metric` port with cardinality `many` and
  representation `procedure_result` admits all of them.
- **Admission.** `ControllerManifest.terminal_procedures` lists the
  `<namespace>:<procedure_id>` references that the controller runs. Plan validation
  refuses a declared procedure that its node controller does not admit, before
  any task is dispatched (`terminal procedure ... is not admitted by
  controller`). The field is omitted when empty, so a controller admits
  nothing by default. The host supplies the exact list for its loaded backend.
- **Request.** Only an initial full-refit capture or replay selects procedures,
  in REFIT and PREDICT. The capture requests every procedure bound by the
  package. A replay requests only the procedures named in its `output_ids`.
  `NodeTask.terminal_procedures` lists `{port_name, operator, input_port,
  params}` in package binding order (sorted by `output_id`). All other tasks omit the field.
- **Result.** For each request, the controller returns exactly one
  `NodeResult.procedure_results` entry, and nothing else:
  `{port_name, sample_ids, outputs}`. `sample_ids` are the input rows: the
  package `training_sample_ids` in REFIT, and the cohort
  `physical_sample_ids` in PREDICT, in order. `outputs` are the native backend
  result entries, kept in native order and never flattened. Each entry has a
  unique ASCII `name` matching `^[A-Za-z_][A-Za-z0-9_.]*$` (at most 128 bytes)
  and one of these kinds:
  - `scalar` with `value`;
  - `double_matrix` with `rows`, `cols` and a row-major `values` array;
  - `int_vector` with int32 JSON integers;
  - `int64_vector` with a JSON integer when |v| <= 2^53-1 and otherwise
    the canonical decimal string (for example `"9007199254740993"`). JS and R
    numbers keep these values exactly. A wide bare integer, a narrow string
    or a non-canonical string is refused;
  - `string_vector` with UTF-8 strings that contain no NUL.

  Non-finite doubles are the tokens `"NaN"`, `"Infinity"` and `"-Infinity"`.
  A double also accepts an integer token only when it is exact (|v| <= 2^53-1).
  A missing, extra, duplicate or malformed result is refused.
- **Result digest.** Each recorded result has a `result_fingerprint`. It is
  the SHA-256 of `DAGML-PROCEDURE-RESULT-V1\0`, then the TCV1 hex of
  `{output_id, node_id, port_name, phase, operator, input_port, params,
  sample_ids}`, then the outputs in order. The outputs are hashed as a
  big-endian u64 count, then for each output a kind tag (`double_matrix` 0,
  `int_vector` 1, `int64_vector` 2, `scalar` 3, `string_vector` 4), the
  length-prefixed raw name bytes, and the values:
  - each double as its IEEE-754 bits, with one canonical NaN and the sign of
    zero kept;
  - a matrix as `rows`, `cols`, then its values;
  - each integer as i32 or i64;
  - each string as length-prefixed raw UTF-8 bytes, so NFC and NFD forms differ.

  This digest is lossless where TCV1 is not: TCV1 normalizes `-0.0` and Unicode
  NFC. It also binds output order and count.
- **Package.** `InitialFullRefitPackage.procedure_outputs` binds each procedure
  port as `{output_id, node_id, port_name, result_fingerprint}`, sorted by
  `output_id`. The REFIT results are validated and digested before the package
  is built, so `package_fingerprint` covers every ordered typed result. The
  field is omitted when empty, and validation requires the bindings to match
  the plan exactly. The package stores no procedure values.
- **REFIT record.** The REFIT outcome of every binding (PyO3, CLI, C ABI and
  WASM) adds `procedure_record` when the package binds procedures. This
  `InitialRefitProcedureRecord` (`schema_version` 1) is results-only and
  contains:
  - `package_id`, `package_fingerprint`, `run_id` and the package
    `data_identities` (`input_data_identities` for a procedure-only package);
  - the declared recipe: the package `effective_plan` (graph, campaign,
    controller manifests with their `controller_version` and admitted
    procedures), its `effective_plan_fingerprint` and the
    `training_sample_ids`;
  - one `procedure_results` entry per binding, in binding order. Each entry
    holds `output_id`, `node_id`, `port_name`, `phase`, `operator`,
    `input_port`, `params`, `sample_ids`, `outputs` and its
    `result_fingerprint`;
  - a TCV1 `record_fingerprint`.

  The record contains no fitted state, artifact, payload or handle, so it can
  be downloaded and used without the package. One core entry point validates
  it, `validate_initial_refit_procedure_record_json(record, package?,
  reproduction?)`. Every binding wraps it: Python and WASM
  `validate_initial_full_refit_procedure_record_json`, C ABI
  `dagml_initial_full_refit_procedure_record_validate_json`, and CLI
  `validate-procedure-record <record> [--package P] [--reproduction R]`.
  - **Alone**, it checks the record fingerprint, the plan fingerprint and data
    identities, each result against its plan declaration and rows, and each
    `result_fingerprint`.
  - **With the package**, it also requires the same package, plan, rows and
    identities, and each result digest equal to the digest that the package
    closed at REFIT.
  - **With a reproduction**, it requires the same recipe (plan fingerprint,
    therefore the same controller identity), rows and data identities, and
    equal digests for every result. It names the first output that differs.

  The digests prove integrity *relative to a trusted receipt*: a package
  fingerprint or a record obtained from a trusted source, or an independent
  re-fit. They are keyless. They are not a signature and they do not encrypt.
  A record forged and fully re-fingerprinted is self-consistent alone, and
  only the package or a re-fit refuses it. Validate the stored bytes. A
  JavaScript `JSON.parse`/`JSON.stringify` round trip turns `1.0` into `1`
  and `-0.0` into `0`. TCV1 types these tokens, so such a record is refused
  rather than silently changed.
- **Cold re-fit reproduction.** The results-only qualification is a re-fit, not
  a fit-free replay: re-run the archived recipe (DSL, controller manifests,
  training envelope) on the stored inputs, whose content digests are in
  `data_identities`. Then validate the archived record with the fresh record
  as `reproduction`. The PREDICT replay below needs the fitted states of the
  full package, so it is not a results-only path.
- **Replay.** Replay `output_ids` may name procedure outputs alone, or together
  with predictions and data outputs. The fingerprinted
  `replay_outcome.procedure_results` records each result in the same shape,
  with phase `PREDICT`. A replay that selects no procedure sends no request.
  Facet replay refuses procedure output ids at admission.

### Results-only archive content types

A results-only archive, such as the `.n4a` that Core seals, stores the exact
record and the four texts of the recipe that reproduces it. DAG-ML declares
their content types, in
`dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES` and its JavaScript mirror
`dag-ml-wasm/procedure-results`:

| Member | Content ID | Version | Payload (owner contract) | Facet kind | Identity profile and fingerprint |
| --- | --- | --- | --- | --- | --- |
| record | `dagml.initial_refit_procedure_record` | 1 | `InitialRefitProcedureRecord`, exact `procedure_record_json` text | `result` | `dagml_tcv1`: its `record_fingerprint` (TCV1 of the original bytes without that field) |
| dsl | `dagml.pipeline_dsl` | 1 | the exact DSL text (`pipeline_dsl.v1`) | `recipe` | `sha256.raw.v1` of the member bytes |
| controller_manifests | `dagml.controller_manifests` | 1 | JSON array of `ControllerManifest` (`controller_manifest.v1`), as passed to the plan | `recipe` | `sha256.raw.v1` |
| training_envelope | `dagml.external_data_plan_envelope` | 1 | the REFIT training `ExternalDataPlanEnvelope` (`coordinator_data_plan_envelope.v1`) | `recipe` | `sha256.raw.v1` |
| training_sample_ids | `dagml.training_sample_ids` | 1 | JSON array of the ordered REFIT sample IDs | `recipe` | `sha256.raw.v1` |

- The identity `schema` and `schema_version` equal the content ID and version;
  the owner is `dag-ml`.
- The content version is the version of the member's own payload. The archive
  stores the training envelope at schema version 1. A version 2 envelope
  carries a PREDICT cohort, so it is not a training envelope and is refused.
  `dagml.external_data_plan_envelope` is the same ID as the envelope file kind
  of the research provenance package.
- The four recipe parts are each linked `recipe_of` the record. Each stored raw
  input is a `dataset` reference linked `dataset_of` the record. The artifact
  facet relations refuse an `attachment` as the source of `recipe_of`.
- These content types are readable, not executable.
  `validate_owner_facet_bytes` returns no facet proof for them, so facet
  validation keeps them opaque and admits no operation on them. A reader
  validates the record alone. Only a cold re-fit of the four recipe parts on
  the stored inputs, validated as a reproduction, establishes the recipe.
- No package, fitted state, artifact or input value is stored.
- **Charts with role inputs.** The same five members carry a chart whose
  procedures bind input roles (`y`, `target_domain`, `labels`, `groups`);
  no other content type is declared. The DSL declares each role port's data
  binding and each procedure's `role_inputs`. The controller manifests declare
  the input ports and `terminal_procedure_roles`. The record holds
  `role_inputs`, `role_sample_ids`, the ordered rows and relations of every
  role input (`procedure_references`) and its envelope identity
  (`input_data_identities`). The raw source of every input, role inputs
  included, is a `dataset` reference by its exact owner identity, linked
  `dataset_of` the record. No role value is stored: the signed int64
  operands stay in their referenced source.
- A cold re-fit of such an archive rebuilds each role input from its
  referenced source with the host's declared view. The reproduction check
  then compares the rebuilt role identities with the archived ones, so
  another value is refused even when every output is bit-identical. Role
  inputs are REFIT-only (a PREDICT replay of a row-paired role is refused),
  so such an archive is re-fit-only. The R mirror of the content types is
  `dagml::dagml_procedure_results_content_types()`.

### Model-free procedures on raw input

A diagnostic often observes the declared input itself, with no model. A
`chart` step is a data operator (`x` to `x_out`) that fits nothing. It can
declare terminal procedures whose `input_port` is its Data input `x`:

```json
{"kind": "chart", "id": "chart:diagnostic", "operator": {"type": "ExampleDiagnosticChart"},
 "terminal_procedures": [{"name": "diagnostic", "operator": "example:utilities.hotelling_t2",
                          "input_port": "x", "params": {"n_components": 2}}]}
```

Compilation, admission, requests, results and digests follow the rules above.
`data_output_ports` stays a model-only field, and a chart refuses a procedure
on its `x_out` output.

A chart procedure observes raw input only. Its `input_port` must be the
direct target of one of the chart's data bindings and of no graph edge. A
chart fed by another node (for example `chart:upstream` → `chart:diagnostic`
with the binding on the upstream chart) could hand the procedure derived
content while the plan binds only the raw input identity. The DSL compiler
refuses such a declaration, plan validation refuses it in any execution plan,
and therefore in a package's effective plan, and the procedure-only
classification rechecks it (`must be directly bound by a data binding and fed
by no edge`). Model procedures, which observe the model's own terminal data
outputs, are unchanged.

A plan is **procedure-only** when every node is a `chart`, the plan binds
at least one procedure and every chart procedure reads a directly bound
input. Its initial full refit captures observations, not
fitted state:

- The package has no prediction `outputs`, no `artifacts` and no
  `raw_artifact_payloads`. The core refuses a REFIT in which a chart
  controller emits an artifact (`a procedure-only initial full refit publishes
  no fitted state`), and a package that carries one.
- The package and the record bind `input_data_identities` instead of
  `data_identities`. Each entry is a `ReplayDataIdentity` (the replay owner
  type): requirement key, schema, plan, relation and data content
  fingerprints, an optional `target_content_fingerprint`, and its TCV1
  `identity_fingerprint`. The relation and data content fingerprints must be
  attested by the envelope. The target proof is copied from the envelope when
  the envelope attests one, and stays `null` otherwise; DAG-ML never writes a
  sentinel. A data provider's identity, when present, must agree.
- The two lists are exclusive. A procedure-only package that records
  `data_identities`, and any other package that records
  `input_data_identities`, are refused. Every other plan, including a chart
  placed after a model or fitted transform, keeps the strict training identity
  with an attested target (`requires attested feature and target content`).
- The record validates alone, against its package and against a reproduction
  exactly as above, and also compares `input_data_identities`.
- A results-only record is reproduced by a cold re-fit of the archived recipe
  on the stored input.
- Because the package holds no fitted state, it can also be replayed in
  PREDICT without hydration. This replay is a stateless, self-referenced
  recomputation on the cohort: the procedure re-estimates everything (for
  example a PCA, a T² or Q control limit, or a LOF neighbourhood) from the
  cohort rows alone. It does not score the cohort against the REFIT input,
  so a homogeneous cohort of outliers can mask itself. Reference-based modes
  (LOF novelty with `X_target`, PCA T² or Q referenced to a calibration set)
  need an explicitly bound reference role; see
  [Reference roles](#reference-roles-on-a-chart-procedure).
- The replay rows are the cohort `physical_sample_ids`, in canonical (sorted)
  order. The outputs are permutation-equivariant only up to floating-point
  summation order, and index outputs (for example `lof_rows`) are positions
  in the result's own `sample_ids`, not sample identities. A PREDICT result
  is therefore bit-equal to the REFIT result only when both row orders match;
  otherwise compare the two by sample identity, translating index outputs
  through each result's `sample_ids`, and expect last-ulp differences in
  reductions.

### Reference roles on a chart procedure

Some backend procedures take a second population: the reference that the
procedure fits on or compares against, while the procedure rows are only
scored. The chart names this input role `target_domain` (`X_target` in its
Python binding). A chart procedure binds it explicitly; nothing is inferred
from names, positions or the training rows.

- **Declaration.** A chart terminal procedure may declare
  `role_inputs: {"target_domain": "<port>"}`. The port is a second raw Data
  input of the chart, distinct from `input_port`, and like it directly bound
  by its own data binding and fed by no edge. The DSL compiler adds the port
  to the chart (same representation as `x`). The role must be routable:
  `target_domain` is the only reference role (the target role `y` is
  described in [Target role](#target-role-on-a-chart-procedure)). A model
  procedure, an unroutable role (for example `labels`), a reference role port
  equal to `input_port`, or a port that is not a Data input of the chart is
  refused when the graph is compiled or validated.
- **Admission.** `ControllerManifest.terminal_procedure_roles` maps each
  admitted `example:<method_id>` to its routable roles, `required` or `optional`.
  A procedure that declares `role_inputs` must be listed there with each bound
  role, and every `required` role must be bound; otherwise planning refuses it
  before dispatch. A procedure without `role_inputs` keeps the X-only
  `terminal_procedures` admission, so a procedure whose reference is required
  cannot run without it.
- **Binding (REFIT).** The caller supplies each reference population by
  requirement key (`<chart>.<port>`): its own V1 envelope, which must match
  the port's data binding and attest its relations and data content, with no
  predict cohort and no excluded rows, and its sample IDs in an exact unique
  order of those relations. The reference envelope must differ from the
  primary one (schema, plan or relation fingerprint), and its samples and
  origins must be disjoint from the procedure rows: a reference is never
  pooled with them. Missing, extra, mismatched, re-viewed or pooled references
  are refused before dispatch.
- **Dispatch.** The chart task carries `role_inputs` in its
  `NodeTask.terminal_procedures` entry and a `data:<port>` view holding the
  reference rows in the bound order. The reference binding takes no part in
  the node's training relations. The host passes those rows as the backend
  role input and reports them, in the order it used, as
  `NodeResult.procedure_results[].role_sample_ids` (exactly the requested
  roles, non-empty, unique, disjoint from `sample_ids`).
- **Package and record.** The procedure result records `role_inputs` and
  `role_sample_ids`, and both enter its `result_fingerprint`. The package and
  the record record `procedure_references`: requirement key, ordered sample
  IDs and relations of each reference. `input_data_identities` holds one
  identity per binding, reference included. Validation requires a
  procedure-only plan, exact coverage of the plan's role bindings, rows equal
  to the relations, and no sample or origin shared with the training rows.
- **Replay (PREDICT).** The cohort is scored against the recorded reference,
  never against itself and never pooled with it. The caller must re-bind each
  recorded reference with an envelope whose relations and identity equal the
  REFIT ones; the provider serves the recorded rows in the recorded order. A
  missing or changed reference, and a cohort sharing a sample or origin with
  it, are refused.
- **Bytes.** All new fields are omitted when empty. X-only packages, records,
  tasks, results and fingerprints keep their bytes. The new fields are a wire
  and schema change (0.7.x readers refuse them with `deny_unknown_fields`),
  so they ship in the minor 0.8.0.

The PyO3 in-process entry points, the Rust explicit provider and the WASM
REFIT entry point accept explicit references. The Python, R, Octave and model-free
WASM role hosts can consume them when the controller manifest admits the role.
The CLI validates the resulting records against their package and a re-fit
record with `validate-procedure-record`. A chart's reference port is served only
in a no-fold REFIT or PREDICT from an explicitly bound reference. Admission
rejects inputs outside the chart profile, such as sample weights or blocks.

### Target role on a chart procedure

Supervised backend procedures (for example `diagnostics.regression_metrics`,
`diagnostics.pls_diagnostics`, `diagnostics.approximate_press` or
`utilities.moments`) take the target `y` of the rows they describe. The backend
pairs `y` with `X` row for row, so the target is not a separate population:
it is the target of the procedure rows.

- **Declaration.** A chart terminal procedure declares
  `role_inputs: {"y": "<input_port>"}`: the target role names the
  procedure's own input port (`x`), never another port. The DSL compiler
  adds no port for it. It combines with a reference role, for example
  `diagnostics.pls_monitoring` binds `{"y": "x", "target_domain":
  "x_reference"}`: PLS is fitted on `x` and `y`, and the reference rows are
  monitored against its control limits.
- **Admission.** `ControllerManifest.terminal_procedure_roles` lists `y` like
  any routable role. The controller must admit every input required for execution.
- **Target proof (REFIT).** The training envelope of the input must attest
  `target_content_fingerprint`; the capture refuses an input read with a
  target role without it (`requires an attested target content
  fingerprint`), and the package validation refuses a package whose
  `input_data_identities` entry lost it. The input identity carries the proof.
- **Dispatch.** The task carries `role_inputs: {"y": "x"}` and no extra view.
  The host reads the targets of the `data:x` rows from its own target store,
  by sample ID and in the row order of the view, passes them as the backend
  `y` input (a matrix, one row per procedure row) and reports
  `role_sample_ids.y`: the rows whose targets it passed, which must equal
  `sample_ids` in order. A host without a target for a row refuses the task;
  a reversed, missing or truncated report is refused by DAG-ML.
- **Replay (PREDICT).** The cohort is scored with its own targets: replaying a
  selected procedure that binds `y` requires an `external_test` predict
  cohort, whose envelope attests target content. An `inference` cohort is
  refused before dispatch (`requires an external_test predict cohort with
  attested target content`). The REFIT targets are never reused for the
  cohort.
- **Bytes.** No new field: `y` is a new admissible key of the existing
  `role_inputs`, `role_sample_ids` and `terminal_procedure_roles` maps (their
  schemas add it to the key enums). Packages, records, tasks and results
  without it keep their bytes and fingerprints; 0.8.0 candidate readers that
  only know `target_domain` refuse a `y` key.

### Feature coordinates on a chart procedure

A chart that uses the feature coordinates of its raw input declares
`role_inputs: {"axis": "x"}`, using the actual name of its input port.
The host reads one finite binary64 coordinate per column, in the same order as
the feature matrix. It forwards those values to the backend in the unit declared by
the input and expected by the operator. For example, the Signal Type Detector
reads wavelengths in nanometres.

The role adds no Data port. The bound input's content fingerprint covers the
coordinates alongside the feature rows. The controller admits `axis` in
`terminal_procedure_roles` and refuses a missing or misaligned axis before
calling the backend. A feature axis has no entry in `role_sample_ids`. REFIT and
PREDICT each use the axis of their respective input. A replay source must
provide those coordinates along with its rows.

### Row-paired int64 roles on a chart procedure

Statistical backend procedures such as `diagnostics.adjusted_rand_index`,
`diagnostics.cluster_jaccard_matrix`, `diagnostics.permanova`,
`diagnostics.permdisp`, `diagnostics.energy_distance`,
`diagnostics.group_means`, `diagnostics.variance_components` and
`diagnostics.factor_association_exact` read signed int64 categorical operands
of the rows they describe: `labels` (the first operand: a class, factor, term
or partition) and `groups` (the second: a group, stratum, condition or
partition). `fold_ids` records the fold assignment of each calibration row
for a cross-validated procedure. These values belong to
the procedure rows, row for row;
unlike the target, they are typed integers that must never pass through
binary64, and no envelope field attests them. They are therefore bound as
explicit typed inputs of their own.

- **Declaration.** A chart terminal procedure declares
  `role_inputs: {"labels": "<port>", "groups": "<port>"}`. Each row-paired
  role names a distinct raw Data input port of the chart (directly bound, fed
  by no edge, never the procedure input) with representation
  `sample_metadata` (the DMD per-sample metadata representation, here one
  signed int64 field); the DSL compiler gives it that representation. One port
  holds one role for every procedure of the chart. A paired role combines with
  `y` (`diagnostics.factor_association_exact` binds `{"y": "x", "labels":
  "x_labels"}`).
- **Admission.** `ControllerManifest.terminal_procedure_roles` lists
  `labels`, `groups`, and `fold_ids` like any routable role.
- **Paired target domain.** Transfer Metrics compares corresponding
  observations in two feature matrices. Its backend operand `X_target`
  is exposed in the chart as `paired_target_domain` on a separate
  `tabular_numeric` port, with the same feature width as the primary
  matrix. The host joins by sample ID. The binding, record and replay
  rules below apply to these binary64 rows as well as to integer operands.
  Ranking uses the same paired role when some candidate scores are absent.
  Its paired port holds the zero-or-one presence matrix. With complete
  blocks, the procedure can omit that port.
  Use `target_domain` for procedures with an independent population.
- **Binding (REFIT).** The paired input is supplied by requirement key with
  the existing role-input channel (`procedure_references_json` in PyO3,
  `ProcedureReferenceInput` and
  `ExplicitPhaseDataProvider::with_procedure_role_inputs` in Rust): its own
  attested envelope (schema, plan, relation and `data_content_fingerprint`,
  the identity of the exact input values) and ordered sample IDs. Its rows
  must be exactly the REFIT procedure rows, in the training order, with the
  training relations, and its schema/plan identity must differ from the
  primary input. A reordered, missing, extra or unsupplied paired input is
  refused before dispatch. The scheduler serves it on `data:<port>` and checks
  that the view rows equal the procedure rows in order.
- **Dispatch.** The host reads one exact signed int64 value per row of the
  `data:<port>` view from its typed source, by sample ID, passes them as the
  corresponding backend operand and reports `role_sample_ids.<role>`,
  which must equal `sample_ids` in order. A host without a value for a row, or
  with a non-integer source, refuses the task.
- **Record.** The package and record list each paired input in
  `procedure_references` (rows equal to `training_sample_ids`) and in
  `input_data_identities`. An exact reproduction with other values is refused
  by the input identity even when the outputs are bit-identical (a relabeled
  partition gives the same Rand index).
- **Replay (PREDICT).** Refused before dispatch: the recorded values belong
  to the REFIT rows, and no replay input carries the paired values of another
  cohort.
- **Bytes.** The role names are keys of
  the existing `role_inputs`, `role_sample_ids` and
  `terminal_procedure_roles` maps (their schemas add them to the key enums).
  Other packages, records, tasks and results keep their bytes and
  fingerprints.

## Raw-artifact callback protocol for C and WASM hosts

The existing C `DagMlControllerVTable.invoke` and WASM `js_invoke` callbacks
also carry `PortableArtifactBridgeTask` JSON when a controller emits an artifact
with `backend: "raw"`. This adds no fields to the C vtable or request structs.
Each request has `operation` and `schema_version: 1`; its response must be a
`PortableArtifactBridgeResult` JSON string with the matching operation and
version:

| Request operation | Request fields | Response operation | Response fields |
| --- | --- | --- | --- |
| `export_artifact_payload` | `artifact_id` | `exported_artifact_payload` | `payload`: nonempty byte array |
| `hydrate_artifact_payload` | `request`: artifact materialization request, `payload`: byte array | `hydrated_artifact_payload` | `handle`: nonzero handle owned by the controller |
| `release_hydrated_artifact_payload` | `handle` | `released_hydrated_artifact_payload` | none |

The core exports every raw REFIT artifact into the signed package. On PREDICT,
it hydrates payloads with the owning controller, uses the returned handles for
that invocation, and releases them even when execution fails. The host callback
must serialize raw bytes as JSON integers in `0..255`. A fresh host can replay
the package with an empty sidecar-handle map when all artifacts are raw. The
package validates each raw payload against its artifact `size_bytes` and
SHA-256 `content_fingerprint`, even if a caller recomputes the outer package
fingerprint. The ordinary `NodeTask`/`NodeResult` callback protocol remains unchanged for
non-raw artifacts. Controllers that do not support raw payload operations
should return a validation error; the package capture or replay then fails.

[Core](https://github.com/GBeurier/nirs4all-core) owns native controllers, binary inspection and numerical execution.
