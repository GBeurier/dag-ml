# Initial full-refit package V1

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
replay. A raw native
artifact includes its bytes in `raw_artifact_payloads`; a host artifact is
marked `HostSidecar` and needs its separately persisted sidecar for replay.
The package itself does not claim to contain host model bytes.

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
`{"operation":"export","artifact_id":...}` and returns a nonempty byte list.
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

A `model` step can declare `terminal_procedures`: catalog Methods generic
procedures (diagnostics, utilities) run on one of its terminal data ports. A
`chart` step can declare them on its raw Data input instead (see
[Model-free procedures on raw input](#model-free-procedures-on-raw-input)). For
example:

```json
"data_output_ports": [{"name": "x_transformed", "representation": "tabular_numeric"}],
"terminal_procedures": [{"name": "hotelling_t2", "operator": "n4m:utilities.hotelling_t2",
                         "input_port": "x_transformed", "params": {"n_components": 3}}]
```

DAG-ML does not compute procedures and does not read feature values. The host
controller that owns the input buffer runs the procedure through its Methods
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
  nothing by default. A host derives the list from the Methods manifest that it
  loaded with `n4m_terminal_procedure_refs` (Python and WASM:
  `n4m_terminal_procedure_refs_json`). The function admits a method only when
  its `kind` is `procedure`, its roles include `generic`, and every declared
  input is `none` or `optional`, so the method needs only X. A manifest entry
  without `kind` or `inputs` is not admitted. DAG-ML does not load Methods, so
  the admission is only as current as the manifest that the host supplies.
- **Request.** Only an initial full-refit capture or replay selects procedures,
  in REFIT and PREDICT. The capture requests every procedure bound by the
  package. A replay requests only the procedures named in its `output_ids`.
  `NodeTask.terminal_procedures` lists `{port_name, operator, input_port,
  params}` in package binding order (sorted by `output_id`). All other tasks omit the field.
- **Result.** For each request, the controller returns exactly one
  `NodeResult.procedure_results` entry, and nothing else:
  `{port_name, sample_ids, outputs}`. `sample_ids` are the input rows: the
  package `training_sample_ids` in REFIT, and the cohort
  `physical_sample_ids` in PREDICT, in order. `outputs` are the native Methods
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
{"kind": "chart", "id": "chart:diagnostic", "operator": {"type": "MethodsDiagnosticChart"},
 "terminal_procedures": [{"name": "diagnostic", "operator": "n4m:utilities.hotelling_t2",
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

Archived Methods qualification cases are Core `.n4a` containers whose
`dataset.json` holds only `fit.x` and its sample IDs. The reference harness
records their content as follows. `data_content_fingerprint` is the dataset
artifact identity fingerprint (`sha256.raw.v1` of `dataset.json`, schema
`nirs4all-methods.pipeline-qualification.dataset`). `schema_fingerprint` and
`plan_fingerprint` are canonical JSON SHA-256 values that the harness declares
from the artifact schema, the `fit.x` field, dtype and width, and the
container member view. No DMD producer emits envelopes for `.n4a` datasets
yet. The target is `null`. The archived SDK result fields are a projection of
the native outputs: same-named fields must be bit-equal, and the harness
reports renamed fields (for example `t2` for `hotelling_t2`, `lof_values` for
`lof`) with the native output each one equals.

Without `role_inputs`, a procedure receives only the input port matrix. It
receives no `y`, groups, axis, target domain or fold ids. Manifest admission
refuses a Methods procedure that requires one of these before dispatch. A
controller that admits one anyway gets a native Methods refusal, for example
`missing required fit input 'y'`. Such a procedure describes only the rows of
its invocation: the training rows in REFIT, and the cohort in PREDICT. For
example, a PREDICT Hotelling T² is computed on the cohort's own decomposition.
A chart procedure that scores rows against a separate reference population
binds it explicitly as a reference role (next section).

**Runtime identity.** Methods results depend on the loaded library (revision,
build options, BLAS). The reference host declares as `controller_version` the
library that its binding actually loaded:
`n4m-abi-<abi>+methods-<version>+rev.<git revision>+lib-sha256.<file digest>`.
The version enters the controller manifest, and therefore the plan, package
and record fingerprints. The host refuses a task whose signed
`controller_version` differs from its loaded runtime, and a state hydration
whose fitted runtime differs. A re-fit that honestly declares another runtime
has another recipe, so it is refused as a reproduction. Only the host knows
which library it loaded, so this check belongs to the host: DAG-ML compares
identities but cannot inspect a library. A host that misreports its runtime
is outside what DAG-ML can detect.

`examples/adapters/methods_procedure_python_controller.py` is the reference
Python host. `benchmarks/cross_binding/qualify_terminal_procedures_python.py` in the Methods repository qualifies it live
against a pinned Methods library. It covers the results-only archive, a cold
re-fit in a fresh process, a runtime swap and the review counterexamples.
`benchmarks/cross_binding/qualify_raw_procedures_python.py` in the Methods repository qualifies model-free chart
procedures on archived raw-input `.n4a` cases: no fit, fit-free packages, a
results-only cold re-fit in a fresh process, a self-referenced PREDICT replay
(bit-equal to a direct Methods call in cohort order, and to the REFIT result
only for the canonical-order cases), and capability refusals.
`examples/fixtures/training/initial_full_refit_procedure_record.v1.json`
(generated by `scripts/generate_initial_refit_procedure_fixture.py`) is the
synthetic cross-binding fixture. Its `procedure_only` section holds a
model-free chart capture, and its `procedure_reference` section a chart
capture with a bound reference role.

### Reference roles on a chart procedure

Some Methods procedures take a second population: the reference that the
procedure fits on or compares against, while the procedure rows are only
scored. Methods names this input role `target_domain` (`X_target` in its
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
  admitted `n4m:<method_id>` to its routable roles, `required` or `optional`.
  A procedure that declares `role_inputs` must be listed there with each bound
  role, and every `required` role must be bound; otherwise planning refuses it
  before dispatch. A procedure without `role_inputs` keeps the X-only
  `terminal_procedures` admission, so a procedure whose reference is required
  cannot run without it. `n4m_terminal_procedure_role_refs` derives the
  candidates from a Methods manifest: generic procedures whose only non-`none`
  inputs are routable roles. A host keeps only the procedures whose reference
  semantics it has established. The reference Python host admits
  `diagnostics.local_density`, `diagnostics.pca_reference_qc` and
  `diagnostics.spectral_reference_qc`; it excludes `utilities.transfer_metrics`,
  whose Procrustes and trustworthiness metrics pair source and target rows by
  position, which an identity-addressed disjoint reference cannot express.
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
  the node's training relations. The host passes those rows as the Methods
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

`benchmarks/cross_binding/qualify_reference_procedures_python.py` in the Methods repository qualifies the archived Methods
`.n4a` cases whose only auxiliary input is `auxiliary.target_domain`. The
archive stores no reference sample IDs, so the harness declares them
(`<case>-target_domain-<i>`, 1-based archived row order) and puts this rule
into the reference plan fingerprint. The reference schema fingerprint names
the `auxiliary.target_domain` field. For each case it checks the REFIT result
bit for bit against a direct Methods call `run(X, X_target=R)` and the
archived SDK fields, a byte-identical cold re-fit in a fresh process (also
validated by the CLI), fit-free PREDICT replays of the full query cohort and a
strict subset against the recorded reference, and the negative controls
above. Per-sample agreement of row outputs across the two cohorts is recorded
as an observation, not a contract: Methods declares no row axis.

### Target role on a chart procedure

Supervised Methods procedures (for example `diagnostics.regression_metrics`,
`diagnostics.pls_diagnostics`, `diagnostics.approximate_press` or
`utilities.moments`) take the target `y` of the rows they describe. Methods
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
  any routable role; `n4m_terminal_procedure_role_refs` derives the
  candidates whose only non-`none` inputs are routable roles (`y`,
  `target_domain` and the row-paired roles below). A procedure
  whose manifest also lists another input (`sample_weight`, `fold_ids`,
  `axis`, ...) as `required` or `optional` is not derived, so no host
  silently drops an input.
- **Target proof (REFIT).** The training envelope of the input must attest
  `target_content_fingerprint`; the capture refuses an input read with a
  target role without it (`requires an attested target content
  fingerprint`), and the package validation refuses a package whose
  `input_data_identities` entry lost it. The input identity carries the proof.
- **Dispatch.** The task carries `role_inputs: {"y": "x"}` and no extra view.
  The host reads the targets of the `data:x` rows from its own target store,
  by sample ID and in the row order of the view, passes them as the Methods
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

Scope. The target role needs no extra binding, so the core checks run in
every entry point that executes a chart procedure; the qualified route is the
PyO3 in-process REFIT and replay with the reference Python host and the
Octave procedure profile (`benchmarks/cross_binding/qualify_procedure_roles_hosts.py` in the Methods repository).
Hosts must admit the role in their manifest: the reference Python host, the
Octave and R procedure profiles and the WASM chart host (in role mode, see
"WASM host") do; a host whose manifest admits no role refuses a declaration
that binds one at planning.

### Feature coordinates on a chart procedure

A chart that uses the feature coordinates of its raw input declares
`role_inputs: {"axis": "x"}`, using the actual name of its input port.
The host reads one finite binary64 coordinate per column, in the same order as
the feature matrix. It forwards those values to Methods in the unit declared by
the input and expected by the operator. For example, the Signal Type Detector
reads wavelengths in nanometres.

The role adds no Data port. The bound input's content fingerprint covers the
coordinates alongside the feature rows. The controller admits `axis` in
`terminal_procedure_roles` and refuses a missing or misaligned axis before
calling Methods. A feature axis has no entry in `role_sample_ids`. REFIT and
PREDICT each use the axis of their respective input. A replay source must
provide those coordinates along with its rows.

### Row-paired int64 roles on a chart procedure

Statistical Methods procedures such as `diagnostics.adjusted_rand_index`,
`diagnostics.cluster_jaccard_matrix`, `diagnostics.permanova`,
`diagnostics.permdisp`, `diagnostics.energy_distance`,
`diagnostics.group_means`, `diagnostics.variance_components` and
`diagnostics.factor_association_exact` read signed int64 categorical operands
of the rows they describe: `labels` (the first operand: a class, factor, term
or partition) and `groups` (the second: a group, stratum, condition or
partition). `fold_ids` records the fold assignment of each calibration row
for a procedure such as `aom_pop.aom_chain_scores`. These values belong to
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
  `labels`, `groups`, and `fold_ids` like any routable role. `n4m_terminal_procedure_role_refs`
  derives them from the Methods manifest.
- **Paired target domain.** Transfer Metrics compares corresponding
  observations in two feature matrices. Its Methods operand `X_target`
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
  corresponding Methods operand and reports `role_sample_ids.<role>`,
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

Scope. The qualified route is the PyO3 in-process REFIT with the reference
Python host, the Octave procedure profile and the R procedure profile
(`benchmarks/cross_binding/qualify_procedure_paired_roles_hosts.py` in the Methods repository). Both process profiles
read each paired port from a closed `paired.<port>` source (sample IDs and an
`int64-le` sidecar bound by shape and SHA-256). Octave passes the values to
`n4m.procedure` as the `labels`/`groups` aux operands; R converts each 8-byte
value to its exact signed decimal text (never through a double) and passes it
to the Methods R binding's `n4m_run_typed` (Methods commit c6291441 and later
accept signed decimal int64 text for these roles). The WASM REFIT entry
`execute_initial_full_refit_with_procedure_references_json` supplies the paired
inputs, and the WASM chart host passes the values to Methods as `BigInt64Array`
(see "WASM host"); The Methods qualification driver runs the same cases there. The CLI process REFIT and the C ABI do not supply role inputs, so
a declaration that binds one is refused for them.

### R and Octave hosts

The R and Octave Methods adapters implement the same model-free chart path
over the published JSONL process frames. A controller manifest whose
`operator_kind` is `chart` selects the procedure profile of
`examples/adapters/octave_methods_roles_adapter.m`
(`controller:methods.octave.diagnostic-chart`) or
`examples/adapters/r_methods_multimodal_adapter.R`
(`controller:methods.r.diagnostic-chart`). Each profile:

- reads one named source as an exact SHA-256-bound row-major binary64
  sidecar, so any value, non-finite included, reaches Methods unchanged;
- joins the task's `data_views` rows to that source by sample ID, and refuses
  an unknown sample ID, an input port other than `x`, a procedure missing from
  its manifest, a fit phase, an artifact or prediction input, and a task signed
  for another Methods runtime;
- runs each requested procedure once on those rows and returns the native
  entries, in native order, as typed `procedure_results`, with a passthrough
  `x_out` data handle and no artifact, prediction or target;
- writes every double itself, with 17 significant digits and the `NaN`,
  `Infinity` and `-Infinity` tokens, and an int64 beyond 2^53 - 1 as its
  decimal string.

An Octave entry point can explicitly supply a `host_procedures` struct with
raw-input operator IDs, a synchronous `run(operator, params, X)` handler and
the SHA-256 of the executing adapter. Each operator must appear in the signed
manifest. The handler returns the same typed entries as the Methods procedure
binding. The controller adds the adapter digest to its version for REFIT and
replay.

The Octave profile also routes the named roles of a chart procedure that its
manifest admits in `terminal_procedure_roles`. Its configuration may add
`targets` (`{sample_ids, rows}`, a binary64 sidecar of one target row per
sample ID) and `references` (`{<port>: {source_id, sample_ids, rows}}`).
For `y` it requires the role to name the input port `x`, passes the targets
of the `data:x` rows by sample ID and in view order as the Methods `Y`, and
refuses a row without a target. For `target_domain` it requires exactly the
views `data:x` and `data:<port>` of the declared ports, joins the reference
rows by sample ID from that port's source, refuses an overlap with the
procedure rows and passes them as the Methods reference (`X_target`). It
reports `role_sample_ids` and adds the role matrices' digests to its
lifecycle audit.

The R profile routes the target and the row-paired roles that its manifest
admits in `terminal_procedure_roles` (a manifest that admits another role,
such as `target_domain`, is refused at start). Its configuration may add
`targets` (`{sample_ids, encoding, file, shape, sha256}`, a binary64 sidecar
of one target row per sample ID) and `paired` (`{<port>: {source_id,
sample_ids, encoding: "int64-le", file, shape: [n, 1], sha256}}`). It requires
exactly the views `data:x` and `data:<port>` of the requested role ports. For
`y` it passes the targets of the `data:x` rows by sample ID and in view order.
For `labels`/`groups` it requires the role view rows to equal the procedure
rows in order, joins each value by sample ID (a row without a value is
refused) and passes its exact decimal text. It reports `role_sample_ids` and
audits `y_sha256` and `<role>_int64_sha256` (the little-endian bytes of the
values it passed).

Each host states the runtime it loaded as `controller_version`, read from the
library file it mapped (`/proc/self/maps`, so Linux only) and the binding:

- R: `n4m-abi-<abi>+methods-<version>+rev.<git revision>+lib-sha256.<file digest>`,
  the same string as the Python reference host;
- Octave: `n4m-abi-<abi>+methods-<version>+lib-sha256.<file digest>`. The
  Octave binding exposes no git revision, so the file digest names the build.

Binding constraints found by the qualification:

- The Methods R binding's `n4m_run` returns int32 vectors, int64 vectors and
  scalars all as R doubles, so the native kind, which the result fingerprint
  binds, is not recoverable from it. The R profile therefore requires the
  Methods R package's `n4m_run_typed` (Methods commit 7381cf8e and later),
  which reads the same generic C ABI result and returns each entry with its
  native kind: double matrices with their shape, scalars without `dim`, int32
  vectors as R integers and int64 vectors as exact decimal text. It refuses to
  start with a Methods R package that lacks it. The adapter loads no native
  code of its own; its runtime acknowledgement names the Methods R package
  version and the digest of its binding (`methods_r_binding_sha256`). An
  earlier revision of this profile used a temporary C transport of its own.
- The Octave profile requests `n4m.procedure(..., 'typed')`. This preserves
  the distinction between a scalar and a 1×1 `double_matrix` in the result
  fingerprint, including one-sample T² and one-component PRESS results.
- Octave 10.3 `jsondecode` is not correctly rounded, and `jsonencode` writes
  `-0`, `1e-20` and `1e300` as `0`, `0` and `-9223372036854775808`. The
  Octave profile therefore re-reads each parameter number token with the C
  library parser and formats its outputs itself.

`benchmarks/cross_binding/qualify_procedure_hosts_r_octave.py` in the Methods repository qualifies both hosts against the
archived Python raw-input bundles on the same Methods library. For every case
it runs the recipe with the host controller through the DAG-ML initial full
refit and requires:

- a fit-free package with the Python `input_data_identities`;
- the Python typed outputs and `result_fingerprint`;
- in a fresh process with a new host process, a cold re-execution that DAG-ML
  validates against the archived package and record;
- a self-referenced PREDICT replay equal to a direct Methods call in cohort
  order.

`record_fingerprint` is not compared across hosts, because the controller
identity is part of the plan. These hosts send no auxiliary Methods role
(`y`, labels, sample weights, groups, feature groups, blocks, axis, target
domain or `X_target`, fold ids). For example, LOF novelty is refused natively
for its missing `X_target`; reference roles are bound only through the Python
host so far. Augmented relation rows have not been exercised.

### WASM host

`dag-ml-wasm/n4m-procedure-chart` (`bindings/js/n4m_procedure_chart.mjs`) is
the same chart profile for the synchronous WASM `js_invoke` callback
(`controller:methods.wasm.diagnostic-chart`). It is constructed with a loaded
`@nirs4all/methods` module, the SHA-256 of the `n4m.wasm` bytes that module
instantiated, and one raw source `{sourceId, sampleIds, matrix}` (row-major
`Float64Array`). It applies the R/Octave rules above: it joins rows by sample
ID, refuses the same tasks, runs each admitted procedure once on the rows, and
returns the native entries in native order with their native kind and a
passthrough `x_out` handle. Its `manifest(dagMl)` admits procedures through
`n4m_terminal_procedure_refs_json` on the loaded Methods manifest, and a
parameter reaches Methods only with its manifest JSON type (no coercion).

- **Runtime identity.** `controller_version` is
  `n4m-abi-<abi>+methods-<version>+rev.<git revision>+lib-sha256.<n4m.wasm digest>`,
  the Python form with the digest of the WASM module. Only the host knows
  those bytes, so the caller states the digest.
- **Typed results.** The host takes the entries from the Methods JS owner
  reader `NativeProcedure.runTyped()`: native order and kind, double matrices
  with their native shape, int64 values as exact `BigInt`. It reads no result
  C ABI itself and refuses a Methods module without that reader. Its wire
  text keeps `-0.0`, writes `NaN`, `Infinity` and `-Infinity` as tokens, and
  writes an int64 beyond 2^53 - 1 as decimal text.
- **Lineage.** A lineage `record_id` longer than 128 bytes becomes
  `lineage:methods-procedure-chart:<sha256>`; it needs the synchronous
  `digest` option.
- **Role inputs.** With the `targets` option (`{sampleIds, matrix}`), the
  `paired` option (`{[port]: {sampleIds, values: BigInt64Array}}`) and
  `manifest(dagMl, inputPorts)` (the chart node's compiled input ports), the
  manifest declares those ports and admits in `terminal_procedure_roles` the
  procedures of `n4m_terminal_procedure_role_refs_json` whose roles are only
  `y`, `labels` and `groups`. A request then reads `y` as the targets of its
  own rows and each `labels`/`groups` port from its `data:<port>` view, whose
  rows must equal the procedure rows in order; values are joined by sample ID
  (a row without a value is refused) and reach `runTyped(X, y, {labels,
  groups})` without conversion. The result reports `role_sample_ids`. Without
  `inputPorts` the manifest, and every X-only chart, is unchanged. The paired
  inputs are supplied to
  `execute_initial_full_refit_with_procedure_references_json(plan, manifests,
  envelope, training_sample_ids, procedure_references, package_id, run_id,
  root_seed, js_invoke)` (the PyO3 `procedure_references_json` map), and
  `execute_initial_full_refit_json` keeps supplying none. Role inputs are
  qualified in REFIT; the WASM replay entry binds none.

Two WASM entry points keep the exact owner texts. JavaScript would otherwise
retype them (`0.0` becomes `0`), which gives another TCV1 identity:

- `build_explicit_phase_plan_json(dsl, envelope, manifests, phase,
  training_sample_ids?)` plans the exact DSL text through the core
  `build_explicit_phase_plan`. The PyO3 in-process phase uses the same
  function: plan `plan:<dsl id>:<phase>`, REFIT
  `explicit_training_sample_ids`, data-aware fan-out, resolved choices, one
  variant, no REFIT split. Compiling the graph and re-sending it from
  JavaScript values would change the recipe identity of any integer-valued
  double parameter. A recipe authored as a JavaScript object has already lost
  that typing, so it is another recipe than the same Python DSL.
- The `execute_initial_full_refit_json` outcome adds `procedure_record_json`,
  the exact record text, next to the parsed `procedure_record`. Store and
  validate this text.

`scripts/test_wasm_n4m_procedure_chart.mjs <package> <Methods JS dist>` checks
the host against real Methods WASM. It plans the typed fixture
`examples/fixtures/training/explicit_phase_chart_recipe.v1.json`, runs REFIT,
compares the record with a direct Methods call, replays PREDICT with a bounded
lineage id, and checks the host refusals.
The Methods qualification driver
`benchmarks/cross_binding/qualification_drivers/wasm_procedure_chart_roles.mjs`
runs request-described roles through the same host and REFIT entry.
`nirs4all-core` composes this host in
its WASM procedure-chart workflow and holds the Core-vs-Python parity fixture.

A host can also supply `hostProcedures` with a SHA-256 of its loaded adapter
module and a table of synchronous Methods handlers. This supports public
Methods APIs outside the generic procedure registry, such as masked
Preflight summaries. A handler receives the recipe parameters, the chart's
ordered input matrix and its sample IDs, and returns typed result fields.
The host declares each operator in its controller manifest and includes the
adapter digest in the controller version used for REFIT and replay. A host
adapter cannot replace an operator already declared by the Methods manifest.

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
