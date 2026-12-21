# DAG-ML MATLAB/Octave binding

`dagml.LocalImplementationRegistry` is the MATLAB-owned process-local
implementation registry. It retains loss and metric `function_handle` objects
under exact DAG-ML descriptors; executable objects are never written into DAG
JSON contracts.

```matlab
implementations = dagml.LocalImplementationRegistry( ...
    getenv('DAGML_NATIVE_LIBRARY'));
implementations.registerLoss(lossReference, @asymmetricLoss);

[value, attestation] = implementations.invokeTrainingLoss( ...
    nodeTaskJSON, 1, yTrue, yPred);
result.lineage.loss_attestations = {attestation};
```

The binding can also execute one native DAG-ML scheduler phase with
MATLAB-local controller callbacks:

```matlab
controllers = containers.Map();
controllers('controller:matlab-local') = @(controllerId, taskJson) ...
    runMatlabOperator(controllerId, taskJson, implementations);

results = dagml.executeExecutionPlanPhase( ...
    executionPlanJSON, controllerManifestsJSON, ...
    'run:matlab-local', 42, 'FIT_CV', controllers, ...
    getenv('DAGML_NATIVE_LIBRARY'));
```

`invokeTrainingLoss` accepts the exact `NodeTask` JSON emitted by DAG-ML. This
avoids ambiguous host round-trips for single-element JSON arrays. The MEX bridge
asks the DAG-ML C ABI to select the phase-filtered role and task-owned
attestation, then executes the function handle on MATLAB-owned values.
`PREDICT`, stale attestations, and invalid role indexes fail in the native core
before the function handle runs. Each MATLAB process, parallel worker, Octave
process, or replay process must load the DAG-ML native library and register its
own local functions.

`dagml.executeExecutionPlanPhase` runs the native sequential scheduler for a
validated `ExecutionPlan`, verifies trusted manifests before dispatch, and lets
callbacks return `NodeResult` structs or JSON. It is a local orchestration and
conformance bridge; long-lived native handle ownership remains with the opaque
training/replay APIs that retain controller registries.

Build the native library and MATLAB MEX bridge with:

```bash
cargo build -p dag-ml-capi --release
export DAGML_NATIVE_LIBRARY="$PWD/target/release/libdag_ml_capi.so"
```

```matlab
addpath('bindings/matlab');
buildNativeBinding
```

For GNU Octave on Linux:

```bash
mkoctfile --mex bindings/matlab/native/task_training_loss_binding.c \
  -o bindings/matlab/+dagml/taskTrainingLossBindingNative.mex
mkoctfile --mex bindings/matlab/native/execution_plan_phase.c \
  -o bindings/matlab/+dagml/executeExecutionPlanPhaseNative.mex
```

Run the binding test with GNU Octave:

```bash
octave --no-gui --quiet --eval \
  "addpath('bindings/matlab/tests'); local_implementation_registry"
```

For host hyperparameter search, `dagml.hostHpoSearch` calls the standalone
native scheduler through executable JSONL operator and optimizer adapters.
The three JSON files are an `ExecutionPlan`, `ExternalDataPlanEnvelope`, and
`HostHpoSearchRequest`:

```matlab
result = dagml.hostHpoSearch( ...
    'plan.json', 'envelope.json', 'hpo.json', ...
    './matlab-operator-adapter', './matlab-optimizer-adapter', ...
    'checkpoint', 'search.checkpoint.json', ...
    'operatorPersistent', true);
```

The executables can launch MATLAB or Octave and must implement the same
JSONL protocol as the [CLI examples](../../examples/adapters/). DAG-ML owns
trial scheduling, fold scoring, pruning, selection, and durable checkpoints.
The real Octave Ridge oracle in `crates/dag-ml-cli/tests/octave_hpo_ridge.rs`
qualifies that path through native OOF scoring, pruning and resume, selected
REFIT into a host-owned MAT sidecar, and fresh-process replay. Run it with
`DAGML_REQUIRE_HPO_OCTAVE=1 cargo test -p dag-ml-cli --test octave_hpo_ridge`
when `octave` is on `PATH`. The core records the MAT artifact and validates
its fingerprint; Octave alone serializes and loads the fitted model.
The wrapper is POSIX-only and accepts `parallelTrials = N`. DAG-ML starts an
isolated operator-adapter process per candidate and keeps optimizer callbacks
on the coordinator thread. Run its smoke with `addpath('bindings/matlab');
addpath('bindings/matlab/tests'); host_hpo_search` in MATLAB or Octave.

For a no-splitter pipeline, capture a signed initial REFIT package and replay
PREDICT on a separate V2 cohort through the native CLI:

```matlab
refit = dagml.initialFullRefit( ...
    'pipeline.json', 'controllers.json', 'train-envelope.json', ...
    'training-ids.json', './matlab-operator-adapter', 'full-refit.package.json');
prediction = dagml.predictInitialFullRefit( ...
    'full-refit.package.json', 'predict-envelope.json', ...
    './matlab-operator-adapter', 'artifact-handles.json', 'output-ids.json');
```

MATLAB/Octave retains host model sidecars. The replay adapter must resolve
exactly the artifact handles attested in the package. Run the wrapper smoke
with `addpath('bindings/matlab'); addpath('bindings/matlab/tests');
initial_full_refit`.

`dagml.cvRefitPredict()` runs a pipeline with CV, winner REFIT and PREDICT in
one native CLI session, returning the bundle, OOF averages and replay
prediction blocks. It keeps host model handles alive for that replay only;
the bundle JSON alone does not contain MATLAB/Octave model sidecars. Its smoke
is `addpath('bindings/matlab'); addpath('bindings/matlab/tests');
cv_refit_predict`.

For replay after restarting MATLAB/Octave, persist model sidecars in the host
and pass their exact invocation-local handle JSON to `dagml.replayBundle()`.
Its `envelopes` argument is a `containers.Map` from data key to V2 JSON path.
DAG-ML validates the artifact map against the bundle; the adapter reloads and
checks its sidecar bytes. The CLI's `--artifact-handles` selects this real
replay path; omitting it still uses mock handles for conformance examples.

## Compile a pipeline graph

`dagml.compilePipelineDslGraph(dslJson, nativeLibrary)` accepts exact canonical
or nirs4all-compatible DSL JSON and returns the decoded graph. It uses
`DAGML_NATIVE_LIBRARY` when the library path is omitted. `buildNativeBinding`
builds the compiler bridge. For GNU Octave:

```bash
mkoctfile --mex bindings/matlab/native/compile_pipeline_dsl_graph.c \
  -o bindings/matlab/+dagml/compilePipelineDslGraphNative.mex
octave --no-gui --quiet --eval \
  "addpath('bindings/matlab', 'bindings/matlab/tests'); shared_branch_terminal"
```

## Expand an ordered template

`dagml.expandTemplate` runs DAG-ML 0.13's `expand-template` command through a
POSIX shell. It accepts a MATLAB scalar string or character row containing the
original `ordered-python-v1` JSON request and returns the CLI page as a character
row. The request names the profile and includes the ordered template, seed, and
entropy. The binding converts text to and from UTF-8 without parsing the JSON.
Keep the response as JSON text to preserve key order and exact integer and
floating-point literals.

```matlab
request = fileread('examples/fixtures/ordered_template_python_v1.json');
pageJSON = dagml.expandTemplate(request, 'start', 1, 'stop', 3, ...
    'cli', 'dag-ml-cli');
```

The start is zero-based and inclusive, with default zero. The stop is exclusive,
with default `[]` for the end of the expansion. Use an exact integer scalar
or unsigned decimal text for ordinals beyond the safe range of floating-point
numbers. The CLI reports invalid profiles and page bounds. The JSON page
retains the effective seed and entropy, fingerprint, total count, and ordered
variants with choice traces and absolute ordinals.

Run the contract test with MATLAB or Octave after setting `DAG_ML_CLI` to the
CLI path, or putting `dag-ml-cli` on `PATH`.

```matlab
addpath('bindings/matlab', 'bindings/matlab/tests');
expand_template
```
