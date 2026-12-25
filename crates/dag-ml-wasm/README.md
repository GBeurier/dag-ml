# dag-ml WASM bindings

Browser-friendly bindings for DAG-ML JSON contracts.

The WASM package exposes validation, DSL compilation, execution-plan
construction and synchronous host-controller execution over UTF-8 JSON strings.
Artifacts and data-buffer ownership remain outside the binding.

[Core](https://github.com/GBeurier/nirs4all-core) owns native controllers, binary inspection and numerical execution. The npm package retains the artifact inspector and procedure results adapters.

For parallel browser HPO, call `host_hpo_search_parallel_json` with a
dispatcher that returns a Promise for each serialized candidate task. Each Web
Worker loads its own WASM instance and calls `host_hpo_evaluate_worker_task_json`
with candidate-local controller state. The core dispatches a whole trial window
before awaiting results, validates scores and checkpoints, then tells the
optimizer in trial order. `host_hpo_search_json` remains the synchronous
single-worker route. For progressive pruning, tagged fold tasks call
`host_hpo_evaluate_worker_fold_json` and return to the coordinator after each
fold; pruned candidates never execute later folds. Complete candidates run one
full native FIT_CV pass for the exact global OOF result. Optimizer replies and
worker result strings use strict TCV1 JSON; workers must relay their native
result strings verbatim. The fold-result decoder is also strict.

The HPO search request and data envelope, and the task, request and envelope
accepted by the worker task and fold evaluators, use the existing strict TCV1
JSON boundary. Malformed inputs report `runtime_validation` with the labels
`host HPO worker task`, `host HPO request`, or `host HPO envelope` before the
local host callback. Open parameter and descriptor maps and additive envelope
content remain open. This rule does not apply to the separately decoded
controller manifests. An envelope's additive fields are still subject to the
schema of its version; the v2 unknown-root discrepancy remains separate.

Integer-form tokens must fit the TCV1 signed or unsigned 64-bit range. This
changes some otherwise valid JSON spellings: JavaScript `JSON.stringify` emits
out-of-range integer tokens for finite integral values `2^64 <= x < 1e21` and
`-1e21 < x <= -2^63`, including `-(2**63)`. For those floating-point values,
provide a JSON token with `.0` or an exponent, such as `100000000000000000000.0`
or `1e+20`; the boundary does not rewrite input. Typed failures at these HPO
inputs now carry the labels above rather than the old serialization category
and line/column text. A worker refusal recorded in a failed checkpoint can
therefore produce a different checkpoint fingerprint.
A JavaScript `Error` thrown or rejected by a host callback is recorded as
`name: message`; its `stack` is never read. Failed-trial checkpoints recorded
from such an Error therefore get a new fingerprint. Stored checkpoints keep
their recorded text.
A controller callback says that the operator itself failed with an `Error` whose
property `code` is `"operator_failure"`. In a comparison of several variants this
variant is left out and the others go on. Every other error stops the run.
JavaScript's existing `JSON.stringify(-0)` behavior emits `0`; use a raw
`-0.0` token when the floating-point sign must reach the owner.

`contract_manifest_json()` returns a stable JSON manifest with the package
version, supported contract ids, exported Python/WASM function names and shared
fixture digests. Browser integrations should check it before accepting cached
pipelines or persisted `nirs4all-core` workspaces.

## Build

```bash
cargo test -p dag-ml-wasm
node_out_dir="$PWD/target/wasm/dag-ml-wasm"
wasm-pack build crates/dag-ml-wasm --target nodejs --out-dir "$node_out_dir" --release
node scripts/smoke_wasm_bindings.cjs "$node_out_dir"
web_out_dir="$PWD/target/wasm-web/dag-ml-wasm"
wasm-pack build crates/dag-ml-wasm --target web --out-dir "$web_out_dir" --release
node scripts/smoke_wasm_web_bindings.mjs "$web_out_dir"
```

## JavaScript Surface

```js
import init, {
  LocalImplementationRegistry,
  contract_manifest_json,
  loss_execution_attestation_json,
  validate_pipeline_dsl_json,
  compile_pipeline_dsl_artifact_json,
} from "./pkg/dag_ml_wasm.js";

await init();
const manifest = JSON.parse(contract_manifest_json());
validate_pipeline_dsl_json(JSON.stringify(dsl));
const artifact = JSON.parse(compile_pipeline_dsl_artifact_json(JSON.stringify(dsl)));
```

Local JavaScript losses and metrics are retained by a WASM registry and never
serialized into DAG-ML contracts:

```js
const implementations = new LocalImplementationRegistry();
implementations.register_loss(JSON.stringify(lossReference), weightedLoss);

const loss = implementations.resolve_training_loss(
  JSON.stringify(trainingLossRole),
  "FIT_CV",
);
const value = loss(target, prediction);
const attestation = JSON.parse(
  loss_execution_attestation_json(JSON.stringify(trainingLossRole), "FIT_CV"),
);
```

Controllers should bind from the native `NodeTask` rather than resolving a
role and constructing lineage independently:

```js
const binding = implementations.bind_training_loss(
  JSON.stringify(nodeTask),
  0,
);
const loss = binding.invoke;
const value = loss(target, prediction);
const requiredAttestation = JSON.parse(binding.required_attestation_json);
binding.free();
```

The role index is zero-based. Binding validates that the task's ordered loss
requirements exactly match its active roles. A controller may copy the returned
attestation into `NodeResult.lineage.loss_attestations` only after `loss(...)`
returns successfully.

For scheduler execution, lower the roles into the native plan and execute that
plan rather than rebuilding a loss-free campaign plan:

```js
const planJson = build_execution_plan_with_training_losses_json(
  planId,
  JSON.stringify(graph),
  JSON.stringify(campaign),
  JSON.stringify(controllerManifests),
  JSON.stringify(trainingLossRoles),
);

const resultsJson = execute_execution_plan_phase_json(
  planJson,
  JSON.stringify(controllerManifests),
  runId,
  rootSeed,
  "FIT_CV",
  (controllerId, taskJson, exactSeed) =>
    controller.invoke(controllerId, taskJson, exactSeed),
);
```

The native lowerer replaces all plan loss roles, groups them by node and sorts
them canonically before validating controller capabilities. At execution, every
manifest embedded in the plan must exactly match the independently supplied
trusted controller registry before any callback runs. The scheduler then checks
that each callback result contains exactly the task's required loss attestations
in the same order.

The callback's `exactSeed` argument is a decimal string (or `null`), avoiding
precision loss for native `u64` seeds beyond JavaScript's safe-integer range.
The callback may set `NodeResult.lineage.seed` to `null`; the WASM bridge then
injects the authoritative native seed before scheduler validation. The returned
`resultsJson` still contains native numeric `u64` values; use a lossless JSON
integer parser, or preserve the raw JSON, when inspecting lineage seeds exactly.

For host hyperparameter search, `host_hpo_search_json(planJson, manifestsJson,
envelopeJson, requestJson, checkpointJson, controller, optimizer)` runs the same
sequential native search as Rust and PyO3. The `controller` has the signature
shown above. The synchronous `optimizer(operation, payloadJson)` must return a
strict TCV1 JSON string: `ask` returns `{"params": {...}}` or `{"params": null}`;
`report_intermediate` returns `{"prune": true|false}`; `tell`, `pruned`,
`fail`, and `prepare_terminal` return `{"ok": true}`; `checkpoint` returns
`{"continue": true|false}`. `prepare_terminal` receives a sealed prospective
checkpoint before an optimizer transition, so a browser host should persist it
durably before replying. To resume, pass the last published native checkpoint
as `checkpointJson` and reconcile any prepared optimizer transition first with
`recover_host_hpo_checkpoint_json(checkpointJson, preparedJson, interruptedJson)`;
use `"null"` and `"[]"` when there is no prepared terminal or interrupted trial.
This export runs one candidate at a time; the parallel export above delegates
worker execution to the browser host.

JavaScript serialization can emit a finite number as an integer token outside
TCV1's signed/unsigned 64-bit range. For example, `JSON.stringify(-(2**63))`
produces `-9223372036854776000` even though -2^63 itself is representable. Values
such as `2e19`, `-1e19`, and `9.99e20` can similarly produce refused tokens.
When used as optimizer parameters, such a reply aborts the search; hosts must
provide valid numeric tokens. No serializer conversion is performed by the bridge.

JavaScript-local descriptors use `binding:javascript` and a `host_local` or
`portable_registered` lifecycle. A Web Worker must populate its own registry;
functions are not cloned, posted, or embedded in replay artifacts. Resolution
is rejected when the exact descriptor or phase does not match.

Rust-side validation failures are returned as JSON strings with the ADR-11
descriptor fields `category`, `code`, `severity`, `message`,
`remediation_hint` and `context`.

WASM exported text arguments accept primitive JavaScript strings with well-formed UTF-16; optional text arguments also accept `null` or `undefined`. Callback exceptions with lone UTF-16 surrogates are reported using the lossless `ill_formed_utf16("...")` diagnostic token. Generated glue and its WASM module ship as a pair; direct raw WASM exports are unsupported. Cyclic arrays, graphs beyond 1,024 nodes and arrays with a custom `toStringTag` use bounded fallback diagnostics.

## Ordered template expansion

Call `expandTemplate(requestJson, start?, stop?)` with the original UTF-8 JSON
text as a primitive JavaScript string. The request names the
`ordered-python-v1` profile and provides an ordered `template`, a non-negative
integer or null `seed`, and non-negative integer `entropy`. The bridge
returns the native JSON page with the effective seed and entropy, fingerprint,
total count, and ordered variants with absolute indices, values, and choice
traces.

```js
const request = await fetch("./ordered_template_python_v1.json").then((response) => response.text());
const pageJson = expandTemplate(request, 1, 3);
```

The start is zero-based and inclusive, and the stop is exclusive. Omit start
for zero or stop for the end of the expansion. Explicit ordinals must be JavaScript
numbers that fit the unsigned 32-bit WASM index range. Malformed JSON,
unsupported profiles, and invalid bounds return structured errors. To retain object-key order and exact
numeric literals, pass the original request text and retain the page as JSON
text or parse it with a lossless parser. JavaScript numbers cannot represent all
native 64-bit integer values, and JavaScript object enumeration can reorder
integer-like keys.
