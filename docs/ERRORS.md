# Error handling

Check the entry point's status or return value first. For typed owner errors,
use the category and code for control flow. The message and remediation hint
are for people. Context can contain field names, IDs and counts.

| Entry point | Handling |
|---|---|
| Rust | Match the typed `DagMlError`. See [ADR-11](adr/ADR-11-error-taxonomy.md) for descriptor fields and stable numeric IDs. |
| C | Check the status, then inspect `error_out` when supplied. DAG errors carry descriptor JSON; some argument/JSON preflight failures return a human-readable string. Release the Rust-allocated string with `dagml_string_free`. See [C ABI](ABI.md) for result and callback ownership. |
| CLI | Handle a nonzero exit and capture stderr. CLI diagnostics are intended for people. |
| Python | Catch `dag_ml.DagMlError` or its category subclass on typed paths. Inspect descriptor attributes, and handle Python argument and conversion exceptions separately. |
| JS/WASM | Catch the thrown JS value at the boundary. Argument and callback conversions can fail alongside native contract errors. |
| R and MATLAB/Octave | Handle the adapter's own condition/exception or CLI wrapper failure. Use the C contract directly when the application needs C status and ownership semantics. |

C last-error accessors read the calling thread's last recorded failure. A
subsequent success leaves that record intact. Read it in connection with a
failed status on the same thread, and free the returned JSON string using
the ABI allocator's matching free function.

| Failed operation | Inspect |
|---|---|
| Malformed request | JSON type, required fields and declared schema version. |
| Identity mismatch | Requested sample, group, origin, target and producer IDs and the order carried with the values. |
| Missing capability | Required phase, operator selector and view requirements in the plan against the registered manifest. |
| Callback failure | Host cause and task ID, followed by callback resource release. |
| Incompatible replay | Schema, recorded digest, controller fingerprint, data identity and exact artifact binding. |
| Unsupported operation | The named capability and its [binding scope](SUPPORTED.md). |

When changing a public error path, test a refused call followed by a valid
call. Check status and the stable typed code where the entry point exposes
one. Check that the host cause survives callback failures and that acquired
resources are released.

For a concrete CLI refusal, pass a file containing an incomplete JSON object
to `validate-graph`. Expect a nonzero exit during graph parsing. Then run the
same command against the checked-in graph, which should validate successfully.

```bash
dag_bad_graph="$(mktemp)"
printf '{' > "$dag_bad_graph"
cargo run --locked -p dag-ml-cli -- validate-graph "$dag_bad_graph"
cargo run --locked -p dag-ml-cli -- validate-graph examples/minimal_graph.json
```
