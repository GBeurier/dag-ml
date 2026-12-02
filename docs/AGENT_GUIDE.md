# Coding agent guide

Before editing, identify the public entry point and the owner of the behavior.
Read the [coordinator specification](COORDINATOR_SPEC.md), then the relevant
[contracts](contracts/README.md), [binding support](SUPPORTED.md) and
[local checks](installation.md). Check the repository instructions and any
instructions applying to the files you touch. In a checkout already indexed by
CodeGraph, query that checkout's index first for implementation navigation.

## Choose the owner

- **DAG-ML** owns graph and recipe compilation, execution plans, FoldSet
  scheduling, stable control seeds, validation-only out-of-fold (OOF) joins,
  leakage checks, search and selection, aggregation, scoring context, lineage,
  result evidence and replay. Generic behavior goes through the Rust owner
  and its existing facade. Keep C, Python, JS/WASM, R and MATLAB/Octave adapters
  aligned with the same contracts.
- **DMD** owns representations, identities, alignment and data-provider
  contracts. **IO** assembles datasets and declared partitions. **Formats**
  decodes source records and preserves their axes and provenance.
- **Methods** owns model, transformer, splitter and metric kernels and their
  portable fitted state. DAG-ML owns metric semantics and their selection
  scope, plus the identity-aligned conformal operations in
  [ADR-20](adr/ADR-20-conformal-calibration-ownership.md).
- **Hosts** own controller implementations, feature buffers, local fitted
  objects and serializers. **Core** owns the portable container and inventory.
  See [artifact and workspace boundaries](WORKSPACE_ARTIFACTS.md).

## Make the smallest change through the public entry point

1. Reproduce the behavior through the facade, CLI or binding that admits the
   request. Identify the owning schema and retained fixtures before changing
   any payload, version, defaults, order, identities or numerical outputs.
2. Keep feature buffers and fitted models opaque at the coordinator boundary.
   Align all views, targets and predictions by stable IDs. Retain fold, group,
   repetition and augmentation-origin separation. Resolve OOF inputs from
   validation predictions so selection and refit cannot see held-out labels.
3. For a controller contribution, start with the example manifest and adapter
   in `examples/`. Declare the capabilities, accepted views and operator
   selectors. Validate an ID-reordered view with a known prediction, then
   verify an incompatible or leaking view is refused before dispatch. Free
   resources on both paths. Follow the [C ABI](ABI.md) lifecycle when applicable.
4. Update affected binding adapters, schemas, fixtures and public docs together.
   For shared DMD contracts, verify byte-identical peers with the paired gate.
   Put local plans and review records under `docs/_private/`.

## Find the implementation and exercise it

| Change | Start here | Focused check |
| --- | --- | --- |
| DSL admission and compilation | `crates/dag-ml-core/src/dsl/`, `plan.rs` and the matching contract schema | `cargo test --locked -p dag-ml-core --test opaque_named_inputs` exercises new named inputs through the public host interface. |
| Fold scheduling, OOF and scoring | `crates/dag-ml-core/src/runtime/`, `policy.rs` and `metrics/` | `cargo test --locked -p dag-ml-core --lib runtime::tests` exercises the scheduler. `cargo run --locked -p dag-ml-cli -- score-metrics` prints score definitions. |
| Training, artifact relations and replay | `crates/dag-ml-core/src/training_runtime/` and `crates/dag-ml-core/tests/` | `cargo test --locked -p dag-ml-core --test artifact_facets` checks owner evidence, references and operation admission. |
| Language bindings | `crates/dag-ml-capi`, `crates/dag-ml-py`, `crates/dag-ml-wasm` and `bindings/` | Use the affected binding’s build and installed-package checks in the [installation guide](installation.md). Python has its own Cargo manifest. |

For a shared data contract, use the matching DMD release checkout and run
the drift validator from the DAG-ML repository root:

```bash
python scripts/validate_contracts.py --require-sibling --sibling-root ../dag-ml-data
```

The [IO provider example](https://github.com/GBeurier/dag-ml/tree/v0.6.0/tools/io-provider-example) shows how a
host supplies six typed inputs through one runtime interface. The
[research workflow](RESEARCH.md) exercises branch selection, export and replay.

## Completion criteria

Stop once the requested path works through its public entry point, focused
positive and refusal checks pass, and the affected binding or shared-contract
gates have passed. Report the exact checks, any skips or untested platforms,
and the compatibility impact. If a necessary capability belongs to a
different owner, identify the contract and the failing entry point. Follow
the authorized owner fix and propagate it, or report the missing capability
when the owner change is outside scope.
