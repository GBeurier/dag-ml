# Coding agent instructions for dag-ml

Use this guide to take a contribution from a fresh clone to a pull request.

## Locate the change

1. Check the branch, remotes and worktree status. Preserve existing edits.
   Work on a focused topic branch based on the requested upstream branch.
   Use `main` when the request names no other base.
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [coordinator specification](docs/COORDINATOR_SPEC.md).
   Reproduce the behavior through the facade, CLI or binding that admits the
   request. Find its [schema and fixtures](docs/contracts/README.md) and
   [supported profile](docs/SUPPORTED.md) before changing any payload,
   defaults, identity, order or numerical result.
3. Identify the owner before changing a shared contract. Follow a missing
   capability to its owner and identify the affected public entry point.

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
  [ADR-20](docs/adr/ADR-20-conformal-calibration-ownership.md).
- **[Core](https://github.com/GBeurier/nirs4all-core)** owns the portable
  container, inventory, Methods controllers, native replay and AOM lowering.
  Follow native requests through `nirs4all_core.methods` in Python,
  `nirs4all::methods` in Rust or the `nirs4all/methods/` npm subpaths.
  Keep generic controller admission and fold scheduling in DAG-ML.
- **Hosts** supply their own controllers, feature buffers and serializers.
  See [artifact and workspace boundaries](docs/WORKSPACE_ARTIFACTS.md).

## Implement and verify

For a fold search, trace `native_fold_hpo_state` from the declared search
dimensions through [winner validation](crates/dag-ml-core/src/fold_hpo.rs).
A completed depth trial must retain its integer value and declared target
path. A changed path or an out-of-range value must fail on replay. Keep the
controller's model-specific admission outside the generic scheduler.

```sh
cargo test --locked -p dag-ml-core --test training_runtime_operation
cargo test --locked -p dag-ml-core --test procedure_paired_roles --test procedure_reference_roles --test procedure_target_roles
python -m pytest -q tests/test_native_fold_hpo_contract.py
```

1. Keep feature buffers and fitted models opaque at the coordinator boundary.
   Align all views, targets and predictions by stable IDs. Retain fold, group,
   repetition and augmentation-origin separation. Resolve OOF inputs from
   validation predictions so selection and refit cannot see held-out labels.
2. For a controller contribution, start with the example manifest and adapter
   in `examples/`. Declare the capabilities, accepted views and operator
   selectors. Validate an ID-reordered view with a known prediction, then
   verify an incompatible or leaking view is refused before dispatch. Free
   resources on both paths. Follow the [C ABI](docs/ABI.md) lifecycle when applicable.
3. Update affected binding adapters, schemas, fixtures and public docs together.
   For shared DMD contracts, verify byte-identical peers with the paired gate.
   Put local plans and review records under `docs/_private/`.

Choose the focused check for the affected entry point.

| Change | Start here | Focused check |
| --- | --- | --- |
| DSL admission and compilation | `crates/dag-ml-core/src/dsl/`, `plan.rs` and the matching contract schema | `cargo test --locked -p dag-ml-core --test opaque_named_inputs` exercises new named inputs through the public host interface. |
| Fold scheduling, OOF and scoring | `crates/dag-ml-core/src/runtime/`, `policy.rs` and `metrics/` | `cargo test --locked -p dag-ml-core --lib runtime::tests` exercises the scheduler. `cargo run --locked -p dag-ml-cli -- score-metrics` prints score definitions. |
| Training, artifact relations and replay | `crates/dag-ml-core/src/training_runtime/` and `crates/dag-ml-core/tests/` | `cargo test --locked -p dag-ml-core --test artifact_facets` checks owner evidence, references and operation admission. |
| Language bindings | `crates/dag-ml-capi`, `crates/dag-ml-py`, `crates/dag-ml-wasm` and `bindings/` | Use the affected binding’s build and installed-package checks in the [installation guide](docs/installation.md). Python has its own Cargo manifest. |

For a shared data contract, use the matching DMD release checkout and run
the drift validator from the DAG-ML repository root:

```bash
python scripts/validate_contracts.py --require-sibling --sibling-root ../dag-ml-data
```

The [IO provider example](https://github.com/GBeurier/nirs4all-core/tree/main/tools/io-provider-example) shows how a
host supplies six typed inputs through one runtime interface. The
[research workflow](docs/RESEARCH.md) exercises branch selection, export and replay.

## Prepare and open the PR

Review the complete diff and run `git diff --check`. Make a focused English
commit. Keep private notes, agent settings, credentials, restricted fixtures
and generated builds out of the commit. Record the checks you ran, their
results and any skipped checks.

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md). Describe the execution profile, expected and observed behavior, identity and fold scope, and any change to scores, schemas, ABI or replay. Record fixture provenance and the affected binding or paired DMD checks.

When asked to open a PR, verify the authenticated account and writable remote.
Push the topic branch to the authorized remote or fork. Set the base branch,
head branch and completed template explicitly:

```sh
gh pr create --repo GBeurier/dag-ml --base "$base" --head "$head" --body-file "$body_file"
```

For a fork, use `owner:branch` as the head. Return the PR URL and verification
results. Releases and deployments have their own authorization.
