<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-dark.svg">
    <img alt="dag-ml" src="assets/brand/logo.svg" width="440">
  </picture>
</p>

# dag-ml

Rust-first execution core for leakage-safe, in-process ML pipelines.

`dag-ml` owns the graph, phases, folds, OOF joins, controller ABI, lineage,
cache and deterministic control RNG. The companion `dag-ml-data` repository defines data and identity contracts.
Hosts own source storage and feature buffers.

[Supported operations](docs/SUPPORTED.md) lists the available execution profiles
by binding. Published releases and their changes are listed in the
[changelog](CHANGELOG.md).

## Quick start

From a clean source checkout with Rust 1.85 or newer:

```bash
cargo run --locked -p dag-ml-cli -- validate-graph examples/minimal_graph.json
```

This checks the example's graph structure, edge contracts and acyclicity. Use
the [worked research example](docs/RESEARCH.md) to follow execution through
out-of-fold predictions, selection, refit and replay.

## Documentation

- [Installation and local checks](docs/installation.md)
- [Contributor guide](CONTRIBUTING.md) and [Coding agent instructions](AGENT_OPERATIONS.md)
- [Coordinator specification](docs/COORDINATOR_SPEC.md), [C ABI](docs/ABI.md)
  and [error handling](docs/ERRORS.md)
- [Artifact and workspace boundaries](docs/WORKSPACE_ARTIFACTS.md)
- [Citation metadata](CITATION.cff) and [reproducibility guidance](docs/RESEARCH.md)

## License

`dag-ml` is dual-licensed open-source — **`CeCILL-2.1 OR AGPL-3.0-or-later`** (your choice). See
[`LICENSING.md`](LICENSING.md), the full texts under [`LICENSES/`](LICENSES/), third-party
attributions in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and the licensing decision in
[`docs/adr/ADR-18-licensing.md`](docs/adr/ADR-18-licensing.md).

For fold-fitted categorical targets, see the [fold-local domain contract](docs/FOLD_LOCAL_TARGET_DOMAINS.md): native macrofold selection and captured-domain inference, with cross-domain prediction ensembles refused.
