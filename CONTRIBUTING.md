# Contributing to dag-ml

`dag-ml` is the Rust execution coordinator for leakage-safe, reproducible ML pipelines. It owns graph compilation, phases, folds, OOF joins, the controller ABI, lineage, caching, and the deterministic control RNG. It does **not** own source storage or feature buffers — those contracts live in the sibling [`dag-ml-data`](https://github.com/GBeurier/dag-ml-data) repository.

Read [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) for the navigation map and [`docs/COORDINATOR_SPEC.md`](docs/COORDINATOR_SPEC.md) for the normative product contract before changing any contract.

## First contribution

Start with the clean checkout and minimal commands in
[Installation and local checks](docs/installation.md). Use a focused test
for the behavior you change. A documentation-only PR can run the strict
Sphinx build and check the affected examples. Use the paired contract,
platform, binding or packaging checks when those surfaces change.

```bash
cargo test --locked -p dag-ml-core
cargo test --locked -p dag-ml-capi
cargo test --locked -p dag-ml-cli --test cli_contracts
```

Coding agents should also read the [Coding agent instructions](AGENT_OPERATIONS.md).

## Repository layout

```
crates/
  dag-ml-core/   pure-Rust contracts, validation, runtime (all real logic)
  dag-ml/        stable Rust facade re-exporting core
  dag-ml-capi/   C ABI surface + header (include/dag_ml.h)
  dag-ml-cli/    validation + smoke-execution CLI
docs/
  DEVELOPMENT.md     contributor navigation and document lifecycle
  COORDINATOR_SPEC.md normative product contract (source of truth on ambiguity)
  ARCHITECTURE.md / ABI.md / SUPPORTED.md
  adr/               Architecture Decision Records (see adr/README.md)
  contracts/         JSON Schemas (shared with dag-ml-data — JSON-identical)
examples/
  minimal_graph.json, pipeline_dsl_*.json, campaign_*.json
  adapters/          host controller scripts (Python + R)
  generated/         CLI-produced bundle/cache/selection outputs
  fixtures/          reusable test fixtures
```

## Adding a new controller / operator

1. Start with `examples/controller_manifests.json` and
   `examples/adapters/python_process_controller.py`. Declare the operator
   selector, implementation identity, phases and required data views in the
   manifest. Implement `--describe` for JSONL capability negotiation.
2. Run the `run-process-campaign` example documented in
   [the generated examples guide](examples/generated/README.md). Extend that
   path with your operator and a small view in reordered sample-ID order.
   Assert that the identified predictions match the known inputs, and that
   every fitted object is released by its owning controller.
3. Exercise a refused view by supplying an envelope from a different cohort or
   a view with missing required identity. Assert the error identifies the
   failed contract before your controller receives the task. Exercise an
   invalid callback result separately with an incorrect result identity.
4. Use `cargo test --locked -p dag-ml-cli --test cli_contracts` for the
   campaign path and
   `cargo test --locked -p dag-ml-cli --test process_description_ingress --test node_result_ingress`
   for ingress. Preserve fold, group, repetition, augmentation-origin and
   refit leakage checks. See [ADR-05](docs/adr/ADR-05-repetition-cv-invariant.md).

## Changing a contract (schema / C header / conformance pack)

These are **cross-repo contracts**. A contract change is a coordinated, dual-PR operation:

1. Update the JSON Schema in `docs/contracts/`, the Rust type and the conformance pack. Update the C ABI version macro and snapshot when the exposed ABI changes.
2. Mirror the change in the sibling `dag-ml-data` repo so the shared artifacts stay **JSON-identical**.
3. Run `DAG_ML_DATA_REPO=../dag-ml-data python3 scripts/validate_contracts.py` — it fails on drift.
4. Update `docs/SUPPORTED.md`, `CHANGELOG.md` and the relevant ADR when their contracts change.
5. Schema/wire-shape evolution follows [ADR-02](docs/adr/ADR-02-schema-evolution-sla.md): land additively first, promote with a version bump and a dual-read window.
6. Open the paired PR in `dag-ml-data`; both must merge together.

## Adding a new error variant

Errors follow the [ADR-11](docs/adr/ADR-11-error-taxonomy.md) unified taxonomy.
A new `DagMlError` variant in `crates/dag-ml-core/src/error.rs` must update **all**
of these in the same change (the compiler enforces match exhaustiveness; the
`scripts/check_error_taxonomy.py` gate enforces the rest):

1. `taxonomy_parts()` — `(category, code, severity)`; the category must be one of
   the ten ADR-11 categories.
2. `remediation_hint()` — one actionable sentence (part of the public surface).
3. `context()` — structured debug fields (identifiers/counts, never raw data).
4. `numeric_taxonomy()` — a stable `(category_id, code_id)`; category_id matches
   the category string (validation=0 … internal=9) and code_id is unique within
   the category. **Never renumber a shipped pair.**
5. If the category is new to the Python surface, add a `create_exception!`
   subclass in `crates/dag-ml-py/src/lib.rs`, map it in
   `dag_ml_error_type_for_category`, export it in `python/dag_ml/__init__.py` /
   `.pyi`, and mirror in `dag-ml-data` if applicable.
6. Add binding tests: Rust `error_code` value, the C ABI `dagml_last_error_json`/
   `dagml_last_error_code` round-trip, and the Python `isinstance` subclass.

CHANGELOG: new variants land under "added"; renaming/removing one is a breaking
change under the [ADR-14](docs/adr/ADR-14-deprecation-policy.md) deprecation cycle.

## Shipping a host-controller binding

Host controllers run over the JSONL process-adapter protocol or the C ABI vtable. See `examples/adapters/` for Python (`*.py`) and R (`*.R`) references and `docs/ABI.md` for the vtable lifecycle. New adapters must respect the security boundary in [ADR-13](docs/adr/ADR-13-process-adapter-security.md) (executable allowlist, env sanitization, timeout/kill) and the artifact rules in [ADR-16](docs/adr/ADR-16-artifact-security.md) (declared serialization backend, no silent pickle).

## Pull-request rules

- Record the affected checks you ran, their exit status and any skips.
- If you changed a contract, confirm the paired `dag-ml-data` PR and that `validate_contracts.py` is green.
- If you changed `Cargo.toml`, run `python3 scripts/release/check_publish_plan.py --dry-run`.
- Update `CHANGELOG.md` under `[Unreleased]`.
- If you changed a decision, add or supersede an ADR in `docs/adr/`.
- Every new `#[deprecated]` carries a removal version and a removal-test ([ADR-14](docs/adr/ADR-14-deprecation-policy.md)).
- Every production-path `TODO`/`FIXME` uses `TODO(owner): reason (#issue)` and
  passes `python3 scripts/check_deprecations.py`.
- Every new public item carries an invariant-grade doc comment (lead with the invariant, then failure modes, then example).

## Architecture Decision Records

Significant decisions are recorded in [`docs/adr/`](docs/adr/README.md). To change a decision, write a new ADR that explicitly supersedes the old one — never edit an accepted ADR silently.

## Releases

Releases follow the cross-repo release train in [ADR-10](docs/adr/ADR-10-release-train.md): `dag-ml-data` publishes first, then `dag-ml` publishes. Version/tag policy is documented there.

Versions follow [ADR-29](docs/adr/ADR-29-minor-level-version-constraints.md) as amended on 2026-11-18: a **patch** (`Z`) carries fixes and purely additive, backward-compatible features, with existing outputs, wire formats, schemas and ABI symbols unchanged; a **minor** (`Y`) carries any compatibility break (changed/removed API signature, C ABI break or ABI version change, wire/byte/schema/contract/fixture change, renamed ids, changed numerical results). The bumping package classifies its change. Cross-repository dependencies accept one tested series, `>=X.Y[.Z],<X.(Y+1)`: Rust `"0.4"` (1.x: `">=1.4.1, <1.5"`, never `"1.4"`), Python `>=0.4,<0.5` (1.x: `>=1.4.1,<1.5`), npm `^0.4.0` (1.x: `~1.4.1`, never `^1.4.0`), R lower bound plus a documented series. A patch floor is allowed when a fix or feature from that patch is required; moving to a new minor is an explicit, tested consumer decision. Exact versions live in lockfiles; intra-repository crates stay in lockstep.
