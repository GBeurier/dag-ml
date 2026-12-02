## Change

Describe the affected public entry point and the behavior or contract change.
Link the issue or decision when applicable.

## Verification

Record the current source, exact commands, exits, platforms and any skips.
Select checks based on impact.

- [ ] Rust changes pass formatting, focused tests and
  `cargo clippy --workspace --all-targets -- -D warnings`.
- [ ] Compiler-floor changes pass the locked Rust 1.85 control workspace check
  excluding Results and the locked Rust 1.88 full workspace/all-target check.
- [ ] Shared contracts pass `scripts/validate_contracts.py` against the exact
  DMD peer. Link the paired PR and list the updated schemas and fixtures.
- [ ] Public C ABI/API changes pass `scripts/validate_abi_snapshot.py` and
  verify error and handle ownership. Error taxonomy changes also pass
  `scripts/check_error_taxonomy.py`.
- [ ] New deprecations pass `scripts/check_deprecations.py`.
- [ ] Binding changes exercise the affected installed binding and profile.
- [ ] Scientific changes cover relevant identities, leakage refusal, OOF,
  selection and replay with expected results.
- [ ] Public API docs pass `scripts/check_public_docs.py`. Documentation
  changes pass the strict Sphinx build and affected examples.
- [ ] Packaging changes pass `scripts/validate_release_metadata.py` and
  `scripts/release/check_publish_plan.py --dry-run`.

## Compatibility and provenance

Describe changes to the package version, API/ABI, schema or persisted format,
and any retained-reader and refusal behavior. Note impact on fixture
redistribution and licenses. Update `CHANGELOG.md` and public references when
the release behavior changes.
