# Developer documentation map

This is the versioned navigation map for contributors and coding agents. It
does not depend on private files being present in a fresh clone.

## Current contracts and verification

| Need | Source of truth |
|---|---|
| Product ownership and invariants | [Coordinator specification](COORDINATOR_SPEC.md) |
| Supported release surface and exclusions | [Support matrix](SUPPORTED.md), `CHANGELOG.md` at repository root |
| Architecture and ABI ownership | [Architecture](ARCHITECTURE.md), [C ABI](ABI.md) and the shipped headers |
| Accepted architecture decisions | [ADR index](adr/README.md) |
| Schemas and shared fixtures | [Contracts](contracts/README.md) |
| Native training and replay | [Training](TRAINING_CONTRACTS.md), [Replay](TRAINING_REPLAY_CONTRACTS.md) |
| Host search over declared operator recipes | [Structural HPO](HOST_STRUCTURAL_HPO.md) |
| Validation gates | `CONTRIBUTING.md`, `.github/workflows/ci.yml`, `scripts/`, crate tests |
| Runnable examples | `examples/README.md` at repository root |

Audit or acceptance claims must identify the release tag or exact source SHA,
commands actually run and any missing platform/runtime checks. A historical
"passed" statement is not evidence for a later release.

## Working records

Use `docs/_private/` for local working records, intermediate audits and
superseded drafts. The release tree retains accepted ADRs, contracts,
references, licensed fixtures and evidence consumed by qualification tools.
Record the original date, path and successor when archiving a working document.
