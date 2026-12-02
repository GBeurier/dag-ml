# Artifact and workspace boundaries

A run identifies one execution. It can reference a shared dataset and an
authored recipe and produce several prediction, score or model artifacts.
A score-only or failed run can have no model. A workspace indexes those
relationships and stores operational metadata such as visibility and local paths.

| Owner | Contract |
|---|---|
| DAG-ML | Native run identity and outcome, the compiled GraphSpec, plan, selected artifact bindings, predictions, scores, lineage and replay requirements. |
| DMD and IO | DMD data identity and view semantics, and IO dataset payloads. |
| Methods and model hosts | Methods portable fitted state and host-specific serialization, respectively. |
| Core | `.n4a` container member integrity, inventory, entry points and portable references. |
| Workspace host | Run index, native-to-local run ID mapping, reference resolution, import idempotency, collisions and visibility. |

The [facet graph](contracts/artifact-facets-v1/README.md) represents embedded
and referenced artifacts and directed relations such as `recipe_of`,
`dataset_of`, `produced_by`, `evaluates` and `refit_of`. The authored DSL,
compiled GraphSpec and execution plan have distinct roles. Preserve the native
identity in any host projection, including the SDK run UUID mapping. Verify
raw byte digests at container admission and scientific identities when
admitting execution for the declared owner, profile and operation.

## Owner acceptance scenario

The DAG-ML integration test uses two distinct run identities with the same
compiled recipe and declared dataset. The full export contains a selected model
and separate prediction evidence. The score-only export retains the score
and unresolved references. It admits score inspection and refuses prediction.
Whitespace can change a recipe member's raw SHA-256 without changing the
compiled recipe's semantic identity. The compiled recipe carries no inferred
authoring DSL. The dataset edge remains unverified until a trusted IO
composition validates its binding.

```bash
cargo test --locked -p dag-ml-core --test artifact_facets separate_runs_support_score_only_and_full_exchange
```

## Workspace host integration

Core and the SDK can pack the two owner exports into containers, import them
into a new workspace and re-import them to check idempotency. Check that the
native run ID, host UUID, selection and prediction links survive, and use an
explicit status when an external reference remains unresolved after relocation.
A conflicting run ID requires a host import decision. Preserve failed run status
and inspect containers without fitting, scoring or loading model state.
Opening a host model and executing a supported native replay require explicit
admission through their owner paths.
