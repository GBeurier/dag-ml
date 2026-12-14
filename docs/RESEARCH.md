# Research and reproducibility

Cite the exact DAG-ML release and source commit and use the author and
repository metadata in the root `CITATION.cff`. Credit the authors of datasets,
controller implementations and numerical dependencies separately. The source
license choices and third-party notices are in `LICENSING.md`,
`THIRD_PARTY_NOTICES.md` and `LICENSES/` at the repository root. Check the
data and model licenses before redistributing either in a reproduction package.

## Reproduce the branch/merge workflow

Use the bundled 12-sample synthetic envelope and the Python standard-library
process adapter. Use a single tagged source checkout for the CLI and the
fixtures. Run from that checkout with Rust and Python 3.11 or newer available.

```bash
dag_demo="$(mktemp -d)"
dag_envelope=examples/fixtures/data/coordinator_data_plan_envelope_sample12.json
dag_common=(
  --graph examples/branch_merge_oof_graph.json
  --campaign examples/campaign_branch_merge_oof.json
  --controllers examples/controller_manifests.json
  --plan-id plan:generated.branch.merge.cv.refit
)
dag_adapter=examples/adapters/python_process_controller.py
cargo run --locked -p dag-ml-cli -- run-process-cv-refit-bundle \
  "${dag_common[@]}" --envelope "$dag_envelope" --adapter "$dag_adapter" \
  --persistent --process-workers 2 --bundle-id bundle:generated.branch.merge.cv.refit \
  --selections examples/fixtures/bundle/selection_decisions_branch_merge.json \
  --output "$dag_demo/bundle.json" --lineage-output "$dag_demo/lineage.json" \
  --prediction-cache-output "$dag_demo/oof.json"
cargo run --locked -p dag-ml-cli -- validate-prediction-cache \
  --bundle "$dag_demo/bundle.json" --payload "$dag_demo/oof.json"
cargo run --locked -p dag-ml-cli -- run-process-replay \
  "${dag_common[@]}" --bundle "$dag_demo/bundle.json" \
  --envelope "branch:b0.model:ridge.x=$dag_envelope" \
  --envelope "branch:b1.model:rf.x=$dag_envelope" \
  --envelope "merge:stack.pred_plus_original.meta:ridge.x_original=$dag_envelope" \
  --replay-request examples/fixtures/bundle/replay_request_branch_merge_predict.json \
  --adapter "$dag_adapter" --persistent
```

The campaign root seed is 12345. FIT_CV captures fold validation predictions
and makes the OOF rows available to the meta-model. The supplied selection
fixture records sample-level RMSE minima of 0.118, 0.104 and 0.091 for ridge,
random forest and the predictions-plus-original meta-model, respectively.
These are synthetic values in the fixture target's units, supplied as
selection evidence. REFIT captures artifacts for those nodes. PREDICT
replays the branch and merge tasks with the recorded identities. This adapter
generates deterministic conformance outputs and mock fitted state. Treat
the example as a scheduler and replay check. The generated examples README
under `examples/generated/` also provides candidate selection, artifact
manifest, RO-Crate/PROV export and validation commands. A real host replay
supplies exact sidecars and invocation handles.

## Replay a fitted R Ridge model

The CLI integration suite uses a tiny synthetic Ridge fixture with an
independent R implementation. It checks fold-train IDs, OOF predictions,
parallel selection and resume, then refits in R and replays the RDS sidecar
from a fresh process. With Rscript and its `jsonlite` package available:

```bash
DAGML_REQUIRE_HPO_R=1 cargo test --locked -p dag-ml-cli --test r_hpo_ridge
```

The root seed is 7. The selected trial has pooled OOF RMSE 0. The comparison
trial has fold RMSE 0.2 and 1.0, with pooled RMSE
`sqrt((0.2^2 + 1.0^2) / 2)` in synthetic target units. Comparisons use
absolute error below 1e-9. A cold replay returns values 3 and 4 for
`heldout:1` and `heldout:2` and refuses a modified sidecar. Record the DAG
release, R and jsonlite versions. The RDS sidecar requires the R host.

## Compare numerical scoring

The [shared scoring v1 fixture](contracts/shared_scoring_numerical.v1.md)
uses independently calculated reference values. For its finite scalar case,
targets are 0, 2 and 4 and predictions are 1, 2 and 3. Expect RMSE
0.816496580927726 and MAE 0.6666666666666666 in target units, and dimensionless
R² 0.75. This calculation uses no random seed. The tolerance for each finite
result is `1e-12 + 1e-12 * abs(expected)`.

```bash
cargo test --locked -p dag-ml-core --test shared_scoring_contract
```

Report the DAG-ML package version and commit, compiler, host versions and
fixture version `dagml.shared-scoring.numerical.v1`. Record the exact backend
runtime and ABI if checking the applicable reference comparison. The reference
covers unweighted finite inputs and the fixture's named masks, output
reductions and refusals. Constant-target behavior differs on the separate
reference statistics ABI as documented in the fixture.

For a published experiment archive the recipe, data identity and license,
fold assignments, seeds, controller and host versions, full OOF and selection
evidence, final refit, metric units and tolerances, and replay outcome. Repeat
the applicable path with the installed artifacts in a fresh environment and
record the platform and actual exit statuses.
