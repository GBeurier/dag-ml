# Nested stack selection through a local process adapter

`dag-ml-cli run-process-nested-stack-selection` accepts the same single-target,
explicit-partition request as `execute_nested_stack_selection_json`. The
trusted controller manifest and data-plan envelope have the same meaning as
in other process-backed campaigns. Supply one local executable adapter that
advertises one-shot NodeTask and NodeResult JSON.

```sh
dag-ml-cli run-process-nested-stack-selection \
  --request request.json --controllers controllers.json \
  --envelope envelope.json --adapter /path/to/adapter \
  --output selection.json
```

The scheduler alone assigns each branch's fit and evaluation samples. The
adapter receives FIT_CV only and returns validation predictions with the
declared sample IDs and fold ID. Selection uses pooled inner OOF scores, and
the elected candidate is fitted on each outer training pool. The resulting
meta calibration is assembled using the shared declared outer partition,
with identical reference targets and one OOF value per sample and branch.
A separate search on the full calibration partition chooses each final base
estimator's parameters. The outcome records this selection and the fit-only
meta calibration. The caller fits the final bases on the full calibration
cohort and the meta estimator on the returned OOF matrix.

When a recipe defines a fold-local grid or split policy, `scope_overrides`
can supply an inner `NestedFoldSet` for every outer fold and candidate
overrides keyed by branch node ID. Each inner set must partition its parent
training cohort and preserve its declared groups. Branches without a
candidate override use their declared grid. The full-cohort selection always
uses the branch grid declared outside `scope_overrides`.

The example [Methods process adapter](../examples/adapters/methods_stack_process_controller.py)
uses public native RolePipeline fits in Python, R, or Octave. Set
`DAGML_STACK_BACKEND` to `python`, `r`, or `octave` and
`DAGML_STACK_DATA` to the local JSON file mapping stable sample IDs to spectra
and targets. Example branches carry the Methods `method_id`, optional
`stack_role_prefix` steps, and the `stack_data_sha256` digest in the graph node
parameters. Only the regression parameters remaining after that transport
metadata reach the final estimator's Methods manifest.

Run the independent scikit-learn checks for Python, R, and Octave with the
Methods bindings and their owner library on the appropriate loader paths.

```sh
for backend in python r octave; do
  DAGML_STACK_BACKEND="$backend" python scripts/test_process_nested_stack.py \
    target/debug/dag-ml-cli --out "$backend-process.json"
done
```

The `moment_stack` profile uses Ridge and PLS bases with three candidate
values each and a fixed meta Ridge strength. The `linear_ridge_stack`
profile uses a raw view and a degree-one detrended view, with three Ridge
strengths for each base and three for the meta estimator. Both are
single-target, grouped, explicitly partitioned recipes. The process
adapter is an example of a public DAG transport using public Methods role
calls. The Methods catalog aliases retain their own execution contracts.

Aggregate the observed arrays and the independent predictions and scores
into a reproducible receipt. Supply the actual source revisions of the
built owner artifacts, using `--route-revision` for any per-route DAG
revision that differs from the default.

```sh
python scripts/verify_nested_stack_oracle.py native.log wasm.log \
  --process python=python-process.json --process r=r-process.json \
  --process octave=octave-process.json --dag-revision "$DAG_REVISION" \
  --methods-revision "$METHODS_REVISION" --out stack-profiles.json
```

The `nested_selection::tests` suite covers refusals for invalid fold scopes,
masked reference targets, and OOF rows that declare the wrong outer fold.

Use `--legacy-linear-alias` with the Python backend to compare the DAG
recipe directly with Methods' public `LinearRidgeStackRegressor` on identical
fold assignments. This uses identity and degree-one detrend, explicit
three-value grids, and the alias's ordered contiguous inner partitions.
Add `--wide` to exercise the alias's smaller-Gram base fit route. The
receipt includes the public alias's selected strengths, OOF matrix and
held-out predictions alongside the DAG fit witness.

In Python, `dag_ml.nested_stack.refit_methods_nested_stack` consumes the
selected outcome and its Methods graph. The feature resolver receives a
branch node and immutable, ordered sample IDs and returns those IDs with
its matrix. The result is a context manager with `predict` and `close`.
The graph branch must contain one Methods pipeline node. Transport-only
fields used by the process example belong to the adapter, so its witness
first projects each node to its effective native recipe. Run that witness
with `--python-refit` and the built `dag-ml` and Methods Python wheels.
Pass the declared `feature_axes` for affine recipes to make
`export_affine()` available on the fitted stack. It delegates stage maps
and compression to Methods, and requires identical axis identities and
ordering across the raw inputs of every branch.

`prepare_linear_ridge_stack_request` prepares the default Linear Ridge Stack
base strengths on the common raw source. It asks DAG-ML for the ordered
inner folds of each exact outer fit cohort and Methods for 50 absolute
strengths for each cohort and the full calibration rows. The caller passes
`dag_cli` for the native fold planner and uses the resulting scoped request
with `run-process-nested-stack-selection --persistent`. Prepare the meta
strengths from the returned OOF rows with `prepare_linear_ridge_candidates`.
The Python example exercises this route with `--python-refit
--legacy-linear-alias --default-grid`, optionally `--wide`.

`scripts/test_process_full_default_stack.py <dag-ml-cli> <wasm-receipt>`
re-executes the full ten-view default bank in a selected native process
host using the compiled-WASM receipt as a source of inputs. It compares all
fold-local and full-fit choices, OOF columns, held-out base predictions, and
the final stack against the public legacy alias and independent SciPy and
scikit-learn operators. Set `DAGML_STACK_BACKEND=rust_linked` or
`rust_dynamic` and `DAGML_STACK_RUST_FIT` to the corresponding build of the
Methods `qualify_stack_role_fit` example for Rust. `r` and `octave` use their
installed public Methods roles, and `python` uses the compiled `dag-ml`
package's refit interface.

`scripts/test_process_full_moment_stack.py <dag-ml-cli> --out result.json`
qualifies all six default MomentStack bases with a single target. MomentStack
uses modulo outer folds and ordered inner PLS folds. Its final PLS selection
uses the separately declared `full_fit_folds` for that branch. The engine
validates the separate folds against the same full training cohort. The
WASM witness `scripts/test_wasm_full_moment_stack.mjs` accepts the emitted
Python receipt and compares all six browser fits against that public alias.

Use `--responses` with an ordered JSON vector of response names for joint
multi-response fitting. The coordinator compares pooled response errors,
keeps each response attached to its original sample and branch, and refuses
a different response order from a controller. MomentStack's two-target
witness is enabled with `--multi-response`; it uses one joint fit for each
of the six bases, including PLS2, and fits the meta estimator on the joint
OOF matrix. The historical single-target request and receipt use their
existing wire shape.
