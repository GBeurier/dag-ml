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

The example [Methods process adapter](../examples/adapters/methods_stack_process_controller.py)
uses public native RolePipeline fits in Python, R, or Octave. Set
`DAGML_STACK_BACKEND` to `python`, `r`, or `octave` and
`DAGML_STACK_DATA` to the local JSON file mapping stable sample IDs to spectra
and targets. Example branches carry the Methods `method_id`, optional
`stack_role_prefix` steps, and the `stack_data_sha256` digest in the graph node
parameters. Only the regression parameters remaining after that transport
metadata reach the final estimator's Methods manifest.

`scripts/test_process_nested_stack.py <dag-ml-cli-binary>` runs two independent
reference checks with each selected backend. It tunes either Ridge and PLS or
two strict-linear Ridge views on explicit three-value grids, fits the meta
Ridge with a fixed strength, and checks nested rankings, OOF predictions and
held-out stack predictions against scikit-learn.
