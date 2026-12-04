"""Refit a selected single-target DAG stack with native Methods pipelines."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    import numpy as np
    from n4m.roles import RolePipeline

FeatureResolver = Callable[[str, tuple[str, ...]], tuple[Sequence[str], Any]]


def _matrix(value: Any, rows: int) -> np.ndarray:
    import numpy as np

    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != rows or not array.shape[1]:
        raise ValueError(
            "Expected a dense feature or prediction matrix in sample order"
        )
    if not np.isfinite(array).all():
        raise ValueError("Stack features, targets and predictions must be finite")
    return array


def _features(
    resolve: FeatureResolver, node: str, samples: tuple[str, ...]
) -> np.ndarray:
    returned, values = resolve(node, samples)
    if tuple(returned) != samples:
        raise ValueError("Methods stack resolver returned a different sample order")
    return _matrix(values, len(samples))


def _node_recipe(node: Mapping[str, Any]) -> list:
    operator = node["operator"]
    kind = operator if isinstance(operator, str) else operator["type"]
    if kind == "N4mRolePipeline":
        steps = [
            (
                step.get("methodId", step.get("class")).removeprefix("n4m:"),
                dict(step.get("params", {})),
            )
            for step in operator["steps"]
        ]
    elif kind.startswith("n4m:"):
        steps = [(kind.removeprefix("n4m:"), {})]
    else:
        raise ValueError("Stack branch must declare a Methods operator")
    if not steps:
        raise ValueError("Stack branch has an empty pipeline")
    steps[-1][1].update(node["params"])
    return steps


def _stack_recipe(branch: Mapping[str, Any], selection: Mapping[str, Any]) -> list:
    graph = branch["graph"]
    if len(graph["nodes"]) != 1 or graph.get("edges"):
        raise ValueError("Each stack branch requires one Methods role pipeline node")
    node = graph["nodes"][0]
    if node["id"] != branch["target_node"]:
        raise ValueError("Branch node must be the selected target node")
    winner = selection["full_fit"]["decision"]["selected_candidate_id"]
    for candidate in branch["candidates"]:
        if candidate["candidate_id"] == winner:
            break
    else:
        raise ValueError(
            "Selected stack candidate does not exist in the branch request"
        )
    steps = _node_recipe(node)
    steps[-1][1].update(candidate["params"])
    return steps


def prepare_linear_ridge_candidates(raw_rows: Any) -> list[dict[str, Any]]:
    """Ask Methods to derive the 50 ordered strengths for one exact fit cohort."""
    from n4m.roles import LinearRidgeGrid

    grid = LinearRidgeGrid().run(raw_rows)["alphas"].ravel()
    return [
        {"candidate_id": f"alpha:{index:03}", "params": {"alpha": float(alpha)}}
        for index, alpha in enumerate(grid)
    ]


def prepare_linear_ridge_stack_request(
    request: Mapping[str, Any],
    resolve_raw_features: Callable[[tuple[str, ...]], tuple[Sequence[str], Any]],
    *,
    dag_cli: str | PathLike[str],
    inner_splits: int = 3,
) -> dict[str, Any]:
    """Lower Linear Ridge Stack's default grids and ordered inner partitions.

    ``request`` declares the outer partition and one strict-linear Methods
    Ridge pipeline per branch. Every branch consumes the same raw feature
    source. The resolver is called once for full training and once for each
    outer training pool. Prepare the separate meta grid from the assembled
    OOF matrix using :func:`prepare_linear_ridge_candidates`.
    """
    import json
    import subprocess
    from copy import deepcopy
    from pathlib import Path
    from tempfile import TemporaryDirectory

    def candidates(sample_ids: Sequence[str]) -> list[dict[str, Any]]:
        samples = tuple(sample_ids)
        resolved_ids, rows = resolve_raw_features(samples)
        if tuple(resolved_ids) != samples:
            raise ValueError(
                "Raw Ridge grid features disagree with the declared fit samples"
            )
        return prepare_linear_ridge_candidates(_matrix(rows, len(samples)))

    lowered = deepcopy(dict(request))
    if lowered.get("scope_overrides"):
        raise ValueError(
            "Linear Ridge default lowering owns the ordered inner search scopes"
        )
    outer = lowered["outer_folds"]
    with TemporaryDirectory(prefix="dagml-linear-ridge-scopes-") as temporary:
        folds = Path(temporary) / "folds.json"
        folds.write_text(json.dumps(outer, allow_nan=False), encoding="utf-8")
        scopes = json.loads(
            subprocess.check_output(
                [
                    str(dag_cli),
                    "contiguous-stack-training-scopes",
                    "--outer-folds",
                    str(folds),
                    "--inner-splits",
                    str(inner_splits),
                ],
                text=True,
                timeout=60,
            )
        )
    parameters = {}
    for branch in lowered["branches"]:
        graph = branch["graph"]
        if len(graph["nodes"]) != 1 or graph.get("edges"):
            raise ValueError(
                "Linear Ridge grid needs one Methods role pipeline node per branch"
            )
        method, params = _node_recipe(graph["nodes"][0])[-1]
        if method == "models.regularized.ridge":
            parameter = "alpha"
        elif (
            method == "aom_pop.aom_chain_fixed_fit"
            and params.get("head", "ridge") == "ridge"
        ):
            parameter = "param"
        else:
            raise ValueError("Linear Ridge grid requires a Ridge estimator")
        parameters[branch["target_node"]] = parameter

    def for_branch(grid, node):
        return [
            {
                "candidate_id": candidate["candidate_id"],
                "params": {parameters[node]: candidate["params"]["alpha"]},
            }
            for candidate in grid
        ]

    full_candidates = candidates(outer["sample_ids"])
    for branch in lowered["branches"]:
        branch["candidates"] = for_branch(full_candidates, branch["target_node"])
    lowered["scope_overrides"] = {}
    for fold_id, scope in scopes.items():
        grid = candidates(scope["inner_fold_set"]["sample_ids"])
        lowered["scope_overrides"][fold_id] = {
            "folds": scope,
            "candidates": {node: for_branch(grid, node) for node in parameters},
        }
    return lowered


class FittedMethodsNestedStack:
    """Own the stage models of a selected stack until closed."""

    def __init__(self) -> None:
        self._models: dict[str, RolePipeline] = {}
        self._meta: RolePipeline | None = None
        self._feature_axes: dict[str, tuple[str, ...]] = {}
        self._columns: list[tuple[str, int]] = []
        self._response_width = 1

    def predict(
        self, sample_ids: Sequence[str], resolve_features: FeatureResolver
    ) -> np.ndarray:
        """Predict one target in the supplied query sample order."""
        import numpy as np

        if self._meta is None:
            raise RuntimeError("Methods stack refit is closed")
        samples = tuple(sample_ids)
        if not samples or len(set(samples)) != len(samples):
            raise ValueError("Queries require unique nonempty sample IDs")
        predictions = {
            node: _matrix(
                model.predict(_features(resolve_features, node, samples)), len(samples)
            )
            for node, model in self._models.items()
        }
        if any(
            values.shape[1] != self._response_width for values in predictions.values()
        ):
            raise ValueError(
                "Stack branch output width differs from the declared responses"
            )
        return self._meta.predict(
            np.column_stack(
                [predictions[node][:, column] for node, column in self._columns]
            )
        )

    def export_affine(self) -> tuple[np.ndarray, np.ndarray]:
        """Export coefficients and intercept for one declared shared raw axis."""
        import numpy as np
        from n4m.roles import LinearStackCompress

        if self._meta is None:
            raise RuntimeError("Methods stack refit is closed")
        if (
            set(self._models) != set(self._feature_axes)
            or len(set(self._feature_axes.values())) != 1
        ):
            raise ValueError(
                "Affine stack export requires the same declared raw feature axis for every branch"
            )
        if self._response_width != 1:
            raise ValueError("Affine stack export requires one target")
        base = [
            self._models[node].input_affine_coefficients() for node, _ in self._columns
        ]
        head, intercept = self._meta.input_affine_coefficients()
        if any(
            coefficients.shape[1] != 1 for coefficients, _ in base
        ) or head.shape != (len(base), 1):
            raise ValueError("Affine stack export requires one target")
        compressor = LinearStackCompress(
            base_intercepts=[intercept[0] for _, intercept in base],
            meta_weights=head.ravel(),
            meta_intercept=intercept,
        )
        output = compressor.run(
            np.column_stack([coefficients for coefficients, _ in base])
        )
        return output["coefficients"], output["intercept"].ravel()

    def close(self) -> None:
        """Close each fitted native Methods pipeline."""
        if self._meta is not None:
            self._meta.close()
            self._meta = None
        for model in self._models.values():
            model.close()
        self._models.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def refit_methods_nested_stack(
    request: Mapping[str, Any],
    selection: Mapping[str, Any],
    resolve_training_features: FeatureResolver,
    meta_steps: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    feature_axes: Mapping[str, Sequence[str]] | None = None,
    response_names: Sequence[str] | None = None,
) -> FittedMethodsNestedStack:
    """Refit final base pipelines and train the meta pipeline on the OOF design.

    Use a DAG nested-stack selection receipt and the corresponding request.
    The resolver receives a branch node and its declared full-fit sample IDs.
    The meta recipe is the fixed recipe or the elected fit-only meta candidate.
    Feature identities in ``feature_axes`` are in native input column order;
    an affine export requires them to identify a common raw axis.
    """
    from n4m.roles import RolePipeline

    calibration = selection["calibration"]
    features, targets = calibration["features"], calibration["targets"]
    samples = tuple(features["sample_ids"])
    names = [request["target_name"]] if response_names is None else list(response_names)
    if (
        not samples
        or len(set(samples)) != len(samples)
        or samples != tuple(request["outer_folds"]["sample_ids"])
        or targets["level"] != "sample"
        or not names
        or len(set(names)) != len(names)
        or not all(names)
        or targets["target_names"] != names
        or [(unit["level"], unit["id"]) for unit in targets["unit_ids"]]
        != [("sample", sample) for sample in samples]
        or not all(all(row) for row in (targets.get("validity_masks") or []))
    ):
        raise ValueError("Expected complete, identity-aligned OOF calibration")
    columns = features["columns"]
    branches = {branch["target_node"]: branch for branch in request["branches"]}
    by_column = {
        f"{node}__{target}": (node, column)
        for node in branches
        for column, target in enumerate(names)
    }
    if (
        len(branches) != len(request["branches"])
        or len(set(columns)) != len(columns)
        or set(columns) != set(by_column)
    ):
        raise ValueError(
            "Calibration columns must identify every branch response exactly once"
        )
    x, y = (
        _matrix(features["values"], len(samples)),
        _matrix(targets["values"], len(samples)),
    )
    if x.shape[1] != len(columns) or y.shape[1] != len(names):
        raise ValueError(
            "Calibration matrix dimensions disagree with the declared stack"
        )
    if feature_axes is not None and set(feature_axes) != set(branches):
        raise ValueError("Declare one raw feature axis for each branch")
    fitted = FittedMethodsNestedStack()
    fitted._columns = [by_column[column] for column in columns]
    fitted._response_width = len(names)
    try:
        for node, branch in branches.items():
            model = RolePipeline.from_steps(
                _stack_recipe(branch, selection["branches"][node])
            )
            fitted._models[node] = model
            training = _features(resolve_training_features, node, samples)
            if feature_axes is not None:
                axis = tuple(feature_axes[node])
                if (
                    len(axis) != training.shape[1]
                    or len(set(axis)) != len(axis)
                    or not all(axis)
                ):
                    raise ValueError(
                        "Raw feature identities must be unique and match the training matrix width"
                    )
                fitted._feature_axes[node] = axis
            model.fit(training, y)
        fitted._meta = RolePipeline.from_steps(meta_steps)
        fitted._meta.fit(x, y)
        return fitted
    except BaseException:
        fitted.close()
        raise
