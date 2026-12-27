"""Within-branch stacking reduction through the Python facade."""

import math
from array import array

import dag_ml
import pytest


def _double_matrix(values, rows, columns):
    return memoryview(array("d", values)).cast("B").cast("d", (rows, columns))


def test_means_accumulate_in_model_order() -> None:
    models = [[[0.1, 1e16]], [[0.2, 1.0]], [[0.3, -1e16]]]
    # 1e16 absorbs the 1.0 of the second model; exact summation would not.
    assert dag_ml.reduce_stacking_predictions(models, "mean") == [
        [(0.1 + 0.2 + 0.3) / 3.0, 0.0]
    ]
    reordered = [models[0], models[2], models[1]]
    assert dag_ml.reduce_stacking_predictions(reordered, "mean")[0][1] == 1.0 / 3.0

    first, second, third = 0.1, 0.0, 0.7
    assert dag_ml.reduce_stacking_predictions(
        [[[0.1]], [[0.2]], [[0.3]]], "weighted_mean", [first, second, third]
    ) == [
        [(0.1 * first + 0.2 * second + 0.3 * third) / (first + second + third)]
    ]


def test_weighted_mean_without_weights_is_the_plain_mean() -> None:
    models = [[[0.1], [0.7]], [[0.2], [0.4]]]
    assert dag_ml.reduce_stacking_predictions(
        models, "weighted_mean"
    ) == dag_ml.reduce_stacking_predictions(models, "mean")


def test_probability_mean_pads_missing_classes_without_renormalizing() -> None:
    models = [[[0.2, 0.3, 0.5], [0.25, 0.25, 0.25]], [[0.6, 0.4], [0.5, 0.25]]]
    expected = [
        [(0.2 + 0.6) / 2.0, (0.3 + 0.4) / 2.0, 0.5 / 2.0],
        [0.375, 0.25, 0.125],
    ]
    names = [["a", "b", "c"], ["a", "b"]]
    # Without class names, nothing tells which class the second model misses.
    with pytest.raises(dag_ml.DagMlValidationError, match="class names"):
        dag_ml.reduce_stacking_predictions(models, "proba_mean")
    reduced = dag_ml.reduce_stacking_predictions(
        models, "proba_mean", target_names=names
    )
    assert reduced == expected
    assert sum(reduced[1]) == 0.75


def test_probability_mean_places_columns_by_class_name() -> None:
    # The second model never saw class "b": (0.1 + 0.1, 0.1 + 0, 0.8 + 0.9) / 2.
    reduced = dag_ml.reduce_stacking_predictions(
        [[[0.1, 0.1, 0.8]], [[0.1, 0.9]]],
        "proba_mean",
        target_names=[["a", "b", "c"], ["a", "c"]],
    )
    assert reduced == [pytest.approx([0.1, 0.05, 0.85])]


def test_buffers_strided_views_and_sequences_agree() -> None:
    rows = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    matrix = _double_matrix([cell for row in rows for cell in row], 3, 2)
    expected = dag_ml.reduce_stacking_predictions([rows, rows], "mean")
    assert dag_ml.reduce_stacking_predictions((matrix, rows), "mean") == expected

    numpy = pytest.importorskip("numpy")
    values = numpy.array(rows)
    assert dag_ml.reduce_stacking_predictions([values, values], "mean") == expected
    fortran = numpy.asfortranarray(values)
    assert dag_ml.reduce_stacking_predictions([fortran, matrix], "mean") == expected
    assert (
        dag_ml.reduce_stacking_predictions([values[::-1]] * 2, "mean")
        == expected[::-1]
    )
    single = values.astype("float32")
    assert dag_ml.reduce_stacking_predictions([single], "mean") == single.tolist()


@pytest.mark.parametrize(
    ("values", "aggregate", "options", "message"),
    [
        ([], "mean", {}, "at least one"),
        ([], "proba_mean", {}, "at least one"),
        ([[]], "mean", {}, "empty prediction rows"),
        ([[[]]], "proba_mean", {}, "empty prediction rows"),
        ([[[1.0, 2.0], [3.0]]], "mean", {}, "ragged"),
        ([[[math.nan]]], "mean", {}, "non-finite"),
        ([[[0.5, math.inf]]], "proba_mean", {}, "non-finite"),
        ([[[1.0]], [[1.0], [2.0]]], "mean", {}, "same samples"),
        ([[[1.0]], [[1.0], [2.0]]], "proba_mean", {}, "same samples"),
        ([[[1.0]], [[1.0, 2.0]]], "mean", {}, "prediction width"),
        ([[[1.0]]], "median", {}, "unsupported stacking aggregation"),
        ([[[1.0]]], "mean", {"weights": [1.0]}, "does not accept weights"),
        ([[[1.0]]], "proba_mean", {"weights": [1.0]}, "does not accept weights"),
        ([[[1.0]]], "weighted_mean", {"weights": []}, "must match"),
        ([[[1.0]]], "weighted_mean", {"weights": [0.0]}, "zero total"),
        ([[[1.0]]], "weighted_mean", {"weights": [-1.0]}, "non-negative"),
        ([[[1.0]]], "weighted_mean", {"weights": [math.nan]}, "finite"),
        ([[[1.0]]], "weighted_mean", {"weights": [math.inf]}, "finite"),
        ([[[1.0]]], "mean", {"target_names": []}, "must match model count"),
        ([[[1.0]]], "mean", {"target_names": [["y", "z"]]}, "target names for width"),
        (
            [[[1.0]], [[2.0]]],
            "mean",
            {"target_names": [["y"], ["z"]]},
            "differ in target names",
        ),
        (
            [[[0.5, 0.5]], [[1.0]]],
            "proba_mean",
            {"target_names": [["a", "b"], ["c"]]},
            "incompatible class names",
        ),
    ],
)
def test_invalid_reductions_are_refused(values, aggregate, options, message) -> None:
    with pytest.raises(dag_ml.DagMlValidationError, match=message):
        dag_ml.reduce_stacking_predictions(values, aggregate, **options)


def test_outputs_that_are_not_matrices_are_refused() -> None:
    with pytest.raises(ValueError, match="2-D"):
        dag_ml.reduce_stacking_predictions([array("d", [1.0, 2.0])], "mean")
    with pytest.raises(ValueError, match="2-D"):
        dag_ml.reduce_stacking_predictions([memoryview(array("f", [1.0]))], "mean")
    with pytest.raises(TypeError):
        dag_ml.reduce_stacking_predictions([[1.0, 2.0]], "mean")


def test_stacking_weights_scope_reports_by_port_variant_and_fold() -> None:
    report = {
        "producer_node": "model:left",
        "producer_port": "oof",
        "partition": "validation",
        "level": "sample",
        "fold_id": "fold:0",
        "variant_id": "variant:0",
    }
    reports = [
        {**report, "metrics": {"rmse": 2.0}},
        {**report, "fold_id": "fold:1", "metrics": {"rmse": 6.0}},
        {**report, "fold_id": "fold:inner", "metrics": {"rmse": 100.0}},
        {**report, "fold_id": None, "metrics": {"rmse": 100.0}},
        {**report, "producer_port": None, "metrics": {"rmse": 100.0}},
        {**report, "variant_id": "variant:1", "metrics": {"rmse": 100.0}},
        {**report, "partition": "test", "metrics": {"rmse": 100.0}},
        {**report, "level": "target", "metrics": {"rmse": 100.0}},
        {**report, "metrics": {"rmse": math.nan}},
        {**report, "metrics": {"rmse": math.inf}},
        {**report, "metrics": {"mae": 100.0}},
        {**report, "producer_node": "model:right", "producer_port": None, "metrics": {"rmse": 0.0}},
        {**report, "producer_node": "model:right", "producer_port": None, "fold_id": "fold:1", "metrics": {"rmse": 0.0}},
        {"producer_node": "model:meta", "partition": "final"},
    ]
    scope = {"fold_ids": ["fold:0", "fold:1"], "variant_id": "variant:0"}
    assert dag_ml.stacking_weights(
        ["model:right", "model:left"], "rmse", reports, producer_ports=[None, "oof"], **scope
    ) == [1e10, 1.0 / (4.0 + 1e-10)]
    with pytest.raises(dag_ml.DagMlValidationError, match="in every fold for model `model:missing`"):
        dag_ml.stacking_weights(["model:right", "model:missing"], "rmse", reports, **scope)
    assert dag_ml.stacking_weights(
        ["model:left"], "rmse", reports, producer_ports=["oof"], fold_ids=[]
    ) is None


@pytest.mark.parametrize("metric", ["f1", "accuracy", "balanced_accuracy", "r2"])
def test_stacking_weights_use_native_maximize_direction(metric: str) -> None:
    report = {"partition": "validation", "level": "sample", "fold_id": "fold:0"}
    reports = [
        {**report, "producer_node": "model:a", "metrics": {metric: -0.5}},
        {**report, "producer_node": "model:b", "metrics": {metric: 0.6}},
    ]
    assert dag_ml.stacking_weights(["model:a", "model:b"], metric, reports) == [0.0, 0.6]
    assert dag_ml.stacking_weights(["model:a"], metric, reports) is None


@pytest.mark.parametrize(
    ("producers", "metric", "options", "message"),
    [
        (["model/a"], "rmse", {}, "identifier"),
        (["model:a"], "unknown", {}, "metric"),
        (["model:a"], "rmse", {"fold_ids": ["fold/0"]}, "identifier"),
        (["model:a"], "rmse", {"variant_id": "invalid/variant"}, "identifier"),
        (["model:a"], "rmse", {"producer_ports": []}, "producer_ports"),
        (["model:a"], "rmse", {"producer_ports": [" "]}, "producer_ports"),
    ],
)
def test_invalid_stacking_weight_requests_are_refused(
    producers, metric, options, message
) -> None:
    with pytest.raises(dag_ml.DagMlValidationError, match=message):
        dag_ml.stacking_weights(producers, metric, [], **options)
