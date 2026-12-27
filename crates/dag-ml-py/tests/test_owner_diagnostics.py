"""DAG-ML score metadata, report policies and Python buffer admission."""

import json
import math
from array import array

import dag_ml
import pytest


def test_grouped_predictions_follow_ordinals_and_explicit_task() -> None:
    means = dag_ml.aggregate_prediction_groups(
        array("d", [8, 1, 2, 5]), array("q", [1, 0, 1, 0]), classification=False,
    )
    assert means == ([3.0, 5.0], None, None, [2, 2], [0, 0])
    weighted = dag_ml.aggregate_prediction_groups(
        [8, 1, 2, 5], [1, 0, 1, 0], weights=[0, 1, 2, 3], method="weighted_mean",
    )
    assert weighted == ([4.0, 2.0], None, None, [2, 1], [0, 0])


def test_grouped_probability_evidence_keeps_axis_and_validates_every_row() -> None:
    probabilities = [[0.375, 0.625], [0.625, 0.375]]
    actual = dag_ml.aggregate_prediction_groups(
        [7, 42], [0, 0], y_proba=probabilities, y_true=[42, 7],
    )
    assert actual == ([0.0], [7.0], [[0.5, 0.5]], [2], [0])
    with pytest.raises(dag_ml.DagMlError, match="distribution"):
        dag_ml.aggregate_prediction_groups(
            [7, 42], [0, 0], y_proba=[[0.25, 0.25], [0.75, 0.75]],
        )
    # Class numbers have no distance, so the option excludes no row.
    kept = dag_ml.aggregate_prediction_groups(
        [7, 42], [0, 0], y_proba=probabilities, y_true=[42, 7], outlier_threshold=0.95,
    )
    assert kept == actual


def test_score_discovery_distinguishes_diagnostic_operand_from_selection() -> None:
    descriptors = json.loads(dag_ml.score_metrics_json())
    by_name = {item["canonical_name"]: item for item in descriptors}
    assert len(by_name) == len(descriptors)
    assert by_name["rmse"]["diagnostic_operand"] == "target_cells"
    assert by_name["balanced_accuracy"]["diagnostic_operand"] == "labels"
    assert by_name["roc_auc"]["diagnostic_operand"] == "probabilities"
    assert by_name["log_loss"]["diagnostic_operand"] == "probabilities"
    assert "auc" in by_name["roc_auc"]["aliases"]
    assert by_name["roc_auc"]["native_selection"] == "roc_auc"
    assert by_name["bias"]["native_selection"] is None
    assert by_name["rmsecv"]["diagnostic_operand"] is None
    assert by_name["bias"]["diagnostic_operand"] == "target_cells"
    assert by_name["bias"]["objective"] is None
    assert by_name["sep"]["descriptive_regression"] == "sep_population"


@pytest.mark.parametrize(
    ("task", "metric", "fold_scores", "expected"),
    [
        ("regression", "r2", [0.125, 0.375, 0.25], ("rmse", "target_cells", 0.25)),
        (
            "binary_classification",
            "AUC",
            [0.5, 1.0],
            ("roc_auc", "probabilities", 0.75),
        ),
        ("multiclass_classification", "mcc", [], ("matthews_corrcoef", "labels", None)),
        (
            "classification",
            "log_loss",
            [0.25, None],
            ("log_loss", "probabilities", None),
        ),
        (
            "classification",
            "accuracy_score",
            [0.25, math.nan],
            ("accuracy", "labels", None),
        ),
        ("regression", "mae", [0.25, math.inf], ("rmse", "target_cells", None)),
    ],
)
def test_validation_plan_preserves_operand_and_requires_complete_fold_mean(
    task, metric, fold_scores, expected
) -> None:
    assert dag_ml.validation_diagnostic_plan(task, metric, fold_scores) == expected


@pytest.mark.parametrize(
    ("task", "metric", "message"),
    [
        ("classification", "rmse", "rmse"),
        ("binary_classification", "rmsep", "rmsep"),
        ("clustering", "accuracy", "clustering"),
    ],
)
def test_validation_plan_refuses_mismatched_tasks_and_stored_scores(
    task, metric, message
) -> None:
    with pytest.raises(dag_ml.DagMlRuntimeError, match=message):
        dag_ml.validation_diagnostic_plan(task, metric, [1.0])


def test_classification_projection_selects_weighted_and_task_specific_scalars() -> None:
    report = {
        "accuracy": 0.25,
        "balanced_accuracy": 0.5,
        "precision_micro": 0.25,
        "precision_macro": 0.375,
        "recall_micro": 0.25,
        "recall_macro": 0.375,
        "f1_micro": 0.25,
        "f1_macro": 0.375,
        "hamming_loss": 0.75,
        "cohen_kappa": -0.125,
        "matthews_corrcoef": -0.25,
        "precision_weighted": 0.125,
        "recall_weighted": 0.25,
        "f1_weighted": 0.125,
        "jaccard_weighted": 0.0625,
        "specificity_binary": 0.75,
        "specificity_macro": 0.625,
    }
    binary = dag_ml.project_classification_diagnostics(report)
    assert binary["specificity"] == 0.75
    assert binary["f1"] == 0.125
    assert binary["f1_macro"] == 0.375
    assert binary["recall"] == 0.25
    assert binary["balanced_accuracy"] == 0.5
    assert "f1_weighted" not in binary
    assert dag_ml.project_classification_diagnostics(report, multiclass=True) == {
        **binary,
        "specificity": 0.625,
    }
    assert (
        dag_ml.project_classification_diagnostics(
            {**report, "specificity_binary": math.nan}
        )["specificity"]
        == 0.625
    )
    del report["f1_weighted"]
    with pytest.raises(dag_ml.DagMlRuntimeError, match="f1_weighted"):
        dag_ml.project_classification_diagnostics(report)


def _double_matrix(values, rows, columns):
    return memoryview(array("d", values)).cast("B").cast("d", (rows, columns))


def test_probability_classes_preserves_row_order_and_first_exact_tie() -> None:
    higher = math.nextafter(0.375, 1.0)
    matrix = _double_matrix(
        [0.125, 0.375, 0.375, 0.125, 0.125, 0.375, higher, 0.125, 0.5, 0.0, 0.0, 0.5],
        3,
        4,
    )
    assert dag_ml.probability_classes(matrix) == [1, 2, 0]
    binary = _double_matrix([0.5, math.nextafter(0.5, 1.0), 0.25], 3, 1)
    assert dag_ml.probability_classes(binary) == [0, 1, 0]


def test_probability_classes_refuses_strided_flat_and_misaligned_buffers() -> None:
    matrix = _double_matrix([0.5] * 6, 3, 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        dag_ml.probability_classes(matrix[::2])
    with pytest.raises(ValueError, match="matrix"):
        dag_ml.probability_classes(array("d", [0.5, 0.5]))
    unaligned = memoryview(bytearray(17))[1:].cast("d", (1, 2))
    with pytest.raises(BufferError, match="aligned"):
        dag_ml.probability_classes(unaligned)
    wrong_type = memoryview(array("f", [0.5, 0.5])).cast("B").cast("f", (1, 2))
    with pytest.raises(BufferError, match="compatible with f64"):
        dag_ml.probability_classes(wrong_type)


def test_probability_classes_refuses_invalid_values_in_a_later_row() -> None:
    matrix = _double_matrix([0.625, 0.375, 0.75, 0.75], 2, 2)
    with pytest.raises(dag_ml.DagMlRuntimeError, match="summing to one"):
        dag_ml.probability_classes(matrix)


def test_regression_reduction_selects_named_scalar_and_preserves_nonfinite_values() -> (
    None
):
    reports = [
        {"sep_population": 2.0, "sep": 900.0},
        {"sep_population": 6.0, "sep": 800.0},
    ]
    assert dag_ml.aggregate_regression_diagnostics(reports, 3, metric="sep") == {
        "sep": 4.0
    }
    undefined = dag_ml.aggregate_regression_diagnostics([{"r2": 1.0}], 1, metric="r2")
    assert math.isnan(undefined["r2"])
    infinite = dag_ml.aggregate_regression_diagnostics(
        [{"rpd_population": math.inf}, {"rpd_population": 2.0}], 3, metric="rpd"
    )
    assert infinite["rpd"] == math.inf


def test_regression_reduction_refuses_incomplete_target_reports() -> None:
    with pytest.raises(
        dag_ml.DagMlRuntimeError, match="target 1 lacks scalar nrmse_range"
    ):
        dag_ml.aggregate_regression_diagnostics(
            [{"nrmse_range": 0.25}, {"nrmse": 0.5}], 2, metric="nrmse"
        )
    with pytest.raises(dag_ml.DagMlRuntimeError, match="one sample and one target"):
        dag_ml.aggregate_regression_diagnostics([{"mse": 1.0}], 0, metric="mse")
