"""Metric names, directions and reductions against scikit-learn and hand counts."""

from __future__ import annotations

import json
from typing import Any

import dag_ml
import pytest

numpy = pytest.importorskip("numpy")
metrics = pytest.importorskip("sklearn.metrics")
UndefinedMetricWarning = pytest.importorskip(
    "sklearn.exceptions"
).UndefinedMetricWarning


def _descriptors() -> dict[str, dict[str, Any]]:
    """Return each metric under its name and under its aliases."""
    return {
        name: item
        for item in json.loads(dag_ml.score_metrics_json())
        for name in [item["canonical_name"], *item["aliases"]]
    }


@pytest.mark.parametrize(
    ("name", "scorer"),
    [
        ("mse", "neg_mean_squared_error"),
        ("rmse", "neg_root_mean_squared_error"),
        ("mae", "neg_mean_absolute_error"),
        ("mape", "neg_mean_absolute_percentage_error"),
        ("median_ae", "neg_median_absolute_error"),
        ("max_error", "neg_max_error"),
        ("log_loss", "neg_log_loss"),
        ("r2", "r2"),
        ("explained_variance", "explained_variance"),
        ("accuracy", "accuracy"),
        ("balanced_accuracy", "balanced_accuracy"),
        ("roc_auc", "roc_auc"),
        ("matthews_corrcoef", "matthews_corrcoef"),
        ("f1", "f1_weighted"),
        ("f1_micro", "f1_micro"),
        ("f1_macro", "f1_macro"),
        ("precision", "precision_weighted"),
        ("precision_micro", "precision_micro"),
        ("precision_macro", "precision_macro"),
        ("recall", "recall_weighted"),
        ("recall_micro", "recall_micro"),
        ("recall_macro", "recall_macro"),
        ("jaccard", "jaccard_weighted"),
    ],
)
def test_directions_follow_the_scikit_learn_scorers(name: str, scorer: str) -> None:
    metrics.get_scorer(scorer)  # Raises when scikit-learn does not have the name.
    # scikit-learn maximizes every scorer, so it negates the losses.
    expected = "minimize" if scorer.startswith("neg_") else "maximize"
    assert _descriptors()[name]["objective"] == expected


@pytest.mark.parametrize(
    ("names", "objective"),
    [
        # Errors: a perfect prediction gives zero.
        (
            ["nrmse", "nmse", "nmae", "sep", "rmsecv", "rmsep", "hamming_loss"],
            "minimize",
        ),
        # Agreement: a perfect prediction gives the largest value.
        (
            ["pearson_r", "spearman_r", "consistency", "cohen_kappa", "specificity"],
            "maximize",
        ),
        # Dispersion of the reference values divided by the error.
        (["rpd", "rpiq"], "maximize"),
        # A signed error has no order.
        (["bias"], None),
    ],
)
def test_directions_of_the_scores_without_a_scorer(
    names: list[str], objective: str | None
) -> None:
    descriptors = _descriptors()
    assert [descriptors[name]["objective"] for name in names] == [objective] * len(
        names
    )


@pytest.mark.parametrize(
    ("alias", "name"),
    [
        ("mean_squared_error", "mse"),
        ("root_mean_squared_error", "rmse"),
        ("mean_absolute_error", "mae"),
        ("mean_absolute_percentage_error", "mape"),
        ("median_absolute_error", "median_ae"),
        ("r2_score", "r2"),
        ("explained_variance_score", "explained_variance"),
        ("accuracy_score", "accuracy"),
        ("balanced_accuracy_score", "balanced_accuracy"),
        ("f1_score", "f1"),
        ("f1_weighted", "f1"),
        ("auc", "roc_auc"),
        ("roc_auc_score", "roc_auc"),
        ("mcc", "matthews_corrcoef"),
        ("kappa", "cohen_kappa"),
        ("jaccard_score", "jaccard"),
        ("balanced_precision", "precision_macro"),
        ("balanced_recall", "recall_macro"),
    ],
)
def test_an_alias_describes_the_same_metric(alias: str, name: str) -> None:
    assert _descriptors()[alias]["canonical_name"] == name


@pytest.mark.parametrize(
    ("alias", "name"),
    [
        ("Balanced_Accuracy", "balanced_accuracy"),
        ("F1_SCORE", "f1"),
        ("MCC", "matthews_corrcoef"),
        ("KAPPA", "cohen_kappa"),
        ("JACCARD_SCORE", "jaccard"),
        ("LOG_LOSS", "log_loss"),
    ],
)
def test_metric_names_ignore_case(alias: str, name: str) -> None:
    assert dag_ml.validation_diagnostic_plan("classification", alias, [])[0] == name


def _hard_label_report(truth: Any, predicted: Any) -> dict[str, float]:
    """Return the scalars that Methods provides, computed with scikit-learn."""
    labels = numpy.union1d(truth, predicted)
    report = {
        "accuracy": metrics.accuracy_score(truth, predicted),
        "balanced_accuracy": metrics.recall_score(
            truth,
            predicted,
            labels=numpy.unique(truth),
            average="macro",
            zero_division=0,
        ),
        "hamming_loss": metrics.hamming_loss(truth, predicted),
        "matthews_corrcoef": metrics.matthews_corrcoef(truth, predicted),
        "cohen_kappa": metrics.cohen_kappa_score(truth, predicted),
        "jaccard_weighted": metrics.jaccard_score(
            truth, predicted, average="weighted", zero_division=0
        ),
    }
    for average in ("micro", "macro", "weighted"):
        values = metrics.precision_recall_fscore_support(
            truth, predicted, average=average, zero_division=0
        )
        for name, value in zip(("precision", "recall", "f1"), values, strict=False):
            report[f"{name}_{average}"] = value
    confusion = metrics.multilabel_confusion_matrix(truth, predicted, labels=labels)
    negatives = confusion[:, 0].sum(axis=1)
    specificity = confusion[:, 0, 0] / numpy.maximum(negatives, 1)
    report["specificity_macro"] = specificity.mean()
    report["specificity_binary"] = specificity[1] if labels.size == 2 else numpy.nan
    return {name: float(value) for name, value in report.items()}


def test_public_names_keep_weighted_observed_and_union_averages_apart() -> None:
    # Class 7 is only predicted, and class 91 is never predicted.
    truth = numpy.array([3, 10, 3, 3, 91, 3, 10, 3, 10, 3])
    predicted = numpy.array([3, 10, 3, 10, 10, 7, 10, 3, 3, 3])
    scores = dag_ml.project_classification_diagnostics(
        _hard_label_report(truth, predicted), multiclass=True
    )
    expected = {
        # Recalls of classes 3, 10 and 91: 4/6, 2/3 and 0.
        "balanced_accuracy": 4 / 9,
        # Class 7 adds a fourth recall of zero.
        "recall_macro": 1 / 3,
        "recall": 6 / 10,
        # Classes 3, 7, 10 and 91 against the others.
        "specificity": (3 / 4 + 9 / 10 + 5 / 7 + 1) / 4,
        "hamming_loss": 4 / 10,
        "precision": metrics.precision_score(
            truth, predicted, average="weighted", zero_division=0
        ),
        "f1": metrics.f1_score(truth, predicted, average="weighted", zero_division=0),
        "jaccard": metrics.jaccard_score(
            truth, predicted, average="weighted", zero_division=0
        ),
    }
    assert {name: scores[name] for name in expected} == pytest.approx(
        expected, rel=1e-12
    )


def test_specificity_depends_on_the_task_and_on_the_labels() -> None:
    truth = numpy.array([3, 3, 3, 3, 10, 10])
    two_labels = _hard_label_report(truth, numpy.array([3, 10, 3, 3, 10, 3]))
    three_labels = _hard_label_report(truth, numpy.array([3, 3, 7, 10, 10, 10]))
    for report, multiclass, expected in [
        (two_labels, False, 3 / 4),
        (two_labels, True, (3 / 4 + 1 / 2) / 2),
        # A third predicted label leaves no single negative class.
        (three_labels, False, (1 + 5 / 6 + 3 / 4) / 3),
    ]:
        scores = dag_ml.project_classification_diagnostics(
            report, multiclass=multiclass
        )
        assert scores["specificity"] == pytest.approx(expected, rel=1e-12)


def test_the_targets_have_equal_weights_after_their_own_normalization() -> None:
    truth = numpy.array([[2.0, 100.0], [3.0, 120.0], [6.0, 170.0], [9.0, 210.0]])
    error = numpy.array([[2.0, 0.0], [-1.0, 8.0], [0.0, 0.0], [3.0, 0.0]])
    rmse = numpy.sqrt((error**2).mean(axis=0))
    per_target = {
        "rmse": rmse,
        "mae": numpy.abs(error).mean(axis=0),
        "r2": metrics.r2_score(truth, truth + error, multioutput="raw_values"),
        "sep": error.std(axis=0),
        "rpd": truth.std(axis=0) / error.std(axis=0),
        "nrmse": rmse / numpy.ptp(truth, axis=0),
        "nmae": numpy.abs(error).mean(axis=0) / numpy.ptp(truth, axis=0),
    }
    # The report of Methods names the divisor of these three scores.
    outputs = {"sep": "sep_population", "rpd": "rpd_population", "nrmse": "nrmse_range"}
    for name, values in per_target.items():
        reports = [{outputs.get(name, name): float(value)} for value in values]
        reduced = dag_ml.aggregate_regression_diagnostics(
            reports, len(truth), metric=name
        )
        assert reduced == {name: pytest.approx(values.mean(), rel=1e-12)}
    # A hand count: SEP is sqrt(10 / 4) and sqrt(48 / 4).
    assert per_target["sep"].mean() == pytest.approx((2.5**0.5 + 12**0.5) / 2)


def test_one_row_has_errors_but_no_r2() -> None:
    truth, predicted = numpy.array([[1.0, 3.0]]), numpy.array([[1.25, 3.25]])
    raw = {"multioutput": "raw_values"}
    with pytest.warns(UndefinedMetricWarning):
        assert numpy.isnan(metrics.r2_score(truth, predicted, **raw)).all()
    for name, score in [
        ("rmse", metrics.root_mean_squared_error),
        ("mae", metrics.mean_absolute_error),
    ]:
        values = score(truth, predicted, **raw)
        reports = [{name: float(value)} for value in values]
        assert dag_ml.aggregate_regression_diagnostics(reports, 1, metric=name) == {
            name: 0.25
        }
    # A constant target gives a finite R2 in the report. One row leaves it undefined.
    reduced = dag_ml.aggregate_regression_diagnostics([{"r2": 0.0}] * 2, 1, metric="r2")
    assert list(reduced) == ["r2"]
    assert numpy.isnan(reduced["r2"])


def test_binary_decisions_need_more_than_one_half() -> None:
    truth = numpy.array([0, 1, 1, 0, 1, 0])
    positive = numpy.array([0.50, 0.50, 0.20, 0.49, 0.80, 0.95])
    decisions = dag_ml.probability_classes(positive[:, None])
    assert decisions == [0, 0, 0, 0, 1, 1]
    # Two columns give the same decisions as the column of the second class.
    assert (
        dag_ml.probability_classes(numpy.column_stack([1 - positive, positive]))
        == decisions
    )
    assert metrics.accuracy_score(truth, decisions) == 1 / 2
