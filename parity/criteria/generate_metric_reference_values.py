#!/usr/bin/env python3
"""Write the scikit-learn reference values of the native metrics.

Run it with NumPy and scikit-learn. ``--check`` compares the stored file with a
new computation and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from scipy import stats
from sklearn import metrics

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "crates/dag-ml-core/tests/fixtures/metric_reference_values.v1.json"
)
TOLERANCE = 1e-12


def regression_case(name: str, truth: Any, predicted: Any) -> dict[str, Any]:
    """Score every target alone, then average the targets with equal weights."""
    truth, predicted = np.asarray(truth, float), np.asarray(predicted, float)
    per_target = {
        "mse": metrics.mean_squared_error(truth, predicted, multioutput="raw_values"),
        "rmse": metrics.root_mean_squared_error(
            truth, predicted, multioutput="raw_values"
        ),
        "mae": metrics.mean_absolute_error(truth, predicted, multioutput="raw_values"),
        "r2": metrics.r2_score(truth, predicted, multioutput="raw_values"),
        "mape": metrics.mean_absolute_percentage_error(
            truth, predicted, multioutput="raw_values"
        ),
        "median_ae": metrics.median_absolute_error(
            truth, predicted, multioutput="raw_values"
        ),
        "explained_variance": metrics.explained_variance_score(
            truth, predicted, multioutput="raw_values"
        ),
        "max_error": by_target(metrics.max_error, truth, predicted),
        "pearson_r": by_target(
            lambda t, p: stats.pearsonr(t, p).statistic, truth, predicted
        ),
        "spearman_r": by_target(
            lambda t, p: stats.spearmanr(t, p).statistic, truth, predicted
        ),
    }
    # The definitions of nirs4all 1.10 (`nirs4all/core/metrics.py`).
    spread, extent = truth.std(axis=0), np.ptp(truth, axis=0)
    sep = (predicted - truth).std(axis=0)
    per_target |= {
        "sep": sep,
        "nrmse": per_target["rmse"] / extent,
        "nmse": per_target["mse"] / truth.var(axis=0),
        "nmae": per_target["mae"] / extent,
        "consistency": 1 - per_target["rmse"] / spread,
    }
    if (sep > 0).all():
        per_target["rpd"] = spread / sep
    return {
        "name": name,
        "truth": truth.tolist(),
        "predicted": predicted.tolist(),
        "per_target": {key: value.tolist() for key, value in per_target.items()},
        "expected": {key: float(value.mean()) for key, value in per_target.items()},
    }


def by_target(score: Any, truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    columns = zip(truth.T, predicted.T, strict=True)
    return np.array([float(score(t, p)) for t, p in columns])


def label_scores(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    averaged = {
        "precision": metrics.precision_score,
        "recall": metrics.recall_score,
        "f1": metrics.f1_score,
    }
    scores = {
        f"{name}_{average}": float(
            score(truth, predicted, average=average, zero_division=0)
        )
        for name, score in averaged.items()
        for average in ("micro", "macro")
    }
    others = {
        "matthews_corrcoef": metrics.matthews_corrcoef(truth, predicted),
        "cohen_kappa": metrics.cohen_kappa_score(truth, predicted),
        "hamming_loss": metrics.hamming_loss(truth, predicted),
        "specificity": specificity(truth, predicted),
    }
    # The kappa of one single class divides by zero.
    scores |= {name: float(value) for name, value in others.items() if value == value}
    for name, score in (*averaged.items(), ("jaccard", metrics.jaccard_score)):
        if name != "f1":
            scores[name] = float(
                score(truth, predicted, average="weighted", zero_division=0)
            )
    return scores | {
        "accuracy": float(metrics.accuracy_score(truth, predicted)),
        "balanced_accuracy": float(metrics.balanced_accuracy_score(truth, predicted)),
        "f1": float(
            metrics.f1_score(truth, predicted, average="weighted", zero_division=0)
        ),
    }


def specificity(truth: np.ndarray, predicted: np.ndarray) -> float:
    """The share of the other rows that a class does not take, by scikit-learn's recall.

    Two classes have the one of the first class as the negative one, as in nirs4all 1.10.
    More classes have the mean of theirs.
    """
    classes = np.union1d(truth, predicted)
    shares = [
        metrics.recall_score(truth != label, predicted != label, zero_division=0)
        for label in classes
    ]
    return float(shares[1] if classes.size == 2 else np.mean(shares))


def label_case(name: str, truth: Any, predicted: Any) -> dict[str, Any]:
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    return {
        "name": name,
        "truth": truth.tolist(),
        "predicted": predicted.tolist(),
        "expected": label_scores(truth, predicted),
    }


def probability_case(
    name: str, class_labels: list[int], truth: Any, rows: Any
) -> dict[str, Any]:
    """``rows`` has one column for each class, in the order of ``class_labels``."""
    truth, rows = np.asarray(truth), np.asarray(rows, float)
    labels = np.asarray(class_labels)
    order = np.argsort(labels)  # scikit-learn wants the columns in label order.
    if np.unique(truth).size < 2:
        auc = None
    elif labels.size == 2:
        auc = float(metrics.roc_auc_score(truth == labels[1], rows[:, 1]))
    else:
        auc = float(
            metrics.roc_auc_score(
                truth,
                rows[:, order],
                labels=labels[order],
                multi_class="ovr",
                average="weighted",
            )
        )
    loss = float(metrics.log_loss(truth, rows[:, order], labels=labels[order]))
    return {
        "name": name,
        "class_labels": labels.tolist(),
        "truth": truth.tolist(),
        "rows": rows.tolist(),
        # np.argmax keeps the first of two equal columns.
        "expected": label_scores(truth, labels[rows.argmax(axis=1)]),
        "roc_auc": auc,
        "log_loss": loss,
    }


def build() -> dict[str, Any]:
    random = np.random.default_rng(20261222)
    truth = np.round(random.normal([12.0, 0.4, -300.0], [3.0, 0.1, 40.0], (9, 3)), 3)
    predicted = np.round(truth + random.normal(0.0, [1.5, 0.08, 25.0], (9, 3)), 3)
    offset = np.array([[0.0, 100.0], [1.0, 110.0], [2.0, 120.0], [3.0, 130.0]])
    classes = random.choice([2, 5, 11, 40], size=30, p=[0.6, 0.2, 0.15, 0.05])
    guesses = np.where(
        random.random(30) < 0.6, classes, random.choice([2, 5, 11, 40], size=30)
    )
    draws = random.multinomial(20, [0.5, 0.3, 0.2], size=24) / 20.0
    positive = np.array([0.50, 0.50, 0.20, 0.49, 0.80, 0.95])
    return {
        "schema_version": 1,
        "written_by": "parity/criteria/generate_metric_reference_values.py",
        "reference": f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}",
        "relative_tolerance": TOLERANCE,
        "regression": [
            regression_case(
                "one_exact_target_and_one_offset", offset, offset + [0.0, 10.0]
            ),
            regression_case(
                "residuals_2_-1_0_3", [[2], [3], [6], [9]], [[4], [2], [6], [12]]
            ),
            regression_case("three_scales", truth, predicted),
            regression_case(
                "worse_than_the_mean", [[1], [2], [2], [3]], [[3], [2], [2], [1]]
            ),
        ],
        "labels": [
            label_case(
                "one_class_is_only_predicted_and_one_is_never_predicted",
                [3, 10, 3, 3, 91, 3, 10, 3, 10, 3],
                [3, 10, 3, 10, 10, 7, 10, 3, 3, 3],
            ),
            label_case(
                "two_observed_classes_and_a_third_prediction",
                [3, 3, 3, 3, 10, 10],
                [3, 3, 7, 10, 10, 10],
            ),
            label_case("binary", [3, 3, 3, 3, 10, 10], [3, 10, 3, 3, 10, 3]),
            label_case("one_predicted_class", [0, 0, 0, 1, 2], [0, 0, 0, 0, 0]),
            label_case("four_unequal_classes", classes, guesses),
        ],
        "probabilities": [
            probability_case(
                "binary_with_ties",
                [0, 1],
                [0, 1, 1, 0, 1, 0],
                np.column_stack([1.0 - positive, positive]),
            ),
            probability_case(
                "columns_are_not_in_label_order",
                [41, 7],
                [41, 7, 41, 7],
                [[0.90, 0.10], [0.10, 0.90], [0.80, 0.20], [0.20, 0.80]],
            ),
            probability_case(
                "three_classes_not_in_label_order",
                [2, 1, 0],
                [0, 2, 1, 0, 2, 1],
                [
                    [0.10, 0.20, 0.70],
                    [0.60, 0.30, 0.10],
                    [0.10, 0.80, 0.10],
                    [0.20, 0.10, 0.70],
                    [0.35, 0.50, 0.15],
                    [0.20, 0.70, 0.10],
                ],
            ),
            probability_case(
                "endpoints_and_one_observed_class",
                [0, 1],
                [1, 1, 1, 1],
                [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            ),
            probability_case(
                "three_classes_with_many_ties", [0, 1, 2], np.arange(24) % 3, draws
            ),
        ],
    }


def same(stored: Any, computed: Any) -> bool:
    """Compare two documents. Another library version may change the last bits."""
    if isinstance(stored, dict):
        return (
            isinstance(computed, dict)
            and stored.keys() == computed.keys()
            and all(
                key == "reference" or same(stored[key], computed[key]) for key in stored
            )
        )
    if isinstance(stored, list):
        return (
            isinstance(computed, list)
            and len(stored) == len(computed)
            and all(map(same, stored, computed))
        )
    if isinstance(stored, float) and isinstance(computed, float):
        return math.isclose(stored, computed, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
    return stored == computed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Classes that only the predictions contain.
        document = build()
    if arguments.check:
        if not same(json.loads(FIXTURE.read_text(encoding="utf-8")), document):
            raise SystemExit(f"{FIXTURE} differs from scikit-learn")
        return
    text = json.dumps(document, indent=1, allow_nan=False)
    FIXTURE.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
