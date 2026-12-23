"""Aligned split-conformal arrays through the Python facade."""

import math
from array import array

import dag_ml
import pytest

INF = math.inf


def _column(values):
    return [[value] for value in values]


def _double_matrix(values, rows, columns):
    return memoryview(array("d", values)).cast("B").cast("d", (rows, columns))


def test_score_quantiles_keep_coverage_order_and_unbounded_ranks() -> None:
    radii = dag_ml.conformal_score_quantiles([3.0, 1.0, 2.0], [0.5, 0.75, 0.9])
    assert radii == [2.0, 3.0, INF]
    assert dag_ml.conformal_score_quantiles([-1.0], [0.5]) == [-1.0]
    assert dag_ml.conformal_score_quantiles(array("d", [1.0]), (0.5,)) == [1.0]
    scores = memoryview(array("d", [3.0, 100.0, 1.0, 100.0, 2.0]))[::2]
    assert dag_ml.conformal_score_quantiles(scores, [0.5, 0.75, 0.9]) == radii
    with pytest.raises(dag_ml.DagMlValidationError, match="one-dimensional"):
        dag_ml.conformal_score_quantiles(_double_matrix([1.0, 2.0], 2, 1), [0.5])


def test_calibration_returns_row_ordered_scores_for_all_rows_and_groups() -> None:
    truth = [5.0, -1.0, 3.0, 2.0, -4.0]
    options = {"coverages": [0.5, 0.75], "group_keys": ["b", "a", "b", "a", "b"]}
    expected = (
        ([5.0, 1.0, 3.0, 2.0, 4.0], [3.0, 5.0]),
        {"a": ([1.0, 2.0], [2.0, INF]), "b": ([5.0, 3.0, 4.0], [4.0, 5.0])},
    )
    points = _column([0.0] * 5)
    assert (
        dag_ml.calibrate_aligned_conformal(_column(truth), points, **options)
        == expected
    )
    buffer = _double_matrix(truth, 5, 1)
    assert dag_ml.calibrate_aligned_conformal(buffer, points, **options) == expected

    numpy = pytest.importorskip("numpy")
    column = numpy.array(truth).reshape(-1, 1)
    for values in (column, column.astype("float32")):
        assert dag_ml.calibrate_aligned_conformal(values, points, **options) == expected


def test_repeated_scans_give_one_score_per_unit() -> None:
    # The largest score of each specimen is 5, 3 and 4. Counting the six rows
    # as independent gives the radii 3, 5 and infinity.
    truth, points = _column([1.0, -5.0, 2.0, 3.0, 4.0, -0.5]), _column([0.0] * 6)
    units = ["a", "a", "b", "b", "c", "c"]
    assert dag_ml.calibrate_aligned_conformal(
        truth, points, [0.5, 0.75, 0.9], unit_keys=units
    ) == (([5.0, 3.0, 4.0], [4.0, 5.0, INF]), {})
    overall, groups = dag_ml.calibrate_aligned_conformal(
        truth, points, [0.5], group_keys=["x"] * 3 + ["y"] * 3, unit_keys=units
    )
    assert overall == ([5.0, 3.0, 4.0], [4.0])
    assert groups == {"x": ([5.0, 2.0], [5.0]), "y": ([3.0, 4.0], [4.0])}


def test_joint_max_scores_each_row_by_its_largest_residual() -> None:
    assert dag_ml.calibrate_aligned_conformal(
        [[1.0, -4.0], [3.0, 0.0]],
        [[0.0, 0.0], [0.5, 1.0]],
        [0.3, 0.5],
        multi_target="joint_max",
    ) == (([4.0, 2.5], [2.5, 4.0]), {})


def test_finite_and_unbounded_groups_apply_and_evaluate() -> None:
    lower, upper = dag_ml.apply_aligned_conformal(
        _double_matrix([1.0, 2.0, -1.0], 3, 1),
        0.5,
        9.0,
        group_keys=["a", "b", "a"],
        group_radii={"a": 0.5, "b": INF},
    )
    assert lower == [[0.5], [-INF], [-1.5]]
    assert upper == [[1.5], [INF], [-0.5]]

    metrics = dag_ml.evaluate_aligned_conformal(
        [[1.5], [100.0], [-2.0]], lower, upper, 0.5
    )
    assert metrics == {
        "observed_coverage": 2 / 3,
        "coverage_gap": 2 / 3 - 0.5,
        "mean_width": INF,
        "median_width": 1.0,
        "mean_interval_score": INF,
        "n_samples": 3,
        "n_covered": 2,
        "n_missed_below": 1,
        "n_missed_above": 0,
    }
    assert all(
        type(value) is (int if key.startswith("n_") else float)
        for key, value in metrics.items()
    )


def test_shared_radius_and_finite_metrics() -> None:
    points = [[0.5, 1.5], [2.5, 3.5]]
    lower, upper = dag_ml.apply_aligned_conformal(points, 0.5, 0.5)
    assert (lower, upper) == ([[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]])
    assert dag_ml.apply_aligned_conformal(points, 0.5, INF) == (
        [[-INF, -INF]] * 2,
        [[INF, INF]] * 2,
    )

    # The second row misses above by 1, which adds a penalty of 2 / (1 - 0.5).
    metrics = dag_ml.evaluate_aligned_conformal(
        [[0.5, 1.5], [4.0, 3.5]], lower, upper, 0.5
    )
    assert metrics["observed_coverage"] == 0.5
    assert metrics["mean_width"] == metrics["median_width"] == 1.0
    assert metrics["mean_interval_score"] == 2.0
    assert (metrics["n_missed_below"], metrics["n_missed_above"]) == (0, 1)


def test_overflow_and_empty_predictions() -> None:
    """The bounds are those of IEEE arithmetic, as in NumPy."""
    lower, upper = dag_ml.apply_aligned_conformal([[1e308], [-1e308]], 0.5, 1e308)
    assert (lower, upper) == ([[0.0], [-INF]], [[INF], [0.0]])
    metrics = dag_ml.evaluate_aligned_conformal([[-1.0], [-1.0]], lower, upper, 0.5)
    assert metrics["mean_width"] == metrics["median_width"] == INF
    assert metrics["mean_interval_score"] == INF
    assert (metrics["n_covered"], metrics["n_missed_below"]) == (1, 1)
    assert dag_ml.apply_aligned_conformal([], 0.5, 1.0) == ([], [])


@pytest.mark.parametrize(
    ("function", "arguments", "options", "message"),
    [
        ("conformal_score_quantiles", ([], [0.5]), {}, "non-empty"),
        ("conformal_score_quantiles", ([-INF], [0.5]), {}, "finite"),
        ("conformal_score_quantiles", ([1.0], [0.9, 0.5]), {}, "strictly greater"),
        (
            "calibrate_aligned_conformal",
            ([1.0], [[1.0]], [0.5]),
            {},
            "truth must be a 2-D",
        ),
        (
            "calibrate_aligned_conformal",
            ([[1.0]], array("d", [1.0]), [0.5]),
            {},
            "points must be a 2-D",
        ),
        ("calibrate_aligned_conformal", ([], [], [0.5]), {}, "non-empty"),
        ("calibrate_aligned_conformal", ([[1.0]], [[math.nan]], [0.5]), {}, "finite"),
        (
            "calibrate_aligned_conformal",
            ([[1.0], [2.0]], [[1.0]], [0.5]),
            {},
            "row counts differ",
        ),
        (
            "calibrate_aligned_conformal",
            ([[1.0, 2.0]], [[1.0, 2.0]], [0.5]),
            {},
            "exactly one target",
        ),
        (
            "calibrate_aligned_conformal",
            ([[1.0]], [[1.0]], [0.5]),
            {"multi_target": "max"},
            "multi_target",
        ),
        (
            "calibrate_aligned_conformal",
            ([[1.0]], [[1.0]], [0.5]),
            {"group_keys": []},
            "0 group keys for 1 rows",
        ),
        (
            "calibrate_aligned_conformal",
            ([[1.0]], [[1.0]], [0.5]),
            {"unit_keys": []},
            "0 unit keys for 1 rows",
        ),
        ("apply_aligned_conformal", ([[1.0]], 1.0, 1.0), {}, "coverage"),
        ("apply_aligned_conformal", ([[1.0]], 0.5, -1.0), {}, "non-negative"),
        ("apply_aligned_conformal", ([[1.0]], 0.5, -INF), {}, "non-negative"),
        ("apply_aligned_conformal", ([[1.0]], 0.5, math.nan), {}, "non-negative"),
        (
            "apply_aligned_conformal",
            ([[1.0]], 0.5, 1.0),
            {"group_keys": ["a"]},
            "together",
        ),
        (
            "apply_aligned_conformal",
            ([[1.0]], 0.5, 1.0),
            {"group_radii": {"a": 1.0}},
            "together",
        ),
        (
            "apply_aligned_conformal",
            ([[1.0], [2.0]], 0.5, 1.0),
            {"group_keys": ["a", "c"], "group_radii": {"a": 1.0, "b": INF}},
            '"c" at row 1',
        ),
        (
            "apply_aligned_conformal",
            ([[1.0], [2.0]], 0.5, 1.0),
            {"group_keys": ["a", "b"], "group_radii": {"a": -1.0, "b": INF}},
            '"a" must be finite and non-negative',
        ),
        (
            "evaluate_aligned_conformal",
            ([[1.0]], [[0.0]], [[2.0], [3.0]], 0.5),
            {},
            "lower and upper matrix row counts differ",
        ),
        (
            "evaluate_aligned_conformal",
            ([[1.0]], [[0.0]], [[2.0, 3.0]], 0.5),
            {},
            "lower and upper matrix target widths differ",
        ),
        (
            "evaluate_aligned_conformal",
            ([[1.0], [1.0]], [[0.0]], [[2.0]], 0.5),
            {},
            "row counts differ",
        ),
        ("evaluate_aligned_conformal", ([[1.0]], [[INF]], [[-INF]], 0.5), {}, "finite"),
        ("evaluate_aligned_conformal", ([[1.0]], [[2.0]], [[0.0]], 0.5), {}, "ordered"),
    ],
)
def test_contract_violations_are_refused(function, arguments, options, message) -> None:
    with pytest.raises(dag_ml.DagMlValidationError, match=message):
        getattr(dag_ml, function)(*arguments, **options)
