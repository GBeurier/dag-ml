"""Host search with a metric to maximize: scikit-learn scores, winner and resume."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

import dag_ml
import pytest
from test_terminal_predict_facade import (
    _RealTerminalCallback,
    _terminal_dsl,
    _terminal_envelope,
    _terminal_manifest,
)

numpy = pytest.importorskip("numpy")
metrics = pytest.importorskip("sklearn.metrics")

SAMPLES = [f"sample:{index}" for index in range(12)]
# Three folds of unequal size, and three unbalanced classes.
FOLDS = [[0, 4, 7], [1, 2, 5, 8, 10], [3, 6, 9, 11]]
TRUTH = [0, 0, 1, 0, 2, 1, 2, 0, 0, 1, 0, 0]
# The second candidate is the best one, and the last one is the worst.
PREDICTED = [
    [0, 0, 1, 1, 2, 0, 2, 0, 0, 1, 0, 1],
    [0, 0, 1, 0, 2, 1, 1, 0, 0, 1, 0, 0],
    [2, 1, 0, 1, 0, 1, 0, 2, 0, 2, 1, 0],
]
SCORES = {
    "r2": metrics.r2_score,
    "accuracy": metrics.accuracy_score,
    "balanced_accuracy": metrics.balanced_accuracy_score,
    "f1": lambda truth, predicted: metrics.f1_score(
        truth, predicted, average="weighted", zero_division=0
    ),
}


def _campaign(folds: list[list[int]] = FOLDS) -> tuple[dict[str, Any], dict[str, Any]]:
    dsl = _terminal_dsl()
    fold_set = dsl["split_invocation"]["fold_set"]
    fold_set["sample_ids"] = SAMPLES
    fold_set["folds"] = [
        {
            "fold_id": f"fold:{number}",
            "train_sample_ids": [
                name for index, name in enumerate(SAMPLES) if index not in rows
            ],
            "validation_sample_ids": [SAMPLES[index] for index in rows],
            "metadata": {},
        }
        for number, rows in enumerate(folds)
    ]
    envelope = _terminal_envelope().to_dict()
    envelope["schema_version"] = 1
    del envelope["predict_cohort"]
    envelope["coordinator_relations"]["records"] = [
        {
            "observation_id": f"obs:{name}",
            "sample_id": name,
            "target_id": f"target:{name}",
            "group_id": None,
            "origin_sample_id": None,
            "source_id": "nir",
            "is_augmented": False,
        }
        for name in SAMPLES
    ]
    relations = json.dumps(
        envelope["coordinator_relations"], sort_keys=True, separators=(",", ":")
    )
    envelope["relation_fingerprint"] = sha256(relations.encode()).hexdigest()
    dsl["data_bindings"][0]["relation_fingerprint"] = envelope["relation_fingerprint"]
    return dsl, envelope


class _Model(_RealTerminalCallback):
    """Return the stored predictions of the candidate."""

    def __init__(self, truth: list[float] = TRUTH) -> None:
        super().__init__()
        self.truth = truth
        self.candidates: list[int] = []

    def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
        candidate = task["node_plan"]["params"]["candidate"]
        self.candidates.append(candidate)
        result = super().__call__(task)
        [prediction] = result["predictions"]
        rows = [SAMPLES.index(name) for name in prediction["sample_ids"]]
        prediction["values"] = [[float(PREDICTED[candidate][row])] for row in rows]
        result["regression_targets"][0]["values"] = [
            [float(self.truth[row])] for row in rows
        ]
        return result


def _search(
    metric: str, model: _Model, *, direction: str = "maximize", **options: Any
) -> dict[str, Any]:
    dsl, envelope = _campaign(options.pop("folds", FOLDS))
    request = {
        "target_node": "model:terminal",
        "trial_budget": len(PREDICTED),
        "metric": metric,
        "direction": direction,
        "optimizer_descriptor": {"space": {"candidate": [0, 1, 2]}, "seed": 7},
    }
    if "reduction" in options:
        request["fold_score_reduction"] = options.pop("reduction")

    def propose(message: dict[str, Any]) -> dict[str, Any] | None:
        if message["operation"] == "ask":
            return {"candidate": message["trial_index"]}
        return None

    return dag_ml.run_host_hpo_search_in_process(
        dsl, envelope, _terminal_manifest(), request, model, propose, **options
    )


@pytest.mark.parametrize("metric", SCORES)
def test_trial_scores_equal_scikit_learn_and_the_largest_one_wins(metric: str) -> None:
    truth, predicted = numpy.array(TRUTH), numpy.array(PREDICTED)
    # One score of the pooled validation rows.
    expected = [SCORES[metric](truth, row) for row in predicted]
    assert numpy.argmax(expected) == 1 and numpy.argmin(expected) == 2
    pooled = _search(metric, _Model())
    assert [trial["score"] for trial in pooled["trials"]] == pytest.approx(
        expected, rel=1e-12
    )
    assert pooled["selected_trial_index"] == 1
    # The mean of the fold scores, where each fold has the same weight.
    expected = [
        numpy.mean([SCORES[metric](truth[rows], row[rows]) for rows in FOLDS])
        for row in predicted
    ]
    reduced = _search(metric, _Model(), reduction="mean")
    assert [trial["score"] for trial in reduced["trials"]] == pytest.approx(
        expected, rel=1e-12
    )
    assert reduced["selected_trial_index"] == numpy.argmax(expected)


@pytest.mark.parametrize("metric", SCORES)
@pytest.mark.parametrize("completed", [1, 2])
def test_a_resumed_search_equals_the_continuous_one(
    metric: str, completed: int
) -> None:
    def progress(message: dict[str, Any]) -> bool:
        return len(message["checkpoint"]["trials"]) < completed

    model = _Model()
    stopped = _search(metric, model, progress_callback=progress)
    assert stopped["status"] == "cancelled"
    assert sorted(set(model.candidates)) == list(range(completed))
    checkpoint = json.loads(json.dumps(stopped["checkpoint"]))
    model = _Model()
    resumed = _search(metric, model, resume_checkpoint=checkpoint)
    assert sorted(set(model.candidates)) == list(range(completed, 3))
    assert resumed == _search(metric, _Model(), progress_callback=lambda _: None)
    assert resumed["selected_trial_index"] == 1


def test_a_direction_that_contradicts_the_metric_is_refused_before_a_fit() -> None:
    for metric, direction in [(name, "minimize") for name in SCORES] + [
        ("rmse", "maximize"),
        ("mse", "maximize"),
        ("mae", "maximize"),
    ]:
        model = _Model()
        with pytest.raises(dag_ml.DagMlError, match="direction"):
            _search(metric, model, direction=direction)
        assert model.candidates == []


def test_leave_one_out_never_compares_the_r2_of_single_rows() -> None:
    truth, predicted = numpy.array(TRUTH), numpy.array(PREDICTED)
    folds = [[row] for row in range(len(SAMPLES))]
    model = _Model()
    with pytest.raises(dag_ml.DagMlError, match="undefined in the fold `fold:0` .*name another"):
        _search("r2", model, folds=folds, reduction="mean")
    # Each trial fails alone, and the search has no trial to choose.
    assert set(model.candidates) == {0, 1, 2}
    # The other scores of one row are defined, and so is the R2 of all rows together.
    expected = [numpy.abs(truth - row).mean() for row in predicted]
    reduced = _search(
        "rmse", _Model(), folds=folds, reduction="mean", direction="minimize"
    )
    assert [trial["score"] for trial in reduced["trials"]] == pytest.approx(expected)
    assert reduced["selected_trial_index"] == 1
    pooled = _search("r2", _Model(), folds=folds)
    assert [trial["score"] for trial in pooled["trials"]] == pytest.approx(
        [metrics.r2_score(truth, row) for row in predicted], rel=1e-12
    )
    assert pooled["selected_trial_index"] == 1


def test_leave_one_specimen_out_never_compares_the_r2_of_a_constant_truth() -> None:
    # Four specimens with three spectra each: every fold holds one true value.
    folds = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    truth = numpy.repeat([0.1, 1.1, 0.3, 0.7], 3)
    predicted = numpy.array(PREDICTED)
    model = _Model(truth)
    with pytest.raises(
        dag_ml.DagMlError,
        match="in the fold `fold:0` .*all the measured values are equal",
    ):
        _search("r2", model, folds=folds, reduction="mean")
    assert set(model.candidates) == {0, 1, 2}

    def rmse(rows: Any, row: Any) -> float:
        return float(numpy.sqrt(((truth[rows] - row[rows]) ** 2).mean()))

    expected = [numpy.mean([rmse(rows, row) for rows in folds]) for row in predicted]
    reduced = _search(
        "rmse", _Model(truth), folds=folds, reduction="mean", direction="minimize"
    )
    assert [trial["score"] for trial in reduced["trials"]] == pytest.approx(expected)
    assert reduced["selected_trial_index"] == numpy.argmin(expected) == 1
    # The pooled R2 has four true values. The folds report their errors only.
    expected = [metrics.r2_score(truth, row) for row in predicted]
    pooled = _search("r2", _Model(truth), folds=folds)
    assert [trial["score"] for trial in pooled["trials"]] == pytest.approx(
        expected, rel=1e-12
    )
    assert pooled["selected_trial_index"] == numpy.argmax(expected) == 1
    for report in pooled["trials"][0]["scores"]["reports"]:
        assert "rmse" in report["metrics"]
        assert ("r2" in report["metrics"]) == (report["fold_id"] in ("avg", "w_avg"))
