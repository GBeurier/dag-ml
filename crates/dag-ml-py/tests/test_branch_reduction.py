"""Reduce typed prediction blocks through the public Python facade."""

import dag_ml
import pytest


def _block(producer, ids, values):
    return {
        "producer_node": producer,
        "partition": "validation",
        "fold_id": "fold:0",
        "sample_ids": ids,
        "values": values,
        "target_names": ["a", "b"],
    }


def test_branch_reduction_aligns_by_id_and_weights_only_covering_branches():
    first = _block("model:left", ["s:b", "s:a"], [[3.0, 21.0], [8.0, 22.0]])
    second = _block("model:right", ["s:a", "s:c", "s:b"], [[12.0, 26.0], [4.0, 32.0], [7.0, 17.0]])
    assert dag_ml.reduce_predictions_across_branches((first, second), "merge:fusion", weights=[1.0, 3.0]) == {
        "prediction_id": None,
        "producer_node": "merge:fusion",
        "partition": "validation",
        "fold_id": "fold:0",
        "sample_ids": ["s:b", "s:a", "s:c"],
        "values": [[6.0, 18.0], [11.0, 25.0], [4.0, 32.0]],
        "target_names": ["a", "b"],
    }
    plain = dag_ml.reduce_predictions_across_branches([second, first], "merge:fusion")
    assert plain["sample_ids"] == ["s:a", "s:c", "s:b"]
    assert plain["values"] == [[10.0, 24.0], [4.0, 32.0], [5.0, 19.0]]


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"fold_id": "fold:1"}, "differ in fold"),
        ({"fold_id": None}, "differ in fold"),
        ({"partition": "test"}, "differ in partition"),
        ({"target_names": ["b", "a"]}, "differ in target names"),
        ({"values": [[1.0], [2.0]]}, "target names for width"),
        ({"sample_ids": ["s:a", "s:a"]}, "duplicate prediction"),
    ],
)
def test_branch_reduction_refuses_incompatible_blocks(replacement, message):
    first = _block("model:left", ["s:a", "s:b"], [[1.0, 2.0], [3.0, 4.0]])
    second = _block("model:right", ["s:b", "s:a"], [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(dag_ml.DagMlValidationError, match=message):
        dag_ml.reduce_predictions_across_branches([first, {**second, **replacement}], "merge:fusion")


def test_branch_reduction_refuses_unordered_input_axes():
    block = _block("model:left", {"s:a", "s:b"}, [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(TypeError, match="JSON serializable"):
        dag_ml.reduce_predictions_across_branches([block], "merge:fusion")
