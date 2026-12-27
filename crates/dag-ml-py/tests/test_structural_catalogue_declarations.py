"""Recipes of a structural search, from the declaration to the native catalogue."""

from __future__ import annotations

from typing import Any

import dag_ml
import pytest
from test_terminal_predict_facade import (
    _terminal_dsl,
    _terminal_envelope,
    _terminal_manifest,
)

RIDGE = {"kind": "model", "id": "ridge", "params": {"alpha": 1.0, "solver": "svd"}}
PLS = {"kind": "model", "id": "pls", "params": {"n_components": 2, "scale": False}}
SCALE = {"kind": "transform", "id": "scale", "params": {"with_mean": True}}
SMOOTH = {"kind": "transform", "id": "smooth", "params": {"window_length": 5}}
PATHS = {"model.alpha": "alpha", "model.n_components": "n_components"}


def _stage(name: str, choices: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Each choice is a chain of steps. An empty chain keeps the raw data."""
    return {
        "id": name,
        "branches": [
            {
                "id": f"{name}op{index}",
                "steps": [
                    {**step, "operator": {"class": f"witness.{step['id']}"}}
                    for step in steps
                ],
            }
            for index, steps in enumerate(choices)
        ],
    }


def _dsl(
    preprocessing: list[list[dict[str, Any]]], models: list[dict[str, Any]]
) -> dict[str, Any]:
    dsl = _terminal_dsl()
    dsl["data_bindings"] = []
    dsl["steps"] = [
        {
            "kind": "generator",
            "id": "generator:witness",
            "mode": "cartesian",
            "stages": [
                _stage("stage0", preprocessing),
                _stage("stage1", [[model] for model in models]),
            ],
        }
    ]
    return dsl


def _manifests() -> list[dict[str, Any]]:
    [model] = _terminal_manifest()
    transform = {
        **model,
        "controller_id": "controller:transform.witness",
        "operator_kind": "transform",
        "capabilities": ["deterministic", "thread_safe", "process_safe"],
    }
    return [model, transform]


def _catalogue(
    dsl: dict[str, Any],
    paths: dict[str, str] | None = None,
    selector: str = "__recipe__",
) -> dict[str, Any]:
    return dag_ml.prepare_host_hpo_structural_catalogue(
        dsl,
        _terminal_envelope(),
        _manifests(),
        PATHS if paths is None else paths,
        selector_path=selector,
    )


def _recipes(catalogue: dict[str, Any]) -> list[list[tuple[str, dict[str, Any]]]]:
    """Return the operators and parameters of each recipe, from data to model."""
    recipes = []
    for entry in catalogue["entries"]:
        nodes = {
            node["id"]: node
            for node in entry["graph"]["nodes"]
            if node["kind"] in ("transform", "model")
        }
        previous = {
            edge["target"]["node_id"]: edge["source"]["node_id"]
            for edge in entry["graph"]["edges"]
        }
        chain = []
        node_id = entry["target_node"]
        while node_id in nodes:
            node = nodes[node_id]
            chain.append((node["operator"]["class"].split(".")[1], node["params"]))
            node_id = previous.get(node_id)
        assert len(chain) == len(nodes)
        recipes.append(chain[::-1])
    return recipes


@pytest.mark.parametrize("reverse", [False, True])
def test_recipes_keep_the_declared_order_and_every_parameter(reverse: bool) -> None:
    preprocessing = [[], [SCALE], [SMOOTH, SCALE]]
    models = [RIDGE, PLS]
    if reverse:
        preprocessing.reverse()
        models.reverse()
    catalogue = _catalogue(_dsl(preprocessing, models))
    # The last stage changes first, as in the nested loops below.
    assert _recipes(catalogue) == [
        [(step["id"], step["params"]) for step in [*steps, model]]
        for steps in preprocessing
        for model in models
    ]
    # A recipe searches the parameters of its own model, and no other.
    assert [list(entry["parameter_bindings"]) for entry in catalogue["entries"]] == [
        ["model.alpha" if model is RIDGE else "model.n_components"]
        for _ in preprocessing
        for model in models
    ]
    names = [entry["recipe_id"] for entry in catalogue["entries"]]
    assert len(set(names)) == len(names) == 6


def test_a_chain_keeps_two_operators_of_one_class() -> None:
    narrow = {**SMOOTH, "id": "narrow", "params": {"window_length": 3}}
    for chain in ([SMOOTH, narrow], [narrow, SMOOTH]):
        dsl = _dsl([[], chain], [RIDGE, PLS])
        for step in dsl["steps"][0]["stages"][0]["branches"][1]["steps"]:
            step["operator"] = {"class": "witness.smooth"}
        catalogue = _catalogue(dsl)
        # The two last recipes hold the chain, in its declared order.
        assert [recipe[:-1] for recipe in _recipes(catalogue)] == [
            [],
            [],
            *[[("smooth", step["params"]) for step in chain]] * 2,
        ]


def test_two_steps_of_a_chain_need_two_names() -> None:
    with pytest.raises(dag_ml.DagMlError, match="reuses node id `smooth`"):
        _catalogue(_dsl([[], [SMOOTH, SMOOTH]], [RIDGE, PLS]))


def test_the_seal_changes_with_the_order_and_with_a_parameter() -> None:
    dsl = _dsl([[], [SCALE]], [RIDGE, PLS])
    seal = _catalogue(dsl)["catalogue_fingerprint"]
    assert _catalogue(dsl)["catalogue_fingerprint"] == seal
    other = {**SCALE, "params": {"with_mean": False}}
    for changed in (
        _dsl([[SCALE], []], [RIDGE, PLS]),
        _dsl([[], [SCALE]], [PLS, RIDGE]),
        _dsl([[], [other]], [RIDGE, PLS]),
    ):
        assert _catalogue(changed)["catalogue_fingerprint"] != seal


@pytest.mark.parametrize(
    ("paths", "selector", "message"),
    [
        ({}, "__recipe__", "distinct selector and nonempty parameter paths"),
        (PATHS, " ", "distinct selector and nonempty parameter paths"),
        (PATHS, "model.alpha", "distinct selector and nonempty parameter paths"),
        ({"model.alpha": " "}, "__recipe__", "nonempty parameter paths"),
        (
            {"model.gamma": "gamma"},
            "__recipe__",
            "no step of a structure has the searched parameter `model.gamma`",
        ),
        ({"model.alpha": "alpha", "alpha": "alpha"}, "__recipe__", "bindings collide"),
    ],
)
def test_search_paths_that_name_no_single_parameter_are_refused(
    paths: dict[str, str], selector: str, message: str
) -> None:
    with pytest.raises(dag_ml.DagMlError, match=message):
        _catalogue(_dsl([[], [SCALE]], [RIDGE, PLS]), paths, selector)


def test_a_fixed_pipeline_and_a_search_without_folds_have_no_catalogue() -> None:
    fixed = _dsl([[], [SCALE]], [RIDGE, PLS])
    fixed["steps"] = [{**RIDGE, "operator": {"class": "witness.ridge"}}]
    with pytest.raises(
        dag_ml.DagMlError, match="one native cartesian operator generator"
    ):
        _catalogue(fixed)
    without_folds = _dsl([[], [SCALE]], [RIDGE, PLS])
    without_folds["split_invocation"] = None
    with pytest.raises(dag_ml.DagMlError, match="explicit shared folds"):
        _catalogue(without_folds)
