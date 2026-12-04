"""Compare DAG-ML and Methods' Python campaign orchestration on explicit AOM stages."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from adapters.methods_staged_selection import MethodsStagedSelection
from dag_ml import execute_staged_selection_json
from n4m.model_selection.aom_campaign import (
    aom_chain_screen_refit_campaign,
    aom_staged_chain_campaign,
)
from n4m.model_selection.aom_search import AOMFixedCandidateRegressor

CHAIN_OPERATORS = {
    "identity": [["identity", []]],
    "difference": [["finite_difference", [1]]],
    "detrend": [["detrend_poly", [1]]],
}
GRIDS = {"ridge": [0.125, 1.0], "pls": [1]}
QUOTAS = {"top_k": 3, "refit_top_k": 2, "refit_per_head_top_k": 1}


def plan(
    stage_chains: dict[str, list[str]], sample_ids: list[str], folds: np.ndarray
) -> dict:
    bank = [
        {
            "id": f"{chain}.{head}.{parameter}",
            "group": head,
            "params": {"chain": operators, "parameter": parameter},
        }
        for chain, operators in CHAIN_OPERATORS.items()
        for head, values in GRIDS.items()
        for parameter in values
    ]
    screens = [
        {
            "id": label,
            "candidates": [
                row["id"]
                for name in chains
                for row in bank
                if row["params"]["chain"] == CHAIN_OPERATORS[name]
            ],
            "batch_size": 5,
            "top_k": QUOTAS["top_k"],
            "per_group_top_k": QUOTAS["top_k"],
            "policy": {},
        }
        for label, chains in stage_chains.items()
    ]
    return {
        "schema_version": 1,
        "fold_set": {
            "id": "staged-aom-sdk-folds",
            "sample_ids": sample_ids,
            "folds": [
                {
                    "fold_id": f"fold:{fold}",
                    "train_sample_ids": [
                        sid
                        for sid, value in zip(sample_ids, folds, strict=True)
                        if value != fold
                    ],
                    "validation_sample_ids": [
                        sid
                        for sid, value in zip(sample_ids, folds, strict=True)
                        if value == fold
                    ],
                }
                for fold in range(3)
            ],
        },
        "bank": bank,
        "screens": screens,
        "refit_top_k": QUOTAS["refit_top_k"],
        "refit_per_group_top_k": QUOTAS["refit_per_head_top_k"],
        "exact_batch_size": 3,
    }


def public_request(request: dict, stage_chains: dict, staged: bool) -> dict:
    operator_ids = {"identity": 0, "finite_difference": 15, "detrend_poly": 7}
    alias = "aom_staged_chain_campaign" if staged else "aom_chain_screen_refit"
    return {
        "schema_version": 1,
        "method_id": "aom_pop." + alias,
        "fold_set": request["fold_set"],
        "chains": {
            name: [[operator_ids[operator], params] for operator, params in operators]
            for name, operators in CHAIN_OPERATORS.items()
        },
        "stages": [
            {
                "id": screen["id"],
                "chain_ids": stage_chains[screen["id"]],
                "ridge_lambdas": GRIDS["ridge"],
                "pls_components": GRIDS["pls"],
                "batch_size": screen["batch_size"],
                "top_k": screen["top_k"],
                "per_head_top_k": screen["per_group_top_k"],
                **screen["policy"],
            }
            for screen in request["screens"]
        ],
        "fit": {"center_x": True, "scale_x": False, "center_y": True, "scale_y": False},
        "refit_top_k": request["refit_top_k"],
        "refit_per_head_top_k": request["refit_per_group_top_k"],
        "exact_batch_size": request["exact_batch_size"],
    }


def identity(row: dict) -> tuple:
    chain = tuple((name, tuple(params)) for name, params in row["chain"])
    return chain, row["head"], float(row["param"])


def qualify(
    seed: int,
    shape: tuple[int, int],
    staged: bool,
    score_mode: str,
    fixtures: list,
    *,
    sdk_storage: bool = False,
    named_recipe: bool = False,
    references: list | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape)
    y = 0.8 * x[:, 2] - 0.6 * x[:, 3] + 0.2 * rng.normal(size=len(x))
    holdout = rng.normal(size=(7, shape[1]))
    if sdk_storage:
        x = x.astype(np.float32).astype(np.float64)
        y = y.astype(np.float32).astype(np.float64)
        holdout = holdout.astype(np.float32).astype(np.float64)
    ids = [f"sample:calibration-{index}" for index in range(len(x))]
    folds = np.arange(len(x), dtype=np.int32) % 3
    stage_chains = (
        {"first": ["identity", "difference"], "second": ["identity", "detrend"]}
        if staged
        else {"only": ["identity", "difference", "detrend"]}
    )
    request = plan(stage_chains, ids, folds)
    for screen in request["screens"]:
        screen["policy"]["pls_score_mode"] = score_mode
    shuffled = rng.permutation(len(ids))
    controller = MethodsStagedSelection(
        [ids[index] for index in shuffled], x[shuffled], y[shuffled]
    )
    recipe = public_request(request, stage_chains, staged) if named_recipe else request
    outcome = json.loads(
        execute_staged_selection_json(json.dumps(recipe), controller.invoke)
    )
    expected_params = dict(
        cv=3,
        pls_score_mode=score_mode,
        fold_ids=folds,
        ridge_lambdas=GRIDS["ridge"],
        pls_components=GRIDS["pls"],
        center_x=True,
        scale_x=False,
        center_y=True,
        scale_y=False,
        **QUOTAS,
    )
    if staged:
        expected = aom_staged_chain_campaign(
            x,
            y,
            stages=[
                {
                    "name": label,
                    "profile": "lab",
                    "families": {name: CHAIN_OPERATORS[name] for name in names},
                    "templates": [[name] for name in names],
                }
                for label, names in stage_chains.items()
            ],
            return_stage_screens=references is not None,
            **expected_params,
        )
    else:
        expected = aom_chain_screen_refit_campaign(
            x,
            y,
            chains=list(CHAIN_OPERATORS.values()),
            **expected_params,
        )
    candidates = {row["id"]: row for row in request["bank"]}
    scores = {
        identity(
            {
                "chain": params["chain"],
                "head": row["group"],
                "param": params["parameter"],
            }
        ): score["loss"]
        for score in outcome["exact_scores"]
        for row in [candidates[score["candidate_id"]]]
        for params in [row["params"]]
    }
    reference_scores = {
        identity(row): row["refit_cv_rmse"] for row in expected["refit"]["rows"]
    }
    assert scores.keys() == reference_scores.keys(), (scores, reference_scores)
    np.testing.assert_allclose(
        list(scores.values()),
        [reference_scores[row] for row in scores],
        atol=2e-10,
        rtol=0,
    )
    winner = candidates[outcome["winner"]["candidate_id"]]
    expected_winner = expected["refit"]["best_cv"]
    assert identity(
        {
            "chain": winner["params"]["chain"],
            "head": winner["group"],
            "param": winner["params"]["parameter"],
        }
    ) == identity(expected_winner)
    expected_model = AOMFixedCandidateRegressor(
        chain=expected_winner["chain"],
        head=expected_winner["head"],
        param=expected_winner["param"],
        fit_mode="final_only",
        center_x=True,
        scale_x=False,
        center_y=True,
        scale_y=False,
    ).fit(x, y)
    prediction = controller.models[outcome["model"]["handle"]].predict(holdout)
    expected_prediction = expected_model.predict(holdout)
    np.testing.assert_array_equal(prediction, expected_prediction)
    fixture = {
        "request": recipe,
        "calibration_ids": [ids[index] for index in shuffled],
        "x": x[shuffled].tolist(),
        "y": y[shuffled].tolist(),
        "holdout": holdout.tolist(),
        "outcome": outcome,
        "predictions": prediction.reshape(-1).tolist(),
    }
    fixtures.append(fixture)
    if references is not None:
        id_by_identity = {
            identity(
                {
                    "chain": params["chain"],
                    "head": row["group"],
                    "param": params["parameter"],
                }
            ): row["id"]
            for row in candidates.values()
            for params in [row["params"]]
        }

        def candidate_scores(source, field):
            return [
                {"candidate_id": id_by_identity[identity(row)], "loss": row[field]}
                for row in source
            ]

        original_screens = expected["stage_screens"] if staged else [expected["screen"]]
        original_result = {
            "schema_version": 1,
            "fold_set_fingerprint": outcome["fold_set_fingerprint"],
            "screens": [
                {
                    "stage_id": stage_id,
                    "global": candidate_scores(stage["top_candidates"], "cv_rmse"),
                    "groups": {
                        head: candidate_scores(rows, "cv_rmse")
                        for head, rows in stage["top_candidates_by_head"].items()
                    },
                }
                for stage_id, stage in zip(stage_chains, original_screens, strict=True)
            ],
            "exact_scores": candidate_scores(
                expected["refit"]["rows"], "refit_cv_rmse"
            ),
            "winner": candidate_scores([expected_winner], "refit_cv_rmse")[0],
        }
        references.append(
            {
                **fixture,
                "outcome": original_result,
                "predictions": expected_prediction.reshape(-1).tolist(),
            }
        )
    return {
        "staged": staged,
        "method_id": recipe.get("method_id"),
        "screening": score_mode,
        "shape": shape,
        "seed": seed,
        "scope": outcome["fold_set_fingerprint"],
        "winner": winner["id"],
        "retained": [row["candidate_id"] for row in outcome["exact_scores"]],
        "max_exact_score_delta": max(
            abs(scores[row] - reference_scores[row]) for row in scores
        ),
        "heldout_rows": len(holdout),
        "max_prediction_delta": 0.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wasm-fixtures", type=Path)
    parser.add_argument("--sdk-storage", action="store_true")
    parser.add_argument("--public-recipe", action="store_true")
    parser.add_argument("--reference-fixtures", type=Path)
    options = parser.parse_args()
    fixtures: list[dict] = []
    references = [] if options.reference_fixtures else None
    reports = [
        qualify(
            seed,
            shape,
            staged,
            score_mode,
            fixtures,
            sdk_storage=options.sdk_storage,
            named_recipe=options.public_recipe,
            references=references,
        )
        for (seed, shape, score_mode), staged in product(
            [
                (511, (39, 12), "cv"),
                (511, (39, 12), "gcv_proxy"),
                (709, (24, 35), "cv"),
            ],
            (False, True),
        )
    ]
    if options.wasm_fixtures:
        options.wasm_fixtures.write_text(json.dumps(fixtures), encoding="utf-8")
    if options.reference_fixtures:
        options.reference_fixtures.write_text(json.dumps(references), encoding="utf-8")
    print(json.dumps(reports, indent=2))
