"""Methods controller for DAG-ML's staged selection task protocol."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from n4m.model_selection.aom_search import (
    AOMFixedCandidateRegressor,
    aom_candidate_table,
    aom_chain_sweep_run,
)


class MethodsStagedSelection:
    """Adapt explicit chains and head parameters to the Methods batch kernel."""

    def __init__(
        self,
        sample_ids: list[str],
        x: np.ndarray,
        y: np.ndarray,
        *,
        scale_x: bool = False,
    ) -> None:
        self.rows = {sid: index for index, sid in enumerate(sample_ids)}
        if (
            len(self.rows) != len(sample_ids)
            or len(self.rows) != len(x)
            or len(x) != len(y)
        ):
            raise ValueError("Calibration identities must uniquely cover X and y")
        self.x, self.y = x, y
        self.scale_x = scale_x
        self.models: dict[int, AOMFixedCandidateRegressor] = {}

    def fit_settings(self, params: dict) -> dict:
        return params.get(
            "fit",
            {
                "center_x": True,
                "scale_x": self.scale_x,
                "center_y": True,
                "scale_y": False,
            },
        )

    def invoke(self, payload: str) -> str:
        task = json.loads(payload)
        operation = task["operation"]
        scope = task["fold_set_fingerprint"]
        if operation == "plan":
            folds = task["fold_set"]
            sample_ids = folds["sample_ids"]
            if set(sample_ids) != self.rows.keys():
                raise ValueError(
                    "The controller's calibration data differs from the FoldSet"
                )
            locations = [self.rows[sid] for sid in sample_ids]
            self.fit = self.x[locations], self.y[locations]
            fold_by_id = {
                sid: index
                for index, fold in enumerate(folds["folds"])
                for sid in fold["validation_sample_ids"]
            }
            self.fold_ids = np.asarray(
                [fold_by_id[sid] for sid in sample_ids], dtype=np.int32
            )
            self.cv, self.scope = len(folds["folds"]), scope
            return json.dumps({"operation": "ready", "fold_set_fingerprint": scope})
        if scope != self.scope:
            raise ValueError("Task differs from the attested calibration scope")
        if operation == "refit":
            candidate = task["candidate"]
            params = candidate["params"]
            model = AOMFixedCandidateRegressor(
                chain=params["chain"],
                head=candidate["group"],
                param=params["parameter"],
                fit_mode="final_only",
                **self.fit_settings(params),
            ).fit(*self.fit)
            handle = len(self.models) + 1
            self.models[handle] = model
            return json.dumps(
                {
                    "operation": "fitted",
                    "fold_set_fingerprint": scope,
                    "candidate_id": candidate["id"],
                    "model": {
                        "handle": handle,
                        "kind": "model",
                        "owner_controller": "controller:methods.aom",
                    },
                }
            )
        if operation == "screen":
            policy = task["policy"]
            if policy.keys() - {"pls_score_mode", "moment_policy"}:
                raise ValueError("Unsupported Methods screening policy")
        elif operation == "exact_score":
            policy = {}
        else:
            raise ValueError(f"Unknown staged selection operation {operation!r}")
        scores = self.score(task["candidates"], policy)
        return json.dumps(
            {"operation": "scores", "fold_set_fingerprint": scope, "scores": scores},
            allow_nan=False,
        )

    def score(self, candidates: list[dict], policy: dict) -> list[dict]:
        """Pass homogeneous grids to the owner without padding the requested candidate set."""
        chains_by_head = defaultdict(lambda: defaultdict(dict))
        for candidate in candidates:
            params = candidate["params"]
            settings = json.dumps(self.fit_settings(params), sort_keys=True)
            chains_by_head[candidate["group"], settings][json.dumps(params["chain"])][
                params["parameter"]
            ] = candidate["id"]
        scores = []
        for (head, settings), chains in chains_by_head.items():
            grids = defaultdict(list)
            for chain, by_parameter in chains.items():
                grids[tuple(sorted(by_parameter))].append(chain)
            for parameters, batch in grids.items():
                result = aom_chain_sweep_run(
                    *self.fit,
                    [json.loads(chain) for chain in batch],
                    cv=self.cv,
                    fold_ids=self.fold_ids,
                    heads=(head,),
                    ridge_lambdas=parameters if head == "ridge" else (),
                    pls_components=parameters if head == "pls" else (),
                    score_only=True,
                    **{**json.loads(settings), **policy},
                )
                for row in aom_candidate_table(result):
                    key = batch[row["chain_id"]]
                    scores.append(
                        {
                            "candidate_id": chains[key][row["param"]],
                            "loss": row["cv_rmse"],
                        }
                    )
        return scores
