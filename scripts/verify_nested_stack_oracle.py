"""Compare emitted native and WASM stack evidence with independent scikit-learn fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

ATOL = 1e-10


def verify(report: dict) -> dict[str, float]:
    calibration = report["calibration"]
    ids = calibration["features"]["sample_ids"]
    by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    x = np.asarray(report["x_train"])
    y = np.asarray(calibration["targets"]["values"]).ravel()
    query = np.asarray(report["q_raw"]).reshape(-1, x.shape[1])
    oof = np.empty((len(x), 2))
    predictions = np.empty((len(query), 2))
    score_error = 0.0

    def detrend(rows):
        axis = np.arange(rows.shape[1], dtype=float)
        axis -= axis.mean()
        return rows - rows.mean(axis=1, keepdims=True) - (
            (rows @ axis)[:, None] @ axis[None, :] / (axis @ axis)
        )

    def choose(witness, folds, make, candidates, view):
        nonlocal score_error
        scores = {}
        for candidate, parameter in candidates.items():
            squared_error = []
            for fold in folds:
                fit = [by_id[sample] for sample in fold["train_sample_ids"]]
                evaluation = [by_id[sample] for sample in fold["validation_sample_ids"]]
                prediction = make(parameter).fit(view[fit], y[fit]).predict(view[evaluation]).ravel()
                squared_error.extend(np.square(y[evaluation] - prediction))
            scores[candidate] = float(np.sqrt(np.mean(squared_error)))
        order = sorted(scores, key=lambda identifier: (scores[identifier], identifier))
        assert witness["selected_candidate_id"] == order[0], (scores, witness)
        assert [row["candidate_id"] for row in witness["ranked_candidates"]] == order
        for row in witness["ranked_candidates"]:
            error = abs(row["score"] - scores[row["candidate_id"]])
            assert error <= ATOL, (error, row)
            score_error = max(score_error, error)
        return candidates[order[0]]

    second = "detrend" if report.get("model") == "linear_ridge_stack" else "pls"
    for col, method in enumerate(("ridge", second)):
        view = detrend(x) if method == "detrend" else x
        query_view = detrend(query) if method == "detrend" else query
        if method != "pls":
            def make(parameter):
                return Ridge(alpha=parameter, solver="svd")
            candidates = {f"ridge:{i}": alpha for i, alpha in enumerate((0.03, 0.3, 3.0))}
        else:
            def make(parameter):
                return PLSRegression(n_components=parameter, scale=False)
            candidates = {f"n_components:{k:03}": k for k in (1, 2, 3)}
        outer = {fold["fold_id"]: fold for fold in report["folds"]["folds"]}
        for scope in report[f"{method}_scopes"]:
            fold = outer[scope["outer_fold_id"]]
            inner = scope["inner_fold_set"]["inner_fold_set"]
            assert set(inner["sample_ids"]) == set(fold["train_sample_ids"])
            parameter = choose(scope["decision"], inner["folds"], make, candidates, view)
            fit = [by_id[sample] for sample in fold["train_sample_ids"]]
            eval_ids = [by_id[sample] for sample in fold["validation_sample_ids"]]
            oof[eval_ids, col] = make(parameter).fit(view[fit], y[fit]).predict(view[eval_ids]).ravel()
        parameter = choose(report[f"{method}_final"], list(outer.values()), make, candidates, view)
        predictions[:, col] = make(parameter).fit(view, y).predict(query_view).ravel()
    np.testing.assert_allclose(calibration["features"]["values"], oof, atol=ATOL, rtol=0)
    meta_alpha = 0.01
    if "meta_selection" in report:
        meta_grid = {f"meta:{i}": alpha for i, alpha in enumerate((0.001, 0.01, 0.1))}
        meta_alpha = choose(
            report["meta_selection"], report["folds"]["folds"],
            lambda alpha: Ridge(alpha=alpha, solver="svd"), meta_grid, oof,
        )
    expected = Ridge(alpha=meta_alpha, solver="svd").fit(oof, y).predict(predictions)
    np.testing.assert_allclose(report["q_prediction"], expected, atol=ATOL, rtol=0)
    output = {
        "selection_score": score_error,
        "oof": float(np.max(np.abs(calibration["features"]["values"] - oof))),
        "heldout": float(np.max(np.abs(report["q_prediction"] - expected))),
    }
    if "compressed_q_prediction" in report:
        np.testing.assert_allclose(report["compressed_q_prediction"], expected, atol=ATOL, rtol=0)
        output["compressed_heldout"] = float(np.max(np.abs(report["compressed_q_prediction"] - expected)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.logs:
        matches = [line.split(" ", 1) for line in path.read_text().splitlines()
                   if line.startswith(("STACK_PORTABLE_NATIVE ", "STACK_PORTABLE_WASM "))]
        for route, payload in matches:
            print(route, sklearn_version, verify(json.loads(payload)))
        if not matches:
            raise ValueError(f"{path} lacks emitted stack evidence")


if __name__ == "__main__":
    main()
