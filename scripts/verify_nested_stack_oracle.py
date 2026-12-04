"""Compare emitted native and WASM stack evidence with independent scikit-learn fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

ATOL = 1e-10


def verify(report: dict, reference: dict | None = None) -> dict[str, float]:
    calibration = report["calibration"]
    ids = calibration["features"]["sample_ids"]
    by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    x = np.asarray(report["x_train"])
    y = np.asarray(calibration["targets"]["values"]).ravel()
    query = np.asarray(report["q_raw"]).reshape(-1, x.shape[1])
    oof = np.empty((len(x), 2))
    predictions = np.empty((len(query), 2))
    score_error = 0.0
    selection_reference = []

    def detrend(rows):
        axis = np.arange(rows.shape[1], dtype=float)
        axis -= axis.mean()
        return rows - rows.mean(axis=1, keepdims=True) - (
            (rows @ axis)[:, None] @ axis[None, :] / (axis @ axis)
        )

    def ridge_grid(declared, fit_rows):
        grid = {candidate["candidate_id"]: candidate["params"]["alpha"] for candidate in declared}
        if report.get("grid_policy") == "raw_centered_trace":
            centered = fit_rows - fit_rows.mean(axis=0)
            scale = max(float(np.sum(centered**2)) / len(fit_rows), 1e-12)
            np.testing.assert_allclose(list(grid.values()), scale * np.logspace(-6, 6, 50),
                                       atol=0, rtol=1e-13)
        return grid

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
        selection_reference.append({
            "folds": folds, "candidates": candidates, "scores": scores, "winner": order[0],
        })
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
            overrides = report.get(f"{method}_scope_candidates", {}).get(scope["outer_fold_id"])
            training = [by_id[sample] for sample in fold["train_sample_ids"]]
            grid = candidates if overrides is None else ridge_grid(overrides, x[training])
            parameter = choose(scope["decision"], inner["folds"], make, grid, view)
            fit = [by_id[sample] for sample in fold["train_sample_ids"]]
            eval_ids = [by_id[sample] for sample in fold["validation_sample_ids"]]
            oof[eval_ids, col] = make(parameter).fit(view[fit], y[fit]).predict(view[eval_ids]).ravel()
        full = report.get(f"{method}_full_candidates")
        grid = candidates if full is None else ridge_grid(full, x)
        parameter = choose(report[f"{method}_final"], list(outer.values()), make, grid, view)
        predictions[:, col] = make(parameter).fit(view, y).predict(query_view).ravel()
    np.testing.assert_allclose(calibration["features"]["values"], oof, atol=ATOL, rtol=0)
    meta_alpha = 0.01
    if "meta_selection" in report:
        meta_grid = {f"meta:{i}": alpha for i, alpha in enumerate((0.001, 0.01, 0.1))}
        if "meta_candidates" in report:
            meta_grid = ridge_grid(report["meta_candidates"], oof)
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
    if reference is not None:
        reference.update(
            sample_ids=ids, oof=oof.tolist(), heldout=expected.tolist(),
            selection=selection_reference, meta_alpha=meta_alpha,
        )
    return output


def assert_same_default_meta_grid_point(reference_alpha, reference_oof, candidate_id):
    """Check one grid ordinal on each route's own fitted OOF matrix."""
    oof = np.asarray(reference_oof)
    centered = oof - oof.mean(axis=0)
    scale = max(float(np.sum(centered**2)) / len(oof), 1e-12)
    index = int(candidate_id.removeprefix("alpha:"))
    np.testing.assert_allclose(reference_alpha, scale * np.logspace(-6, 6, 50)[index],
                               rtol=1e-13, atol=0)
    return index


def verify_default_methods_alias(report: dict) -> dict:
    """Replay the public legacy stack on the same fit and held-out rows."""
    from n4m.ensemble import LinearRidgeStackRegressor

    calibration = report["calibration"]
    sample_ids = calibration["features"]["sample_ids"]
    by_id = {sample: index for index, sample in enumerate(sample_ids)}
    partitions = report["folds"]["folds"]
    folds = np.empty(len(sample_ids), dtype=np.int32)
    for index, fold in enumerate(partitions):
        folds[[by_id[sample] for sample in fold["validation_sample_ids"]]] = index
    x = np.asarray(report["x_train"])
    y = np.asarray(calibration["targets"]["values"]).ravel()
    query = np.asarray(report["q_raw"]).reshape(-1, x.shape[1])
    legacy = LinearRidgeStackRegressor(
        operators=["identity", ("detrend_poly", (1,))], cv=len(partitions),
        fold_ids=folds, inner_cv=3,
    ).fit(x, y)

    def alpha(candidates, selection):
        return next(candidate["params"]["alpha"] for candidate in candidates
                    if candidate["candidate_id"] == selection["selected_candidate_id"])

    for index, branch in enumerate(("ridge", "detrend")):
        np.testing.assert_allclose(legacy.selected_base_alphas_[index],
                                   alpha(report[f"{branch}_full_candidates"], report[f"{branch}_final"]),
                                   rtol=1e-13, atol=0)
        actual = [alpha(report[f"{branch}_scope_candidates"][scope["outer_fold_id"]], scope["decision"])
                  for scope in report[f"{branch}_scopes"]]
        np.testing.assert_allclose(legacy.inner_base_alphas_[index], actual, rtol=1e-13, atol=0)
    meta_grid_index = assert_same_default_meta_grid_point(
        legacy.selected_meta_alpha_, legacy.oof_predictions_, report["meta_selection"]["selected_candidate_id"],
    )
    expected = legacy.predict(query).ravel()
    np.testing.assert_allclose(calibration["features"]["values"], legacy.oof_predictions_, atol=ATOL, rtol=0)
    np.testing.assert_allclose(report["q_prediction"], expected, atol=ATOL, rtol=0)
    return {
        "base_alphas": legacy.selected_base_alphas_, "inner_base_alphas": legacy.inner_base_alphas_,
        "meta_alpha": legacy.selected_meta_alpha_, "meta_grid_index": meta_grid_index,
        "oof": legacy.oof_predictions_.tolist(),
        "heldout": expected.tolist(),
        "max_abs_errors": {
            "oof": float(np.max(np.abs(calibration["features"]["values"] - legacy.oof_predictions_))),
            "heldout": float(np.max(np.abs(report["q_prediction"] - expected))),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--process", action="append", default=[], metavar="HOST=FILE")
    parser.add_argument("--dag-revision")
    parser.add_argument("--route-revision", action="append", default=[], metavar="ROUTE=REVISION")
    parser.add_argument("--methods-revision")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-methods-alias", action="store_true")
    args = parser.parse_args()
    if args.out and not (args.dag_revision and args.methods_revision):
        parser.error("--out requires --dag-revision and --methods-revision")
    route_revisions = dict(item.split("=", 1) for item in args.route_revision)
    records = []

    def compare(route, report, path):
        independent = {}
        errors = verify(report, independent)
        print(route, sklearn_version, report.get("model", "moment_stack"), errors)
        alias = None
        if args.verify_methods_alias and report.get("grid_policy") == "raw_centered_trace":
            alias = verify_default_methods_alias(report)
            print(route, "public LinearRidgeStackRegressor", alias["max_abs_errors"])
        records.append({
            "route": route,
            "dag_revision": route_revisions.get(route, args.dag_revision),
            "methods_revision": args.methods_revision,
            "method": ("aom_pop.linear_ridge_stack" if report.get("model") == "linear_ridge_stack"
                       else "models.ensembles.moment_stack"),
            "input_file": str(path),
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "observed": report,
            "independent": independent,
            "max_abs_errors": errors,
            **({"methods_alias": alias} if alias is not None else {}),
        })

    for path in args.logs:
        matches = [line.split(" ", 1) for line in path.read_text().splitlines()
                   if line.startswith(("STACK_PORTABLE_NATIVE ", "STACK_PORTABLE_WASM "))]
        for route, payload in matches:
            compare({"STACK_PORTABLE_NATIVE": "rust_native", "STACK_PORTABLE_WASM": "node_wasm"}[route],
                    json.loads(payload), path)
        if not matches:
            raise ValueError(f"{path} lacks emitted stack evidence")
    for spec in args.process:
        host, sep, filename = spec.partition("=")
        if sep != "=" or host not in {"python", "r", "octave"}:
            parser.error("--process requires python=FILE, r=FILE or octave=FILE")
        path = Path(filename)
        for item in json.loads(path.read_text()):
            compare(f"{host}_process", item["observed"], path)
    if args.out:
        args.out.write_text(json.dumps({
            "dag_revision": args.dag_revision,
            "methods_revision": args.methods_revision,
            "oracle": {"name": "scikit-learn", "version": sklearn_version, "atol": ATOL},
            "profiles": records,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
