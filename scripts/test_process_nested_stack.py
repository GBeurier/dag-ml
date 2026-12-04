"""Run tuned stacks through the CLI process bridge using genuine Methods host fits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_nested_stack_oracle import assert_same_default_meta_grid_point, verify

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ROOT / "examples" / "adapters"
sys.path.insert(0, str(ADAPTERS))
from methods_stack_process_controller import fit_query

RIDGE = "models.regularized.ridge"
PLS = "models.pls.pls_regression"
BASE = {"center_x": True, "center_y": True, "scale_x": False}
DETREND = {"method_id": "preprocessing.baselines.detrend", "params": {"polyorder": 1}}
QUERY = [[0.2, 0.1, 0.3, 0.5, 0.9, 1.2], [-0.5, 0.4, 0.8, 1.1, 1.2, 1.6]]


def data_and_folds():
    state = 0x2545F4914F6CDD1D

    def draw():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (state >> 11) / 2**53 - 0.5

    data = {}
    groups = {}
    for i in range(30):
        sample = f"sample:{i:02}"
        left, right = draw(), draw()
        row = [left * (j + 1) + right * (6 - j) + 0.01 * draw() for j in range(6)]
        data[sample] = {"x": row, "y": 2 * left - right + 0.01 * draw()}
        groups[sample] = f"group:{i // 3}"
    partition = []
    for fold in range(5):
        val = [sample for i, sample in enumerate(data) if (i // 3) % 5 == fold]
        partition.append({
            "fold_id": f"fold:{fold}", "validation_sample_ids": val,
            "train_sample_ids": [sample for sample in data if sample not in val],
        })
    return data, {"id": "declared-stack", "sample_ids": list(reversed(data)),
                  "sample_groups": groups, "folds": partition}


def contiguous_inner_scopes(folds):
    scopes = {}
    for outer in folds["folds"]:
        samples = outer["train_sample_ids"]
        by_fold = {sample: index * 3 // len(samples) for index, sample in enumerate(samples)}
        parent = outer["fold_id"]
        scopes[parent] = {
            "folds": {"parent_outer_fold_id": parent, "inner_fold_set": {
                "id": f"{parent}.inner",
                "sample_ids": samples,
                "sample_groups": {sample: folds["sample_groups"][sample] for sample in samples},
                "folds": [
                    {"fold_id": f"{parent}.fit:{fold}",
                     "train_sample_ids": [sample for sample in samples if by_fold[sample] != fold],
                     "validation_sample_ids": [sample for sample in samples if by_fold[sample] == fold]}
                    for fold in range(3)
                ],
            }},
            "candidates": {},
        }
    return scopes


def branch(node, method, parameters, folds, envelope):
    return {
        "id": f"branch:{node}",
        "graph": {
            "id": f"graph:{node}", "interface": {"inputs": [], "outputs": []}, "edges": [],
            "nodes": [{
                "id": node, "kind": "model", "operator": {"type": f"n4m:{method}"},
                "params": {"method_id": method, **BASE, **({"scale_y": False} if method == PLS else {})},
                "ports": {
                    "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric",
                                "cardinality": "one", "description": ""}],
                    "outputs": [{"name": "y_hat", "kind": "prediction", "representation": None,
                                 "cardinality": "one", "description": ""}],
                },
            }],
        },
        "campaign": {
            "id": f"campaign:{node}", "root_seed": 7,
            "data_bindings": {node: [{
                "node_id": node, "input_name": "x", "request_id": "x", "feature_set_id": "x",
                "output_representation": "tabular_numeric", "source_ids": ["nir"],
                "require_relations": False, **{key: envelope[key] for key in
                                              ("schema_fingerprint", "plan_fingerprint", "relation_fingerprint")},
            }]},
        },
        "target_node": node, "candidates": parameters, "sample_groups": folds["sample_groups"],
        "outer": {"n_splits": 5}, "inner": {"n_splits": 3}, "selection_metric": "rmse",
    }


def refit_python(request, outcome, data, query, meta_alpha, affine, response_names=None):
    import copy

    import numpy as np
    from dag_ml.nested_stack import refit_methods_nested_stack

    native_request = copy.deepcopy(request)
    for branch in native_request["branches"]:
        node = branch["graph"]["nodes"][0]
        node["params"].pop("stack_data_sha256")
        method = node["params"].pop("method_id")
        prefix = node["params"].pop("stack_role_prefix", [])
        node["operator"] = {
            "type": "N4mRolePipeline",
            "steps": [{"methodId": step["method_id"], "params": step["params"]}
                      for step in [*prefix, {"method_id": method, "params": {}}]],
        }
    query_ids = tuple(f"query:{index}" for index in range(len(query)))
    feature_ids = [f"column:{index}" for index in range(len(query[0]))]
    feature_axes = {branch["target_node"]: feature_ids for branch in request["branches"]} if affine else None
    compressed = None
    with refit_methods_nested_stack(
        native_request, outcome,
        lambda _node, ids: (ids, [data[sample]["x"] for sample in ids]),
        [(RIDGE, {"alpha": meta_alpha, "scale_x": False})],
        feature_axes=feature_axes,
        response_names=response_names,
    ) as model:
        prediction = model.predict(query_ids, lambda _node, ids: (ids, query))
        if affine:
            coefficients, intercept = model.export_affine()
            compressed = (np.asarray(query) @ coefficients + intercept).ravel().tolist()
        try:
            model.predict(query_ids, lambda _node, ids: (tuple(reversed(ids)), query))
        except ValueError as error:
            assert "sample order" in str(error)
        else:
            raise AssertionError("Stack accepted a mismatched query sample order")
    try:
        model.predict(query_ids, lambda _node, ids: (ids, query))
    except RuntimeError as error:
        assert "closed" in str(error)
    else:
        raise AssertionError("Closed stack accepted a prediction")
    return (prediction.ravel() if response_names is None else prediction).tolist(), compressed


def run(cli: Path, folder: Path, detrend: bool, legacy_linear_alias: bool = False,
        wide: bool = False, python_refit: bool = False, default_grid: bool = False):
    data, folds = data_and_folds()
    query = QUERY
    if wide:
        def extend(row):
            return [*row, *[value**2 for value in row], *[value**3 for value in row]]
        for entry in data.values():
            entry["x"] = extend(entry["x"])
        query = [extend(row) for row in QUERY]
    if legacy_linear_alias:
        folds["sample_ids"] = list(data)
        folds["sample_groups"] = {sample: sample for sample in data}
    envelope = {
        "schema_version": 1,
        "schema_fingerprint": hashlib.sha256(b"schema").hexdigest(),
        "plan_fingerprint": hashlib.sha256(b"plan").hexdigest(),
        "relation_fingerprint": None,
        "coordinator_relations": None,
    }
    ridge_parameters = [
        {"candidate_id": f"ridge:{i}", "params": {"alpha": alpha}}
        for i, alpha in enumerate((0.03, 0.3, 3.0))
    ]
    method = "detrend" if detrend else "pls"
    second = branch(
        f"base:{'ridge_detrend' if detrend else 'zz_pls'}", RIDGE if detrend else PLS,
        ridge_parameters if detrend else [
            {"candidate_id": f"n_components:{k:03}", "params": {"n_components": k}}
            for k in (1, 2, 3)
        ],
        folds, envelope,
    )
    branches = [branch("base:ridge", RIDGE, ridge_parameters, folds, envelope), second]
    raw_data = json.dumps(data).encode("utf-8")
    (folder / "data.json").write_bytes(raw_data)
    for branch_spec in branches:
        params = branch_spec["graph"]["nodes"][0]["params"]
        params["stack_data_sha256"] = hashlib.sha256(raw_data).hexdigest()
    if detrend:
        second["graph"]["nodes"][0]["params"]["stack_role_prefix"] = [DETREND]
    request = {
        "meta_node": "meta:ridge", "target_name": "y", "outer_folds": folds, "branches": branches,
    }
    if default_grid:
        from dag_ml.nested_stack import prepare_linear_ridge_stack_request

        request = prepare_linear_ridge_stack_request(
            request, lambda ids: (ids, [data[sample]["x"] for sample in ids]), dag_cli=cli,
        )
        branches = request["branches"]
        ridge_parameters = branches[0]["candidates"]
    elif legacy_linear_alias:
        request["scope_overrides"] = contiguous_inner_scopes(folds)
    for name, value in (("envelope", envelope), ("request", request)):
        (folder / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    env = {
        **os.environ,
        "DAGML_STACK_DATA": str(folder / "data.json"),
    }
    command = [
        str(cli), "run-process-nested-stack-selection", "--request", str(folder / "request.json"),
        "--controllers", str(ROOT / "examples/controllers/methods_stack_process.json"),
        "--envelope", str(folder / "envelope.json"),
        "--adapter", str(ADAPTERS / "methods_stack_process_controller.py"),
        "--process-timeout-ms", "60000",
    ]
    if default_grid or os.environ.get("DAGML_STACK_PERSIST_HOST") == "1":
        command.append("--persistent")
    outcome = json.loads(subprocess.check_output(command, env=env, text=True, timeout=900))
    calibration = outcome["calibration"]
    samples = calibration["features"]["sample_ids"]
    train = [data[id]["x"] for id in samples]
    y = [data[id]["y"] for id in samples]
    base = []
    report = {
        "model": "linear_ridge_stack" if detrend else "moment_stack",
        "calibration": calibration, "folds": folds, "q_raw": query, "x_train": train,
    }
    for name, branch_spec in zip(("ridge", method), branches, strict=True):
        node = branch_spec["target_node"]
        result = outcome["branches"][node]
        selected = result["full_fit"]["decision"]["selected_candidate_id"]
        params = dict(branch_spec["graph"]["nodes"][0]["params"])
        model_id = params.pop("method_id")
        params.update(next(candidate["params"] for candidate in branch_spec["candidates"]
                           if candidate["candidate_id"] == selected))
        params.pop("stack_data_sha256")
        prefix = params.pop("stack_role_prefix", [])
        steps = [*prefix, {"method_id": model_id, "params": params}]
        if not python_refit:
            base.append(fit_query(steps, train, y, query))
        report[f"{name}_scopes"] = result["outer"]["scopes"]
        report[f"{name}_final"] = result["full_fit"]["decision"]
    meta_alpha = 0.01
    if detrend:
        meta_grid = (0.001, 0.01, 0.1)
        meta_candidates = [{"candidate_id": f"meta:{i}", "params": {"alpha": alpha}}
                           for i, alpha in enumerate(meta_grid)]
        if default_grid:
            from dag_ml.nested_stack import prepare_linear_ridge_candidates

            meta_candidates = prepare_linear_ridge_candidates(calibration["features"]["values"])
            report["grid_policy"] = "raw_centered_trace"
            report["meta_candidates"] = meta_candidates
            for name, branch_spec in zip(("ridge", "detrend"), branches, strict=True):
                report[f"{name}_full_candidates"] = branch_spec["candidates"]
                report[f"{name}_scope_candidates"] = {
                    fold: scope["candidates"][branch_spec["target_node"]]
                    for fold, scope in request["scope_overrides"].items()
                }
        meta_request = branch(
            "meta:ridge", RIDGE, meta_candidates,
            folds, envelope,
        )
        meta_data = {
            sample: {"x": row, "y": target}
            for sample, row, target in zip(samples, calibration["features"]["values"], y, strict=True)
        }
        raw_meta = json.dumps(meta_data).encode("utf-8")
        meta_data_file = folder / "meta-data.json"
        meta_data_file.write_bytes(raw_meta)
        meta_request["graph"]["nodes"][0]["params"]["stack_data_sha256"] = hashlib.sha256(raw_meta).hexdigest()
        meta_request_file = folder / "meta-request.json"
        meta_request_file.write_text(json.dumps(meta_request), encoding="utf-8")
        fold_file = folder / "folds.json"
        fold_file.write_text(json.dumps(folds), encoding="utf-8")
        meta_command = command.copy()
        meta_command[meta_command.index("--request") + 1] = str(meta_request_file)
        meta_command.extend(("--fit-only-folds", str(fold_file)))
        meta_selection = json.loads(subprocess.check_output(
            meta_command, env={**env, "DAGML_STACK_DATA": str(meta_data_file)}, text=True, timeout=600,
        ))
        meta_alpha = next(candidate["params"]["alpha"] for candidate in meta_request["candidates"]
                          if candidate["candidate_id"] == meta_selection["decision"]["selected_candidate_id"])
        report["meta_selection"] = meta_selection["decision"]
    if python_refit:
        report["q_prediction"], compressed = refit_python(request, outcome, data, query, meta_alpha, detrend)
        if compressed is not None:
            report["compressed_q_prediction"] = compressed
    else:
        report["q_prediction"] = [
            row[0] for row in fit_query(
                [{"method_id": RIDGE, "params": {"alpha": meta_alpha, "scale_x": False}}],
                calibration["features"]["values"], y, [[a[0], b[0]] for a, b in zip(*base, strict=True)],
            )
        ]
    if legacy_linear_alias:
        import numpy as np
        from n4m.ensemble import LinearRidgeStackRegressor

        by_id = {sample: index for index, sample in enumerate(samples)}
        alias_fold_ids = np.empty(len(samples), dtype=np.int32)
        for index, fold in enumerate(folds["folds"]):
            alias_fold_ids[[by_id[sample] for sample in fold["validation_sample_ids"]]] = index
        model = LinearRidgeStackRegressor(
            operators=["identity", ("detrend_poly", (1,))],
            alphas=None if default_grid else [0.03, 0.3, 3.0],
            meta_alphas=None if default_grid else meta_grid,
            cv=5, inner_cv=3, fold_ids=alias_fold_ids,
        ).fit(train, y)
        reference = {"heldout": model.predict(query).ravel().tolist(),
                     "oof": model.oof_predictions_.tolist(),
                     "base_alphas": model.selected_base_alphas_,
                     "inner_base_alphas": model.inner_base_alphas_,
                     "meta_alpha": model.selected_meta_alpha_}
        np.testing.assert_allclose(reference["oof"], calibration["features"]["values"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(reference["heldout"], report["q_prediction"], atol=1e-10, rtol=0)
        if default_grid:
            reference["meta_grid_index"] = assert_same_default_meta_grid_point(
                reference["meta_alpha"], reference["oof"], report["meta_selection"]["selected_candidate_id"],
            )
        else:
            np.testing.assert_allclose(reference["meta_alpha"], meta_alpha, rtol=1e-13, atol=0)
        candidate_values = {candidate["candidate_id"]: candidate["params"]["alpha"]
                            for candidate in ridge_parameters}
        np.testing.assert_allclose(reference["base_alphas"], [
            candidate_values[report[f"{name}_final"]["selected_candidate_id"]]
            for name in ("ridge", "detrend")
        ], rtol=1e-13, atol=0)
        for name, expected in zip(("ridge", "detrend"), reference["inner_base_alphas"], strict=True):
            actual = []
            for scope in report[f"{name}_scopes"]:
                grid = (report[f"{name}_scope_candidates"][scope["outer_fold_id"]]
                        if default_grid else ridge_parameters)
                candidate = next(candidate for candidate in grid
                                 if candidate["candidate_id"] == scope["decision"]["selected_candidate_id"])
                actual.append(candidate["params"]["alpha"])
            np.testing.assert_allclose(expected, actual, rtol=1e-13, atol=0)
        report["methods_alias_reference"] = reference
        report["fit_dimensions"] = {"samples": len(train), "features": len(train[0])}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--legacy-linear-alias", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--python-refit", action="store_true")
    parser.add_argument("--default-grid", action="store_true")
    args = parser.parse_args()
    if args.default_grid and not args.legacy_linear_alias:
        parser.error("--default-grid requires --legacy-linear-alias")
    if args.wide and not args.legacy_linear_alias:
        parser.error("--wide requires --legacy-linear-alias")
    reports = []
    with tempfile.TemporaryDirectory(prefix="dagml-nested-stack-") as work:
        for detrend in ((True,) if args.legacy_linear_alias else (False, True)):
            report = run(args.binary.resolve(), Path(work), detrend, args.legacy_linear_alias, args.wide, args.python_refit, args.default_grid)
            errors = verify(report)
            print(os.environ.get("DAGML_STACK_BACKEND", "python"), report["model"], errors)
            reports.append({"observed": report, "errors": errors})
    if args.out:
        args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
