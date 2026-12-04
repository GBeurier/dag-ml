"""Compare a six-base single-response DAG stack with the public MomentStack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from test_process_nested_stack import (
    ADAPTERS,
    BASE,
    PLS,
    RIDGE,
    ROOT,
    branch,
    fit_query,
    refit_python,
)

HEADS = (
    ("ridge", RIDGE, {"alpha": 0.1}),
    ("pls", PLS, {"n_components": 3, "scale_y": False}),
    ("pcr", "models.pls.pcr", {"n_components": 3, "scale_y": False}),
    ("continuum", "models.regularized.continuum_regression", {"n_components": 3, "tau": 0.5}),
    ("ecr", "models.specialized.ecr", {"n_components": 3, "alpha": 0.5}),
    ("cppls", "models.pls.cppls", {"n_components": 3, "gamma": 0.5}),
)


def run(cli, folder, multi_response):
    from n4m.ensemble import MomentStack

    rng = np.random.default_rng(42)
    x = rng.normal(size=(36, 8))
    y = x[:, 0] - 0.2 * x[:, 1] + 0.01 * rng.normal(size=len(x))
    names = ["y", "y_aux"] if multi_response else ["y"]
    if multi_response:
        y = np.column_stack([y, 2 * x[:, 2] + x[:, 4] + 0.02 * rng.normal(size=len(x))])
    query = rng.normal(size=(5, x.shape[1]))
    legacy = MomentStack().fit(x, y)
    samples = [f"sample:{index:02}" for index in range(len(x))]
    data = {id: {"x": row.tolist(), "y": target} for id, row, target in zip(samples, x, y.tolist(), strict=True)}
    data_file = folder / "data.json"
    raw_data = json.dumps(data).encode("utf-8")
    data_file.write_bytes(raw_data)
    digest = hashlib.sha256(raw_data).hexdigest()
    envelope = {"schema_version": 1, "schema_fingerprint": hashlib.sha256(b"moment-schema").hexdigest(),
                "plan_fingerprint": hashlib.sha256(b"moment-plan").hexdigest(), "relation_fingerprint": None,
                "coordinator_relations": None}
    env_file = folder / "envelope.json"
    env_file.write_text(json.dumps(envelope), encoding="utf-8")
    sample_file = folder / "samples.json"
    sample_file.write_text(json.dumps(samples), encoding="utf-8")
    outer = {"id": "moment-default-outer", "sample_ids": samples,
             "sample_groups": dict(zip(samples, samples, strict=True)), "folds": [
        {"fold_id": f"fold:{index}",
         "train_sample_ids": [sample for sample, value in zip(samples, legacy.fold_ids_, strict=True) if value != index],
         "validation_sample_ids": [sample for sample, value in zip(samples, legacy.fold_ids_, strict=True) if value == index]}
        for index in range(5)]}
    outer_file = folder / "outer.json"
    outer_file.write_text(json.dumps(outer), encoding="utf-8")
    inner = json.loads(subprocess.check_output([str(cli), "contiguous-stack-training-scopes",
        "--outer-folds", str(outer_file), "--inner-splits", "3"], text=True, timeout=60))
    full = json.loads(subprocess.check_output([str(cli), "contiguous-stack-folds",
        "--sample-ids", str(sample_file), "--splits", "3"], text=True, timeout=60))
    branches = []
    for index, (name, method, params) in enumerate(HEADS):
        candidates = ([{"candidate_id": f"components:{k}", "params": {"n_components": k}} for k in (1, 2, 3)]
                      if name == "pls" else [{"candidate_id": "fixed", "params": {}}])
        node = f"base:{index:02}:{name}"
        spec = branch(node, method, candidates, outer, envelope)
        spec["graph"]["nodes"][0]["params"] = {
            "method_id": method, "stack_data_sha256": digest,
            **(BASE if name in {"ridge", "pls", "pcr"} else {}), **params,
        }
        branches.append(spec)
    request = {"meta_node": "meta:moment", "target_name": "y", "outer_folds": outer, "branches": branches,
               "scope_overrides": {fold: {"folds": scope, "candidates": {}} for fold, scope in inner.items()},
               "full_fit_folds": {branches[1]["target_node"]: full}}
    request_file = folder / "request.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    command = [str(cli), "run-process-nested-stack-selection", "--persistent", "--request", str(request_file),
               "--controllers", str(ROOT / "examples/controllers/methods_stack_process.json"),
               "--envelope", str(env_file), "--adapter", str(ADAPTERS / "methods_stack_process_controller.py"),
               "--process-timeout-ms", "60000"]
    if multi_response:
        responses = folder / "responses.json"
        responses.write_text(json.dumps(names), encoding="utf-8")
        command.extend(("--responses", str(responses)))
    if multi_response:
        refused_env = {**os.environ, "DAGML_STACK_DATA": str(data_file),
                       "DAGML_STACK_TARGET_NAMES": json.dumps(names[::-1])}
        refusal = subprocess.run(command, env=refused_env, text=True, capture_output=True, timeout=60, check=False)
        assert refusal.returncode and "differ from the declared responses" in refusal.stderr, refusal.stderr
    selection = json.loads(subprocess.check_output(command, env={
        **os.environ, "DAGML_STACK_DATA": str(data_file), "DAGML_STACK_TARGET_NAMES": json.dumps(names),
    }, text=True, timeout=900))
    features = selection["calibration"]["features"]
    assert features["sample_ids"] == samples
    meta_alpha = 1e-6
    base = []
    for spec in branches:
        id = spec["target_node"]
        result = selection["branches"][id]
        picked = result["full_fit"]["decision"]["selected_candidate_id"]
        params = dict(spec["graph"]["nodes"][0]["params"])
        method = params.pop("method_id")
        params.pop("stack_data_sha256")
        params.update(next(item["params"] for item in spec["candidates"] if item["candidate_id"] == picked))
        base.append(fit_query([{"method_id": method, "params": params}], x.tolist(), y.tolist(), query.tolist()))
    base_heldout = np.column_stack(base).tolist()
    prediction = fit_query([{"method_id": RIDGE, "params": {**BASE, "alpha": meta_alpha}}],
                           features["values"], y.tolist(), base_heldout)
    if not multi_response:
        prediction = [row[0] for row in prediction]
    if os.environ.get("DAGML_STACK_BACKEND", "python") == "python":
        prediction, _ = refit_python(request, selection, data, query.tolist(), meta_alpha, False,
                                     response_names=names if multi_response else None)
    base_reference = np.column_stack([model.predict(query) for model in legacy.base_models_])
    expected = legacy.predict(query)
    errors = {"oof": float(np.max(np.abs(features["values"] - legacy.base_oof_predictions_))),
              "base_heldout": float(np.max(np.abs(base_heldout - base_reference))),
              "heldout": float(np.max(np.abs(prediction - expected)))}
    for key, error in errors.items():
        assert error <= 1e-8, (key, error)
    assert selection["branches"][branches[1]["target_node"]]["full_fit"]["decision"]["selected_candidate_id"] == (
        f"components:{legacy.base_models_[1].get_diagnostics()['n_components']}")
    return {
        "route": f"{os.environ.get('DAGML_STACK_BACKEND', 'python')}_process",
        "request": request, "selection": selection, "x_train": x.tolist(), "q_raw": query.tolist(),
        "responses": names,
        **({"expected_refusal": {"operation": "fit", "case": "reordered response names",
                                "exit_code": refusal.returncode, "message": refusal.stderr.strip()}}
           if multi_response else {}),
        "base_heldout": base_heldout, "q_prediction": prediction,
        "legacy_base_heldout": base_reference.tolist(), "legacy_q_prediction": expected.tolist(),
        "legacy_full_fit_pls_choice": f"components:{legacy.base_models_[1].get_diagnostics()['n_components']}",
        "legacy_oof": legacy.base_oof_predictions_.tolist(), "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--multi-response", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dagml-full-moment-stack-") as temporary:
        result = run(args.binary.resolve(), Path(temporary), args.multi_response)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["route"], result["errors"])


if __name__ == "__main__":
    main()
