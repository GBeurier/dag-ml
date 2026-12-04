#!/usr/bin/env python3
"""DAG-ML FIT_CV transport to the public Python, R or Octave Methods roles.

DAGML_STACK_DATA names a JSON object keyed by sample ID with `x` and `y`.
DAGML_STACK_BACKEND selects python, r or octave. The Octave backend reads its
package from OCTAVE_PATH. The host resolves only the fit and validation rows
that the scheduler supplies.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from python_process_controller import adapter_description, build_result, first_view_sample_ids, run_jsonl



def fit_query(steps: list, x: list, y: list, query: list) -> list:
    """Fit one concrete role pipeline and predict its query on the selected host."""
    backend = os.environ.get("DAGML_STACK_BACKEND", "python")
    if backend == "python":
        import numpy as np
        from n4m.roles import RolePipeline

        model = RolePipeline.from_steps([(step["method_id"], step["params"]) for step in steps])
        try:
            model.fit(np.asarray(x), np.asarray(y))
            return model.predict(np.asarray(query)).reshape(len(query), -1).tolist()
        finally:
            model.close()
    folder = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="dagml-stack-fit-") as work:
        payload = Path(work) / "fit.json"
        payload.write_text(json.dumps({"steps": steps, "x": x, "y": y, "query": query}), encoding="utf-8")
        env = os.environ.copy()
        env["DAGML_STACK_FIT"] = str(payload)
        if backend == "r":
            command = ["Rscript", "--vanilla", str(folder / "methods_stack_fit.R")]
        elif backend == "octave":
            env["DAGML_STACK_ADAPTERS"] = str(folder)
            command = ["octave-cli", "--no-gui", "--quiet", "--norc", "--eval",
                       "addpath(getenv('DAGML_STACK_ADAPTERS')); methods_stack_fit();"]
        else:
            raise ValueError(f"Unknown Methods stack backend {backend!r}")
        result = subprocess.run(command, env=env, text=True, capture_output=True,
                                timeout=45, check=False)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or f"{backend} fit failed")
        return [[value] for value in json.loads(result.stdout)]


def invoke(task: dict) -> dict:
    if task["phase"] != "FIT_CV" or task.get("prediction_inputs"):
        raise ValueError("This adapter expects a base estimator FIT_CV task")
    raw_data = Path(os.environ["DAGML_STACK_DATA"]).read_bytes()
    fit = first_view_sample_ids(task, "fold_train")
    validation = first_view_sample_ids(task, "fold_validation")
    if not fit or not validation or set(fit) & set(validation):
        raise ValueError("Expected distinct nonempty scheduler-selected fit and validation rows")
    node = task["node_plan"]
    params = dict(node["params"])
    method = params.pop("method_id")
    fingerprint = params.pop("stack_data_sha256")
    if hashlib.sha256(raw_data).hexdigest() != fingerprint:
        raise ValueError("Methods stack data bytes differ from the declared task digest")
    data = json.loads(raw_data)
    prefix = params.pop("stack_role_prefix", [])
    steps = [*prefix, {"method_id": method, "params": params}]
    predictions = fit_query(steps, [data[id]["x"] for id in fit], [data[id]["y"] for id in fit],
                            [data[id]["x"] for id in validation])
    result = build_result(task)
    if len(predictions) != len(validation) or any(len(row) != 1 for row in predictions):
        raise ValueError("Methods stack fit must return one prediction per validation sample")
    result["predictions"][0]["values"] = predictions
    result["regression_targets"] = [{
        "level": "sample", "unit_ids": [{"level": "sample", "id": id} for id in validation],
        "values": [[data[id]["y"]] for id in validation], "target_names": ["y"],
    }]
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--describe"]:
        description = adapter_description("dag-ml-methods-stack-process")
        description["supported_modes"] = ["one_shot", "jsonl"]
        description["capabilities"] = [capability for capability in description["capabilities"]
                                       if capability not in {"stateful_refit_artifacts", "parallel_invocation_v1"}]
        print(json.dumps(description))
    elif sys.argv[1:] == ["--jsonl"]:
        run_jsonl(invoke)
    elif not sys.argv[1:]:
        print(json.dumps(invoke(json.load(sys.stdin)), allow_nan=False))
    else:
        raise SystemExit("Expected a one-shot NodeTask or --describe")
