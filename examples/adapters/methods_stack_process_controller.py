#!/usr/bin/env python3
"""DAG-ML FIT_CV transport to the public Python, R or Octave Methods roles.

DAGML_STACK_DATA names a JSON object keyed by sample ID with `x` and `y`.
DAGML_STACK_BACKEND selects the Methods role-fit worker. The Octave backend reads its
package from OCTAVE_PATH. The host resolves only the fit and validation rows
that the scheduler supplies.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from python_process_controller import (
    adapter_description,
    build_result,
    first_view_sample_ids,
    run_jsonl,
)


def _host_command(backend, folder, jsonl=False):
    env = os.environ.copy()
    if backend == "r":
        command = ["Rscript", "--vanilla", str(folder / "methods_stack_fit.R")]
        if jsonl:
            command.append("--jsonl")
    elif backend == "octave":
        env["DAGML_STACK_ADAPTERS"] = str(folder)
        invocation = "methods_stack_fit(getenv('DAGML_STACK_SPOOL'));" if jsonl else "methods_stack_fit();"
        command = ["octave-cli", "--no-gui", "--quiet", "--norc", "--eval",
                   "addpath(getenv('DAGML_STACK_ADAPTERS')); " + invocation]
    elif backend == "cpp":
        command = [env["DAGML_STACK_CPP_FIT"]]
    elif backend in {"rust_linked", "rust_dynamic"}:
        command = [env["DAGML_STACK_RUST_FIT"]]
    else:
        raise ValueError(f"Unknown Methods stack backend {backend!r}")
    return command, env


_host_cleanups = []


def _close_hosts():
    while _host_cleanups:
        _host_cleanups.pop()()
    _persistent_host.cache_clear()


atexit.register(_close_hosts)


@lru_cache(maxsize=2)
def _persistent_host(backend):
    folder = Path(__file__).resolve().parent
    command, env = _host_command(backend, folder, jsonl=True)
    spool = Path(tempfile.mkdtemp(prefix="dagml-octave-stack-")) if backend == "octave" else None
    if spool is not None:
        env["DAGML_STACK_SPOOL"] = str(spool)
        env["DAGML_STACK_HOST_PID"] = str(os.getpid())
    process = subprocess.Popen(command, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def close():
        if spool is not None:
            (spool / "close").touch()
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stdout:
            process.stdout.close()
        if spool is not None:
            shutil.rmtree(spool)

    _host_cleanups.append(close)
    return process, spool


def _call_host(backend, payload):
    process, spool = _persistent_host(backend)
    raw = json.dumps(payload, allow_nan=False)
    if spool is not None:
        request = spool / "request.tmp"
        response = spool / "response.json"
        request.write_text(raw, encoding="utf-8")
        request.replace(spool / "request.json")
        deadline = time.monotonic() + 45
        while not response.exists():
            if process.poll() is not None:
                raise RuntimeError(f"{backend} worker closed before producing a fit")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{backend} fit timed out")
            time.sleep(0.01)
        line = response.read_text(encoding="utf-8")
        response.unlink()
    else:
        process.stdin.write(raw + "\n")
        process.stdin.flush()
        ready, _, _ = select.select([process.stdout], [], [], 45)
        if not ready:
            raise TimeoutError(f"{backend} fit timed out")
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"{backend} worker closed before producing a fit")
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result



def _prediction_rows(values):
    return [value if isinstance(value, list) else [value] for value in values]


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
    payload = {"steps": steps, "x": x, "y": y, "query": query}
    if os.environ.get("DAGML_STACK_PERSIST_HOST") == "1" or backend in {"cpp", "rust_linked", "rust_dynamic"}:
        return _prediction_rows(_call_host(backend, payload)["prediction"])
    folder = Path(__file__).resolve().parent
    command, env = _host_command(backend, folder)
    with tempfile.TemporaryDirectory(prefix="dagml-stack-fit-") as work:
        path = Path(work) / "fit.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        env["DAGML_STACK_FIT"] = str(path)
        result = subprocess.run(command, env=env, text=True, capture_output=True,
                                timeout=45, check=False)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or f"{backend} fit failed")
        return _prediction_rows(json.loads(result.stdout))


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
    target_names = json.loads(os.environ.get("DAGML_STACK_TARGET_NAMES", '["y"]'))
    if len(predictions) != len(validation) or any(len(row) != len(target_names) for row in predictions):
        raise ValueError("Methods stack fit must return every response for each validation sample")
    result["predictions"][0].update(values=predictions, target_names=target_names)
    result["regression_targets"] = [{
        "level": "sample", "unit_ids": [{"level": "sample", "id": id} for id in validation],
        "values": _prediction_rows([data[id]["y"] for id in validation]), "target_names": target_names,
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
        os.environ["DAGML_STACK_PERSIST_HOST"] = "1"
        run_jsonl(invoke, _close_hosts)
    elif not sys.argv[1:]:
        print(json.dumps(invoke(json.load(sys.stdin)), allow_nan=False))
    else:
        raise SystemExit("Expected a one-shot NodeTask or --describe")
