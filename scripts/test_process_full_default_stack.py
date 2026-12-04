"""Run the complete default Linear Ridge Stack through an actual process host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from test_process_nested_stack import (
    ADAPTERS,
    BASE,
    RIDGE,
    ROOT,
    branch,
    fit_query,
    refit_python,
)
from verify_nested_stack_oracle import verify_full_default_bank


def run(cli, folder, evidence):
    from dag_ml.nested_stack import (
        prepare_linear_ridge_candidates,
        prepare_linear_ridge_stack_request,
    )

    witness = next(item["observed"] for item in evidence["profiles"]
                   if item.get("profile") == "default_strict10_bank")
    request = witness["request"]
    request.pop("scope_overrides")
    calibration = witness["selection"]["calibration"]
    samples = calibration["features"]["sample_ids"]
    x, y = witness["x_train"], [row[0] for row in calibration["targets"]["values"]]
    query = witness["q_raw"]
    data = {id: {"x": row, "y": target} for id, row, target in zip(samples, x, y, strict=True)}
    outer = request["outer_folds"]
    raw_data = json.dumps(data).encode("utf-8")
    binding = request["branches"][0]["campaign"]["data_bindings"]
    first_binding = next(iter(binding.values()))[0]
    envelope = {
        "schema_version": 1,
        **{key: first_binding[key] for key in ("schema_fingerprint", "plan_fingerprint", "relation_fingerprint")},
        "coordinator_relations": None,
    }
    digest = hashlib.sha256(raw_data).hexdigest()
    for spec in request["branches"]:
        node = spec["graph"]["nodes"][0]
        node["params"]["method_id"] = node["operator"]["type"].removeprefix("n4m:")
        node["params"]["stack_data_sha256"] = digest
    request = prepare_linear_ridge_stack_request(
        request, lambda ids: (ids, [data[id]["x"] for id in ids]), dag_cli=cli,
    )
    request_file = folder / "request.json"
    data_file = folder / "data.json"
    envelope_file = folder / "envelope.json"
    envelope_file.write_text(json.dumps(envelope), encoding="utf-8")
    command = [str(cli), "run-process-nested-stack-selection", "--persistent", "--request", str(request_file),
               "--controllers", str(ROOT / "examples/controllers/methods_stack_process.json"),
               "--envelope", str(envelope_file), "--adapter", str(ADAPTERS / "methods_stack_process_controller.py"),
               "--process-timeout-ms", "60000"]
    env = {**os.environ, "DAGML_STACK_DATA": str(data_file)}

    def select(request, payload, *flags):
        request_file.write_text(json.dumps(request), encoding="utf-8")
        data_file.write_bytes(payload)
        return json.loads(subprocess.check_output([*command, *flags], env=env, text=True, timeout=1800))

    selection = select(request, raw_data)
    calibration = selection["calibration"]
    features = calibration["features"]
    assert features["sample_ids"] == samples
    meta_candidates = prepare_linear_ridge_candidates(features["values"])
    meta = branch(request["meta_node"], RIDGE, meta_candidates, outer, envelope)
    meta_data = {id: {"x": row, "y": target} for id, row, target in zip(samples, features["values"], y, strict=True)}
    raw_meta = json.dumps(meta_data).encode("utf-8")
    meta["graph"]["nodes"][0]["params"]["stack_data_sha256"] = hashlib.sha256(raw_meta).hexdigest()
    outer_file = folder / "outer.json"
    outer_file.write_text(json.dumps(outer), encoding="utf-8")
    meta_selection = select(meta, raw_meta, "--fit-only-folds", str(outer_file))
    option = meta_selection["decision"]["selected_candidate_id"]
    meta_alpha = next(item["params"]["alpha"] for item in meta_candidates if item["candidate_id"] == option)
    columns = {}
    for spec in request["branches"]:
        id = spec["target_node"]
        node = spec["graph"]["nodes"][0]
        picked = selection["branches"][id]["full_fit"]["decision"]["selected_candidate_id"]
        params = dict(node["params"])
        method = params.pop("method_id")
        params.pop("stack_data_sha256")
        params.update(next(item["params"] for item in spec["candidates"] if item["candidate_id"] == picked))
        columns[f"{id}__y"] = [row[0] for row in fit_query([{"method_id": method, "params": params}], x, y, query)]
    base_heldout = list(map(list, zip(*(columns[column] for column in features["columns"]), strict=True)))
    prediction = [row[0] for row in fit_query([{"method_id": RIDGE, "params": {**BASE, "alpha": meta_alpha}}],
                                               features["values"], y, base_heldout)]
    compressed = None
    if os.environ.get("DAGML_STACK_BACKEND", "python") == "python":
        prediction, compressed = refit_python(request, selection, data, query, meta_alpha, True)
    return {
        "route": f"{os.environ.get('DAGML_STACK_BACKEND', 'python')}_process",
        "request": request, "selection": selection, "metaSelection": meta_selection, "metaCandidates": meta_candidates,
        "x_train": x, "q_raw": query, "base_heldout": base_heldout, "q_prediction": prediction,
        **({"compressed_q_prediction": compressed} if compressed is not None else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("wasm_receipt", type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.wasm_receipt.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="dagml-full-default-stack-") as temporary:
        observed = run(args.binary.resolve(), Path(temporary), evidence)
        reference = verify_full_default_bank(observed)
        print(observed["route"], reference["max_abs_errors"], flush=True)
        print(f"STACK_LINEAR_DEFAULT_BANK {json.dumps(observed)}")


if __name__ == "__main__":
    main()
