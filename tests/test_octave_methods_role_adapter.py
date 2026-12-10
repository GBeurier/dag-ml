"""JSONL transport and real Octave state tests; no surrogate numerical controller."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import queue
import random
import shutil
import struct
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.qualify_multimodal_methods_hpo_octave import (
    BINARY64_ROWS,
    CONTROLLER,
    OCTAVE_MANIFEST,
    OctaveWorker,
    audit,
    binary64_rows,
    octave_manifest,
    prepare_octave,
    require_role_abi,
)


@pytest.mark.parametrize("version", ["1.2.1+abi.2.14.0", "1.2.1+abi.2.17.0", "1.2.1+abi.2.18.1"])
def test_role_abi_accepts_additive_minor_compatibility(version):
    require_role_abi(version)


@pytest.mark.parametrize("version", ["1.2.1+abi.2.13.9", "1.2.1+abi.3.17.0",
                                     "1.2.1+abi.2.17.", "1.2.1+abi.2.17.0-extra", None, 217])
def test_role_abi_refuses_incompatible_or_malformed_runtime(version):
    with pytest.raises(AssertionError, match="ABI major 2, minor >= 14"):
        require_role_abi(version)


@pytest.mark.parametrize("payload_type", [bytes, bytearray, memoryview, list])
def test_hydration_frames_binary_payload_as_lossless_json_octets(tmp_path, payload_type):
    raw = bytes(range(256)) + "é猫".encode()
    payload = payload_type(raw)
    handle = {"handle": 73, "kind": "artifact", "owner_controller": CONTROLLER}
    worker = OctaveWorker.__new__(OctaveWorker)
    worker.calls = []
    worker.hydrated = set()
    worker.timeout = 1
    worker.stderr = tmp_path / "worker.stderr.log"
    worker.stderr.write_text("")
    worker.process = SimpleNamespace(poll=lambda: None, stdin=io.StringIO())
    worker.lines = queue.Queue()
    worker.lines.put(json.dumps({"type": "portable_artifact", "schema_version": 1,
                                "result": {"operation": "hydrated_artifact_payload",
                                           "schema_version": 1, "handle": handle}}))
    artifact = {"content_fingerprint": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    message = hydration(artifact, payload)
    original_request = copy.deepcopy(message["request"])

    assert worker.artifact(message) == handle

    # Exercise the real frame encoder, replacing only the external worker's acknowledgement.
    frame = json.loads(worker.process.stdin.getvalue())
    assert frame["type"] == "portable_artifact" and frame["schema_version"] == 1
    assert frame["task"]["operation"] == "hydrate_artifact_payload"
    assert frame["task"]["schema_version"] == 1
    assert frame["task"]["request"] == original_request
    assert frame["task"]["payload"] == list(raw)
    assert hashlib.sha256(bytes(frame["task"]["payload"])).hexdigest() == artifact["content_fingerprint"]
    assert message["operation"] == "hydrate" and message["payload"] is payload
    assert bytes(message["payload"]) == raw
    assert message["request"] == original_request
    assert worker.hydrated == {73} and worker.calls == [{"operation": "hydrate"}]


@pytest.fixture
def octave_inputs(tmp_path):
    octave = shutil.which(os.environ.get("DAG_ML_OCTAVE", "octave"))
    capture_path = os.environ.get("NIRS4ALL_OCTAVE_ROLE_NODE_CAPTURE")
    if not octave or not capture_path:
        if os.environ.get("DAGML_REQUIRE_OCTAVE_ROLES") == "1":
            pytest.fail("Real Octave and the unchanged Node qualification capture are required")
        pytest.skip("Opt-in native Octave qualification needs runtime and captured fixture")
    capture = json.loads(Path(capture_path).read_text())
    sample_ids = capture["sampleIds"]
    rows = capture["sourceRows"]["nir"]
    sources = {"sensor:nir.v1": {"sample_ids": sample_ids, "rows": rows,
               "feature_names": [f"signal:{i}.v1" for i in range(len(rows[0]))]}}
    operators = {"model:nir.v1": {"type": "n4m:models.regularized.ridge"}}
    targets = {"sample_ids": list(reversed(sample_ids)),
               "values": [[y] for y in reversed(capture["target"])]}
    return Path(octave), tmp_path, sources, operators, targets


def task(ids, phase="REFIT"):
    return {"node_plan": {"node_id": "model:nir.v1", "kind": "model",
            "controller_id": CONTROLLER, "controller_version": "1.0.0",
            "params": {"alpha": 0.05}, "params_fingerprint": "a" * 64},
            "phase": phase, "run_id": "run:protocol.v1", "fold_id": None,
            "variant_id": None, "branch_path": ["branch:nir.v1"], "seed": 2**64 - 7,
            "prediction_inputs": {}, "data_views": {"data:x": {
                "partition": "predict" if phase == "PREDICT" else "full_train",
                "sample_ids": ids, "source_ids": ["sensor:nir.v1"], "columns": None,
                "include_augmented": False, "include_excluded": False}},
            "artifact_inputs": {}, "input_handles": {}, "data_view_receipts": {},
            "required_loss_attestations": [], "residual_targets": None, "fit_influence": None}


def fit_export(inputs):
    octave, work, sources, operators, targets = inputs
    prepared = prepare_octave(octave, work, "training", sources, operators, targets)
    with OctaveWorker(prepared) as worker:
        native_task = task(targets["sample_ids"])
        for field in ("data_view_receipts", "required_loss_attestations", "residual_targets", "fit_influence"):
            native_task.pop(field)
        result = worker.operator(native_task)
        ref = result["artifacts"][0]
        raw = worker.artifact({"operation": "export", "artifact_id": ref["id"]})
    return result, ref, raw, prepared


def hydration(ref, raw):
    return {"operation": "hydrate", "request": {"controller_id": CONTROLLER,
            "node_id": "model:nir.v1", "params_fingerprint": "a" * 64, "artifact": ref},
            "payload": raw}


def reseal(ref, saved):
    raw = json.dumps(saved, ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    ref = {**ref, "uri": f"artifacts/{digest}.json", "size_bytes": len(raw),
           "content_fingerprint": digest}
    return ref, list(raw)


def test_real_raw_singletons_exact_keys_seed_and_fresh_no_fit(octave_inputs):
    result, ref, raw, training = fit_export(octave_inputs)
    saved = json.loads(bytes(raw))
    assert set(saved) == {"schema", "node_id", "params_fingerprint", "target_names",
                          "steps", "feature_names", "states"}
    assert saved["schema"] == "dagml.methods.regression.v1"
    assert len(saved["states"]) == len(saved["steps"]) == 1
    assert bytes(saved["states"][0][:4]) == b"N4ME"
    assert saved["feature_names"][0] == "data:x/signal:0.v1"
    assert result["lineage"]["seed"] == 2**64 - 7
    assert list(result["artifact_handles"]) == [ref["id"]]
    assert ref["plugin"] == "dagml.methods.octave.regression"
    octave, work, sources, operators, _ = octave_inputs
    first_id = result["predictions"][0]["sample_ids"][0]
    source = sources["sensor:nir.v1"]
    index = source["sample_ids"].index(first_id)
    heldout = {"sensor:nir.v1": {**source, "sample_ids": [first_id], "rows": [source["rows"][index]]}}
    prepared = prepare_octave(octave, work, "fresh", heldout, operators, None)
    with OctaveWorker(prepared) as worker:
        handle = worker.artifact(hydration(ref, bytes(raw)))
        predict_task = task([first_id], "PREDICT")
        key = "artifact:state.v1"
        predict_task["input_handles"][key] = handle
        predict_task["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                               "params_fingerprint": "a" * 64, "artifact": ref}
        predicted = worker.operator(predict_task)
        assert predicted["predictions"][0]["sample_ids"] == [first_id]
        assert predicted["predictions"][0]["values"] == [result["predictions"][0]["values"][0]]
        assert predicted["lineage"]["seed"] == 2**64 - 7
        worker.artifact({"operation": "release", "handle": handle})
        assert not worker.hydrated
        assert Counter(row["operation"] for row in audit(prepared)) == {
            "hydrate": 1, "PREDICT": 1, "dispose": 1, "release": 1}
        with pytest.raises(RuntimeError, match="Unknown or released"):
            worker.artifact({"operation": "release", "handle": handle})
    assert Counter(row["operation"] for row in audit(training))["dispose"] == 1


@pytest.mark.parametrize("mutation", ["owner", "plugin", "node", "field", "state", "target"])
def test_real_hydration_refuses_foreign_tampered_and_incomplete_wrappers(octave_inputs, mutation):
    _, ref, raw, _ = fit_export(octave_inputs)
    saved = json.loads(bytes(raw))
    if mutation == "owner":
        ref["controller_id"] = "controller:methods.r.regression"
    elif mutation == "plugin":
        ref["plugin"] = "dagml.methods.octave.unknown"
    else:
        if mutation == "node": saved["node_id"] = "model:foreign.v1"
        elif mutation == "field": saved["untrusted"] = True
        elif mutation == "state": saved["states"][0] = list(b"N4MEinvalid-native-state")
        elif mutation == "target": saved["target_names"] = ["foreign"]
        ref, raw = reseal(ref, saved)
    octave, work, sources, operators, _ = octave_inputs
    prepared = prepare_octave(octave, work, "negative", sources, operators, None)
    with OctaveWorker(prepared) as worker:
        with pytest.raises(RuntimeError): worker.artifact(hydration(ref, raw))
        assert not worker.hydrated
        assert Counter(row["operation"] for row in audit(prepared))["hydrate"] == 0


@pytest.mark.parametrize("flag", ["include_excluded", "include_augmented"])
def test_real_fitting_view_refuses_excluded_or_augmented_rows(octave_inputs, flag):
    octave, work, sources, operators, targets = octave_inputs
    prepared = prepare_octave(octave, work, "excluded", sources, operators, targets)
    with OctaveWorker(prepared) as worker:
        bad = task(targets["sample_ids"]); bad["data_views"]["data:x"][flag] = True
        with pytest.raises(RuntimeError, match="Augmented or excluded fitting"):
            worker.operator(bad)
        assert not audit(prepared)


def test_real_prediction_refuses_recipe_feature_order_and_foreign_handles(octave_inputs):
    _, ref, raw, _ = fit_export(octave_inputs)
    octave, work, sources, operators, _ = octave_inputs
    prepared = prepare_octave(octave, work, "recipe-refusal", sources, operators, None)
    with OctaveWorker(prepared) as worker:
        handle = worker.artifact(hydration(ref, raw))
        current = task(sources["sensor:nir.v1"]["sample_ids"], "PREDICT")
        key = "artifact:state.v1"
        current["input_handles"][key] = handle
        current["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                          "params_fingerprint": "a" * 64, "artifact": ref}
        bad = copy.deepcopy(current); bad["node_plan"]["params"]["alpha"] = 2
        with pytest.raises(RuntimeError, match="recipe or parameters"):
            worker.operator(bad)
        bad = copy.deepcopy(current); bad["input_handles"][key]["owner_controller"] = "controller:foreign"
        with pytest.raises(RuntimeError, match="foreign hydrated"):
            worker.operator(bad)
        with pytest.raises(RuntimeError, match="Fitting is disabled"):
            worker.operator(task(sources["sensor:nir.v1"]["sample_ids"]))
        assert Counter(row["operation"] for row in audit(prepared))["PREDICT"] == 0
        worker.artifact({"operation": "release", "handle": handle})
    features = prepare_octave(octave, work, "feature-refusal", sources, operators, None,
                              feature_permutation=True)
    with OctaveWorker(features) as worker:
        handle = worker.artifact(hydration(ref, raw))
        current["input_handles"][key] = handle
        with pytest.raises(RuntimeError, match="feature order"):
            worker.operator(current)
        worker.artifact({"operation": "release", "handle": handle})
        assert Counter(row["operation"] for row in audit(features))["PREDICT"] == 0


@pytest.mark.parametrize("field,value", [
    ("data_view_receipts", {"unexpected": {"receipt": "generated"}}),
    ("required_loss_attestations", [{"loss_id": "custom"}]),
    ("residual_targets", {"sample_ids": ["foreign"]}),
    ("fit_influence", {"mechanism": "sample_weights", "row_weights": [1.0]}),
    ("fit_influence", {"mechanism": "uniform_rows", "target_row_weights": [[1.0]]}),
])
def test_real_omitted_defaults_keep_specialized_task_refusals(octave_inputs, field, value):
    octave, work, sources, operators, targets = octave_inputs
    prepared = prepare_octave(octave, work, "specialized-refusal", sources, operators, targets)
    with OctaveWorker(prepared) as worker:
        current = task(targets["sample_ids"])
        for optional in ("data_view_receipts", "required_loss_attestations", "residual_targets", "fit_influence"):
            current.pop(optional)
        current[field] = value
        with pytest.raises(RuntimeError, match="specialized controller"):
            worker.operator(current)
        assert not audit(prepared)
        assert not worker.hydrated


def test_real_persistent_worker_runs_two_cv_fits_then_selected_refit(octave_inputs):
    octave, work, sources, operators, targets = octave_inputs
    prepared = prepare_octave(octave, work, "persistent-cv-refit", sources, operators, targets)
    all_ids = targets["sample_ids"]
    middle = len(all_ids) // 2
    halves = [all_ids[:middle], all_ids[middle:]]
    assert min(map(len, halves)) >= 2
    with OctaveWorker(prepared) as worker:
        for index in range(2):
            train, valid = halves[index], halves[1 - index]
            current = task(train, "FIT_CV")
            current["fold_id"] = f"fold:persistent.{index}"
            current["data_views"]["data:x"]["partition"] = "fold_train"
            current["data_views"]["data:x:validation"] = {
                **current["data_views"]["data:x"],
                "partition": "fold_validation", "sample_ids": valid}
            out = worker.operator(current)
            assert out["predictions"][0]["sample_ids"] == valid
            assert out["predictions"][0]["partition"] == "validation"
            assert not out["artifacts"]
            assert not worker.hydrated
        final = worker.operator(task(all_ids))
        assert final["predictions"][0]["sample_ids"] == all_ids
        assert len(final["artifacts"]) == 1
        raw = worker.artifact({"operation": "export", "artifact_id": final["artifacts"][0]["id"]})
        assert bytes(json.loads(bytes(raw))["states"][0][:4]) == b"N4ME"
        fit_rows = [row["sample_ids"] for row in audit(prepared) if row["operation"] == "fit"]
        assert fit_rows == [halves[0], halves[1], all_ids]
    counts = Counter(row["operation"] for row in audit(prepared))
    assert counts["fit"] == counts["dispose"] == 3
    assert counts["release"] == 1


def binary64_digest(rows):
    return hashlib.sha256(struct.pack(f"<{sum(map(len, rows))}d", *(v for row in rows for v in row))).hexdigest()


def test_binary64_rows_are_exact_row_major_and_refuse_bad_matrices(tmp_path):
    rows = [[0.1, -0.0, 5e-324], [1 / 3, 2**53 + 1, -1.7976931348623157e308]]
    ref = binary64_rows(tmp_path, "m.f64", rows, 2, 3)
    raw = (tmp_path / "m.f64").read_bytes()
    assert ref == {"encoding": BINARY64_ROWS, "file": "m.f64", "shape": [2, 3],
                   "sha256": hashlib.sha256(raw).hexdigest()}
    decoded = struct.unpack("<6d", raw)
    assert [struct.pack("<d", v) for v in decoded] == [struct.pack("<d", float(v)) for row in rows for v in row]
    for bad, message in [([[1.0, 2.0]], "row count"), ([[1.0], [2.0, 3.0]], "column count"),
                         ([[1.0, math.nan], [0.0, 0.0]], "finite"), ([[True, 1.0], [0.0, 0.0]], "finite")]:
        with pytest.raises(AssertionError, match=message):
            binary64_rows(tmp_path, "bad.f64", bad, 2, 2)


@pytest.fixture
def octave_methods(tmp_path):
    octave = shutil.which(os.environ.get("DAG_ML_OCTAVE", "octave"))
    if not octave or not os.environ.get("DAG_ML_OCTAVE_METHODS_PATH"):
        if os.environ.get("DAGML_REQUIRE_OCTAVE_ROLES") == "1":
            pytest.fail("Real Octave and the public Methods RolePipeline binding are required")
        pytest.skip("Opt-in native Octave test needs Octave and DAG_ML_OCTAVE_METHODS_PATH")
    return Path(octave), tmp_path


def exact_input_case():
    # Full 17-digit decimals: Octave 10.3 jsondecode mis-rounds a fraction of these by one ulp.
    generator = random.Random(20261204)
    ids = [f"sample:{i:02d}" for i in range(40)]
    rows = [[generator.gauss(0.0, 1.0) * 10 ** generator.randint(-3, 3) for _ in range(12)] for _ in ids]
    rows[0][0], rows[1][1] = -0.0, 5e-324
    y = [[generator.gauss(5.0, 2.0)] for _ in ids]
    return ids, rows, y


def test_real_binary64_inputs_reach_refit_and_target_free_heldout_bit_exact(octave_methods):
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    operators = {"model:nir.v1": {"type": "n4m:models.regularized.ridge"}}
    # Source and target orders differ from the fitted order: rows are joined by identity.
    sources = {"sensor:nir.v1": {"sample_ids": list(reversed(fit_ids)),
                                 "rows": list(reversed(rows[:30])), "feature_names": names}}
    targets = {"sample_ids": fit_ids, "values": y[:30]}
    training = prepare_octave(octave, work, "exact-refit", sources, operators, targets)
    config = json.loads(Path(training["config"]).read_text())
    assert config["sources"]["sensor:nir.v1"]["rows"]["encoding"] == BINARY64_ROWS
    assert config["targets"]["values"]["shape"] == [30, 1]
    with OctaveWorker(training) as worker:
        refit = worker.operator(task(fit_ids))
        ref = refit["artifacts"][0]
        raw = worker.artifact({"operation": "export", "artifact_id": ref["id"]})
    fit, refit_record = [row for row in audit(training) if row["operation"] in {"fit", "REFIT"}]
    assert fit["sample_ids"] == refit_record["sample_ids"] == fit_ids
    assert fit["x_sha256"] == refit_record["x_sha256"] == binary64_digest(rows[:30])
    assert fit["y_sha256"] == binary64_digest(y[:30])

    heldout = {"sensor:nir.v1": {"sample_ids": heldout_ids, "rows": rows[30:], "feature_names": names}}
    replay = prepare_octave(octave, work, "exact-heldout", heldout, operators, None)
    assert json.loads(Path(replay["config"]).read_text())["targets"] is None
    with OctaveWorker(replay) as worker:
        handle = worker.artifact(hydration(ref, bytes(raw)))
        current = task(heldout_ids, "PREDICT")
        key = "artifact:state.v1"
        current["input_handles"][key] = handle
        current["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                           "params_fingerprint": "a" * 64, "artifact": ref}
        predicted = worker.operator(current)
        worker.artifact({"operation": "release", "handle": handle})
    assert predicted["predictions"][0]["sample_ids"] == heldout_ids
    (record,) = [row for row in audit(replay) if row["operation"] == "PREDICT"]
    assert "y_sha256" not in record and record["x_sha256"] == binary64_digest(rows[30:])


@pytest.mark.parametrize("mutation", ["byte", "truncate", "shape", "path"])
def test_real_binary64_inputs_refuse_tampered_sidecars(octave_methods, mutation):
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    sources = {"sensor:nir.v1": {"sample_ids": ids, "rows": rows,
                                 "feature_names": [f"signal:{i}.v1" for i in range(12)]}}
    prepared = prepare_octave(octave, work, "tampered", sources,
                              {"model:nir.v1": {"type": "n4m:models.regularized.ridge"}}, None)
    workdir = Path(prepared["workdir"])
    sidecar = workdir / "source-0.f64"
    if mutation == "byte":
        data = bytearray(sidecar.read_bytes()); data[8] ^= 1; sidecar.write_bytes(bytes(data))
    elif mutation == "truncate":
        sidecar.write_bytes(sidecar.read_bytes()[:-8])
    else:
        config_path = Path(prepared["config"])
        config = json.loads(config_path.read_text())
        rows_ref = config["sources"]["sensor:nir.v1"]["rows"]
        if mutation == "shape":
            rows_ref["shape"] = [12, 40]
        else:
            rows_ref["file"] = "../source-0.f64"
        config_path.write_text(json.dumps(config))
    expected = {"byte": "SHA-256 mismatch", "truncate": "SHA-256 mismatch",
                "shape": "Invalid binary64", "path": "Invalid binary64"}[mutation]
    with pytest.raises(AssertionError, match=expected):
        with OctaveWorker(prepared):
            pass


def test_data_output_port_is_declared_only_on_request(tmp_path):
    sources = {"sensor:nir.v1": {"sample_ids": ["a", "b"], "rows": [[1.0, 2.0], [3.0, 4.0]],
                                 "feature_names": ["f0", "f1"]}}
    operators = {"model:nir.v1": {"type": "n4m:models.regularized.ridge"}}
    default = prepare_octave(Path("octave"), tmp_path, "default", sources, operators, None)
    assert default["manifest"] == OCTAVE_MANIFEST
    assert all(port["kind"] != "data" for port in OCTAVE_MANIFEST["output_ports"])
    declared = prepare_octave(Path("octave"), tmp_path, "declared", sources, operators, None,
                              data_output_port="x_transformed")
    config = json.loads(Path(declared["config"]).read_text())
    assert config["manifest"] == config["trusted_manifest"] == declared["manifest"]
    assert declared["manifest"]["output_ports"][-1] == {
        "name": "x_transformed", "kind": "data", "representation": "tabular_numeric",
        "cardinality": "one", "description": ""}


def test_named_inputs_and_typed_data_port_share_one_controller_config(tmp_path):
    nan = float("nan")
    sources = {"sensor:nir.v1": {"sample_ids": ["a", "b"], "rows": [[1.0, nan], [3.0, 4.0]],
                                 "feature_names": ["f0", "f1"]}}
    operators = {"model:nir.v1": {"type": "n4m:models.regularized.weighted_pls"}}
    targets = {"sample_ids": ["b", "a"], "values": [[1.0, 2.0], [3.0, 4.0]]}
    with pytest.raises(AssertionError, match="explicitly enabled missing values"):
        prepare_octave(Path("octave"), tmp_path, "refused", sources, operators, targets,
                       target_names=("y0", "y1"))
    prepared = prepare_octave(Path("octave"), tmp_path, "named", sources, operators, targets,
                              data_output_port="x_transformed", target_names=("y0", "y1"),
                              allow_training_rows=True, fit_inputs={"sample_weight": [0.25, 2.0]},
                              allow_missing_features=True)
    config = json.loads(Path(prepared["config"]).read_text())
    assert config["manifest"] == config["trusted_manifest"] == prepared["manifest"]
    assert prepared["manifest"]["output_ports"][-1]["name"] == "x_transformed"
    assert config["target_names"] == ["y0", "y1"] and config["targets"]["values"]["shape"] == [2, 2]
    assert config["allow_training_rows"] is True and config["allow_missing_features"] is True
    weights = config["fit_inputs"]["sample_weight"]
    assert weights["shape"] == [1, 2]
    workdir = Path(prepared["config"]).parent
    assert struct.unpack("<2d", (workdir / weights["file"]).read_bytes()) == (0.25, 2.0)
    source_bytes = (workdir / config["sources"]["sensor:nir.v1"]["rows"]["file"]).read_bytes()
    assert math.isnan(struct.unpack("<4d", source_bytes)[1])
    with pytest.raises(AssertionError, match="Target names must be nonempty and unique"):
        prepare_octave(Path("octave"), tmp_path, "duplicate", sources, operators, targets,
                       target_names=("y", "y"))


def test_typed_data_output_is_decoded_exactly_and_refuses_misalignment(tmp_path):
    rows = [[-0.0, 5e-324, 0.1], [1 / 3, 2**53 + 1, -1.7976931348623157e308]]
    raw = struct.pack("<6d", *(v for row in rows for v in row))
    (tmp_path / "data-4.f64").write_bytes(raw)
    handle = {"handle": 4, "kind": "data", "owner_controller": CONTROLLER}
    typed = {"output": {"output_id": "output:model:nir.v1:x_transformed", "node_id": "model:nir.v1",
                        "port_name": "x_transformed", "phase": "PREDICT",
                        "representation": "tabular_numeric", "sample_ids": ["b", "a"]},
             "handle": handle}
    exported = {"operation": "exported", "node_id": "model:nir.v1", "port": "x_transformed",
                "phase": "PREDICT", "sample_ids": ["b", "a"], "encoding": BINARY64_ROWS,
                "file": "data-4.f64", "shape": [2, 3], "sha256": hashlib.sha256(raw).hexdigest()}
    worker = OctaveWorker.__new__(OctaveWorker)
    worker.prepared = {"workdir": str(tmp_path)}
    frames = []

    def frame(kind, **payload):
        # Replace only the external worker's reply; the decoder and checks are real.
        frames.append((kind, payload))
        return {"type": "data_output", "schema_version": 1, "result": copy.deepcopy(exported)}

    worker.frame = frame
    output = worker.data_output(typed)
    assert frames == [("data_output", {"task": {"operation": "export", "handle": handle}})]
    assert output["sample_ids"] == ["b", "a"] and output["shape"] == [2, 3]
    assert [struct.pack("<d", v) for row in output["values"] for v in row] == \
        [struct.pack("<d", v) for row in rows for v in row]
    for field, value, message in [("sample_ids", ["a", "b"], "differs from the DAG typed output"),
                                  ("phase", "REFIT", "differs from the DAG typed output"),
                                  ("sha256", "0" * 64, "SHA-256 mismatch")]:
        exported[field], original = value, exported[field]
        with pytest.raises(AssertionError, match=message):
            worker.data_output(typed)
        exported[field] = original
    with pytest.raises(AssertionError, match="not an Octave Methods data handle"):
        worker.data_output({**typed, "handle": {**handle, "kind": "model"}})


def dag_phase_inputs(dag_ml, node, source, names, fit_ids, fit_rows, fit_y, query_ids, query_rows,
                     target_names=("y",)):
    """One materialized DAG model node, its training envelope and a target-free cohort."""
    from dag_ml import _dag_ml as native

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    def relations(ids, labeled):
        return {"records": [{"observation_id": f"obs:{sid}", "sample_id": sid,
                             "target_id": f"target:{sid}" if labeled else None, "group_id": None,
                             "origin_sample_id": None, "source_id": source, "is_augmented": False}
                            for sid in ids]}

    table = "tabular_numeric"
    step = {"source_id": None, "adapter_id": None, "input_representation": table,
            "output_representation": table, "fit_scope": "stateless", "requires_user_choice": False}
    plan = {"id": "octave-transform-materialized", "output_representation": table, "issues": [],
            "steps": [{**step, "kind": "materialize", "source_id": source, "input_representation": None,
                       "metadata": {"output": "src:x"}},
                      {**step, "kind": "join", "metadata": {"inputs": ["src:x"], "output": "port:X"}}]}
    training_relations = relations(fit_ids, True)
    envelope = {
        "schema_version": 1,
        "schema_fingerprint": digest({"source_id": source, "representation": table, "feature_names": names}),
        "plan_fingerprint": digest(plan),
        "relation_fingerprint": native.sample_relation_set_fingerprint_json(
            json.dumps(training_relations, sort_keys=True, separators=(",", ":"))),
        "plan": plan, "output_representation": table, "coordinator_relations": training_relations,
        "metadata": {}, "data_content_fingerprint": digest({"sample_ids": fit_ids, "rows": fit_rows}),
        "target_content_fingerprint": digest({"sample_ids": fit_ids, "y": fit_y}),
    }
    dsl = {
        "id": "dsl:octave-transform", "campaign_id": "campaign:octave-transform", "root_seed": 7,
        "input": {"name": "x", "representation": table},
        "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": True,
                           "allow_observation_split_with_shared_target": False,
                           "require_group_ids": False, "unsafe_flags": []},
        "data_bindings": [{
            "node_id": node, "input_name": "x", "request_id": plan["id"],
            "schema_fingerprint": envelope["schema_fingerprint"],
            "plan_fingerprint": envelope["plan_fingerprint"],
            "relation_fingerprint": envelope["relation_fingerprint"],
            "output_representation": table, "feature_set_id": "x", "source_ids": [source],
            "require_relations": True,
            "view_policy": {"fit_partition": "fold_train", "predict_partition": "fold_validation",
                            "include_augmented_train": False, "include_augmented_validation": False,
                            "include_excluded": False, "require_sample_ids": True},
            "metadata": {}}],
        # The recipe holds every step parameter; the node forwards none.
        "steps": [{"kind": "model", "id": node, "operator": None, "params": {}}],
    }
    query_hash = digest({"sample_ids": query_ids, "rows": query_rows})
    predict_envelope = dag_ml.attach_predict_cohort_to_envelope(
        {**envelope, "data_content_fingerprint": query_hash, "target_content_fingerprint": None},
        {"role": "inference", "target_names": list(target_names), "data_content_fingerprint": query_hash,
         "target_content_fingerprint": None, "relations": relations(query_ids, False)})
    return dsl, envelope, predict_envelope


def test_real_dag_refit_and_cold_replay_return_typed_methods_transform_output(octave_methods):
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source, port = "model:nir.v1", "sensor:nir.v1", "x_transformed"
    operator = {"type": "N4mRolePipeline", "steps": [
        {"methodId": "preprocessing.scatter.snv", "params": {}},
        {"methodId": "models.regularized.ridge", "params": {"alpha": 0.125}}]}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, rows[:30], y[:30], heldout_ids, rows[30:])
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": port, "representation": "tabular_numeric"}]
    training = prepare_octave(octave, work, "transform-refit",
                              {source: {"sample_ids": fit_ids, "rows": rows[:30], "feature_names": names}},
                              {node: operator}, {"sample_ids": fit_ids, "values": y[:30]},
                              data_output_port=port)
    with OctaveWorker(training) as worker:
        # The plan refuses a data port that the controller manifest does not implement.
        with pytest.raises(Exception, match="is not supported by controller"):
            dag_ml.execute_phase_in_process(
                dsl, envelope, [OCTAVE_MANIFEST], worker.operator, "REFIT",
                training_sample_ids=fit_ids, package_id="package:octave-transform")
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [training["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id="package:octave-transform",
            artifact_callback=worker.artifact))
        (typed_fit,) = result["data_outputs"]
        fitted = worker.data_output(typed_fit)
        worker.release_data(typed_fit["handle"])
        with pytest.raises(RuntimeError, match="released Methods data handle"):
            worker.release_data(typed_fit["handle"])
    assert worker.refit_tasks[0]["terminal_data_outputs"] == [port]
    assert typed_fit["output"] == {"output_id": f"output:{node}:{port}", "node_id": node,
                                   "port_name": port, "phase": "REFIT",
                                   "representation": "tabular_numeric", "sample_ids": fit_ids}
    package = result["initial_full_refit_package"]
    (prediction_binding,) = package["outputs"]
    (data_binding,) = package["data_outputs"]
    assert data_binding["output_id"] == typed_fit["output"]["output_id"]

    # Cold replay in a fresh worker without targets; physical rows are reversed.
    replay = prepare_octave(octave, work, "transform-replay",
                            {source: {"sample_ids": heldout_ids[::-1], "rows": rows[30:][::-1],
                                      "feature_names": names}},
                            {node: operator}, None, data_output_port=port)
    with OctaveWorker(replay) as worker:
        replayed = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {},
            [prediction_binding["output_id"], data_binding["output_id"]],
            "run:octave-transform:holdout", artifact_callback=worker.artifact)
        (typed,) = replayed["data_outputs"]
        applied = worker.data_output(typed)
        worker.release_data(typed["handle"])
        calls = [call["operation"] for call in worker.calls]
        assert not worker.hydrated
    assert calls == ["hydrate", "PREDICT", "release"]
    assert not any(row["operation"] == "fit" for row in audit(replay))
    assert replayed["replay_outcome"]["data_outputs"] == [typed["output"]]
    (block,) = replayed["replay_outcome"]["outputs"]
    assert block["prediction"]["target_names"] == ["y"]
    assert typed["output"]["phase"] == "PREDICT"
    assert typed["output"]["sample_ids"] == block["prediction"]["sample_ids"]
    assert sorted(applied["sample_ids"]) == sorted(heldout_ids) and applied["shape"] == [10, 12]
    assert fitted["sample_ids"] == fit_ids and fitted["shape"] == [30, 12]

    # Prediction-only replay of the same package by a worker whose manifest has no
    # Data port: the unselected port is neither requested, computed nor retained.
    plain = prepare_octave(octave, work, "transform-replay-prediction",
                           {source: {"sample_ids": heldout_ids[::-1], "rows": rows[30:][::-1],
                                     "feature_names": names}},
                           {node: operator}, None)
    assert not any(port["kind"] == "data" for port in plain["manifest"]["output_ports"])
    with OctaveWorker(plain) as worker:
        tasks = []
        def recording_operator(node_task):
            tasks.append(copy.deepcopy(node_task))
            return worker.operator(node_task)
        prediction_only = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, recording_operator, {}, [prediction_binding["output_id"]],
            "run:octave-transform:prediction-only", artifact_callback=worker.artifact)
        calls = [call["operation"] for call in worker.calls]
    assert calls == ["hydrate", "PREDICT", "release"]
    assert [task.get("terminal_data_outputs", []) for task in tasks] == [[]]
    assert "data_outputs" not in prediction_only
    assert "data_outputs" not in prediction_only["replay_outcome"]
    assert not any(row["operation"] in ("fit", "data_output", "data_release") for row in audit(plain))
    (plain_block,) = prediction_only["replay_outcome"]["outputs"]
    assert plain_block["prediction"]["sample_ids"] == block["prediction"]["sample_ids"]
    assert [struct.pack("<d", v) for row in plain_block["prediction"]["values"] for v in row] == \
        [struct.pack("<d", v) for row in block["prediction"]["values"] for v in row]

    by_id = dict(zip(ids, rows, strict=True))
    for output in (fitted, applied):
        for sample, values in zip(output["sample_ids"], output["values"], strict=True):
            # Methods SNV: centred rows proportional to their own centred input row.
            source_row = by_id[sample]
            centred = [v - sum(source_row) / len(source_row) for v in source_row]
            dot = sum(a * b for a, b in zip(values, centred, strict=True))
            norms = math.sqrt(sum(a * a for a in values) * sum(b * b for b in centred))
            assert abs(sum(values) / len(values)) < 1e-12 and dot / norms > 1 - 1e-12


def test_real_external_parameter_row_input_reaches_epo_by_sample_id_through_cold_replay(octave_methods):
    """EPO with a measured D (Methods ABI 2.28): fit and held-out D are joined by sample ID."""
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    fit_ids, heldout_ids = ids[:30], ids[30:]
    generator = random.Random(20261205)
    d = {sample: generator.gauss(0.0, 1.0) for sample in ids}
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source, port = "model:nir.v1", "sensor:nir.v1", "x_transformed"
    operator = {"type": "N4mRolePipeline", "steps": [
        {"methodId": "preprocessing.orthogonalization.epo", "params": {"scale": True}},
        {"methodId": "models.regularized.ridge", "params": {"alpha": 0.125}}]}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, rows[:30], y[:30], heldout_ids, rows[30:])
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": port, "representation": "tabular_numeric"}]
    # The row input lists every sample in reverse order: alignment is by ID, never position.
    row_inputs = {"external_parameter": {"sample_ids": ids[::-1], "values": [d[s] for s in ids[::-1]]}}
    training = prepare_octave(octave, work, "epo-refit",
                              {source: {"sample_ids": fit_ids, "rows": rows[:30], "feature_names": names}},
                              {node: operator}, {"sample_ids": fit_ids, "values": y[:30]},
                              data_output_port=port, row_inputs=row_inputs)
    with OctaveWorker(training) as worker:
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [training["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id="package:octave-epo",
            artifact_callback=worker.artifact))
        (typed_fit,) = result["data_outputs"]
        fitted = worker.data_output(typed_fit)
    (fit_record,) = [row for row in audit(training) if row["operation"] == "fit"]
    assert "external_parameter_sha256" in fit_record
    package = result["initial_full_refit_package"]
    (prediction_binding,) = package["outputs"]
    (data_binding,) = package["data_outputs"]

    def replay(label, row_ids):
        prepared = prepare_octave(
            octave, work, label, {source: {"sample_ids": heldout_ids[::-1], "rows": rows[30:][::-1],
                                           "feature_names": names}},
            {node: operator}, None, data_output_port=port,
            row_inputs={"external_parameter": {"sample_ids": row_ids, "values": [d[s] for s in row_ids]}})
        with OctaveWorker(prepared) as worker:
            replayed = dag_ml.replay_initial_full_refit_in_process(
                package, predict_envelope, worker.operator, {},
                [prediction_binding["output_id"], data_binding["output_id"]],
                f"run:octave-epo:{label}", artifact_callback=worker.artifact)
            (typed,) = replayed["data_outputs"]
            return worker.data_output(typed)

    applied = replay("epo-replay", heldout_ids)
    # A held-out sample without its measured D is refused, never filled or reordered.
    with pytest.raises(Exception, match="external_parameter has no value for some sample IDs"):
        replay("epo-replay-missing", heldout_ids[1:])

    # Methods EPO with scale: B = sum(dc * xc) / sum(dc^2) over the fit rows; out = x - dc * B.
    by_id = dict(zip(ids, rows, strict=True))
    d_mean = sum(d[s] for s in fit_ids) / len(fit_ids)
    means = [sum(by_id[s][j] for s in fit_ids) / len(fit_ids) for j in range(12)]
    dd = sum((d[s] - d_mean) ** 2 for s in fit_ids)
    B = [sum((d[s] - d_mean) * (by_id[s][j] - means[j]) for s in fit_ids) / dd for j in range(12)]
    assert fitted["sample_ids"] == fit_ids and sorted(applied["sample_ids"]) == sorted(heldout_ids)
    for output in (fitted, applied):
        for sample, values in zip(output["sample_ids"], output["values"], strict=True):
            expected = [x - (d[sample] - d_mean) * b for x, b in zip(by_id[sample], B, strict=True)]
            assert values == pytest.approx(expected, rel=1e-9, abs=1e-9 * max(map(abs, expected)))


def test_row_inputs_are_closed_and_keyed_by_unique_sample_ids(tmp_path):
    source = {"s": {"sample_ids": ["a", "b"], "rows": [[1.0, 2.0], [3.0, 4.0]], "feature_names": ["f0", "f1"]}}
    operator = {"m": {"type": "N4mRolePipeline", "steps": []}}
    for label, row_inputs in [("other", {"axis": {"sample_ids": ["a"], "values": [1.0]}}),
                              ("dup", {"external_parameter": {"sample_ids": ["a", "a"], "values": [1.0, 2.0]}}),
                              ("len", {"external_parameter": {"sample_ids": ["a", "b"], "values": [1.0]}})]:
        with pytest.raises(AssertionError):
            prepare_octave(Path("octave"), tmp_path, label, source, operator, None, row_inputs=row_inputs)
    prepared = prepare_octave(Path("octave"), tmp_path, "ok", source, operator, None,
                              row_inputs={"external_parameter": {"sample_ids": ["b", "a"], "values": [0.5, -0.0]}})
    config = json.loads(Path(prepared["config"]).read_text())
    entry = config["row_inputs"]["external_parameter"]
    assert entry["sample_ids"] == ["b", "a"] and entry["values"]["shape"] == [2, 1]
    assert entry["values"]["sha256"] == binary64_digest([[0.5], [-0.0]])


FOLD_SELECTOR = {"type": "N4mRolePipeline", "steps": [
    {"methodId": "selection.bve", "params": {"n_components": 2, "n_steps": 4, "cv": 3}},
    {"methodId": "models.regularized.ridge", "params": {"alpha": 0.125}}]}


def fold_selector_oracle(octave, work, fit_rows, y, heldout_rows, variants):
    """Held-out predictions of direct public `n4m.RolePipeline` fits, one per fold variant.

    A variant is a fold vector aligned with `fit_rows`, or None for no `fold_ids` input.
    """
    import subprocess

    work.mkdir(parents=True, exist_ok=True)
    binary64_rows(work, "x.f64", fit_rows, len(fit_rows), len(fit_rows[0]))
    binary64_rows(work, "y.f64", y, len(y), 1)
    binary64_rows(work, "q.f64", heldout_rows, len(heldout_rows), len(heldout_rows[0]))
    width, n, m = len(fit_rows[0]), len(fit_rows), len(heldout_rows)
    script = ["addpath(getenv('DAG_ML_OCTAVE_METHODS_PATH'));",
              ("steps = {struct('method_id', 'selection.bve', 'params', "
               "struct('n_components', 2, 'n_steps', 4, 'cv', 3)), "
               "struct('method_id', 'models.regularized.ridge', 'params', struct('alpha', 0.125))};"),
              f"fid = fopen('x.f64'); X = fread(fid, [{width} {n}], 'double')'; fclose(fid);",
              f"fid = fopen('y.f64'); y = fread(fid, [1 {n}], 'double')'; fclose(fid);",
              f"fid = fopen('q.f64'); Q = fread(fid, [{width} {m}], 'double')'; fclose(fid);"]
    for k, folds in enumerate(variants):
        aux = "struct()" if folds is None else f"struct('fold_ids', int64([{' '.join(map(str, folds))}]'))"
        script.append(f"model = n4m.RolePipeline(steps); model.fit(X, y, {aux}); "
                      f"fid = fopen('p-{k}.f64', 'w'); fwrite(fid, model.predict(Q)', 'double'); "
                      "fclose(fid); model.close();")
    (work / "oracle.m").write_text("\n".join(script) + "\n")
    subprocess.run([str(octave), "--quiet", "--no-gui", "--no-init-file", "--eval", "oracle"],
                   cwd=work, check=True, capture_output=True, text=True, timeout=300)
    return [list(struct.unpack(f"<{m}d", (work / f"p-{k}.f64").read_bytes())) for k in range(len(variants))]


def test_real_fold_ids_reach_each_fold_aware_selector_fit_by_sample_id_never_inference(octave_methods):
    """The calibration fold vector is a fit-only row input joined to each fit's rows by sample ID."""
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    by_id = dict(zip(ids, rows, strict=True))
    y_by_id = dict(zip(ids, y, strict=True))
    shuffled = random.Random(20261205).sample(ids, len(ids))
    fit_ids, heldout_ids = shuffled[:30], shuffled[30:]
    # A non-default fold vector: a seeded shuffle of balanced folds, neither the native contiguous
    # plan of the fit order nor of the declaration order; each fit (each half) covers 3 folds.
    balanced = [i % 3 for i in range(len(fit_ids))]
    random.Random(20261206).shuffle(balanced)
    fold = dict(zip(fit_ids, balanced, strict=True))
    declared = sorted(fit_ids, reverse=True)  # the declaration order differs from the fit order
    row_inputs = {"fold_ids": {"sample_ids": declared, "values": [fold[s] for s in declared]}}
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source = "model:nir.v1", "sensor:nir.v1"
    fit_rows, fit_y = [by_id[s] for s in fit_ids], [y_by_id[s] for s in fit_ids]
    heldout_rows = [by_id[s] for s in heldout_ids]
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, fit_rows, fit_y, heldout_ids, heldout_rows)
    dsl["steps"][0]["operator"] = FOLD_SELECTOR
    # Source rows and targets in reversed physical order: the controller joins them by identity.
    sources = {source: {"sample_ids": fit_ids[::-1], "rows": fit_rows[::-1], "feature_names": names}}
    targets = {"sample_ids": fit_ids[::-1], "values": fit_y[::-1]}
    training = prepare_octave(octave, work, "fold-refit", sources, {node: FOLD_SELECTOR}, targets,
                              row_inputs=row_inputs)
    halves = [fit_ids[:15], fit_ids[15:]]
    assert all({fold[s] for s in half} == {0, 1, 2} for half in halves)
    assert [fold[s] for s in halves[0]] != [fold[s] for s in halves[1]]
    assert balanced != [min(i // 10, 2) for i in range(30)]
    with OctaveWorker(training) as worker:
        for index in range(2):
            train, valid = halves[index], halves[1 - index]
            out = worker.operator(model_task(train, "FIT_CV", f"fold:{index}", valid))
            assert out["predictions"][0]["sample_ids"] == valid
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [training["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id="package:octave-fold-selector",
            artifact_callback=worker.artifact))
    fits = [row for row in audit(training) if row["operation"] == "fit"]
    assert [row["sample_ids"] for row in fits[:2]] == halves and sorted(fits[2]["sample_ids"]) == sorted(fit_ids)
    for record in fits:
        # Each fit received the fold values of its own rows, in its own (DAG) row order.
        assert record["fold_ids_sha256"] == binary64_digest([[float(fold[s])] for s in record["sample_ids"]])
    refit_order = fits[2]["sample_ids"]
    package = result["initial_full_refit_package"]
    (prediction_binding,) = package["outputs"]

    # A fitting row without its fold value is refused, never filled or taken by position.
    partial = {"fold_ids": {"sample_ids": declared[1:], "values": [fold[s] for s in declared[1:]]}}
    missing = prepare_octave(octave, work, "fold-missing", sources, {node: FOLD_SELECTOR}, targets,
                             row_inputs=partial)
    with OctaveWorker(missing) as worker, pytest.raises(Exception, match="fold_ids has no value for some sample IDs"):
        worker.operator(model_task(fit_ids))
    assert not any(row["operation"] == "fit" for row in audit(missing))

    # A replay worker never receives the fit-only fold vector; it predicts without it.
    with pytest.raises(AssertionError, match="fold_ids is a fit input"):
        prepare_octave(octave, work, "fold-replay-refused", sources, {node: FOLD_SELECTOR}, None,
                       row_inputs=row_inputs)
    replay = prepare_octave(octave, work, "fold-replay",
                            {source: {"sample_ids": heldout_ids[::-1], "rows": heldout_rows[::-1],
                                      "feature_names": names}}, {node: FOLD_SELECTOR}, None)
    with OctaveWorker(replay) as worker:
        replayed = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {}, [prediction_binding["output_id"]],
            "run:octave-fold-selector:holdout", artifact_callback=worker.artifact)
    assert not any(row["operation"] == "fit" for row in audit(replay))
    (block,) = replayed["replay_outcome"]["outputs"]
    predicted = dict(zip(block["prediction"]["sample_ids"], (row[0] for row in block["prediction"]["values"]),
                         strict=True))
    assert sorted(predicted) == sorted(heldout_ids)

    # Oracle: direct fits on the REFIT rows with the ID-joined vector, the vector taken by position
    # of its declaration (the defect a positional join would have), and no fold vector.
    refit_rows = [by_id[s] for s in refit_order]
    variants = [[fold[s] for s in refit_order], [fold[s] for s in declared], None]
    joined, positional, absent = fold_selector_oracle(
        octave, work / "fold-oracle", refit_rows, [y_by_id[s] for s in refit_order], heldout_rows, variants)
    observed = [predicted[s] for s in heldout_ids]
    assert [struct.pack("<d", v) for v in observed] == [struct.pack("<d", v) for v in joined]
    # The case discriminates: a positional or dropped fold vector changes the predictions.
    assert joined != positional and joined != absent


def test_fold_ids_row_input_is_integral_fit_only_and_unambiguous(tmp_path):
    source = {"s": {"sample_ids": ["a", "b"], "rows": [[1.0, 2.0], [3.0, 4.0]], "feature_names": ["f0", "f1"]}}
    operator = {"m": {"type": "N4mRolePipeline", "steps": []}}
    targets = {"sample_ids": ["a", "b"], "values": [[1.0], [2.0]]}
    for label, row_inputs, fit in [
            ("float", {"fold_ids": {"sample_ids": ["a", "b"], "values": [0, 1.5]}}, targets),
            ("bool", {"fold_ids": {"sample_ids": ["a", "b"], "values": [0, True]}}, targets),
            ("dup", {"fold_ids": {"sample_ids": ["a", "a"], "values": [0, 1]}}, targets),
            ("replay", {"fold_ids": {"sample_ids": ["a", "b"], "values": [0, 1]}}, None)]:
        with pytest.raises(AssertionError):
            prepare_octave(Path("octave"), tmp_path, label, source, operator, fit, row_inputs=row_inputs)
    with pytest.raises(AssertionError, match="Unsupported additional fit input"):
        prepare_octave(Path("octave"), tmp_path, "fit-input", source, operator, targets,
                       fit_inputs={"fold_ids": [0, 1]})
    prepared = prepare_octave(Path("octave"), tmp_path, "ok", source, operator, targets,
                              row_inputs={"fold_ids": {"sample_ids": ["b", "a"], "values": [1, 0]},
                                          "external_parameter": {"sample_ids": ["a", "b"], "values": [0.5, 2.0]}})
    config = json.loads(Path(prepared["config"]).read_text())
    entry = config["row_inputs"]["fold_ids"]
    assert entry["sample_ids"] == ["b", "a"] and entry["values"]["sha256"] == binary64_digest([[1.0], [0.0]])
    assert set(config["row_inputs"]) == {"fold_ids", "external_parameter"}


def test_real_dag_refit_returns_the_methods_calibration_keep_mask_by_fit_sample_id(octave_methods):
    """REFIT of [sample filter, Ridge] returns the Methods fit keep mask (ABI 2.27) of its own fit rows."""
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    # Planted target outliers among the fit rows; the held-out rows never reach the fit.
    y = [list(value) for value in y]
    y[4], y[17] = [80.0], [-90.0]
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source, port = "model:nir.v1", "sensor:nir.v1", "calibration_keep_mask"
    operator = {"type": "N4mRolePipeline", "steps": [
        {"methodId": "filters.y_outlier", "params": {}},
        {"methodId": "models.regularized.ridge", "params": {"alpha": 0.125}}]}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, rows[:30], y[:30], heldout_ids, rows[30:])
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": port, "representation": "tabular_numeric"}]
    # Physical source and target rows in reversed order: the mask follows the fit sample IDs.
    training = prepare_octave(octave, work, "keep-mask-refit",
                              {source: {"sample_ids": fit_ids[::-1], "rows": rows[:30][::-1],
                                        "feature_names": names}},
                              {node: operator}, {"sample_ids": fit_ids[::-1], "values": y[:30][::-1]},
                              data_output_port=port)
    with OctaveWorker(training) as worker:
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [training["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id="package:octave-keep-mask",
            artifact_callback=worker.artifact))
        (typed_fit,) = result["data_outputs"]
        mask = worker.data_output(typed_fit)
        worker.release_data(typed_fit["handle"])
    assert typed_fit["output"]["phase"] == "REFIT" and typed_fit["output"]["port_name"] == port
    assert mask["shape"] == [30, 1] and sorted(mask["sample_ids"]) == sorted(fit_ids)
    kept = {sample: row[0] for sample, row in zip(mask["sample_ids"], mask["values"], strict=True)}
    assert set(kept.values()) <= {0.0, 1.0}
    assert kept["sample:04"] == 0.0 and kept["sample:17"] == 0.0
    assert sum(kept.values()) >= 26 and not set(kept) & set(heldout_ids)
    # The filter keeps no N4ME state: the package holds the Ridge state only and replays.
    package = result["initial_full_refit_package"]
    (prediction_binding,) = package["outputs"]
    (data_binding,) = package["data_outputs"]
    replay = prepare_octave(octave, work, "keep-mask-replay",
                            {source: {"sample_ids": heldout_ids, "rows": rows[30:],
                                      "feature_names": names}},
                            {node: operator}, None, data_output_port=port)
    with OctaveWorker(replay) as worker:
        replayed = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {}, [prediction_binding["output_id"]],
            "run:octave-keep-mask:holdout", artifact_callback=worker.artifact)
        (block,) = replayed["replay_outcome"]["outputs"]
        assert sorted(block["prediction"]["sample_ids"]) == sorted(heldout_ids)
        # The keep mask is a fact of the REFIT fit: a hydrated state has none to replay.
        with pytest.raises(Exception, match="fact of a REFIT fit"):
            dag_ml.replay_initial_full_refit_in_process(
                package, predict_envelope, worker.operator, {},
                [prediction_binding["output_id"], data_binding["output_id"]],
                "run:octave-keep-mask:refused", artifact_callback=worker.artifact)


def test_real_dag_refit_of_a_sample_filter_recipe_publishes_only_its_keep_mask(octave_methods):
    """A recipe of sample filters only (no estimator): packaged REFIT publishes the Methods keep mask."""
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    y = [list(value) for value in y]
    y[4], y[17] = [80.0], [-90.0]
    nan = float("nan")
    rows = [list(row) for row in rows]
    rows[5][3] = nan  # a missing value reaches the filter unchanged; y_outlier keeps the row
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source, port = "model:nir.v1", "sensor:nir.v1", "calibration_keep_mask"
    fingerprint_rows = [[None if math.isnan(v) else v for v in row] for row in rows]
    flt = {"methodId": "filters.y_outlier", "params": {}}

    def refit(label, steps, fit_rows, allow_missing):
        operator = {"type": "N4mRolePipeline", "steps": steps}
        dsl, envelope, predict_envelope = dag_phase_inputs(
            dag_ml, node, source, names, fit_ids, fingerprint_rows[:30], y[:30], heldout_ids,
            fingerprint_rows[30:])
        dsl["steps"][0]["operator"] = operator
        dsl["steps"][0]["data_output_ports"] = [{"name": port, "representation": "tabular_numeric"}]
        prepared = prepare_octave(octave, work, label,
                                  {source: {"sample_ids": fit_ids[::-1], "rows": fit_rows[::-1],
                                            "feature_names": names}},
                                  {node: operator}, {"sample_ids": fit_ids[::-1], "values": y[:30][::-1]},
                                  data_output_port=port, allow_missing_features=allow_missing)
        with OctaveWorker(prepared) as worker:
            result = json.loads(dag_ml.execute_phase_in_process(
                dsl, envelope, [prepared["manifest"]], worker.operator, "REFIT",
                training_sample_ids=fit_ids, package_id=f"package:{label}",
                artifact_callback=worker.artifact))
            (typed,) = result["data_outputs"]
            mask = worker.data_output(typed)
            worker.release_data(typed["handle"])
        kept = {sid: row[0] for sid, row in zip(mask["sample_ids"], mask["values"], strict=True)}
        return result, prepared, kept, operator, predict_envelope

    result, prepared, kept, operator, predict_envelope = refit("fit-only", [flt], rows[:30], True)
    assert sorted(kept) == sorted(fit_ids) and set(kept.values()) <= {0.0, 1.0}
    assert kept["sample:04"] == kept["sample:17"] == 0.0 and kept["sample:05"] == 1.0
    (record,) = [row for row in audit(prepared) if row["operation"] == "data_output"]
    assert record["retained_sample_ids"] == [sid for sid in fit_ids if kept[sid] == 1.0]
    # No estimator: no prediction block, and the package records a stateless retention record.
    (node_result,) = result["node_results"] if isinstance(result["node_results"], list) else \
        list(result["node_results"].values())
    assert not node_result.get("predictions")
    package = result["initial_full_refit_package"]
    (data_binding,) = package["data_outputs"]
    replay = prepare_octave(octave, work, "fit-only-replay",
                            {source: {"sample_ids": heldout_ids, "rows": rows[30:], "feature_names": names}},
                            {node: operator}, None, data_output_port=port)
    with OctaveWorker(replay) as worker, pytest.raises(Exception, match="no state to replay"):
        dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {}, [data_binding["output_id"]],
            "run:octave-retention:refused", artifact_callback=worker.artifact)
    # Control only: on finite rows the same filter in front of a Ridge keeps the same rows.
    finite = [list(row) for row in rows[:30]]
    finite[5][3] = 0.0
    _, _, alone, _, _ = refit("finite-fit-only", [flt], finite, False)
    _, _, control, _, _ = refit("finite-ridge-control",
                                [flt, {"methodId": "models.regularized.ridge", "params": {"alpha": 0.125}}],
                                finite, False)
    assert alone == control == kept
    # A retention recipe without the keep-mask port has no result and is refused at start.
    sources = {source: {"sample_ids": fit_ids, "rows": finite, "feature_names": names}}
    undeclared = prepare_octave(octave, work, "fit-only-undeclared", sources,
                                {node: {"type": "N4mRolePipeline", "steps": [flt]}},
                                {"sample_ids": fit_ids, "values": y[:30]})
    with pytest.raises(AssertionError, match="calibration_keep_mask data port"):
        with OctaveWorker(undeclared):
            pass


def named_target_case():
    ids, rows, _ = exact_input_case()
    generator = random.Random(20261205)
    y = [[sum(row[:3]) + generator.gauss(0.0, 0.1), row[4] - row[5]] for row in rows]
    weights = [0.25 + generator.random() * 4.0 for _ in ids]
    return ids, rows, y, weights


def test_real_named_targets_and_id_aligned_weights_keep_typed_output_selection(octave_methods):
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y, weights = named_target_case()
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source, port, target_names = "model:nir.v1", "sensor:nir.v1", "x_transformed", ("y0", "y1")
    operator = {"type": "N4mRolePipeline", "steps": [
        {"methodId": "preprocessing.scatter.snv", "params": {}},
        {"methodId": "models.regularized.weighted_pls", "params": {"n_components": 2}}]}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, rows[:30], y[:30], heldout_ids, rows[30:],
        target_names=target_names)
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": port, "representation": "tabular_numeric"}]
    training_source = {source: {"sample_ids": fit_ids, "rows": rows[:30], "feature_names": names}}

    def refit(label, order):
        # Calibration rows and weights arrive in ``order``; the adapter aligns them by sample ID.
        targets = {"sample_ids": [fit_ids[i] for i in order], "values": [y[i] for i in order]}
        prepared = prepare_octave(octave, work, label, training_source, {node: operator}, targets,
                                  data_output_port=port, target_names=target_names,
                                  fit_inputs={"sample_weight": [weights[i] for i in order]})
        with OctaveWorker(prepared) as worker:
            result = json.loads(dag_ml.execute_phase_in_process(
                dsl, envelope, [prepared["manifest"]], worker.operator, "REFIT",
                training_sample_ids=fit_ids, package_id="package:octave-named",
                artifact_callback=worker.artifact))
            (typed_fit,) = result["data_outputs"]
            fitted = worker.data_output(typed_fit)
            worker.release_data(typed_fit["handle"])
        (fit_row,) = [row for row in audit(prepared) if row["operation"] == "fit"]
        return result, fitted, fit_row

    result, fitted, fit_row = refit("named-refit", list(range(30)))
    permuted, permuted_fitted, permuted_row = refit("named-refit-permuted", list(range(29, -1, -1)))
    assert fit_row["sample_ids"] == permuted_row["sample_ids"] == fit_ids
    assert fit_row["sample_weight_sha256"] == permuted_row["sample_weight_sha256"]
    assert fit_row["y_sha256"] == permuted_row["y_sha256"]
    package = result["initial_full_refit_package"]
    assert package["package_fingerprint"] == permuted["initial_full_refit_package"]["package_fingerprint"]
    (prediction_binding,) = package["outputs"]
    (data_binding,) = package["data_outputs"]
    assert fitted["values"] == permuted_fitted["values"] and fitted["shape"] == [30, 12]

    replay_source = {source: {"sample_ids": heldout_ids[::-1], "rows": rows[30:][::-1],
                              "feature_names": names}}
    replays = {}
    for label, selected, port_declared in [
            ("prediction", [prediction_binding["output_id"]], False),
            ("typed", [data_binding["output_id"]], True),
            ("combined", [prediction_binding["output_id"], data_binding["output_id"]], True)]:
        prepared = prepare_octave(octave, work, f"named-replay-{label}", replay_source, {node: operator},
                                  None, data_output_port=port if port_declared else None,
                                  target_names=target_names)
        with OctaveWorker(prepared) as worker:
            replayed = dag_ml.replay_initial_full_refit_in_process(
                package, predict_envelope, worker.operator, {}, selected,
                f"run:octave-named:{label}", artifact_callback=worker.artifact)
            applied = None
            if "data_outputs" in replayed:
                (typed,) = replayed["data_outputs"]
                applied = worker.data_output(typed)
                worker.release_data(typed["handle"])
        operations = [row["operation"] for row in audit(prepared)]
        assert "fit" not in operations
        assert ("data_output" in operations) == port_declared
        replays[label] = (replayed, applied)

    (prediction_only, _), (typed_only, typed_applied), (combined, combined_applied) = (
        replays[label] for label in ("prediction", "typed", "combined"))
    assert "data_outputs" not in prediction_only and typed_only["replay_outcome"]["outputs"] == []
    (block,) = prediction_only["replay_outcome"]["outputs"]
    assert block["prediction"]["target_names"] == list(target_names)
    assert sorted(block["prediction"]["sample_ids"]) == sorted(heldout_ids)
    assert all(len(row) == 2 for row in block["prediction"]["values"])
    (combined_block,) = combined["replay_outcome"]["outputs"]
    assert [struct.pack("<d", v) for row in combined_block["prediction"]["values"] for v in row] == \
        [struct.pack("<d", v) for row in block["prediction"]["values"] for v in row]
    assert typed_applied["values"] == combined_applied["values"] and typed_applied["shape"] == [10, 12]


def test_real_transient_training_rows_stay_opt_in_and_in_memory(octave_methods):
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source = "model:nir.v1", "sensor:nir.v1"
    operator = {"type": "N4mRolePipeline", "steps": [
        {"methodId": "models.pls.kernel", "params": {"n_components": 2}}]}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, rows[:30], y[:30], heldout_ids, rows[30:])
    dsl["steps"][0]["operator"] = operator
    sources = {source: {"sample_ids": fit_ids, "rows": rows[:30], "feature_names": names}}
    targets = {"sample_ids": fit_ids, "values": y[:30]}

    def refit(label, allow):
        prepared = prepare_octave(octave, work, label, sources, {node: operator}, targets,
                                  allow_training_rows=allow)
        with OctaveWorker(prepared) as worker:
            return prepared, json.loads(dag_ml.execute_phase_in_process(
                dsl, envelope, [prepared["manifest"]], worker.operator, "REFIT",
                training_sample_ids=fit_ids, package_id="package:octave-transient",
                artifact_callback=worker.artifact))

    # A state that retains training rows is exported only on explicit opt-in.
    with pytest.raises(Exception, match="state retains training rows"):
        refit("transient-refused", False)
    prepared, result = refit("transient-allowed", True)
    workdir = Path(prepared["config"]).parent
    package = result["initial_full_refit_package"]
    (payload,) = package["raw_artifact_payloads"].values()
    digest = hashlib.sha256(bytes(payload)).hexdigest()
    # The fitted state crossed the artifact callback in memory; the worker wrote no state file.
    assert not any(digest in path.name or path.suffix == ".json" and path.name != "config.json"
                   for path in workdir.rglob("*") if path.is_file())

    replay = prepare_octave(octave, work, "transient-replay",
                            {source: {"sample_ids": heldout_ids, "rows": rows[30:], "feature_names": names}},
                            {node: operator}, None)
    with OctaveWorker(replay) as worker:
        replayed = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {}, [package["outputs"][0]["output_id"]],
            "run:octave-transient:holdout", artifact_callback=worker.artifact)
    (block,) = replayed["replay_outcome"]["outputs"]
    assert sorted(block["prediction"]["sample_ids"]) == sorted(heldout_ids)
    assert not any(row["operation"] == "fit" for row in audit(replay))


def test_real_inline_json_rows_remain_accepted(octave_methods):
    octave, work = octave_methods
    ids, rows, y = exact_input_case()
    sources = {"sensor:nir.v1": {"sample_ids": ids, "rows": rows,
                                 "feature_names": [f"signal:{i}.v1" for i in range(12)]}}
    prepared = prepare_octave(octave, work, "inline-json", sources,
                              {"model:nir.v1": {"type": "n4m:models.regularized.ridge"}},
                              {"sample_ids": ids, "values": y})
    config_path = Path(prepared["config"])
    config = json.loads(config_path.read_text())
    config["sources"]["sensor:nir.v1"]["rows"] = rows
    config["targets"]["values"] = y
    config_path.write_text(json.dumps(config, allow_nan=False))
    with OctaveWorker(prepared) as worker:
        assert worker.operator(task(ids))["predictions"][0]["sample_ids"] == ids
    assert [row["sample_ids"] for row in audit(prepared) if row["operation"] == "fit"] == [ids]


def test_feature_axis_is_explicit_binary64_and_decoded_exactly(tmp_path):
    sources = {"sensor:nir.v1": {"sample_ids": ["a", "b"], "rows": [[1.0, 2.0], [3.0, 4.0]],
                                 "feature_names": ["f0", "f1"]}}
    operators = {"model:nir.v1": {"type": "n4m:models.regularized.ridge"}}
    targets = {"sample_ids": ["a", "b"], "values": [[1.0], [2.0]]}
    axis = [4000.0, 4400.000000000001]
    prepared = prepare_octave(Path("octave"), tmp_path, "axis", sources, operators, targets,
                              data_output_port="x_transformed",
                              feature_axis={"values": axis, "unit": "cm-1", "fit_input": True})
    config = json.loads(Path(prepared["config"]).read_text())
    assert prepared["feature_axis"] is True
    assert config["feature_axis"]["unit"] == "cm-1" and config["feature_axis"]["fit_input"] is True
    sidecar = Path(prepared["workdir"]) / config["feature_axis"]["values"]["file"]
    assert struct.unpack("<2d", sidecar.read_bytes()) == tuple(axis)
    for label, axis_value, refused_targets, message in [
            ("no-unit", {"values": axis, "fit_input": False}, targets, "explicit fit_input"),
            ("implicit", {"values": axis, "unit": "nm"}, targets, "explicit fit_input"),
            ("replay-fit", {"values": axis, "unit": "nm", "fit_input": True}, None, "replay never fits"),
            ("width", {"values": axis[:1], "unit": "nm", "fit_input": False}, targets, "column count")]:
        with pytest.raises(AssertionError, match=message):
            prepare_octave(Path("octave"), tmp_path, label, sources, operators, refused_targets,
                           feature_axis=axis_value)

    # The output axis is a second exact sidecar beside the values; no decimal JSON coordinates.
    rows = [[0.5, -1.25, 3.0], [2.0, 0.0, 1e-300]]
    out_axis = [4050.0, 5000.000000000001, 5900.0]
    raw, raw_axis = (struct.pack(f"<{len(v)}d", *v) for v in ([x for r in rows for x in r], out_axis))
    (tmp_path / "data-7.f64").write_bytes(raw)
    (tmp_path / "data-7-axis.f64").write_bytes(raw_axis)
    handle = {"handle": 7, "kind": "data", "owner_controller": CONTROLLER}
    typed = {"output": {"output_id": "output:model:nir.v1:x_transformed", "node_id": "model:nir.v1",
                        "port_name": "x_transformed", "phase": "PREDICT",
                        "representation": "tabular_numeric", "sample_ids": ["b", "a"]}, "handle": handle}
    steps = [{"step": 0, "method_id": "preprocessing.resampling.resampler", "basis": "owner_fit_result",
              "fit_axis_verified": True}]
    exported = {"operation": "exported", "node_id": "model:nir.v1", "port": "x_transformed",
                "phase": "PREDICT", "sample_ids": ["b", "a"], "encoding": BINARY64_ROWS,
                "file": "data-7.f64", "shape": [2, 3], "sha256": hashlib.sha256(raw).hexdigest(),
                "axis": {"encoding": BINARY64_ROWS, "file": "data-7-axis.f64", "shape": [1, 3],
                         "sha256": hashlib.sha256(raw_axis).hexdigest()},
                "axis_unit": "cm-1", "axis_steps": steps}
    worker = OctaveWorker.__new__(OctaveWorker)
    worker.prepared = {"workdir": str(tmp_path), "feature_axis": True}
    worker.frame = lambda kind, **payload: {"type": "data_output", "schema_version": 1,
                                            "result": copy.deepcopy(exported)}
    output = worker.data_output(typed)
    assert [struct.pack("<d", v) for v in output["axis"]] == [struct.pack("<d", v) for v in out_axis]
    assert output["axis_unit"] == "cm-1" and output["axis_steps"] == steps
    for field, value, message in [("axis_unit", "", "Invalid Octave output axis"),
                                  ("axis", {**exported["axis"], "shape": [1, 2]}, "Invalid Octave output axis"),
                                  ("axis", {**exported["axis"], "sha256": "0" * 64}, "SHA-256 mismatch")]:
        exported[field], original = value, exported[field]
        with pytest.raises(AssertionError, match=message):
            worker.data_output(typed)
        exported[field] = original
    # A worker that declared no axis must never receive one, and the reverse.
    worker.prepared["feature_axis"] = False
    with pytest.raises(AssertionError, match="feature axis declaration"):
        worker.data_output(typed)


@pytest.fixture
def octave_spectral_axes(octave_methods):
    binding = Path(os.environ["DAG_ML_OCTAVE_METHODS_PATH"]) / "+n4m" / "RolePipeline.m"
    if "stepFitResult" not in binding.read_text():
        pytest.skip("The Methods Octave binding predates RolePipeline.stepFitResult")
    return octave_methods


SPECTRAL_AXIS = [4000.0 + 150.0 * i + 7.0 * (i % 3) for i in range(12)]
WAVELENGTHS = [1000.0 + 120.0 * i + 3.0 * (i % 4) for i in range(12)]


SAME_AXIS = object()


def spectral_route(dag_ml, octave, work, label, steps, feature_axis, *, heldout_axis=None,
                   replay_axis=SAME_AXIS):
    """REFIT one Octave role pipeline through DAG, then cold-replay its package on held-out rows.

    The replay declares the calibration axis by default, ``replay_axis`` another one, or
    ``None`` for an untyped replay of the same typed port.
    """
    ids, rows, y = exact_input_case()
    fit_ids, heldout_ids = ids[:30], ids[30:]
    names = [f"signal:{i}.v1" for i in range(12)]
    node, source, port = "model:nir.v1", "sensor:nir.v1", "x_transformed"
    operator = {"type": "N4mRolePipeline", "steps": steps + [
        {"methodId": "models.regularized.ridge", "params": {"alpha": 0.125}}]}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, node, source, names, fit_ids, rows[:30], y[:30], heldout_ids, rows[30:])
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": port, "representation": "tabular_numeric"}]
    training = prepare_octave(octave, work, label + "-refit",
                              {source: {"sample_ids": fit_ids, "rows": rows[:30], "feature_names": names}},
                              {node: operator}, {"sample_ids": fit_ids, "values": y[:30]},
                              data_output_port=port, feature_axis=feature_axis)
    with OctaveWorker(training) as worker:
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [training["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id=f"package:{label}", artifact_callback=worker.artifact))
        (typed_fit,) = result["data_outputs"]
        fitted = worker.data_output(typed_fit)
        worker.release_data(typed_fit["handle"])
    package = result["initial_full_refit_package"]
    (prediction_binding,) = package["outputs"]
    (data_binding,) = package["data_outputs"]
    if replay_axis is SAME_AXIS:
        replay_axis = None
        if feature_axis is not None:
            replay_axis = {**feature_axis, "fit_input": False}
            if heldout_axis is not None:
                replay_axis["values"] = heldout_axis
    # Cold replay: a fresh worker, no targets, reversed physical rows.
    replay = prepare_octave(octave, work, label + "-replay",
                            {source: {"sample_ids": heldout_ids[::-1], "rows": rows[30:][::-1],
                                      "feature_names": names}},
                            {node: operator}, None, data_output_port=port, feature_axis=replay_axis)
    with OctaveWorker(replay) as worker:
        replayed = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {},
            [prediction_binding["output_id"], data_binding["output_id"]],
            f"run:{label}:holdout", artifact_callback=worker.artifact)
        (typed,) = replayed["data_outputs"]
        applied = worker.data_output(typed)
        worker.release_data(typed["handle"])
        calls = [call["operation"] for call in worker.calls]
    assert calls == ["hydrate", "PREDICT", "release"]
    assert not any(row["operation"] == "fit" for row in audit(replay))
    assert typed_fit["output"]["sample_ids"] == fit_ids == fitted["sample_ids"]
    assert typed["output"]["sample_ids"] == applied["sample_ids"]
    assert sorted(applied["sample_ids"]) == sorted(heldout_ids)
    return SimpleNamespace(fitted=fitted, applied=applied, training=training, replay=replay)


@pytest.mark.parametrize("case", ["unit_conversion", "column_aligned"])
def test_real_typed_transform_carries_the_methods_axis_through_cold_replay(octave_spectral_axes, case):
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_spectral_axes
    steps, feature_axis, basis = {
        "unit_conversion": ([{"methodId": "preprocessing.resampling.axis_unit_conversion",
                              "params": {"source_unit": "nm", "target_unit": "cm-1"}}],
                            {"values": WAVELENGTHS, "unit": "nm", "fit_input": True}, "owner_fit_result"),
        "column_aligned": ([{"methodId": "preprocessing.scatter.snv", "params": {}}],
                           {"values": SPECTRAL_AXIS, "unit": "cm-1", "fit_input": False}, "column_aligned"),
    }[case]
    route = spectral_route(dag_ml, octave, work, f"axis-{case}", steps, feature_axis)
    fitted, applied = route.fitted, route.applied
    # The cold replay restates the coordinates from the imported state, bit for bit.
    assert [struct.pack("<d", v) for v in applied["axis"]] == [struct.pack("<d", v) for v in fitted["axis"]]
    assert applied["axis_unit"] == fitted["axis_unit"] and applied["axis_steps"] == fitted["axis_steps"]
    assert len(applied["axis"]) == applied["shape"][1] == fitted["shape"][1]
    (step,) = applied["axis_steps"]
    assert step["basis"] == basis and step["fit_axis_verified"] == feature_axis["fit_input"]
    if case == "unit_conversion":
        # Methods names the converted unit; the values are 1e7 / nm in cm-1.
        assert applied["axis_unit"] == "cm-1" and applied["shape"] == [10, 12]
        assert sorted(applied["axis"]) == pytest.approx(sorted(1e7 / v for v in WAVELENGTHS), rel=1e-15)
    else:
        assert applied["axis"] == SPECTRAL_AXIS and applied["axis_unit"] == "cm-1"
    (fit_row,) = [row for row in audit(route.training) if row["operation"] == "fit"]
    assert ("axis_sha256" in fit_row) == feature_axis["fit_input"]
    if feature_axis["fit_input"]:
        assert fit_row["axis_sha256"] == binary64_digest([feature_axis["values"]])
    (output_row,) = [row for row in audit(route.replay) if row["operation"] == "data_output"]
    assert output_row["axis_sha256"] == applied["axis_sha256"] == binary64_digest([applied["axis"]])
    assert output_row["axis_unit"] == applied["axis_unit"]


GRID = [4100.5, 4800.25, 5300.0, 5600.0]
UNBOUND_UNIT = "does not state the unit of its fit axis"


@pytest.mark.parametrize("case", ["resampler", "splice"])
def test_real_cold_typed_output_refuses_a_fit_axis_unit_that_no_owner_states(octave_spectral_axes, case):
    """Resampler and splice states keep their fit axis but not its unit: only the fitting
    controller knows it. A restored state never takes the unit from the replay request."""
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_spectral_axes
    steps, unit, other = {
        "resampler": ([{"methodId": "preprocessing.resampling.resampler",
                        "params": {"target_wavelengths": GRID}}], "cm-1", "nm"),
        "splice": ([{"methodId": "preprocessing.signal_conversion.splice_correction",
                     "params": {"splices": [WAVELENGTHS[5] + 1.5], "reference_segment": 0,
                                "method": "additive", "window": 0.0, "taper": False}}], "nm", "cm-1"),
    }[case]
    axis = SPECTRAL_AXIS if case == "resampler" else WAVELENGTHS
    calibration = {"values": axis, "unit": unit, "fit_input": True}
    # Untyped cold replay of the same typed port stays supported; the hot REFIT output is
    # labeled with the unit of the axis this controller passed to the fit.
    route = spectral_route(dag_ml, octave, work, f"unit-{case}", steps, calibration, replay_axis=None)
    assert route.fitted["axis_unit"] == unit and route.fitted["axis_steps"][0]["fit_axis_verified"]
    assert route.fitted["axis"] == (GRID if case == "resampler" else axis)
    assert "axis" not in route.applied and route.applied["shape"] == [10, route.fitted["shape"][1]]
    # A typed cold replay is refused whatever unit it requests, the calibration one included.
    for requested in (other, unit):
        with pytest.raises(Exception, match=UNBOUND_UNIT):
            spectral_route(dag_ml, octave, work, f"unit-{case}-{requested}", steps, calibration,
                           replay_axis={"values": axis, "unit": requested, "fit_input": False})


def test_real_typed_transform_refuses_an_axis_that_methods_does_not_state(octave_spectral_axes):
    dag_ml = pytest.importorskip("dag_ml")
    octave, work = octave_spectral_axes
    binned = [{"methodId": "preprocessing.resampling.kbins_discretizer", "params": {"n_bins": 3}}]
    # Bin codes are not spectra: no axis is stated, so a declared axis is refused ...
    with pytest.raises(Exception, match="states no output axis"):
        spectral_route(dag_ml, octave, work, "axis-binned", binned,
                       {"values": SPECTRAL_AXIS, "unit": "cm-1", "fit_input": False})
    # ... while the same typed output without an axis declaration is unchanged.
    route = spectral_route(dag_ml, octave, work, "axis-binned-plain", binned, None)
    assert "axis" not in route.applied and route.applied["shape"] == [10, 12]

    conversion = [{"methodId": "preprocessing.resampling.axis_unit_conversion",
                   "params": {"source_unit": "nm", "target_unit": "cm-1"}}]
    with pytest.raises(Exception, match="requires the fit axis in nm, not cm-1"):
        spectral_route(dag_ml, octave, work, "axis-wrong-unit", conversion,
                       {"values": WAVELENGTHS, "unit": "cm-1", "fit_input": True})
    resampler = [{"methodId": "preprocessing.resampling.resampler",
                  "params": {"target_wavelengths": [4100.5, 4800.25]}}]
    shifted = [value + 0.5 for value in SPECTRAL_AXIS]
    with pytest.raises(Exception, match="fitted on another axis"):
        spectral_route(dag_ml, octave, work, "axis-shifted", resampler,
                       {"values": SPECTRAL_AXIS, "unit": "cm-1", "fit_input": True}, heldout_axis=shifted)
    # Methods refuses a named fit input that no step of the recipe uses.
    with pytest.raises(Exception, match="axis"):
        spectral_route(dag_ml, octave, work, "axis-unused", [{"methodId": "preprocessing.scatter.snv"}],
                       {"values": SPECTRAL_AXIS, "unit": "cm-1", "fit_input": True})


OWNER_AXIS_STUBS = r"""
info = struct('method_id', 'stub.aligned', 'role', 'transformer', 'state_index', int64(0), ...
  'contains_training_rows', false, 'n_features_in', int64(4), 'n_features_out', int64(4), ...
  'column_aligned', true, 'axis_input', 'required');
stub = @(info, result) struct('stepsInfo', @() info, 'stepFitResult', @(k) result);
ax = [1 2 3 4]; full = struct('fit_axis', ax, 'fit_axis_columns', int64((0:3)'));
cases = {stub(info, struct()), 'cm-1'; stub(info, struct('fit_axis', ax)), 'cm-1'; ...
  stub(rmfield(info, 'axis_input'), struct()), 'cm-1'; stub(info, full), ''; stub(info, full), 'nm'; ...
  stub(info, full), 'cm-1'; stub(setfield(info, 'axis_input', 'none'), struct()), ''};
for c = 1:size(cases, 1)
  try
    [a, u, s] = owner_axis(cases{c, 1}, ax, 'cm-1', cases{c, 2});
    printf('ACCEPTED %s %s %d\n', u, s{1}.basis, s{1}.fit_axis_verified);
  catch err
    printf('REFUSED %s\n', err.message);
  end
end
"""


def test_owner_axis_refuses_partial_fit_axis_verification(octave_methods, tmp_path):
    """The adapter's own owner_axis against owner stubs (no Methods library involved)."""
    import subprocess

    octave, _ = octave_methods
    source = (Path(__file__).resolve().parents[1] / "examples/adapters/octave_methods_roles_adapter.m").read_text()
    start = source.index("function [axis, unit, steps] = owner_axis(")
    (tmp_path / "owner_axis.m").write_text(source[start:source.index("function digest = binary64_digest(X)")])
    (tmp_path / "stubs.m").write_text(OWNER_AXIS_STUBS)
    run = subprocess.run([str(octave), "--quiet", "--no-gui", "--no-init-file", "--eval",
                          f"cd('{tmp_path}'); stubs"], capture_output=True, text=True, timeout=120, check=True)
    lines = run.stdout.strip().splitlines()
    unbound = (f"REFUSED step 0 (stub.aligned): the fitted state {UNBOUND_UNIT}, and no calibration "
               "unit of this controller is bound to it; its output cannot be labeled")
    assert lines == [
        ("REFUSED step 0 (stub.aligned): the method takes the axis fit input but its fitted state "
         "states no fit_axis; the fitted axis cannot be verified"),
        "REFUSED step 0 (stub.aligned): the fitted state states a fit_axis without its fit_axis_columns",
        ("REFUSED The Methods Octave binding does not state the axis input requirement of its steps "
         "(no stepsInfo axis_input)"),
        unbound,
        unbound,
        "ACCEPTED cm-1 column_aligned 1",
        "ACCEPTED cm-1 column_aligned 0",
    ], run.stdout + run.stderr


# Training sample augmentation: Methods augmenters through the public `n4m.procedure` binding,
# a real Methods PLS learner, and an independent Octave oracle that calls the same public binding.
PLS = {"methodId": "models.pls.pls_regression", "params": {"n_components": 2}}
NM_AXIS = {"values": WAVELENGTHS, "unit": "nm", "fit_input": False}


def augmentation(method, params, scope="batch", axis=False):
    return {"methodId": method, "params": params, "variation_scope": scope, "count": 1,
            "selection": "all", "axis": axis}


def augmented_worker(octave, work, label, declarations, *, feature_axis=None, targets=True, ids=None):
    all_ids, rows, y = exact_input_case()
    ids = ids or all_ids
    index = {sid: i for i, sid in enumerate(all_ids)}
    names = [f"signal:{i}.v1" for i in range(12)]
    operator = {"type": "N4mRolePipeline", "steps": [PLS], "sample_augmentations": declarations}
    # Source rows in reverse physical order: the controller joins them by identity.
    sources = {"sensor:nir.v1": {"sample_ids": ids[::-1], "rows": [rows[index[s]] for s in ids[::-1]],
                                 "feature_names": names}}
    fit_targets = {"sample_ids": ids, "values": [y[index[s]] for s in ids]} if targets else None
    prepared = prepare_octave(octave, work, label, sources, {"model:nir.v1": operator}, fit_targets,
                              feature_axis=feature_axis)
    return prepared, ids, [rows[index[s]] for s in ids], [y[index[s]] for s in ids]


def model_task(ids, phase="REFIT", fold=None, validation=None):
    current = task(ids, phase)
    current["node_plan"]["params"] = {}
    if fold is not None:
        current["fold_id"] = fold
        current["data_views"]["data:x"]["partition"] = "fold_train"
        current["data_views"]["data:x:validation"] = {
            **current["data_views"]["data:x"], "partition": "fold_validation", "sample_ids": validation}
    return current


def generated_rows(prepared, record):
    ref = record["generated"]
    data = (Path(prepared["workdir"]) / ref["file"]).read_bytes()
    assert ref["encoding"] == BINARY64_ROWS and hashlib.sha256(data).hexdigest() == ref["sha256"]
    rows, cols = ref["shape"]
    values = struct.unpack(f"<{rows * cols}d", data)
    return [list(values[i * cols:(i + 1) * cols]) for i in range(rows)]


def octave_oracle(octave, work, method, calls, *, axis=None):
    """Rows of independent public `n4m.procedure` calls: one (rows, params) pair per call."""
    import subprocess

    work.mkdir(parents=True, exist_ok=True)
    script = ["addpath(getenv('DAG_ML_OCTAVE_METHODS_PATH'));", "aux = struct();"]
    if axis is not None:
        binary64_rows(work, "axis.f64", [axis], 1, len(axis))
        script.append(f"fid = fopen('axis.f64'); aux.axis = fread(fid, [1 {len(axis)}], 'double'); fclose(fid);")
    outputs = []
    for k, (rows, params) in enumerate(calls):
        binary64_rows(work, f"in-{k}.f64", rows, len(rows), len(rows[0]))
        # Exact binary64 parameter values: hex2num of their IEEE bits.
        fields = ", ".join(f"'{name}', hex2num('{struct.pack('>d', float(value)).hex()}')"
                           for name, value in params.items())
        script.append(f"fid = fopen('in-{k}.f64'); X = fread(fid, [{len(rows[0])} {len(rows)}], 'double')'; "
                      f"fclose(fid); r = n4m.procedure('{method}', X, struct({fields}), [], [], aux); "
                      f"fid = fopen('out-{k}.f64', 'w'); fwrite(fid, r.X', 'double'); fclose(fid);")
        outputs.append((work / f"out-{k}.f64", len(rows), len(rows[0])))
    (work / "oracle.m").write_text("\n".join(script) + "\n")
    subprocess.run([str(octave), "--quiet", "--no-gui", "--no-init-file", "--eval", "oracle"],
                   cwd=work, check=True, capture_output=True, text=True, timeout=300)
    result = []
    for path, height, width in outputs:
        values = struct.unpack(f"<{height * width}d", path.read_bytes())
        result += [list(values[i * width:(i + 1) * width]) for i in range(height)]
    return result


def bits(rows):
    return [struct.pack("<d", value) for row in rows for value in row]


@pytest.mark.parametrize("scope", ["batch", "sample"])
def test_real_refit_appends_seeded_training_augmentation_with_origin_lineage(octave_methods, scope):
    octave, work = octave_methods
    declaration = augmentation("augmentation.noise.gaussian_noise", {"sigma": 0.19, "seed": 107}, scope)
    prepared, ids, rows, y = augmented_worker(octave, work, f"augment-{scope}", [declaration])
    with OctaveWorker(prepared) as worker:
        first = worker.operator(model_task(ids))
        again = model_task(ids)
        again["run_id"] = "run:protocol.v2"
        second = worker.operator(again)
    # The DAG sees predictions of its own rows only; generated rows never leave the controller.
    assert first["predictions"][0]["sample_ids"] == ids
    assert first["predictions"][0]["values"] == second["predictions"][0]["values"]
    events = audit(prepared)
    augments = [row for row in events if row["operation"] == "augment"]
    fits = [row for row in events if row["operation"] == "fit"]
    assert len(augments) == len(fits) == 2
    record = augments[0]
    generated_ids = [f"{sid}::augmentation:1" for sid in ids]
    seeds = [107] * len(ids) if scope == "batch" else [107 + i for i in range(len(ids))]
    assert record["sample_ids"] == ids and record["generated_sample_ids"] == generated_ids
    assert record["phase"] == "REFIT" and record["fold_id"] is None and record["step"] == 1
    assert record["seeds"] == seeds and record["variation_scope"] == scope
    assert json.loads(record["declaration"]) == declaration
    assert record["x_sha256"] == binary64_digest(rows) and "axis_sha256" not in record
    generated = generated_rows(prepared, record)
    assert bits(generated) == bits(generated_rows(prepared, augments[1]))
    calls = ([(rows, {"sigma": 0.19, "seed": 107})] if scope == "batch" else
             [([row], {"sigma": 0.19, "seed": seed}) for row, seed in zip(rows, seeds)])
    assert bits(generated) == bits(octave_oracle(octave, work / f"oracle-{scope}",
                                                 "augmentation.noise.gaussian_noise", calls))
    assert bits(generated) != bits(rows)
    # The learner received the fitting rows, then the generated rows with inherited targets.
    assert fits[0]["sample_ids"] == ids + generated_ids
    assert fits[0]["x_sha256"] == binary64_digest(rows + generated)
    assert fits[0]["y_sha256"] == binary64_digest(y + y)


def test_real_cv_augments_fold_train_rows_only_and_predict_never_augments(octave_methods):
    octave, work = octave_methods
    declaration = augmentation("augmentation.wavelength.wavelength_shift",
                               {"shift_lo": -2.0, "shift_hi": 5.0, "seed": 619}, axis=True)
    prepared, ids, rows, y = augmented_worker(octave, work, "augment-cv", [declaration], feature_axis=NM_AXIS)
    by_id = dict(zip(ids, rows, strict=True))
    halves = [ids[:20], ids[20:]]
    with OctaveWorker(prepared) as worker:
        for index in range(2):
            train, valid = halves[index], halves[1 - index]
            out = worker.operator(model_task(train, "FIT_CV", f"fold:{index}", valid))
            assert out["predictions"][0]["sample_ids"] == valid
        refit = worker.operator(model_task(ids))
        ref = refit["artifacts"][0]
        raw = worker.artifact({"operation": "export", "artifact_id": ref["id"]})
    events = audit(prepared)
    augments = [row for row in events if row["operation"] == "augment"]
    fits = [row for row in events if row["operation"] == "fit"]
    predicted = [row for row in events if row["operation"] == "FIT_CV"]
    assert [row["fold_id"] for row in augments] == ["fold:0", "fold:1", None]
    for index, (record, fit) in enumerate(zip(augments, fits, strict=True)):
        train = halves[index] if index < 2 else ids
        assert record["sample_ids"] == train and record["x_sha256"] == binary64_digest([by_id[s] for s in train])
        assert record["axis_sha256"] == binary64_digest([WAVELENGTHS]) and record["axis_unit"] == "nm"
        generated = generated_rows(prepared, record)
        assert bits(generated) == bits(octave_oracle(
            octave, work / f"oracle-fold-{index}", "augmentation.wavelength.wavelength_shift",
            [([by_id[s] for s in train], {"shift_lo": -2.0, "shift_hi": 5.0, "seed": 619})],
            axis=WAVELENGTHS))
        assert fit["sample_ids"] == train + [f"{s}::augmentation:1" for s in train]
        assert fit["x_sha256"] == binary64_digest([by_id[s] for s in train] + generated)
    # Validation rows reach the fold model unaugmented.
    for index, row in enumerate(predicted):
        assert row["sample_ids"] == halves[1 - index]
        assert row["x_sha256"] == binary64_digest([by_id[s] for s in halves[1 - index]])
    # A target-free cold replay hydrates the augmented fit and predicts without augmenting.
    replay, _, _, _ = augmented_worker(octave, work, "augment-replay", [declaration],
                                       feature_axis=NM_AXIS, targets=False)
    with OctaveWorker(replay) as worker:
        handle = worker.artifact(hydration(ref, bytes(raw)))
        current = model_task(ids, "PREDICT")
        key = "artifact:state.v1"
        current["input_handles"][key] = handle
        current["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                           "params_fingerprint": "a" * 64, "artifact": ref}
        out = worker.operator(current)
        worker.artifact({"operation": "release", "handle": handle})
    assert out["predictions"][0]["values"] == refit["predictions"][0]["values"]
    assert Counter(row["operation"] for row in audit(replay)) == {
        "hydrate": 1, "PREDICT": 1, "dispose": 1, "release": 1}


@pytest.mark.parametrize("change,message", [
    ({"count": 2}, "Only count 1"),
    ({"selection": "random"}, "Only selection all"),
    ({"variation_scope": "fold"}, "batch or sample"),
    ({"params": {"sigma": 0.19}}, "needs an explicit seed"),
    ({"params": {"sigma": 0.19, "seed": -1}}, "exact integer"),
    ({"random_state": 3}, "declares exactly"),
    ({"axis": True}, "does not declare"),
])
def test_real_controller_refuses_unsupported_augmentation_declarations(octave_methods, change, message):
    octave, work = octave_methods
    declaration = {**augmentation("augmentation.noise.gaussian_noise", {"sigma": 0.19, "seed": 1}), **change}
    prepared, _, _, _ = augmented_worker(octave, work, "refused", [declaration])
    with pytest.raises(AssertionError, match=message):
        with OctaveWorker(prepared):
            pass


@pytest.mark.parametrize("method,params,axis,feature_axis,message", [
    ("augmentation.mixup.mixup", {"seed": 1}, False, None, "missing required fit input 'y'"),
    ("augmentation.scattering.particle_size", {"seed": 1}, False, None, "missing required fit input 'axis'"),
    ("augmentation.noise.gaussian_noise", {"seed": 1}, True, NM_AXIS, "not used by this method 'axis'"),
    ("augmentation.noise.gaussian_noise", {"seed": 1, "unknown": 2}, False, None, "unknown"),
])
def test_real_methods_refuses_augmentations_before_any_fit(octave_methods, method, params, axis,
                                                           feature_axis, message):
    octave, work = octave_methods
    prepared, ids, _, _ = augmented_worker(octave, work, "owner-refused",
                                           [augmentation(method, params, axis=axis)], feature_axis=feature_axis)
    with OctaveWorker(prepared) as worker:
        with pytest.raises(RuntimeError, match=message):
            worker.operator(model_task(ids))
    assert not [row for row in audit(prepared) if row["operation"] in {"augment", "fit"}]


def test_real_augmentation_axis_must_be_declared_in_nanometres(octave_methods):
    octave, work = octave_methods
    declaration = augmentation("augmentation.wavelength.wavelength_shift", {"seed": 1}, axis=True)
    prepared, _, _, _ = augmented_worker(octave, work, "axis-unit", [declaration],
                                         feature_axis={**NM_AXIS, "unit": "cm-1", "values": SPECTRAL_AXIS})
    with pytest.raises(AssertionError, match="nanometres"):
        with OctaveWorker(prepared):
            pass


def test_real_describe_declares_the_portable_artifact_bridge_contract(octave_methods):
    """The CLI exports and hydrates RAW REFIT states only through `portable_artifact_bridge_v1`."""
    import subprocess

    octave, work = octave_methods
    prepared, _, _, _ = augmented_worker(octave, work, "describe", [
        augmentation("augmentation.noise.gaussian_noise", {"seed": 1})])
    run = subprocess.run([prepared["adapter"], "--describe"], capture_output=True, text=True,
                         timeout=120, check=True)
    description = json.loads(run.stdout.strip().splitlines()[-1])
    assert description["protocol"] == "dag-ml-process-adapter"
    assert description["supported_modes"] == ["jsonl"]
    assert "portable_artifact_bridge_v1" in description["capabilities"]
    assert "control_frames_v1" in description["capabilities"]


def test_real_predict_view_without_listed_rows_selects_every_source_row(octave_methods):
    """dag-ml-cli session replay sends a PREDICT view with `sample_ids: null`."""
    octave, work = octave_methods
    prepared, ids, _, _ = augmented_worker(octave, work, "all-rows", [
        augmentation("augmentation.noise.gaussian_noise", {"sigma": 0.1, "seed": 3})])
    with OctaveWorker(prepared) as worker:
        refit = worker.operator(model_task(ids))
        ref = refit["artifacts"][0]
        raw = worker.artifact({"operation": "export", "artifact_id": ref["id"]})
        handle = worker.artifact(hydration(ref, bytes(raw)))
        current = model_task(ids, "PREDICT")
        current["data_views"]["data:x"]["sample_ids"] = None
        key = "artifact:state.v1"
        current["input_handles"][key] = handle
        current["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                           "params_fingerprint": "a" * 64, "artifact": ref}
        predicted = worker.operator(current)
        worker.artifact({"operation": "release", "handle": handle})
        # A fitting view must still list its rows.
        unlisted = model_task(ids)
        unlisted["run_id"] = "run:protocol.unlisted"
        unlisted["data_views"]["data:x"]["sample_ids"] = None
        with pytest.raises(RuntimeError, match="unique nonempty"):
            worker.operator(unlisted)
    # Source rows are stored in reverse order; the prediction follows the source order.
    source_order = ids[::-1]
    by_id = dict(zip(refit["predictions"][0]["sample_ids"], refit["predictions"][0]["values"], strict=True))
    assert predicted["predictions"][0]["sample_ids"] == source_order
    assert predicted["predictions"][0]["values"] == [by_id[s] for s in source_order]
    assert len([row for row in audit(prepared) if row["operation"] == "augment"]) == 1


# Supervised two-parent mixtures (`targets` "mixed"): one batch Methods draw with the fitting
# targets and `return_lineage`, in REFIT only.
MIXUP = ("augmentation.mixup.mixup", {"alpha": 0.65, "seed": 107})
LOCAL_MIXUP = ("augmentation.mixup.local_mixup", {"alpha": 0.65, "seed": 1, "k_neighbors": 2})


def mixture(method, params, **change):
    return {**augmentation(method, params), "targets": "mixed", **change}


def mixture_oracle(octave, work, method, rows, y, params):
    """An independent public `n4m.procedure` call with targets and the lineage request."""
    import subprocess

    work.mkdir(parents=True, exist_ok=True)
    binary64_rows(work, "x.f64", rows, len(rows), len(rows[0]))
    binary64_rows(work, "y.f64", y, len(y), len(y[0]))
    fields = ", ".join(f"'{name}', hex2num('{struct.pack('>d', float(value)).hex()}')"
                       for name, value in params.items())
    script = [
        "addpath(getenv('DAG_ML_OCTAVE_METHODS_PATH'));",
        f"fid = fopen('x.f64'); X = fread(fid, [{len(rows[0])} {len(rows)}], 'double')'; fclose(fid);",
        f"fid = fopen('y.f64'); Y = fread(fid, [{len(y[0])} {len(y)}], 'double')'; fclose(fid);",
        f"r = n4m.procedure('{method}', X, struct({fields}, 'return_lineage', true), [], Y);",
        "out = {r.X, r.Y, double(r.partner_indices(:)), r.primary_weights(:)};",
        "names = {'x', 'y', 'p', 'w'};",
        "for k = 1:4, fid = fopen(['out-' names{k} '.f64'], 'w'); fwrite(fid, out{k}', 'double'); fclose(fid); end",
    ]
    (work / "oracle.m").write_text("\n".join(script) + "\n")
    subprocess.run([str(octave), "--quiet", "--no-gui", "--no-init-file", "--eval", "oracle"],
                   cwd=work, check=True, capture_output=True, text=True, timeout=300)

    def read(name, width):
        values = struct.unpack(f"<{len(rows) * width}d", (work / f"out-{name}.f64").read_bytes())
        return [list(values[i * width:(i + 1) * width]) for i in range(len(rows))]

    return read("x", len(rows[0])), read("y", len(y[0])), read("p", 1), read("w", 1)


@pytest.mark.parametrize("method,params", [MIXUP, LOCAL_MIXUP])
def test_real_refit_supervised_mixture_keeps_both_parents_weights_and_mixed_targets(
        octave_methods, method, params):
    octave, work = octave_methods
    declaration = mixture(method, params)
    prepared, ids, rows, y = augmented_worker(octave, work, "mixture", [declaration])
    with OctaveWorker(prepared) as worker:
        first = worker.operator(model_task(ids))
        again = model_task(ids)
        again["run_id"] = "run:protocol.v2"
        second = worker.operator(again)
        ref = first["artifacts"][0]
        raw = worker.artifact({"operation": "export", "artifact_id": ref["id"]})
    # The DAG sees predictions of its own rows only, and the draw is reproducible.
    assert first["predictions"][0]["sample_ids"] == ids
    assert first["predictions"][0]["values"] == second["predictions"][0]["values"]
    events = audit(prepared)
    augments = [row for row in events if row["operation"] == "augment"]
    fits = [row for row in events if row["operation"] == "fit"]
    assert len(augments) == len(fits) == 2
    record = augments[0]
    generated_ids = [f"{sid}::augmentation:1" for sid in ids]
    assert record["sample_ids"] == ids and record["generated_sample_ids"] == generated_ids
    assert record["phase"] == "REFIT" and record["fold_id"] is None and record["targets"] == "mixed"
    assert record["seeds"] == [params["seed"]] * len(ids) and record["variation_scope"] == "batch"
    assert json.loads(record["declaration"]) == declaration
    assert record["x_sha256"] == binary64_digest(rows) and record["y_sha256"] == binary64_digest(y)
    generated = generated_rows(prepared, record)
    mixed = generated_rows(prepared, {"generated": record["generated_targets"]})
    weights = generated_rows(prepared, {"generated": record["primary_weights"]})
    assert bits(generated) == bits(generated_rows(prepared, augments[1]))
    # Every value is the Methods output of an independent public call on the same rows.
    x_o, y_o, p_o, w_o = mixture_oracle(octave, work / "oracle", method, rows, y, params)
    assert bits(generated) == bits(x_o) and bits(mixed) == bits(y_o) and bits(weights) == bits(w_o)
    partners = [int(p[0]) for p in p_o]
    assert record["partner_indices"] == partners
    assert record["partner_sample_ids"] == [ids[p] for p in partners]
    if method.endswith("local_mixup"):
        assert all(p != i for i, p in enumerate(partners))
    # The learner received the fitting rows, then the mixed rows with their mixed targets.
    assert fits[0]["sample_ids"] == ids + generated_ids
    assert fits[0]["x_sha256"] == binary64_digest(rows + generated)
    assert fits[0]["y_sha256"] == binary64_digest(y + mixed)
    assert bits(mixed) != bits(y)
    # A target-free cold replay hydrates the mixed fit and predicts without augmenting.
    replay, _, _, _ = augmented_worker(octave, work, "mixture-replay", [declaration], targets=False)
    with OctaveWorker(replay) as worker:
        handle = worker.artifact(hydration(ref, bytes(raw)))
        current = model_task(ids, "PREDICT")
        key = "artifact:state.v1"
        current["input_handles"][key] = handle
        current["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                           "params_fingerprint": "a" * 64, "artifact": ref}
        out = worker.operator(current)
        worker.artifact({"operation": "release", "handle": handle})
    assert out["predictions"][0]["values"] == first["predictions"][0]["values"]
    assert Counter(row["operation"] for row in audit(replay)) == {
        "hydrate": 1, "PREDICT": 1, "dispose": 1, "release": 1}


def test_real_supervised_mixture_refuses_fold_local_fits_before_any_draw(octave_methods):
    octave, work = octave_methods
    prepared, ids, _, _ = augmented_worker(octave, work, "mixture-cv", [mixture(*MIXUP)])
    with OctaveWorker(prepared) as worker:
        with pytest.raises(RuntimeError, match="REFIT only"):
            worker.operator(model_task(ids[:20], "FIT_CV", "fold:0", ids[20:]))
    assert not [row for row in audit(prepared) if row["operation"] in {"augment", "fit"}]


@pytest.mark.parametrize("declarations,feature_axis,message", [
    ([mixture(*MIXUP, variation_scope="sample")], None, "variation_scope batch"),
    ([mixture(*MIXUP, axis=True)], NM_AXIS, "takes no feature axis"),
    ([mixture(MIXUP[0], {**MIXUP[1], "return_lineage": True})], None, "must not declare return_lineage"),
    ([mixture(*MIXUP, targets="parents")], None, "inherited.*mixed"),
    ([mixture(*MIXUP), augmentation("augmentation.noise.gaussian_noise", {"seed": 1})], None,
     "only sample augmentation"),
    ([mixture(*MIXUP, count=2)], None, "Only count 1"),
    ([mixture(MIXUP[0], {"alpha": 0.65})], None, "needs an explicit seed"),
])
def test_real_controller_refuses_supervised_mixtures_outside_the_measured_profile(
        octave_methods, declarations, feature_axis, message):
    octave, work = octave_methods
    prepared, _, _, _ = augmented_worker(octave, work, "mixture-refused", declarations,
                                         feature_axis=feature_axis)
    with pytest.raises(AssertionError, match=message):
        with OctaveWorker(prepared):
            pass


def test_real_supervised_mixture_refuses_a_declared_classification(octave_methods):
    octave, work = octave_methods
    prepared, _, _ = classification_worker(
        octave, work, "mixture-classes",
        [LDA], operator_extra={"sample_augmentations": [mixture(*MIXUP)]})
    with pytest.raises(AssertionError, match="cannot precede a declared classification"):
        with OctaveWorker(prepared):
            pass


@pytest.mark.parametrize("method,params,message", [
    ("augmentation.noise.gaussian_noise", {"sigma": 0.1, "seed": 1}, "return_lineage"),
    # 40 fitting rows have 39 neighbours each.
    ("augmentation.mixup.local_mixup", {"seed": 1, "k_neighbors": 40},
     "procedure failed 'augmentation.mixup.local_mixup'"),
])
def test_real_methods_refuses_invalid_supervised_mixtures_before_any_fit(octave_methods, method,
                                                                        params, message):
    octave, work = octave_methods
    prepared, ids, _, _ = augmented_worker(octave, work, "mixture-owner", [mixture(method, params)])
    with OctaveWorker(prepared) as worker:
        with pytest.raises(RuntimeError, match=message):
            worker.operator(model_task(ids))
    assert not [row for row in audit(prepared) if row["operation"] in {"augment", "fit"}]


CLASSES = ["cedar", "fir", "spruce"]
LDA = {"methodId": "models.classification.pls_lda", "params": {"n_components": 2}}


def classification_worker(octave, work, label, steps, *, ports=("decision_scores",), targets=True,
                          labels=CLASSES, operator_extra=None):
    all_ids, rows, _ = exact_input_case()
    class_ids = [[float(i % len(CLASSES))] for i in range(len(all_ids))]
    # Class-dependent offsets keep every fit well conditioned; the source is in reverse order.
    rows = [[value + 3.0 * class_ids[i][0] * (j % 3 == 0) for j, value in enumerate(row)]
            for i, row in enumerate(rows)]
    names = [f"signal:{i}.v1" for i in range(12)]
    sources = {"sensor:nir.v1": {"sample_ids": all_ids[::-1], "rows": rows[::-1], "feature_names": names}}
    fit_targets = {"sample_ids": all_ids, "values": class_ids} if targets else None
    prepared = prepare_octave(octave, work, label, sources,
                              {"model:nir.v1": {"type": "N4mRolePipeline", "steps": steps,
                                                **(operator_extra or {})}}, fit_targets,
                              target_names=("class",),
                              classification={"class_labels": list(labels), "prediction_ports": list(ports)})
    return prepared, all_ids, class_ids


@pytest.mark.parametrize("classification,message", [
    ({"class_labels": ["a"], "prediction_ports": []}, "two unique"),
    ({"class_labels": ["a", "a"], "prediction_ports": []}, "two unique"),
    ({"class_labels": ["a", "b"], "prediction_ports": ["oof"]}, "auxiliary ports"),
    ({"class_labels": ["a", "b"]}, "declares class_labels"),
])
def test_classification_declaration_is_closed_and_explicit(tmp_path, classification, message):
    sources = {"s": {"sample_ids": ["a", "b"], "rows": [[1.0], [2.0]], "feature_names": ["f"]}}
    with pytest.raises(AssertionError, match=message):
        prepare_octave(Path("octave"), tmp_path, "bad", sources, {"model:nir.v1": {"type": "N4mRolePipeline",
                       "steps": [LDA]}}, None, target_names=("class",), classification=classification)


def test_real_classifier_refit_and_cold_predict_keep_class_order_and_typed_ports(octave_methods):
    octave, work = octave_methods
    prepared, ids, class_ids = classification_worker(octave, work, "classify", [LDA])
    fit_ids, heldout = ids[:30], ids[30:]
    with OctaveWorker(prepared) as worker:
        refit = worker.operator(model_task(fit_ids))
        ref = refit["artifacts"][0]
        raw = bytes(worker.artifact({"operation": "export", "artifact_id": ref["id"]}))
    oof, scores = refit["predictions"]
    assert oof["producer_port"] == "oof" and oof["target_names"] == ["class"]
    assert all(len(row) == 1 and row[0] in (0, 1, 2) for row in oof["values"])
    assert scores["producer_port"] == "decision_scores"
    assert scores["target_names"] == [f"class:{label}" for label in CLASSES]
    assert scores["sample_ids"] == oof["sample_ids"] and scores["partition"] == oof["partition"]
    assert all(len(row) == 3 for row in scores["values"])
    fit = next(row for row in audit(prepared) if row["operation"] == "fit")
    assert fit["class_ids"] == [0, 1, 2]
    saved = json.loads(raw)
    assert saved["schema"] == "dagml.methods.classification.v1"
    assert saved["class_labels"] == CLASSES and saved["target_names"] == ["class"]
    assert ref["plugin"] == "dagml.methods.octave.regression"

    fresh, _, _ = classification_worker(octave, work, "classify-cold", [LDA], targets=False)
    with OctaveWorker(fresh) as worker:
        handle = worker.artifact(hydration(ref, raw))
        current = model_task(heldout, "PREDICT")
        key = "artifact:state.v1"
        current["input_handles"][key] = handle
        current["artifact_inputs"][key] = {"node_id": "model:nir.v1", "controller_id": CONTROLLER,
                                           "params_fingerprint": "a" * 64, "artifact": ref}
        predicted = worker.operator(current)
    labels, cold_scores = predicted["predictions"]
    assert labels["sample_ids"] == cold_scores["sample_ids"] == heldout
    assert [row["operation"] for row in audit(fresh)].count("fit") == 0
    hydrate = next(row for row in audit(fresh) if row["operation"] == "hydrate")
    assert hydrate["class_ids"] == [0, 1, 2]
    # The declared vocabulary order is part of the wrapper: another order is refused at hydrate.
    other, _, _ = classification_worker(octave, work, "classify-reordered", [LDA], targets=False,
                                        labels=CLASSES[::-1])
    with OctaveWorker(other) as worker:
        with pytest.raises(RuntimeError, match="class vocabulary or order"):
            worker.artifact(hydration(ref, raw))


def test_real_declared_task_must_match_the_terminal_methods_role(octave_methods):
    octave, work = octave_methods
    # Methods itself refuses class labels that no step of a regression recipe consumes.
    regressor, ids, _ = classification_worker(octave, work, "regressor-as-classifier", [PLS])
    with OctaveWorker(regressor) as worker:
        with pytest.raises(RuntimeError, match="not used by any step of the pipeline 'labels'"):
            worker.operator(model_task(ids))
    all_ids, rows, _ = exact_input_case()
    sources = {"sensor:nir.v1": {"sample_ids": all_ids, "rows": rows,
                                 "feature_names": [f"signal:{i}.v1" for i in range(12)]}}
    targets = {"sample_ids": all_ids, "values": [[float(i % 3)] for i in range(len(all_ids))]}
    undeclared = prepare_octave(octave, work, "undeclared-classifier", sources,
                                {"model:nir.v1": {"type": "N4mRolePipeline", "steps": [LDA]}}, targets)
    # Without a declaration the targets are regression `y`, which a Methods classifier refuses.
    with OctaveWorker(undeclared) as worker:
        with pytest.raises(RuntimeError, match="not used by any step of the pipeline 'y'"):
            worker.operator(model_task(all_ids))


SPXY_G_FOLD_ENTRY = {  # the live libn4m 2.26 manifest entry, trimmed to what the adapter reads
    "method_id": "splitters.spxy_g_fold", "roles": ["splitter"],
    "inputs": {"y": "required", "groups": "required", "labels": "none", "sample_weight": "none"},
    "params": [{"name": "n_splits", "type": "int"}, {"name": "y_metric", "type": "enum"},
               {"name": "aggregation", "type": "enum"}],
}


def fold_set_request(work, rows, y, groups, params):
    ids = [f"sample:{i:02d}" for i in range(len(rows))]
    bits = lambda value: struct.pack(">d", float(value)).hex()  # noqa: E731
    encoded = [{"name": k, "bits": bits(v)} if isinstance(v, (int, float)) else {"name": k, "text": v}
               for k, v in params.items()]
    raw = lambda name, matrix: (work / name).write_bytes(  # noqa: E731
        struct.pack(f"<{len(matrix) * len(matrix[0])}d", *[v for r in matrix for v in r]))
    raw("x.f64", rows)
    raw("y.f64", y)
    sidecar = lambda name, matrix: {"encoding": "binary64-le-row-major", "file": name,  # noqa: E731
                                    "shape": [len(matrix), len(matrix[0])],
                                    "sha256": hashlib.sha256((work / name).read_bytes()).hexdigest()}
    request = {"method_id": SPXY_G_FOLD_ENTRY["method_id"], "manifest_entry": SPXY_G_FOLD_ENTRY,
               "fold_set_id": "folds:test", "params": encoded, "sample_ids": ids,
               "x": sidecar("x.f64", rows), "y": sidecar("y.f64", y), "groups": groups}
    (work / "request.json").write_text(json.dumps(request))
    return ids


def run_fold_set_adapter(octave, work):
    import subprocess

    adapters = Path(__file__).resolve().parents[1] / "examples" / "adapters"
    call = (f"addpath(getenv('DAG_ML_OCTAVE_METHODS_PATH')); addpath('{adapters}'); "
            f"try, octave_methods_fold_set('request.json', 'out.json', 'fold-set.json'); "
            f"catch err, disp(err.message); exit(3); end")
    return subprocess.run([str(octave), "--quiet", "--no-gui", "--no-init-file", "--eval", call],
                          cwd=work, capture_output=True, text=True, timeout=300)


def test_octave_methods_fold_set_keeps_groups_whole_and_refuses_bad_requests(octave_methods):
    octave, work = octave_methods
    generator = random.Random(20261205)
    rows = [[generator.gauss(0.0, 1.0) for _ in range(5)] for _ in range(24)]
    y = [[generator.gauss(3.0, 1.0)] for _ in rows]
    groups = [f"g{i // 3}" for i in range(len(rows))]
    params = {"n_splits": 3, "y_metric": "euclidean", "aggregation": "mean"}
    ids = fold_set_request(work, rows, y, groups, params)
    run = run_fold_set_adapter(octave, work)
    assert run.returncode == 0, run.stdout + run.stderr
    fold_set = json.loads((work / "fold-set.json").read_text())
    native = json.loads((work / "out.json").read_text())["native_folds"]
    assert [f["fold_id"] for f in fold_set["folds"]] == ["n4m.fold.0", "n4m.fold.1", "n4m.fold.2"]
    assert fold_set["sample_groups"] == dict(zip(ids, groups))
    assert "partition_mode" not in fold_set  # every sample validated exactly once
    for fold, rows_ in zip(fold_set["folds"], native, strict=True):
        assert fold["train_sample_ids"] == [ids[i] for i in rows_["train"]]
        assert fold["validation_sample_ids"] == [ids[i] for i in rows_["test"]]
        train_groups = {groups[ids.index(s)] for s in fold["train_sample_ids"]}
        assert not train_groups & {groups[ids.index(s)] for s in fold["validation_sample_ids"]}
    for change, message in [({"params": [{"name": "n_folds", "bits": "4008000000000000"}]}, "no parameter 'n_folds'"),
                            ({"groups": None}, "requires groups")]:
        request = json.loads((work / "request.json").read_text())
        (work / "request.json").write_text(json.dumps({**request, **change}))
        refused = run_fold_set_adapter(octave, work)
        assert refused.returncode == 3 and message in refused.stdout, refused.stdout + refused.stderr
        (work / "request.json").write_text(json.dumps(request))
    rows[4][2] = math.nan
    fold_set_request(work, rows, y, groups, params)
    refused = run_fold_set_adapter(octave, work)
    assert refused.returncode == 3 and "finite values" in refused.stdout
