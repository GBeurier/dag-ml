"""Targeted Python tests for the owning native training surface."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import dag_ml

from parity.conformal.oracle import fingerprint_without

REPO = Path(__file__).resolve().parents[3]


class _FakeNativeTrainingResult:
    """Small facade probe; native execution itself is covered by Rust/PyO3 tests."""

    def __init__(self, outcome: dict[str, Any]) -> None:
        self._outcome = outcome
        self.conformal_call: tuple[str, str, str, str, str, str, str] | None = None
        self.is_attached = True
        self.process_local_artifact_count: int | None = 1
        self.process_local_data_handle_count: int | None = 4
        self.process_local_data_view_count: int | None = 8
        self.outcome_fingerprint = outcome["outcome_fingerprint"]

    def detach(self) -> bool:
        if not self.is_attached:
            return False
        self.is_attached = False
        self.process_local_artifact_count = None
        self.process_local_data_handle_count = None
        self.process_local_data_view_count = None
        return True

    def outcome_json(self) -> str:
        return json.dumps(self._outcome, separators=(",", ":"))

    def execution_bundle_json(self) -> str:
        return json.dumps(self._outcome["execution_bundle"], separators=(",", ":"))

    def score_set_json(self) -> str:
        return json.dumps(self._outcome["score_set"], separators=(",", ":"))

    def outputs_json(self) -> str:
        return json.dumps(self._outcome["outputs"], separators=(",", ":"))

    def artifacts_json(self) -> str:
        return json.dumps(
            self._outcome["execution_bundle"]["refit_artifacts"],
            separators=(",", ":"),
        )

    def portable_prediction_caches_json(self) -> str | None:
        payload = self._outcome["portable_prediction_caches"]
        return None if payload is None else json.dumps(payload, separators=(",", ":"))

    def replay_json(
        self,
        _request_json: str,
        _data_envelopes_json: str,
        _outcome_id: str,
        _run_id: str,
        _warnings_json: str,
        _diagnostics_json: str,
    ) -> str:
        raise RuntimeError("fake native replay is not implemented")

    def attach_conformal_calibration_json(
        self,
        replay_json: str,
        binding_id: str,
        calibration_relations_json: str,
        truth_json: str,
        coverages_json: str,
        multi_target_policy_json: str,
        small_sample_policy_json: str,
    ) -> str:
        self.conformal_call = (
            replay_json,
            binding_id,
            calibration_relations_json,
            truth_json,
            coverages_json,
            multi_target_policy_json,
            small_sample_policy_json,
        )
        return '{"schema_version":2,"calibration_id":"calibration:python.fake"}'


class ArchiveV3PythonSurfaceTests(unittest.TestCase):
    def test_refit_package_surface_is_native_and_fail_closed(self) -> None:
        self.assertIn("PortableRefitPackageV3", dag_ml.__all__)
        self.assertIn("execute_methods_portable_full_refit", dag_ml.__all__)
        self.assertIn("execute_methods_portable_full_refit_json", dag_ml.__all__)
        self.assertIn("read_native_results_v2", dag_ml.__all__)
        self.assertIn("write_native_results_v2", dag_ml.__all__)
        with self.assertRaises(dag_ml.DagMlError):
            dag_ml.PortableRefitPackageV3('{"schema_version":3}')

    def test_native_results_writer_round_trips_its_public_view(self) -> None:
        score_set = {"reports": [], "label": "résultat"}
        canonical_score_set = json.dumps(
            score_set, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        manifest = {
            "schema_version": 2,
            "engine": "dag-ml",
            "score_set_hash": hashlib.sha256(
                canonical_score_set.encode("utf-8")
            ).hexdigest(),
            "files": {
                "score_set": "score_set.json",
                "predictions": "predictions.parquet",
            },
            "artifacts": [],
        }
        prediction = {
            "dataset": "fixture",
            "config_name": "base",
            "variant_id": "base",
            "model_name": "MethodsN4MM",
            "partition": "test",
            "fold_id": "final",
            "refit_context": "",
            "sample_indices": [4, 9],
            "sample_ids": ["sample:four", "sample:nine"],
            "y_true": [1.0, 2.0],
            "y_pred": [1.1, 1.9],
            "y_proba": [],
            "y_true_shape": [2],
            "y_pred_shape": [2],
            "y_proba_shape": [],
            "weights": [],
            "arrays_present": True,
            "val_score": None,
            "test_score": 0.1,
            "train_score": None,
            "scores": {"rmse": 0.1},
            "metric": "rmse",
            "task_type": "regression",
            "target_width": 1,
            "target_names": ["y"],
        }

        with tempfile.TemporaryDirectory() as directory:
            dag_ml.write_native_results_v2(directory, manifest, score_set, [prediction])
            view = dag_ml.read_native_results_v2(directory)
            self.assertEqual(view["manifest"], manifest)
            self.assertEqual(view["score_set"], score_set)
            self.assertEqual(view["predictions"], [prediction])
            with self.assertRaises(dag_ml.DagMlValidationError):
                dag_ml.write_native_results_v2(
                    directory, manifest, score_set, [prediction]
                )


class _SuccessfulTrainingCallback:
    """Fixture controller that exercises the installed public training path."""

    def __init__(self, *, explicit_model_ports: bool = False) -> None:
        self.call_count = 0
        self._next_handle = 0
        self._explicit_model_ports = explicit_model_ports

    def _handle(self) -> int:
        self._next_handle += 1
        return self._next_handle

    def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
        self.call_count += 1
        node_plan = task["node_plan"]
        node_id = node_plan["node_id"]
        phase = task["phase"]
        is_model = node_id == "model:base"
        fold_samples = {
            "fold:0": ["sample:1", "sample:2"],
            "fold:1": ["sample:3", "sample:4"],
        }
        sample_ids = fold_samples.get(
            task["fold_id"],
            ["sample:1", "sample:2", "sample:3", "sample:4"],
        )
        partition = (
            "final" if phase in {"REFIT", "PREDICT", "EXPLAIN"} else "validation"
        )
        predictions = []
        if is_model and phase in {"FIT_CV", "REFIT", "PREDICT", "EXPLAIN"}:
            predictions.append(
                {
                    "prediction_id": (
                        f"prediction:{node_id}:{phase}:{task['fold_id'] or 'full'}"
                    ),
                    "producer_node": node_id,
                    **({"producer_port": "oof"} if self._explicit_model_ports else {}),
                    "partition": partition,
                    "fold_id": task["fold_id"] if phase == "FIT_CV" else None,
                    "sample_ids": sample_ids,
                    "values": [[0.0] for _ in sample_ids],
                    "target_names": ["protein"],
                }
            )
        if self._explicit_model_ports and predictions:
            sibling = dict(predictions[0])
            sibling["prediction_id"] = f"{sibling['prediction_id']}:probability"
            sibling["producer_port"] = "probability"
            sibling["values"] = [
                [value + 100.0 for value in row] for row in sibling["values"]
            ]
            predictions.append(sibling)
        regression_targets = []
        if is_model and phase == "FIT_CV":
            regression_targets.append(
                {
                    "level": "sample",
                    "unit_ids": [
                        {"level": "sample", "id": sample_id} for sample_id in sample_ids
                    ],
                    "values": [[0.0] for _ in sample_ids],
                    "target_names": ["protein"],
                }
            )
        artifacts = []
        artifact_handles = {}
        if is_model and phase == "REFIT":
            artifact_id = "artifact:model.base.python.smoke"
            artifacts.append(
                {
                    "id": artifact_id,
                    "kind": "python_smoke_model",
                    "controller_id": node_plan["controller_id"],
                    "backend": None,
                    "uri": None,
                    "content_fingerprint": None,
                    "size_bytes": 8,
                    "plugin": None,
                    "plugin_version": None,
                }
            )
            artifact_handles[artifact_id] = {
                "handle": self._handle(),
                "kind": "artifact",
                "owner_controller": node_plan["controller_id"],
            }
        output_port = "oof" if is_model else "x_out"
        outputs = {
            output_port: {
                "handle": self._handle(),
                "kind": "prediction" if is_model else "data",
                "owner_controller": node_plan["controller_id"],
            }
        }
        if is_model and self._explicit_model_ports:
            outputs["probability"] = {
                "handle": self._handle(),
                "kind": "prediction",
                "owner_controller": node_plan["controller_id"],
            }
        explanations = []
        if is_model and phase == "EXPLAIN":
            explanations.append(
                {
                    "producer_node": node_id,
                    "producer_port": "oof",
                    "method": "shap",
                    "target_name": "protein",
                    "payload": {
                        "feature_names": ["feature:1"],
                        "values": [[0.0] for _ in sample_ids],
                    },
                }
            )
        return {
            "node_id": node_id,
            "outputs": outputs,
            "predictions": predictions,
            "observation_predictions": [],
            "aggregated_predictions": [],
            "explanations": explanations,
            "shape_deltas": [],
            "artifacts": artifacts,
            "artifact_handles": artifact_handles,
            "fit_influence_diagnostics": [],
            "regression_targets": regression_targets,
            "lineage": {
                "record_id": (
                    f"lineage:{node_id}:{phase}:"
                    f"{task['variant_id'] or 'base'}:{task['fold_id'] or 'full'}"
                ),
                "run_id": task["run_id"],
                "node_id": node_id,
                "phase": phase,
                "controller_id": node_plan["controller_id"],
                "controller_version": node_plan["controller_version"],
                "variant_id": task["variant_id"],
                "fold_id": task["fold_id"],
                "branch_path": task["branch_path"],
                "input_lineage": [],
                "artifact_refs": artifacts,
                "params_fingerprint": node_plan["params_fingerprint"],
                "data_model_shape_fingerprint": None,
                "aggregation_policy_fingerprint": None,
                "seed": task["seed"],
                "unsafe_flags": [],
                "metrics": {},
            },
        }


class TrainingResultTests(unittest.TestCase):
    def _run_audit_training(self, callback: Any) -> dag_ml.TrainingResult:
        fixture = json.loads((REPO / "examples/fixtures/training/python_training_smoke.v1.json").read_text())
        return dag_ml.execute_training(
            fixture["request"], fixture["data_envelopes"], fixture["relations"],
            fixture["training_influence"], callback, outcome_id="outcome:audit",
            run_id="run:audit", bundle_id="bundle:audit",
        )

    def test_callback_interrupts_keep_their_python_exception_type(self) -> None:
        for exception in (KeyboardInterrupt, SystemExit):
            with self.subTest(exception=exception):
                def callback(_task: Any) -> Any:
                    raise exception("audit interrupt")
                with self.assertRaises(exception):
                    self._run_audit_training(callback)

    def test_callback_errors_include_type_and_traceback(self) -> None:
        def callback(_task: Any) -> Any:
            raise ValueError("audit callback error")
        with self.assertRaises(dag_ml.DagMlError) as caught:
            self._run_audit_training(callback)
        self.assertIn("ValueError", str(caught.exception))
        self.assertIn("Traceback", str(caught.exception))

    def test_nonfinite_callback_values_are_rejected_before_becoming_null(self) -> None:
        success = _SuccessfulTrainingCallback()
        def callback(task: Any) -> Any:
            result = success(task)
            # This optional field would otherwise become JSON null via depythonize.
            result["lineage"]["metrics"]["optional_probe"] = float("nan")
            return result
        with self.assertRaisesRegex(dag_ml.DagMlError, "non-finite"):
            self._run_audit_training(callback)

    def test_reentrant_training_result_access_fails_without_blocking_replay(self) -> None:
        success = _SuccessfulTrainingCallback()
        attached: list[dag_ml.TrainingResult] = []
        errors: list[str] = []
        def callback(task: Any) -> Any:
            if attached:
                try:
                    attached[0].detach()
                except dag_ml.DagMlError as error:
                    errors.append(str(error))
            return success(task)
        result = self._run_audit_training(callback)
        attached.append(result)
        try:
            fixture = json.loads((REPO / "examples/fixtures/training/python_training_smoke.v1.json").read_text())
            result.replay(
                self._predict_replay_request(result.outcome.to_dict(), fixture["data_envelopes"]),
                fixture["data_envelopes"], outcome_id="replay:audit", run_id="run:audit.replay",
            )
            self.assertTrue(errors)
            self.assertTrue(all("busy" in error for error in errors))
        finally:
            result.detach()

    def test_public_training_exports_generic_raw_artifacts_and_refuses_bad_payloads(
        self,
    ) -> None:
        fixture = json.loads(
            (
                REPO / "examples/fixtures/training/python_training_smoke.v1.json"
            ).read_text()
        )
        payload = b"generic-raw-state"
        for supplied in (payload, bytearray(payload), b"tampered", None):
            callback = _SuccessfulTrainingCallback()

            def operator(
                task: dict[str, Any],
                callback: _SuccessfulTrainingCallback = callback,
            ) -> dict[str, Any]:
                result = callback(task)
                for artifact in result["artifacts"]:
                    artifact.update(
                        backend="raw",
                        uri="artifacts/generic-test.bin",
                        content_fingerprint=hashlib.sha256(payload).hexdigest(),
                        size_bytes=len(payload),
                    )
                result["lineage"]["artifact_refs"] = result["artifacts"]
                return result

            exports: list[str] = []

            def export(
                message: dict[str, Any],
                supplied: bytes | bytearray | None = supplied,
                exports: list[str] = exports,
            ) -> bytes | bytearray:
                self.assertEqual(message["operation"], "export")
                exports.append(message["artifact_id"])
                assert supplied is not None
                return supplied

            def run(
                artifact_callback: Any = export if supplied is not None else None,
            ) -> dag_ml.TrainingResult:
                return dag_ml.execute_training(
                    fixture["request"],
                    fixture["data_envelopes"],
                    fixture["relations"],
                    fixture["training_influence"],
                    operator,
                    outcome_id="outcome:python.raw",
                    run_id="run:python.raw",
                    bundle_id="bundle:python.raw",
                    artifact_callback=artifact_callback,
                )

            if supplied == payload:
                result = run()
                try:
                    raw = result.execution_bundle.to_dict()["raw_artifact_payloads"]
                    self.assertEqual(len(exports), 1)
                    self.assertEqual(raw[exports[0]], list(payload))
                finally:
                    result.detach()
            else:
                with self.assertRaises(dag_ml.DagMlError):
                    run()

    def _predict_replay_request(
        self,
        outcome: dict[str, Any],
        data_envelopes: dict[str, Any],
    ) -> dict[str, Any]:
        request = {
            "schema_version": 1,
            "request_id": "replay:python.public.predict",
            "source_outcome_fingerprint": outcome["outcome_fingerprint"],
            "phase": "PREDICT",
            "data_envelope_keys": sorted(data_envelopes),
            "output_binding_ids": sorted(
                output["binding"]["binding_id"] for output in outcome["outputs"]
            ),
            "request_fingerprint": "0" * 64,
        }
        request["request_fingerprint"] = fingerprint_without(
            request, "request_fingerprint"
        )
        return request

    def _package_replay_request(
        self,
        package: dict[str, Any],
        data_envelopes: dict[str, Any],
        *,
        phase: str,
    ) -> dict[str, Any]:
        request = {
            "schema_version": 1,
            "request_id": f"replay:python.public.package.{phase.lower()}",
            "source_outcome_fingerprint": package["training_outcome"][
                "outcome_fingerprint"
            ],
            "phase": phase,
            "data_envelope_keys": sorted(data_envelopes),
            "output_binding_ids": sorted(
                binding["binding_id"] for binding in package["output_bindings"]
            ),
            "request_fingerprint": "0" * 64,
        }
        request["request_fingerprint"] = fingerprint_without(
            request, "request_fingerprint"
        )
        return request

    def _package_predict_replay_request(
        self,
        package: dict[str, Any],
        data_envelopes: dict[str, Any],
    ) -> dict[str, Any]:
        return self._package_replay_request(package, data_envelopes, phase="PREDICT")

    def _sidecar_artifact_handles(
        self, package: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        return {
            record["artifact"]["id"]: {
                "handle": 10_000 + index,
                "kind": "artifact",
                "owner_controller": record["controller_id"],
            }
            for index, record in enumerate(
                package["execution_bundle"]["refit_artifacts"], start=1
            )
        }

    def _with_explain_phase_support(self, request: dict[str, Any]) -> dict[str, Any]:
        explainable = json.loads(json.dumps(request))

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                if "PREDICT" in value and "EXPLAIN" not in value:
                    value.append("EXPLAIN")
                for child in value:
                    visit(child)

        visit(explainable)
        explainable["request_fingerprint"] = "0" * 64
        return dag_ml.sign_training_request(explainable).to_dict()

    def test_retired_hpo_operations_refuse_before_callbacks(self) -> None:
        fixture = json.loads(
            (REPO / "examples/fixtures/training/python_training_smoke.v1.json").read_text()
        )
        request = fixture["request"]
        calls = []
        for operation in ({"schema_version": 2, "trials": 4},
                          {"schema_version": 3, "scope": "fold", "trials": 4}):
            with self.subTest(operation=operation):
                request["campaign"]["metadata"]["methods_hpo_operation"] = operation
                request["request_fingerprint"] = fingerprint_without(request, "request_fingerprint")
                with self.assertRaisesRegex(dag_ml.DagMlError, "retired key 'methods_hpo_operation'"):
                    dag_ml.execute_training(
                        request, fixture["data_envelopes"], fixture["relations"],
                        fixture["training_influence"], calls.append,
                        outcome_id="outcome:old", run_id="run:old", bundle_id="bundle:old",
                    )
                self.assertEqual(calls, [])

    def test_ordinary_bundle_refuses_retired_parent_fingerprint(self) -> None:
        outcome = json.loads(
            (REPO / "examples/fixtures/training/training_outcome_refit.v1.json").read_text()
        )
        bundle = outcome["execution_bundle"]
        dag_ml.validate_execution_bundle_json(json.dumps(bundle))
        key = "methods_hpo_resumed_from_package_fingerprint"
        bundle["metadata"][key] = "a" * 64
        with self.assertRaisesRegex(dag_ml.DagMlError, f"retired key '{key}'"):
            dag_ml.validate_execution_bundle_json(json.dumps(bundle))

    def test_public_facade_executes_native_training_success(self) -> None:
        fixture = json.loads(
            (
                REPO / "examples/fixtures/training/python_training_smoke.v1.json"
            ).read_text(encoding="utf-8")
        )
        callback = _SuccessfulTrainingCallback()

        result = dag_ml.execute_training(
            fixture["request"],
            fixture["data_envelopes"],
            fixture["relations"],
            fixture["training_influence"],
            callback,
            outcome_id="outcome:python.public.smoke",
            run_id="run:python.public.smoke",
            bundle_id="bundle:python.public.smoke",
            diagnostics={"binding": "public_python_facade"},
        )

        outcome = result.outcome.to_dict()
        self.assertGreater(callback.call_count, 0)
        self.assertEqual(outcome["outcome_id"], "outcome:python.public.smoke")
        self.assertEqual(outcome["refit"]["status"], "completed")
        self.assertEqual(outcome["replayable_phases"], ["PREDICT"])
        self.assertTrue(result.score_set["reports"])
        self.assertEqual(len(result.outputs), 1)
        self.assertEqual(result.process_local_artifact_count, 1)
        package = result.export_portable_predictor_package(
            "predictor:python.public.package"
        ).to_dict()
        self.assertEqual(package["package_id"], "predictor:python.public.package")
        self.assertEqual(
            package["training_outcome"]["outcome_fingerprint"],
            outcome["outcome_fingerprint"],
        )
        self.assertEqual(
            len(package["artifact_bindings"]),
            len(outcome["execution_bundle"]["refit_artifacts"]),
        )
        output_id = package["output_bindings"][0]["binding_id"]
        selected_output = dag_ml.select_portable_output(package, output_id)
        self.assertEqual(selected_output["package_id"], package["package_id"])
        self.assertEqual(
            selected_output["package_fingerprint"], package["package_fingerprint"]
        )
        self.assertEqual(
            selected_output["output_binding"], package["output_bindings"][0]
        )
        self.assertEqual(
            dag_ml.PortablePredictorPackage(package).select_output(output_id),
            selected_output,
        )
        with self.assertRaises(dag_ml.DagMlError):
            dag_ml.select_portable_output(package, "output:missing")
        self.assertTrue(
            all(
                binding["load_mode"] == "host_sidecar"
                for binding in package["artifact_bindings"]
            )
        )
        self.assertEqual(
            dag_ml.PortablePredictorPackage(
                result.portable_predictor_package_json(
                    "predictor:python.public.package.raw"
                )
            ).to_dict()["package_id"],
            "predictor:python.public.package.raw",
        )
        self.assertTrue(result.is_attached)
        self.assertTrue(result.detach())
        self.assertFalse(result.is_attached)
        self.assertIsNone(result.process_local_artifact_count)
        self.assertEqual(result.outcome.to_dict(), outcome)

    def test_public_facade_signs_training_request(self) -> None:
        fixture = json.loads(
            (
                REPO / "examples/fixtures/training/python_training_smoke.v1.json"
            ).read_text(encoding="utf-8")
        )
        unsigned = json.loads(json.dumps(fixture["request"]))
        unsigned["request_fingerprint"] = "0" * 64

        signed = dag_ml.sign_training_request(unsigned)

        self.assertEqual(
            signed.to_dict()["request_fingerprint"],
            fixture["request"]["request_fingerprint"],
        )
        self.assertEqual(
            signed.project().to_dict()["request_id"], unsigned["request_id"]
        )

    def test_public_facade_serializes_conformal_policy_enums_as_json(self) -> None:
        outcome = json.loads(
            (
                REPO / "examples/fixtures/training/training_outcome_refit.v1.json"
            ).read_text(encoding="utf-8")
        )
        replay = json.loads(
            (
                REPO
                / "examples/fixtures/training/replay/training_replay_outcome_predict.v1.json"
            ).read_text(encoding="utf-8")
        )
        native = _FakeNativeTrainingResult(outcome)
        result = dag_ml.TrainingResult(native)

        calibration = result.attach_conformal_calibration(
            replay,
            binding_id="binding:model.oof",
            calibration_relations={"records": []},
            truth={"sample_ids": ["sample:calibration:1"], "values": [[1.0]]},
            coverages=[0.8, 0.95],
        )

        self.assertEqual(calibration["calibration_id"], "calibration:python.fake")
        assert native.conformal_call is not None
        self.assertEqual(json.loads(native.conformal_call[-2]), "marginal")
        self.assertEqual(json.loads(native.conformal_call[-1]), "error")

    def test_public_facade_filters_explicit_multi_prediction_port_outputs(self) -> None:
        fixture = json.loads(
            (
                REPO
                / "examples/fixtures/training/python_training_multiport_smoke.v1.json"
            ).read_text(encoding="utf-8")
        )
        callback = _SuccessfulTrainingCallback(explicit_model_ports=True)

        result = dag_ml.execute_training(
            fixture["request"],
            fixture["data_envelopes"],
            fixture["relations"],
            fixture["training_influence"],
            callback,
            outcome_id="outcome:python.public.multiport",
            run_id="run:python.public.multiport",
            bundle_id="bundle:python.public.multiport",
            diagnostics={"binding": "public_python_facade_multiport"},
        )

        outcome = result.outcome.to_dict()
        self.assertGreater(callback.call_count, 0)
        self.assertEqual(len(result.outputs), 1)
        output = result.outputs[0]
        self.assertEqual(output["binding"]["node_id"], "model:base")
        self.assertEqual(output["binding"]["port_name"], "oof")
        self.assertTrue(output["predictions"])
        self.assertTrue(
            all(
                block["producer_node"] == "model:base"
                and block.get("producer_port") == "oof"
                and block["partition"] == "final"
                and block["fold_id"] is None
                for block in output["predictions"]
            )
        )
        self.assertTrue(
            any(
                report["producer_node"] == "model:base"
                and report.get("producer_port") == "probability"
                for report in result.score_set["reports"]
            )
        )
        self.assertEqual(result.outcome.to_dict(), outcome)

    def test_public_facade_replays_attached_training_result_predict(self) -> None:
        fixture = json.loads(
            (
                REPO
                / "examples/fixtures/training/python_training_multiport_smoke.v1.json"
            ).read_text(encoding="utf-8")
        )
        callback = _SuccessfulTrainingCallback(explicit_model_ports=True)

        result = dag_ml.execute_training(
            fixture["request"],
            fixture["data_envelopes"],
            fixture["relations"],
            fixture["training_influence"],
            callback,
            outcome_id="outcome:python.public.replay.source",
            run_id="run:python.public.replay.source",
            bundle_id="bundle:python.public.replay.source",
        )
        source_outcome = result.outcome.to_dict()
        replay_request = self._predict_replay_request(
            source_outcome, fixture["data_envelopes"]
        )

        replay_outcome = result.replay(
            replay_request,
            fixture["data_envelopes"],
            outcome_id="outcome:python.public.replay.predict",
            run_id="run:python.public.replay.predict",
        ).to_dict()

        self.assertEqual(replay_outcome["phase"], "PREDICT")
        self.assertEqual(
            replay_outcome["source_training_outcome"]["outcome_fingerprint"],
            source_outcome["outcome_fingerprint"],
        )
        self.assertEqual(
            replay_outcome["replay_request_fingerprint"],
            replay_request["request_fingerprint"],
        )
        self.assertEqual(len(replay_outcome["outputs"]), 1)
        output = replay_outcome["outputs"][0]
        self.assertEqual(output["binding"]["port_name"], "oof")
        self.assertTrue(output["predictions"])
        self.assertTrue(
            all(
                block["producer_node"] == "model:base"
                and block.get("producer_port") == "oof"
                and block["partition"] == "final"
                and block["fold_id"] is None
                for block in output["predictions"]
            )
        )
        self.assertFalse(replay_outcome["explanations"])
        self.assertEqual(replay_outcome["prediction_cache_store"], False)

        self.assertTrue(result.detach())
        with self.assertRaisesRegex(dag_ml.DagMlError, "detached"):
            result.replay(
                replay_request,
                fixture["data_envelopes"],
                outcome_id="outcome:python.public.replay.detached",
                run_id="run:python.public.replay.detached",
            )

    def test_public_facade_replays_loaded_predictor_package_predict(self) -> None:
        fixture = json.loads(
            (
                REPO
                / "examples/fixtures/training/python_training_multiport_smoke.v1.json"
            ).read_text(encoding="utf-8")
        )
        training_callback = _SuccessfulTrainingCallback(explicit_model_ports=True)

        result = dag_ml.execute_training(
            fixture["request"],
            fixture["data_envelopes"],
            fixture["relations"],
            fixture["training_influence"],
            training_callback,
            outcome_id="outcome:python.public.package.source",
            run_id="run:python.public.package.source",
            bundle_id="bundle:python.public.package.source",
        )
        package = result.export_portable_predictor_package(
            "predictor:python.public.package.replay"
        ).to_dict()
        replay_request = self._package_predict_replay_request(
            package, fixture["data_envelopes"]
        )
        artifact_handles = self._sidecar_artifact_handles(package)

        self.assertTrue(result.detach())
        replay_callback = _SuccessfulTrainingCallback(explicit_model_ports=True)
        trusted = fixture["request"]["controller_manifests"]
        for untrusted in ([], [{**manifest, "controller_version": "999.0.0"} for manifest in trusted]):
            with self.subTest(trusted=untrusted):
                with self.assertRaises(dag_ml.DagMlError):
                    dag_ml.replay_loaded_predictor_package(
                        dag_ml.PortablePredictorPackage(json.dumps(package)),
                        replay_request, fixture["data_envelopes"], artifact_handles, replay_callback,
                        outcome_id="outcome:python.public.package.untrusted",
                        run_id="run:python.public.package.untrusted",
                        trusted_controller_manifests=untrusted,
                    )
                self.assertEqual(replay_callback.call_count, 0)
        replay_outcome = dag_ml.replay_loaded_predictor_package(
            package,
            replay_request,
            fixture["data_envelopes"],
            artifact_handles,
            replay_callback,
            outcome_id="outcome:python.public.package.predict",
            run_id="run:python.public.package.predict",
            trusted_controller_manifests=trusted,
        ).to_dict()

        self.assertGreater(replay_callback.call_count, 0)
        self.assertEqual(replay_outcome["phase"], "PREDICT")
        self.assertEqual(
            replay_outcome["source_training_outcome"],
            package["training_outcome"],
        )
        self.assertEqual(
            replay_outcome["replay_request_fingerprint"],
            replay_request["request_fingerprint"],
        )
        self.assertEqual(
            [output["binding"]["binding_id"] for output in replay_outcome["outputs"]],
            replay_request["output_binding_ids"],
        )
        output = replay_outcome["outputs"][0]
        self.assertEqual(output["binding"]["port_name"], "oof")
        self.assertTrue(output["predictions"])
        self.assertTrue(
            all(
                block["producer_node"] == "model:base"
                and block.get("producer_port") == "oof"
                and block["partition"] == "final"
                and block["fold_id"] is None
                for block in output["predictions"]
            )
        )
        self.assertFalse(replay_outcome["explanations"])
        self.assertEqual(replay_outcome["prediction_cache_store"], False)

    def test_public_facade_replays_loaded_predictor_package_explain(self) -> None:
        fixture = json.loads(
            (
                REPO
                / "examples/fixtures/training/python_training_multiport_smoke.v1.json"
            ).read_text(encoding="utf-8")
        )
        fixture["request"] = self._with_explain_phase_support(fixture["request"])
        training_callback = _SuccessfulTrainingCallback(explicit_model_ports=True)

        result = dag_ml.execute_training(
            fixture["request"],
            fixture["data_envelopes"],
            fixture["relations"],
            fixture["training_influence"],
            training_callback,
            outcome_id="outcome:python.public.package.explain.source",
            run_id="run:python.public.package.explain.source",
            bundle_id="bundle:python.public.package.explain.source",
        )
        self.assertEqual(
            result.outcome.to_dict()["replayable_phases"], ["PREDICT", "EXPLAIN"]
        )
        package = result.export_portable_predictor_package(
            "predictor:python.public.package.explain"
        ).to_dict()
        replay_request = self._package_replay_request(
            package,
            fixture["data_envelopes"],
            phase="EXPLAIN",
        )
        artifact_handles = self._sidecar_artifact_handles(package)

        self.assertTrue(result.detach())
        replay_callback = _SuccessfulTrainingCallback(explicit_model_ports=True)
        replay_outcome = dag_ml.replay_loaded_predictor_package(
            package,
            replay_request,
            fixture["data_envelopes"],
            artifact_handles,
            replay_callback,
            outcome_id="outcome:python.public.package.explain",
            run_id="run:python.public.package.explain",
        ).to_dict()

        self.assertGreater(replay_callback.call_count, 0)
        self.assertEqual(replay_outcome["phase"], "EXPLAIN")
        self.assertEqual(
            replay_outcome["source_training_outcome"],
            package["training_outcome"],
        )
        self.assertEqual(
            replay_outcome["replay_request_fingerprint"],
            replay_request["request_fingerprint"],
        )
        self.assertTrue(replay_outcome["outputs"])
        self.assertTrue(replay_outcome["explanations"])
        self.assertTrue(
            all(
                block["producer_node"] == "model:base"
                and block.get("producer_port") == "oof"
                and block["partition"] == "final"
                and block["fold_id"] is None
                for output in replay_outcome["outputs"]
                for block in output["predictions"]
            )
        )
        self.assertEqual(replay_outcome["explanations"][0]["method"], "shap")
        self.assertEqual(replay_outcome["prediction_cache_store"], False)

    def test_facade_keeps_portable_views_after_explicit_detach(self) -> None:
        outcome = json.loads(
            (
                REPO / "examples/fixtures/training/training_outcome_refit.v1.json"
            ).read_text(encoding="utf-8")
        )
        result = dag_ml.TrainingResult(_FakeNativeTrainingResult(outcome))

        self.assertTrue(result.is_attached)
        self.assertEqual(result.process_local_artifact_count, 1)
        self.assertEqual(result.outcome.to_dict(), outcome)
        self.assertEqual(result.execution_bundle.to_dict(), outcome["execution_bundle"])
        self.assertEqual(result.score_set, outcome["score_set"])
        self.assertEqual(result.outputs, outcome["outputs"])
        self.assertEqual(
            result.artifacts, outcome["execution_bundle"]["refit_artifacts"]
        )

        self.assertTrue(result.detach())
        self.assertFalse(result.is_attached)
        self.assertIsNone(result.process_local_artifact_count)
        self.assertFalse(result.detach())
        self.assertEqual(result.outcome.to_dict(), outcome)

    def test_raw_entry_point_rejects_duplicate_envelope_keys(self) -> None:
        request = (
            REPO / "examples/fixtures/training/training_request_refit.v1.json"
        ).read_text(encoding="utf-8")
        with self.assertRaisesRegex(dag_ml.DagMlError, "duplicate JSON object key"):
            dag_ml.execute_training_json(
                request,
                '{"model:base.x":{},"model:base.x":{}}',
                '{"records":[]}',
                "{}",
                lambda _task: {},
                "outcome:duplicate",
                "run:duplicate",
                "bundle:duplicate",
            )


if __name__ == "__main__":
    unittest.main()
