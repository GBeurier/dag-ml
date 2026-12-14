#!/usr/bin/env python3
"""Generate the synthetic initial full-refit procedure record fixture.

A deterministic pure-Python host controller (no backend library) runs two
initial full refits of the same declared recipe through DAG-ML. Its procedure
outputs cover every typed kind and the values a lossy encoding would change:
``0.1 + 0.2``, a signed zero, an int64 above 2^53, and NFC/NFD text. The
fixture holds the package, its results-only record, the record of the second
re-fit, and review counterexamples whose fingerprints were recomputed with
TCV1 so only the result digests and the package can refuse them.

The ``procedure_only`` section is a model-free capture: one ``chart`` step runs
the procedure on its raw named input. Its package publishes no artifact,
payload, prediction or target proof, and binds input identities instead of
training identities.

The ``procedure_reference`` section is a model-free capture whose chart
procedure binds the ``target_domain`` reference role to a second raw input
(``x_reference``): package and record carry the reference identity and its
ordered rows, disjoint from the procedure rows.

The values are synthetic contract evidence, not backend results.

Usage: PYTHONPATH=<dag_ml wheel> generate_initial_refit_procedure_fixture.py [--check]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

import dag_ml  # noqa: E402

CONTROLLER = "controller:example.python.procedure-host"

NODE = "model:snv_pls"

LEAKAGE = {"split_unit": "sample", "forbid_origin_cross_fold": True,
           "allow_observation_split_with_shared_target": False,
           "require_group_ids": False, "unsafe_flags": []}

AGGREGATION = {"aggregation_level": "sample", "method": "mean", "weights": "none",
               "emit_parallel_metrics": True, "selection_metric_level": "sample",
               "store_raw_predictions": True, "store_aggregated_predictions": True}

PROCEDURE_REPRESENTATION = "procedure_result"

CHART_CONTROLLER = "controller:example.python.diagnostic-chart"
CHART_NODE = "chart:diagnostic"
ROLE, PORT = "target_domain", "x_reference"
REFERENCE_KEY = f"{CHART_NODE}.{PORT}"

def tcv1(value: Any) -> str:
    """DAG-ML TCV1 typed canonical fingerprint (independent implementation)."""
    def length(n: int) -> bytes:
        return struct.pack(">Q", n)

    def enc(item: Any) -> bytes:
        if item is None:
            return b"N"
        if type(item) is bool:
            return b"T" if item else b"F"
        if type(item) is int:
            raw = str(item).encode()
            return b"I" + length(len(raw)) + raw
        if type(item) is float:
            assert math.isfinite(item)
            return b"D" + struct.pack(">d", 0.0 if item == 0.0 else item)
        if type(item) is str:
            raw = unicodedata.normalize("NFC", item).encode()
            return b"S" + length(len(raw)) + raw
        if type(item) is list:
            return b"A" + length(len(item)) + b"".join(enc(v) for v in item)
        pairs = sorted(((unicodedata.normalize("NFC", k), v) for k, v in item.items()),
                       key=lambda pair: pair[0].encode())
        return b"O" + length(len(pairs)) + b"".join(enc(k) + enc(v) for k, v in pairs)
    return hashlib.sha256(b"DAGML-TCV1\0" + enc(value)).hexdigest()

def _f64_bits(value: Any) -> bytes:
    if value == "NaN":
        return struct.pack(">Q", 0x7FF8000000000000)
    number = {"Infinity": math.inf, "-Infinity": -math.inf}.get(value, value)
    return struct.pack(">d", float(number))

def result_fingerprint(result: dict[str, Any]) -> str:
    """Documented procedure result digest, recomputed without DAG-ML."""
    preimage = {key: result[key] for key in (
        "output_id", "node_id", "port_name", "phase", "operator", "input_port", "params", "sample_ids")}
    # Reference roles enter the identity only when bound, so X-only digests are unchanged.
    preimage.update({key: result[key] for key in ("role_inputs", "role_sample_ids") if result.get(key)})
    identity = tcv1(preimage)
    hasher = hashlib.sha256(b"DAGML-PROCEDURE-RESULT-V1\0" + identity.encode())
    tags = {"double_matrix": 0, "int_vector": 1, "int64_vector": 2, "scalar": 3, "string_vector": 4}
    hasher.update(struct.pack(">Q", len(result["outputs"])))
    for output in result["outputs"]:
        name = output["name"].encode()
        hasher.update(bytes([tags[output["kind"]]]) + struct.pack(">Q", len(name)) + name)
        kind = output["kind"]
        if kind == "scalar":
            hasher.update(_f64_bits(output["value"]))
        elif kind == "double_matrix":
            hasher.update(struct.pack(">QQ", output["rows"], output["cols"]))
            for row in output["values"]:
                for value in row:
                    hasher.update(_f64_bits(value))
        elif kind in ("int_vector", "int64_vector"):
            fmt = ">i" if kind == "int_vector" else ">q"
            hasher.update(struct.pack(">Q", len(output["values"])))
            for value in output["values"]:
                hasher.update(struct.pack(fmt, int(value)))
        else:
            hasher.update(struct.pack(">Q", len(output["values"])))
            for value in output["values"]:
                raw = value.encode()
                hasher.update(struct.pack(">Q", len(raw)) + raw)
    return hasher.hexdigest()

def refingerprint(record: dict[str, Any], results: bool) -> dict[str, Any]:
    if results:
        for result in record["procedure_results"]:
            result["result_fingerprint"] = result_fingerprint(result)
    record["record_fingerprint"] = tcv1({k: v for k, v in record.items() if k != "record_fingerprint"})
    return record

def relations(ids: list[str]) -> dict[str, Any]:
    return {"records": [{"observation_id": f"obs:{sample}", "sample_id": sample} for sample in ids]}

def build_dsl(envelope: dict[str, Any], procedures: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "dsl:qualification.terminal-procedures",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:qualification.terminal-procedures",
        "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
        "data_bindings": [{
            "node_id": NODE, "input_name": "x", "request_id": "nirs4all.regression.x",
            "schema_fingerprint": envelope["schema_fingerprint"],
            "plan_fingerprint": envelope["plan_fingerprint"],
            "relation_fingerprint": envelope["relation_fingerprint"],
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["nir"], "require_relations": True,
        }],
        "steps": [{
            "kind": "model", "id": NODE, "operator": {"type": "backendSnvPls"},
            "params": {"n_components": 5}, "metadata": {"controller_id": CONTROLLER},
            "data_output_ports": [{"name": "x_transformed", "representation": "tabular_numeric"}],
            "terminal_procedures": procedures,
        }],
    }

def manifest(dsl: dict[str, Any], controller_version: str, admitted: list[str], *,
             procedure_port: bool = True) -> list[dict[str, Any]]:
    node = dag_ml.compile_pipeline_dsl_artifact(dsl).graph.to_dict()["nodes"][0]
    outputs = [p for p in node["ports"]["outputs"] if p.get("representation") != PROCEDURE_REPRESENTATION]
    if procedure_port:
        # One `many` metric port implements every declared procedure port.
        outputs.append({"name": "procedures", "kind": "metric", "representation": PROCEDURE_REPRESENTATION,
                        "cardinality": "many", "unit_level": None, "alignment_key": None,
                        "target_level": None, "description": ""})
    return [{
        "controller_id": CONTROLLER, "controller_version": controller_version, "operator_kind": "model",
        "priority": 0, "supported_phases": ["REFIT", "PREDICT"],
        "input_ports": node["ports"]["inputs"], "output_ports": outputs, "data_requirements": None,
        "capabilities": ["deterministic", "thread_safe", "emits_predictions", "emits_artifacts", "stateful"],
        "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable",
        "terminal_procedures": admitted,
    }]

def chart_dsl(envelope: dict[str, Any], method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "dsl:qualification.raw-procedure",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:qualification.raw-procedure",
        "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
        "data_bindings": [{
            "node_id": CHART_NODE, "input_name": "x", "request_id": "n4a.dataset.fit.x",
            "schema_fingerprint": envelope["schema_fingerprint"],
            "plan_fingerprint": envelope["plan_fingerprint"],
            "relation_fingerprint": envelope["relation_fingerprint"],
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["x"], "require_relations": True,
        }],
        "steps": [{
            "kind": "chart", "id": CHART_NODE, "operator": {"type": "backendDiagnosticChart"},
            "metadata": {"controller_id": CHART_CONTROLLER},
            "terminal_procedures": [{"name": "diagnostic", "operator": f"example:{method}",
                                     "input_port": "x", "params": params}],
        }],
    }

def chart_manifest(dsl: dict[str, Any], controller_version: str, admitted: list[str]) -> list[dict[str, Any]]:
    node = dag_ml.compile_pipeline_dsl_artifact(dsl).graph.to_dict()["nodes"][0]
    outputs = [p for p in node["ports"]["outputs"] if p.get("representation") != PROCEDURE_REPRESENTATION]
    outputs.append({"name": "procedures", "kind": "metric", "representation": PROCEDURE_REPRESENTATION,
                    "cardinality": "many", "unit_level": None, "alignment_key": None,
                    "target_level": None, "description": ""})
    return [{
        "controller_id": CHART_CONTROLLER, "controller_version": controller_version, "operator_kind": "chart",
        "priority": 0, "supported_phases": ["REFIT", "PREDICT"],
        "input_ports": node["ports"]["inputs"], "output_ports": outputs, "data_requirements": None,
        "capabilities": ["deterministic"], "fit_scope": "stateless", "rng_policy": "ignores_seed",
        "artifact_policy": "host_only", "terminal_procedures": admitted,
    }]

def binding(input_name: str, request_id: str, envelope: dict[str, Any]) -> dict[str, Any]:
    return {
        "node_id": CHART_NODE, "input_name": input_name, "request_id": request_id,
        "schema_fingerprint": envelope["schema_fingerprint"],
        "plan_fingerprint": envelope["plan_fingerprint"],
        "relation_fingerprint": envelope["relation_fingerprint"],
        "output_representation": "tabular_numeric", "feature_set_id": input_name,
        "source_ids": [input_name], "require_relations": True,
    }

def reference_dsl(envelope: dict[str, Any], reference: dict[str, Any] | None, method: str,
              params: dict[str, Any], roles: dict[str, str] | None = None) -> dict[str, Any]:
    procedure = {"name": "diagnostic", "operator": f"example:{method}", "input_port": "x", "params": params}
    roles = {ROLE: PORT} if roles is None else roles
    if roles:
        procedure["role_inputs"] = roles
    bindings = [binding("x", "n4a.dataset.fit.x", envelope)]
    if reference is not None:
        bindings.append(binding(PORT, f"n4a.dataset.auxiliary.{ROLE}", reference))
    return {
        "id": "dsl:qualification.reference-procedure",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:qualification.reference-procedure",
        "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
        "data_bindings": bindings,
        "steps": [{
            "kind": "chart", "id": CHART_NODE, "operator": {"type": "backendDiagnosticChart"},
            "metadata": {"controller_id": CHART_CONTROLLER},
            "terminal_procedures": [procedure],
        }],
    }

def role_manifest(dsl: dict[str, Any], controller_version: str, admitted: list[str],
                  roles: dict[str, dict[str, str]] | None) -> list[dict[str, Any]]:
    manifests = chart_manifest(dsl, controller_version, admitted)
    if roles:
        manifests[0]["terminal_procedure_roles"] = roles
    return manifests

FIXTURE = REPO / "examples/fixtures/training/initial_full_refit_procedure_record.v1.json"
CONTROLLER_VERSION = "synthetic-procedure-host+fixture.1"
OPERATOR = "example:utilities.hotelling_t2"
IDS = [f"sample:{i}" for i in range(1, 5)]
PROCEDURES = [{"name": "summary", "operator": OPERATOR, "input_port": "x_transformed",
               "params": {"n_components": 2}}]


def synthetic_outputs(rows: int) -> list[dict[str, Any]]:
    return [
        {"kind": "scalar", "name": "sum", "value": 0.1 + 0.2},
        {"kind": "scalar", "name": "signed_zero", "value": -0.0},
        {"kind": "double_matrix", "name": "scores", "rows": rows, "cols": 2,
         "values": [[float(i), -0.5 * i] for i in range(rows)]},
        {"kind": "int_vector", "name": "flags", "values": [i % 2 for i in range(rows)]},
        {"kind": "int64_vector", "name": "counts", "values": ["9007199254740993", -1]},
        {"kind": "string_vector", "name": "labels", "values": ["café", "café"]},
    ]


class SyntheticChartHost:
    """Deterministic chart controller: no fit, no artifact, raw inputs only."""

    def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
        node = task["node_plan"]
        ids = list(task["data_views"]["data:x"]["sample_ids"])
        results = []
        for request in task.get("terminal_procedures", []):
            result = {"port_name": request["port_name"], "sample_ids": ids, "outputs": synthetic_outputs(len(ids))}
            roles = {role: list(task["data_views"][f"data:{port}"]["sample_ids"])
                     for role, port in request.get("role_inputs", {}).items()}
            if roles:
                result["role_sample_ids"] = roles
            results.append(result)
        lineage = {
            "record_id": f"lineage:synthetic:{task['run_id']}:{node['node_id']}", "run_id": task["run_id"],
            "node_id": node["node_id"], "phase": task["phase"], "controller_id": CHART_CONTROLLER,
            "controller_version": node["controller_version"], "variant_id": task["variant_id"],
            "fold_id": None, "branch_path": task["branch_path"], "input_lineage": [], "artifact_refs": [],
            "params_fingerprint": node["params_fingerprint"], "data_model_shape_fingerprint": None,
            "aggregation_policy_fingerprint": None, "seed": task["seed"], "unsafe_flags": [], "metrics": {},
            "loss_attestations": [], "early_stopping_records": [],
        }
        return {
            "node_id": node["node_id"],
            "outputs": {"x_out": {"handle": 1, "kind": "data", "owner_controller": CHART_CONTROLLER}},
            "predictions": [], "regression_targets": [], "artifacts": [], "artifact_handles": {},
            "procedure_results": results,
            "lineage": lineage,
        }

    def artifact_callback(self, message: dict[str, Any]) -> Any:
        raise ValueError(f"the synthetic chart host has no artifact to {message['operation']}")


class SyntheticHost:
    """Deterministic REFIT controller with a tiny portable state."""

    def __init__(self) -> None:
        self.exports: dict[str, bytes] = {}

    def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
        node = task["node_plan"]
        ids = list(task["data_views"]["data:x"]["sample_ids"])
        payload = json.dumps({"state": "synthetic", "rows": len(ids)}, sort_keys=True).encode()
        artifact_id = f"artifact:{node['node_id']}:refit"
        self.exports[artifact_id] = payload
        artifacts = [{"id": artifact_id, "kind": "synthetic_state", "controller_id": CONTROLLER,
                      "backend": "raw", "content_fingerprint": hashlib.sha256(payload).hexdigest(),
                      "size_bytes": len(payload)}]
        outputs = synthetic_outputs(len(ids))
        procedure_results = [{"port_name": request["port_name"], "sample_ids": ids, "outputs": outputs}
                             for request in task.get("terminal_procedures", [])]
        lineage = {
            "record_id": f"lineage:synthetic:{task['run_id']}:{node['node_id']}", "run_id": task["run_id"],
            "node_id": node["node_id"], "phase": task["phase"], "controller_id": CONTROLLER,
            "controller_version": node["controller_version"], "variant_id": task["variant_id"],
            "fold_id": None, "branch_path": task["branch_path"], "input_lineage": [], "artifact_refs": artifacts,
            "params_fingerprint": node["params_fingerprint"], "data_model_shape_fingerprint": None,
            "aggregation_policy_fingerprint": None, "seed": task["seed"], "unsafe_flags": [], "metrics": {},
            "loss_attestations": [], "early_stopping_records": [],
        }
        handle = {"handle": 1, "kind": "model", "owner_controller": CONTROLLER}
        return {
            "node_id": node["node_id"],
            "outputs": {"oof": {"handle": 2, "kind": "prediction", "owner_controller": CONTROLLER},
                        "x_transformed": {"handle": 3, "kind": "data", "owner_controller": CONTROLLER}},
            "predictions": [{"producer_node": node["node_id"], "producer_port": "oof", "partition": "final",
                             "fold_id": None, "sample_ids": ids, "values": [[1.0] for _ in ids],
                             "target_names": ["y"]}],
            "regression_targets": [{"level": "sample", "unit_ids": [{"level": "sample", "id": s} for s in ids],
                                    "values": [[1.0] for _ in ids], "target_names": ["y"]}],
            "artifacts": artifacts, "artifact_handles": {artifact_id: handle},
            "procedure_results": procedure_results, "lineage": lineage,
        }

    def artifact_callback(self, message: dict[str, Any]) -> Any:
        if message["operation"] == "export":
            return self.exports[message["artifact_id"]]
        if message["operation"] == "release":
            return None
        raise ValueError(f"the synthetic host does not {message['operation']}")


def envelope() -> dict[str, Any]:
    training = relations(IDS)
    return {
        "schema_version": 1, "schema_fingerprint": "a" * 64, "plan_fingerprint": "b" * 64,
        "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
        "coordinator_relations": training, "data_content_fingerprint": "c" * 64,
        "target_content_fingerprint": "d" * 64,
    }


def run(package_id: str) -> dict[str, Any]:
    base = envelope()
    dsl = build_dsl(base, PROCEDURES)
    manifests = manifest(dsl, CONTROLLER_VERSION, [OPERATOR])
    host = SyntheticHost()
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, base, manifests, host, "REFIT", training_sample_ids=IDS, package_id=package_id,
        artifact_callback=host.artifact_callback))


def run_procedure_only(package_id: str) -> dict[str, Any]:
    base = {**envelope(), "target_content_fingerprint": None}
    dsl = chart_dsl(base, "utilities.hotelling_t2", {"n_components": 2})
    manifests = chart_manifest(dsl, CONTROLLER_VERSION, [OPERATOR])
    host = SyntheticChartHost()
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, base, manifests, host, "REFIT", training_sample_ids=IDS, package_id=package_id,
        artifact_callback=host.artifact_callback))


REFERENCE_OPERATOR = "example:diagnostics.local_density"
REFERENCE_IDS = [f"reference:{i}" for i in range(1, 4)]


def reference_envelope() -> dict[str, Any]:
    rows = relations(REFERENCE_IDS)
    return {
        "schema_version": 1, "schema_fingerprint": "a" * 64, "plan_fingerprint": "e" * 64,
        "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(rows)),
        "coordinator_relations": rows, "data_content_fingerprint": "f" * 64,
        "target_content_fingerprint": None,
    }


def run_procedure_reference(package_id: str) -> dict[str, Any]:
    base = {**envelope(), "target_content_fingerprint": None}
    dsl = reference_dsl(base, reference_envelope(), "diagnostics.local_density",
                              {"mode": "novelty", "n_neighbors": 2})
    manifests = role_manifest(dsl, CONTROLLER_VERSION, [],
                                        {REFERENCE_OPERATOR: {ROLE: "optional"}})
    host = SyntheticChartHost()
    references = {REFERENCE_KEY: {"envelope": reference_envelope(), "sample_ids": REFERENCE_IDS}}
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, base, manifests, host, "REFIT", training_sample_ids=IDS, package_id=package_id,
        artifact_callback=host.artifact_callback, procedure_references_json=references))


def build() -> dict[str, Any]:
    first, second = run("package:fixture.procedure"), run("package:fixture.procedure.refit")
    record = first["procedure_record"]
    forged = copy.deepcopy(record)
    forged["procedure_results"][0]["outputs"][0]["value"] = 0.3
    reordered = copy.deepcopy(record)
    reordered["procedure_results"][0]["outputs"].reverse()
    dropped = copy.deepcopy(record)
    del dropped["procedure_results"][0]["outputs"][1:]
    signed = copy.deepcopy(record)
    signed["procedure_results"][0]["outputs"][1]["value"] = 0.0
    nfd = copy.deepcopy(record)
    nfd["procedure_results"][0]["outputs"][5]["values"][1] = "café"
    chart = run_procedure_only("package:fixture.procedure.chart")
    chart_again = run_procedure_only("package:fixture.procedure.chart.refit")
    chart_forged = copy.deepcopy(chart["procedure_record"])
    chart_forged["procedure_results"][0]["outputs"][0]["value"] = 0.3
    referenced = run_procedure_reference("package:fixture.procedure.reference")
    referenced_again = run_procedure_reference("package:fixture.procedure.reference")
    reversed_rows = copy.deepcopy(referenced["procedure_record"])
    reversed_rows["procedure_results"][0]["role_sample_ids"][ROLE].reverse()
    reversed_rows["procedure_references"][0]["sample_ids"].reverse()
    return {
        "procedure_reference": {
            "package": referenced["initial_full_refit_package"],
            "record": referenced["procedure_record"],
            "reproduction": referenced_again["procedure_record"],
            # Reference rows reordered in the record and its result, both digests recomputed.
            "reference_rows_reordered_fully_refingerprinted": refingerprint(reversed_rows, results=True),
        },
        "procedure_only": {
            "package": chart["initial_full_refit_package"],
            "record": chart["procedure_record"],
            "reproduction": chart_again["procedure_record"],
            "forged_value_fully_refingerprinted": refingerprint(chart_forged, results=True),
        },
        "description": "Synthetic initial full-refit procedure record: package, results-only record, "
                       "second re-fit record and TCV1-re-fingerprinted counterexamples. Generated by "
                       "scripts/generate_initial_refit_procedure_fixture.py; values are not backend results.",
        "package": first["initial_full_refit_package"],
        "record": record,
        "reproduction": second["procedure_record"],
        "counterexamples": {
            # TCV1 record fingerprint recomputed, stale result digest.
            "forged_value_record_refingerprinted": refingerprint(copy.deepcopy(forged), results=False),
            # Record and result digest recomputed: only the package or a re-fit refuses.
            "forged_value_fully_refingerprinted": refingerprint(forged, results=True),
            "outputs_reordered_fully_refingerprinted": refingerprint(reordered, results=True),
            "outputs_dropped_fully_refingerprinted": refingerprint(dropped, results=True),
            # TCV1 cannot tell these from the original: same record fingerprint.
            "signed_zero_flipped": refingerprint(signed, results=False),
            "nfd_text_normalized": refingerprint(nfd, results=False),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when the committed fixture differs")
    args = parser.parse_args()
    fixture = build()
    text = json.dumps(fixture, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.check:
        if FIXTURE.read_text() != text:
            print(f"{FIXTURE} is stale", file=sys.stderr)
            return 1
        return 0
    FIXTURE.write_text(text)
    print(FIXTURE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
