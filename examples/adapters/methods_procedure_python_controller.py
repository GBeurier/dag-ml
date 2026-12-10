"""In-process Methods host controller with terminal generic procedures.

The host owns the feature buffers, the fitted Methods ``RolePipeline`` and the
procedure execution. DAG-ML owns the schedule, identities, the full-refit
package, the results-only procedure record and replay. Every numerical result
comes from the Methods C ABI through the ``n4m.roles`` binding:
``n4m_role_pipeline_*`` for the model and ``n4m_procedure_run`` for a
procedure. This module only routes buffers and converts the typed native result
entries to the ``procedure_results`` wire shape, in their native order.

Methods result kinds map one to one, without flattening:

========================  ==================  =========================
native entry kind         ``n4m.roles`` value  wire ``kind``
========================  ==================  =========================
scalar (3)                ``float``            ``scalar``
double matrix (0)         2-D ``float64``      ``double_matrix``
int vector (1)            1-D ``int32``        ``int_vector``
int64 vector (2)          1-D ``int64``        ``int64_vector``
string vector (4)         ``list[str]``        ``string_vector``
========================  ==================  =========================

Non-finite doubles use the ``"NaN"``, ``"Infinity"`` and ``"-Infinity"``
tokens; an int64 beyond 2^53 - 1 is its decimal string. A procedure input is
the host buffer behind one declared terminal data port of a model node, or the
raw Data input ``x`` of a ``chart`` node, which fits nothing. A chart procedure
may also bind Methods input roles (``role_inputs``):

- ``target_domain`` (binding input ``X_target``) names a second raw Data input
  of the chart: the host reads that port's view rows from its own reference
  source, passes them as ``X_target`` and reports their order in
  ``role_sample_ids``;
- ``y`` names the procedure input ``x`` itself: the host reads the targets of
  exactly the procedure rows from its own target source, by sample ID and in
  their order, passes them as ``y`` and reports those rows in
  ``role_sample_ids``. DAG-ML requires the target proof of the input;
- ``labels`` and ``groups`` (row-paired roles) each name a ``sample_metadata``
  raw Data input of the chart whose view rows are exactly the procedure rows:
  the host reads one signed int64 value per row from that port's typed source
  (Python ``int`` or NumPy integer, never a float), passes them as an
  ``int64`` array and reports the rows in ``role_sample_ids``.

The ``axis`` role reads feature coordinates from the input's column metadata.
Sample weights are outside this chart profile.

Admission and runtime identity:

- The controller manifest lists ``terminal_procedures`` derived by DAG-ML from
  the loaded Methods manifest (``n4m_terminal_procedure_refs_json``), so DAG-ML
  refuses any other procedure at plan validation, before dispatch.
- ``controller_version`` names the loaded Methods runtime: ABI, version, git
  revision and the SHA-256 of the library file the binding loaded. DAG-ML
  closes it in the plan, package and procedure record. Only the host knows
  which library is loaded, so this host refuses every task and every hydration
  whose signed version differs from its own runtime. That refusal is
  host-owned.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PROCEDURE_REPRESENTATION = "n4m_procedure_result"
STATE_SCHEMA = "dagml.methods.procedure_host.v1"
TRANSFORMED_PORT = "x_transformed"
SAFE_INTEGER = (1 << 53) - 1


def methods_runtime_identity() -> dict[str, str]:
    """ABI, version, revision and file digest of the libn4m the binding loaded."""
    from n4m import _ffi

    lib, path = _ffi.lib, Path(_ffi._loaded_path).resolve()
    abi = ".".join(str(getattr(lib, f"n4m_get_abi_version_{part}")()) for part in ("major", "minor", "patch"))
    identity = {
        "abi": abi,
        "version": ctypes.string_at(lib.n4m_get_version_string()).decode(),
        "revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "library_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "library_path": str(path),
    }
    identity["controller_version"] = (
        f"n4m-abi-{abi}+methods-{identity['version']}+rev.{identity['revision']}"
        f"+lib-sha256.{identity['library_sha256']}"
    )
    return identity


def admitted_procedures() -> list[str]:
    """DAG-ML's X-only generic procedure references for the loaded manifest."""
    import dag_ml
    from n4m.roles._base import manifest

    return json.loads(dag_ml.n4m_terminal_procedure_refs_json(json.dumps(manifest())))


# Procedures whose ``target_domain`` is a separate reference cloud that the
# procedure fits on (or compares against) without pairing its rows with the
# procedure rows. Methods documents: ``local_density`` novelty fits a separate
# reference neighborhood, ``pca_reference_qc`` fits on ``X_target`` only,
# ``spectral_reference_qc`` compares against a supplied frozen reference and
# ``pls_monitoring`` fits PLS on ``X``/``y`` and monitors the ``X_target``
# rows against the control limits of the training rows. ``pca_monitor``
# likewise calibrates on ``X`` and scores a separate monitored population.
# Transfer Metrics is admitted through the paired target domain role. Its
# Procrustes and trustworthiness metrics compare corresponding observations.
REFERENCE_ROLE_PROCEDURES = frozenset({
    "n4m:diagnostics.local_density",
    "n4m:diagnostics.pca_monitor",
    "n4m:diagnostics.pca_reference_qc",
    "n4m:diagnostics.spectral_reference_qc",
    "n4m:diagnostics.pls_monitoring",
})
# The Methods ``y`` of a generic procedure is, by the Methods contract, the
# target of the ``X`` rows, row for row: every candidate whose only role is
# the target is admitted.
TARGET_ROLES = frozenset({"y"})
# The Methods ``labels``/``groups``/``fold_ids`` operands of a generic procedure are, by the
# Methods contract, one signed int64 value per ``X`` row: every candidate whose
# roles are only these and the target is admitted.
PAIRED_ROLES = frozenset({"labels", "groups", "fold_ids"})
PAIRED_DOMAIN = "paired_target_domain"
INPUT_AXIS = "axis"
CHART_INPUT_ROLES = TARGET_ROLES | PAIRED_ROLES | {PAIRED_DOMAIN, INPUT_AXIS}
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1


def admitted_procedure_roles() -> dict[str, dict[str, str]]:
    """Role admission (operator -> role -> usage) this host declares.

    DAG-ML derives the candidates from the loaded manifest (procedures whose only
    inputs are routable roles); the host keeps the procedures whose reference
    semantics it has established (``REFERENCE_ROLE_PROCEDURES``) and those that
    bind the target, row-paired roles or feature coordinates.
    """
    import dag_ml
    from n4m.roles._base import manifest

    candidates = json.loads(dag_ml.n4m_terminal_procedure_role_refs_json(json.dumps(manifest())))
    return {operator: roles for operator, roles in candidates.items()
            if operator in REFERENCE_ROLE_PROCEDURES or set(roles) <= CHART_INPUT_ROLES}


# Methods manifest input role -> keyword of the Methods Python binding
# (``n4m_fit_input_t``).
ROLE_BINDING_INPUTS = {
    "target_domain": "X_target", PAIRED_DOMAIN: "X_target", "y": "y", INPUT_AXIS: INPUT_AXIS,
    **{role: role for role in PAIRED_ROLES},
}


def int64_column(values: list[Any], what: str) -> np.ndarray:
    """Exact signed int64 column; floats, booleans and out-of-range values are refused."""
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{what} must be signed int64 integers, not {type(value).__name__}")
        if not INT64_MIN <= int(value) <= INT64_MAX:
            raise ValueError(f"{what} value {value} does not fit a signed int64")
    return np.asarray([int(value) for value in values], dtype=np.int64)


def _i64(value: int) -> int | str:
    value = int(value)
    return value if abs(value) <= SAFE_INTEGER else str(value)


def _f64(value: float) -> float | str:
    value = float(value)
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def procedure_outputs(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Ordered typed outputs of one native Methods procedure result."""
    outputs = []
    for name, value in result.items():
        if type(value) is float:
            outputs.append({"kind": "scalar", "name": name, "value": _f64(value)})
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            outputs.append({"kind": "string_vector", "name": name, "values": list(value)})
        elif isinstance(value, np.ndarray) and value.dtype == np.float64 and value.ndim == 2:
            rows, cols = value.shape
            outputs.append({"kind": "double_matrix", "name": name, "rows": rows, "cols": cols,
                            "values": [[_f64(cell) for cell in row] for row in value]})
        elif isinstance(value, np.ndarray) and value.dtype == np.int32 and value.ndim == 1:
            outputs.append({"kind": "int_vector", "name": name, "values": [int(v) for v in value]})
        elif isinstance(value, np.ndarray) and value.dtype == np.int64 and value.ndim == 1:
            outputs.append({"kind": "int64_vector", "name": name, "values": [_i64(v) for v in value]})
        else:
            raise TypeError(f"Methods result entry `{name}` has no typed procedure kind")
    return outputs


def run_methods_procedure(operator: str, params: dict[str, Any], matrix: np.ndarray,
                          roles: dict[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    """Run one catalog generic procedure natively; refuse any other method.

    ``roles`` maps a Methods input role to its matrix; each role must be one the
    method declares and one this host routes.
    """
    from n4m.roles import method_class
    from n4m.roles._base import manifest

    if not operator.startswith("n4m:"):
        raise ValueError(f"terminal procedure operator `{operator}` is not a Methods method")
    method_id = operator[len("n4m:"):]
    entry = next((m for m in manifest()["methods"] if m["method_id"] == method_id), None)
    if entry is None or entry["kind"] != "procedure" or "generic" not in entry["roles"]:
        raise ValueError(f"`{method_id}` is not a Methods generic procedure")
    inputs = {}
    if roles and operator not in REFERENCE_ROLE_PROCEDURES and not set(roles) <= CHART_INPUT_ROLES:
        raise ValueError(f"`{method_id}` is not a role procedure of this host")
    for role, values in (roles or {}).items():
        native_role = "target_domain" if role == PAIRED_DOMAIN else role
        if role not in ROLE_BINDING_INPUTS or entry["inputs"].get(native_role, "none") == "none":
            raise ValueError(f"`{method_id}` takes no routable input role `{role}`")
        if role in PAIRED_ROLES and (not isinstance(values, np.ndarray) or values.dtype != np.int64):
            raise TypeError(f"`{method_id}` role `{role}` must be an exact int64 array")
        inputs[ROLE_BINDING_INPUTS[role]] = values
    return procedure_outputs(method_class(method_id)(**params).run(matrix, **inputs))


def model_steps(node_plan: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The signed SNV + PLS recipe of a node; its parameters are the node's."""
    params = node_plan["params"]
    if set(params) != {"n_components"}:
        raise ValueError("the Methods host expects exactly `n_components`")
    return [("preprocessing.scatter.snv", {}),
            ("models.pls.pls_regression", {"n_components": int(params["n_components"])})]


class MethodsProcedureHost:
    """Operator and artifact callbacks of one host controller.

    ``x_rows`` and ``y_rows`` map a sample ID to its host-owned feature row and
    target (a scalar, or a 1-D row of a multi-column target); DAG-ML only sends
    identities. ``allow_fit=False`` makes a
    replay-only consumer that refuses REFIT.
    """

    def __init__(self, controller_id: str, x_rows: dict[str, np.ndarray],
                 y_rows: dict[str, float] | None = None, *, allow_fit: bool = True,
                 port_rows: dict[str, dict[str, np.ndarray]] | None = None,
                 x_axis: np.ndarray | None = None) -> None:
        self.controller_id = controller_id
        self.runtime = methods_runtime_identity()
        self.controller_version = self.runtime["controller_version"]
        self.x_rows, self.y_rows, self.allow_fit = x_rows, y_rows or {}, allow_fit
        self.x_axis = x_axis
        # Host-owned rows of other raw chart inputs (role ports), by port name.
        self.port_rows = port_rows or {}
        self.models: dict[int, Any] = {}
        self.exports: dict[str, bytes] = {}
        self.buffers: dict[int, np.ndarray] = {}
        self.fit_calls = 0
        self.tasks: list[dict[str, Any]] = []
        self.artifact_calls: list[str] = []
        self._next = 1

    def _handle(self, kind: str) -> dict[str, Any]:
        handle, self._next = self._next, self._next + 1
        return {"handle": handle, "kind": kind, "owner_controller": self.controller_id}

    def _matrix(self, sample_ids: list[str]) -> np.ndarray:
        return np.vstack([self.x_rows[sample] for sample in sample_ids])

    def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
        self.tasks.append(task)
        node, phase = task["node_plan"], task["phase"]
        if node["controller_version"] != self.controller_version:
            raise ValueError(
                "loaded Methods runtime differs from the signed controller version: "
                f"{self.controller_version} != {node['controller_version']}")
        view = task["data_views"]["data:x"]
        ids = list(view["sample_ids"])
        matrix = self._matrix(ids)
        if node["kind"] == "chart":
            return self._chart(task, ids, matrix)
        steps = model_steps(node)
        artifacts, artifact_handles, targets = [], {}, []
        if phase == "REFIT":
            if not self.allow_fit:
                raise ValueError("replay-only Methods host refuses to fit")
            from n4m.roles import RolePipeline

            y = np.asarray([self.y_rows[sample] for sample in ids], dtype=float)
            model = RolePipeline(steps).fit(matrix, y)
            self.fit_calls += 1
            payload = json.dumps({
                "schema": STATE_SCHEMA, "node_id": node["node_id"],
                "params_fingerprint": node["params_fingerprint"],
                "controller_version": self.controller_version,
                "steps": [{"method_id": m, "params": p} for m, p in steps],
                "states": [list(state) for _, state, _ in model.export_states()],
            }, sort_keys=True, separators=(",", ":")).encode()
            artifact_id = f"artifact:{node['node_id']}:refit"
            self.exports[artifact_id] = payload
            artifacts = [{"id": artifact_id, "kind": "methods_role_pipeline",
                          "controller_id": self.controller_id, "backend": "raw",
                          "content_fingerprint": hashlib.sha256(payload).hexdigest(),
                          "size_bytes": len(payload)}]
            handle = self._handle("model")
            self.models[handle["handle"]] = model
            artifact_handles = {artifact_id: handle}
            targets = [{"level": "sample", "unit_ids": [{"level": "sample", "id": s} for s in ids],
                        "values": [[float(v)] for v in y], "target_names": ["y"]}]
        elif phase == "PREDICT":
            bindings = list(task["artifact_inputs"])
            if len(bindings) != 1:
                raise ValueError("PREDICT requires exactly one hydrated Methods model")
            handle = task["input_handles"][bindings[0]]
            if handle["owner_controller"] != self.controller_id:
                raise ValueError("foreign model handle")
            model = self.models[handle["handle"]]
        else:
            raise ValueError(f"the Methods host does not run phase {phase}")
        transformed = np.asarray(model.transform(matrix), dtype=float)
        outputs = {"oof": self._handle("prediction")}
        for port in task.get("terminal_data_outputs", []):
            if port != TRANSFORMED_PORT:
                raise ValueError(f"unknown terminal data port `{port}`")
            outputs[port] = self._handle("data")
            self.buffers[outputs[port]["handle"]] = transformed
        procedure_results = []
        for request in task.get("terminal_procedures", []):
            if request["input_port"] != TRANSFORMED_PORT:
                raise ValueError(f"unknown procedure input port `{request['input_port']}`")
            procedure_results.append({
                "port_name": request["port_name"], "sample_ids": ids,
                "outputs": run_methods_procedure(request["operator"], request["params"], transformed),
            })
        predicted = np.asarray(model.predict(matrix), dtype=float).reshape(len(ids), -1)
        lineage = {
            "record_id": f"lineage:methods-procedure-host:{task['run_id']}:{node['node_id']}:{phase}",
            "run_id": task["run_id"], "node_id": node["node_id"], "phase": phase,
            "controller_id": self.controller_id, "controller_version": node["controller_version"],
            "variant_id": task["variant_id"], "fold_id": None, "branch_path": task["branch_path"],
            "input_lineage": [], "artifact_refs": artifacts, "params_fingerprint": node["params_fingerprint"],
            "data_model_shape_fingerprint": None, "aggregation_policy_fingerprint": None,
            "seed": task["seed"], "unsafe_flags": [], "metrics": {},
            "loss_attestations": [], "early_stopping_records": [],
        }
        return {
            "node_id": node["node_id"], "outputs": outputs,
            "predictions": [{"producer_node": node["node_id"], "producer_port": "oof", "partition": "final",
                             "fold_id": None, "sample_ids": ids, "values": predicted.tolist(),
                             "target_names": ["y"]}],
            "regression_targets": targets, "artifacts": artifacts, "artifact_handles": artifact_handles,
            "procedure_results": procedure_results, "lineage": lineage,
        }

    def _chart(self, task: dict[str, Any], ids: list[str], matrix: np.ndarray) -> dict[str, Any]:
        """A chart node fits nothing: its procedures observe its raw Data input.

        The same call serves REFIT and PREDICT. It emits no artifact, model or
        prediction; `x_out` passes the input rows through unchanged.
        """
        node = task["node_plan"]
        if task["phase"] not in ("REFIT", "PREDICT"):
            raise ValueError(f"the Methods host does not run phase {task['phase']}")
        procedure_results = []
        for request in task.get("terminal_procedures", []):
            if request["input_port"] != "x":
                raise ValueError(f"chart procedure input must be `x`, not `{request['input_port']}`")
            roles, role_ids = {}, {}
            for role, port in request.get("role_inputs", {}).items():
                if role == INPUT_AXIS:
                    if (port != "x" or self.x_axis is None or self.x_axis.dtype != np.float64
                            or self.x_axis.shape != (matrix.shape[1],) or not np.isfinite(self.x_axis).all()):
                        raise ValueError("chart procedure axis needs one finite binary64 coordinate per column of x")
                    roles[role] = self.x_axis
                    continue
                if role in TARGET_ROLES:
                    # The targets of exactly the procedure rows, in their order.
                    if port != "x":
                        raise ValueError(f"chart procedure target role `{role}` must read `x`, not `{port}`")
                    missing = [sample for sample in ids if sample not in self.y_rows]
                    if missing:
                        raise ValueError(f"chart procedure target role `{role}` has no target for {missing[:3]}")
                    targets = [np.atleast_1d(np.asarray(self.y_rows[sample], dtype=float)) for sample in ids]
                    if len({target.shape for target in targets}) != 1 or targets[0].ndim != 1:
                        raise ValueError(f"chart procedure target role `{role}` rows differ in shape")
                    roles[role] = np.vstack(targets)
                    role_ids[role] = list(ids)
                    continue
                if port == "x" or port not in self.port_rows:
                    raise ValueError(f"chart procedure role `{role}` port `{port}` has no host source")
                rows = list(task["data_views"][f"data:{port}"]["sample_ids"])
                if role in PAIRED_ROLES:
                    # One exact int64 value per procedure row, in their order.
                    if rows != ids:
                        raise ValueError(f"chart procedure role `{role}` rows differ from the procedure rows")
                    source = self.port_rows[port]
                    missing = [sample for sample in ids if sample not in source]
                    if missing:
                        raise ValueError(f"chart procedure role `{role}` has no value for {missing[:3]}")
                    roles[role] = int64_column([source[sample] for sample in ids], f"chart procedure role `{role}`")
                    role_ids[role] = rows
                    continue
                if role == PAIRED_DOMAIN:
                    if rows != ids:
                        raise ValueError(f"chart procedure role `{role}` rows differ from the procedure rows")
                elif set(rows) & set(ids):
                    raise ValueError(f"chart procedure role `{role}` rows overlap the procedure rows")
                source = self.port_rows[port]
                values = np.vstack([source[sample] for sample in rows])
                if values.shape[1] != matrix.shape[1]:
                    raise ValueError(f"chart procedure role `{role}` has a different feature width")
                roles[role] = values
                role_ids[role] = rows
            result = {
                "port_name": request["port_name"], "sample_ids": ids,
                "outputs": run_methods_procedure(request["operator"], request["params"], matrix, roles),
            }
            if role_ids:
                result["role_sample_ids"] = role_ids
            procedure_results.append(result)
        output = self._handle("data")
        self.buffers[output["handle"]] = matrix
        lineage = {
            "record_id": f"lineage:methods-procedure-host:{task['run_id']}:{node['node_id']}:{task['phase']}",
            "run_id": task["run_id"], "node_id": node["node_id"], "phase": task["phase"],
            "controller_id": self.controller_id, "controller_version": node["controller_version"],
            "variant_id": task["variant_id"], "fold_id": None, "branch_path": task["branch_path"],
            "input_lineage": [], "artifact_refs": [], "params_fingerprint": node["params_fingerprint"],
            "data_model_shape_fingerprint": None, "aggregation_policy_fingerprint": None,
            "seed": task["seed"], "unsafe_flags": [], "metrics": {},
            "loss_attestations": [], "early_stopping_records": [],
        }
        return {
            "node_id": node["node_id"], "outputs": {"x_out": output}, "predictions": [],
            "regression_targets": [], "artifacts": [], "artifact_handles": {},
            "procedure_results": procedure_results, "lineage": lineage,
        }

    def artifact_callback(self, message: dict[str, Any]) -> Any:
        """Export, hydrate and release the portable Methods states."""
        operation = message["operation"]
        self.artifact_calls.append(operation)
        if operation == "export":
            return self.exports[message["artifact_id"]]
        if operation == "release":
            handle = message["handle"]
            if handle["owner_controller"] != self.controller_id:
                raise ValueError("foreign model handle")
            del self.models[handle["handle"]]
            return None
        if operation != "hydrate":
            raise ValueError(f"unknown artifact operation {operation}")
        from n4m.roles import RolePipeline

        request, payload = message["request"], bytes(message["payload"])
        if (request["controller_id"] != self.controller_id
                or hashlib.sha256(payload).hexdigest() != request["artifact"]["content_fingerprint"]):
            raise ValueError("Methods state binding mismatch")
        saved = json.loads(payload)
        if (saved["schema"] != STATE_SCHEMA or saved["node_id"] != request["node_id"]
                or saved["params_fingerprint"] != request["params_fingerprint"]):
            raise ValueError("Methods state differs from the signed node")
        if saved["controller_version"] != self.controller_version:
            raise ValueError(
                "loaded Methods runtime differs from the runtime that fitted this state: "
                f"{self.controller_version} != {saved['controller_version']}")
        steps = [(step["method_id"], step["params"]) for step in saved["steps"]]
        model = RolePipeline.from_states(steps, [bytes(state) for state in saved["states"]])
        handle = self._handle("model")
        self.models[handle["handle"]] = model
        return handle
