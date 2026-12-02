"""Validate runtime task and result pairs, provenance, and process adapter frames."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    dagml_tcv1_sha256,
    require,
    require_identifier,
    require_no_unknown_keys,
    require_non_empty_string,
    require_sha256,
)
from .identity import (
    validate_representation_compatibility_report,
    validate_representation_plan,
    validate_representation_replay_manifest,
)
from .paths import (
    FIT_INFLUENCE_MECHANISMS,
    FIT_INFLUENCE_POLICIES,
)


def validate_data_output_provenance(value: Any, label: str) -> None:
    require(
        isinstance(value, dict), f"{label} data-output provenance must be an object"
    )
    require(value.get("schema_version") == 1, f"{label} schema_version must be 1")
    require_non_empty_string(value.get("producer_node"), f"{label}.producer_node")
    require_non_empty_string(value.get("producer_port"), f"{label}.producer_port")
    require(
        value.get("producer_phase")
        in {"COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"},
        f"{label}.producer_phase is invalid",
    )
    for field in ("variant_id", "fold_id", "feature_namespace"):
        field_value = value.get(field)
        if field_value is not None:
            require_non_empty_string(field_value, f"{label}.{field}")
    for field in (
        "shape_plan_fingerprint",
        "aggregation_policy_fingerprint",
        "feature_schema_fingerprint",
        "relation_delta_fingerprint",
    ):
        field_value = value.get(field)
        if field_value is not None:
            require_sha256(field_value, f"{label}.{field}")
    representation_plan = value.get("representation_plan")
    if representation_plan is not None:
        validate_representation_plan(
            representation_plan, f"{label}.representation_plan"
        )
    representation_replay_manifest = value.get("representation_replay_manifest")
    if representation_replay_manifest is not None:
        validate_representation_replay_manifest(
            representation_replay_manifest,
            f"{label}.representation_replay_manifest",
        )
    representation_compatibility = value.get("representation_compatibility")
    if representation_compatibility is not None:
        validate_representation_compatibility_report(
            representation_compatibility,
            f"{label}.representation_compatibility",
        )
    deltas = value.get("shape_deltas", [])
    require(isinstance(deltas, list), f"{label}.shape_deltas must be an array")
    last_feature_after = None
    for index, delta in enumerate(deltas):
        delta_label = f"{label}.shape_deltas[{index}]"
        require(isinstance(delta, dict), f"{delta_label} must be an object")
        require(
            delta.get("node_id") == value.get("producer_node"),
            f"{delta_label}.node_id must match producer_node",
        )
        require(
            delta.get("kind") in {"row", "feature", "target", "prediction"},
            f"{delta_label}.kind is invalid",
        )
        require_sha256(
            delta.get("before_fingerprint"), f"{delta_label}.before_fingerprint"
        )
        require_sha256(
            delta.get("after_fingerprint"), f"{delta_label}.after_fingerprint"
        )
        if delta.get("kind") == "feature":
            last_feature_after = delta.get("after_fingerprint")
        metadata = delta.get("metadata")
        if metadata is not None:
            require(
                isinstance(metadata, dict), f"{delta_label}.metadata must be an object"
            )
    if last_feature_after is not None:
        require(
            value.get("feature_schema_fingerprint") == last_feature_after,
            f"{label}.feature_schema_fingerprint must match the last feature delta",
        )


def validate_handle_ref(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} handle ref must be an object")
    require(
        isinstance(value.get("handle"), int) and value["handle"] >= 0,
        f"{label}.handle invalid",
    )
    require(
        value.get("kind")
        in {"data", "data_view", "model", "artifact", "prediction", "relation"},
        f"{label}.kind invalid",
    )
    require_identifier(value.get("owner_controller"), f"{label}.owner_controller")


def validate_fit_influence_task(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    requested = value.get("requested_policy")
    effective = value.get("effective_policy")
    mechanism = value.get("mechanism")
    require(requested in FIT_INFLUENCE_POLICIES, f"{label}.requested_policy invalid")
    require(effective in FIT_INFLUENCE_POLICIES, f"{label}.effective_policy invalid")
    require(mechanism in FIT_INFLUENCE_MECHANISMS, f"{label}.mechanism invalid")
    weights = value.get("row_weights", [])
    require(isinstance(weights, list), f"{label}.row_weights must be an array")
    for index, weight in enumerate(weights):
        require(
            isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and weight > 0,
            f"{label}.row_weights[{index}] must be finite and > 0",
        )
    warnings = value.get("warnings", [])
    require(isinstance(warnings, list), f"{label}.warnings must be an array")
    for index, warning in enumerate(warnings):
        require_non_empty_string(warning, f"{label}.warnings[{index}]")
    if effective in {"equal_sample_influence", "backend_loss_weight"}:
        require(weights, f"{label}.{effective} requires row_weights")
    if requested == "strict_weight_support" and effective == "uniform_rows":
        raise ContractError(
            f"{label} strict_weight_support cannot fall back to uniform_rows"
        )


def validate_fit_influence_diagnostic(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    for field in ("requested_policy", "effective_policy"):
        require(value.get(field) in FIT_INFLUENCE_POLICIES, f"{label}.{field} invalid")
    require(
        value.get("mechanism") in FIT_INFLUENCE_MECHANISMS, f"{label}.mechanism invalid"
    )
    require(
        isinstance(value.get("fallback_used", False), bool),
        f"{label}.fallback_used boolean",
    )
    row_weight_count = value.get("row_weight_count", 0)
    require(
        isinstance(row_weight_count, int) and row_weight_count >= 0,
        f"{label}.row_weight_count invalid",
    )
    warnings = value.get("warnings", [])
    require(isinstance(warnings, list), f"{label}.warnings must be an array")
    for index, warning in enumerate(warnings):
        require_non_empty_string(warning, f"{label}.warnings[{index}]")


def validate_node_task(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} NodeTask must be an object")
    require_identifier(value.get("run_id"), f"{label}.run_id")
    node_plan = value.get("node_plan")
    require(isinstance(node_plan, dict), f"{label}.node_plan must be an object")
    require_identifier(node_plan.get("node_id"), f"{label}.node_plan.node_id")
    require_identifier(
        node_plan.get("controller_id"), f"{label}.node_plan.controller_id"
    )
    require_non_empty_string(
        node_plan.get("controller_version"),
        f"{label}.node_plan.controller_version",
    )
    require_non_empty_string(
        node_plan.get("params_fingerprint"),
        f"{label}.node_plan.params_fingerprint",
    )
    require(
        value.get("phase")
        in {"COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"},
        f"{label}.phase invalid",
    )
    variant_id = value.get("variant_id")
    if variant_id is not None:
        require_identifier(variant_id, f"{label}.variant_id")
    variant = value.get("variant")
    if variant is not None:
        require(isinstance(variant, dict), f"{label}.variant must be an object")
        require(variant.get("variant_id") == variant_id, f"{label}.variant_id mismatch")
        require_non_empty_string(
            variant.get("fingerprint"), f"{label}.variant.fingerprint"
        )
        seed = variant.get("seed")
        if seed is not None:
            require(
                isinstance(seed, int) and seed >= 0, f"{label}.variant.seed invalid"
            )
    fold_id = value.get("fold_id")
    if fold_id is not None:
        require_identifier(fold_id, f"{label}.fold_id")
    seed = value.get("seed")
    if seed is not None:
        require(isinstance(seed, int) and seed >= 0, f"{label}.seed invalid")
    for map_name in (
        "input_handles",
        "data_views",
        "prediction_inputs",
        "artifact_inputs",
    ):
        mapping = value.get(map_name, {})
        require(isinstance(mapping, dict), f"{label}.{map_name} must be an object")
    for key, handle in value.get("input_handles", {}).items():
        require_non_empty_string(key, f"{label}.input_handles key")
        validate_handle_ref(handle, f"{label}.input_handles[{key}]")
    fit_influence = value.get("fit_influence")
    if fit_influence is not None:
        validate_fit_influence_task(fit_influence, f"{label}.fit_influence")
    requirements = value.get("required_loss_attestations", [])
    require(
        isinstance(requirements, list),
        f"{label}.required_loss_attestations must be an array",
    )
    roles = node_plan.get("training_losses", [])
    require(
        isinstance(roles, list),
        f"{label}.node_plan.training_losses must be an array",
    )
    active_roles = [
        role
        for role in roles
        if isinstance(role, dict) and value.get("phase") in role.get("phases", [])
    ]
    require(
        len(requirements) == len(active_roles),
        f"{label}.required_loss_attestations count mismatch",
    )
    for index, (attestation, role) in enumerate(zip(requirements, active_roles)):
        requirement_label = f"{label}.required_loss_attestations[{index}]"
        require(
            isinstance(attestation, dict),
            f"{requirement_label} must be an object",
        )
        require(
            attestation.get("node_id") == node_plan.get("node_id"),
            f"{requirement_label}.node_id mismatch",
        )
        require(
            attestation.get("output_id") == role.get("output_id"),
            f"{requirement_label}.output_id mismatch",
        )
        require(
            attestation.get("phase") == value.get("phase"),
            f"{requirement_label}.phase mismatch",
        )
        loss = role.get("loss", {})
        implementation = (
            loss.get("implementation", {}) if isinstance(loss, dict) else {}
        )
        spec = loss.get("spec", {}) if isinstance(loss, dict) else {}
        require(
            attestation.get("loss_id") == spec.get("loss_id"),
            f"{requirement_label}.loss_id mismatch",
        )
        require(
            attestation.get("descriptor_fingerprint")
            == implementation.get("descriptor_fingerprint"),
            f"{requirement_label}.descriptor_fingerprint mismatch",
        )
        require(
            attestation.get("semantic_fingerprint") == spec.get("spec_fingerprint"),
            f"{requirement_label}.semantic_fingerprint mismatch",
        )
        require(
            attestation.get("implementation_fingerprint")
            == implementation.get("implementation_fingerprint"),
            f"{requirement_label}.implementation_fingerprint mismatch",
        )
        require(
            attestation.get("effective_parameters") == spec.get("parameters"),
            f"{requirement_label}.effective_parameters mismatch",
        )
        require(
            attestation.get("reduction") == spec.get("reduction"),
            f"{requirement_label}.reduction mismatch",
        )
        require(
            attestation.get("attestation_fingerprint")
            == dagml_tcv1_sha256(
                {
                    key: field_value
                    for key, field_value in attestation.items()
                    if key != "attestation_fingerprint"
                }
            ),
            f"{requirement_label}.attestation_fingerprint mismatch",
        )


def validate_node_result(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} NodeResult must be an object")
    require_identifier(value.get("node_id"), f"{label}.node_id")
    outputs = value.get("outputs", {})
    require(isinstance(outputs, dict), f"{label}.outputs must be an object")
    for port_name, handle in outputs.items():
        require_non_empty_string(port_name, f"{label}.outputs key")
        validate_handle_ref(handle, f"{label}.outputs[{port_name}]")
    for list_name in ("predictions", "shape_deltas", "artifacts"):
        require(
            isinstance(value.get(list_name, []), list),
            f"{label}.{list_name} must be an array",
        )
    artifact_handles = value.get("artifact_handles", {})
    require(
        isinstance(artifact_handles, dict),
        f"{label}.artifact_handles must be an object",
    )
    for artifact_id, handle in artifact_handles.items():
        require_identifier(artifact_id, f"{label}.artifact_handles key")
        validate_handle_ref(handle, f"{label}.artifact_handles[{artifact_id}]")
    diagnostics = value.get("fit_influence_diagnostics", [])
    require(
        isinstance(diagnostics, list),
        f"{label}.fit_influence_diagnostics must be an array",
    )
    for index, diagnostic in enumerate(diagnostics):
        validate_fit_influence_diagnostic(
            diagnostic,
            f"{label}.fit_influence_diagnostics[{index}]",
        )
    lineage = value.get("lineage")
    require(isinstance(lineage, dict), f"{label}.lineage must be an object")
    for field in ("record_id", "run_id", "node_id", "controller_id"):
        require_identifier(lineage.get(field), f"{label}.lineage.{field}")
    require(
        lineage.get("phase")
        in {"COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"},
        f"{label}.lineage.phase invalid",
    )
    require_non_empty_string(
        lineage.get("controller_version"),
        f"{label}.lineage.controller_version",
    )
    require_non_empty_string(
        lineage.get("params_fingerprint"),
        f"{label}.lineage.params_fingerprint",
    )
    for field in ("variant_id", "fold_id"):
        field_value = lineage.get(field)
        if field_value is not None:
            require_identifier(field_value, f"{label}.lineage.{field}")
    for list_name in ("branch_path", "input_lineage", "artifact_refs", "unsafe_flags"):
        require(
            isinstance(lineage.get(list_name, []), list),
            f"{label}.lineage.{list_name} must be an array",
        )
    metrics = lineage.get("metrics", {})
    require(isinstance(metrics, dict), f"{label}.lineage.metrics must be an object")
    for metric_name, metric_value in metrics.items():
        require_non_empty_string(metric_name, f"{label}.lineage.metrics key")
        require(
            isinstance(metric_value, (int, float)),
            f"{label}.lineage.metrics value numeric",
        )


def validate_node_task_result_pair(task: Any, result: Any, label: str) -> None:
    validate_node_task(task, f"{label}.task")
    validate_node_result(result, f"{label}.result")
    node_plan = task["node_plan"]
    lineage = result["lineage"]
    require(
        result.get("node_id") == node_plan.get("node_id"),
        f"{label} result node mismatch",
    )
    require(
        lineage.get("node_id") == node_plan.get("node_id"),
        f"{label} lineage node mismatch",
    )
    require(
        lineage.get("run_id") == task.get("run_id"), f"{label} lineage run mismatch"
    )
    require(
        lineage.get("phase") == task.get("phase"), f"{label} lineage phase mismatch"
    )
    require(
        lineage.get("controller_id") == node_plan.get("controller_id"),
        f"{label} lineage controller mismatch",
    )
    require(
        lineage.get("controller_version") == node_plan.get("controller_version"),
        f"{label} lineage controller_version mismatch",
    )
    require(
        lineage.get("variant_id") == task.get("variant_id"),
        f"{label} lineage variant mismatch",
    )
    require(
        lineage.get("fold_id") == task.get("fold_id"), f"{label} lineage fold mismatch"
    )
    require(lineage.get("seed") == task.get("seed"), f"{label} lineage seed mismatch")
    require(
        lineage.get("params_fingerprint") == node_plan.get("params_fingerprint"),
        f"{label} lineage params fingerprint mismatch",
    )


def validate_process_adapter_description(value: Any, label: str) -> None:
    require(
        isinstance(value, dict),
        f"{label} process-adapter description must be an object",
    )
    require(value.get("schema_version") == 1, f"{label}.schema_version must be 1")
    require(
        value.get("protocol") == "dag-ml-process-adapter",
        f"{label}.protocol must be dag-ml-process-adapter",
    )
    require_non_empty_string(value.get("adapter_id"), f"{label}.adapter_id")
    modes = value.get("supported_modes")
    require(
        isinstance(modes, list) and modes, f"{label}.supported_modes must be non-empty"
    )
    require(
        len(set(modes)) == len(modes), f"{label}.supported_modes contain duplicates"
    )
    for index, mode in enumerate(modes):
        require(
            mode in {"one_shot", "jsonl"},
            f"{label}.supported_modes[{index}] is invalid",
        )
    capabilities = value.get("capabilities")
    require(
        isinstance(capabilities, list) and capabilities,
        f"{label}.capabilities must be non-empty",
    )
    require(
        len(set(capabilities)) == len(capabilities),
        f"{label}.capabilities contain duplicates",
    )
    for index, capability in enumerate(capabilities):
        require_non_empty_string(capability, f"{label}.capabilities[{index}]")
    for required_capability in ("node_task_json_v1", "node_result_json_v1"):
        require(
            required_capability in capabilities,
            f"{label}.capabilities must include `{required_capability}`",
        )


def validate_process_adapter_frame(
    value: Any,
    label: str,
    task_fixture: Any,
    result_fixture: Any,
) -> None:
    require(isinstance(value, dict), f"{label} process-adapter frame must be an object")
    require(value.get("schema_version") == 1, f"{label}.schema_version must be 1")
    frame_type = value.get("type")
    require(
        frame_type in {"init", "task", "close", "ack", "result", "error"},
        f"{label}.type is not a supported process-adapter frame",
    )

    if frame_type == "init":
        require_no_unknown_keys(
            value,
            {"type", "schema_version", "controller_id", "worker_index", "worker_count"},
            label,
        )
        require_identifier(value.get("controller_id"), f"{label}.controller_id")
        worker_index = value.get("worker_index")
        worker_count = value.get("worker_count")
        require(
            isinstance(worker_index, int) and worker_index >= 0,
            f"{label}.worker_index must be a non-negative integer",
        )
        require(
            isinstance(worker_count, int) and worker_count >= 1,
            f"{label}.worker_count must be a positive integer",
        )
        require(
            worker_index < worker_count,
            f"{label}.worker_index must be lower than worker_count",
        )
        return

    if frame_type == "task":
        require_no_unknown_keys(value, {"type", "schema_version", "task"}, label)
        task = value.get("task")
        validate_node_task(task, f"{label}.task")
        require(
            task == task_fixture,
            f"{label}.task must match the canonical NodeTask fixture",
        )
        return

    if frame_type == "close":
        require_no_unknown_keys(value, {"type", "schema_version"}, label)
        return

    if frame_type == "ack":
        require_no_unknown_keys(value, {"type", "schema_version", "status"}, label)
        require(
            value.get("status") in {"initialized", "closed"},
            f"{label}.status must be initialized or closed",
        )
        return

    if frame_type == "result":
        require_no_unknown_keys(value, {"type", "schema_version", "result"}, label)
        result = value.get("result")
        validate_node_result(result, f"{label}.result")
        require(
            result == result_fixture,
            f"{label}.result must match the canonical NodeResult fixture",
        )
        return

    require_no_unknown_keys(value, {"type", "schema_version", "error"}, label)
    error = value.get("error")
    require(isinstance(error, dict), f"{label}.error must be an object")
    require_no_unknown_keys(error, {"code", "message", "retryable"}, f"{label}.error")
    require_identifier(error.get("code"), f"{label}.error.code")
    require_non_empty_string(error.get("message"), f"{label}.error.message")
    if "retryable" in error:
        require(
            isinstance(error["retryable"], bool),
            f"{label}.error.retryable must be boolean",
        )


def validate_process_adapter_frame_fixtures(
    fixtures: list[tuple[Path, Any]],
    task_fixture: Any,
    result_fixture: Any,
    label: str,
) -> None:
    expected_types = ["init", "task", "result", "ack", "error", "close"]
    observed_types: list[str] = []
    for path, value in fixtures:
        validate_process_adapter_frame(
            value,
            f"{label} {path.name}",
            task_fixture,
            result_fixture,
        )
        observed_types.append(value["type"])
    require(
        observed_types == expected_types,
        f"{label} process-adapter frame fixture order/type set mismatch",
    )
