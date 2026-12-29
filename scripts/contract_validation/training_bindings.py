"""Validate training parameter, output, data and predictor bindings."""

from __future__ import annotations

import math
from typing import Any

from .common import (
    dagml_tcv1_sha256,
    require,
    require_exact_keys,
    require_data_name,
    require_identifier,
    require_no_unknown_keys,
    require_non_empty_string,
    require_optional_identifier,
    require_optional_non_empty_string,
    require_optional_unit_level,
    require_sha256,
    require_version_one,
    validate_ordered_unique_strings,
    validate_strict_json_value,
)
from .paths import (
    CONFORMAL_PARAMETER_NAMESPACES,
    CONFORMAL_PREDICTION_SOURCES,
    PREDICTION_LEVELS,
)
from .wire_encoding import _norm_output_binding


def validate_parameter_patch(
    value: Any, label: str
) -> tuple[str, str, tuple[str, ...]]:
    patch = require_exact_keys(
        value,
        {"schema_version", "node_id", "namespace", "path", "value"},
        set(),
        label,
    )
    require_version_one(patch["schema_version"], label)
    require_identifier(patch["node_id"], f"{label}.node_id")
    require(
        patch["namespace"] in CONFORMAL_PARAMETER_NAMESPACES,
        f"{label}.namespace is invalid",
    )
    path = patch["path"]
    require(isinstance(path, list) and bool(path), f"{label}.path must be non-empty")
    for index, segment in enumerate(path):
        require_non_empty_string(segment, f"{label}.path[{index}]")
        require(segment != "-", f"{label}.path[{index}] append marker is unsupported")
    validate_strict_json_value(patch["value"], f"{label}.value")
    return patch["node_id"], patch["namespace"], tuple(path)


def output_binding_fingerprint(value: dict[str, Any]) -> str:
    normalized = _norm_output_binding(value)
    return dagml_tcv1_sha256(
        {
            key: member
            for key, member in normalized.items()
            if key != "binding_fingerprint"
        }
    )


def validate_output_binding(
    value: Any,
    label: str,
    *,
    conformal_v1: bool = False,
) -> dict[str, Any]:
    fields = {
        "schema_version",
        "binding_id",
        "node_id",
        "port_name",
        "prediction_level",
        "unit_level",
        "prediction_kind",
        "prediction_source",
        "refit_strategy",
        "aggregation_fingerprint",
        "target_names",
        "target_units",
        "class_labels",
        "output_order",
        "target_space",
        "binding_fingerprint",
    }
    output = require_exact_keys(value, fields, set(), label)
    require_version_one(output["schema_version"], label)
    for field in ("binding_id", "node_id"):
        require_identifier(output[field], f"{label}.{field}")
    require_non_empty_string(output["port_name"], f"{label}.port_name")
    require(
        output["prediction_level"] in PREDICTION_LEVELS,
        f"{label}.prediction_level is invalid",
    )
    require_optional_unit_level(output["unit_level"], f"{label}.unit_level")
    if output["prediction_level"] == "sample":
        require(
            output["unit_level"] == "physical_sample",
            f"{label}.unit_level must be physical_sample for sample predictions",
        )
    elif output["prediction_level"] in {"target", "group"}:
        require(
            output["unit_level"] is None,
            f"{label}.unit_level must be null for target/group predictions",
        )
    require(
        output["prediction_kind"]
        in {"regression_point", "class_label", "class_probability", "decision_score"},
        f"{label}.prediction_kind is invalid",
    )
    require(
        output["prediction_source"] in {"final_refit", "cv_ensemble", "fold_member"},
        f"{label}.prediction_source is invalid",
    )
    if output["prediction_source"] == "final_refit":
        require(
            output["refit_strategy"] in {"refit_one", "refit_ensemble"},
            f"{label}.refit_strategy is required for final_refit",
        )
    else:
        require(
            output["refit_strategy"] is None,
            f"{label}.refit_strategy must be null outside final_refit",
        )
    require_sha256(
        output["aggregation_fingerprint"], f"{label}.aggregation_fingerprint"
    )
    targets = validate_ordered_unique_strings(
        output["target_names"], f"{label}.target_names", require_non_empty=True
    )
    units = output["target_units"]
    classes = output["class_labels"]
    require(
        isinstance(units, list) and len(units) == len(targets),
        f"{label}.target_units must match target_names length",
    )
    require(
        isinstance(classes, list) and len(classes) == len(targets),
        f"{label}.class_labels must match target_names length",
    )
    for index, unit in enumerate(units):
        require_optional_non_empty_string(unit, f"{label}.target_units[{index}]")
    for index, labels in enumerate(classes):
        validate_ordered_unique_strings(
            labels, f"{label}.class_labels[{index}]", require_non_empty=False
        )
    if output["prediction_kind"] == "class_probability":
        require(
            all(bool(labels) for labels in classes),
            f"{label}.class_probability requires every class vocabulary",
        )
        require(
            output["output_order"] == "target_major_class_minor",
            f"{label}.class_probability requires target_major_class_minor order",
        )
    else:
        require(
            output["output_order"] == "target_order",
            f"{label}.output_order must be target_order",
        )
        if output["prediction_kind"] == "regression_point":
            require(
                all(not labels for labels in classes),
                f"{label}.regression_point class vocabularies must be empty",
            )
    require_non_empty_string(output["target_space"], f"{label}.target_space")
    require_sha256(output["binding_fingerprint"], f"{label}.binding_fingerprint")
    require(
        output["binding_fingerprint"] == output_binding_fingerprint(output),
        f"{label}.binding_fingerprint does not match TCV1 binding content",
    )
    if conformal_v1:
        require(
            output["prediction_level"] == "sample",
            f"{label}.prediction_level must be sample",
        )
        require(
            output["unit_level"] == "physical_sample",
            f"{label}.unit_level must be physical_sample",
        )
        require(
            output["prediction_kind"] == "regression_point",
            f"{label}.prediction_kind must be regression_point",
        )
        require(
            output["prediction_source"] in CONFORMAL_PREDICTION_SOURCES,
            f"{label}.prediction_source is invalid",
        )
        require(output["target_space"] == "raw", f"{label}.target_space must be raw")
        require(
            all(unit is not None for unit in units),
            f"{label}.target_units must be explicit for conformal V1",
        )
    return output


def expected_output_columns(binding: dict[str, Any]) -> list[str]:
    if binding["prediction_kind"] == "class_probability":
        return [
            f"{target_name}:{class_label}"
            for target_name, class_labels in zip(
                binding["target_names"], binding["class_labels"]
            )
            for class_label in class_labels
        ]
    return list(binding["target_names"])


def validate_prediction_matrix(
    values: Any,
    row_count: int,
    width: int,
    label: str,
) -> None:
    require(
        isinstance(values, list) and len(values) == row_count,
        f"{label} row count does not match identifiers",
    )
    for row_index, row in enumerate(values):
        require(
            isinstance(row, list) and len(row) == width,
            f"{label}[{row_index}] width does not match OutputBinding",
        )
        for column_index, number in enumerate(row):
            require(
                isinstance(number, (int, float))
                and not isinstance(number, bool)
                and math.isfinite(number),
                f"{label}[{row_index}][{column_index}] must be finite numeric",
            )


def validate_bound_prediction_block(
    value: Any,
    binding: dict[str, Any],
    label: str,
    *,
    kind: str,
) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    require_optional_non_empty_string(
        value.get("prediction_id"), f"{label}.prediction_id"
    )
    require(
        value.get("producer_node") == binding["node_id"],
        f"{label}.producer_node must match OutputBinding.node_id",
    )
    require(
        value.get("partition") in {"train", "validation", "test", "final"},
        f"{label}.partition is invalid",
    )
    require_optional_identifier(value.get("fold_id"), f"{label}.fold_id")
    expected_columns = expected_output_columns(binding)
    require(
        value.get("target_names") == expected_columns,
        f"{label}.target_names must match OutputBinding column order",
    )

    if kind == "prediction":
        identifiers = value.get("sample_ids")
    elif kind == "observation":
        identifiers = value.get("observation_ids")
    else:
        require(kind == "aggregated", f"{label} block kind is invalid")
        level = value.get("level")
        require(
            level == binding["prediction_level"],
            f"{label}.level must match OutputBinding.prediction_level",
        )
        units = value.get("unit_ids")
        require(
            isinstance(units, list) and bool(units),
            f"{label}.unit_ids must be non-empty",
        )
        identifiers = []
        for unit_index, unit in enumerate(units):
            unit_label = f"{label}.unit_ids[{unit_index}]"
            require_exact_keys(unit, {"level", "id"}, set(), unit_label)
            require(
                unit["level"] == level, f"{unit_label}.level must match block level"
            )
            require_data_name(unit["id"], f"{unit_label}.id")
            identifiers.append(unit["id"])

    require(
        isinstance(identifiers, list) and bool(identifiers),
        f"{label} identifiers must be non-empty",
    )
    for identifier_index, identifier in enumerate(identifiers):
        require_identifier(identifier, f"{label}.identifiers[{identifier_index}]")
    require(
        len(set(identifiers)) == len(identifiers),
        f"{label} identifiers contain duplicates",
    )
    validate_prediction_matrix(
        value.get("values"),
        len(identifiers),
        len(expected_columns),
        f"{label}.values",
    )
    if kind == "observation" and "weights" in value:
        weights = value["weights"]
        require(
            isinstance(weights, list) and len(weights) == len(identifiers),
            f"{label}.weights must match observation count",
        )
        for weight_index, weight in enumerate(weights):
            require(
                isinstance(weight, (int, float))
                and not isinstance(weight, bool)
                and math.isfinite(weight)
                and weight > 0,
                f"{label}.weights[{weight_index}] must be finite and positive",
            )


def validate_bound_output(value: Any, label: str) -> dict[str, Any]:
    output = require_exact_keys(
        value,
        {"schema_version", "binding", "predictions", "observation_predictions", "aggregated_predictions"},
        set(),
        label,
    )
    version = output["schema_version"]
    require(version == 2, f"{label} bound training output version {version}, expected 2")
    binding = validate_output_binding(output["binding"], f"{label}.binding")
    block_groups = (
        ("predictions", "prediction"),
        ("observation_predictions", "observation"),
        ("aggregated_predictions", "aggregated"),
    )
    block_count = 0
    for field, kind in block_groups:
        blocks = output[field]
        require(isinstance(blocks, list), f"{label}.{field} must be an array")
        block_count += len(blocks)
        for index, block in enumerate(blocks):
            require(block.get("producer_port") == binding["port_name"], f"{label} producer_port mismatch")
            validate_bound_prediction_block(
                block,
                binding,
                f"{label}.{field}[{index}]",
                kind=kind,
            )
            if binding["prediction_source"] == "final_refit":
                require(
                    block["partition"] == "final" and block["fold_id"] is None,
                    f"{label}.{field}[{index}] final_refit blocks must use final/no-fold",
                )
    require(block_count > 0, f"{label} must contain at least one prediction block")
    if binding["prediction_level"] == "observation":
        require(
            bool(output["observation_predictions"]),
            f"{label} observation binding requires observation predictions",
        )
    elif binding["prediction_level"] in {"target", "group"}:
        require(
            bool(output["aggregated_predictions"]),
            f"{label} target/group binding requires aggregated predictions",
        )
    return output


def w10_fingerprint_without(document: dict[str, Any], field: str) -> str:
    return dagml_tcv1_sha256(
        {key: value for key, value in document.items() if key != field}
    )


def validate_w10_data_identity(identity: Any, label: str) -> dict[str, Any]:
    require(isinstance(identity, dict), f"{label} must be an object")
    require_no_unknown_keys(
        identity,
        {
            "requirement_key",
            "schema_fingerprint",
            "plan_fingerprint",
            "relation_fingerprint",
            "data_content_fingerprint",
            "target_content_fingerprint",
            "identity_fingerprint",
        },
        label,
    )
    require_non_empty_string(
        identity.get("requirement_key"), f"{label}.requirement_key"
    )
    for field in (
        "schema_fingerprint",
        "plan_fingerprint",
        "relation_fingerprint",
        "data_content_fingerprint",
        "target_content_fingerprint",
        "identity_fingerprint",
    ):
        require_sha256(identity.get(field), f"{label}.{field}")
    require(
        identity["identity_fingerprint"]
        == w10_fingerprint_without(identity, "identity_fingerprint"),
        f"{label}.identity_fingerprint mismatch",
    )
    return identity


def w10_predictor_closure(graph: dict[str, Any], roots: list[str]) -> list[str]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    incoming: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    for edge in graph.get("edges", []):
        incoming[edge["target"]["node_id"]].append(edge["source"]["node_id"])
    pending = list(roots)
    closure: set[str] = set()
    while pending:
        node_id = pending.pop()
        require(node_id in nodes, f"W1 training closure references `{node_id}`")
        if node_id in closure:
            continue
        closure.add(node_id)
        pending.extend(incoming[node_id])
    return sorted(closure)
