"""Validate calibration artifacts and their finite-sample evidence."""

from __future__ import annotations

import copy
import hashlib
import math
from decimal import Decimal
from typing import Any

from .common import (
    ContractError,
    apply_json_pointer_mutation,
    dagml_tcv1_preimage,
    dagml_tcv1_sha256,
    expect_contract_error,
    require,
    require_exact_keys,
    require_identifier,
    require_non_empty_string,
    require_non_negative_int,
    require_optional_identifier,
    require_optional_non_empty_string,
    require_positive_int,
    require_sha256,
    require_version_one,
    validate_metadata_object,
    validate_ordered_unique_strings,
    validate_sorted_identifiers,
    validate_strict_json_value,
)
from .paths import (
    CONFORMAL_CALIBRATION_FIXTURE_ID,
    CONFORMAL_CALIBRATION_SCHEMA_ID,
    CONFORMAL_COHORT_ROLES,
    CONFORMAL_INFLUENCE_KINDS,
    CONFORMAL_INT_MAX,
    CONFORMAL_PORTABLE_INT_MAX,
    OUTPUT_BINDING_SCHEMA_ID,
    PARAMETER_PATCH_SCHEMA_ID,
    TRAINING_INFLUENCE_SCHEMA_ID,
)
from .training_bindings import (
    output_binding_fingerprint,
    validate_output_binding,
    validate_parameter_patch,
)


def conformal_finite_sample_rank(sample_count: int, coverage: Any) -> int:
    require_positive_int(sample_count, "calibration sample_count")
    validate_conformal_coverages([coverage])
    canonical_token = repr(float(coverage))
    decimal_coverage = Decimal(canonical_token)
    numerator, denominator = decimal_coverage.as_integer_ratio()
    scaled_numerator = (sample_count + 1) * numerator
    return (scaled_numerator + denominator - 1) // denominator


def validate_conformal_coverages(value: Any, label: str = "coverages") -> list[float]:
    require(
        isinstance(value, list) and bool(value), f"{label} must be a non-empty array"
    )
    normalized: list[float] = []
    for index, coverage in enumerate(value):
        in_range = isinstance(coverage, float) and 0.0 < coverage < 1.0
        finite = in_range and math.isfinite(coverage)
        require(
            bool(finite),
            f"{label}[{index}] must be a finite binary64 float in (0, 1)",
        )
        normalized.append(coverage)
    require(
        all(left < right for left, right in zip(normalized, normalized[1:])),
        f"{label} must be strictly increasing and unique",
    )
    return normalized


def split_absolute_residual_oracle(
    residuals: Any,
    coverages: Any,
    small_sample_policy: Any,
) -> list[dict[str, Any]]:
    """Independent stdlib finite-sample oracle; never imported by production code."""

    require(
        small_sample_policy in {"error", "unbounded"},
        "small_sample_policy must be error or unbounded",
    )
    require(
        isinstance(residuals, list) and bool(residuals), "residuals must be non-empty"
    )
    finite_residuals: list[float] = []
    for index, residual in enumerate(residuals):
        is_number = isinstance(residual, (int, float)) and not isinstance(
            residual, bool
        )
        finite = is_number and (isinstance(residual, int) or math.isfinite(residual))
        if finite and isinstance(residual, int):
            finite = 0 <= residual <= CONFORMAL_PORTABLE_INT_MAX
        require(
            bool(finite) and residual >= 0.0,
            f"residuals[{index}] must be a finite non-negative number",
        )
        finite_residuals.append(float(residual))
    ordered = sorted(finite_residuals)
    valid_coverages = validate_conformal_coverages(coverages)
    result: list[dict[str, Any]] = []
    for coverage in valid_coverages:
        rank = conformal_finite_sample_rank(len(ordered), coverage)
        if rank > len(ordered):
            if small_sample_policy == "error":
                raise ContractError(
                    f"finite-sample rank {rank} exceeds calibration size {len(ordered)}"
                )
            quantile: dict[str, Any] = {"status": "unbounded"}
        else:
            quantile = {"status": "finite", "value": ordered[rank - 1]}
        result.append({"coverage": coverage, "rank": rank, "quantile": quantile})
    return result


def validate_conformal_calibration_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} conformal schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} conformal schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == CONFORMAL_CALIBRATION_SCHEMA_ID,
        f"{label} conformal schema has unexpected $id",
    )
    require(schema.get("type") == "object", f"{label} conformal root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} conformal root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} conformal required list is missing")
    for field in (
        "schema_version",
        "predictor_binding",
        "calibration_spec",
        "calibration_cohort",
        "training_influence",
        "quantiles",
        "diagnostics",
        "warnings",
        "checksum",
    ):
        require(field in required, f"{label} conformal schema must require `{field}`")
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} conformal properties are missing")
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} conformal schema_version must be pinned to 1",
    )
    require(
        properties.get("schema_version", {}).get("type") == "integer",
        f"{label} conformal schema_version must reject booleans",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} conformal schema $defs are missing")
    for definition in (
        "cohort_manifest",
        "conformal_output_binding",
        "predictor_binding",
        "coverage_array",
        "calibration_spec",
        "tagged_quantile",
        "calibration_quantile",
    ):
        require(
            definition in defs,
            f"{label} conformal schema is missing $defs.{definition}",
        )
    for extracted_definition in (
        "training_influence_manifest",
        "training_influence_entry",
        "parameter_namespace",
        "parameter_patch",
        "output_binding",
    ):
        require(
            extracted_definition not in defs,
            f"{label} must reference canonical `{extracted_definition}` ownership",
        )
    require(
        properties.get("training_influence", {}).get("$ref")
        == TRAINING_INFLUENCE_SCHEMA_ID,
        f"{label} training_influence must use the canonical external schema",
    )
    require(
        properties.get("diagnostics", {}).get("default") == {}
        and properties.get("warnings", {}).get("default") == [],
        f"{label} warning/diagnostic defaults drifted",
    )
    require(
        defs.get("exchangeability_unit", {}).get("const") == "physical_sample",
        f"{label} conformal V1 must pin exchangeability to physical_sample",
    )
    coverage = defs.get("coverage_array")
    require(isinstance(coverage, dict), f"{label} conformal coverage_array is missing")
    require(
        coverage.get("type") == "array", f"{label} conformal coverage must be an array"
    )
    require(
        coverage.get("uniqueItems") is True,
        f"{label} conformal coverages must be unique",
    )
    require(
        defs.get("calibration_spec", {})
        .get("properties", {})
        .get("method", {})
        .get("const")
        == "split_absolute_residual",
        f"{label} conformal V1 method must be split_absolute_residual",
    )
    spec_properties = defs.get("calibration_spec", {}).get("properties", {})
    require(
        spec_properties.get("numeric_version", {}).get("const")
        == "split_absolute_residual.v1",
        f"{label} conformal numeric_version is not pinned",
    )
    require(
        spec_properties.get("seed", {}).get("anyOf", [{}])[0].get("maximum")
        == CONFORMAL_PORTABLE_INT_MAX,
        f"{label} conformal seed is not portably bounded",
    )
    cohort = defs.get("cohort_manifest", {})
    require(
        cohort.get("$ref")
        == "https://github.com/GBeurier/dag-ml/schemas/cohort_manifest.v1.schema.json",
        f"{label} conformal cohort must use the canonical standalone schema",
    )
    predictor_required = set(defs.get("predictor_binding", {}).get("required", []))
    require(
        {"training_outcome_fingerprint", "training_influence_fingerprint"}
        <= predictor_required,
        f"{label} conformal PredictorBinding must bind outcome and influence",
    )
    predictor_properties = defs.get("predictor_binding", {}).get("properties", {})
    require(
        predictor_properties.get("selected_patches", {}).get("items", {}).get("$ref")
        == PARAMETER_PATCH_SCHEMA_ID,
        f"{label} selected_patches must use the canonical ParameterPatch schema",
    )
    require(
        predictor_properties.get("selected_patches", {}).get("default") == [],
        f"{label} selected_patches default drifted",
    )
    require(
        predictor_properties.get("output_binding", {}).get("$ref")
        == "#/$defs/conformal_output_binding",
        f"{label} output_binding must use the conformal OutputBinding profile",
    )
    artifact_binding_required = set(
        defs.get("predictor_artifact_binding", {}).get("required", [])
    )
    require(
        {"plugin", "plugin_version"} <= artifact_binding_required,
        f"{label} conformal artifact plugin fields must be explicit",
    )
    artifact_binding_properties = defs.get("predictor_artifact_binding", {}).get(
        "properties", {}
    )
    require(
        "default" in artifact_binding_properties.get("plugin", {})
        and artifact_binding_properties.get("plugin", {}).get("default") is None
        and "default" in artifact_binding_properties.get("plugin_version", {})
        and artifact_binding_properties.get("plugin_version", {}).get("default")
        is None,
        f"{label} conformal artifact plugin defaults drifted",
    )
    calibration_spec_required = set(
        defs.get("calibration_spec", {}).get("required", [])
    )
    require(
        "seed" in calibration_spec_required,
        f"{label} conformal calibration seed must be explicit",
    )
    require(
        "default" in spec_properties.get("seed", {})
        and spec_properties.get("seed", {}).get("default") is None,
        f"{label} conformal calibration seed default drifted",
    )
    output_profile = defs.get("conformal_output_binding", {}).get("allOf", [])
    require(
        isinstance(output_profile, list)
        and len(output_profile) == 2
        and output_profile[0].get("$ref") == OUTPUT_BINDING_SCHEMA_ID,
        f"{label} conformal output must refine canonical OutputBinding",
    )
    output_properties = output_profile[1].get("properties", {})
    require(
        output_properties.get("unit_level", {}).get("const") == "physical_sample"
        and output_properties.get("prediction_kind", {}).get("const")
        == "regression_point",
        f"{label} conformal output unit/kind are not pinned",
    )
    require(
        output_properties.get("output_order", {}).get("const") == "target_order"
        and output_properties.get("target_space", {}).get("const") == "raw"
        and output_properties.get("class_labels", {}).get("items", {}).get("maxItems")
        == 0,
        f"{label} conformal output order/target-space/class vocabulary drifted",
    )
    tagged = defs.get("tagged_quantile", {}).get("oneOf")
    require(
        isinstance(tagged, list) and len(tagged) == 2,
        f"{label} tagged quantile is invalid",
    )
    statuses = {
        branch.get("properties", {}).get("status", {}).get("const")
        for branch in tagged
        if isinstance(branch, dict)
    }
    require(
        statuses == {"finite", "unbounded"},
        f"{label} tagged quantile must define finite and unbounded",
    )
    finite_branch = next(
        branch
        for branch in tagged
        if branch.get("properties", {}).get("status", {}).get("const") == "finite"
    )
    require(
        finite_branch.get("properties", {})
        .get("value", {})
        .get("x-dagml-json-token-type")
        == "binary64-float",
        f"{label} finite quantile float-token profile drifted",
    )


def validate_conformal_cohort_manifest(value: Any, label: str) -> dict[str, Any]:
    required = {
        "schema_version",
        "role",
        "exchangeability_unit",
        "physical_sample_ids",
        "origin_sample_ids",
        "group_ids",
        "source_ids",
        "unit_relations",
        "target_names",
        "relation_fingerprint",
        "content_fingerprint",
        "manifest_fingerprint",
    }
    required.add("axes_fingerprint")
    cohort = require_exact_keys(value, required, set(), label)
    require_version_one(cohort["schema_version"], label)
    require(cohort["role"] in CONFORMAL_COHORT_ROLES, f"{label} role is invalid")
    require(
        cohort["exchangeability_unit"] == "physical_sample",
        f"{label} exchangeability_unit must be physical_sample in V1",
    )
    validate_sorted_identifiers(
        cohort["physical_sample_ids"],
        f"{label}.physical_sample_ids",
        require_non_empty=True,
    )
    for field in ("origin_sample_ids", "group_ids", "source_ids"):
        validate_sorted_identifiers(
            cohort[field],
            f"{label}.{field}",
            require_non_empty=False,
        )
    unit_relations = cohort["unit_relations"]
    require(
        isinstance(unit_relations, list) and bool(unit_relations),
        f"{label}.unit_relations must be non-empty",
    )
    relation_sample_ids: list[str] = []
    relation_origins: set[str] = set()
    relation_groups: set[str] = set()
    relation_sources: set[str] = set()
    for index, relation_value in enumerate(unit_relations):
        relation_label = f"{label}.unit_relations[{index}]"
        relation = require_exact_keys(
            relation_value,
            {"physical_sample_id", "origin_sample_id", "group_ids", "source_ids"},
            set(),
            relation_label,
        )
        require_identifier(
            relation["physical_sample_id"], f"{relation_label}.physical_sample_id"
        )
        relation_sample_ids.append(relation["physical_sample_id"])
        require_optional_identifier(
            relation["origin_sample_id"], f"{relation_label}.origin_sample_id"
        )
        if relation["origin_sample_id"] is not None:
            relation_origins.add(relation["origin_sample_id"])
        validate_sorted_identifiers(
            relation["group_ids"],
            f"{relation_label}.group_ids",
            require_non_empty=False,
        )
        validate_sorted_identifiers(
            relation["source_ids"],
            f"{relation_label}.source_ids",
            require_non_empty=False,
        )
        relation_groups.update(relation["group_ids"])
        relation_sources.update(relation["source_ids"])
    require(
        relation_sample_ids == cohort["physical_sample_ids"],
        f"{label}.unit_relations do not align with physical_sample_ids",
    )
    require(
        relation_origins == set(cohort["origin_sample_ids"]),
        f"{label}.unit_relations origin closure drifted",
    )
    require(
        relation_groups == set(cohort["group_ids"]),
        f"{label}.unit_relations group closure drifted",
    )
    require(
        relation_sources == set(cohort["source_ids"]),
        f"{label}.unit_relations source closure drifted",
    )
    validate_ordered_unique_strings(
        cohort["target_names"],
        f"{label}.target_names",
        require_non_empty=True,
    )
    require_sha256(cohort["relation_fingerprint"], f"{label}.relation_fingerprint")
    require_sha256(cohort["content_fingerprint"], f"{label}.content_fingerprint")
    require_sha256(cohort["manifest_fingerprint"], f"{label}.manifest_fingerprint")
    require(
        cohort["manifest_fingerprint"]
        == conformal_manifest_fingerprint(cohort, "manifest_fingerprint"),
        f"{label}.manifest_fingerprint does not match TCV1 cohort content",
    )
    if cohort["axes_fingerprint"] is not None:
        require_sha256(cohort["axes_fingerprint"], f"{label}.axes_fingerprint")
    return cohort


def conformal_manifest_fingerprint(value: dict[str, Any], field: str) -> str:
    return dagml_tcv1_sha256(
        {key: member for key, member in value.items() if key != field}
    )


def validate_training_influence_manifest(value: Any, label: str) -> dict[str, Any]:
    influence = require_exact_keys(
        value,
        {
            "schema_version",
            "relation_fingerprint",
            "entries",
            "manifest_fingerprint",
        },
        set(),
        label,
    )
    require_version_one(influence["schema_version"], label)
    require_sha256(influence["relation_fingerprint"], f"{label}.relation_fingerprint")
    entries = influence["entries"]
    require(
        isinstance(entries, list) and bool(entries),
        f"{label}.entries must be non-empty",
    )
    kind_order = {kind: index for index, kind in enumerate(CONFORMAL_INFLUENCE_KINDS)}
    entry_keys: list[tuple[int, str, str]] = []
    for index, entry_value in enumerate(entries):
        entry_label = f"{label}.entries[{index}]"
        entry = require_exact_keys(
            entry_value,
            {
                "kind",
                "scope_id",
                "node_id",
                "physical_sample_ids",
                "origin_sample_ids",
                "group_ids",
            },
            set(),
            entry_label,
        )
        require(entry["kind"] in kind_order, f"{entry_label}.kind is invalid")
        require_identifier(entry["scope_id"], f"{entry_label}.scope_id")
        require_optional_identifier(entry["node_id"], f"{entry_label}.node_id")
        validate_sorted_identifiers(
            entry["physical_sample_ids"],
            f"{entry_label}.physical_sample_ids",
            require_non_empty=True,
        )
        validate_sorted_identifiers(
            entry["origin_sample_ids"],
            f"{entry_label}.origin_sample_ids",
            require_non_empty=False,
        )
        validate_sorted_identifiers(
            entry["group_ids"],
            f"{entry_label}.group_ids",
            require_non_empty=False,
        )
        entry_keys.append(
            (kind_order[entry["kind"]], entry["scope_id"], entry["node_id"] or "")
        )
    require(
        entry_keys == sorted(entry_keys), f"{label}.entries must be canonically sorted"
    )
    require(
        len(set(entry_keys)) == len(entry_keys), f"{label}.entries contain duplicates"
    )
    require_sha256(influence["manifest_fingerprint"], f"{label}.manifest_fingerprint")
    require(
        influence["manifest_fingerprint"]
        == conformal_manifest_fingerprint(influence, "manifest_fingerprint"),
        f"{label}.manifest_fingerprint does not match TCV1 manifest content",
    )
    return influence


def validate_conformal_parameter_patch(
    value: Any, label: str
) -> tuple[str, str, tuple[str, ...]]:
    return validate_parameter_patch(value, label)


def validate_predictor_data_binding(value: Any, label: str) -> str:
    binding = require_exact_keys(
        value,
        {
            "requirement_key",
            "schema_fingerprint",
            "plan_fingerprint",
            "relation_fingerprint",
            "source_ids",
        },
        set(),
        label,
    )
    require_non_empty_string(binding["requirement_key"], f"{label}.requirement_key")
    for field in ("schema_fingerprint", "plan_fingerprint", "relation_fingerprint"):
        require_sha256(binding[field], f"{label}.{field}")
    validate_sorted_identifiers(
        binding["source_ids"],
        f"{label}.source_ids",
        require_non_empty=False,
    )
    return binding["requirement_key"]


def validate_predictor_artifact_binding(value: Any, label: str) -> tuple[str, str]:
    artifact = require_exact_keys(
        value,
        {
            "node_id",
            "controller_id",
            "artifact_id",
            "backend",
            "content_fingerprint",
            "params_fingerprint",
            "plugin",
            "plugin_version",
        },
        set(),
        label,
    )
    for field in ("node_id", "controller_id", "artifact_id"):
        require_identifier(artifact[field], f"{label}.{field}")
    require_non_empty_string(artifact["backend"], f"{label}.backend")
    require_sha256(artifact["content_fingerprint"], f"{label}.content_fingerprint")
    require_sha256(artifact["params_fingerprint"], f"{label}.params_fingerprint")
    require_optional_non_empty_string(artifact["plugin"], f"{label}.plugin")
    require_optional_non_empty_string(
        artifact["plugin_version"], f"{label}.plugin_version"
    )
    require(
        artifact["plugin_version"] is None or artifact["plugin"] is not None,
        f"{label}.plugin_version requires plugin",
    )
    return artifact["node_id"], artifact["artifact_id"]


def validate_conformal_output_binding(value: Any, label: str) -> dict[str, Any]:
    return validate_output_binding(value, label, conformal_v1=True)


def validate_predictor_binding(value: Any, label: str) -> dict[str, Any]:
    predictor = require_exact_keys(
        value,
        {
            "schema_version",
            "plan_id",
            "graph_fingerprint",
            "campaign_fingerprint",
            "controller_fingerprint",
            "predictor_node_ids",
            "data_bindings",
            "selected_variant_id",
            "selected_variant_fingerprint",
            "selected_patches",
            "artifacts",
            "output_binding",
            "target_processing_fingerprint",
            "training_outcome_fingerprint",
            "training_influence_fingerprint",
        },
        set(),
        label,
    )
    require_version_one(predictor["schema_version"], label)
    require_non_empty_string(predictor["plan_id"], f"{label}.plan_id")
    for field in (
        "graph_fingerprint",
        "campaign_fingerprint",
        "controller_fingerprint",
        "selected_variant_fingerprint",
        "target_processing_fingerprint",
        "training_outcome_fingerprint",
        "training_influence_fingerprint",
    ):
        require_sha256(predictor[field], f"{label}.{field}")
    require_identifier(predictor["selected_variant_id"], f"{label}.selected_variant_id")
    predictor_node_ids = predictor["predictor_node_ids"]
    validate_sorted_identifiers(
        predictor_node_ids,
        f"{label}.predictor_node_ids",
        require_non_empty=True,
    )
    predictor_node_set = set(predictor_node_ids)

    data_bindings = predictor["data_bindings"]
    require(
        isinstance(data_bindings, list) and bool(data_bindings),
        f"{label}.data_bindings must be non-empty",
    )
    data_keys = [
        validate_predictor_data_binding(binding, f"{label}.data_bindings[{index}]")
        for index, binding in enumerate(data_bindings)
    ]
    require(data_keys == sorted(data_keys), f"{label}.data_bindings must be sorted")
    require(
        len(set(data_keys)) == len(data_keys),
        f"{label}.data_bindings contain duplicates",
    )
    data_binding_nodes = {
        requirement_key.rsplit(".", maxsplit=1)[0] for requirement_key in data_keys
    }
    require(
        all("." in requirement_key for requirement_key in data_keys),
        f"{label}.data_bindings requirement_key must end in a port name",
    )

    patches = predictor["selected_patches"]
    require(isinstance(patches, list), f"{label}.selected_patches must be an array")
    patch_keys = [
        validate_conformal_parameter_patch(patch, f"{label}.selected_patches[{index}]")
        for index, patch in enumerate(patches)
    ]
    require(
        patch_keys == sorted(patch_keys), f"{label}.selected_patches must be sorted"
    )
    require(
        len(set(patch_keys)) == len(patch_keys),
        f"{label}.selected_patches contain duplicates",
    )

    artifacts = predictor["artifacts"]
    require(
        isinstance(artifacts, list) and bool(artifacts),
        f"{label}.artifacts must be non-empty",
    )
    artifact_keys = [
        validate_predictor_artifact_binding(artifact, f"{label}.artifacts[{index}]")
        for index, artifact in enumerate(artifacts)
    ]
    require(artifact_keys == sorted(artifact_keys), f"{label}.artifacts must be sorted")
    require(
        len(set(artifact_keys)) == len(artifact_keys),
        f"{label}.artifacts contain duplicates",
    )
    validate_conformal_output_binding(
        predictor["output_binding"], f"{label}.output_binding"
    )
    referenced_nodes = {
        predictor["output_binding"]["node_id"],
        *(node_id for node_id, _artifact_id in artifact_keys),
        *(node_id for node_id, _namespace, _path in patch_keys),
        *data_binding_nodes,
    }
    require(
        referenced_nodes <= predictor_node_set,
        f"{label}.predictor_node_ids omit nodes referenced by the predictor closure",
    )
    return predictor


def predictor_binding_compatibility_oracle(
    expected_fingerprint: str,
    candidate: Any,
    label: str,
) -> dict[str, Any]:
    require_sha256(expected_fingerprint, f"{label}.expected_fingerprint")
    validated = validate_predictor_binding(candidate, f"{label}.candidate")
    actual_fingerprint = dagml_tcv1_sha256(validated)
    if actual_fingerprint != expected_fingerprint:
        return {
            "status": "refused",
            "code": "dagml.conformal.stale_predictor_binding",
            "expected_fingerprint": expected_fingerprint,
            "actual_fingerprint": actual_fingerprint,
        }
    return {
        "status": "compatible",
        "code": "dagml.conformal.predictor_binding_compatible",
        "expected_fingerprint": expected_fingerprint,
        "actual_fingerprint": actual_fingerprint,
    }


def validate_calibration_spec(value: Any, label: str) -> dict[str, Any]:
    spec = require_exact_keys(
        value,
        {
            "schema_version",
            "method",
            "coverages",
            "exchangeability_unit",
            "multi_target_policy",
            "small_sample_policy",
            "target_space",
            "numeric_version",
            "seed",
        },
        set(),
        label,
    )
    require_version_one(spec["schema_version"], "calibration spec")
    require(
        spec["method"] == "split_absolute_residual",
        f"{label}.method must be split_absolute_residual",
    )
    validate_conformal_coverages(spec["coverages"])
    require(
        spec["exchangeability_unit"] == "physical_sample",
        "exchangeability_unit must be physical_sample in V1",
    )
    require(
        spec["multi_target_policy"] in {"marginal", "joint_max"},
        f"{label}.multi_target_policy is invalid",
    )
    require(
        spec["small_sample_policy"] in {"error", "unbounded"},
        f"{label}.small_sample_policy is invalid",
    )
    require(spec["target_space"] == "raw", f"{label}.target_space must be raw")
    require(
        spec["numeric_version"] == "split_absolute_residual.v1",
        "numeric_version must be split_absolute_residual.v1",
    )
    seed = spec["seed"]
    if seed is not None:
        require_non_negative_int(seed, f"{label}.seed")
        require(
            seed <= CONFORMAL_PORTABLE_INT_MAX,
            f"{label}.seed exceeds the portable integer maximum",
        )
    return spec


def validate_tagged_quantile(value: Any, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    status = value.get("status")
    if status == "finite":
        quantile = require_exact_keys(value, {"status", "value"}, set(), label)
        number = quantile["value"]
        finite = isinstance(number, float) and math.isfinite(number)
        require(
            bool(finite) and number >= 0.0,
            f"{label}.value must be a finite non-negative binary64 float token",
        )
        return quantile
    require(status == "unbounded", f"{label}.status must be finite or unbounded")
    return require_exact_keys(value, {"status"}, set(), label)


def validate_calibration_quantiles(
    quantiles: Any,
    spec: dict[str, Any],
    sample_count: int,
    target_count: int,
    label: str,
) -> None:
    coverages = validate_conformal_coverages(spec["coverages"])
    require(isinstance(quantiles, list), f"{label} must be an array")
    require(len(quantiles) == len(coverages), f"{label} must match coverages length")
    expected_width = target_count if spec["multi_target_policy"] == "marginal" else 1
    previous_values: list[float | None] = [None] * expected_width
    was_unbounded = [False] * expected_width
    for index, (record_value, coverage) in enumerate(zip(quantiles, coverages)):
        record_label = f"{label}[{index}]"
        record = require_exact_keys(
            record_value,
            {"coverage", "rank", "values"},
            set(),
            record_label,
        )
        record_coverage = validate_conformal_coverages(
            [record["coverage"]], f"{record_label}.coverage"
        )[0]
        require(
            Decimal(repr(record_coverage)) == Decimal(repr(coverage)),
            f"{record_label}.coverage is out of order",
        )
        expected_rank = conformal_finite_sample_rank(sample_count, coverage)
        require_positive_int(record["rank"], f"{record_label}.rank")
        require(
            record["rank"] == expected_rank,
            f"{record_label}.rank is not finite-sample rank",
        )
        values = record["values"]
        require(
            isinstance(values, list) and len(values) == expected_width,
            f"{record_label}.values has wrong target width",
        )
        if expected_rank > sample_count:
            require(
                spec["small_sample_policy"] == "unbounded",
                f"{record_label} rank exceeds sample count under error policy",
            )
        for target_index, tagged_value in enumerate(values):
            tagged = validate_tagged_quantile(
                tagged_value,
                f"{record_label}.values[{target_index}]",
            )
            if expected_rank > sample_count:
                require(
                    tagged["status"] == "unbounded",
                    f"{record_label}.values[{target_index}] must be tagged unbounded",
                )
            else:
                require(
                    tagged["status"] == "finite",
                    f"{record_label}.values[{target_index}] must be finite",
                )
            if tagged["status"] == "unbounded":
                was_unbounded[target_index] = True
                continue
            require(
                not was_unbounded[target_index],
                f"{record_label}.values[{target_index}] cannot become finite after unbounded",
            )
            current = float(tagged["value"])
            previous = previous_values[target_index]
            require(
                previous is None or current >= previous,
                f"{record_label}.values[{target_index}] violates nested coverage monotonicity",
            )
            previous_values[target_index] = current


def validate_calibration_influence_disjoint(
    cohort: dict[str, Any],
    influence: dict[str, Any],
    label: str,
) -> None:
    calibration_closure = set(cohort["physical_sample_ids"]) | set(
        cohort["origin_sample_ids"]
    )
    training_closure: set[str] = set()
    for entry in influence["entries"]:
        training_closure.update(entry["physical_sample_ids"])
        training_closure.update(entry["origin_sample_ids"])
    overlap = sorted(calibration_closure & training_closure)
    require(
        not overlap,
        f"{label}: calibration identity closure overlaps training influence: {overlap}",
    )


def conformal_artifact_checksum(value: dict[str, Any]) -> str:
    return dagml_tcv1_sha256(
        {key: member for key, member in value.items() if key != "checksum"}
    )


def refresh_conformal_derived_hashes(
    value: dict[str, Any],
    *,
    bind_influence_to_predictor: bool,
) -> None:
    cohort = value["calibration_cohort"]
    cohort["manifest_fingerprint"] = conformal_manifest_fingerprint(
        cohort, "manifest_fingerprint"
    )
    influence = value["training_influence"]
    influence["manifest_fingerprint"] = conformal_manifest_fingerprint(
        influence, "manifest_fingerprint"
    )
    if bind_influence_to_predictor:
        value["predictor_binding"]["training_influence_fingerprint"] = influence[
            "manifest_fingerprint"
        ]
    output_binding = value["predictor_binding"]["output_binding"]
    output_binding["binding_fingerprint"] = output_binding_fingerprint(output_binding)
    value["predictor_binding_fingerprint"] = dagml_tcv1_sha256(
        value["predictor_binding"]
    )
    value["calibration_spec_fingerprint"] = dagml_tcv1_sha256(value["calibration_spec"])
    value["checksum"] = conformal_artifact_checksum(value)


def validate_conformal_calibration_artifact(value: Any, label: str) -> dict[str, Any]:
    artifact = require_exact_keys(
        value,
        {
            "schema_version",
            "artifact_id",
            "predictor_binding",
            "predictor_binding_fingerprint",
            "calibration_spec",
            "calibration_spec_fingerprint",
            "calibration_cohort",
            "training_influence",
            "effective_sample_count",
            "quantiles",
            "diagnostics",
            "warnings",
            "checksum",
        },
        set(),
        label,
    )
    validate_strict_json_value(artifact, label)
    require_version_one(artifact["schema_version"], label)
    require_identifier(artifact["artifact_id"], f"{label}.artifact_id")
    predictor = validate_predictor_binding(
        artifact["predictor_binding"], f"{label}.predictor_binding"
    )
    require_sha256(
        artifact["predictor_binding_fingerprint"],
        f"{label}.predictor_binding_fingerprint",
    )
    require(
        artifact["predictor_binding_fingerprint"] == dagml_tcv1_sha256(predictor),
        f"{label}.predictor_binding_fingerprint does not match predictor_binding",
    )
    spec = validate_calibration_spec(
        artifact["calibration_spec"], f"{label}.calibration_spec"
    )
    require_sha256(
        artifact["calibration_spec_fingerprint"],
        f"{label}.calibration_spec_fingerprint",
    )
    require(
        artifact["calibration_spec_fingerprint"] == dagml_tcv1_sha256(spec),
        f"{label}.calibration_spec_fingerprint does not match calibration_spec",
    )
    cohort = validate_conformal_cohort_manifest(
        artifact["calibration_cohort"], f"{label}.calibration_cohort"
    )
    require(cohort["role"] == "calibration", f"{label} cohort role must be calibration")
    influence = validate_training_influence_manifest(
        artifact["training_influence"], f"{label}.training_influence"
    )
    require(
        influence["manifest_fingerprint"]
        == predictor["training_influence_fingerprint"],
        f"{label} training influence fingerprint does not match predictor binding",
    )
    require(
        all(
            binding["relation_fingerprint"] == influence["relation_fingerprint"]
            for binding in predictor["data_bindings"]
        ),
        f"{label} predictor data requirements are not all bound to the training influence relation fingerprint",
    )
    fitted_influence_kinds = {
        "transform_fit",
        "model_fit",
        "trained_meta_aggregation",
    }
    influenced_fit_nodes = {
        entry.get("node_id")
        for entry in influence["entries"]
        if entry["kind"] in fitted_influence_kinds and entry.get("node_id") is not None
    }
    for fitted_artifact in predictor["artifacts"]:
        require(
            fitted_artifact["node_id"] in influenced_fit_nodes,
            f"{label} fitted artifact node {fitted_artifact['node_id']} has no fitting influence",
        )
    if predictor["selected_patches"]:
        require(
            any(entry["kind"] == "hpo_selection" for entry in influence["entries"]),
            f"{label} selected patches require hpo_selection influence",
        )
    validate_calibration_influence_disjoint(cohort, influence, label)
    require_positive_int(
        artifact["effective_sample_count"], f"{label}.effective_sample_count"
    )
    require(
        artifact["effective_sample_count"] == len(cohort["physical_sample_ids"]),
        f"{label}.effective_sample_count must match physical_sample_ids",
    )
    output = predictor["output_binding"]
    require(
        cohort["target_names"] == output["target_names"],
        f"{label} cohort targets must match output binding order",
    )
    validate_calibration_quantiles(
        artifact["quantiles"],
        spec,
        artifact["effective_sample_count"],
        len(output["target_names"]),
        f"{label}.quantiles",
    )
    diagnostics = artifact["diagnostics"]
    validate_metadata_object(diagnostics, f"{label}.diagnostics")
    warnings = artifact["warnings"]
    validate_ordered_unique_strings(
        warnings,
        f"{label}.warnings",
        require_non_empty=False,
    )
    require_sha256(artifact["checksum"], f"{label}.checksum")
    require(
        artifact["checksum"] == conformal_artifact_checksum(artifact),
        f"{label}.checksum does not match TCV1 artifact content",
    )
    return artifact


def validate_conformal_calibration_fixture(value: Any, label: str) -> None:
    fixture = require_exact_keys(
        value,
        {
            "fixture_id",
            "schema_version",
            "calibration_artifact",
            "oracle_cases",
            "invalid_spec_cases",
            "invalid_influence_cases",
            "invalid_output_cases",
            "leakage_cases",
            "staleness_mutations",
            "coverage_rank_vectors",
            "typed_canonical_value_vectors",
        },
        set(),
        label,
    )
    require(
        fixture["fixture_id"] == CONFORMAL_CALIBRATION_FIXTURE_ID,
        f"{label}.fixture_id is invalid",
    )
    validate_strict_json_value(fixture, label)
    require_version_one(fixture["schema_version"], label)
    artifact = validate_conformal_calibration_artifact(
        fixture["calibration_artifact"], f"{label}.calibration_artifact"
    )

    oracle_cases = fixture["oracle_cases"]
    require(
        isinstance(oracle_cases, list) and bool(oracle_cases),
        f"{label}.oracle_cases empty",
    )
    oracle_ids: set[str] = set()
    for index, case_value in enumerate(oracle_cases):
        case_label = f"{label}.oracle_cases[{index}]"
        case = require_exact_keys(
            case_value,
            {"id", "residuals", "coverages", "small_sample_policy"},
            {"expected", "expected_error"},
            case_label,
        )
        require_identifier(case["id"], f"{case_label}.id")
        require(case["id"] not in oracle_ids, f"{case_label}.id is duplicated")
        oracle_ids.add(case["id"])
        require(
            ("expected" in case) != ("expected_error" in case),
            f"{case_label} must declare exactly one expected outcome",
        )
        if "expected_error" in case:
            expect_contract_error(
                lambda case=case: split_absolute_residual_oracle(
                    case["residuals"], case["coverages"], case["small_sample_policy"]
                ),
                case["expected_error"],
                case_label,
            )
        else:
            actual = split_absolute_residual_oracle(
                case["residuals"], case["coverages"], case["small_sample_policy"]
            )
            require(
                actual == case["expected"],
                f"{case_label} exact quantile oracle drifted",
            )

    for bad_residual in (math.nan, math.inf, -math.inf, -0.1):
        expect_contract_error(
            lambda bad_residual=bad_residual: split_absolute_residual_oracle(
                [0.1, bad_residual], [0.5], "error"
            ),
            "must be a finite non-negative number",
            f"{label}.synthetic_nonfinite_or_negative_residual",
        )
    expect_contract_error(
        lambda: split_absolute_residual_oracle(
            [0.1, CONFORMAL_PORTABLE_INT_MAX + 1], [0.5], "error"
        ),
        "must be a finite non-negative number",
        f"{label}.synthetic_nonportable_integer_residual",
    )
    require(
        conformal_finite_sample_rank(CONFORMAL_INT_MAX, 0.9999999999999999)
        == 18446744073709549772,
        f"{label} exact finite-sample rank boundary drifted",
    )
    rank_vectors = fixture["coverage_rank_vectors"]
    require(
        isinstance(rank_vectors, list) and bool(rank_vectors),
        f"{label}.coverage_rank_vectors empty",
    )
    rank_vector_ids: set[str] = set()
    for index, vector_value in enumerate(rank_vectors):
        vector_label = f"{label}.coverage_rank_vectors[{index}]"
        vector = require_exact_keys(
            vector_value,
            {
                "id",
                "sample_count",
                "coverage",
                "shortest_token",
                "expected_rank",
            },
            set(),
            vector_label,
        )
        require_identifier(vector["id"], f"{vector_label}.id")
        require(
            vector["id"] not in rank_vector_ids,
            f"{vector_label}.id is duplicated",
        )
        rank_vector_ids.add(vector["id"])
        require_positive_int(vector["sample_count"], f"{vector_label}.sample_count")
        coverage = validate_conformal_coverages(
            [vector["coverage"]], f"{vector_label}.coverage"
        )[0]
        require_non_empty_string(
            vector["shortest_token"], f"{vector_label}.shortest_token"
        )
        require(
            repr(coverage) == vector["shortest_token"]
            and float(vector["shortest_token"]) == coverage,
            f"{vector_label}.shortest_token is not the binary64 shortest-roundtrip token",
        )
        require_positive_int(vector["expected_rank"], f"{vector_label}.expected_rank")
        require(
            conformal_finite_sample_rank(vector["sample_count"], coverage)
            == vector["expected_rank"],
            f"{vector_label}.expected_rank drifted",
        )

    invalid_spec_cases = fixture["invalid_spec_cases"]
    require(
        isinstance(invalid_spec_cases, list) and bool(invalid_spec_cases),
        f"{label}.invalid_spec_cases empty",
    )
    invalid_ids: set[str] = set()
    for index, case_value in enumerate(invalid_spec_cases):
        case_label = f"{label}.invalid_spec_cases[{index}]"
        case = require_exact_keys(
            case_value,
            {"id", "path", "value", "expected_error"},
            set(),
            case_label,
        )
        require_identifier(case["id"], f"{case_label}.id")
        require(case["id"] not in invalid_ids, f"{case_label}.id is duplicated")
        invalid_ids.add(case["id"])
        mutated_spec = apply_json_pointer_mutation(
            artifact["calibration_spec"], case["path"], case["value"], case_label
        )
        expect_contract_error(
            lambda mutated_spec=mutated_spec: validate_calibration_spec(
                mutated_spec, f"{case_label}.mutated_spec"
            ),
            case["expected_error"],
            case_label,
        )

    invalid_influence_cases = fixture["invalid_influence_cases"]
    require(
        isinstance(invalid_influence_cases, list) and bool(invalid_influence_cases),
        f"{label}.invalid_influence_cases empty",
    )
    influence_case_ids: set[str] = set()
    for index, case_value in enumerate(invalid_influence_cases):
        case_label = f"{label}.invalid_influence_cases[{index}]"
        case = require_exact_keys(
            case_value,
            {"id", "operation", "expected_error"},
            {"kind", "path", "value"},
            case_label,
        )
        require_identifier(case["id"], f"{case_label}.id")
        require(case["id"] not in influence_case_ids, f"{case_label}.id is duplicated")
        influence_case_ids.add(case["id"])
        mutated_artifact = copy.deepcopy(artifact)
        operation = case["operation"]
        bind_influence = True
        if operation == "remove_kind":
            require(
                case.get("kind") in CONFORMAL_INFLUENCE_KINDS,
                f"{case_label}.kind is invalid",
            )
            mutated_artifact["training_influence"]["entries"] = [
                entry
                for entry in mutated_artifact["training_influence"]["entries"]
                if entry["kind"] != case["kind"]
            ]
        elif operation == "replace":
            mutated_artifact["training_influence"] = apply_json_pointer_mutation(
                mutated_artifact["training_influence"],
                case.get("path"),
                case.get("value"),
                case_label,
            )
        elif operation == "override_predictor_influence_fingerprint":
            require_sha256(case.get("value"), f"{case_label}.value")
            mutated_artifact["predictor_binding"]["training_influence_fingerprint"] = (
                case["value"]
            )
            bind_influence = False
        else:
            raise ContractError(f"{case_label}.operation is invalid")
        refresh_conformal_derived_hashes(
            mutated_artifact,
            bind_influence_to_predictor=bind_influence,
        )
        expect_contract_error(
            lambda mutated_artifact=mutated_artifact: (
                validate_conformal_calibration_artifact(
                    mutated_artifact, f"{case_label}.artifact"
                )
            ),
            case["expected_error"],
            case_label,
        )

    invalid_output_cases = fixture["invalid_output_cases"]
    require(
        isinstance(invalid_output_cases, list) and bool(invalid_output_cases),
        f"{label}.invalid_output_cases empty",
    )
    output_case_ids: set[str] = set()
    for index, case_value in enumerate(invalid_output_cases):
        case_label = f"{label}.invalid_output_cases[{index}]"
        case = require_exact_keys(
            case_value,
            {"id", "path", "value", "expected_error"},
            set(),
            case_label,
        )
        require_identifier(case["id"], f"{case_label}.id")
        require(case["id"] not in output_case_ids, f"{case_label}.id is duplicated")
        output_case_ids.add(case["id"])
        mutated_artifact = copy.deepcopy(artifact)
        mutated_artifact["predictor_binding"]["output_binding"] = (
            apply_json_pointer_mutation(
                mutated_artifact["predictor_binding"]["output_binding"],
                case["path"],
                case["value"],
                case_label,
            )
        )
        refresh_conformal_derived_hashes(
            mutated_artifact,
            bind_influence_to_predictor=True,
        )
        expect_contract_error(
            lambda mutated_artifact=mutated_artifact: (
                validate_conformal_calibration_artifact(
                    mutated_artifact, f"{case_label}.artifact"
                )
            ),
            case["expected_error"],
            case_label,
        )

    leakage_cases = fixture["leakage_cases"]
    require(
        isinstance(leakage_cases, list) and bool(leakage_cases),
        f"{label}.leakage_cases empty",
    )
    leakage_ids: set[str] = set()
    for index, case_value in enumerate(leakage_cases):
        case_label = f"{label}.leakage_cases[{index}]"
        case = require_exact_keys(
            case_value,
            {"id", "physical_sample_ids", "origin_sample_ids", "expected_error"},
            {"training_origin_sample_id"},
            case_label,
        )
        require_identifier(case["id"], f"{case_label}.id")
        require(case["id"] not in leakage_ids, f"{case_label}.id is duplicated")
        leakage_ids.add(case["id"])
        mutated_cohort = copy.deepcopy(artifact["calibration_cohort"])
        mutated_cohort["physical_sample_ids"] = case["physical_sample_ids"]
        mutated_cohort["origin_sample_ids"] = case["origin_sample_ids"]
        require(
            len(case["origin_sample_ids"]) <= len(case["physical_sample_ids"]),
            f"{case_label}.origin_sample_ids cannot outnumber physical samples",
        )
        mutated_cohort["group_ids"] = []
        mutated_cohort["source_ids"] = []
        mutated_cohort["unit_relations"] = [
            {
                "physical_sample_id": sample_id,
                "origin_sample_id": (
                    case["origin_sample_ids"][sample_index]
                    if sample_index < len(case["origin_sample_ids"])
                    else None
                ),
                "group_ids": [],
                "source_ids": [],
            }
            for sample_index, sample_id in enumerate(case["physical_sample_ids"])
        ]
        mutated_cohort["manifest_fingerprint"] = conformal_manifest_fingerprint(
            mutated_cohort, "manifest_fingerprint"
        )
        validated_cohort = validate_conformal_cohort_manifest(
            mutated_cohort, f"{case_label}.cohort"
        )
        influence = copy.deepcopy(artifact["training_influence"])
        training_origin_sample_id = case.get("training_origin_sample_id")
        if training_origin_sample_id is not None:
            require_identifier(
                training_origin_sample_id,
                f"{case_label}.training_origin_sample_id",
            )
            influence["entries"][0]["origin_sample_ids"] = sorted(
                {
                    *influence["entries"][0]["origin_sample_ids"],
                    training_origin_sample_id,
                }
            )
            influence["manifest_fingerprint"] = conformal_manifest_fingerprint(
                influence, "manifest_fingerprint"
            )
            influence = validate_training_influence_manifest(
                influence, f"{case_label}.training_influence"
            )
        expect_contract_error(
            lambda validated_cohort=validated_cohort: (
                validate_calibration_influence_disjoint(
                    validated_cohort, influence, case_label
                )
            ),
            case["expected_error"],
            case_label,
        )

    baseline_binding = artifact["predictor_binding"]
    baseline_fingerprint = dagml_tcv1_sha256(baseline_binding)
    require(
        baseline_fingerprint == artifact["predictor_binding_fingerprint"],
        f"{label} baseline predictor fingerprint drifted",
    )
    baseline_compatibility = predictor_binding_compatibility_oracle(
        baseline_fingerprint,
        baseline_binding,
        f"{label}.baseline_predictor_compatibility",
    )
    require(
        baseline_compatibility["status"] == "compatible",
        f"{label} baseline PredictorBinding was unexpectedly refused",
    )
    staleness_cases = fixture["staleness_mutations"]
    require(
        isinstance(staleness_cases, list) and bool(staleness_cases),
        f"{label}.staleness_mutations empty",
    )
    stale_ids: set[str] = set()
    for index, case_value in enumerate(staleness_cases):
        case_label = f"{label}.staleness_mutations[{index}]"
        case = require_exact_keys(
            case_value, {"id", "path", "value"}, set(), case_label
        )
        require_identifier(case["id"], f"{case_label}.id")
        require(case["id"] not in stale_ids, f"{case_label}.id is duplicated")
        stale_ids.add(case["id"])
        mutated = apply_json_pointer_mutation(
            baseline_binding, case["path"], case["value"], case_label
        )
        if (
            case["path"] == "/output_binding/prediction_source"
            and case["value"] != "final_refit"
        ):
            mutated["output_binding"]["refit_strategy"] = None
        if case["path"].startswith("/output_binding/"):
            mutated["output_binding"]["binding_fingerprint"] = (
                output_binding_fingerprint(mutated["output_binding"])
            )
        compatibility = predictor_binding_compatibility_oracle(
            baseline_fingerprint,
            mutated,
            case_label,
        )
        require(
            compatibility["status"] == "refused"
            and compatibility["code"] == "dagml.conformal.stale_predictor_binding",
            f"{case_label} did not produce a stale-predictor refusal",
        )

    vectors = fixture["typed_canonical_value_vectors"]
    require(
        isinstance(vectors, list) and bool(vectors),
        f"{label}.typed_canonical_value_vectors empty",
    )
    vector_ids: set[str] = set()
    for index, vector_value in enumerate(vectors):
        vector_label = f"{label}.typed_canonical_value_vectors[{index}]"
        vector = require_exact_keys(
            vector_value,
            {
                "id",
                "value",
                "equivalent_value",
                "expected_preimage_hex",
                "expected_sha256",
            },
            set(),
            vector_label,
        )
        require_identifier(vector["id"], f"{vector_label}.id")
        require(vector["id"] not in vector_ids, f"{vector_label}.id is duplicated")
        vector_ids.add(vector["id"])
        preimage = dagml_tcv1_preimage(vector["value"])
        equivalent_preimage = dagml_tcv1_preimage(vector["equivalent_value"])
        require(
            preimage == equivalent_preimage,
            f"{vector_label} equivalent value has a different TCV1 preimage",
        )
        require(
            preimage.hex() == vector["expected_preimage_hex"],
            f"{vector_label} TCV1 preimage drifted",
        )
        require_sha256(vector["expected_sha256"], f"{vector_label}.expected_sha256")
        require(
            hashlib.sha256(preimage).hexdigest() == vector["expected_sha256"],
            f"{vector_label} TCV1 digest drifted",
        )
    require(
        dagml_tcv1_preimage(1) != dagml_tcv1_preimage(1.0),
        f"{label} TCV1 must distinguish integer and float types",
    )
    expect_contract_error(
        lambda: dagml_tcv1_preimage("\ud800"),
        "Unicode surrogate",
        f"{label}.tcv1_surrogate_refusal",
    )
    expect_contract_error(
        lambda: dagml_tcv1_preimage({"é": 1, "é": 2}),
        "colliding NFC object keys",
        f"{label}.tcv1_normalization_collision",
    )

    for owner_path in (
        ("predictor_binding",),
        ("calibration_cohort",),
        ("training_influence",),
    ):
        mutated_artifact = copy.deepcopy(artifact)
        owner = mutated_artifact
        for segment in owner_path:
            owner = owner[segment]
        owner["schema_version"] = True
        refresh_conformal_derived_hashes(
            mutated_artifact,
            bind_influence_to_predictor=True,
        )
        expect_contract_error(
            lambda mutated_artifact=mutated_artifact: (
                validate_conformal_calibration_artifact(
                    mutated_artifact, f"{label}.boolean_nested_version"
                )
            ),
            "schema_version must be integer 1",
            f"{label}.boolean_{owner_path[0]}_schema_version",
        )

    boolean_count_artifact = copy.deepcopy(artifact)
    boolean_count_artifact["effective_sample_count"] = True
    expect_contract_error(
        lambda: validate_conformal_calibration_artifact(
            boolean_count_artifact, f"{label}.boolean_effective_sample_count"
        ),
        "must be a positive integer",
        f"{label}.boolean_effective_sample_count",
    )
    boolean_rank_artifact = copy.deepcopy(artifact)
    boolean_rank_artifact["quantiles"][0]["rank"] = True
    expect_contract_error(
        lambda: validate_conformal_calibration_artifact(
            boolean_rank_artifact, f"{label}.boolean_quantile_rank"
        ),
        "must be a positive integer",
        f"{label}.boolean_quantile_rank",
    )
    nonfinite_patch_artifact = copy.deepcopy(artifact)
    nonfinite_patch_artifact["predictor_binding"]["selected_patches"][0]["value"] = (
        math.nan
    )
    expect_contract_error(
        lambda: validate_conformal_calibration_artifact(
            nonfinite_patch_artifact, f"{label}.nonfinite_patch"
        ),
        "must not contain a non-finite float",
        f"{label}.nonfinite_patch",
    )
    nonfinite_diagnostics_artifact = copy.deepcopy(artifact)
    nonfinite_diagnostics_artifact["diagnostics"]["bad"] = math.inf
    expect_contract_error(
        lambda: validate_conformal_calibration_artifact(
            nonfinite_diagnostics_artifact, f"{label}.nonfinite_diagnostics"
        ),
        "must not contain a non-finite float",
        f"{label}.nonfinite_diagnostics",
    )
    integer_quantile_artifact = copy.deepcopy(artifact)
    integer_quantile_artifact["quantiles"][0]["values"][0]["value"] = 2
    expect_contract_error(
        lambda: validate_conformal_calibration_artifact(
            integer_quantile_artifact, f"{label}.integer_token_quantile"
        ),
        "must be a finite non-negative binary64 float token",
        f"{label}.integer_token_quantile",
    )

    cohort_without_axes = copy.deepcopy(artifact["calibration_cohort"])
    del cohort_without_axes["axes_fingerprint"]
    cohort_without_origins = copy.deepcopy(artifact["calibration_cohort"])
    del cohort_without_origins["origin_sample_ids"]
    influence_without_node = copy.deepcopy(artifact["training_influence"])
    del influence_without_node["entries"][0]["node_id"]
    influence_without_origins = copy.deepcopy(artifact["training_influence"])
    del influence_without_origins["entries"][0]["origin_sample_ids"]
    predictor_without_patches = copy.deepcopy(artifact["predictor_binding"])
    del predictor_without_patches["selected_patches"]
    binding_without_plugin = copy.deepcopy(
        artifact["predictor_binding"]["artifacts"][0]
    )
    del binding_without_plugin["plugin"]
    binding_without_plugin_version = copy.deepcopy(
        artifact["predictor_binding"]["artifacts"][0]
    )
    del binding_without_plugin_version["plugin_version"]
    spec_without_seed = copy.deepcopy(artifact["calibration_spec"])
    del spec_without_seed["seed"]
    for omission_label, action in (
        (
            "artifact_diagnostics",
            lambda: validate_conformal_calibration_artifact(
                {
                    key: member
                    for key, member in artifact.items()
                    if key != "diagnostics"
                },
                f"{label}.missing_diagnostics",
            ),
        ),
        (
            "artifact_warnings",
            lambda: validate_conformal_calibration_artifact(
                {key: member for key, member in artifact.items() if key != "warnings"},
                f"{label}.missing_warnings",
            ),
        ),
        (
            "cohort_axes_fingerprint",
            lambda: validate_conformal_cohort_manifest(
                cohort_without_axes, f"{label}.missing_axes_fingerprint"
            ),
        ),
        (
            "cohort_origin_sample_ids",
            lambda: validate_conformal_cohort_manifest(
                cohort_without_origins, f"{label}.missing_cohort_origin_sample_ids"
            ),
        ),
        (
            "influence_node_id",
            lambda: validate_training_influence_manifest(
                influence_without_node, f"{label}.missing_influence_node_id"
            ),
        ),
        (
            "influence_origin_sample_ids",
            lambda: validate_training_influence_manifest(
                influence_without_origins,
                f"{label}.missing_influence_origin_sample_ids",
            ),
        ),
        (
            "predictor_selected_patches",
            lambda: validate_predictor_binding(
                predictor_without_patches, f"{label}.missing_selected_patches"
            ),
        ),
        (
            "artifact_plugin",
            lambda: validate_predictor_artifact_binding(
                binding_without_plugin, f"{label}.missing_artifact_plugin"
            ),
        ),
        (
            "artifact_plugin_version",
            lambda: validate_predictor_artifact_binding(
                binding_without_plugin_version,
                f"{label}.missing_artifact_plugin_version",
            ),
        ),
        (
            "calibration_seed",
            lambda: validate_calibration_spec(
                spec_without_seed, f"{label}.missing_calibration_seed"
            ),
        ),
    ):
        expect_contract_error(
            action,
            "is missing required field(s)",
            f"{label}.canonical_omission_{omission_label}",
        )

    for unsupported_version in (0, 2, True):
        mutated_artifact = copy.deepcopy(artifact)
        mutated_artifact["schema_version"] = unsupported_version
        expect_contract_error(
            lambda mutated_artifact=mutated_artifact: (
                validate_conformal_calibration_artifact(
                    mutated_artifact, f"{label}.unsupported_artifact"
                )
            ),
            "schema_version must be integer 1",
            f"{label}.artifact_schema_version_{unsupported_version}",
        )
