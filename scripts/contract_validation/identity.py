"""Validate data envelopes, feature layouts, fold identity, and representations."""

from __future__ import annotations

import copy
import math
from typing import Any

from .common import (
    canonical_json_sha256,
    require,
    require_data_name,
    require_identifier,
    require_non_empty_string,
    require_non_negative_int,
    require_optional_non_empty_string,
    require_positive_int,
    require_sha256,
    validate_metadata_object,
    validate_optional_string_array,
)
from .paths import (
    COMBINATION_MODES,
    ENTITY_UNIT_LEVELS,
    OPERATOR_VARIANT_LABEL_FIXTURE_ID,
    REPRESENTATION_COMPATIBILITY_OUTCOMES,
    REPRESENTATION_COMPATIBILITY_SEVERITIES,
    REPRESENTATION_KINDS,
    REPRESENTATION_MISSING_SOURCE_POLICIES,
)


def validate_combination_plan(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    mode = value.get("mode")
    require(mode in COMBINATION_MODES, f"{label}.mode is invalid")
    component_source_ids = validate_optional_string_array(
        value.get("component_source_ids"),
        f"{label}.component_source_ids",
    )
    validate_optional_string_array(
        value.get("component_unit_ids"),
        f"{label}.component_unit_ids",
    )
    require_optional_non_empty_string(value.get("match_key"), f"{label}.match_key")
    require_optional_non_empty_string(
        value.get("reference_source_id"),
        f"{label}.reference_source_id",
    )
    seed = value.get("seed")
    if seed is not None:
        require_non_negative_int(seed, f"{label}.seed")
    cap = value.get("cap")
    if cap is not None:
        require_positive_int(cap, f"{label}.cap")
    budget = value.get("budget")
    if budget is not None:
        require_positive_int(budget, f"{label}.budget")
    missing_source_policy = value.get("missing_source_policy")
    if missing_source_policy is not None:
        require(
            missing_source_policy in REPRESENTATION_MISSING_SOURCE_POLICIES,
            f"{label}.missing_source_policy is invalid",
        )
    validate_metadata_object(value.get("metadata"), f"{label}.metadata")

    if mode in {"cartesian", "zip"}:
        require(
            len(component_source_ids) >= 2,
            f"{label}.{mode} requires at least two component_source_ids",
        )
    elif mode == "match_by":
        require(value.get("match_key") is not None, f"{label}.match_key is required")
    elif mode == "sample_k":
        require(seed is not None, f"{label}.seed is required")
        require(cap is not None, f"{label}.cap is required")
    elif mode == "reference_broadcast":
        reference = value.get("reference_source_id")
        require(reference is not None, f"{label}.reference_source_id is required")
        require(
            not component_source_ids or reference in component_source_ids,
            f"{label}.reference_source_id must be listed in component_source_ids",
        )


def require_unit_level(value: Any, label: str) -> None:
    require(value in ENTITY_UNIT_LEVELS, f"{label} has invalid entity unit level")


def require_combo_like_output(value: Any, label: str) -> None:
    require(
        value in {"combo", "observation"},
        f"{label} output_unit_level must be combo or observation",
    )


def representation_output_unit_level(value: dict[str, Any]) -> Any:
    return value.get("output_unit_level")


def validate_representation_plan(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    kind = value.get("kind")
    require(kind in REPRESENTATION_KINDS, f"{label}.kind is invalid")

    if kind == "aggregate":
        require_unit_level(value.get("input_unit_level"), f"{label}.input_unit_level")
        require_unit_level(value.get("output_unit_level"), f"{label}.output_unit_level")
        require_optional_non_empty_string(
            value.get("reducer_id"), f"{label}.reducer_id"
        )
        require_optional_non_empty_string(value.get("method"), f"{label}.method")
        require(
            value.get("cardinality") == "many_to_one",
            f"{label}.cardinality must be many_to_one",
        )
        return

    if kind in {"cartesian_product", "monte_carlo_cartesian"}:
        combination_plan = value.get("combination_plan")
        validate_combination_plan(combination_plan, f"{label}.combination_plan")
        expected_mode = "cartesian" if kind == "cartesian_product" else "sample_k"
        require(
            combination_plan.get("mode") == expected_mode,
            f"{label}.combination_plan.mode must be {expected_mode}",
        )
        require_unit_level(value.get("output_unit_level"), f"{label}.output_unit_level")
        require_combo_like_output(value.get("output_unit_level"), label)
        expected_cardinality = (
            "many_to_many" if kind == "cartesian_product" else "bounded_many"
        )
        require(
            value.get("cardinality") == expected_cardinality,
            f"{label}.cardinality must be {expected_cardinality}",
        )
        preserve_provenance = value.get("preserve_provenance")
        if preserve_provenance is not None:
            require(
                isinstance(preserve_provenance, bool),
                f"{label}.preserve_provenance bool",
            )
        return

    if kind == "stack_fixed":
        require_unit_level(value.get("output_unit_level"), f"{label}.output_unit_level")
        require(
            value.get("cardinality") == "one_to_many",
            f"{label}.cardinality must be one_to_many",
        )
        require_positive_int(
            value.get("expected_cardinality"),
            f"{label}.expected_cardinality",
        )
        validate_optional_string_array(
            value.get("component_source_ids"),
            f"{label}.component_source_ids",
        )
        return

    require(kind == "stack_padded_masked", f"{label}.kind is invalid")
    require_unit_level(value.get("output_unit_level"), f"{label}.output_unit_level")
    require(
        value.get("cardinality") == "bounded_many",
        f"{label}.cardinality must be bounded_many",
    )
    require_positive_int(
        value.get("expected_cardinality"),
        f"{label}.expected_cardinality",
    )
    require(
        value.get("missing_source_policy") in {"mask", "pad"},
        f"{label}.missing_source_policy must be mask or pad",
    )
    requires_missing_masks = value.get("requires_missing_masks", True)
    require(
        requires_missing_masks is True,
        f"{label}.requires_missing_masks must be true",
    )
    validate_optional_string_array(
        value.get("component_source_ids"),
        f"{label}.component_source_ids",
    )


def validate_representation_compatibility_report(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    policy = value.get("policy")
    outcome = value.get("outcome")
    require(
        policy in REPRESENTATION_MISSING_SOURCE_POLICIES,
        f"{label}.policy is invalid",
    )
    require(
        outcome in REPRESENTATION_COMPATIBILITY_OUTCOMES,
        f"{label}.outcome is invalid",
    )
    require_optional_non_empty_string(
        value.get("fallback_used"), f"{label}.fallback_used"
    )
    warning_severity = value.get("warning_severity")
    if warning_severity is not None:
        require(
            warning_severity in REPRESENTATION_COMPATIBILITY_SEVERITIES,
            f"{label}.warning_severity is invalid",
        )
    counts = {}
    for field in (
        "affected_source_count",
        "affected_repetition_count",
        "affected_sample_count",
    ):
        count = value.get(field, 0)
        require_non_negative_int(count, f"{label}.{field}")
        counts[field] = count
    for field in ("train_relation_fingerprint", "predict_relation_fingerprint"):
        fingerprint = value.get(field)
        if fingerprint is not None:
            require_sha256(fingerprint, f"{label}.{field}")
    for field in ("train_unit_count", "predict_unit_count"):
        count = value.get(field)
        if count is not None:
            require_non_negative_int(count, f"{label}.{field}")
    for field in (
        "fixed_width_required",
        "final_reducer_stabilizes_output",
        "cartesian_combo_count_changed",
        "late_fusion_branch_delta",
    ):
        require(
            isinstance(value.get(field, False), bool), f"{label}.{field} must be bool"
        )
    messages = value.get("messages", [])
    require(isinstance(messages, list), f"{label}.messages must be an array")
    for index, message in enumerate(messages):
        require_non_empty_string(message, f"{label}.messages[{index}]")
    validate_metadata_object(value.get("metadata"), f"{label}.metadata")

    affected_total = sum(counts.values())
    fallback_used = value.get("fallback_used")
    if affected_total == 0:
        require(
            outcome != "compatible_with_fallback",
            f"{label}.outcome cannot use fallback when no units are affected",
        )
        require(
            warning_severity is None,
            f"{label}.warning_severity requires affected units",
        )
    elif policy == "strict":
        require(outcome == "incompatible", f"{label}.strict affected outcome invalid")
        require(fallback_used is None, f"{label}.strict cannot use fallback")
    else:
        require(warning_severity is not None, f"{label}.warning_severity required")
        require(
            outcome != "compatible", f"{label}.affected outcome cannot be compatible"
        )
        if outcome == "compatible_with_fallback":
            require(fallback_used is not None, f"{label}.fallback_used required")
    if outcome == "incompatible":
        require(fallback_used is None, f"{label}.incompatible cannot use fallback")

    train_unit_count = value.get("train_unit_count")
    predict_unit_count = value.get("predict_unit_count")
    unit_count_changed = (
        train_unit_count is not None
        and predict_unit_count is not None
        and train_unit_count != predict_unit_count
    )
    if value.get("fixed_width_required", False) and unit_count_changed:
        if outcome != "incompatible":
            require(
                policy in {"mask", "pad"} or fallback_used in {"mask", "pad"},
                f"{label}.fixed_width mismatch requires mask or pad",
            )
    if value.get("cartesian_combo_count_changed", False):
        if outcome != "incompatible":
            require(
                value.get("final_reducer_stabilizes_output", False) is True,
                f"{label}.cartesian_combo_count_changed requires final reducer",
            )
    if value.get("late_fusion_branch_delta", False):
        if outcome != "incompatible":
            require(
                policy
                in {
                    "drop_incomplete",
                    "impute_declared",
                    "mask",
                    "partial_model",
                    "pad",
                }
                or fallback_used
                in {
                    "drop_incomplete",
                    "impute_declared",
                    "mask",
                    "partial_model",
                    "pad",
                },
                f"{label}.late_fusion_branch_delta requires declared fallback policy",
            )


def validate_representation_replay_manifest(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    require_identifier(value.get("manifest_id"), f"{label}.manifest_id")
    representation_plan = value.get("representation_plan")
    validate_representation_plan(representation_plan, f"{label}.representation_plan")
    combination_plan = value.get("combination_plan")
    if combination_plan is not None:
        validate_combination_plan(combination_plan, f"{label}.combination_plan")
    output_unit_level = value.get("output_unit_level")
    require_unit_level(output_unit_level, f"{label}.output_unit_level")
    require(
        output_unit_level == representation_output_unit_level(representation_plan),
        f"{label}.output_unit_level must match representation_plan",
    )
    require_optional_non_empty_string(
        value.get("output_representation"),
        f"{label}.output_representation",
    )
    require_optional_non_empty_string(
        value.get("final_reduction_id"),
        f"{label}.final_reduction_id",
    )
    sample_observation_mapping = value.get("sample_observation_mapping", [])
    require(
        isinstance(sample_observation_mapping, list),
        f"{label}.sample_observation_mapping must be an array",
    )
    sample_source_pairs: set[tuple[str, str]] = set()
    for index, mapping in enumerate(sample_observation_mapping):
        mapping_label = f"{label}.sample_observation_mapping[{index}]"
        require(isinstance(mapping, dict), f"{mapping_label} must be an object")
        require_non_empty_string(
            mapping.get("physical_sample_id"),
            f"{mapping_label}.physical_sample_id",
        )
        require_non_empty_string(mapping.get("source_id"), f"{mapping_label}.source_id")
        observation_ids = mapping.get("observation_ids")
        require(
            isinstance(observation_ids, list) and observation_ids,
            f"{mapping_label}.observation_ids must be a non-empty array",
        )
        for obs_index, observation_id in enumerate(observation_ids):
            require_non_empty_string(
                observation_id,
                f"{mapping_label}.observation_ids[{obs_index}]",
            )
        require(
            len(set(observation_ids)) == len(observation_ids),
            f"{mapping_label}.observation_ids contains duplicates",
        )
        pair = (mapping["physical_sample_id"], mapping["source_id"])
        require(
            pair not in sample_source_pairs,
            f"{mapping_label} duplicates physical_sample_id/source_id",
        )
        sample_source_pairs.add(pair)
    combo_selection = value.get("combo_selection", [])
    require(
        isinstance(combo_selection, list), f"{label}.combo_selection must be an array"
    )
    combo_unit_ids: set[str] = set()
    for index, record in enumerate(combo_selection):
        record_label = f"{label}.combo_selection[{index}]"
        require(isinstance(record, dict), f"{record_label} must be an object")
        require_non_empty_string(
            record.get("combo_unit_id"), f"{record_label}.combo_unit_id"
        )
        require_non_empty_string(
            record.get("physical_sample_id"),
            f"{record_label}.physical_sample_id",
        )
        component_observation_ids = record.get("component_observation_ids")
        require(
            isinstance(component_observation_ids, list) and component_observation_ids,
            f"{record_label}.component_observation_ids must be a non-empty array",
        )
        for component_index, observation_id in enumerate(component_observation_ids):
            require_non_empty_string(
                observation_id,
                f"{record_label}.component_observation_ids[{component_index}]",
            )
        require(
            len(set(component_observation_ids)) == len(component_observation_ids),
            f"{record_label}.component_observation_ids contains duplicates",
        )
        seed = record.get("seed")
        if seed is not None:
            require_non_negative_int(seed, f"{record_label}.seed")
        require(
            record["combo_unit_id"] not in combo_unit_ids,
            f"{record_label}.combo_unit_id duplicates another combo",
        )
        combo_unit_ids.add(record["combo_unit_id"])
    for field in ("qc_policy_refs", "outlier_policy_refs"):
        validate_optional_string_array(value.get(field), f"{label}.{field}")
    for field in ("missing_source_policy", "missing_repetition_policy"):
        policy = value.get(field)
        if policy is not None:
            require(
                policy in REPRESENTATION_MISSING_SOURCE_POLICIES,
                f"{label}.{field} is invalid",
            )
    require_optional_non_empty_string(
        value.get("prediction_representation"),
        f"{label}.prediction_representation",
    )
    final_output_unit_level = value.get("final_output_unit_level")
    if final_output_unit_level is not None:
        require_unit_level(final_output_unit_level, f"{label}.final_output_unit_level")
    for field in ("train_compatibility", "predict_compatibility"):
        report = value.get(field)
        if report is not None:
            validate_representation_compatibility_report(report, f"{label}.{field}")
    for field in ("relation_fingerprint", "feature_schema_fingerprint"):
        field_value = value.get(field)
        if field_value is not None:
            require_sha256(field_value, f"{label}.{field}")
    validate_metadata_object(value.get("metadata"), f"{label}.metadata")


def validate_operator_variant_label_fixture(value: Any, label: str) -> None:
    """Validate the cross-language operator-variant content-fingerprint contract.

    Re-derives the sha256 of the fixture's ``canonical_value`` with the SAME primitive dag-ml uses
    (``sha256`` of the compact, sorted-key JSON bytes) and asserts it equals the pinned
    ``variant_label``. This is the byte-identity check the nirs4all host runs to prove it can
    recompute the SAME fingerprint dag-ml stamps on per-variant reports.
    """
    require(
        isinstance(value, dict),
        f"{label} operator-variant-label fixture must be an object",
    )
    require(
        value.get("schema_version") == 1,
        f"{label} operator-variant-label fixture schema_version must be 1",
    )
    require(
        value.get("fixture_id") == OPERATOR_VARIANT_LABEL_FIXTURE_ID,
        f"{label} operator-variant-label fixture_id mismatch",
    )
    canonical_form = value.get("canonical_form")
    require(
        isinstance(canonical_form, dict),
        f"{label} operator-variant-label fixture must declare canonical_form",
    )
    for field in (
        "definition",
        "kind",
        "class",
        "params",
        "key_ordering",
        "numeric_policy",
        "digest",
    ):
        require_non_empty_string(
            canonical_form.get(field),
            f"{label} operator-variant-label canonical_form.{field}",
        )
    case = value.get("case")
    require(
        isinstance(case, dict),
        f"{label} operator-variant-label fixture must declare a case",
    )
    require_non_empty_string(
        case.get("case_id"), f"{label} operator-variant-label case.case_id"
    )
    canonical_value = case.get("canonical_value")
    require(
        isinstance(canonical_value, list) and bool(canonical_value),
        f"{label} operator-variant-label case.canonical_value must be a non-empty array",
    )
    for index, step in enumerate(canonical_value):
        step_label = f"{label} operator-variant-label canonical_value[{index}]"
        require(isinstance(step, dict), f"{step_label} must be an object")
        require(
            set(step.keys()) == {"kind", "class", "params"},
            f"{step_label} keys must be exactly kind/class/params",
        )
        require_non_empty_string(step.get("kind"), f"{step_label}.kind")
        require(
            isinstance(step.get("class"), str), f"{step_label}.class must be a string"
        )
        require(
            isinstance(step.get("params"), dict),
            f"{step_label}.params must be an object",
        )
    require_sha256(
        case.get("variant_label"), f"{label} operator-variant-label case.variant_label"
    )
    # Byte-identity: the host recomputes the SAME digest from canonical_value.
    recomputed = canonical_json_sha256(canonical_value)
    require(
        recomputed == case["variant_label"],
        f"{label} operator-variant-label digest drifted: recomputed {recomputed} != pinned {case['variant_label']}",
    )


def validate_envelope(envelope: Any, label: str) -> None:
    require(isinstance(envelope, dict), f"{label} envelope must be a JSON object")
    require(
        envelope.get("schema_version") == 1,
        f"{label} envelope schema_version must be 1",
    )
    require_sha256(envelope.get("schema_fingerprint"), f"{label} schema_fingerprint")
    require_sha256(envelope.get("plan_fingerprint"), f"{label} plan_fingerprint")
    relation_fingerprint = envelope.get("relation_fingerprint")
    if relation_fingerprint is not None:
        require_sha256(relation_fingerprint, f"{label} relation_fingerprint")
    for field in ("data_content_fingerprint", "target_content_fingerprint"):
        fingerprint = envelope.get(field)
        if fingerprint is not None:
            require_sha256(fingerprint, f"{label} {field}")

    plan = envelope.get("plan")
    require(isinstance(plan, dict), f"{label} plan must be an object")
    require_non_empty_string(plan.get("id"), f"{label} plan.id")
    require(isinstance(plan.get("steps"), list), f"{label} plan.steps must be an array")
    require_non_empty_string(
        plan.get("output_representation"), f"{label} plan.output_representation"
    )

    relations = envelope.get("coordinator_relations")
    if relations is None:
        return
    require(
        isinstance(relations, dict), f"{label} coordinator_relations must be an object"
    )
    records = relations.get("records")
    require(
        isinstance(records, list) and records,
        f"{label} coordinator_relations.records must be a non-empty array",
    )
    observation_samples: dict[str, str] = {}
    effective_unit_ids: dict[str, str] = {}
    for index, record in enumerate(records):
        record_label = f"{label} coordinator relation #{index}"
        require(isinstance(record, dict), f"{record_label} must be an object")
        unit_level = record.get("unit_level", "observation")
        require(
            unit_level in {"physical_sample", "source_sample", "observation", "combo"},
            f"{record_label}.unit_level invalid",
        )
        observation_id = record.get("observation_id")
        sample_id = record.get("sample_id")
        require_non_empty_string(observation_id, f"{record_label}.observation_id")
        require_non_empty_string(sample_id, f"{record_label}.sample_id")
        require(
            observation_id not in observation_samples,
            f"{record_label}.observation_id duplicates another relation",
        )
        observation_samples[observation_id] = sample_id
        for field in (
            "unit_id",
            "target_id",
            "group_id",
            "origin_sample_id",
            "source_id",
            "derived_unit_id",
            "quality_flag",
        ):
            value = record.get(field)
            if value is not None:
                require_non_empty_string(value, f"{record_label}.{field}")
        rep_id = record.get("rep_id")
        if rep_id is not None:
            require_data_name(rep_id, f"{record_label}.rep_id")
        if unit_level == "source_sample":
            require(
                record.get("source_id") is not None,
                f"{record_label} source_sample requires source_id",
            )
        effective_unit_id = record.get("unit_id")
        if effective_unit_id is None:
            if unit_level == "physical_sample":
                effective_unit_id = sample_id
            elif unit_level == "source_sample":
                effective_unit_id = f"{sample_id}::{record.get('source_id')}"
            elif unit_level == "combo":
                effective_unit_id = record.get("derived_unit_id")
                require(
                    effective_unit_id is not None,
                    f"{record_label} combo requires derived_unit_id",
                )
            else:
                effective_unit_id = observation_id
        require(
            effective_unit_id not in effective_unit_ids,
            f"{record_label}.effective_unit_id duplicates {effective_unit_ids.get(effective_unit_id)}",
        )
        effective_unit_ids[effective_unit_id] = observation_id
        components = record.get("component_observation_ids", [])
        require(
            isinstance(components, list),
            f"{record_label}.component_observation_ids must be an array",
        )
        require(
            len(set(components)) == len(components),
            f"{record_label}.component_observation_ids duplicate entries",
        )
        for component_index, component_id in enumerate(components):
            require_non_empty_string(
                component_id,
                f"{record_label}.component_observation_ids[{component_index}]",
            )
        if unit_level != "combo":
            require(
                not components,
                f"{record_label}.component_observation_ids require unit_level combo",
            )
        sample_weight = record.get("sample_influence_weight")
        if sample_weight is not None:
            require(
                isinstance(sample_weight, (int, float))
                and not isinstance(sample_weight, bool)
                and math.isfinite(sample_weight)
                and sample_weight > 0,
                f"{record_label}.sample_influence_weight must be finite and > 0",
            )
        if "is_augmented" in record:
            require(
                isinstance(record["is_augmented"], bool),
                f"{record_label}.is_augmented must be boolean",
            )
    for index, record in enumerate(records):
        if record.get("unit_level", "observation") != "combo":
            continue
        record_label = f"{label} coordinator relation #{index}"
        components = record.get("component_observation_ids", [])
        require(
            record.get("derived_unit_id") is not None,
            f"{record_label} combo requires derived_unit_id",
        )
        require(components, f"{record_label} combo requires component_observation_ids")
        origin_sample_id = record.get("origin_sample_id")
        if origin_sample_id is not None:
            require(
                origin_sample_id == record["sample_id"],
                f"{record_label}.origin_sample_id must equal sample_id for combo",
            )
        for component_id in components:
            require(
                component_id in observation_samples,
                f"{record_label} references missing component observation {component_id}",
            )
            require(
                observation_samples[component_id] == record["sample_id"],
                f"{record_label} component {component_id} belongs to another sample",
            )


def validate_feature_fusion_selector(selector: Any, label: str) -> None:
    require(isinstance(selector, dict), f"{label} selector must be a JSON object")
    require(
        selector.get("schema_version") == 1,
        f"{label} selector schema_version must be 1",
    )
    require_non_empty_string(selector.get("feature_set_id"), f"{label}.feature_set_id")
    sources = selector.get("sources")
    require(
        isinstance(sources, list) and sources,
        f"{label}.sources must be a non-empty array",
    )
    source_ids: list[str] = []
    for index, source in enumerate(sources):
        source_label = f"{label}.sources[{index}]"
        require(isinstance(source, dict), f"{source_label} must be an object")
        require_non_empty_string(source.get("source_id"), f"{source_label}.source_id")
        require_non_empty_string(
            source.get("feature_set_id"), f"{source_label}.feature_set_id"
        )
        source_ids.append(source["source_id"])
        columns = source.get("columns")
        if columns is not None:
            require(
                isinstance(columns, list) and columns,
                f"{source_label}.columns must be a non-empty array when present",
            )
            for column_index, column in enumerate(columns):
                require_non_empty_string(
                    column, f"{source_label}.columns[{column_index}]"
                )
    require(
        len(set(source_ids)) == len(source_ids),
        f"{label}.sources contain duplicate source ids",
    )

    alignment = selector.get("alignment")
    require(isinstance(alignment, dict), f"{label}.alignment must be an object")
    require(
        alignment.get("mode") in {"inner", "left", "outer"},
        f"{label}.alignment.mode must be inner, left or outer",
    )
    sample_ids = alignment.get("sample_ids")
    require(
        isinstance(sample_ids, list) and sample_ids,
        f"{label}.alignment.sample_ids must be a non-empty array",
    )
    for index, sample_id in enumerate(sample_ids):
        require_non_empty_string(sample_id, f"{label}.alignment.sample_ids[{index}]")
    require(
        len(set(sample_ids)) == len(sample_ids),
        f"{label}.alignment.sample_ids contain duplicates",
    )
    masks = alignment.get("masks")
    require(
        isinstance(masks, list) and masks, f"{label}.alignment.masks must be non-empty"
    )
    mask_source_ids: list[str] = []
    for index, mask in enumerate(masks):
        mask_label = f"{label}.alignment.masks[{index}]"
        require(isinstance(mask, dict), f"{mask_label} must be an object")
        require_non_empty_string(mask.get("source_id"), f"{mask_label}.source_id")
        mask_source_ids.append(mask["source_id"])
        require(
            mask.get("sample_ids") == sample_ids,
            f"{mask_label}.sample_ids order mismatch",
        )
        present = mask.get("present")
        require(
            isinstance(present, list) and len(present) == len(sample_ids),
            f"{mask_label}.present length must match sample_ids",
        )
        for present_index, value in enumerate(present):
            require(
                isinstance(value, bool),
                f"{mask_label}.present[{present_index}] must be bool",
            )
    require(
        set(mask_source_ids) == set(source_ids),
        f"{label}.alignment masks must match sources",
    )

    policy = selector.get("policy")
    if policy is not None:
        require(isinstance(policy, dict), f"{label}.policy must be an object")
        namespace_columns = policy.get("namespace_columns")
        if namespace_columns is not None:
            require(
                isinstance(namespace_columns, bool),
                f"{label}.policy.namespace_columns must be bool",
            )
    combination_plan = selector.get("combination_plan")
    if combination_plan is not None:
        validate_combination_plan(combination_plan, f"{label}.combination_plan")
    representation_plan = selector.get("representation_plan")
    if representation_plan is not None:
        validate_representation_plan(
            representation_plan, f"{label}.representation_plan"
        )

    source_layout = selector.get("source_layout")
    if source_layout is not None:
        validate_feature_fusion_source_layout(
            source_layout,
            selector["feature_set_id"],
            sources,
            policy,
            label,
        )


def validate_feature_fusion_source_layout(
    source_layout: Any,
    feature_set_id: str,
    sources: list[Any],
    policy: Any,
    label: str,
) -> None:
    require(isinstance(source_layout, dict), f"{label}.source_layout must be an object")
    require(
        source_layout.get("kind") == "by_source_concat",
        f"{label}.source_layout.kind must be by_source_concat",
    )
    source_order = source_layout.get("source_order")
    require(
        isinstance(source_order, list) and source_order,
        f"{label}.source_layout.source_order must be a non-empty array",
    )
    for index, source_id in enumerate(source_order):
        require_non_empty_string(
            source_id, f"{label}.source_layout.source_order[{index}]"
        )
    require(
        len(set(source_order)) == len(source_order),
        f"{label}.source_layout.source_order contains duplicates",
    )
    selector_order = [source["source_id"] for source in sources]
    require(
        source_order == selector_order,
        f"{label}.source_layout.source_order must match sources order",
    )

    blocks = source_layout.get("blocks")
    require(
        isinstance(blocks, list) and len(blocks) == len(source_order),
        f"{label}.source_layout.blocks must match source_order length",
    )
    expected_column_start = 0
    for index, block in enumerate(blocks):
        block_label = f"{label}.source_layout.blocks[{index}]"
        require(isinstance(block, dict), f"{block_label} must be an object")
        require(
            block.get("source_id") == source_order[index],
            f"{block_label}.source_id must match source_order",
        )
        preprocessing_output = block.get("preprocessing_output")
        require(
            isinstance(preprocessing_output, dict),
            f"{block_label}.preprocessing_output must be an object",
        )
        require_non_empty_string(
            preprocessing_output.get("feature_set_id"),
            f"{block_label}.preprocessing_output.feature_set_id",
        )
        require_non_empty_string(
            preprocessing_output.get("representation_id"),
            f"{block_label}.preprocessing_output.representation_id",
        )
        source = sources[index]
        require(
            preprocessing_output["feature_set_id"] == source["feature_set_id"],
            f"{block_label}.preprocessing_output.feature_set_id must match source feature_set_id",
        )
        fit_scope = preprocessing_output.get("fit_scope")
        if fit_scope is not None:
            require(
                fit_scope
                in {"stateless", "fold_train", "full_train", "inference_only"},
                f"{block_label}.preprocessing_output.fit_scope is invalid",
            )
        adapter_id = preprocessing_output.get("adapter_id")
        if adapter_id is not None:
            require_non_empty_string(
                adapter_id, f"{block_label}.preprocessing_output.adapter_id"
            )
        column_start = block.get("column_start")
        require(
            isinstance(column_start, int) and column_start == expected_column_start,
            f"{block_label}.column_start must be contiguous",
        )
        column_count = block.get("column_count")
        require(
            isinstance(column_count, int) and column_count > 0,
            f"{block_label}.column_count must be a positive integer",
        )
        feature_names = block.get("feature_names")
        if feature_names is not None:
            require(
                isinstance(feature_names, list) and len(feature_names) == column_count,
                f"{block_label}.feature_names length must match column_count",
            )
            require(
                len(set(feature_names)) == len(feature_names),
                f"{block_label}.feature_names contains duplicates",
            )
            for feature_index, feature_name in enumerate(feature_names):
                require_non_empty_string(
                    feature_name,
                    f"{block_label}.feature_names[{feature_index}]",
                )
            columns = source.get("columns")
            if columns is not None:
                require(
                    feature_names == columns,
                    f"{block_label}.feature_names must match source columns",
                )
        expected_column_start += column_count

    concat = source_layout.get("concat")
    require(isinstance(concat, dict), f"{label}.source_layout.concat must be an object")
    require(
        concat.get("feature_set_id") == feature_set_id,
        f"{label}.source_layout.concat.feature_set_id must match selector feature_set_id",
    )
    require_non_empty_string(
        concat.get("representation_id"),
        f"{label}.source_layout.concat.representation_id",
    )
    require(
        concat.get("axis") == "feature",
        f"{label}.source_layout.concat.axis must be feature",
    )
    require(
        concat.get("total_column_count") == expected_column_start,
        f"{label}.source_layout.concat.total_column_count must match block spans",
    )
    require(
        concat.get("preserve_source_order") is True,
        f"{label}.source_layout.concat.preserve_source_order must be true",
    )
    namespace_columns = concat.get("namespace_columns")
    require(
        isinstance(namespace_columns, bool),
        f"{label}.source_layout.concat.namespace_columns must be bool",
    )
    if isinstance(policy, dict) and "namespace_columns" in policy:
        require(
            namespace_columns == policy["namespace_columns"],
            f"{label}.source_layout.concat.namespace_columns must match policy",
        )


def validate_fold_set_fixture(fold_set: Any, label: str) -> None:
    require(isinstance(fold_set, dict), f"{label} fold set must be an object")
    require_non_empty_string(fold_set.get("id"), f"{label}.id")
    sample_ids = fold_set.get("sample_ids")
    require(
        isinstance(sample_ids, list) and sample_ids,
        f"{label}.sample_ids must be non-empty",
    )
    for index, sample_id in enumerate(sample_ids):
        require_data_name(sample_id, f"{label}.sample_ids[{index}]")
    require(
        len(set(sample_ids)) == len(sample_ids),
        f"{label}.sample_ids contain duplicates",
    )
    sample_set = set(sample_ids)

    sample_groups = fold_set.get("sample_groups", {})
    require(isinstance(sample_groups, dict), f"{label}.sample_groups must be an object")
    for sample_id, group_id in sample_groups.items():
        require(
            sample_id in sample_set, f"{label}.sample_groups references unknown sample"
        )
        require_data_name(group_id, f"{label}.sample_groups[{sample_id}]")
    if sample_groups:
        require(
            set(sample_groups) == sample_set,
            f"{label}.sample_groups must cover every sample when present",
        )
    partition_mode = validate_fold_set_extensions(fold_set, sample_set, label)

    folds = fold_set.get("folds")
    require(isinstance(folds, list) and folds, f"{label}.folds must be non-empty")
    fold_ids: list[str] = []
    validation_counts = {sample_id: 0 for sample_id in sample_ids}
    for index, fold in enumerate(folds):
        fold_label = f"{label}.folds[{index}]"
        require(isinstance(fold, dict), f"{fold_label} must be an object")
        require_identifier(fold.get("fold_id"), f"{fold_label}.fold_id")
        fold_ids.append(fold["fold_id"])
        train = fold.get("train_sample_ids")
        validation = fold.get("validation_sample_ids")
        require(
            isinstance(train, list), f"{fold_label}.train_sample_ids must be an array"
        )
        require(
            isinstance(validation, list) and validation,
            f"{fold_label}.validation_sample_ids must be non-empty",
        )
        for sample_id in train + validation:
            require_data_name(sample_id, f"{fold_label} sample id")
            require(
                sample_id in sample_set,
                f"{fold_label} references unknown sample `{sample_id}`",
            )
        require(
            len(set(train)) == len(train),
            f"{fold_label}.train_sample_ids contain duplicates",
        )
        require(
            len(set(validation)) == len(validation),
            f"{fold_label}.validation_sample_ids contain duplicates",
        )
        require(
            set(train).isdisjoint(validation),
            f"{fold_label} has train/validation overlap",
        )
        for sample_id in validation:
            validation_counts[sample_id] += 1
    require(len(set(fold_ids)) == len(fold_ids), f"{label}.fold_id contains duplicates")
    if partition_mode == "partition":
        for sample_id, count in validation_counts.items():
            require(
                count == 1,
                f"{label} sample `{sample_id}` appears in validation {count} time(s)",
            )


def validate_fold_set_extensions(fold_set: dict, sample_set: set, label: str) -> str:
    """Check the optional FoldSet fields shared with dag-ml-data; return the partition mode."""
    partition_mode = fold_set.get("partition_mode", "partition")
    require(
        partition_mode in {"partition", "resampled"},
        f"{label}.partition_mode must be partition or resampled",
    )
    require(
        fold_set.get("train_exclusion", "relations") in {"relations", "fold_local"},
        f"{label}.train_exclusion must be relations or fold_local",
    )
    target_missing = fold_set.get("target_missing_sample_ids", [])
    require(
        isinstance(target_missing, list),
        f"{label}.target_missing_sample_ids must be an array",
    )
    for index, sample_id in enumerate(target_missing):
        require_data_name(sample_id, f"{label}.target_missing_sample_ids[{index}]")
    require(
        len(set(target_missing)) == len(target_missing),
        f"{label}.target_missing_sample_ids contain duplicates",
    )
    require(
        sample_set.isdisjoint(target_missing),
        f"{label}.target_missing_sample_ids must stay outside the CV universe",
    )
    return partition_mode


def canonical_fold_set_fingerprint(fold_set: Any) -> str:
    canonical = copy.deepcopy(fold_set)
    canonical["sample_ids"] = sorted(canonical["sample_ids"])
    canonical["folds"] = sorted(canonical["folds"], key=lambda fold: fold["fold_id"])
    for fold in canonical["folds"]:
        fold["train_sample_ids"] = sorted(fold["train_sample_ids"])
        fold["validation_sample_ids"] = sorted(fold["validation_sample_ids"])
        if fold.get("metadata") == {}:
            fold.pop("metadata")
    if canonical.get("sample_groups") == {}:
        canonical.pop("sample_groups")
    if canonical.get("partition_mode") == "partition":
        canonical.pop("partition_mode")
    if canonical.get("train_exclusion") == "relations":
        canonical.pop("train_exclusion")
    if "target_missing_sample_ids" in canonical:
        canonical["target_missing_sample_ids"] = sorted(canonical["target_missing_sample_ids"])
        if not canonical["target_missing_sample_ids"]:
            canonical.pop("target_missing_sample_ids")
    return canonical_json_sha256(canonical)
