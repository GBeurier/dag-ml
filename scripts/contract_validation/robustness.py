"""Validate conformal robustness scenarios, reports, and numerical evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from decimal import Decimal
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry

from .common import (
    ContractError,
    dagml_tcv1_preimage,
    dagml_tcv1_sha256,
    reject_nonstandard_json_constant,
    require,
    require_non_empty_string,
    require_sha256,
    validate_draft_2020_instance,
)
from .conformal import (
    conformal_finite_sample_rank,
    validate_conformal_calibration_artifact,
    validate_conformal_coverages,
    validate_training_influence_manifest,
)
from .evidence import validate_artifact_pack_schema_dependency_closure
from .paths import (
    CANONICAL_ORACLE_ARTIFACT_RELS,
    CONFORMAL_COHORT_ROLES,
    CONFORMAL_METRICS_GOLDEN_REL,
    CONFORMAL_PORTABLE_INT_MAX,
    CONFORMAL_ROBUSTNESS_CONTRACTS,
    CONFORMAL_ROBUSTNESS_GOLDEN_REL,
    ROBUSTNESS_RNG_ORACLE_ARTIFACT_RELS,
)


def conformal_robustness_is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def conformal_robustness_is_binary64(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value)


def reject_conformal_robustness_runtime_handles(
    value: Any, label: str = "document"
) -> None:
    """Reject opaque handles anywhere in a portable W0.6 document."""

    if isinstance(value, list):
        for index, member in enumerate(value):
            reject_conformal_robustness_runtime_handles(member, f"{label}[{index}]")
    elif isinstance(value, dict):
        for key, member in value.items():
            lowered = key.lower()
            require(
                lowered != "handle"
                and not lowered.endswith("_handle")
                and not lowered.endswith("_handles"),
                f"{label}.{key} contains a forbidden runtime handle",
            )
            reject_conformal_robustness_runtime_handles(member, f"{label}.{key}")


def conformal_robustness_sorted_strings(
    value: Any, label: str, *, non_empty: bool
) -> list[str]:
    require(isinstance(value, list), f"{label} must be an array")
    if non_empty:
        require(bool(value), f"{label} must be non-empty")
    require(
        all(isinstance(item, str) and item for item in value),
        f"{label} has invalid text",
    )
    require(value == sorted(value), f"{label} must be sorted")
    require(len(set(value)) == len(value), f"{label} must be unique")
    return value


def validate_conformal_robustness_fingerprint(
    document: dict[str, Any], field: str, label: str
) -> None:
    require(field in document, f"{label} is missing `{field}`")
    expected = dagml_tcv1_sha256(
        {key: value for key, value in document.items() if key != field}
    )
    require(
        document[field] == expected,
        f"{label}.{field} does not match TCV1 content",
    )


def validate_w06_cohort_manifest(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "cohort manifest must be an object")
    reject_conformal_robustness_runtime_handles(document, "cohort")
    require(document.get("schema_version") == 1, "cohort schema_version must be 1")
    require(
        document.get("role") in CONFORMAL_COHORT_ROLES,
        "cohort role is invalid",
    )
    require(
        document.get("exchangeability_unit") == "physical_sample",
        "cohort unit is invalid",
    )
    physical_sample_ids = conformal_robustness_sorted_strings(
        document.get("physical_sample_ids"),
        "physical_sample_ids",
        non_empty=True,
    )
    for field in ("origin_sample_ids", "group_ids", "source_ids"):
        conformal_robustness_sorted_strings(document.get(field), field, non_empty=False)
    unit_relations = document.get("unit_relations")
    require(
        isinstance(unit_relations, list) and unit_relations,
        "unit_relations must be non-empty",
    )
    relation_sample_ids = [
        relation.get("physical_sample_id") for relation in unit_relations
    ]
    require(
        relation_sample_ids == physical_sample_ids,
        "unit_relations must align exactly with physical_sample_ids",
    )
    relation_origins: set[str] = set()
    relation_groups: set[str] = set()
    relation_sources: set[str] = set()
    for index, relation in enumerate(unit_relations):
        require(
            isinstance(relation, dict), f"unit_relations[{index}] must be an object"
        )
        origin = relation.get("origin_sample_id")
        if origin is not None:
            require_non_empty_string(
                origin, f"unit_relations[{index}].origin_sample_id"
            )
            relation_origins.add(origin)
        relation_groups.update(
            conformal_robustness_sorted_strings(
                relation.get("group_ids"),
                f"unit_relations[{index}].group_ids",
                non_empty=False,
            )
        )
        relation_sources.update(
            conformal_robustness_sorted_strings(
                relation.get("source_ids"),
                f"unit_relations[{index}].source_ids",
                non_empty=False,
            )
        )
    require(
        relation_origins == set(document["origin_sample_ids"]),
        "unit_relations origin closure differs from origin_sample_ids",
    )
    require(
        relation_groups == set(document["group_ids"]),
        "unit_relations group closure differs from group_ids",
    )
    require(
        relation_sources == set(document["source_ids"]),
        "unit_relations source closure differs from source_ids",
    )
    targets = document.get("target_names")
    require(isinstance(targets, list) and targets, "target_names must be non-empty")
    require(
        all(isinstance(target, str) and target for target in targets),
        "target_names has invalid text",
    )
    require(len(set(targets)) == len(targets), "target_names must be unique")
    validate_conformal_robustness_fingerprint(
        document, "manifest_fingerprint", "cohort"
    )
    return document


def assert_w06_calibration_disjoint(
    training_sample_ids: Any,
    training_origin_sample_ids: Any,
    calibration_cohort: Any,
) -> None:
    cohort = validate_w06_cohort_manifest(calibration_cohort)
    require(cohort["role"] == "calibration", "disjointness requires calibration role")
    training_samples = set(
        conformal_robustness_sorted_strings(
            training_sample_ids, "training samples", non_empty=True
        )
    )
    training_origins = set(
        conformal_robustness_sorted_strings(
            training_origin_sample_ids, "training origins", non_empty=False
        )
    )
    calibration_identity = set(cohort["physical_sample_ids"]) | set(
        cohort["origin_sample_ids"]
    )
    overlap = (training_samples | training_origins) & calibration_identity
    require(not overlap, f"calibration influence overlap: {sorted(overlap)}")


def validate_w06_prediction_block(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "prediction block must be an object")
    reject_conformal_robustness_runtime_handles(document, "prediction block")
    units = conformal_robustness_sorted_strings(
        document.get("unit_ids"), "unit_ids", non_empty=True
    )
    targets = document.get("target_names")
    require(isinstance(targets, list) and targets, "target_names must be non-empty")
    binding = document.get("point_output_binding")
    require(isinstance(binding, dict), "point_output_binding must be an object")
    require(
        targets == binding.get("target_names"),
        "target order differs from OutputBinding",
    )
    validate_conformal_robustness_fingerprint(
        binding, "binding_fingerprint", "point OutputBinding"
    )
    intervals = document.get("intervals")
    require(isinstance(intervals, list) and intervals, "intervals must be non-empty")
    require(
        all(isinstance(interval.get("coverage"), float) for interval in intervals),
        "prediction interval coverages must be represented as binary64",
    )
    coverages = validate_conformal_coverages(
        [interval.get("coverage") for interval in intervals]
    )
    previous: tuple[list[list[Any]], list[list[Any]]] | None = None
    has_unbounded = False
    for interval_index, interval in enumerate(intervals):
        lower = interval.get("lower")
        upper = interval.get("upper")
        require(
            isinstance(lower, list) and isinstance(upper, list),
            "interval bounds must be matrices",
        )
        require(
            len(lower) == len(units) == len(upper),
            "interval row count differs from unit_ids",
        )
        for row_index, (lower_row, upper_row) in enumerate(zip(lower, upper)):
            require(
                isinstance(lower_row, list) and isinstance(upper_row, list),
                f"interval row {row_index} must be an array",
            )
            require(
                len(lower_row) == len(targets) == len(upper_row),
                f"interval row {row_index} width differs from target_names",
            )
            for column_index, (lo, hi) in enumerate(zip(lower_row, upper_row)):
                if lo is None or hi is None:
                    require(
                        lo is None and hi is None,
                        "split absolute-residual unbounded endpoints must be paired",
                    )
                    has_unbounded = True
                    continue
                require(
                    isinstance(lo, float)
                    and isinstance(hi, float)
                    and math.isfinite(lo)
                    and math.isfinite(hi),
                    f"interval {interval_index} cell {row_index},{column_index} "
                    "must use finite binary64 endpoints or null",
                )
                require(
                    lo <= hi,
                    f"interval {interval_index} has lower bound above upper bound",
                )
        if previous is not None:
            previous_lower, previous_upper = previous
            for row_index, (lower_row, upper_row) in enumerate(zip(lower, upper)):
                for lo, previous_lo in zip(lower_row, previous_lower[row_index]):
                    require(
                        lo is None or (previous_lo is not None and lo <= previous_lo),
                        "higher coverage interval is not nested",
                    )
                for hi, previous_hi in zip(upper_row, previous_upper[row_index]):
                    require(
                        hi is None or (previous_hi is not None and hi >= previous_hi),
                        "higher coverage interval is not nested",
                    )
        previous = (lower, upper)
    assumption_status = document.get("assumption_status")
    require(
        assumption_status
        in {"declared_exchangeable", "distribution_shift", "not_assessed"},
        "prediction block assumption_status is invalid",
    )
    guarantee_status = document.get("guarantee_status")
    if has_unbounded:
        require(
            guarantee_status == "unavailable",
            "unbounded interval guarantee status must be unavailable",
        )
    else:
        expected_formal = (
            "joint_coverage"
            if document.get("multi_target_policy") == "joint_max"
            else "marginal_coverage"
        )
        if assumption_status == "declared_exchangeable":
            require(
                guarantee_status == expected_formal,
                "declared exchangeability has a mismatched coverage guarantee",
            )
        else:
            require(
                guarantee_status == "diagnostic_only",
                "shifted or unassessed finite interval overclaims coverage",
            )
    require(
        coverages == [interval["coverage"] for interval in intervals],
        "coverage normalization drifted",
    )
    validate_conformal_robustness_fingerprint(
        document, "block_fingerprint", "prediction block"
    )
    return document


def conformal_metric_record_key(record: dict[str, Any]) -> tuple[Any, ...]:
    slice_value = record["slice"]["value"] or ""
    return (
        record["scenario_id"] or "",
        record["severity"] if record["severity"] is not None else -1.0,
        record["slice"]["kind"],
        slice_value,
        record["target_name"] or "",
        record["coverage"],
        record["fold_id"] or "",
        record["repeat_id"] or "",
        record["seed"] if record["seed"] is not None else -1,
    )


def validate_w06_metric_set(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "metric set must be an object")
    reject_conformal_robustness_runtime_handles(document, "metric set")
    for field in (
        "point_prediction_fingerprint",
        "conformal_prediction_block_fingerprint",
        "truth_fingerprint",
        "unit_ids_fingerprint",
    ):
        require_sha256(document.get(field), f"metric set.{field}")
    records = document.get("records")
    require(isinstance(records, list) and records, "metric records must be non-empty")
    keys = [conformal_metric_record_key(record) for record in records]
    require(keys == sorted(keys), "metric records must be canonically sorted")
    require(len(set(keys)) == len(keys), "metric records contain duplicate coordinates")
    for record in records:
        require(
            isinstance(record["coverage"], float),
            "metric coverage must be represented as binary64",
        )
        require(
            record["severity"] is None or isinstance(record["severity"], float),
            "metric severity must be represented as binary64",
        )
        status = record.get("measurement_status")
        if status == "finite":
            numeric_fields = (
                "empirical_coverage",
                "coverage_gap",
                "mean_width",
                "median_width",
                "interval_score",
            )
            require(
                all(
                    isinstance(record[field], float) and math.isfinite(record[field])
                    for field in numeric_fields
                ),
                "finite metric record must contain binary64 values",
            )
            expected_gap = record["empirical_coverage"] - record["coverage"]
            require(
                math.isclose(
                    record["coverage_gap"],
                    expected_gap,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ),
                "coverage_gap does not equal empirical_coverage - coverage",
            )
            if record["guarantee_status"] != "diagnostic_only":
                expected_guarantee = (
                    "joint_coverage"
                    if document.get("multi_target_policy") == "joint_max"
                    else "marginal_coverage"
                )
                require(
                    record["slice"]["kind"] == "all"
                    and record["guarantee_status"] == expected_guarantee,
                    "sliced or mismatched metric record overclaims a coverage guarantee",
                )
        elif status == "unbounded":
            require(
                isinstance(record["empirical_coverage"], float)
                and isinstance(record["coverage_gap"], float)
                and record["empirical_coverage"] == 1.0
                and math.isclose(
                    record["coverage_gap"],
                    1.0 - record["coverage"],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ),
                "unbounded metric coverage arithmetic is invalid",
            )
            require(
                all(
                    record[field] is None
                    for field in ("mean_width", "median_width", "interval_score")
                ),
                "unbounded metric widths and interval score must be null",
            )
            require(
                record["guarantee_status"] == "unavailable",
                "unbounded metric guarantee status must be unavailable",
            )
        else:
            require(status == "unavailable", "metric measurement_status is invalid")
            require(
                all(
                    record[field] is None
                    for field in (
                        "empirical_coverage",
                        "coverage_gap",
                        "mean_width",
                        "median_width",
                        "interval_score",
                        "set_size",
                    )
                ),
                "unavailable metric values must be null",
            )
            require(
                record["guarantee_status"] == "unavailable",
                "unavailable metric guarantee status must be unavailable",
            )
        if document.get("multi_target_policy") == "joint_max":
            require(
                record["target_name"] is None,
                "joint_max metric target_name must be null",
            )
        else:
            require(
                isinstance(record["target_name"], str),
                "marginal metric needs target_name",
            )
        require(record["set_size"] is None, "regression metric set_size must be null")
        require(
            isinstance(record.get("sample_count"), int)
            and not isinstance(record["sample_count"], bool)
            and record["sample_count"] > 0,
            "metric sample_count must be positive",
        )
        require_sha256(
            record.get("unit_ids_fingerprint"),
            "metric record.unit_ids_fingerprint",
        )
    validate_conformal_robustness_fingerprint(
        document, "metric_set_fingerprint", "metric set"
    )
    return document


def validate_w06_domain_assessment(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "domain block must be an object")
    reject_conformal_robustness_runtime_handles(document, "domain block")
    units = conformal_robustness_sorted_strings(
        document.get("unit_ids"), "unit_ids", non_empty=True
    )
    assessments = document.get("assessments")
    require(isinstance(assessments, list), "assessments must be an array")
    ids = [record["unit_id"] for record in assessments]
    require(ids == units, "domain assessments must align exactly with unit_ids")
    for assessment in assessments:
        methods = assessment.get("methods")
        require(
            isinstance(methods, list) and methods, "domain methods must be non-empty"
        )
        method_ids = [method["method_id"] for method in methods]
        require(
            method_ids == sorted(method_ids),
            "domain methods must be sorted by method_id",
        )
        require(
            len(set(method_ids)) == len(method_ids), "domain method ids must be unique"
        )
        for method in methods:
            score = method["score"]
            threshold = method["threshold"]
            if method["supported"] is None:
                require(
                    score is None and threshold is None,
                    "unknown domain method must not carry a partial support decision",
                )
            else:
                require(
                    all(
                        conformal_robustness_is_binary64(value)
                        for value in (score, threshold)
                    ),
                    "decided domain method needs finite binary64 score and threshold",
                )
        supported = [method["supported"] for method in methods]
        expected_status = (
            "out_of_support"
            if any(value is False for value in supported)
            else "in_support"
            if all(value is True for value in supported)
            else "unknown"
        )
        require(
            assessment.get("status") == expected_status,
            "domain assessment status contradicts method support",
        )
        conformal_robustness_sorted_strings(
            assessment.get("reasons"), "domain reasons", non_empty=False
        )
    validate_conformal_robustness_fingerprint(
        document, "block_fingerprint", "domain block"
    )
    return document


def validate_w06_decision_block(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "decision block must be an object")
    reject_conformal_robustness_runtime_handles(document, "decision block")
    units = conformal_robustness_sorted_strings(
        document.get("unit_ids"), "unit_ids", non_empty=True
    )
    decisions = document.get("decisions")
    require(isinstance(decisions, list), "decisions must be an array")
    ids = [record["unit_id"] for record in decisions]
    require(ids == units, "decisions must align exactly with unit_ids")
    require(
        document.get("conformal_block_fingerprint") is not None
        or document.get("domain_assessment_fingerprint") is not None,
        "decision block needs conformal or domain evidence",
    )
    thresholds = document.get("thresholds")
    require(isinstance(thresholds, list) and thresholds, "thresholds must be non-empty")
    threshold_names = [threshold["name"] for threshold in thresholds]
    require(threshold_names == sorted(threshold_names), "thresholds must be sorted")
    require(
        len(set(threshold_names)) == len(threshold_names), "thresholds must be unique"
    )
    for threshold in thresholds:
        operator = threshold.get("operator")
        threshold_value = threshold.get("value")
        if operator in {"lt", "lte", "gt", "gte"}:
            require(
                conformal_robustness_is_binary64(threshold_value),
                f"threshold `{threshold['name']}` needs a finite numeric binary64 value",
            )
        elif operator in {"in", "not_in"}:
            require(
                isinstance(threshold_value, list),
                f"threshold `{threshold['name']}` needs an array value",
            )
        if isinstance(threshold_value, list):
            require(
                all(
                    not conformal_robustness_is_number(member)
                    or conformal_robustness_is_binary64(member)
                    for member in threshold_value
                ),
                f"threshold `{threshold['name']}` numeric members must be binary64",
            )
        elif conformal_robustness_is_number(threshold_value):
            require(
                conformal_robustness_is_binary64(threshold_value),
                f"threshold `{threshold['name']}` numeric value must be binary64",
            )
    for decision in decisions:
        conformal_robustness_sorted_strings(
            decision.get("reasons"), "decision reasons", non_empty=True
        )
    validate_conformal_robustness_fingerprint(
        document, "block_fingerprint", "decision block"
    )
    return document


def validate_w06_scenario(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "scenario must be an object")
    reject_conformal_robustness_runtime_handles(document, "scenario")
    require(
        document.get("cohort_role") in {"external_test", "production"},
        "scenario cohort role must be evaluation-only",
    )
    for field, non_empty in (
        ("source_ids", False),
        ("node_ids", False),
        ("slice_by", False),
        ("metrics", True),
    ):
        conformal_robustness_sorted_strings(
            document.get(field), field, non_empty=non_empty
        )
    severities = document.get("severities")
    require(isinstance(severities, list) and severities, "severities must be non-empty")
    require(severities[0] == 0.0, "severities must begin with identity severity 0.0")
    require(
        document.get("zero_severity_semantics") == "identity",
        "zero severity must have identity semantics",
    )
    require(
        all(
            isinstance(value, float) and math.isfinite(value) and value >= 0
            for value in severities
        ),
        "severities must be finite, non-negative binary64 values",
    )
    require(
        all(left < right for left, right in zip(severities, severities[1:])),
        "severities must be strictly increasing",
    )
    rng = document.get("rng")
    require(isinstance(rng, dict), "scenario rng must be an object")
    require(rng.get("algorithm") == "philox4x32-10", "scenario RNG algorithm drifted")
    require(rng.get("algorithm_version") == 1, "scenario RNG version drifted")
    require(
        rng.get("counter_profile") == "dagml-robustness-counter.v1",
        "scenario RNG counter profile drifted",
    )
    require(
        rng.get("counter_derivation") == "sha256-tcv1-first128",
        "scenario RNG counter derivation drifted",
    )
    require(
        rng.get("counter_fields")
        == [
            "scenario_fingerprint",
            "severity_binary64",
            "unit_id",
            "target_kind",
            "target_id",
            "draw_index",
        ],
        "scenario RNG counter fields drifted",
    )
    require(
        rng.get("key_derivation") == "uint64-seed-as-two-little-endian-u32",
        "scenario RNG key derivation drifted",
    )
    expected = {
        "clean_frozen": (False, False),
        "matched_recalibration": (False, True),
        "structural_refit": (True, True),
    }
    mode = document.get("mode")
    require(mode in expected, "scenario mode is invalid")
    require(
        (document.get("requires_refit"), document.get("requires_recalibration"))
        == expected[mode],
        "scenario mode/refit/recalibration policy is inconsistent",
    )
    perturbation = document.get("perturbation")
    require(isinstance(perturbation, dict), "scenario perturbation must be an object")
    perturbation_kind = perturbation.get("kind")
    require(
        perturbation_kind
        in {
            "identity",
            "gaussian_noise",
            "ordered_axis_shift",
            "source_dropout",
            "node_replacement",
            "custom_host",
        },
        "scenario perturbation kind is invalid",
    )
    require(
        (perturbation_kind == "node_replacement") == (mode == "structural_refit"),
        "node_replacement is valid if and only if mode is structural_refit",
    )
    if perturbation_kind == "identity":
        require(
            severities == [0.0],
            "identity perturbation only permits the [0.0] severity grid",
        )
    if mode == "structural_refit":
        require(
            perturbation_kind == "node_replacement",
            "structural_refit needs node_replacement",
        )
        require(bool(document["node_ids"]), "structural_refit needs a target node")
        require(
            rng.get("target_kind") == "node", "structural RNG target_kind must be node"
        )
    elif perturbation_kind in {
        "gaussian_noise",
        "ordered_axis_shift",
        "source_dropout",
    }:
        require(bool(document["source_ids"]), "source perturbation needs a source")
        require(
            rng.get("target_kind") == "source", "source RNG target_kind must be source"
        )
    else:
        require(rng.get("target_kind") == "global", "global RNG target_kind drifted")
    validate_conformal_robustness_fingerprint(
        document, "scenario_fingerprint", "scenario"
    )
    return document


def validate_w06_point_metrics(
    value: Any,
    scenario: dict[str, Any],
    *,
    severity_zero: bool,
    baseline: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    require(isinstance(value, list) and value, "point_metrics must be non-empty")
    names = [record["metric"] for record in value]
    require(names == sorted(names), "point metrics must be sorted")
    require(len(set(names)) == len(names), "point metrics contain duplicates")
    require(set(names) <= set(scenario["metrics"]), "point metric was not requested")
    if baseline is not None:
        require(set(names) == set(baseline), "point metrics differ from exact baseline")
    records = {record["metric"]: record for record in value}
    for record in value:
        metric = record["metric"]
        if record["status"] == "unavailable":
            require(
                all(
                    record[field] is None
                    for field in ("value", "baseline_value", "degradation")
                ),
                "unavailable point metric values must be null",
            )
            require(not severity_zero, "severity-zero point metric is unavailable")
            if baseline is not None:
                require(
                    baseline[metric]["status"] == "unavailable",
                    "unavailable point metric differs from baseline status",
                )
            continue
        require(record["status"] == "finite", "point metric status is invalid")
        require(
            all(
                isinstance(record[field], float) and math.isfinite(record[field])
                for field in ("value", "baseline_value", "degradation")
            ),
            "finite point metric values must be represented as binary64",
        )
        if severity_zero:
            require(
                record["value"] == record["baseline_value"]
                and record["degradation"] == 0.0,
                "severity zero point metric is not identity",
            )
        else:
            require(baseline is not None, "nonzero point metric has no exact baseline")
            baseline_record = baseline[metric]
            require(
                baseline_record["status"] == "finite"
                and baseline_record["direction"] == record["direction"],
                "point metric baseline status or direction drifted",
            )
            require(
                record["baseline_value"] == baseline_record["value"],
                "point metric baseline_value differs from severity-zero value",
            )
        expected = (
            record["value"] - record["baseline_value"]
            if record["direction"] == "minimize"
            else record["baseline_value"] - record["value"]
        )
        require(
            math.isclose(record["degradation"], expected, rel_tol=0.0, abs_tol=1e-12),
            "point metric degradation is inconsistent with direction and baseline",
        )
    return records


def w06_result_coordinate(result: dict[str, Any]) -> tuple[Any, ...]:
    return (
        result["scenario_id"],
        result["severity"],
        result["split_id"],
        result["environment_id"],
        result["fold_id"] or "",
        result["repeat_id"] or "",
        result["seed"],
        result["slice"]["kind"],
        result["slice"]["value"] or "",
        result["unit_level"],
    )


def w06_result_baseline_coordinate(result: dict[str, Any]) -> tuple[Any, ...]:
    coordinate = list(w06_result_coordinate(result))
    coordinate[1] = 0.0
    return tuple(coordinate)


def w06_influence_identity(influence: dict[str, Any]) -> set[str]:
    identity: set[str] = set()
    for entry in influence["entries"]:
        identity.update(entry["physical_sample_ids"])
        identity.update(entry["origin_sample_ids"])
    return identity


def validate_w06_block_calibration_closure(
    block: dict[str, Any], artifact: dict[str, Any]
) -> None:
    """Close split-absolute-residual interval widths over calibrated quantiles."""

    spec = artifact["calibration_spec"]
    quantiles = {record["coverage"]: record for record in artifact["quantiles"]}
    target_count = len(block["target_names"])
    require(
        block["method"] == spec["method"]
        and block["numeric_version"] == spec["numeric_version"],
        "prediction block method or numeric version differs from calibrator",
    )
    for interval in block["intervals"]:
        coverage = interval["coverage"]
        require(
            coverage in quantiles,
            "prediction block coverage is not calibrated by its artifact",
        )
        values = quantiles[coverage]["values"]
        expected_width = (
            target_count if spec["multi_target_policy"] == "marginal" else 1
        )
        require(
            len(values) == expected_width,
            "calibration quantile width differs from prediction target policy",
        )
        for row_index, (lower_row, upper_row) in enumerate(
            zip(interval["lower"], interval["upper"])
        ):
            for target_index, (lower, upper) in enumerate(zip(lower_row, upper_row)):
                quantile = values[
                    target_index if spec["multi_target_policy"] == "marginal" else 0
                ]
                if quantile["status"] == "unbounded":
                    require(
                        lower is None and upper is None,
                        "unbounded calibration quantile produced finite endpoints",
                    )
                    continue
                require(
                    isinstance(lower, float) and isinstance(upper, float),
                    "finite calibration quantile requires binary64 endpoints",
                )
                radius = quantile["value"]
                require(
                    Decimal(repr(upper)) - Decimal(repr(lower))
                    == Decimal(2) * Decimal(repr(radius)),
                    f"prediction interval radius drifted at row {row_index}, target {target_index}",
                )


def w06_median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )


def validate_w06_metric_width_closure(
    metric_set: dict[str, Any], block: dict[str, Any]
) -> None:
    """Reconstruct mean/median widths from the referenced prediction bounds."""

    intervals = {interval["coverage"]: interval for interval in block["intervals"]}
    target_indices = {
        target_name: index for index, target_name in enumerate(block["target_names"])
    }
    for record in metric_set["records"]:
        coverage = record["coverage"]
        require(
            coverage in intervals,
            "metric record coverage does not resolve to its prediction block",
        )
        interval = intervals[coverage]
        if metric_set["multi_target_policy"] == "marginal":
            require(
                record["target_name"] in target_indices,
                "marginal metric target does not resolve to prediction block",
            )
            selected_targets = [target_indices[record["target_name"]]]
        else:
            selected_targets = list(range(len(block["target_names"])))
        widths: list[float | None] = []
        for lower_row, upper_row in zip(interval["lower"], interval["upper"]):
            for target_index in selected_targets:
                lower = lower_row[target_index]
                upper = upper_row[target_index]
                widths.append(
                    None
                    if lower is None or upper is None
                    else float(upper) - float(lower)
                )
        if any(width is None for width in widths):
            require(
                record["measurement_status"] == "unbounded"
                and record["mean_width"] is None
                and record["median_width"] is None,
                "unbounded prediction bounds have finite width metrics",
            )
            continue
        finite_widths = [float(width) for width in widths if width is not None]
        require(
            record["measurement_status"] == "finite",
            "finite prediction bounds have a non-finite metric status",
        )
        require(
            math.isclose(
                record["mean_width"],
                sum(finite_widths) / len(finite_widths),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            and math.isclose(
                record["median_width"],
                w06_median(finite_widths),
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "metric mean/median width does not reconstruct from prediction bounds",
        )


def validate_w06_report(document: Any) -> dict[str, Any]:
    require(isinstance(document, dict), "report must be an object")
    reject_conformal_robustness_runtime_handles(document, "report")
    cohort_value = document.get("cohort_manifest")
    require(
        isinstance(cohort_value, dict)
        and cohort_value.get("role") in {"external_test", "production"},
        "robustness report cohort must be external_test or production",
    )
    cohort = validate_w06_cohort_manifest(cohort_value)
    cohort_identity = set(cohort["physical_sample_ids"]) | set(
        cohort["origin_sample_ids"]
    )
    relations = {
        relation["physical_sample_id"]: relation
        for relation in cohort["unit_relations"]
    }

    scenarios = [
        validate_w06_scenario(scenario) for scenario in document.get("scenarios", [])
    ]
    scenario_ids = [scenario["scenario_id"] for scenario in scenarios]
    require(
        scenario_ids == sorted(scenario_ids), "report scenarios must be sorted by id"
    )
    require(
        len(set(scenario_ids)) == len(scenario_ids),
        "report scenarios contain duplicates",
    )
    scenario_map = {scenario["scenario_id"]: scenario for scenario in scenarios}
    require(
        all(scenario["cohort_role"] == cohort["role"] for scenario in scenarios),
        "report scenario cohort role differs from report cohort",
    )
    require(
        all(
            set(scenario["source_ids"]) <= set(cohort["source_ids"])
            for scenario in scenarios
        ),
        "report scenario references a source outside the cohort",
    )

    artifacts = document.get("calibration_artifacts")
    require(
        isinstance(artifacts, list), "report calibration_artifacts must be an array"
    )
    validated_artifacts = [
        validate_conformal_calibration_artifact(
            artifact, f"report.calibration_artifacts[{index}]"
        )
        for index, artifact in enumerate(artifacts)
    ]
    artifact_ids = [artifact["artifact_id"] for artifact in validated_artifacts]
    require(
        artifact_ids == sorted(artifact_ids), "calibration artifacts must be sorted"
    )
    require(
        len(set(artifact_ids)) == len(artifact_ids),
        "calibration artifact ids duplicate",
    )
    artifact_checksums = [artifact["checksum"] for artifact in validated_artifacts]
    require(
        len(set(artifact_checksums)) == len(artifact_checksums),
        "calibration artifact checksums duplicate",
    )
    artifact_map = {artifact["checksum"]: artifact for artifact in validated_artifacts}
    for artifact in validated_artifacts:
        calibration_cohort = validate_w06_cohort_manifest(
            artifact["calibration_cohort"]
        )
        require(
            calibration_cohort["role"] == "calibration",
            "report calibration artifact cohort role is not calibration",
        )
        calibration_identity = set(calibration_cohort["physical_sample_ids"]) | set(
            calibration_cohort["origin_sample_ids"]
        )
        require(
            not (calibration_identity & cohort_identity),
            "calibration cohort overlaps external_test identity closure",
        )
        influence = validate_training_influence_manifest(
            artifact["training_influence"],
            f"report calibration artifact `{artifact['artifact_id']}` influence",
        )
        require(
            not (w06_influence_identity(influence) & cohort_identity),
            "predictor training influence overlaps external_test identity closure",
        )
    base_checksum = document.get("calibration_artifact_checksum")
    require(
        base_checksum is None or base_checksum in artifact_map,
        "report baseline calibration checksum does not resolve",
    )
    if base_checksum is not None:
        require(
            artifact_map[base_checksum]["predictor_binding_fingerprint"]
            == document.get("predictor_binding_fingerprint"),
            "report baseline calibrator is bound to another predictor",
        )
    structural_scenarios = [
        scenario for scenario in scenarios if scenario["mode"] == "structural_refit"
    ]
    if structural_scenarios:
        require(
            base_checksum is not None,
            "structural scenario cannot resolve the baseline predictor closure",
        )
        predictor = artifact_map[base_checksum]["predictor_binding"]
        predictor_nodes = set(predictor["predictor_node_ids"])
        for scenario in structural_scenarios:
            require(
                set(scenario["node_ids"]) <= predictor_nodes,
                "structural scenario targets a node outside the predictor closure",
            )

    prediction_blocks = [
        validate_w06_prediction_block(block)
        for block in document.get("conformal_prediction_blocks", [])
    ]
    block_ids = [block["block_id"] for block in prediction_blocks]
    require(
        block_ids == sorted(block_ids), "conformal prediction blocks must be sorted"
    )
    require(
        len(set(block_ids)) == len(block_ids),
        "conformal prediction block ids duplicate",
    )
    block_fingerprints = [block["block_fingerprint"] for block in prediction_blocks]
    require(
        len(set(block_fingerprints)) == len(block_fingerprints),
        "conformal prediction block fingerprints duplicate",
    )
    block_map = {block["block_fingerprint"]: block for block in prediction_blocks}
    for block in prediction_blocks:
        require(
            block["cohort_manifest_fingerprint"] == cohort["manifest_fingerprint"],
            "prediction block is bound to another cohort",
        )
        require(
            set(block["unit_ids"]) <= set(cohort["physical_sample_ids"]),
            "prediction block units are outside cohort",
        )
        require(
            block["target_names"] == cohort["target_names"],
            "prediction block targets differ from cohort",
        )
        checksum = block["calibration_artifact_checksum"]
        require(
            checksum in artifact_map, "prediction block calibrator does not resolve"
        )
        artifact = artifact_map[checksum]
        require(
            block["calibration_artifact_id"] == artifact["artifact_id"],
            "prediction block calibration id drifted",
        )
        require(
            block["predictor_binding_fingerprint"]
            == artifact["predictor_binding_fingerprint"],
            "prediction block predictor differs from calibrator",
        )
        require(
            block["point_output_binding"]
            == artifact["predictor_binding"]["output_binding"],
            "prediction block OutputBinding differs from calibrator",
        )
        require(
            block["multi_target_policy"]
            == artifact["calibration_spec"]["multi_target_policy"],
            "prediction block target policy differs from calibrator",
        )
        validate_w06_block_calibration_closure(block, artifact)

    metric_sets = [
        validate_w06_metric_set(metric_set)
        for metric_set in document.get("conformal_metric_sets", [])
    ]
    metric_ids = [metric_set["metric_set_id"] for metric_set in metric_sets]
    require(metric_ids == sorted(metric_ids), "report metric sets must be sorted")
    require(len(set(metric_ids)) == len(metric_ids), "report metric sets duplicate")
    require(
        all(
            metric_set["cohort_manifest_fingerprint"] == cohort["manifest_fingerprint"]
            for metric_set in metric_sets
        ),
        "report metric set is bound to another cohort",
    )
    require(
        all(
            metric_set["conformal_prediction_block_fingerprint"] in block_map
            for metric_set in metric_sets
        ),
        "report metric set references an unknown conformal prediction block",
    )
    metric_map = {metric_set["metric_set_id"]: metric_set for metric_set in metric_sets}

    results = document.get("results")
    require(isinstance(results, list) and results, "report results must be non-empty")
    result_coordinates = [w06_result_coordinate(result) for result in results]
    require(
        result_coordinates == sorted(result_coordinates),
        "report results must be sorted",
    )
    require(
        len(set(result_coordinates)) == len(result_coordinates),
        "report results duplicate",
    )
    results_by_coordinate = {
        w06_result_coordinate(result): result for result in results
    }
    used_calibrators: set[str] = set()
    used_prediction_blocks: set[str] = set()
    used_metric_sets: set[str] = set()
    for result in results:
        scenario_id = result["scenario_id"]
        require(scenario_id in scenario_map, "result references unknown scenario")
        scenario = scenario_map[scenario_id]
        require(
            isinstance(result["severity"], float),
            "result severity must be represented as binary64",
        )
        require(
            result["severity"] in scenario["severities"],
            "result severity is not declared",
        )
        require(
            result["environment_id"] == scenario["environment_id"],
            "result environment differs from scenario",
        )
        require(
            result["split_id"] == scenario["split_id"],
            "result split differs from scenario",
        )
        require(
            result["seed"] == scenario["rng"]["seed"],
            "result seed differs from scenario",
        )
        unit_ids = conformal_robustness_sorted_strings(
            result.get("unit_ids"), "result unit_ids", non_empty=True
        )
        require(
            result["unit_count"] == len(unit_ids),
            "result unit_count differs from unit_ids",
        )
        require(
            set(unit_ids) <= set(cohort["physical_sample_ids"]),
            "result units outside cohort",
        )
        slice_kind = result["slice"]["kind"]
        slice_value = result["slice"]["value"]
        if slice_kind != "all":
            require(
                slice_kind in scenario["slice_by"],
                "result uses an undeclared slice dimension",
            )
        if slice_kind == "all":
            expected_units = cohort["physical_sample_ids"]
        elif slice_kind == "group":
            require(
                slice_value in cohort["group_ids"],
                "result references unknown group slice",
            )
            expected_units = sorted(
                sample_id
                for sample_id, relation in relations.items()
                if slice_value in relation["group_ids"]
            )
        elif slice_kind == "source":
            require(
                slice_value in cohort["source_ids"],
                "result references unknown source slice",
            )
            expected_units = sorted(
                sample_id
                for sample_id, relation in relations.items()
                if slice_value in relation["source_ids"]
            )
        elif slice_kind == "environment":
            require(
                slice_value == scenario["environment_id"],
                "result environment slice drifted",
            )
            expected_units = cohort["physical_sample_ids"]
        else:
            require(slice_kind == "target", "result slice kind is invalid")
            require(
                slice_value in cohort["target_names"],
                "result references unknown target slice",
            )
            expected_units = cohort["physical_sample_ids"]
        require(
            unit_ids == expected_units,
            "result unit_ids differ from cohort slice relation",
        )

        for field in (
            "before_predictor_fingerprint",
            "after_predictor_fingerprint",
            "before_input_fingerprint",
            "after_input_fingerprint",
            "before_relation_fingerprint",
            "after_relation_fingerprint",
            "before_point_prediction_fingerprint",
            "after_point_prediction_fingerprint",
        ):
            require_sha256(result.get(field), f"result.{field}")
        before_predictor = result["before_predictor_fingerprint"]
        after_predictor = result["after_predictor_fingerprint"]
        before_calibration = result["before_calibration_checksum"]
        after_calibration = result["after_calibration_checksum"]
        require(
            before_predictor == document["predictor_binding_fingerprint"],
            "result baseline predictor differs from report binding",
        )
        require(
            before_calibration == base_checksum,
            "result baseline calibrator differs from report",
        )
        require(
            result["before_relation_fingerprint"] == cohort["relation_fingerprint"],
            "result baseline relation differs from cohort",
        )
        for checksum in (before_calibration, after_calibration):
            if checksum is not None:
                require(
                    checksum in artifact_map,
                    "result calibration checksum does not resolve",
                )
                used_calibrators.add(checksum)
        block_fingerprint = result["conformal_prediction_block_fingerprint"]
        if block_fingerprint is not None:
            require(
                block_fingerprint in block_map,
                "result references unknown conformal prediction block",
            )
            used_prediction_blocks.add(block_fingerprint)
            block = block_map[block_fingerprint]
            require(
                block["unit_ids"] == unit_ids,
                "prediction block unit_ids differ from result",
            )
            require(
                block["point_prediction_fingerprint"]
                == result["after_point_prediction_fingerprint"],
                "prediction block point prediction differs from result",
            )
            require(
                block["predictor_binding_fingerprint"] == after_predictor,
                "prediction block is bound to another predictor",
            )
            require(
                block["calibration_artifact_checksum"] == after_calibration,
                "prediction block is bound to another calibrator",
            )
            require(
                block["guarantee_status"] == result["coverage_guarantee_status"],
                "prediction block guarantee differs from result",
            )
        else:
            require(
                result["coverage_guarantee_status"] == "unavailable",
                "result without conformal prediction block overclaims coverage",
            )

        if result["severity"] != 0:
            baseline_state = results_by_coordinate.get(
                w06_result_baseline_coordinate(result)
            )
            require(
                baseline_state is not None,
                "result has no exact severity-zero slice baseline",
            )
            require(
                baseline_state["unit_ids"] == unit_ids,
                "result baseline unit_ids differ",
            )
            for field in (
                "before_predictor_fingerprint",
                "before_input_fingerprint",
                "before_relation_fingerprint",
                "before_point_prediction_fingerprint",
                "before_calibration_checksum",
            ):
                after_field = field.replace("before_", "after_")
                require(
                    result[field] == baseline_state[after_field],
                    "result before-state differs from exact baseline",
                )
            require(
                result["after_input_fingerprint"] != result["before_input_fingerprint"]
                or after_predictor != before_predictor,
                "positive severity has no observable perturbation or refit",
            )

        if result["severity"] == 0:
            for before_field, after_field in (
                ("before_predictor_fingerprint", "after_predictor_fingerprint"),
                ("before_input_fingerprint", "after_input_fingerprint"),
                ("before_relation_fingerprint", "after_relation_fingerprint"),
                (
                    "before_point_prediction_fingerprint",
                    "after_point_prediction_fingerprint",
                ),
                ("before_calibration_checksum", "after_calibration_checksum"),
            ):
                require(
                    result[before_field] == result[after_field],
                    "severity zero is not identity",
                )
            require(
                result["predictor_status"] == "reused",
                "severity-zero predictor status drifted",
            )
            expected_calibration_status = (
                "reused" if base_checksum is not None else "absent"
            )
            require(
                result["calibration_status"] == expected_calibration_status,
                "severity-zero calibration status drifted",
            )
        elif scenario["mode"] == "clean_frozen":
            require(
                after_predictor == before_predictor, "clean_frozen changed predictor"
            )
            require(
                after_calibration == before_calibration,
                "clean_frozen changed calibration",
            )
            require(
                result["predictor_status"] == "reused",
                "clean_frozen predictor status drifted",
            )
            expected_calibration_status = (
                "reused" if base_checksum is not None else "absent"
            )
            require(
                result["calibration_status"] == expected_calibration_status,
                "clean_frozen calibration status drifted",
            )
            require(
                result["coverage_guarantee_status"]
                in {"diagnostic_only", "unavailable"},
                "clean_frozen shift overclaims coverage",
            )
        elif scenario["mode"] == "matched_recalibration":
            require(
                after_predictor == before_predictor,
                "matched_recalibration changed predictor",
            )
            require(
                result["predictor_status"] == "reused",
                "matched predictor status drifted",
            )
            require(
                result["calibration_status"] == "recalibrated"
                and after_calibration is not None
                and after_calibration != before_calibration,
                "matched_recalibration did not create a new calibrator",
            )
            require(
                artifact_map[after_calibration]["predictor_binding_fingerprint"]
                == after_predictor,
                "matched calibrator is bound to another predictor",
            )
        else:
            require(
                after_predictor != before_predictor,
                "structural_refit reused stale predictor",
            )
            require(
                result["predictor_status"] == "refit",
                "structural predictor status drifted",
            )
            if result["calibration_status"] == "recalibrated":
                require(
                    after_calibration is not None
                    and after_calibration != before_calibration
                    and artifact_map[after_calibration]["predictor_binding_fingerprint"]
                    == after_predictor,
                    "structural refit has no compatible new calibrator",
                )
                base_artifact = artifact_map[base_checksum]
                refit_artifact = artifact_map[after_calibration]
                base_binding = base_artifact["predictor_binding"]
                refit_binding = refit_artifact["predictor_binding"]
                for field in (
                    "campaign_fingerprint",
                    "controller_fingerprint",
                    "data_bindings",
                    "predictor_node_ids",
                    "target_processing_fingerprint",
                    "training_influence_fingerprint",
                ):
                    require(
                        refit_binding[field] == base_binding[field],
                        f"structural node replacement changed invariant predictor field {field}",
                    )
                require(
                    refit_artifact["training_influence"]
                    == base_artifact["training_influence"],
                    "structural node replacement changed training influence closure",
                )
                for field in (
                    "plan_id",
                    "graph_fingerprint",
                    "selected_variant_id",
                    "selected_variant_fingerprint",
                    "training_outcome_fingerprint",
                ):
                    require(
                        refit_binding[field] != base_binding[field],
                        f"structural node replacement did not change predictor field {field}",
                    )
            else:
                require(
                    result["calibration_status"] == "invalidated"
                    and after_calibration is None,
                    "structural refit calibration status is inconsistent",
                )
                require(
                    result["coverage_guarantee_status"] == "unavailable",
                    "invalidated structural calibration overclaims coverage",
                )
        if result["severity"] != 0 and result["calibration_status"] == "recalibrated":
            require(
                after_calibration is not None,
                "recalibrated result has no calibration artifact",
            )
            recalibration_artifact = artifact_map[after_calibration]
            diagnostics = recalibration_artifact["diagnostics"]
            require(
                diagnostics.get("scenario_id") == scenario_id
                and diagnostics.get("severity") == result["severity"],
                "recalibration diagnostics do not identify the exact scenario and severity",
            )
            require(
                diagnostics.get("calibration_input_fingerprint")
                == recalibration_artifact["calibration_cohort"]["content_fingerprint"],
                "recalibration diagnostics omit the exact calibration input fingerprint",
            )
        if after_calibration is not None:
            require(
                artifact_map[after_calibration]["predictor_binding_fingerprint"]
                == after_predictor,
                "result calibrator is bound to another predictor",
            )
        if result["coverage_guarantee_status"] in {
            "marginal_coverage",
            "joint_coverage",
        }:
            require(
                result["calibration_status"] in {"reused", "recalibrated"},
                "formal coverage guarantee has no valid calibrator",
            )
            require(
                result["slice"]["kind"] == "all",
                "sliced result overclaims formal coverage",
            )

    require(
        used_calibrators == set(artifact_checksums),
        "report calibration_artifacts are incomplete or contain unused artifacts",
    )
    require(
        used_prediction_blocks == set(block_fingerprints),
        "report conformal prediction blocks are incomplete or unused",
    )
    for scenario in scenarios:
        for severity in scenario["severities"]:
            require(
                any(
                    result["scenario_id"] == scenario["scenario_id"]
                    and result["severity"] == severity
                    and result["slice"] == {"kind": "all", "value": None}
                    for result in results
                ),
                f"scenario {scenario['scenario_id']} severity {severity} has no all slice",
            )
            expected_slices: list[dict[str, Any]] = []
            for dimension in scenario["slice_by"]:
                if dimension == "group":
                    expected_slices.extend(
                        {"kind": "group", "value": value}
                        for value in cohort["group_ids"]
                    )
                elif dimension == "source":
                    expected_slices.extend(
                        {"kind": "source", "value": value}
                        for value in cohort["source_ids"]
                    )
                elif dimension == "environment":
                    expected_slices.append(
                        {"kind": "environment", "value": scenario["environment_id"]}
                    )
                else:
                    require(
                        dimension == "target",
                        "scenario slice_by dimension is invalid",
                    )
                    expected_slices.extend(
                        {"kind": "target", "value": value}
                        for value in cohort["target_names"]
                    )
            for expected_slice in expected_slices:
                require(
                    any(
                        result["scenario_id"] == scenario["scenario_id"]
                        and result["severity"] == severity
                        and result["slice"] == expected_slice
                        for result in results
                    ),
                    f"scenario {scenario['scenario_id']} severity {severity} "
                    f"omits declared slice {expected_slice}",
                )

    for result in results:
        baseline = None
        if result["severity"] != 0:
            baseline_result = results_by_coordinate.get(
                w06_result_baseline_coordinate(result)
            )
            require(
                baseline_result is not None,
                "result has no exact severity-zero slice baseline",
            )
            require(
                baseline_result["unit_ids"] == result["unit_ids"],
                "result baseline unit_ids differ",
            )
            baseline = {
                record["metric"]: record for record in baseline_result["point_metrics"]
            }
        point_metrics = validate_w06_point_metrics(
            result["point_metrics"],
            scenario_map[result["scenario_id"]],
            severity_zero=result["severity"] == 0,
            baseline=baseline,
        )
        metric_id = result["conformal_metric_set_id"]
        metric_set = None
        result_metric_records: list[dict[str, Any]] = []
        if metric_id is None:
            require(
                result["conformal_prediction_block_fingerprint"] is None,
                "result without metric set still references a conformal prediction block",
            )
        else:
            require(metric_id in metric_map, "result references unknown metric set")
            used_metric_sets.add(metric_id)
            metric_set = metric_map[metric_id]
            result_metric_records = [
                record
                for record in metric_set["records"]
                if record["scenario_id"] == result["scenario_id"]
                and record["severity"] == result["severity"]
                and record["slice"] == result["slice"]
                and record["fold_id"] == result["fold_id"]
                and record["repeat_id"] == result["repeat_id"]
                and record["seed"] == result["seed"]
            ]
            require(result_metric_records, "result metric set has no matching record")
        produced_metrics = set(point_metrics)
        if any(
            record["empirical_coverage"] is not None for record in result_metric_records
        ):
            produced_metrics.add("conformal_coverage")
        if any(record["mean_width"] is not None for record in result_metric_records):
            produced_metrics.add("mean_width")
        unavailable_metrics = {
            error["code"].removeprefix("metric_unavailable.")
            for error in result["errors"]
            if error["phase"] == "score"
            and error["code"].startswith("metric_unavailable.")
        }
        require(
            produced_metrics.isdisjoint(unavailable_metrics),
            "result both produces and marks the same requested metric unavailable",
        )
        require(
            set(scenario_map[result["scenario_id"]]["metrics"])
            <= produced_metrics | unavailable_metrics,
            "result silently omits a requested metric",
        )
        for interval in result["confidence_intervals"]:
            require(
                all(
                    isinstance(interval[field], float)
                    and math.isfinite(interval[field])
                    for field in ("level", "lower", "upper")
                ),
                "confidence interval level and endpoints must be finite binary64 values",
            )
            require(
                interval["lower"] <= interval["upper"],
                "confidence interval is inverted",
            )
            if interval["metric_family"] == "point":
                require(
                    interval["metric"] in point_metrics,
                    "point CI references unknown metric",
                )
                require(
                    interval["coverage"] is None and interval["target_name"] is None,
                    "point CI must not carry conformal coordinates",
                )
            else:
                require(
                    metric_set is not None,
                    "conformal CI has no metric set",
                )
                require(
                    interval["metric"]
                    in {
                        "empirical_coverage",
                        "coverage_gap",
                        "mean_width",
                        "median_width",
                        "interval_score",
                    },
                    "conformal CI metric is not a conformal measurement",
                )
                require(
                    isinstance(interval["coverage"], float),
                    "conformal CI coverage must be represented as binary64",
                )
                matching_records = [
                    record
                    for record in metric_set["records"]
                    if record["scenario_id"] == result["scenario_id"]
                    and record["severity"] == result["severity"]
                    and record["slice"] == result["slice"]
                    and record["fold_id"] == result["fold_id"]
                    and record["repeat_id"] == result["repeat_id"]
                    and record["seed"] == result["seed"]
                    and record["coverage"] == interval["coverage"]
                    and record["target_name"] == interval["target_name"]
                ]
                require(
                    len(matching_records) == 1,
                    "conformal CI has no unique metric record coordinate",
                )
                require(
                    matching_records[0][interval["metric"]] is not None,
                    "conformal CI targets an unavailable measurement",
                )

    require(
        used_metric_sets == set(metric_ids),
        "report metric sets are incomplete or unused",
    )

    matched_metric_records: set[tuple[str, int]] = set()
    for metric_set in metric_sets:
        metric_id = metric_set["metric_set_id"]
        metric_block = block_map[metric_set["conformal_prediction_block_fingerprint"]]
        require(
            metric_set["point_prediction_fingerprint"]
            == metric_block["point_prediction_fingerprint"],
            "metric set point prediction differs from prediction block",
        )
        require(
            metric_set["predictor_binding_fingerprint"]
            == metric_block["predictor_binding_fingerprint"],
            "metric set predictor differs from prediction block",
        )
        require(
            metric_set["calibration_artifact_checksum"]
            == metric_block["calibration_artifact_checksum"],
            "metric set calibrator differs from prediction block",
        )
        require(
            metric_set["calibration_artifact_id"]
            == metric_block["calibration_artifact_id"],
            "metric set calibration id differs from prediction block",
        )
        require(
            metric_set["multi_target_policy"] == metric_block["multi_target_policy"],
            "metric set target policy differs from prediction block",
        )
        require(
            metric_set["unit_ids_fingerprint"]
            == dagml_tcv1_sha256(metric_block["unit_ids"]),
            "metric set unit identity differs from prediction block",
        )
        validate_w06_metric_width_closure(metric_set, metric_block)
        for record_index, record in enumerate(metric_set["records"]):
            scenario_id = record["scenario_id"]
            require(
                scenario_id in scenario_map, "metric record references unknown scenario"
            )
            scenario = scenario_map[scenario_id]
            require(
                record["severity"] in scenario["severities"],
                "metric severity is undeclared",
            )
            candidates = [
                result
                for result in results
                if result["conformal_metric_set_id"] == metric_id
                and result["scenario_id"] == scenario_id
                and result["severity"] == record["severity"]
                and result["slice"] == record["slice"]
                and result["fold_id"] == record["fold_id"]
                and result["repeat_id"] == record["repeat_id"]
                and result["seed"] == record["seed"]
            ]
            require(len(candidates) == 1, "metric record has no unique matching result")
            result = candidates[0]
            require(
                record["sample_count"] == result["unit_count"],
                "metric sample_count drifted",
            )
            require(
                record["unit_ids_fingerprint"] == dagml_tcv1_sha256(result["unit_ids"]),
                "metric unit_ids_fingerprint differs from result units",
            )
            require(
                record["guarantee_status"] == result["coverage_guarantee_status"],
                "metric guarantee differs from result",
            )
            if metric_set["multi_target_policy"] == "joint_max":
                require(
                    record["target_name"] is None, "joint metric target must be null"
                )
            else:
                require(
                    record["target_name"] in cohort["target_names"],
                    "marginal metric target is outside cohort targets",
                )
            require(
                metric_set["predictor_binding_fingerprint"]
                == result["after_predictor_fingerprint"],
                "metric set is bound to another predictor",
            )
            require(
                metric_set["calibration_artifact_checksum"]
                == result["after_calibration_checksum"],
                "metric set is bound to another calibrator",
            )
            require(
                metric_set["conformal_prediction_block_fingerprint"]
                == result["conformal_prediction_block_fingerprint"],
                "metric set is bound to another prediction block",
            )
            require(
                metric_set["point_prediction_fingerprint"]
                == result["after_point_prediction_fingerprint"],
                "metric set point prediction differs from result",
            )
            if scenario["mode"] == "clean_frozen" and record["severity"] > 0:
                require(
                    record["guarantee_status"] in {"diagnostic_only", "unavailable"},
                    "clean_frozen metric overclaims coverage",
                )
            matched_metric_records.add((metric_id, record_index))
    for result in results:
        metric_id = result["conformal_metric_set_id"]
        if metric_id is not None:
            require(metric_id in metric_map, "result references unknown metric set")
            require(
                any(
                    matched_id == metric_id
                    and metric_map[metric_id]["records"][index]["scenario_id"]
                    == result["scenario_id"]
                    and metric_map[metric_id]["records"][index]["severity"]
                    == result["severity"]
                    and metric_map[metric_id]["records"][index]["slice"]
                    == result["slice"]
                    and metric_map[metric_id]["records"][index]["fold_id"]
                    == result["fold_id"]
                    and metric_map[metric_id]["records"][index]["repeat_id"]
                    == result["repeat_id"]
                    and metric_map[metric_id]["records"][index]["seed"]
                    == result["seed"]
                    for matched_id, index in matched_metric_records
                ),
                "result metric set has no matching record",
            )

    require(
        matched_metric_records
        == {
            (metric_set["metric_set_id"], index)
            for metric_set in metric_sets
            for index, _record in enumerate(metric_set["records"])
        },
        "metric set contains an orphan record",
    )

    provenance = document.get("provenance")
    require(isinstance(provenance, dict), "report provenance must be an object")
    run_ids = provenance.get("run_ids")
    require(
        isinstance(run_ids, list) and run_ids, "provenance.run_ids must be non-empty"
    )
    require(run_ids == sorted(run_ids), "provenance.run_ids must be sorted")
    require(len(set(run_ids)) == len(run_ids), "provenance.run_ids must be unique")
    provenance_checksums = provenance.get("artifact_checksums")
    require(
        isinstance(provenance_checksums, list),
        "provenance.artifact_checksums must be an array",
    )
    require(
        provenance_checksums == sorted(provenance_checksums),
        "provenance.artifact_checksums must be sorted",
    )
    require(
        len(set(provenance_checksums)) == len(provenance_checksums),
        "provenance.artifact_checksums must be unique",
    )
    require(
        set(artifact_checksums) <= set(provenance_checksums),
        "provenance omits a calibration artifact checksum",
    )
    require(
        provenance.get("relation_fingerprint") == cohort["relation_fingerprint"],
        "report provenance relation differs from cohort",
    )
    validate_conformal_robustness_fingerprint(document, "report_fingerprint", "report")
    return document


def split_absolute_residual_multi_target_oracle(
    residuals: Any,
    coverages: Any,
    *,
    multi_target_policy: Any,
    small_sample_policy: Any,
) -> list[dict[str, Any]]:
    """Compute the W0.6 golden without importing the test-only Python oracle."""

    require(
        multi_target_policy in {"marginal", "joint_max"},
        "invalid multi-target policy",
    )
    require(
        small_sample_policy in {"error", "unbounded"},
        "invalid small-sample policy",
    )
    require(isinstance(residuals, list) and residuals, "residuals must be non-empty")
    rows: list[list[float]] = []
    width: int | None = None
    for row_index, raw_row in enumerate(residuals):
        row = raw_row if isinstance(raw_row, list) else [raw_row]
        require(row, f"residuals[{row_index}] must be non-empty")
        if width is None:
            width = len(row)
        require(len(row) == width, "residual rows must have equal target width")
        normalized_row: list[float] = []
        for column_index, residual in enumerate(row):
            require(
                conformal_robustness_is_number(residual),
                f"residuals[{row_index}][{column_index}] must be numeric",
            )
            if isinstance(residual, int):
                require(
                    0 <= residual <= CONFORMAL_PORTABLE_INT_MAX,
                    f"residuals[{row_index}][{column_index}] integer is not portable",
                )
            number = float(residual)
            require(
                math.isfinite(number) and number >= 0.0,
                f"residuals[{row_index}][{column_index}] must be finite and non-negative",
            )
            normalized_row.append(number)
        rows.append(normalized_row)
    valid_coverages = validate_conformal_coverages(coverages)
    score_columns = (
        [tuple(max(row) for row in rows)]
        if multi_target_policy == "joint_max"
        else list(zip(*rows))
    )
    ordered_columns = [sorted(column) for column in score_columns]
    records: list[dict[str, Any]] = []
    for coverage in valid_coverages:
        rank = conformal_finite_sample_rank(len(rows), coverage)
        if rank > len(rows):
            if small_sample_policy == "error":
                raise ContractError(
                    f"finite-sample rank {rank} exceeds calibration size {len(rows)}"
                )
            values = [{"status": "unbounded"} for _column in ordered_columns]
        else:
            values = [
                {"status": "finite", "value": column[rank - 1]}
                for column in ordered_columns
            ]
        records.append({"coverage": coverage, "rank": rank, "values": values})
    return records


def regression_conformal_metrics_oracle(
    truth: Any,
    interval: Any,
    *,
    multi_target_policy: Any,
) -> list[dict[str, Any]]:
    """Reconstruct regression conformal metrics without the test-only oracle."""

    require(
        multi_target_policy in {"marginal", "joint_max"},
        "metric multi-target policy is invalid",
    )
    require(isinstance(interval, dict), "metric interval must be an object")
    coverage = validate_conformal_coverages([interval.get("coverage")])[0]
    lower = interval.get("lower")
    upper = interval.get("upper")
    require(
        isinstance(truth, list)
        and truth
        and isinstance(lower, list)
        and isinstance(upper, list)
        and len(truth) == len(lower) == len(upper),
        "metric truth and interval row counts differ",
    )
    target_count = len(truth[0]) if isinstance(truth[0], list) else 0
    require(target_count > 0, "metric truth rows must be non-empty")
    covered: list[list[bool]] = []
    widths: list[list[float | None]] = []
    scores: list[list[float | None]] = []
    alpha = 1.0 - coverage
    for row_index, (truth_row, lower_row, upper_row) in enumerate(
        zip(truth, lower, upper)
    ):
        require(
            isinstance(truth_row, list)
            and isinstance(lower_row, list)
            and isinstance(upper_row, list)
            and len(truth_row) == len(lower_row) == len(upper_row) == target_count,
            f"metric row {row_index} width differs",
        )
        covered_row: list[bool] = []
        width_row: list[float | None] = []
        score_row: list[float | None] = []
        for column_index, (raw_truth, lo, hi) in enumerate(
            zip(truth_row, lower_row, upper_row)
        ):
            require(
                conformal_robustness_is_number(raw_truth)
                and math.isfinite(float(raw_truth)),
                f"metric truth {row_index},{column_index} must be finite",
            )
            value = float(raw_truth)
            if lo is None or hi is None:
                require(
                    lo is None and hi is None,
                    "metric unbounded endpoints must be paired",
                )
                covered_row.append(True)
                width_row.append(None)
                score_row.append(None)
                continue
            require(
                conformal_robustness_is_number(lo)
                and conformal_robustness_is_number(hi)
                and math.isfinite(float(lo))
                and math.isfinite(float(hi))
                and lo <= hi,
                f"metric bounds {row_index},{column_index} are invalid",
            )
            cell_width = float(hi) - float(lo)
            cell_score = cell_width
            if value < float(lo):
                cell_score += (2.0 / alpha) * (float(lo) - value)
            elif value > float(hi):
                cell_score += (2.0 / alpha) * (value - float(hi))
            covered_row.append(float(lo) <= value <= float(hi))
            width_row.append(cell_width)
            score_row.append(cell_score)
        covered.append(covered_row)
        widths.append(width_row)
        scores.append(score_row)

    def summarize(
        coverage_values: list[bool],
        width_values: list[float | None],
        score_values: list[float | None],
        target_index: int | None,
    ) -> dict[str, Any]:
        empirical = sum(coverage_values) / len(coverage_values)
        if any(value is None for value in width_values + score_values):
            return {
                "target_index": target_index,
                "measurement_status": "unbounded",
                "empirical_coverage": empirical,
                "coverage_gap": empirical - coverage,
                "mean_width": None,
                "median_width": None,
                "interval_score": None,
            }
        finite_widths = sorted(
            float(value) for value in width_values if value is not None
        )
        finite_scores = [float(value) for value in score_values if value is not None]
        middle = len(finite_widths) // 2
        median_width = (
            finite_widths[middle]
            if len(finite_widths) % 2
            else (finite_widths[middle - 1] + finite_widths[middle]) / 2.0
        )
        return {
            "target_index": target_index,
            "measurement_status": "finite",
            "empirical_coverage": empirical,
            "coverage_gap": empirical - coverage,
            "mean_width": sum(finite_widths) / len(finite_widths),
            "median_width": median_width,
            "interval_score": sum(finite_scores) / len(finite_scores),
        }

    if multi_target_policy == "marginal":
        return [
            summarize(
                [row[target_index] for row in covered],
                [row[target_index] for row in widths],
                [row[target_index] for row in scores],
                target_index,
            )
            for target_index in range(target_count)
        ]
    return [
        summarize(
            [all(row) for row in covered],
            [value for row in widths for value in row],
            [value for row in scores for value in row],
            None,
        )
    ]


def validate_w06_numeric_evidence(
    evidence_records: Any,
    blocks: Any,
    metric_sets: Any,
    label: str,
) -> None:
    """Reconstruct test-only point, truth, interval and metric evidence exactly."""

    require(isinstance(evidence_records, list), f"{label} must be an array")
    require(isinstance(blocks, list), f"{label} blocks must be an array")
    require(isinstance(metric_sets, list), f"{label} metric sets must be an array")
    block_map = {block["block_fingerprint"]: block for block in blocks}
    metric_map = {metric_set["metric_set_id"]: metric_set for metric_set in metric_sets}
    require(
        len(block_map) == len(blocks),
        f"{label} cannot resolve duplicate prediction blocks",
    )
    require(
        len(metric_map) == len(metric_sets),
        f"{label} cannot resolve duplicate metric sets",
    )
    evidence_ids: list[str] = []
    evidence_blocks: list[str] = []
    evidence_metrics: list[str] = []
    expected_members = {
        "evidence_id",
        "block_fingerprint",
        "metric_set_id",
        "point_predictions",
        "point_prediction_fingerprint",
        "truth",
        "truth_fingerprint",
        "evidence_fingerprint",
    }
    reconstructed_fields = (
        "measurement_status",
        "empirical_coverage",
        "coverage_gap",
        "mean_width",
        "median_width",
        "interval_score",
    )
    for evidence_index, evidence in enumerate(evidence_records):
        evidence_label = f"{label}[{evidence_index}]"
        require(isinstance(evidence, dict), f"{evidence_label} must be an object")
        require(
            set(evidence) == expected_members,
            f"{evidence_label} must have the exact numeric evidence shape",
        )
        evidence_id = evidence.get("evidence_id")
        require_non_empty_string(evidence_id, f"{evidence_label}.evidence_id")
        block_fingerprint = evidence.get("block_fingerprint")
        metric_set_id = evidence.get("metric_set_id")
        require_non_empty_string(metric_set_id, f"{evidence_label}.metric_set_id")
        require(
            block_fingerprint in block_map,
            f"{evidence_label} references an unknown prediction block",
        )
        require(
            metric_set_id in metric_map,
            f"{evidence_label} references an unknown metric set",
        )
        block = block_map[block_fingerprint]
        metric_set = metric_map[metric_set_id]
        require(
            metric_set["conformal_prediction_block_fingerprint"] == block_fingerprint,
            f"{evidence_label} block/metric crosslink differs",
        )
        require(
            metric_set["predictor_binding_fingerprint"]
            == block["predictor_binding_fingerprint"],
            f"{evidence_label} block/metric predictor binding differs",
        )
        require(
            metric_set["calibration_artifact_id"] == block["calibration_artifact_id"]
            and metric_set["calibration_artifact_checksum"]
            == block["calibration_artifact_checksum"],
            f"{evidence_label} block/metric calibration binding differs",
        )
        require(
            metric_set["multi_target_policy"] == block["multi_target_policy"]
            and metric_set["method"] == block["method"],
            f"{evidence_label} block/metric conformal policy differs",
        )
        require(
            metric_set["unit_ids_fingerprint"] == dagml_tcv1_sha256(block["unit_ids"]),
            f"{evidence_label} block/metric unit binding differs",
        )
        point_predictions = evidence.get("point_predictions")
        truth = evidence.get("truth")
        require(
            isinstance(point_predictions, list)
            and isinstance(truth, list)
            and len(point_predictions) == len(truth) == len(block["unit_ids"]),
            f"{evidence_label} row count differs from its prediction block",
        )
        target_count = len(block["target_names"])
        for matrix_name, matrix in (
            ("point_predictions", point_predictions),
            ("truth", truth),
        ):
            for row_index, row in enumerate(matrix):
                require(
                    isinstance(row, list) and len(row) == target_count,
                    f"{evidence_label}.{matrix_name}[{row_index}] target width differs",
                )
                require(
                    all(
                        isinstance(value, float) and math.isfinite(value)
                        for value in row
                    ),
                    f"{evidence_label}.{matrix_name}[{row_index}] must contain finite binary64 values",
                )
        point_fingerprint = dagml_tcv1_sha256(point_predictions)
        truth_fingerprint = dagml_tcv1_sha256(truth)
        require(
            evidence.get("point_prediction_fingerprint")
            == point_fingerprint
            == block["point_prediction_fingerprint"]
            == metric_set["point_prediction_fingerprint"],
            f"{evidence_label} point prediction fingerprint differs",
        )
        require(
            evidence.get("truth_fingerprint")
            == truth_fingerprint
            == metric_set["truth_fingerprint"],
            f"{evidence_label} truth fingerprint differs",
        )
        require(
            evidence.get("evidence_fingerprint")
            == dagml_tcv1_sha256(
                {
                    key: value
                    for key, value in evidence.items()
                    if key != "evidence_fingerprint"
                }
            ),
            f"{evidence_label} evidence fingerprint differs",
        )

        expected_metrics: dict[tuple[float, str | None], dict[str, Any]] = {}
        for interval in block["intervals"]:
            for row_index, (point_row, lower_row, upper_row) in enumerate(
                zip(point_predictions, interval["lower"], interval["upper"])
            ):
                for column_index, (point, lower, upper) in enumerate(
                    zip(point_row, lower_row, upper_row)
                ):
                    if lower is None or upper is None:
                        require(
                            lower is None and upper is None,
                            f"{evidence_label} unbounded endpoints must be paired",
                        )
                    else:
                        require(
                            Decimal(repr(lower)) + Decimal(repr(upper))
                            == Decimal(2) * Decimal(repr(point)),
                            f"{evidence_label} interval midpoint does not reconstruct its point prediction at {row_index},{column_index}",
                        )
            summaries = regression_conformal_metrics_oracle(
                truth,
                interval,
                multi_target_policy=block["multi_target_policy"],
            )
            for summary in summaries:
                target_index = summary["target_index"]
                target_name = (
                    None
                    if target_index is None
                    else block["target_names"][target_index]
                )
                coordinate = (interval["coverage"], target_name)
                require(
                    coordinate not in expected_metrics,
                    f"{evidence_label} reconstructs a duplicate metric coordinate",
                )
                expected_metrics[coordinate] = summary
        actual_metrics = {
            (record["coverage"], record["target_name"]): record
            for record in metric_set["records"]
        }
        require(
            len(actual_metrics) == len(metric_set["records"])
            and set(actual_metrics) == set(expected_metrics),
            f"{evidence_label} metric coordinates do not reconstruct from the block",
        )
        for coordinate, expected in expected_metrics.items():
            actual = actual_metrics[coordinate]
            require(
                all(actual[field] == expected[field] for field in reconstructed_fields),
                f"{evidence_label} metrics do not reconstruct from truth and bounds at {coordinate}",
            )
        evidence_ids.append(evidence_id)
        evidence_blocks.append(block_fingerprint)
        evidence_metrics.append(metric_set_id)

    require(
        evidence_ids == sorted(evidence_ids)
        and len(set(evidence_ids)) == len(evidence_ids),
        f"{label} ids must be sorted and unique",
    )
    require(
        len(evidence_blocks) == len(set(evidence_blocks))
        and set(evidence_blocks) == set(block_map),
        f"{label} must provide exactly one record for every prediction block",
    )
    require(
        len(evidence_metrics) == len(set(evidence_metrics))
        and set(evidence_metrics) == set(metric_map),
        f"{label} must provide exactly one record for every metric set",
    )


def validate_conformal_metrics_golden(golden: Any) -> None:
    require(isinstance(golden, dict), "conformal metrics golden must be an object")
    require(
        golden.get("fixture_id") == "dag-ml.conformal.regression-metrics.v1",
        "conformal metrics fixture_id drifted",
    )
    require(golden.get("schema_version") == 1, "conformal metrics version drifted")
    require(
        golden.get("numeric_version") == "split_absolute_residual.metrics.v1",
        "conformal metrics numeric version drifted",
    )
    cases = golden.get("cases")
    require(isinstance(cases, list) and cases, "conformal metrics cases are missing")
    case_ids = [case.get("id") for case in cases]
    require(
        all(isinstance(case_id, str) and case_id for case_id in case_ids),
        "conformal metrics case id is invalid",
    )
    require(
        len(set(case_ids)) == len(case_ids),
        "conformal metrics case ids duplicate",
    )
    require(
        {case.get("multi_target_policy") for case in cases}
        == {"marginal", "joint_max"},
        "conformal metrics golden misses a multi-target policy",
    )
    for case in cases:
        actual = regression_conformal_metrics_oracle(
            case.get("truth"),
            case.get("interval"),
            multi_target_policy=case.get("multi_target_policy"),
        )
        require(
            actual == case.get("expected"),
            f"conformal metrics golden `{case['id']}` output drifted",
        )


def validate_conformal_robustness_golden(golden: Any) -> None:
    require(isinstance(golden, dict), "conformal golden must be an object")
    require(
        golden.get("fixture_id")
        == "dag-ml.conformal.oracle.split-absolute-residual.v1",
        "conformal golden fixture_id drifted",
    )
    require(golden.get("schema_version") == 1, "conformal golden version drifted")
    require(
        golden.get("numeric_version") == "split_absolute_residual.v1",
        "conformal numeric version drifted",
    )
    cases = golden.get("cases")
    require(isinstance(cases, list) and cases, "conformal golden cases are missing")
    case_ids = [case.get("id") for case in cases]
    require(
        all(isinstance(case_id, str) and case_id for case_id in case_ids),
        "conformal golden case id is invalid",
    )
    require(len(set(case_ids)) == len(case_ids), "conformal golden case ids duplicate")
    for case in cases:
        try:
            actual = split_absolute_residual_multi_target_oracle(
                case.get("residuals"),
                case.get("coverages"),
                multi_target_policy=case.get("multi_target_policy"),
                small_sample_policy=case.get("small_sample_policy"),
            )
        except ContractError as exc:
            expected_error = case.get("expected_error")
            require(
                isinstance(expected_error, str) and expected_error in str(exc),
                f"conformal golden `{case['id']}` failed unexpectedly: {exc}",
            )
        else:
            require(
                "expected_error" not in case and actual == case.get("expected"),
                f"conformal golden `{case['id']}` output drifted",
            )
    vectors = golden.get("tcv1_vectors")
    require(isinstance(vectors, list) and vectors, "conformal TCV1 vectors are missing")
    vector_ids = [vector.get("id") for vector in vectors]
    require(
        len(set(vector_ids)) == len(vector_ids), "conformal TCV1 vector ids duplicate"
    )
    require(
        "utf8_key_order_differs_from_utf16" in vector_ids,
        "conformal TCV1 vectors miss the UTF-8/UTF-16 discriminator",
    )
    for vector in vectors:
        preimage = dagml_tcv1_preimage(vector.get("value"))
        require(
            preimage.hex() == vector.get("expected_preimage_hex"),
            f"conformal TCV1 vector `{vector['id']}` preimage drifted",
        )
        require(
            hashlib.sha256(preimage).hexdigest() == vector.get("expected_sha256"),
            f"conformal TCV1 vector `{vector['id']}` digest drifted",
        )
        require(
            dagml_tcv1_preimage(vector.get("equivalent_value")) == preimage,
            f"conformal TCV1 vector `{vector['id']}` equivalence drifted",
        )


def parse_strict_json_text(document: Any, label: str) -> Any:
    require(isinstance(document, str), f"{label} document_json must be text")

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, member in pairs:
            require(key not in value, f"{label} has a duplicate JSON object key")
            value[key] = member
        return value

    try:
        return json.loads(
            document,
            object_pairs_hook=no_duplicates,
            parse_constant=reject_nonstandard_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ContractError(f"{label} is not strict JSON: {exc}") from exc


def restricted_jcs_bytes(value: Any, label: str = "restricted JCS value") -> bytes:
    """Render the narrow OrderedSearchSpaceSpec JCS domain independently."""

    if value is None:
        return b"null"
    if value is False:
        return b"false"
    if value is True:
        return b"true"
    if isinstance(value, str):
        try:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        except UnicodeEncodeError as exc:
            raise ContractError(f"{label} contains an unpaired surrogate") from exc
    if isinstance(value, int):
        require(
            0 <= value <= CONFORMAL_PORTABLE_INT_MAX,
            f"{label} structural integer is outside 0..2^53-1",
        )
        return str(value).encode("ascii")
    if isinstance(value, float):
        raise ContractError(
            f"{label} requires binary64-derived values to be tagged strings"
        )
    if isinstance(value, list):
        return (
            b"["
            + b",".join(
                restricted_jcs_bytes(member, f"{label}[{index}]")
                for index, member in enumerate(value)
            )
            + b"]"
        )
    if isinstance(value, dict):
        require(
            all(isinstance(key, str) for key in value),
            f"{label} object keys must be strings",
        )
        keys = sorted(value, key=lambda key: key.encode("utf-16-be"))
        return (
            b"{"
            + b",".join(
                restricted_jcs_bytes(key, f"{label} key")
                + b":"
                + restricted_jcs_bytes(value[key], f"{label}.{key}")
                for key in keys
            )
            + b"}"
        )
    raise ContractError(f"{label} contains unsupported type {type(value).__name__}")


def validate_canonical_profile_golden(golden: Any) -> None:
    require(isinstance(golden, dict), "canonical profile golden must be an object")
    require(
        golden.get("fixture_id") == "dag-ml.tcv1-jcs-cross-language.v1",
        "canonical profile fixture_id drifted",
    )
    require(golden.get("schema_version") == 1, "canonical profile version drifted")
    profiles = golden.get("profiles")
    require(
        isinstance(profiles, dict) and set(profiles) == {"tcv1", "jcs"},
        "canonical profiles must distinguish exactly TCV1 and restricted JCS",
    )
    require(
        "UTF-8" in profiles["tcv1"]
        and "NFC" in profiles["tcv1"]
        and "UTF-16" in profiles["jcs"]
        and (
            "no NFC" in profiles["jcs"] or "no Unicode normalization" in profiles["jcs"]
        ),
        "canonical profile descriptions conflate TCV1 and restricted JCS",
    )

    tcv1_vectors = golden.get("tcv1_vectors")
    require(isinstance(tcv1_vectors, list) and tcv1_vectors, "TCV1 vectors missing")
    tcv1_ids = [vector.get("id") for vector in tcv1_vectors]
    require(len(set(tcv1_ids)) == len(tcv1_ids), "TCV1 vector ids duplicate")
    required_tcv1 = {
        "utf8_key_order_differs_from_utf16",
        "unicode_nfc",
        "negative_zero",
        "integer_two",
        "binary64_integral_two",
        "binary64_min_subnormal",
        "binary64_largest_subnormal",
        "binary64_min_normal",
        "binary64_two_pow_53",
        "binary64_max_finite",
    }
    require(required_tcv1 <= set(tcv1_ids), "TCV1 discriminator matrix is incomplete")
    for vector in tcv1_vectors:
        value = parse_strict_json_text(
            vector.get("document_json"), f"TCV1 vector `{vector['id']}`"
        )
        preimage = dagml_tcv1_preimage(value)
        require(
            preimage.hex() == vector.get("expected_preimage_hex"),
            f"TCV1 vector `{vector['id']}` canonical bytes drifted",
        )
        require(
            hashlib.sha256(preimage).hexdigest() == vector.get("expected_sha256"),
            f"TCV1 vector `{vector['id']}` digest drifted",
        )
        if "equivalent_json" in vector:
            equivalent = parse_strict_json_text(
                vector["equivalent_json"], f"TCV1 vector `{vector['id']}` equivalent"
            )
            require(
                dagml_tcv1_preimage(equivalent) == preimage,
                f"TCV1 vector `{vector['id']}` equivalence drifted",
            )
        if "binary64_be_hex" in vector:
            require(
                isinstance(value, float),
                f"TCV1 vector `{vector['id']}` lost float type",
            )
            require(
                struct.pack(">d", value).hex() == vector["binary64_be_hex"],
                f"TCV1 vector `{vector['id']}` binary64 bits drifted",
            )

    jcs_vectors = golden.get("restricted_jcs_vectors")
    require(
        isinstance(jcs_vectors, list) and jcs_vectors, "restricted JCS vectors missing"
    )
    jcs_ids = [vector.get("id") for vector in jcs_vectors]
    require(len(set(jcs_ids)) == len(jcs_ids), "restricted JCS vector ids duplicate")
    require(
        {
            "utf16_key_order_differs_from_utf8",
            "unicode_nfc_is_not_applied",
            "binary64_labels_are_strings",
        }
        <= set(jcs_ids),
        "restricted JCS discriminator matrix is incomplete",
    )
    for vector in jcs_vectors:
        value = parse_strict_json_text(
            vector.get("document_json"), f"restricted JCS vector `{vector['id']}`"
        )
        canonical = restricted_jcs_bytes(value)
        digest = hashlib.sha256(canonical).hexdigest()
        require(
            canonical.hex() == vector.get("expected_canonical_hex"),
            f"restricted JCS vector `{vector['id']}` canonical bytes drifted",
        )
        require(
            digest == vector.get("expected_sha256"),
            f"restricted JCS vector `{vector['id']}` digest drifted",
        )
        require(
            vector.get("expected_fingerprint") == f"sha256:{digest}",
            f"restricted JCS vector `{vector['id']}` fingerprint drifted",
        )
        if "equivalent_json" in vector:
            equivalent = parse_strict_json_text(
                vector["equivalent_json"],
                f"restricted JCS vector `{vector['id']}` equivalent",
            )
            require(
                restricted_jcs_bytes(equivalent) == canonical,
                f"restricted JCS vector `{vector['id']}` equivalence drifted",
            )
        if "non_equivalent_json" in vector:
            other = parse_strict_json_text(
                vector["non_equivalent_json"],
                f"restricted JCS vector `{vector['id']}` non-equivalent",
            )
            other_digest = hashlib.sha256(restricted_jcs_bytes(other)).hexdigest()
            require(
                other_digest == vector.get("non_equivalent_sha256")
                and other_digest != digest,
                f"restricted JCS vector `{vector['id']}` non-equivalence drifted",
            )

    invalid_vectors = golden.get("invalid_vectors")
    require(
        isinstance(invalid_vectors, list) and invalid_vectors, "invalid vectors missing"
    )
    invalid_ids = [vector.get("id") for vector in invalid_vectors]
    require(len(set(invalid_ids)) == len(invalid_ids), "invalid vector ids duplicate")
    for vector in invalid_vectors:
        try:
            value = parse_strict_json_text(
                vector.get("document_json"), f"invalid vector `{vector['id']}`"
            )
            if vector.get("profile") == "tcv1":
                dagml_tcv1_preimage(value)
            else:
                require(
                    vector.get("profile") == "jcs", "invalid vector profile drifted"
                )
                restricted_jcs_bytes(value)
        except ContractError:
            pass
        else:
            raise ContractError(
                f"invalid canonical vector `{vector['id']}` was accepted"
            )

    tcv1_order = next(
        vector
        for vector in tcv1_vectors
        if vector["id"] == "utf8_key_order_differs_from_utf16"
    )
    jcs_order = next(
        vector
        for vector in jcs_vectors
        if vector["id"] == "utf16_key_order_differs_from_utf8"
    )
    require(
        tcv1_order["expected_sha256"] != jcs_order["expected_sha256"],
        "TCV1 and restricted JCS profile discriminators collapsed",
    )


def apply_w06_json_pointer_mutation(
    value: Any, path: Any, replacement: Any, label: str
) -> Any:
    """Apply fixture mutations, including addition of an unknown final member."""

    require(isinstance(path, str) and path.startswith("/"), f"{label}.path is invalid")
    tokens = [
        token.replace("~1", "/").replace("~0", "~") for token in path[1:].split("/")
    ]
    require(all(tokens), f"{label}.path contains an empty token")
    mutated = copy.deepcopy(value)
    cursor = mutated
    for token in tokens[:-1]:
        if isinstance(cursor, list):
            try:
                index = int(token)
            except ValueError as exc:
                raise ContractError(
                    f"{label}.path token `{token}` is not an index"
                ) from exc
            require(0 <= index < len(cursor), f"{label}.path index is out of range")
            cursor = cursor[index]
        else:
            require(isinstance(cursor, dict), f"{label}.path crosses a scalar")
            require(token in cursor, f"{label}.path references missing `{token}`")
            cursor = cursor[token]
    final = tokens[-1]
    if isinstance(cursor, list):
        try:
            index = int(final)
        except ValueError as exc:
            raise ContractError(
                f"{label}.path token `{final}` is not an index"
            ) from exc
        require(0 <= index < len(cursor), f"{label}.path index is out of range")
        cursor[index] = copy.deepcopy(replacement)
    else:
        require(isinstance(cursor, dict), f"{label}.path cannot update a scalar")
        cursor[final] = copy.deepcopy(replacement)
    return mutated


def conformal_robustness_file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError as exc:
        raise ContractError(
            f"conformance pack references missing file: {path}"
        ) from exc


def validate_conformal_robustness_pack(pack: Any, *, root: Path) -> None:
    require(isinstance(pack, dict), "conformal/robustness pack must be an object")
    require(
        pack.get("pack_id") == "dag-ml.conformal-robustness-conformance.v1",
        "conformal/robustness pack_id drifted",
    )
    require(
        pack.get("schema_version") == 1, "conformal/robustness pack version drifted"
    )
    require(
        pack.get("hash_algorithm") == "sha256-file-bytes",
        "conformal/robustness pack file hash profile drifted",
    )
    require(
        pack.get("fingerprint_profile") == "DAGML-TCV1",
        "conformal/robustness pack fingerprint profile drifted",
    )
    profiles = pack.get("canonical_profiles")
    require(
        isinstance(profiles, list)
        and [profile.get("id") for profile in profiles]
        == ["DAGML-TCV1", "RFC8785-JCS-restricted"],
        "conformance pack must keep TCV1 and restricted JCS profiles distinct",
    )
    require(
        profiles[0].get("object_key_order") == "utf8"
        and profiles[0].get("unicode_normalization") == "NFC"
        and profiles[1].get("object_key_order") == "utf16"
        and profiles[1].get("unicode_normalization") == "none",
        "conformance pack canonical profile semantics drifted",
    )

    artifacts = pack.get("artifacts")
    require(
        isinstance(artifacts, list) and artifacts, "pack artifacts must be non-empty"
    )
    paths = [entry.get("path") for entry in artifacts]
    require(
        all(isinstance(path, str) and path for path in paths),
        "pack artifact path is invalid",
    )
    require(paths == sorted(paths), "pack artifact paths must be sorted")
    require(len(set(paths)) == len(paths), "pack artifact paths must be unique")
    resolved_root = root.resolve()
    for index, entry in enumerate(artifacts):
        label = f"pack.artifacts[{index}]"
        require(isinstance(entry, dict), f"{label} must be an object")
        require(set(entry) == {"path", "sha256", "kind"}, f"{label} fields drifted")
        raw_path = entry["path"]
        require("\\" not in raw_path, f"{label}.path must use portable separators")
        relative = Path(raw_path)
        require(not relative.is_absolute(), f"{label}.path must be relative")
        require(
            relative.as_posix() == raw_path
            and all(part not in {"", ".", ".."} for part in relative.parts),
            f"{label}.path is not canonical or contains traversal",
        )
        path_cursor = root
        for part in relative.parts:
            path_cursor /= part
            require(
                not path_cursor.is_symlink(),
                f"{label}.path must not traverse or name a symbolic link",
            )
        resolved = (root / relative).resolve()
        require(
            resolved.is_relative_to(resolved_root),
            f"{label}.path escapes the repository root",
        )
        require(resolved.is_file(), f"{label}.path does not name a regular file")
        require_non_empty_string(entry["kind"], f"{label}.kind")
        require_sha256(entry["sha256"], f"{label}.sha256")
        require(
            entry["sha256"] == entry["sha256"].lower(),
            f"{label}.sha256 must be lowercase",
        )
        require(
            entry["sha256"] == conformal_robustness_file_sha256(resolved),
            f"{label}.sha256 does not match file bytes",
        )

    validate_artifact_pack_schema_dependency_closure(paths, "conformal/robustness pack", root=root)

    required_paths = {
        *(
            schema_rel.as_posix()
            for schema_rel, _fixture_rel, _schema_id in CONFORMAL_ROBUSTNESS_CONTRACTS
        ),
        *(
            fixture_rel.as_posix()
            for _schema_rel, fixture_rel, _schema_id in CONFORMAL_ROBUSTNESS_CONTRACTS
        ),
        CONFORMAL_ROBUSTNESS_GOLDEN_REL.as_posix(),
        CONFORMAL_METRICS_GOLDEN_REL.as_posix(),
        "parity/conformal/generate_fixtures.py",
        "parity/conformal/oracle.py",
        "parity/conformal/tests/test_conformal_robustness_contracts.py",
        "parity/schema_dependencies.py",
        *(path.as_posix() for path in CANONICAL_ORACLE_ARTIFACT_RELS),
        *(path.as_posix() for path in ROBUSTNESS_RNG_ORACLE_ARTIFACT_RELS),
        "docs/contracts/conformal_calibration.schema.json",
        "docs/contracts/output_binding.schema.json",
        "docs/contracts/parameter_patch.schema.json",
        "docs/contracts/training_influence_manifest.schema.json",
        "examples/fixtures/conformal/split_absolute_residual_physical_sample.v1.json",
        "examples/fixtures/estimator/output_binding_regression_final_refit.v1.json",
        "examples/fixtures/estimator/parameter_patch_operator_alpha.v1.json",
    }
    missing = required_paths - set(paths)
    require(
        not missing, f"conformance pack misses transitive artifacts: {sorted(missing)}"
    )

    cases = pack.get("conformance_cases")
    require(
        isinstance(cases, list) and cases, "pack conformance cases must be non-empty"
    )
    case_ids = [case.get("id") for case in cases]
    require(
        all(isinstance(case_id, str) and case_id for case_id in case_ids),
        "pack conformance case id is invalid",
    )
    require(case_ids == sorted(case_ids), "pack conformance case ids must be sorted")
    require(
        len(set(case_ids)) == len(case_ids), "pack conformance case ids must be unique"
    )
    require(
        "cross_language_tcv1_restricted_jcs" in case_ids,
        "pack misses the cross-language canonical-profile case",
    )
    require(
        "regression_conformal_metric_reconstruction" in case_ids,
        "pack misses exact regression conformal metric reconstruction",
    )
    require(
        "robustness_philox_counter_profile" in case_ids,
        "pack misses the frozen robustness RNG profile",
    )
    for index, case in enumerate(cases):
        label = f"pack.conformance_cases[{index}]"
        require(
            isinstance(case.get("fixture"), str) and case["fixture"] in set(paths),
            f"{label}.fixture is not a pinned artifact",
        )
        invariants = case.get("invariants")
        require(
            isinstance(invariants, list) and invariants, f"{label}.invariants missing"
        )
        require(
            invariants == sorted(invariants)
            and len(set(invariants)) == len(invariants),
            f"{label}.invariants must be sorted and unique",
        )
    require_sha256(pack.get("pack_checksum"), "pack.pack_checksum")
    expected_checksum = dagml_tcv1_sha256(
        {key: value for key, value in pack.items() if key != "pack_checksum"}
    )
    require(
        pack["pack_checksum"] == expected_checksum,
        "conformal/robustness pack checksum does not match TCV1 content",
    )


def conformal_robustness_semantic_validator(
    schema_name: str,
) -> Any:
    validators = {
        "conformal_calibration.schema.json": lambda document: (
            validate_conformal_calibration_artifact(
                document, "W0.6 calibration artifact"
            )
        ),
        "cohort_manifest.schema.json": validate_w06_cohort_manifest,
        "conformal_prediction_block.schema.json": validate_w06_prediction_block,
        "conformal_metric_set.schema.json": validate_w06_metric_set,
        "domain_assessment_block.schema.json": validate_w06_domain_assessment,
        "decision_block.schema.json": validate_w06_decision_block,
        "robustness_scenario_spec.schema.json": validate_w06_scenario,
        "robustness_report.schema.json": validate_w06_report,
    }
    require(
        schema_name in validators, f"no W0.6 semantic validator for `{schema_name}`"
    )
    return validators[schema_name]


def validate_conformal_robustness_snapshot(
    registry: Registry,
    schemas_by_id: dict[str, dict[str, Any]],
    fixtures: dict[str, Any],
    conformal_golden: Any,
    conformal_metrics_golden: Any,
    canonical_golden: Any,
    pack: Any,
    *,
    root: Path,
) -> None:
    """Validate W0.6 schemas, fixtures, goldens and both independent oracles."""

    for schema_rel, fixture_rel, expected_id in CONFORMAL_ROBUSTNESS_CONTRACTS:
        schema_name = schema_rel.name
        require(
            expected_id in schemas_by_id,
            f"W0.6 schema `{schema_name}` is not registered",
        )
        schema = schemas_by_id[expected_id]
        require(
            schema.get("$id") == expected_id, f"W0.6 schema `{schema_name}` $id drifted"
        )
        require(
            schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
            f"W0.6 schema `{schema_name}` must declare Draft 2020-12",
        )
        fixture = fixtures.get(fixture_rel.as_posix())
        require(isinstance(fixture, dict), f"W0.6 fixture `{fixture_rel}` is missing")
        require(fixture.get("schema_version") == 1, f"{fixture_rel} version drifted")
        require(
            fixture.get("schema") == schema_name, f"{fixture_rel} schema link drifted"
        )
        require_non_empty_string(fixture.get("fixture_id"), f"{fixture_rel}.fixture_id")
        positive_cases = fixture.get("valid_cases")
        negative_cases = fixture.get("invalid_cases")
        require(
            isinstance(positive_cases, list) and positive_cases,
            f"{fixture_rel}.valid_cases must be non-empty",
        )
        require(
            isinstance(negative_cases, list) and negative_cases,
            f"{fixture_rel}.invalid_cases must be non-empty",
        )
        positive_ids = [case.get("id") for case in positive_cases]
        negative_ids = [case.get("id") for case in negative_cases]
        require(
            len(set(positive_ids)) == len(positive_ids),
            f"{fixture_rel} positive ids duplicate",
        )
        require(
            len(set(negative_ids)) == len(negative_ids),
            f"{fixture_rel} negative ids duplicate",
        )
        positive_by_id = {case["id"]: case["document"] for case in positive_cases}
        semantic = conformal_robustness_semantic_validator(schema_name)
        validator = Draft202012Validator(schema, registry=registry)
        for case in positive_cases:
            label = f"{fixture_rel} valid case `{case['id']}`"
            validate_draft_2020_instance(case["document"], schema, registry, label)
            semantic(case["document"])
        for case in negative_cases:
            label = f"{fixture_rel} invalid case `{case.get('id')}`"
            require(
                case.get("base_case") in positive_by_id, f"{label} base_case is unknown"
            )
            mutated = positive_by_id[case["base_case"]]
            mutations = case.get("mutations")
            require(
                isinstance(mutations, list) and mutations, f"{label} mutations missing"
            )
            for mutation_index, mutation in enumerate(mutations):
                mutated = apply_w06_json_pointer_mutation(
                    mutated,
                    mutation.get("path"),
                    mutation.get("value"),
                    f"{label}.mutations[{mutation_index}]",
                )
            fingerprint_field = {
                "conformal_calibration.schema.json": "checksum",
                "cohort_manifest.schema.json": "manifest_fingerprint",
                "conformal_prediction_block.schema.json": "block_fingerprint",
                "conformal_metric_set.schema.json": "metric_set_fingerprint",
                "domain_assessment_block.schema.json": "block_fingerprint",
                "decision_block.schema.json": "block_fingerprint",
                "robustness_scenario_spec.schema.json": "scenario_fingerprint",
                "robustness_report.schema.json": "report_fingerprint",
            }[schema_name]
            recompute_fingerprints = case.get("recompute_fingerprints") is True
            targets_fingerprint = case.get("targets_fingerprint") is True
            require(
                recompute_fingerprints != targets_fingerprint,
                f"{label} must either recompute or explicitly target its fingerprint",
            )
            expected_fingerprint = dagml_tcv1_sha256(
                {
                    key: value
                    for key, value in mutated.items()
                    if key != fingerprint_field
                }
            )
            if recompute_fingerprints:
                mutated[fingerprint_field] = dagml_tcv1_sha256(
                    {
                        key: value
                        for key, value in mutated.items()
                        if key != fingerprint_field
                    }
                )
                require(
                    mutated[fingerprint_field] == expected_fingerprint,
                    f"{label} did not preserve its self fingerprint",
                )
            else:
                require(
                    mutated[fingerprint_field] != expected_fingerprint,
                    f"{label} declares a fingerprint target without breaking identity",
                )
            schema_errors = list(validator.iter_errors(mutated))
            semantic_error = ""
            try:
                semantic(mutated)
            except (ContractError, KeyError, IndexError, TypeError) as exc:
                semantic_error = str(exc)
            require(schema_errors or semantic_error, f"{label} unexpectedly passed")
            combined = "\n".join(error.message for error in schema_errors)
            combined = f"{combined}\n{semantic_error}".lower()
            expected_error = case.get("expected_error")
            require_non_empty_string(expected_error, f"{label}.expected_error")
            require(
                expected_error.lower() in combined,
                f"{label} failed for the wrong cause; expected `{expected_error}`, got `{combined}`",
            )

    cohort_fixture = fixtures[
        "examples/fixtures/conformal/cohort_manifest_roles.v1.json"
    ]
    cohorts = {case["id"]: case["document"] for case in cohort_fixture["valid_cases"]}
    require(
        set(cohorts) == {"development", "calibration", "external_test", "production"},
        "cohort role fixture does not cover the four canonical roles",
    )
    for case in cohort_fixture.get("disjointness_cases", []):
        try:
            assert_w06_calibration_disjoint(
                case.get("training_sample_ids"),
                case.get("training_origin_sample_ids"),
                cohorts[case["calibration_case"]],
            )
        except ContractError as exc:
            require(
                case.get("expected") != "valid"
                and case.get("expected_error") in str(exc),
                f"cohort disjointness case `{case.get('id')}` failed unexpectedly: {exc}",
            )
        else:
            require(
                case.get("expected") == "valid",
                f"cohort disjointness case `{case.get('id')}` unexpectedly passed",
            )

    report_fixture = fixtures["examples/fixtures/robustness/robustness_reports.v1.json"]
    reports = {case["id"]: case["document"] for case in report_fixture["valid_cases"]}
    require(
        set(reports)
        == {
            "three_modes_resolved_conformal",
            "structural_calibration_invalidated",
            "production_point_only",
        },
        "robustness report fixture case matrix drifted",
    )
    report = reports["three_modes_resolved_conformal"]
    scenario_documents = [
        case["document"]
        for case in fixtures[
            "examples/fixtures/robustness/robustness_scenarios.v1.json"
        ]["valid_cases"]
    ]
    require(
        report["cohort_manifest"] == cohorts["external_test"],
        "report cohort copy drifted",
    )
    require(report["scenarios"] == scenario_documents, "report scenario copies drifted")
    require(
        len(report["calibration_artifacts"]) == 3
        and len(report["conformal_prediction_blocks"]) == 18
        and len(report["conformal_metric_sets"]) == 18
        and len(report["results"]) == 18,
        "resolved robustness report must keep the exact 3/18/18/18 evidence matrix",
    )
    production_report = reports["production_point_only"]
    require(
        production_report["calibration_artifact_checksum"] is None
        and production_report["calibration_artifacts"] == []
        and production_report["conformal_prediction_blocks"] == []
        and production_report["conformal_metric_sets"] == [],
        "production point-only report acquired conformal evidence",
    )

    prediction_fixture = fixtures[
        "examples/fixtures/conformal/conformal_prediction_blocks.v1.json"
    ]
    metric_fixture = fixtures[
        "examples/fixtures/conformal/conformal_metric_sets.v1.json"
    ]
    validate_w06_numeric_evidence(
        metric_fixture.get("evidence_cases"),
        [case["document"] for case in prediction_fixture["valid_cases"]],
        [case["document"] for case in metric_fixture["valid_cases"]],
        "standalone conformal numeric evidence",
    )

    evidence_sets = report_fixture.get("evidence_sets")
    require(
        isinstance(evidence_sets, list),
        "robustness report evidence_sets must be an array",
    )
    evidence_by_report = {
        evidence_set.get("report_case"): evidence_set.get("records")
        for evidence_set in evidence_sets
        if isinstance(evidence_set, dict)
    }
    expected_evidence_reports = {
        case_id
        for case_id, candidate in reports.items()
        if candidate["conformal_prediction_blocks"]
    }
    require(
        len(evidence_by_report) == len(evidence_sets)
        and set(evidence_by_report) == expected_evidence_reports,
        "report evidence_sets must cover exactly the reports with conformal blocks",
    )
    for report_case in sorted(expected_evidence_reports):
        candidate = reports[report_case]
        validate_w06_numeric_evidence(
            evidence_by_report[report_case],
            candidate["conformal_prediction_blocks"],
            candidate["conformal_metric_sets"],
            f"report numeric evidence `{report_case}`",
        )

    invalid_evidence_cases = report_fixture.get("invalid_evidence_cases")
    require(
        isinstance(invalid_evidence_cases, list) and invalid_evidence_cases,
        "report invalid_evidence_cases must be non-empty",
    )
    for invalid_case in invalid_evidence_cases:
        invalid_label = f"invalid numeric evidence `{invalid_case.get('id')}`"
        report_case = invalid_case.get("report_case")
        require(report_case in evidence_by_report, f"{invalid_label} report is unknown")
        mutated_report = copy.deepcopy(reports[report_case])
        mutated_evidence = copy.deepcopy(evidence_by_report[report_case])
        report_mutations = invalid_case.get("report_mutations", [])
        require(
            isinstance(report_mutations, list),
            f"{invalid_label} report_mutations must be an array",
        )
        for mutation_index, mutation in enumerate(report_mutations):
            mutated_report = apply_w06_json_pointer_mutation(
                mutated_report,
                mutation.get("path"),
                mutation.get("value"),
                f"{invalid_label}.report_mutations[{mutation_index}]",
            )
        base_evidence_id = invalid_case.get("base_evidence_id")
        evidence_index = next(
            (
                index
                for index, evidence in enumerate(mutated_evidence)
                if evidence.get("evidence_id") == base_evidence_id
            ),
            None,
        )
        require(evidence_index is not None, f"{invalid_label} base evidence is unknown")
        evidence = mutated_evidence[evidence_index]
        mutations = invalid_case.get("mutations")
        require(
            isinstance(mutations, list) and mutations,
            f"{invalid_label} mutations are missing",
        )
        for mutation_index, mutation in enumerate(mutations):
            evidence = apply_w06_json_pointer_mutation(
                evidence,
                mutation.get("path"),
                mutation.get("value"),
                f"{invalid_label}.mutations[{mutation_index}]",
            )
        mutated_evidence[evidence_index] = evidence
        if invalid_case.get("rebind_metric_truth", False):
            metric_set = next(
                metric_set
                for metric_set in mutated_report["conformal_metric_sets"]
                if metric_set["metric_set_id"] == evidence["metric_set_id"]
            )
            metric_set["truth_fingerprint"] = evidence["truth_fingerprint"]
            metric_set["metric_set_fingerprint"] = dagml_tcv1_sha256(
                {
                    key: value
                    for key, value in metric_set.items()
                    if key != "metric_set_fingerprint"
                }
            )
            mutated_report["report_fingerprint"] = dagml_tcv1_sha256(
                {
                    key: value
                    for key, value in mutated_report.items()
                    if key != "report_fingerprint"
                }
            )
        validate_w06_report(mutated_report)
        try:
            validate_w06_numeric_evidence(
                mutated_evidence,
                mutated_report["conformal_prediction_blocks"],
                mutated_report["conformal_metric_sets"],
                invalid_label,
            )
        except ContractError as exc:
            expected_error = invalid_case.get("expected_error")
            require_non_empty_string(expected_error, f"{invalid_label}.expected_error")
            require(
                expected_error.lower() in str(exc).lower(),
                f"{invalid_label} failed for the wrong cause: {exc}",
            )
        else:
            raise ContractError(f"{invalid_label} unexpectedly passed")

    validate_conformal_robustness_golden(conformal_golden)
    validate_conformal_metrics_golden(conformal_metrics_golden)
    validate_canonical_profile_golden(canonical_golden)
    validate_conformal_robustness_pack(pack, root=root)
