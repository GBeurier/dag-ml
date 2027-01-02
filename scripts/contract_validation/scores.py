"""Validate score profiles and chain-effect analysis fixtures."""

from __future__ import annotations

import math
from typing import Any

from .common import (
    require,
    require_non_empty_string,
)
from .paths import (
    CHAIN_EFFECT_ANALYSIS_SCHEMA_ID,
    BINARY_TARGETS_PROFILE,
    POPULATION_RMSE_RATIOS_PROFILE,
    SCORE_SET_SCHEMA_ID,
)


def validate_score_set_schema(
    schema: Any, label: str, expected_schema_id: str = SCORE_SET_SCHEMA_ID
) -> None:
    require(isinstance(schema, dict), f"{label} score-set schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} score-set schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == expected_schema_id,
        f"{label} score-set schema has unexpected $id",
    )
    require(schema.get("type") == "object", f"{label} score-set root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} score-set root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} score-set required list is missing")
    for field in ("schema_version", "plan_id", "reports"):
        require(field in required, f"{label} score-set schema must require `{field}`")
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} score-set properties missing")
    require("reports" in properties, f"{label} score-set schema must define `reports`")
    report_properties = schema["$defs"]["regression_metric_report"]["properties"]
    require(
        report_properties.get("metric_profile", {}).get("enum")
        == [None, POPULATION_RMSE_RATIOS_PROFILE, BINARY_TARGETS_PROFILE],
        f"{label} score-set metric_profile definitions drifted",
    )
    ratios = [
        rule["then"]["properties"]["undefined_metrics"]
        for rule in schema["$defs"]["regression_metric_report"]["allOf"]
        if rule["if"].get("properties", {}).get("metric_profile") == {"const": POPULATION_RMSE_RATIOS_PROFILE}
    ]
    require(
        ratios
        == [
            {
                "additionalProperties": False,
                "properties": {
                    "r2": {"const": "constant_target"},
                    "rpd": {"const": "zero_rmse"},
                    "rpiq": {"const": "zero_rmse"},
                },
            }
        ],
        f"{label} score-set undefined metric reasons must be closed",
    )



def validate_score_set_fixture(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} score-set fixture must be an object")
    for field in ("schema_version", "plan_id", "reports"):
        require(field in value, f"{label} score-set fixture missing `{field}`")
    version = value.get("schema_version")
    require(version == 2, f"{label} score set version {version}, expected 2")
    reports = value.get("reports")
    require(
        isinstance(reports, list) and bool(reports),
        f"{label} score-set fixture must have a non-empty reports list",
    )
    for report in reports:
        require(isinstance(report, dict), f"{label} score-set report must be an object")
        for field in (
            "producer_node",
            "producer_port",
            "partition",
            "level",
            "row_count",
            "target_width",
            "metrics",
        ):
            require(field in report, f"{label} score-set report missing `{field}`")
        require(
            isinstance(report.get("metrics"), dict)
            and bool(report["metrics"] or report.get("undefined_metrics")),
            f"{label} score-set report has no score and no reason",
        )
        metrics = report["metrics"]
        for name, metric_value in metrics.items():
            require_non_empty_string(name, f"{label} metric name")
            require(
                isinstance(metric_value, (int, float)) and not isinstance(metric_value, bool)
                and math.isfinite(metric_value), f"{label} metric {name} must be finite",
            )
        profile = report.get("metric_profile")
        undefined = report.get("undefined_metrics", {})
        require(isinstance(undefined, dict), f"{label} undefined_metrics must be an object")
        if profile == BINARY_TARGETS_PROFILE:
            targets = report.get("target_names")
            require(
                report["level"] == "sample" and not undefined and report.get("target_domain") is None
                and isinstance(targets, list) and len(targets) >= 2
                and all(isinstance(name, str) and name.strip() for name in targets)
                and len(set(targets)) == len(targets) == report["target_width"],
                f"{label} binary target report requires unique named sample targets",
            )
            require("balanced_accuracy" in metrics, f"{label} missing balanced accuracy")
            for key in metrics:
                metric, separator, target = key.partition(":")
                require(
                    metric in ("accuracy", "balanced_accuracy", "f1") and (not separator or target in targets),
                    f"{label} invalid binary score {key}",
                )
        elif profile is not None:
            require(profile == POPULATION_RMSE_RATIOS_PROFILE, f"{label} unknown metric_profile")
            require("rmse" in metrics, f"{label} profile report requires rmse")
            require(value.get("selection_metric") in (None, "rmse"), f"{label} profile selects on rmse only")
            reasons = {"r2": "constant_target", "rpd": "zero_rmse", "rpiq": "zero_rmse"}
            require(
                all(reasons.get(name) == reason for name, reason in undefined.items()),
                f"{label} unknown undefined metric/reason",
            )
        for name, reason in undefined.items():
            require_non_empty_string(name, f"{label} undefined metric name")
            require_non_empty_string(reason, f"{label} reason of the undefined metric {name}")
            require(name not in metrics, f"{label} metric {name} is both defined and undefined")
        for optional_string in ("variant_id", "variant_label"):
            if optional_string in report and report[optional_string] is not None:
                require_non_empty_string(
                    report[optional_string],
                    f"{label} score-set report.{optional_string}",
                )


def validate_chain_effect_analysis_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} chain-effect schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} chain-effect schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == CHAIN_EFFECT_ANALYSIS_SCHEMA_ID,
        f"{label} chain-effect schema has unexpected $id",
    )
    require(
        schema.get("type") == "object",
        f"{label} chain-effect root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} chain-effect root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} chain-effect required list is missing",
    )
    for field in (
        "schema_id",
        "schema_version",
        "metric",
        "lens",
        "baseline",
        "points",
    ):
        require(
            field in required,
            f"{label} chain-effect schema must require `{field}`",
        )
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} chain-effect properties missing")
    require(
        "points" in properties,
        f"{label} chain-effect schema must define `points`",
    )


def validate_chain_effect_analysis_fixture(value: Any, label: str) -> None:
    require(
        isinstance(value, dict),
        f"{label} chain-effect fixture must be an object",
    )
    for field in (
        "schema_id",
        "schema_version",
        "metric",
        "lens",
        "baseline",
        "points",
    ):
        require(field in value, f"{label} chain-effect fixture missing `{field}`")
    require(
        value.get("schema_id") == CHAIN_EFFECT_ANALYSIS_SCHEMA_ID,
        f"{label} chain-effect fixture has unexpected schema_id",
    )
    require(
        value.get("lens") in ("raw", "rank_by_dataset", "z_by_dataset"),
        f"{label} chain-effect fixture has an unknown lens",
    )
    points = value.get("points")
    require(
        isinstance(points, list) and bool(points),
        f"{label} chain-effect fixture must have a non-empty points list",
    )
    dataset_required = value.get("lens") in ("rank_by_dataset", "z_by_dataset")
    for point in points:
        require(
            isinstance(point, dict),
            f"{label} chain-effect point must be an object",
        )
        for field in ("id", "score", "goodness", "ordered_tokens"):
            require(field in point, f"{label} chain-effect point missing `{field}`")
        require(
            not dataset_required or point.get("dataset") not in (None, ""),
            f"{label} chain-effect rank/z point must declare a dataset",
        )
        tokens = point.get("ordered_tokens")
        require(
            isinstance(tokens, list) and bool(tokens),
            f"{label} chain-effect point ordered_tokens must be a non-empty list",
        )
        for token in tokens:
            require(
                isinstance(token, dict) and "token" in token and "role" in token,
                f"{label} chain-effect token must declare `token` and `role`",
            )
