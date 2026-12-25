"""Validate training and replay outcomes, bundles, and prediction caches."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from referencing import Registry

from .common import (
    ContractError,
    dagml_tcv1_sha256,
    expect_contract_error,
    reject_duplicate_members,
    reject_nonstandard_json_constant,
    require,
    require_exact_keys,
    require_data_name,
    require_identifier,
    require_non_empty_string,
    require_non_negative_int,
    require_optional_identifier,
    require_optional_non_empty_string,
    require_positive_int,
    require_sha256,
    require_version_one,
    validate_draft_2020_instance,
    validate_metadata_object,
    validate_ordered_unique_identifiers,
    validate_ordered_unique_strings,
    validate_strict_json_value,
)
from .conformal import (
    conformal_manifest_fingerprint,
    validate_training_influence_manifest,
)
from .paths import (
    CONFORMAL_CALIBRATION_SCHEMA_ID,
    CONFORMAL_INT_MAX,
    DSL_TRAINING_RECIPE_SCHEMA_ID,
    OUTPUT_BINDING_SCHEMA_ID,
    PARAMETER_PATCH_SCHEMA_ID,
    PREDICTION_LEVELS,
    REPLAY_OUTCOME_SCHEMA_ID,
    TRAINING_OUTCOME_SCHEMA_ID,
)
from .plan import (
    execution_plan_graph_nodes,
    execution_plan_transitive_node_ids,
    validate_execution_plan,
    validate_output_binding_against_plan,
    validate_selection_decision,
)
from .scores import validate_score_set_fixture
from .training_bindings import (
    output_binding_fingerprint,
    validate_bound_output,
    validate_output_binding,
    validate_parameter_patch,
    validate_prediction_matrix,
    validate_w10_data_identity,
    w10_predictor_closure,
)
from .wire_encoding import (
    _norm_aggregated_prediction_block,
    _norm_prediction_block,
    _normalize_execution_plan,
    _normalize_training_outcome,
    _serde_sha256,
    replay_outcome_fingerprint,
    training_outcome_fingerprint,
)


def derive_replayable_phases(
    plan: dict[str, Any],
    closure: set[str],
    refit_completed: bool,
    bundle: dict[str, Any],
    portable_caches: dict[str, Any] | None,
    label: str,
) -> list[str]:
    """Derive the honest replayable phases from plan/manifests/bundle state.

    Retained inference state is required only for a ``stateful`` or
    ``emits_artifacts`` node (``ArtifactPolicy::ReplayRequired`` alone does NOT
    imply retained state, and ``fit_scope`` is never consulted). A completed
    refit exposes forward inference (PREDICT then EXPLAIN, canonical order) only
    when every closure node supports the phase via its ControllerManifest and
    every state-retaining closure node has a retained refit artifact; it never
    re-advertises REFIT. A skipped refit exposes exactly REFIT when every closure
    node supports REFIT and every in-closure ``requires_oof`` edge is backed by a
    bundle requirement, a cache record and a portable payload. ``[]`` is a valid,
    honest "no replay mode" answer. Support/capabilities are read from the
    manifests, not from the (independently verified) node-plan copies.
    """

    node_plans = plan["node_plans"]
    manifests = plan["controller_manifests"]
    graph = plan["graph_plan"]["graph"]

    def manifest_for(node_id: str) -> dict[str, Any]:
        return manifests[node_plans[node_id]["controller_id"]]

    def all_support(phase: str) -> bool:
        return all(
            phase in manifest_for(node_id)["supported_phases"] for node_id in closure
        )

    artifact_nodes = {record["node_id"] for record in bundle.get("refit_artifacts", [])}
    inference_state_present = all(
        (
            "stateful" not in manifest_for(node_id)["capabilities"]
            and "emits_artifacts" not in manifest_for(node_id)["capabilities"]
        )
        or node_id in artifact_nodes
        for node_id in closure
    )

    requirement_keys = {
        bundle_prediction_requirement_key(
            requirement["producer_node"],
            requirement["source_port"],
            requirement["consumer_node"],
            requirement["target_port"],
        )
        for requirement in bundle.get("prediction_requirements", [])
    }
    cache_keys = {
        record["requirement_key"] for record in bundle.get("prediction_caches", [])
    }
    payload_keys: set[str] = set()
    if portable_caches is not None:
        payload_keys = {
            payload["requirement_key"] for payload in portable_caches.get("caches", [])
        }
    oof_self_contained = True
    for edge in graph.get("edges", []):
        if edge["contract"].get("requires_oof") is not True:
            continue
        source = edge["source"]["node_id"]
        target = edge["target"]["node_id"]
        if source not in closure or target not in closure:
            continue
        key = bundle_prediction_requirement_key(
            source,
            edge["source"]["port_name"],
            target,
            edge["target"]["port_name"],
        )
        if not (key in requirement_keys and key in cache_keys and key in payload_keys):
            oof_self_contained = False

    phases: list[str] = []
    if refit_completed:
        if all_support("PREDICT") and inference_state_present:
            phases.append("PREDICT")
        if all_support("EXPLAIN") and inference_state_present:
            phases.append("EXPLAIN")
    elif all_support("REFIT") and oof_self_contained:
        phases.append("REFIT")
    return phases


def bundle_prediction_requirement_key(
    producer_node: str,
    source_port: str,
    consumer_node: str,
    target_port: str,
) -> str:
    """Mirror ``bundle::bundle_prediction_requirement_key`` exactly."""

    return f"{producer_node}.{source_port}->{consumer_node}.{target_port}"


def selected_variant_parameter_patches(
    variant: dict[str, Any], label: str
) -> list[dict[str, Any]]:
    """Materialize the selected variant's operator overrides as leaf patches."""

    choices = variant.get("choices")
    require(isinstance(choices, dict), f"{label}.choices must be an object")
    patches: list[dict[str, Any]] = []

    def append_leaves(node_id: str, value: Any, path: list[str]) -> None:
        if isinstance(value, dict):
            for key in sorted(value):
                require_non_empty_string(key, f"{label} parameter override key")
                append_leaves(node_id, value[key], [*path, key])
            return
        require(bool(path), f"{label} parameter override must contain a leaf value")
        validate_strict_json_value(value, f"{label} parameter override value")
        patches.append(
            {
                "schema_version": 1,
                "node_id": node_id,
                "namespace": "operator",
                "path": path,
                "value": value,
            }
        )

    for choice_name in sorted(choices):
        choice = choices[choice_name]
        require(
            isinstance(choice, dict),
            f"{label}.choices[{choice_name}] must be an object",
        )
        overrides = choice.get("param_overrides")
        require(
            isinstance(overrides, list),
            f"{label}.choices[{choice_name}].param_overrides must be an array",
        )
        for index, override in enumerate(overrides):
            override_label = f"{label}.choices[{choice_name}].param_overrides[{index}]"
            require(isinstance(override, dict), f"{override_label} must be an object")
            node_id = override.get("node_id")
            require_identifier(node_id, f"{override_label}.node_id")
            params = override.get("params")
            require(
                isinstance(params, dict), f"{override_label}.params must be an object"
            )
            append_leaves(node_id, params, [])

    patches.sort(
        key=lambda patch: (patch["node_id"], patch["namespace"], patch["path"])
    )
    keys = [
        (patch["node_id"], patch["namespace"], tuple(patch["path"]))
        for patch in patches
    ]
    require(
        len(set(keys)) == len(keys),
        f"{label} selected parameter overrides contain duplicate leaf paths",
    )
    return patches


def expected_fitting_influence_kinds(
    plan: dict[str, Any], closure: set[str], label: str
) -> dict[str, str]:
    """Map every FIT_CV node in the predictor closure to its influence kind."""

    nodes = execution_plan_graph_nodes(plan, label)
    node_plans = plan["node_plans"]
    oof_consumers = {
        edge["target"]["node_id"]
        for edge in plan["graph_plan"]["graph"]["edges"]
        if edge["contract"].get("requires_oof") is True
    }
    expected: dict[str, str] = {}
    for node_id in closure:
        supported_phases = node_plans[node_id].get("supported_phases")
        require(
            isinstance(supported_phases, list),
            f"{label}.node_plans[{node_id}].supported_phases must be an array",
        )
        if "FIT_CV" not in supported_phases:
            continue
        if node_plans[node_id].get("fit_scope") in {"stateless", "inference_only"}:
            continue
        if node_id in oof_consumers or "trains_aggregation" in node_plans[node_id].get(
            "controller_capabilities", []
        ):
            expected[node_id] = "trained_meta_aggregation"
        elif nodes[node_id].get("kind") == "model":
            expected[node_id] = "model_fit"
        elif nodes[node_id].get("kind") == "tuner":
            expected[node_id] = "hpo_selection"
        else:
            expected[node_id] = "transform_fit"
    return expected


def validate_training_influence_against_plan(
    influence: dict[str, Any],
    plan: dict[str, Any],
    closure: set[str],
    label: str,
) -> None:
    nodes = execution_plan_graph_nodes(plan, label)
    node_plans = plan.get("node_plans")
    require(isinstance(node_plans, dict), f"{label}.node_plans must be an object")
    actual_fit_entries: dict[str, list[str]] = {}
    for index, entry in enumerate(influence["entries"]):
        node_id = entry["node_id"]
        if node_id is None:
            continue
        entry_label = f"{label}.training_influence.entries[{index}]"
        require(
            node_id in nodes, f"{entry_label}.node_id `{node_id}` is absent from graph"
        )
        require(
            node_id in node_plans,
            f"{entry_label}.node_id `{node_id}` has no executable node plan",
        )
        require(
            node_id in closure,
            f"{entry_label}.node_id `{node_id}` is outside the predictor closure",
        )
        if entry["kind"] in {
            "transform_fit",
            "model_fit",
            "hpo_selection",
            "trained_meta_aggregation",
        }:
            actual_fit_entries.setdefault(node_id, []).append(entry["kind"])

    expected = expected_fitting_influence_kinds(plan, closure, label)
    require(
        set(actual_fit_entries) == set(expected),
        f"{label}.training_influence fitting nodes do not exactly match predictor closure",
    )
    for node_id, expected_kind in expected.items():
        kinds = actual_fit_entries[node_id]
        require(
            bool(kinds) and all(kind == expected_kind for kind in kinds),
            f"{label}.training_influence node `{node_id}` entries must all have "
            f"expected kind `{expected_kind}`",
        )


def validate_target_domain(value: Any, label: str) -> dict[str, Any]:
    domain = require_exact_keys(value, {
        "schema_version", "recipe_fingerprint", "state_json", "state_fingerprint",
        "fit_sample_ids", "class_labels",
    }, set(), label)
    require(domain["schema_version"] == 1, f"{label} unsupported domain version")
    for key in ("recipe_fingerprint", "state_fingerprint"):
        require_sha256(domain[key], f"{label}.{key}")
        require(domain[key] == domain[key].lower(), f"{label}.{key} must be lowercase")
    state = domain["state_json"]
    require(isinstance(state, str) and len(state.encode("utf-8")) <= 1_048_576,
            f"{label} fitted state must be bounded UTF-8 JSON")
    parsed = json.loads(state, object_pairs_hook=lambda pairs: reject_duplicate_members(pairs, label),
                        parse_constant=reject_nonstandard_json_constant)
    require(isinstance(parsed, dict) and not contains_runtime_handle(parsed),
            f"{label} fitted state must be a handle-free object")
    validate_strict_json_value(parsed, label)
    require(hashlib.sha256(state.encode("utf-8")).hexdigest() == domain["state_fingerprint"],
            f"{label} fitted-state hash mismatch")
    ids = domain["fit_sample_ids"]
    require(isinstance(ids, list) and bool(ids) and ids == sorted(set(ids)),
            f"{label} training identities must be sorted and unique")
    for sample_id in ids:
        require_data_name(sample_id, f"{label}.fit_sample_ids")
    classes = domain["class_labels"]
    require(isinstance(classes, list) and len(classes) >= 2
            and all(not isinstance(member, bool) and member == index for index, member in enumerate(classes)),
            f"{label} requires a fixed ordinal class vocabulary")
    return domain


def validate_target_domain_outcome(outcome: dict[str, Any], label: str) -> None:
    policy = outcome["effective_plan"]["graph_plan"]["graph"].get("metadata", {}).get("target_domain_policy")
    if policy is None:
        require(not any(report.get("target_domain") for report in outcome["score_set"]["reports"])
                and not any(record.get("target_domain") for record in outcome["lineage"]),
                f"{label} undeclared target domains")
        return
    require_exact_keys(policy, {"schema_version", "mode", "node_id", "recipe_fingerprint", "class_labels"}, set(), label)
    require(policy["schema_version"] == 1 and policy["mode"] == "fold_local_macro", f"{label} invalid domain policy")
    plan = outcome["effective_plan"]
    folds = plan["fold_set"]
    require(folds and folds.get("partition_mode", "partition") == "partition" and len(folds["folds"]) >= 2,
            f"{label} domains require partition KFold")
    require(outcome["refit"]["requested"] and outcome["refit"]["strategy"] == "refit_one",
            f"{label} domains require refit_one")
    for key in ("oof_averages", "variant_oof_averages", "ensemble_averages"):
        require(not outcome.get(key), f"{label} cannot combine predictions across target domains")
    domains_by_fold = {}
    for variant in plan["variants"]:
        reports = [report for report in outcome["score_set"]["reports"]
                   if report.get("variant_id") == variant["variant_id"] and report["partition"] == "validation"]
        members = {report["fold_id"]: report for report in reports if report.get("fold_id") != "macro"}
        macro = [report for report in reports if report.get("fold_id") == "macro"]
        require(len(reports) == len(folds["folds"]) + 1 and len(macro) == 1
                and set(members) == {fold["fold_id"] for fold in folds["folds"]},
                f"{label} exact macro fold coverage required")
        for fold in folds["folds"]:
            report = members[fold["fold_id"]]
            domain = validate_target_domain(report.get("target_domain"), label)
            previous = domains_by_fold.setdefault(fold["fold_id"], domain)
            require(previous == domain, f"{label} candidate target domains differ within the same fold")
            require(report["producer_node"] == policy["node_id"] and report["target_width"] == 1
                    and report["row_count"] == len(fold["validation_sample_ids"])
                    and set(domain["fit_sample_ids"]) == set(fold["train_sample_ids"])
                    and domain["recipe_fingerprint"] == policy["recipe_fingerprint"]
                    and domain["class_labels"] == policy["class_labels"], f"{label} fold domain scope differs")
        expected = {metric: sum(members[key]["metrics"][metric] for key in sorted(members)) / len(members)
                    for metric in ("accuracy", "balanced_accuracy", "f1")}
        require(macro[0]["metrics"] == expected and not macro[0].get("target_domain"),
                f"{label} macro must exactly reduce native fold scores")


def validate_portable_lineage_record(
    value: Any,
    label: str,
    *,
    run_id: str,
    allowed_phases: set[str],
) -> dict[str, Any]:
    fields = {
        "record_id",
        "run_id",
        "node_id",
        "phase",
        "controller_id",
        "controller_version",
        "variant_id",
        "fold_id",
        "branch_path",
        "input_lineage",
        "artifact_refs",
        "params_fingerprint",
        "data_model_shape_fingerprint",
        "aggregation_policy_fingerprint",
        "seed",
        "unsafe_flags",
        "metrics",
    }
    record = require_exact_keys(value, fields, {"target_domain"}, label)
    if record.get("target_domain") is not None:
        validate_target_domain(record["target_domain"], f"{label}.target_domain")
    for field in ("record_id", "run_id", "node_id", "controller_id"):
        require_identifier(record[field], f"{label}.{field}")
    require(record["run_id"] == run_id, f"{label}.run_id does not match outcome")
    require(record["phase"] in allowed_phases, f"{label}.phase is invalid for outcome")
    require_non_empty_string(
        record["controller_version"], f"{label}.controller_version"
    )
    require_optional_identifier(record["variant_id"], f"{label}.variant_id")
    require_optional_identifier(record["fold_id"], f"{label}.fold_id")
    require_sha256(record["params_fingerprint"], f"{label}.params_fingerprint")
    for field in ("data_model_shape_fingerprint", "aggregation_policy_fingerprint"):
        if record[field] is not None:
            require_sha256(record[field], f"{label}.{field}")
    if record["seed"] is not None:
        require_non_negative_int(record["seed"], f"{label}.seed")
        require(
            record["seed"] <= CONFORMAL_INT_MAX,
            f"{label}.seed exceeds the native u64 maximum",
        )
    for field in ("branch_path", "input_lineage"):
        members = record[field]
        require(isinstance(members, list), f"{label}.{field} must be an array")
        for index, member in enumerate(members):
            require_identifier(member, f"{label}.{field}[{index}]")
    validate_ordered_unique_strings(
        record["unsafe_flags"], f"{label}.unsafe_flags", require_non_empty=False
    )
    validate_metadata_object(record["metrics"], f"{label}.metrics")
    artifacts = record["artifact_refs"]
    require(isinstance(artifacts, list), f"{label}.artifact_refs must be an array")
    artifact_ids: set[str] = set()
    for index, artifact in enumerate(artifacts):
        artifact_label = f"{label}.artifact_refs[{index}]"
        require(isinstance(artifact, dict), f"{artifact_label} must be an object")
        for field in ("id", "controller_id"):
            require_identifier(artifact.get(field), f"{artifact_label}.{field}")
        require_non_empty_string(artifact.get("kind"), f"{artifact_label}.kind")
        require(
            artifact["id"] not in artifact_ids, f"{artifact_label}.id is duplicated"
        )
        artifact_ids.add(artifact["id"])
        if artifact.get("content_fingerprint") is not None:
            require_sha256(
                artifact["content_fingerprint"],
                f"{artifact_label}.content_fingerprint",
            )
        require_optional_non_empty_string(
            artifact.get("plugin"), f"{artifact_label}.plugin"
        )
        require_optional_non_empty_string(
            artifact.get("plugin_version"), f"{artifact_label}.plugin_version"
        )
        require(
            artifact.get("plugin_version") is None
            or artifact.get("plugin") is not None,
            f"{artifact_label}.plugin_version requires plugin",
        )
    return record


def validate_training_lineage_against_plan(
    records: list[dict[str, Any]],
    plan: dict[str, Any],
    predictor_closure: set[str],
    bundle: dict[str, Any],
    *,
    refit_requested: bool,
    label: str,
) -> None:
    """Require phase-complete, cross-linked lineage for the predictor closure."""

    node_plans = plan["node_plans"]
    record_ids = [record["record_id"] for record in records]
    require(
        record_ids == sorted(record_ids), f"{label}.lineage must be sorted by record_id"
    )
    require(
        len(set(record_ids)) == len(record_ids),
        f"{label}.lineage record_id is duplicated",
    )
    records_by_id = {record["record_id"]: record for record in records}
    records_by_coordinate: dict[tuple[str, str | None, str], dict[str, Any]] = {}

    for index, record in enumerate(records):
        record_label = f"{label}.lineage[{index}]"
        node_id = record["node_id"]
        require(
            node_id in predictor_closure,
            f"{record_label}.node_id is outside the predictor closure",
        )
        node_plan = node_plans[node_id]
        require(
            record["controller_id"] == node_plan["controller_id"],
            f"{record_label}.controller_id does not match node plan",
        )
        require(
            record["controller_version"] == node_plan["controller_version"],
            f"{record_label}.controller_version does not match node plan",
        )
        require(
            record["params_fingerprint"] == node_plan["params_fingerprint"],
            f"{record_label}.params_fingerprint does not match node plan",
        )
        coordinate = (record["phase"], record["fold_id"], node_id)
        require(
            coordinate not in records_by_coordinate,
            f"{record_label} duplicates phase/fold/node lineage",
        )
        records_by_coordinate[coordinate] = record
        for input_record_id in record["input_lineage"]:
            require(
                input_record_id in records_by_id,
                f"{record_label}.input_lineage references unknown record "
                f"`{input_record_id}`",
            )

    fold_set = plan.get("fold_set")
    require(isinstance(fold_set, dict), f"{label} FIT_CV lineage requires a fold_set")
    fold_ids = [fold["fold_id"] for fold in fold_set["folds"]]
    fit_nodes = {
        node_id
        for node_id in predictor_closure
        if "FIT_CV" in node_plans[node_id].get("supported_phases", [])
    }
    expected_fit_coordinates = {
        ("FIT_CV", fold_id, node_id) for node_id in fit_nodes for fold_id in fold_ids
    }
    actual_fit_coordinates = {
        coordinate for coordinate in records_by_coordinate if coordinate[0] == "FIT_CV"
    }
    require(
        actual_fit_coordinates == expected_fit_coordinates,
        f"{label}.lineage FIT_CV records do not exactly cover every "
        "predictor-closure node/fold",
    )

    refit_nodes = {
        node_id
        for node_id in predictor_closure
        if "REFIT" in node_plans[node_id].get("supported_phases", [])
    }
    expected_refit_coordinates = (
        {("REFIT", None, node_id) for node_id in refit_nodes}
        if refit_requested
        else set()
    )
    actual_refit_coordinates = {
        coordinate for coordinate in records_by_coordinate if coordinate[0] == "REFIT"
    }
    require(
        actual_refit_coordinates == expected_refit_coordinates,
        f"{label}.lineage REFIT records do not exactly match the predictor closure",
    )

    bundle_artifacts_by_node: dict[str, list[dict[str, Any]]] = {}
    for artifact_record in bundle["refit_artifacts"]:
        bundle_artifacts_by_node.setdefault(artifact_record["node_id"], []).append(
            artifact_record["artifact"]
        )
    for artifacts in bundle_artifacts_by_node.values():
        artifacts.sort(key=lambda artifact: artifact["id"])

    for coordinate, record in records_by_coordinate.items():
        phase, fold_id, node_id = coordinate
        record_label = f"{label}.lineage[{record['record_id']}]"
        node_plan = node_plans[node_id]
        if phase == "FIT_CV":
            require(fold_id is not None, f"{record_label}.fold_id must be non-null")
            require(
                not record["artifact_refs"],
                f"{record_label} FIT_CV lineage cannot persist refit artifacts",
            )
        elif phase == "REFIT":
            require(fold_id is None, f"{record_label}.fold_id must be null")
            expected_artifacts = bundle_artifacts_by_node.get(node_id, [])
            actual_artifacts = sorted(
                record["artifact_refs"], key=lambda artifact: artifact["id"]
            )
            require(
                actual_artifacts == expected_artifacts,
                f"{record_label}.artifact_refs do not exactly match execution bundle",
            )

        if phase not in {"FIT_CV", "REFIT"}:
            continue
        expected_input_lineage = sorted(
            records_by_coordinate[(phase, fold_id, input_node)]["record_id"]
            for input_node in node_plan["input_nodes"]
            if phase in node_plans[input_node].get("supported_phases", [])
        )
        require(
            record["input_lineage"] == expected_input_lineage,
            f"{record_label}.input_lineage does not exactly match upstream "
            "phase/fold lineage",
        )


def contains_runtime_handle(value: Any) -> bool:
    if isinstance(value, list):
        return any(contains_runtime_handle(member) for member in value)
    if not isinstance(value, dict):
        return False
    for key in value:
        lowered = key.lower()
        if (
            lowered == "handle"
            or lowered.endswith("_handle")
            or lowered.endswith("_handles")
        ):
            return True
    return any(contains_runtime_handle(member) for member in value.values())


def validate_prediction_unit_ids(
    value: Any,
    expected_level: str,
    label: str,
) -> list[dict[str, str]]:
    require(isinstance(value, list), f"{label} must be an array")
    keys: list[tuple[str, str]] = []
    normalized: list[dict[str, str]] = []
    for index, unit in enumerate(value):
        unit_label = f"{label}[{index}]"
        unit = require_exact_keys(unit, {"level", "id"}, set(), unit_label)
        require(unit["level"] == expected_level, f"{unit_label}.level is inconsistent")
        require_data_name(unit["id"], f"{unit_label}.id")
        keys.append((unit["level"], unit["id"]))
        normalized.append({"level": unit["level"], "id": unit["id"]})
    require(len(set(keys)) == len(keys), f"{label} contains duplicate units")
    return normalized


def validate_bundle_prediction_requirement(value: Any, label: str) -> dict[str, Any]:
    requirement = require_exact_keys(
        value,
        {
            "producer_node",
            "source_port",
            "consumer_node",
            "target_port",
            "partition",
            "fold_ids",
            "sample_ids",
            "prediction_width",
            "target_names",
        },
        {"prediction_level", "unit_ids"},
        label,
    )
    for field in ("producer_node", "consumer_node"):
        require_identifier(requirement[field], f"{label}.{field}")
    for field in ("source_port", "target_port"):
        require_non_empty_string(requirement[field], f"{label}.{field}")
    require(
        requirement["partition"] == "validation",
        f"{label}.partition must be validation",
    )
    level = requirement.get("prediction_level", "sample")
    require(level in PREDICTION_LEVELS, f"{label}.prediction_level is invalid")
    require(level != "observation", f"{label} cannot cache observation predictions")
    fold_ids = validate_ordered_unique_identifiers(
        requirement["fold_ids"], f"{label}.fold_ids", require_non_empty=False
    )
    samples = validate_ordered_unique_identifiers(
        requirement["sample_ids"],
        f"{label}.sample_ids",
        require_non_empty=level == "sample",
    )
    units = validate_prediction_unit_ids(
        requirement.get("unit_ids", []), level, f"{label}.unit_ids"
    )
    if level == "sample":
        expected_units = [{"level": "sample", "id": sample_id} for sample_id in samples]
        require(
            not units or units == expected_units,
            f"{label}.unit_ids do not match sample_ids",
        )
    else:
        require(
            not samples, f"{label}.sample_ids must be empty for {level} predictions"
        )
        require(
            bool(units), f"{label}.unit_ids must be non-empty for {level} predictions"
        )
    require_positive_int(requirement["prediction_width"], f"{label}.prediction_width")
    targets = validate_ordered_unique_strings(
        requirement["target_names"], f"{label}.target_names", require_non_empty=True
    )
    require(
        len(targets) == requirement["prediction_width"],
        f"{label}.target_names length does not match prediction_width",
    )
    normalized = dict(requirement)
    normalized["prediction_level"] = level
    normalized["unit_ids"] = units
    normalized["fold_ids"] = fold_ids
    normalized["sample_ids"] = samples
    normalized["requirement_key"] = (
        f"{requirement['producer_node']}.{requirement['source_port']}"
        f"->{requirement['consumer_node']}.{requirement['target_port']}"
    )
    return normalized


def validate_prediction_cache_block_record(value: Any, label: str) -> dict[str, Any]:
    block = require_exact_keys(
        value,
        {"prediction_id", "fold_id", "row_count", "sample_ids", "content_fingerprint"},
        {"prediction_level", "unit_ids"},
        label,
    )
    require_optional_non_empty_string(block["prediction_id"], f"{label}.prediction_id")
    require_optional_identifier(block["fold_id"], f"{label}.fold_id")
    level = block.get("prediction_level", "sample")
    require(level in PREDICTION_LEVELS, f"{label}.prediction_level is invalid")
    require(level != "observation", f"{label} cannot cache observation predictions")
    require_positive_int(block["row_count"], f"{label}.row_count")
    samples = validate_ordered_unique_identifiers(
        block["sample_ids"],
        f"{label}.sample_ids",
        require_non_empty=level == "sample",
    )
    units = validate_prediction_unit_ids(
        block.get("unit_ids", []), level, f"{label}.unit_ids"
    )
    if level == "sample":
        expected_units = [{"level": "sample", "id": sample_id} for sample_id in samples]
        require(
            not units or units == expected_units,
            f"{label}.unit_ids do not match sample_ids",
        )
        require(
            block["row_count"] == len(samples),
            f"{label}.row_count does not match samples",
        )
    else:
        require(
            not samples, f"{label}.sample_ids must be empty for {level} predictions"
        )
        require(
            block["row_count"] == len(units), f"{label}.row_count does not match units"
        )
    require_sha256(block["content_fingerprint"], f"{label}.content_fingerprint")
    normalized = dict(block)
    normalized["prediction_level"] = level
    normalized["unit_ids"] = units
    normalized["sample_ids"] = samples
    return normalized


def validate_bundle_prediction_cache_record(value: Any, label: str) -> dict[str, Any]:
    cache = require_exact_keys(
        value,
        {
            "requirement_key",
            "cache_id",
            "format",
            "partition",
            "fold_ids",
            "sample_ids",
            "prediction_width",
            "target_names",
            "block_count",
            "row_count",
            "content_fingerprint",
            "blocks",
        },
        {"prediction_level", "unit_ids"},
        label,
    )
    for field in ("requirement_key", "cache_id"):
        require_non_empty_string(cache[field], f"{label}.{field}")
    require(
        cache["format"] == "dag-ml-json-prediction-blocks-v1",
        f"{label}.format is unsupported",
    )
    require(cache["partition"] == "validation", f"{label}.partition must be validation")
    level = cache.get("prediction_level", "sample")
    require(level in PREDICTION_LEVELS, f"{label}.prediction_level is invalid")
    require(level != "observation", f"{label} cannot cache observation predictions")
    fold_ids = validate_ordered_unique_identifiers(
        cache["fold_ids"], f"{label}.fold_ids", require_non_empty=False
    )
    samples = validate_ordered_unique_identifiers(
        cache["sample_ids"], f"{label}.sample_ids", require_non_empty=level == "sample"
    )
    units = validate_prediction_unit_ids(
        cache.get("unit_ids", []), level, f"{label}.unit_ids"
    )
    if level == "sample":
        expected_units = [{"level": "sample", "id": sample_id} for sample_id in samples]
        require(
            not units or units == expected_units,
            f"{label}.unit_ids do not match sample_ids",
        )
        require(
            cache["row_count"] == len(samples),
            f"{label}.row_count does not match samples",
        )
    else:
        require(
            not samples, f"{label}.sample_ids must be empty for {level} predictions"
        )
        require(
            cache["row_count"] == len(units), f"{label}.row_count does not match units"
        )
    require_positive_int(cache["prediction_width"], f"{label}.prediction_width")
    targets = validate_ordered_unique_strings(
        cache["target_names"], f"{label}.target_names", require_non_empty=True
    )
    require(
        len(targets) == cache["prediction_width"],
        f"{label}.target_names length does not match prediction_width",
    )
    blocks = cache["blocks"]
    require(
        isinstance(blocks, list) and bool(blocks), f"{label}.blocks must be non-empty"
    )
    validated_blocks = [
        validate_prediction_cache_block_record(block, f"{label}.blocks[{index}]")
        for index, block in enumerate(blocks)
    ]
    require_positive_int(cache["block_count"], f"{label}.block_count")
    require(
        cache["block_count"] == len(blocks),
        f"{label}.block_count does not match blocks",
    )
    require_positive_int(cache["row_count"], f"{label}.row_count")
    require(
        cache["row_count"] == sum(block["row_count"] for block in validated_blocks),
        f"{label}.row_count does not match block records",
    )
    if level == "sample":
        block_samples = [
            sample for block in validated_blocks for sample in block["sample_ids"]
        ]
        require(
            len(set(block_samples)) == len(block_samples),
            f"{label}.blocks duplicate samples",
        )
        require(
            set(block_samples) == set(samples),
            f"{label}.blocks do not cover sample_ids",
        )
    else:
        block_units = [
            (unit["level"], unit["id"])
            for block in validated_blocks
            for unit in block["unit_ids"]
        ]
        require(
            len(set(block_units)) == len(block_units), f"{label}.blocks duplicate units"
        )
        require(
            set(block_units) == {(unit["level"], unit["id"]) for unit in units},
            f"{label}.blocks do not cover unit_ids",
        )
    require_sha256(cache["content_fingerprint"], f"{label}.content_fingerprint")
    normalized = dict(cache)
    normalized["prediction_level"] = level
    normalized["unit_ids"] = units
    normalized["sample_ids"] = samples
    normalized["fold_ids"] = fold_ids
    normalized["validated_blocks"] = validated_blocks
    return normalized


def validate_cache_prediction_block(value: Any, label: str) -> dict[str, Any]:
    block = require_exact_keys(
        value,
        {"producer_node", "partition", "fold_id", "sample_ids", "values"},
        {"prediction_id", "target_names"},
        label,
    )
    require_optional_non_empty_string(
        block.get("prediction_id"), f"{label}.prediction_id"
    )
    require_identifier(block["producer_node"], f"{label}.producer_node")
    require(block["partition"] == "validation", f"{label}.partition must be validation")
    require_optional_identifier(block["fold_id"], f"{label}.fold_id")
    samples = validate_ordered_unique_identifiers(
        block["sample_ids"], f"{label}.sample_ids", require_non_empty=True
    )
    values = block["values"]
    require(
        isinstance(values, list) and bool(values), f"{label}.values must be non-empty"
    )
    width = len(values[0]) if isinstance(values[0], list) else 0
    require(width > 0, f"{label}.values must have positive width")
    validate_prediction_matrix(values, len(samples), width, f"{label}.values")
    targets = block.get("target_names", [])
    validate_ordered_unique_strings(
        targets, f"{label}.target_names", require_non_empty=False
    )
    require(
        not targets or len(targets) == width, f"{label}.target_names width mismatch"
    )
    canonical = _norm_prediction_block(
        {
            "prediction_id": block.get("prediction_id"),
            "producer_node": block["producer_node"],
            "partition": block["partition"],
            "fold_id": block["fold_id"],
            "sample_ids": samples,
            "values": values,
            "target_names": targets,
        }
    )
    return {
        "canonical": canonical,
        "fold_id": block["fold_id"],
        "producer_node": block["producer_node"],
        "sample_ids": samples,
        "row_count": len(samples),
        "width": width,
        "target_names": targets or [f"p{index}" for index in range(width)],
    }


def validate_cache_aggregated_block(value: Any, label: str) -> dict[str, Any]:
    block = require_exact_keys(
        value,
        {"producer_node", "partition", "fold_id", "level", "unit_ids", "values"},
        {"prediction_id", "target_names"},
        label,
    )
    require_optional_non_empty_string(
        block.get("prediction_id"), f"{label}.prediction_id"
    )
    require_identifier(block["producer_node"], f"{label}.producer_node")
    require(block["partition"] == "validation", f"{label}.partition must be validation")
    require_optional_identifier(block["fold_id"], f"{label}.fold_id")
    level = block["level"]
    require(level in {"target", "group"}, f"{label}.level must be target or group")
    units = validate_prediction_unit_ids(block["unit_ids"], level, f"{label}.unit_ids")
    require(bool(units), f"{label}.unit_ids must be non-empty")
    values = block["values"]
    require(
        isinstance(values, list) and bool(values), f"{label}.values must be non-empty"
    )
    width = len(values[0]) if isinstance(values[0], list) else 0
    require(width > 0, f"{label}.values must have positive width")
    validate_prediction_matrix(values, len(units), width, f"{label}.values")
    targets = block.get("target_names", [])
    validate_ordered_unique_strings(
        targets, f"{label}.target_names", require_non_empty=False
    )
    require(
        not targets or len(targets) == width, f"{label}.target_names width mismatch"
    )
    canonical = _norm_aggregated_prediction_block(
        {
            "prediction_id": block.get("prediction_id"),
            "producer_node": block["producer_node"],
            "partition": block["partition"],
            "fold_id": block["fold_id"],
            "level": level,
            "unit_ids": units,
            "values": values,
            "target_names": targets,
        }
    )
    return {
        "canonical": canonical,
        "fold_id": block["fold_id"],
        "producer_node": block["producer_node"],
        "unit_ids": units,
        "row_count": len(units),
        "width": width,
        "target_names": targets or [f"p{index}" for index in range(width)],
    }


def validate_prediction_cache_payload(value: Any, label: str) -> dict[str, Any]:
    payload = require_exact_keys(
        value,
        {
            "requirement_key",
            "cache_id",
            "format",
            "partition",
            "block_count",
            "row_count",
            "content_fingerprint",
        },
        {"prediction_level", "blocks", "aggregated_blocks"},
        label,
    )
    for field in ("requirement_key", "cache_id"):
        require_non_empty_string(payload[field], f"{label}.{field}")
    require(
        payload["format"] == "dag-ml-json-prediction-blocks-v1",
        f"{label}.format is unsupported",
    )
    require(
        payload["partition"] == "validation", f"{label}.partition must be validation"
    )
    level = payload.get("prediction_level", "sample")
    require(level in PREDICTION_LEVELS, f"{label}.prediction_level is invalid")
    require(level != "observation", f"{label} cannot cache observation predictions")
    blocks = payload.get("blocks", [])
    aggregated = payload.get("aggregated_blocks", [])
    require(isinstance(blocks, list), f"{label}.blocks must be an array")
    require(isinstance(aggregated, list), f"{label}.aggregated_blocks must be an array")
    if level == "sample":
        require(
            bool(blocks) and not aggregated, f"{label} sample cache block kind mismatch"
        )
        validated = [
            validate_cache_prediction_block(block, f"{label}.blocks[{index}]")
            for index, block in enumerate(blocks)
        ]
    else:
        require(
            not blocks and bool(aggregated),
            f"{label} aggregated cache block kind mismatch",
        )
        validated = [
            validate_cache_aggregated_block(
                block, f"{label}.aggregated_blocks[{index}]"
            )
            for index, block in enumerate(aggregated)
        ]
        require(
            all(block["canonical"]["level"] == level for block in validated),
            f"{label} aggregated block level mismatch",
        )
    require_positive_int(payload["block_count"], f"{label}.block_count")
    require(payload["block_count"] == len(validated), f"{label}.block_count mismatch")
    require_positive_int(payload["row_count"], f"{label}.row_count")
    require(
        payload["row_count"] == sum(block["row_count"] for block in validated),
        f"{label}.row_count mismatch",
    )
    canonical_blocks = [block["canonical"] for block in validated]
    require_sha256(payload["content_fingerprint"], f"{label}.content_fingerprint")
    require(
        payload["content_fingerprint"] == _serde_sha256(canonical_blocks),
        f"{label}.content_fingerprint does not match blocks",
    )
    normalized = dict(payload)
    normalized["prediction_level"] = level
    normalized["blocks"] = blocks
    normalized["aggregated_blocks"] = aggregated
    normalized["validated_blocks"] = validated
    return normalized


def validate_portable_prediction_caches(
    value: Any,
    bundle: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    payload_set = require_exact_keys(
        value, {"bundle_id", "schema_version", "caches"}, set(), label
    )
    require_identifier(payload_set["bundle_id"], f"{label}.bundle_id")
    require_version_one(payload_set["schema_version"], label)
    require(
        payload_set["bundle_id"] == bundle["bundle_id"], f"{label}.bundle_id mismatch"
    )
    caches = payload_set["caches"]
    require(isinstance(caches, list), f"{label}.caches must be an array")
    payloads = [
        validate_prediction_cache_payload(payload, f"{label}.caches[{index}]")
        for index, payload in enumerate(caches)
    ]
    payload_keys = [payload["requirement_key"] for payload in payloads]
    cache_ids = [payload["cache_id"] for payload in payloads]
    require(
        len(set(payload_keys)) == len(payload_keys),
        f"{label} duplicate requirement keys",
    )
    require(len(set(cache_ids)) == len(cache_ids), f"{label} duplicate cache ids")
    records = [
        validate_bundle_prediction_cache_record(
            record, f"{label}.bundle_cache[{index}]"
        )
        for index, record in enumerate(bundle["prediction_caches"])
    ]
    records_by_key = {record["requirement_key"]: record for record in records}
    requirements = [
        validate_bundle_prediction_requirement(
            requirement, f"{label}.bundle_requirement[{index}]"
        )
        for index, requirement in enumerate(bundle["prediction_requirements"])
    ]
    requirements_by_key = {
        requirement["requirement_key"]: requirement for requirement in requirements
    }
    require(
        len(requirements_by_key) == len(requirements),
        f"{label} execution bundle has duplicate prediction requirements",
    )
    require(
        set(records_by_key) == set(requirements_by_key),
        f"{label} cache records do not exactly cover prediction requirements",
    )
    for requirement_key, record in records_by_key.items():
        requirement = requirements_by_key[requirement_key]
        for field in (
            "partition",
            "prediction_level",
            "fold_ids",
            "unit_ids",
            "sample_ids",
            "prediction_width",
            "target_names",
        ):
            require(
                record[field] == requirement[field],
                f"{label} cache record {field} does not match its requirement",
            )
    require(
        set(payload_keys) == set(records_by_key),
        f"{label}.caches do not exactly match execution bundle cache records",
    )
    for index, payload in enumerate(payloads):
        payload_label = f"{label}.caches[{index}]"
        record = records_by_key[payload["requirement_key"]]
        for field in (
            "cache_id",
            "format",
            "partition",
            "prediction_level",
            "block_count",
            "row_count",
            "content_fingerprint",
        ):
            require(
                payload[field] == record[field],
                f"{payload_label}.{field} mismatches cache record",
            )
        derived_records: list[dict[str, Any]] = []
        for block in payload["validated_blocks"]:
            canonical = block["canonical"]
            derived: dict[str, Any] = {
                "prediction_id": canonical["prediction_id"],
                "fold_id": canonical["fold_id"],
                "prediction_level": payload["prediction_level"],
                "row_count": block["row_count"],
                "unit_ids": canonical.get("unit_ids", []),
                "sample_ids": canonical.get("sample_ids", []),
                "content_fingerprint": _serde_sha256(canonical),
            }
            derived_records.append(derived)
        require(
            len(derived_records) == len(record["validated_blocks"]),
            f"{payload_label}.blocks do not match cache record",
        )
        for block_index, (derived, expected) in enumerate(
            zip(derived_records, record["validated_blocks"])
        ):
            for field in (
                "prediction_id",
                "fold_id",
                "prediction_level",
                "row_count",
                "unit_ids",
                "sample_ids",
                "content_fingerprint",
            ):
                require(
                    derived[field] == expected[field],
                    f"{payload_label}.blocks[{block_index}].{field} mismatches cache record",
                )
    return payload_set


def validate_execution_bundle_contract(
    value: Any,
    label: str,
    *,
    plan: dict[str, Any],
    predictor_closure: set[str],
    refit_requested: bool,
    selected_variant_id: str,
    score_set: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "bundle_id",
        "schema_version",
        "plan_id",
        "graph_fingerprint",
        "campaign_fingerprint",
        "controller_fingerprint",
        "selected_variant_id",
        "selections",
        "refit_artifacts",
        "prediction_requirements",
        "prediction_caches",
        "scores",
        "data_requirements",
        "unsafe_flags",
        "metadata",
    }
    bundle = require_exact_keys(value, required, set(), label)
    require_version_one(bundle["schema_version"], label)
    require_identifier(bundle["bundle_id"], f"{label}.bundle_id")
    require(bundle["plan_id"] == plan["id"], f"{label}.plan_id does not match plan")
    for field in (
        "graph_fingerprint",
        "campaign_fingerprint",
        "controller_fingerprint",
    ):
        require_sha256(bundle[field], f"{label}.{field}")
        require(bundle[field] == plan[field], f"{label}.{field} does not match plan")
    require(
        bundle["selected_variant_id"] == selected_variant_id,
        f"{label}.selected_variant_id does not match TrainingOutcome",
    )
    require(bundle["scores"] == score_set, f"{label}.scores must equal score_set")
    require(
        isinstance(bundle["selections"], dict), f"{label}.selections must be an object"
    )
    for selection_key, decision in bundle["selections"].items():
        require_non_empty_string(selection_key, f"{label}.selections key")
        validate_selection_decision(decision, f"{label}.selections[{selection_key}]")
    for field in (
        "refit_artifacts",
        "prediction_requirements",
        "prediction_caches",
        "data_requirements",
    ):
        require(isinstance(bundle[field], list), f"{label}.{field} must be an array")
    validate_ordered_unique_strings(
        bundle["unsafe_flags"], f"{label}.unsafe_flags", require_non_empty=False
    )
    validate_metadata_object(bundle["metadata"], f"{label}.metadata")

    node_plans = plan.get("node_plans")
    require(
        isinstance(node_plans, dict), f"{label} effective plan node_plans are invalid"
    )
    artifact_keys: list[tuple[str, str]] = []
    artifact_ids: list[str] = []
    for index, record in enumerate(bundle["refit_artifacts"]):
        record_label = f"{label}.refit_artifacts[{index}]"
        require(isinstance(record, dict), f"{record_label} must be an object")
        for field in ("node_id", "controller_id"):
            require_identifier(record.get(field), f"{record_label}.{field}")
        artifact = record.get("artifact")
        require(
            isinstance(artifact, dict), f"{record_label}.artifact must be an object"
        )
        require_identifier(artifact.get("id"), f"{record_label}.artifact.id")
        require_sha256(
            artifact.get("content_fingerprint"),
            f"{record_label}.artifact.content_fingerprint",
        )
        require_non_empty_string(
            artifact.get("backend"), f"{record_label}.artifact.backend"
        )
        require_optional_non_empty_string(
            artifact.get("plugin"), f"{record_label}.artifact.plugin"
        )
        require_optional_non_empty_string(
            artifact.get("plugin_version"), f"{record_label}.artifact.plugin_version"
        )
        require(
            artifact.get("plugin_version") is None
            or artifact.get("plugin") is not None,
            f"{record_label}.artifact.plugin_version requires plugin",
        )
        require(
            artifact.get("controller_id") == record["controller_id"],
            f"{record_label}.artifact.controller_id does not match record",
        )
        require_sha256(
            record.get("params_fingerprint"), f"{record_label}.params_fingerprint"
        )
        for field in ("data_requirement_keys", "prediction_requirement_keys"):
            validate_ordered_unique_strings(
                record.get(field), f"{record_label}.{field}", require_non_empty=False
            )
        artifact_keys.append((record["node_id"], artifact["id"]))
        artifact_ids.append(artifact["id"])
    require(
        len(set(artifact_keys)) == len(artifact_keys),
        f"{label}.refit_artifacts duplicate",
    )
    require(
        len(set(artifact_ids)) == len(artifact_ids),
        f"{label}.refit_artifacts contain duplicate artifact ids",
    )

    expected_artifact_nodes = {
        node_id
        for node_id in predictor_closure
        if "REFIT" in node_plans[node_id].get("supported_phases", [])
        and "emits_artifacts" in node_plans[node_id].get("controller_capabilities", [])
    }
    actual_artifact_nodes = {record["node_id"] for record in bundle["refit_artifacts"]}
    if refit_requested:
        require(
            actual_artifact_nodes == expected_artifact_nodes,
            f"{label}.refit_artifacts nodes do not exactly match the predictor closure "
            "with `emits_artifacts` capability",
        )
    else:
        require(
            not bundle["refit_artifacts"],
            f"{label} no-refit outcome cannot contain refit artifacts",
        )

    relation_fingerprints: set[str] = set()
    requirement_keys: list[str] = []
    for index, requirement in enumerate(bundle["data_requirements"]):
        requirement_label = f"{label}.data_requirements[{index}]"
        require(isinstance(requirement, dict), f"{requirement_label} must be an object")
        for field in ("node_id", "input_name"):
            require_non_empty_string(
                requirement.get(field), f"{requirement_label}.{field}"
            )
        for field in ("schema_fingerprint", "plan_fingerprint", "relation_fingerprint"):
            require_sha256(requirement.get(field), f"{requirement_label}.{field}")
        key = f"{requirement['node_id']}.{requirement['input_name']}"
        requirement_keys.append(key)
        relation_fingerprints.add(requirement["relation_fingerprint"])
    require(
        len(set(requirement_keys)) == len(requirement_keys),
        f"{label}.data_requirements contain duplicates",
    )

    expected_data_requirements: dict[str, dict[str, Any]] = {}
    for node_id in predictor_closure:
        node_plan = node_plans[node_id]
        for binding in node_plan.get("data_bindings", []):
            key = f"{node_id}.{binding['input_name']}"
            expected_data_requirements[key] = {
                "node_id": node_id,
                "input_name": binding["input_name"],
                "schema_fingerprint": binding["schema_fingerprint"],
                "plan_fingerprint": binding["plan_fingerprint"],
                "relation_fingerprint": binding.get("relation_fingerprint"),
                "output_representation": binding["output_representation"],
                "feature_set_id": binding.get("feature_set_id"),
            }
    require(
        set(requirement_keys) == set(expected_data_requirements),
        f"{label}.data_requirements do not exactly match effective plan",
    )
    data_by_key = {
        f"{requirement['node_id']}.{requirement['input_name']}": requirement
        for requirement in bundle["data_requirements"]
    }
    for key, expected in expected_data_requirements.items():
        actual = data_by_key[key]
        for field, expected_value in expected.items():
            require(
                actual.get(field) == expected_value,
                f"{label}.data_requirements[{key}].{field} does not match plan",
            )

    validated_requirements = [
        validate_bundle_prediction_requirement(
            requirement, f"{label}.prediction_requirements[{index}]"
        )
        for index, requirement in enumerate(bundle["prediction_requirements"])
    ]
    prediction_keys = [
        requirement["requirement_key"] for requirement in validated_requirements
    ]
    require(
        len(set(prediction_keys)) == len(prediction_keys),
        f"{label}.prediction_requirements contain duplicates",
    )
    graph = plan["graph_plan"]["graph"]
    oof_edges = {
        (
            edge["source"]["node_id"],
            edge["source"]["port_name"],
            edge["target"]["node_id"],
            edge["target"]["port_name"],
        )
        for edge in graph["edges"]
        if edge["contract"].get("requires_oof") is True
        and edge["source"]["node_id"] in predictor_closure
        and edge["target"]["node_id"] in predictor_closure
    }
    expected_prediction_keys = {
        f"{producer}.{source_port}->{consumer}.{target_port}"
        for producer, source_port, consumer, target_port in oof_edges
    }
    require(
        set(prediction_keys) == expected_prediction_keys,
        f"{label}.prediction_requirements do not exactly match predictor-closure OOF edges",
    )
    fold_set = plan.get("fold_set")
    expected_fold_ids: list[str] = []
    expected_samples: list[str] = []
    folds_by_id: dict[str, dict[str, Any]] = {}
    if fold_set is not None:
        expected_fold_ids = [fold["fold_id"] for fold in fold_set["folds"]]
        expected_samples = fold_set["sample_ids"]
        folds_by_id = {fold["fold_id"]: fold for fold in fold_set["folds"]}
    for index, requirement in enumerate(validated_requirements):
        coordinates = (
            requirement["producer_node"],
            requirement["source_port"],
            requirement["consumer_node"],
            requirement["target_port"],
        )
        require(
            coordinates in oof_edges,
            f"{label}.prediction_requirements[{index}] does not match a plan OOF edge",
        )
        if fold_set is not None:
            require(
                set(requirement["fold_ids"]) == set(expected_fold_ids),
                f"{label}.prediction_requirements[{index}].fold_ids do not match plan",
            )
            if requirement["prediction_level"] == "sample":
                require(
                    set(requirement["sample_ids"]) == set(expected_samples),
                    f"{label}.prediction_requirements[{index}].sample_ids do not match plan",
                )

    validated_caches = [
        validate_bundle_prediction_cache_record(
            cache, f"{label}.prediction_caches[{index}]"
        )
        for index, cache in enumerate(bundle["prediction_caches"])
    ]
    cache_keys = [cache["requirement_key"] for cache in validated_caches]
    require(
        len(set(cache_keys)) == len(cache_keys), f"{label}.prediction_caches duplicate"
    )
    require(
        set(cache_keys) == set(prediction_keys),
        f"{label}.prediction_caches do not exactly cover prediction requirements",
    )
    requirements_by_key = {
        requirement["requirement_key"]: requirement
        for requirement in validated_requirements
    }
    caches_by_key = {cache["requirement_key"]: cache for cache in validated_caches}
    for index, cache in enumerate(validated_caches):
        cache_label = f"{label}.prediction_caches[{index}]"
        require(
            cache["requirement_key"] in requirements_by_key,
            f"{cache_label} references unknown prediction requirement",
        )
        requirement = requirements_by_key[cache["requirement_key"]]
        for field in (
            "partition",
            "prediction_level",
            "unit_ids",
            "prediction_width",
            "target_names",
        ):
            require(
                cache[field] == requirement[field],
                f"{cache_label}.{field} mismatches requirement",
            )
        for field in ("fold_ids", "sample_ids"):
            require(
                cache[field] == requirement[field],
                f"{cache_label}.{field} mismatches requirement",
            )
        if fold_set is not None and cache["prediction_level"] == "sample":
            covered_folds: set[str] = set()
            for block_index, block in enumerate(cache["validated_blocks"]):
                block_label = f"{cache_label}.blocks[{block_index}]"
                fold_id = block["fold_id"]
                require(
                    fold_id in folds_by_id, f"{block_label}.fold_id is absent from plan"
                )
                require(
                    fold_id not in covered_folds,
                    f"{cache_label} duplicates fold `{fold_id}`",
                )
                covered_folds.add(fold_id)
                require(
                    set(block["sample_ids"])
                    == set(folds_by_id[fold_id]["validation_sample_ids"]),
                    f"{block_label}.sample_ids do not match fold validation samples",
                )
            require(
                covered_folds == set(expected_fold_ids),
                f"{cache_label}.blocks do not cover every plan fold",
            )

    for index, record in enumerate(bundle["refit_artifacts"]):
        record_label = f"{label}.refit_artifacts[{index}]"
        node_id = record["node_id"]
        require(node_id in node_plans, f"{record_label}.node_id is absent from plan")
        node_plan = node_plans[node_id]
        require(
            record["controller_id"] == node_plan["controller_id"],
            f"{record_label}.controller_id does not match plan",
        )
        require(
            record["params_fingerprint"] == node_plan["params_fingerprint"],
            f"{record_label}.params_fingerprint does not match plan",
        )
        for key in record["data_requirement_keys"]:
            require(
                key in data_by_key,
                f"{record_label} references unknown data requirement `{key}`",
            )
            require(
                data_by_key[key]["node_id"] == node_id,
                f"{record_label} references a foreign data requirement `{key}`",
            )
        for key in record["prediction_requirement_keys"]:
            require(
                key in requirements_by_key,
                f"{record_label} references unknown prediction requirement `{key}`",
            )
            require(
                requirements_by_key[key]["consumer_node"] == node_id,
                f"{record_label} references a foreign prediction requirement `{key}`",
            )
            require(
                key in caches_by_key, f"{record_label} requirement `{key}` has no cache"
            )
        expected_data_keys = sorted(
            f"{node_id}.{binding['input_name']}"
            for binding in node_plan.get("data_bindings", [])
        )
        require(
            len(record["data_requirement_keys"]) == len(expected_data_keys)
            and set(record["data_requirement_keys"]) == set(expected_data_keys),
            f"{record_label}.data_requirement_keys do not exactly match node plan",
        )
        expected_prediction_requirement_keys = sorted(
            key
            for key, requirement in requirements_by_key.items()
            if requirement["consumer_node"] == node_id
        )
        require(
            len(record["prediction_requirement_keys"])
            == len(expected_prediction_requirement_keys)
            and set(record["prediction_requirement_keys"])
            == set(expected_prediction_requirement_keys),
            f"{record_label}.prediction_requirement_keys do not exactly match "
            "incoming OOF requirements",
        )
    return bundle


def patch_value_in_effective_plan(
    plan: dict[str, Any], patch: dict[str, Any], label: str
) -> Any:
    node_plans = plan.get("node_plans")
    require(isinstance(node_plans, dict), f"{label} plan.node_plans is invalid")
    require(
        patch["node_id"] in node_plans, f"{label}.node_id is absent from effective plan"
    )
    node_plan = node_plans[patch["node_id"]]
    namespace_roots = {
        "operator": "params",
        "fit": "fit_params",
        "control": "control_params",
        "structural": "structural_params",
    }
    root = namespace_roots[patch["namespace"]]
    require(
        root in node_plan,
        f"{label} namespace `{patch['namespace']}` is not materialized",
    )
    cursor: Any = node_plan[root]
    for index, segment in enumerate(patch["path"]):
        require(isinstance(cursor, dict), f"{label}.path[{index}] crosses a scalar")
        require(
            segment in cursor, f"{label}.path[{index}] is absent from effective plan"
        )
        cursor = cursor[segment]
    return cursor


def validate_training_outcome(value: Any, label: str) -> dict[str, Any]:
    required = {
        "schema_version",
        "outcome_id",
        "run_id",
        "training_request_fingerprint",
        "data_identities",
        "effective_plan",
        "effective_plan_fingerprint",
        "selected_variant_id",
        "selected_variant_fingerprint",
        "selection_output_id",
        "parameter_patches",
        "refit",
        "score_set",
        "outputs",
        "lineage",
        "portable_prediction_caches",
        "training_influence",
        "execution_bundle",
        "replayable_phases",
        "warnings",
        "diagnostics",
        "outcome_fingerprint",
    }
    outcome = require_exact_keys(value, required, set(), label)
    require(
        isinstance(outcome["score_set"], dict), f"{label}.score_set must be non-null"
    )
    _normalize_training_outcome(outcome)  # fail closed on serde container types
    validate_strict_json_value(outcome, label)
    require(
        not contains_runtime_handle(outcome),
        f"{label} must not contain runtime handles",
    )
    require_version_one(outcome["schema_version"], label)
    for field in ("outcome_id", "run_id", "selected_variant_id"):
        require_identifier(outcome[field], f"{label}.{field}")
    require_sha256(
        outcome["training_request_fingerprint"],
        f"{label}.training_request_fingerprint",
    )
    plan = outcome["effective_plan"]
    validate_execution_plan(plan, f"{label}.effective_plan")
    identities = [
        validate_w10_data_identity(identity, f"{label}.data_identities[{index}]")
        for index, identity in enumerate(outcome["data_identities"])
    ]
    identity_keys = [identity["requirement_key"] for identity in identities]
    bindings = {
        f"{binding['node_id']}.{binding['input_name']}": binding
        for values in plan["campaign"].get("data_bindings", {}).values()
        for binding in values
    }
    require(
        identity_keys == sorted(bindings),
        f"{label}.data identities must exactly cover campaign bindings in order",
    )
    for identity in identities:
        binding = bindings[identity["requirement_key"]]
        require(
            identity["schema_fingerprint"] == binding["schema_fingerprint"]
            and identity["plan_fingerprint"] == binding["plan_fingerprint"]
            and identity["relation_fingerprint"] == binding.get("relation_fingerprint"),
            f"{label}.data identity does not match campaign binding fingerprints",
        )
    require_sha256(
        outcome["effective_plan_fingerprint"], f"{label}.effective_plan_fingerprint"
    )
    require(
        outcome["effective_plan_fingerprint"]
        == dagml_tcv1_sha256(_normalize_execution_plan(plan)),
        f"{label}.effective_plan_fingerprint does not match TCV1 plan content",
    )
    variants = plan.get("variants")
    require(
        isinstance(variants, list), f"{label}.effective_plan.variants must be an array"
    )
    selected = [
        variant
        for variant in variants
        if variant.get("variant_id") == outcome["selected_variant_id"]
    ]
    require(len(selected) == 1, f"{label}.selected_variant_id is absent or duplicated")
    require_sha256(
        outcome["selected_variant_fingerprint"],
        f"{label}.selected_variant_fingerprint",
    )
    require(
        selected[0].get("fingerprint") == outcome["selected_variant_fingerprint"],
        f"{label}.selected_variant_fingerprint does not match effective plan",
    )

    patches = outcome["parameter_patches"]
    require(isinstance(patches, list), f"{label}.parameter_patches must be an array")
    patch_keys = [
        validate_parameter_patch(patch, f"{label}.parameter_patches[{index}]")
        for index, patch in enumerate(patches)
    ]
    require(
        patch_keys == sorted(patch_keys), f"{label}.parameter_patches must be sorted"
    )
    require(
        len(set(patch_keys)) == len(patch_keys), f"{label}.parameter_patches duplicate"
    )
    for index, patch in enumerate(patches):
        require(
            patch_value_in_effective_plan(
                plan, patch, f"{label}.parameter_patches[{index}]"
            )
            == patch["value"],
            f"{label}.parameter_patches[{index}] is not materialized in effective plan",
        )
    expected_patches = selected_variant_parameter_patches(
        selected[0], f"{label}.effective_plan.selected_variant"
    )
    require(
        patches == expected_patches,
        f"{label}.parameter_patches do not exactly match selected variant overrides",
    )

    score_set = outcome["score_set"]
    validate_score_set_fixture(score_set, f"{label}.score_set")
    require(score_set["plan_id"] == plan["id"], f"{label}.score_set.plan_id mismatch")
    reports = score_set["reports"]
    require(
        any(
            report.get("variant_id") == outcome["selected_variant_id"]
            for report in reports
        ),
        f"{label}.score_set has no report for selected variant",
    )

    outputs = outcome["outputs"]
    require(
        isinstance(outputs, list) and bool(outputs),
        f"{label}.outputs must be non-empty",
    )
    validated_outputs = [
        validate_bound_output(output, f"{label}.outputs[{index}]")
        for index, output in enumerate(outputs)
    ]
    for index, output in enumerate(validated_outputs):
        validate_output_binding_against_plan(
            output["binding"],
            plan,
            f"{label}.outputs[{index}].binding",
        )
    predictor_closure = execution_plan_transitive_node_ids(
        plan,
        {output["binding"]["node_id"] for output in validated_outputs},
        label,
    )
    # V1 standalone invariant: the effective predictor closure must cover every
    # effective plan node, so replay derivation trusts `closure` as the full
    # predictor without reconstructing a partial schedule from outcome data.
    require(
        predictor_closure == set(plan["node_plans"].keys()),
        f"{label} predictor closure must equal all effective plan nodes in V1",
    )
    binding_ids = [output["binding"]["binding_id"] for output in validated_outputs]
    require(
        binding_ids == sorted(binding_ids),
        f"{label}.outputs must be sorted by binding_id",
    )
    require(
        len(set(binding_ids)) == len(binding_ids),
        f"{label}.outputs duplicate binding_id",
    )

    refit = require_exact_keys(
        outcome["refit"], {"requested", "status", "strategy"}, set(), f"{label}.refit"
    )
    require(
        isinstance(refit["requested"], bool), f"{label}.refit.requested must be boolean"
    )
    if refit["requested"]:
        require(
            refit["status"] == "completed"
            and refit["strategy"] in {"refit_one", "refit_ensemble"},
            f"{label}.refit requested outcome is inconsistent",
        )
        require(
            all(
                output["binding"]["prediction_source"] == "final_refit"
                for output in outputs
            ),
            f"{label} completed refit outputs must use final_refit",
        )
    else:
        require(
            refit["status"] == "skipped" and refit["strategy"] is None,
            f"{label}.refit skipped outcome is inconsistent",
        )
        require(
            all(
                output["binding"]["prediction_source"] != "final_refit"
                for output in outputs
            ),
            f"{label} no-refit outputs cannot use final_refit",
        )

    influence = validate_training_influence_manifest(
        outcome["training_influence"], f"{label}.training_influence"
    )
    validate_training_influence_against_plan(influence, plan, predictor_closure, label)
    if patches:
        require(
            any(entry["kind"] == "hpo_selection" for entry in influence["entries"]),
            f"{label} parameter patches require hpo_selection influence",
        )
    fit_nodes = {
        entry["node_id"]
        for entry in influence["entries"]
        if entry["kind"] in {"transform_fit", "model_fit", "trained_meta_aggregation"}
        and entry["node_id"] is not None
    }
    for output in outputs:
        require(
            output["binding"]["node_id"] in fit_nodes,
            f"{label} output node has no fitting influence",
        )

    bundle = validate_execution_bundle_contract(
        outcome["execution_bundle"],
        f"{label}.execution_bundle",
        plan=plan,
        predictor_closure=predictor_closure,
        refit_requested=refit["requested"],
        selected_variant_id=outcome["selected_variant_id"],
        score_set=score_set,
    )
    require_identifier(outcome["selection_output_id"], f"{label}.selection_output_id")
    selection_outputs = [
        output
        for output in validated_outputs
        if output["binding"]["binding_id"] == outcome["selection_output_id"]
    ]
    require(
        len(selection_outputs) == 1,
        f"{label}.selection_output_id does not resolve exactly one output",
    )
    selection_binding = selection_outputs[0]["binding"]
    require(
        selection_binding["prediction_level"]
        == plan["campaign"]["aggregation_policy"]["selection_metric_level"],
        f"{label} selection output does not match campaign selection_metric_level",
    )
    selections = bundle["selections"]
    require(
        len(selections) == 1,
        f"{label} execution bundle must contain exactly one SELECT decision",
    )
    selection_key, decision = next(iter(selections.items()))
    require(
        selection_key == decision["policy_id"]
        and decision["selected_candidate_id"] == outcome["selected_variant_id"]
        and decision.get("metric_level") == selection_binding["prediction_level"]
        and decision.get("evaluation_scope") == "oof"
        and score_set.get("selection_metric") == decision["metric_name"],
        f"{label} SELECT decision metadata is inconsistent with selected output",
    )
    supported_metric = {
        "regression_point": {
            ("mse", "minimize"),
            ("rmse", "minimize"),
            ("mae", "minimize"),
            ("r2", "maximize"),
        },
        "class_label": {
            ("accuracy", "maximize"),
            ("balanced_accuracy", "maximize"),
            ("f1", "maximize"),
        },
    }
    require(
        (decision["metric_name"], decision["objective"])
        in supported_metric.get(selection_binding["prediction_kind"], set()),
        f"{label} selection metric is incompatible with prediction kind",
    )
    average_reports: dict[str, dict[str, Any]] = {}
    for report in reports:
        if (
            report["producer_node"] == selection_binding["node_id"]
            and report["partition"] == "validation"
            and report["level"] == selection_binding["prediction_level"]
            and report.get("fold_id") == ("macro" if plan["graph_plan"]["graph"].get("metadata", {}).get("target_domain_policy") else "avg")
        ):
            variant_id = report.get("variant_id")
            require_identifier(variant_id, f"{label} selection report variant_id")
            require(
                variant_id not in average_reports,
                f"{label} has multiple selection average reports for one variant",
            )
            average_reports[variant_id] = report
    expected_variants = {variant["variant_id"] for variant in plan["variants"]}
    failed = {variant["variant_id"] for variant in outcome["score_set"].get("failed_variants", [])}
    require(
        set(average_reports) | failed == expected_variants,
        f"{label} selection reports do not exactly cover plan variants",
    )
    candidates = [
        (variant_id, report["metrics"][decision["metric_name"]])
        for variant_id, report in average_reports.items()
    ]
    require(
        all(
            isinstance(score, (int, float)) and math.isfinite(float(score))
            for _, score in candidates
        ),
        f"{label} selection reports contain a missing or non-finite metric",
    )
    candidates.sort(
        key=(
            (lambda candidate: (candidate[1], candidate[0]))
            if decision["objective"] == "minimize"
            else (lambda candidate: (-candidate[1], candidate[0]))
        )
    )
    expected_ranking = [
        {"candidate_id": variant_id, "score": score, "rank": index + 1}
        for index, (variant_id, score) in enumerate(candidates)
    ]
    require(
        decision["ranked_candidates"] == expected_ranking
        and decision["selected_candidate_id"] == expected_ranking[0]["candidate_id"]
        and decision["selected_score"] == expected_ranking[0]["score"],
        f"{label} SELECT decision does not equal ranking reconstructed from scores",
    )
    require(
        influence["relation_fingerprint"]
        in {
            requirement["relation_fingerprint"]
            for requirement in bundle["data_requirements"]
        },
        f"{label} training influence relation is not bound by execution bundle",
    )
    if refit["requested"]:
        require(
            bundle["refit_artifacts"], f"{label} completed refit requires artifacts"
        )
        artifact_nodes = {record["node_id"] for record in bundle["refit_artifacts"]}
        graph_nodes = {node["id"]: node for node in plan["graph_plan"]["graph"]["nodes"]}

        def has_fitted_output_closure(node_id: str) -> bool:
            if node_id in artifact_nodes:
                return True
            node = graph_nodes[node_id]
            node_plan = plan["node_plans"][node_id]
            return (
                node["kind"] == "prediction_join"
                and node.get("metadata", {}).get("merge_mode")
                in {
                    "concat",
                    "fusion",
                    "fusion_proba_mean",
                    "fusion_proba_mean_label",
                    "residual_fusion",
                }
                and not {"stateful", "emits_artifacts"}.intersection(
                    node_plan["controller_capabilities"]
                )
                and bool(
                    artifact_nodes.intersection(
                        w10_predictor_closure(plan["graph_plan"]["graph"], [node_id])
                    )
                )
            )

        require(
            all(has_fitted_output_closure(output["binding"]["node_id"]) for output in outputs),
            f"{label} final output has no refit artifact or native stateless reduction with fitted upstream artifacts",
        )
    else:
        require(
            not bundle["refit_artifacts"],
            f"{label} no-refit outcome cannot contain refit artifacts",
        )

    lineage = outcome["lineage"]
    require(
        isinstance(lineage, list) and bool(lineage),
        f"{label}.lineage must be non-empty",
    )
    lineage_records = [
        validate_portable_lineage_record(
            record,
            f"{label}.lineage[{index}]",
            run_id=outcome["run_id"],
            allowed_phases={"FIT_CV", "SELECT", "REFIT"},
        )
        for index, record in enumerate(lineage)
    ]
    require(
        all(
            record["variant_id"] == outcome["selected_variant_id"]
            for record in lineage_records
        ),
        f"{label}.lineage variant does not match selected variant",
    )
    if refit["requested"]:
        require(
            any(record["phase"] == "REFIT" for record in lineage_records),
            f"{label} refit lineage missing",
        )
    validate_training_lineage_against_plan(
        lineage_records,
        plan,
        predictor_closure,
        bundle,
        refit_requested=refit["requested"],
        label=label,
    )

    validate_target_domain_outcome(outcome, label)

    caches = outcome["portable_prediction_caches"]
    if caches is not None:
        validate_portable_prediction_caches(
            caches,
            bundle,
            f"{label}.portable_prediction_caches",
        )
    else:
        require(
            not bundle["prediction_caches"],
            f"{label}.portable_prediction_caches cannot be null when bundle caches are present",
        )

    replayable = outcome["replayable_phases"]
    # `[]` is a valid, honest "no replay mode" answer, so the vector may be empty.
    validate_ordered_unique_strings(
        replayable, f"{label}.replayable_phases", require_non_empty=False
    )
    require(
        set(replayable) <= {"REFIT", "PREDICT", "EXPLAIN"},
        f"{label}.replayable_phases contains unsupported phase",
    )
    expected_replayable = derive_replayable_phases(
        plan,
        predictor_closure,
        refit["status"] == "completed",
        bundle,
        caches,
        label,
    )
    require(
        replayable == expected_replayable,
        f"{label}.replayable_phases do not match the phases derivable from the "
        "full predictor closure and retained state",
    )
    validate_ordered_unique_strings(
        outcome["warnings"], f"{label}.warnings", require_non_empty=False
    )
    require(
        outcome["warnings"] == sorted(outcome["warnings"]),
        f"{label}.warnings must be sorted",
    )
    validate_metadata_object(outcome["diagnostics"], f"{label}.diagnostics")
    require(
        dagml_tcv1_sha256(outcome)
        == dagml_tcv1_sha256(_normalize_training_outcome(outcome)),
        f"{label} wire content does not match its typed Rust serde representation",
    )
    require_sha256(outcome["outcome_fingerprint"], f"{label}.outcome_fingerprint")
    require(
        outcome["outcome_fingerprint"] == training_outcome_fingerprint(outcome),
        f"{label}.outcome_fingerprint does not match TCV1 outcome content",
    )
    return outcome


def validate_replay_outcome(value: Any, label: str) -> dict[str, Any]:
    fields = {
        "schema_version",
        "outcome_id",
        "run_id",
        "bundle_id",
        "plan_id",
        "phase",
        "result_count",
        "lineage_record_count",
        "prediction_block_count",
        "aggregated_prediction_block_count",
        "explanation_block_count",
        "controller_count",
        "prediction_cache_store",
        "outputs",
        "explanations",
        "lineage",
        "warnings",
        "diagnostics",
        "outcome_fingerprint",
    }
    outcome = require_exact_keys(value, fields, set(), label)
    validate_strict_json_value(outcome, label)
    require(
        not contains_runtime_handle(outcome),
        f"{label} must not contain runtime handles",
    )
    require_version_one(outcome["schema_version"], label)
    for field in ("outcome_id", "run_id", "bundle_id"):
        require_identifier(outcome[field], f"{label}.{field}")
    require_non_empty_string(outcome["plan_id"], f"{label}.plan_id")
    require(
        outcome["phase"] in {"REFIT", "PREDICT", "EXPLAIN"}, f"{label}.phase invalid"
    )
    for field in (
        "result_count",
        "lineage_record_count",
        "prediction_block_count",
        "aggregated_prediction_block_count",
        "explanation_block_count",
        "controller_count",
    ):
        require_non_negative_int(outcome[field], f"{label}.{field}")
    require(
        isinstance(outcome["prediction_cache_store"], bool),
        f"{label}.prediction_cache_store must be boolean",
    )
    outputs = outcome["outputs"]
    require(isinstance(outputs, list), f"{label}.outputs must be an array")
    validated_outputs = [
        validate_bound_output(output, f"{label}.outputs[{index}]")
        for index, output in enumerate(outputs)
    ]
    prediction_count = sum(
        len(output["predictions"]) + len(output["observation_predictions"])
        for output in validated_outputs
    )
    aggregated_count = sum(
        len(output["aggregated_predictions"]) for output in validated_outputs
    )
    require(
        outcome["prediction_block_count"] == prediction_count,
        f"{label}.prediction_block_count does not match payload",
    )
    require(
        outcome["aggregated_prediction_block_count"] == aggregated_count,
        f"{label}.aggregated_prediction_block_count does not match payload",
    )

    explanations = outcome["explanations"]
    require(isinstance(explanations, list), f"{label}.explanations must be an array")
    for index, explanation in enumerate(explanations):
        explanation_label = f"{label}.explanations[{index}]"
        explanation = require_exact_keys(
            explanation,
            {"producer_node", "method", "payload"},
            {"target_name"},
            explanation_label,
        )
        require_identifier(
            explanation["producer_node"], f"{explanation_label}.producer_node"
        )
        require_non_empty_string(explanation["method"], f"{explanation_label}.method")
        if "target_name" in explanation:
            require_non_empty_string(
                explanation["target_name"], f"{explanation_label}.target_name"
            )
        validate_strict_json_value(
            explanation["payload"], f"{explanation_label}.payload"
        )
    require(
        outcome["explanation_block_count"] == len(explanations),
        f"{label}.explanation_block_count does not match payload",
    )
    if outcome["phase"] == "PREDICT":
        require(not explanations, f"{label} PREDICT cannot emit explanations")
    if outcome["phase"] == "EXPLAIN":
        require(bool(explanations), f"{label} EXPLAIN must emit explanations")

    lineage = outcome["lineage"]
    require(isinstance(lineage, list), f"{label}.lineage must be an array")
    lineage_records = [
        validate_portable_lineage_record(
            record,
            f"{label}.lineage[{index}]",
            run_id=outcome["run_id"],
            allowed_phases={outcome["phase"]},
        )
        for index, record in enumerate(lineage)
    ]
    require(
        outcome["lineage_record_count"] == len(lineage_records),
        f"{label}.lineage_record_count does not match payload",
    )
    require(
        outcome["result_count"] == len(lineage_records),
        f"{label}.result_count does not match replay results",
    )
    producer_nodes = {output["binding"]["node_id"] for output in validated_outputs} | {
        explanation["producer_node"] for explanation in explanations
    }
    lineage_nodes = {record["node_id"] for record in lineage_records}
    require(producer_nodes <= lineage_nodes, f"{label} emitted payload lacks lineage")
    validate_ordered_unique_strings(
        outcome["warnings"], f"{label}.warnings", require_non_empty=False
    )
    validate_metadata_object(outcome["diagnostics"], f"{label}.diagnostics")
    require_sha256(outcome["outcome_fingerprint"], f"{label}.outcome_fingerprint")
    require(
        outcome["outcome_fingerprint"] == replay_outcome_fingerprint(outcome),
        f"{label}.outcome_fingerprint does not match TCV1 outcome content",
    )
    return outcome


def validate_estimator_contract_fixtures(
    parameter_patch: Any,
    output_binding: Any,
    training_refit: Any,
    training_no_refit: Any,
    replay_outcomes: list[tuple[Path, Any]],
    conformal_fixture: Any,
    label: str,
) -> None:
    validate_parameter_patch(parameter_patch, f"{label}.parameter_patch")
    validate_output_binding(output_binding, f"{label}.output_binding")
    refit = validate_training_outcome(training_refit, f"{label}.training_outcome_refit")
    no_refit = validate_training_outcome(
        training_no_refit, f"{label}.training_outcome_no_refit"
    )
    require(
        parameter_patch in refit["parameter_patches"]
        and parameter_patch in no_refit["parameter_patches"],
        f"{label} standalone ParameterPatch drifted from TrainingOutcome",
    )
    require(
        output_binding == refit["outputs"][0]["binding"],
        f"{label} standalone OutputBinding drifted from refit TrainingOutcome",
    )
    require(
        refit["effective_plan"] == no_refit["effective_plan"]
        and refit["effective_plan_fingerprint"]
        == no_refit["effective_plan_fingerprint"],
        f"{label} refit/no-refit fixtures must share one effective plan",
    )
    require(
        refit["parameter_patches"] == no_refit["parameter_patches"],
        f"{label} refit/no-refit selected patches drifted",
    )
    require(
        refit["training_influence"] == no_refit["training_influence"],
        f"{label} refit/no-refit influence drifted",
    )
    require(
        refit["portable_prediction_caches"] is not None
        and bool(refit["portable_prediction_caches"]["caches"])
        and bool(refit["execution_bundle"]["prediction_requirements"])
        and bool(refit["execution_bundle"]["prediction_caches"]),
        f"{label} refit fixture must exercise a positive portable OOF cache",
    )
    require(
        no_refit["portable_prediction_caches"] == refit["portable_prediction_caches"]
        and no_refit["execution_bundle"]["prediction_requirements"]
        == refit["execution_bundle"]["prediction_requirements"]
        and no_refit["execution_bundle"]["prediction_caches"]
        == refit["execution_bundle"]["prediction_caches"],
        f"{label} no-refit fixture must preserve the complete portable OOF cache",
    )

    replay_by_name: dict[str, dict[str, Any]] = {}
    for fixture_path, replay_value in replay_outcomes:
        replay_by_name[fixture_path.name] = validate_replay_outcome(
            replay_value, f"{label}.{fixture_path.name}"
        )
        for output_index, output in enumerate(
            replay_by_name[fixture_path.name]["outputs"]
        ):
            validate_output_binding_against_plan(
                output["binding"],
                refit["effective_plan"],
                f"{label}.{fixture_path.name}.outputs[{output_index}].binding",
            )
    require(
        replay_by_name["replay_outcome_predict.v1.json"]["outputs"][0]["binding"]
        == output_binding,
        f"{label} prediction replay OutputBinding drifted",
    )
    require(
        replay_by_name["replay_outcome_explain.v1.json"]["outputs"][0]["binding"]
        == output_binding,
        f"{label} explanation replay OutputBinding drifted",
    )

    conformal = conformal_fixture["calibration_artifact"]
    predictor = conformal["predictor_binding"]
    require(
        predictor["training_outcome_fingerprint"] == refit["outcome_fingerprint"],
        f"{label} conformal predictor is not bound to TrainingOutcome",
    )
    require(
        predictor["training_influence_fingerprint"]
        == refit["training_influence"]["manifest_fingerprint"]
        and conformal["training_influence"] == refit["training_influence"],
        f"{label} conformal training influence drifted from TrainingOutcome",
    )
    require(
        predictor["selected_patches"] == refit["parameter_patches"]
        and predictor["output_binding"] == output_binding,
        f"{label} conformal patch/output binding drifted from TrainingOutcome",
    )
    require(
        predictor["plan_id"] == refit["effective_plan"]["id"]
        and predictor["graph_fingerprint"]
        == refit["effective_plan"]["graph_fingerprint"]
        and predictor["campaign_fingerprint"]
        == refit["effective_plan"]["campaign_fingerprint"]
        and predictor["controller_fingerprint"]
        == refit["effective_plan"]["controller_fingerprint"]
        and predictor["selected_variant_id"] == refit["selected_variant_id"]
        and predictor["selected_variant_fingerprint"]
        == refit["selected_variant_fingerprint"],
        f"{label} conformal predictor plan/selection drifted",
    )
    plan_data_bindings = {
        f"{node_id}.{binding['input_name']}": binding
        for node_id, node_plan in refit["effective_plan"]["node_plans"].items()
        for binding in node_plan["data_bindings"]
    }
    expected_predictor_data_bindings = [
        {
            "requirement_key": key,
            "schema_fingerprint": requirement["schema_fingerprint"],
            "plan_fingerprint": requirement["plan_fingerprint"],
            "relation_fingerprint": requirement["relation_fingerprint"],
            "source_ids": plan_data_bindings[key]["source_ids"],
        }
        for key, requirement in sorted(
            (
                (f"{requirement['node_id']}.{requirement['input_name']}", requirement)
                for requirement in refit["execution_bundle"]["data_requirements"]
            )
        )
    ]
    require(
        predictor["data_bindings"] == expected_predictor_data_bindings,
        f"{label} conformal predictor data bindings do not exactly match "
        "TrainingOutcome predictor closure",
    )
    expected_predictor_artifacts = [
        {
            "node_id": record["node_id"],
            "controller_id": record["controller_id"],
            "artifact_id": record["artifact"]["id"],
            "backend": record["artifact"]["backend"],
            "content_fingerprint": record["artifact"]["content_fingerprint"],
            "params_fingerprint": record["params_fingerprint"],
            "plugin": record["artifact"].get("plugin"),
            "plugin_version": record["artifact"].get("plugin_version"),
        }
        for record in refit["execution_bundle"]["refit_artifacts"]
    ]
    require(
        predictor["artifacts"] == expected_predictor_artifacts,
        f"{label} conformal predictor artifacts do not exactly match TrainingOutcome",
    )

    bad_score = copy.deepcopy(refit)
    bad_score["score_set"] = None
    expect_contract_error(
        lambda: validate_training_outcome(bad_score, f"{label}.null_score_set"),
        "score_set must be non-null",
        f"{label}.null_score_set",
    )
    bad_patch = copy.deepcopy(refit)
    bad_patch["parameter_patches"][0]["value"] = 0.9
    expect_contract_error(
        lambda: validate_training_outcome(bad_patch, f"{label}.unmaterialized_patch"),
        "is not materialized in effective plan",
        f"{label}.unmaterialized_patch",
    )
    missing_artifact = copy.deepcopy(refit)
    missing_artifact["execution_bundle"]["refit_artifacts"] = []
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_artifact, f"{label}.missing_refit_artifact"
        ),
        "refit_artifacts nodes do not exactly match",
        f"{label}.missing_refit_artifact",
    )
    missing_base_artifact = copy.deepcopy(refit)
    missing_base_artifact["execution_bundle"]["refit_artifacts"].pop(0)
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_base_artifact, f"{label}.missing_base_refit_artifact"
        ),
        "refit_artifacts nodes do not exactly match",
        f"{label}.missing_base_refit_artifact",
    )
    unexpected_transform_artifact = copy.deepcopy(refit)
    transform_artifact = copy.deepcopy(
        unexpected_transform_artifact["execution_bundle"]["refit_artifacts"][0]
    )
    transform_artifact.update(
        {
            "node_id": "branch:b1.augment:noise",
            "controller_id": "controller:augmentation.mock",
            "params_fingerprint": "33d2aa022dffa4cf09394b0edc178bf379bab06c569e00b7260fb5c546f433c6",
            "data_requirement_keys": ["branch:b1.augment:noise.x"],
        }
    )
    transform_artifact["artifact"].update(
        {
            "id": "artifact:branch:b1.augment:noise:refit",
            "controller_id": "controller:augmentation.mock",
        }
    )
    unexpected_transform_artifact["execution_bundle"]["refit_artifacts"].insert(
        1, transform_artifact
    )
    expect_contract_error(
        lambda: validate_training_outcome(
            unexpected_transform_artifact,
            f"{label}.unexpected_transform_refit_artifact",
        ),
        "refit_artifacts nodes do not exactly match",
        f"{label}.unexpected_transform_refit_artifact",
    )

    missing_fit_fold = copy.deepcopy(refit)
    missing_fit_fold["lineage"] = [
        record
        for record in missing_fit_fold["lineage"]
        if not (
            record["node_id"] == "merge:stack.pred_plus_original.meta:ridge"
            and record["phase"] == "FIT_CV"
            and record["fold_id"] == "fold:1"
        )
    ]
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_fit_fold, f"{label}.missing_fit_fold_lineage"
        ),
        "FIT_CV records do not exactly cover",
        f"{label}.missing_fit_fold_lineage",
    )
    missing_transform_refit = copy.deepcopy(refit)
    missing_transform_refit["lineage"] = [
        record
        for record in missing_transform_refit["lineage"]
        if not (
            record["node_id"] == "branch:b1.augment:noise"
            and record["phase"] == "REFIT"
        )
    ]
    next(
        record
        for record in missing_transform_refit["lineage"]
        if record["node_id"] == "branch:b1.model:rf" and record["phase"] == "REFIT"
    )["input_lineage"] = []
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_transform_refit, f"{label}.missing_transform_refit_lineage"
        ),
        "REFIT records do not exactly match",
        f"{label}.missing_transform_refit_lineage",
    )
    wrong_upstream_lineage = copy.deepcopy(refit)
    b1_fit_record = next(
        record
        for record in wrong_upstream_lineage["lineage"]
        if record["node_id"] == "branch:b1.model:rf"
        and record["phase"] == "FIT_CV"
        and record["fold_id"] == "fold:0"
    )
    b1_fit_record["input_lineage"] = [
        "lineage:branch:b0.model:ridge:FIT_CV:variant:a964828b1417c6e7:fold:0"
    ]
    expect_contract_error(
        lambda: validate_training_outcome(
            wrong_upstream_lineage, f"{label}.wrong_upstream_lineage"
        ),
        "input_lineage does not exactly match upstream",
        f"{label}.wrong_upstream_lineage",
    )
    oversized_lineage_seed = copy.deepcopy(refit)
    oversized_lineage_seed["lineage"][0]["seed"] = CONFORMAL_INT_MAX + 1
    expect_contract_error(
        lambda: validate_training_outcome(
            oversized_lineage_seed, f"{label}.oversized_lineage_seed"
        ),
        "integer is outside the TCV1 serde-compatible range",
        f"{label}.oversized_lineage_seed",
    )

    missing_transform_influence = copy.deepcopy(refit)
    missing_transform_influence["training_influence"]["entries"] = [
        entry
        for entry in missing_transform_influence["training_influence"]["entries"]
        if entry["node_id"] != "branch:b1.augment:noise"
    ]
    missing_transform_influence["training_influence"]["manifest_fingerprint"] = (
        conformal_manifest_fingerprint(
            missing_transform_influence["training_influence"],
            "manifest_fingerprint",
        )
    )
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_transform_influence, f"{label}.missing_transform_influence"
        ),
        "fitting nodes do not exactly match predictor closure",
        f"{label}.missing_transform_influence",
    )

    incomplete_selected_patches = copy.deepcopy(refit)
    incomplete_selected_patches["parameter_patches"].pop(0)
    expect_contract_error(
        lambda: validate_training_outcome(
            incomplete_selected_patches, f"{label}.incomplete_selected_patches"
        ),
        "do not exactly match selected variant overrides",
        f"{label}.incomplete_selected_patches",
    )
    bad_width = copy.deepcopy(replay_by_name["replay_outcome_predict.v1.json"])
    bad_width["outputs"][0]["predictions"][0]["values"][0].append(9.0)
    expect_contract_error(
        lambda: validate_replay_outcome(bad_width, f"{label}.bad_prediction_width"),
        "width does not match OutputBinding",
        f"{label}.bad_prediction_width",
    )
    bad_count = copy.deepcopy(replay_by_name["replay_outcome_predict.v1.json"])
    bad_count["prediction_block_count"] = 2
    expect_contract_error(
        lambda: validate_replay_outcome(bad_count, f"{label}.bad_prediction_count"),
        "prediction_block_count does not match payload",
        f"{label}.bad_prediction_count",
    )

    ghost_port = copy.deepcopy(refit)
    ghost_binding = ghost_port["outputs"][0]["binding"]
    ghost_binding["port_name"] = "ghost_port"
    ghost_binding["binding_fingerprint"] = output_binding_fingerprint(ghost_binding)
    ghost_port["outcome_fingerprint"] = training_outcome_fingerprint(ghost_port)
    expect_contract_error(
        lambda: validate_training_outcome(ghost_port, f"{label}.ghost_output_port"),
        "is not a unique output",
        f"{label}.ghost_output_port",
    )

    ghost_influence = copy.deepcopy(refit)
    ghost_influence["training_influence"]["entries"][1]["node_id"] = "ghost:model"
    ghost_influence["training_influence"]["manifest_fingerprint"] = (
        conformal_manifest_fingerprint(
            ghost_influence["training_influence"], "manifest_fingerprint"
        )
    )
    ghost_influence["outcome_fingerprint"] = training_outcome_fingerprint(
        ghost_influence
    )
    expect_contract_error(
        lambda: validate_training_outcome(
            ghost_influence, f"{label}.ghost_influence_node"
        ),
        "is absent from graph",
        f"{label}.ghost_influence_node",
    )

    mismatched_artifact_controller = copy.deepcopy(refit)
    mismatched_artifact_controller["execution_bundle"]["refit_artifacts"][0][
        "artifact"
    ]["controller_id"] = "controller:augmentation.mock"
    mismatched_artifact_controller["outcome_fingerprint"] = (
        training_outcome_fingerprint(mismatched_artifact_controller)
    )
    expect_contract_error(
        lambda: validate_training_outcome(
            mismatched_artifact_controller, f"{label}.artifact_controller_mismatch"
        ),
        "artifact.controller_id does not match record",
        f"{label}.artifact_controller_mismatch",
    )
    mismatched_artifact_params = copy.deepcopy(refit)
    mismatched_artifact_params["execution_bundle"]["refit_artifacts"][0][
        "params_fingerprint"
    ] = "2424242424242424242424242424242424242424242424242424242424242424"
    expect_contract_error(
        lambda: validate_training_outcome(
            mismatched_artifact_params, f"{label}.artifact_params_mismatch"
        ),
        "params_fingerprint does not match plan",
        f"{label}.artifact_params_mismatch",
    )
    missing_artifact_data_link = copy.deepcopy(refit)
    missing_artifact_data_link["execution_bundle"]["refit_artifacts"][0][
        "data_requirement_keys"
    ] = []
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_artifact_data_link, f"{label}.missing_artifact_data_link"
        ),
        "data_requirement_keys do not exactly match node plan",
        f"{label}.missing_artifact_data_link",
    )
    missing_artifact_prediction_link = copy.deepcopy(refit)
    missing_artifact_prediction_link["execution_bundle"]["refit_artifacts"][2][
        "prediction_requirement_keys"
    ].pop()
    expect_contract_error(
        lambda: validate_training_outcome(
            missing_artifact_prediction_link,
            f"{label}.missing_artifact_prediction_link",
        ),
        "prediction_requirement_keys do not exactly match incoming OOF requirements",
        f"{label}.missing_artifact_prediction_link",
    )

    bad_requirement = copy.deepcopy(refit)
    bad_requirement["execution_bundle"]["prediction_requirements"][0][
        "prediction_width"
    ] = 2
    bad_requirement["outcome_fingerprint"] = training_outcome_fingerprint(
        bad_requirement
    )
    expect_contract_error(
        lambda: validate_training_outcome(
            bad_requirement, f"{label}.bad_cache_requirement"
        ),
        "target_names length does not match prediction_width",
        f"{label}.bad_cache_requirement",
    )

    orphan_payload = copy.deepcopy(refit)
    orphan_payload["portable_prediction_caches"]["caches"][1]["requirement_key"] = (
        "ghost:model.oof->ghost:consumer.input"
    )
    orphan_payload["outcome_fingerprint"] = training_outcome_fingerprint(orphan_payload)
    expect_contract_error(
        lambda: validate_training_outcome(
            orphan_payload, f"{label}.orphan_cache_payload"
        ),
        "do not exactly match execution bundle cache records",
        f"{label}.orphan_cache_payload",
    )
    incomplete_no_refit_bundle_cache = copy.deepcopy(no_refit)
    incomplete_no_refit_bundle_cache["execution_bundle"]["prediction_caches"].pop()
    expect_contract_error(
        lambda: validate_training_outcome(
            incomplete_no_refit_bundle_cache,
            f"{label}.incomplete_no_refit_bundle_cache",
        ),
        "prediction_caches do not exactly cover prediction requirements",
        f"{label}.incomplete_no_refit_bundle_cache",
    )
    incomplete_no_refit_payload_cache = copy.deepcopy(no_refit)
    incomplete_no_refit_payload_cache["portable_prediction_caches"]["caches"].pop()
    expect_contract_error(
        lambda: validate_training_outcome(
            incomplete_no_refit_payload_cache,
            f"{label}.incomplete_no_refit_payload_cache",
        ),
        "do not exactly match execution bundle cache records",
        f"{label}.incomplete_no_refit_payload_cache",
    )


def validate_dsl_training_recipe_contract(
    registry: Registry,
    schemas_by_id: dict[str, dict[str, Any]],
    recipe: Any,
    refusals: Any,
) -> None:
    """Check the recipe schema against its valid and refused fixtures."""

    schema = schemas_by_id[DSL_TRAINING_RECIPE_SCHEMA_ID]
    validate_draft_2020_instance(recipe, schema, registry, "DSL training recipe")
    # The schema admits these; only the compiler can refuse them.
    for case in refusals["compile_refusals"]:
        label = f"DSL training recipe {case['name']}"
        validate_draft_2020_instance(case["recipe"], schema, registry, label)
    for case in refusals["schema_refusals"]:
        label = f"DSL training recipe {case['name']}"
        try:
            validate_draft_2020_instance(case["recipe"], schema, registry, label)
        except ContractError:
            continue
        raise ContractError(f"{label} must fail its schema")


def validate_estimator_draft_2020_contracts(
    registry: Registry,
    schemas: dict[str, dict[str, Any]],
    parameter_patch: Any,
    output_binding: Any,
    training_refit: Any,
    training_no_refit: Any,
    replay_outcomes: list[tuple[Path, Any]],
    conformal_fixture: Any,
    label: str,
) -> None:
    instances: list[tuple[str, Any, str]] = [
        (PARAMETER_PATCH_SCHEMA_ID, parameter_patch, "parameter_patch"),
        (OUTPUT_BINDING_SCHEMA_ID, output_binding, "output_binding"),
        (TRAINING_OUTCOME_SCHEMA_ID, training_refit, "training_outcome_refit"),
        (TRAINING_OUTCOME_SCHEMA_ID, training_no_refit, "training_outcome_no_refit"),
        (
            CONFORMAL_CALIBRATION_SCHEMA_ID,
            conformal_fixture["calibration_artifact"],
            "conformal_calibration_artifact",
        ),
    ]
    instances.extend(
        (REPLAY_OUTCOME_SCHEMA_ID, value, path.name) for path, value in replay_outcomes
    )
    for schema_id, instance, instance_label in instances:
        require(schema_id in schemas, f"{label} registry is missing `{schema_id}`")
        validate_draft_2020_instance(
            instance,
            schemas[schema_id],
            registry,
            f"{label}.{instance_label}",
        )

    unknown_root = copy.deepcopy(training_refit)
    unknown_root["unexpected_runtime_field"] = True
    expect_contract_error(
        lambda: validate_draft_2020_instance(
            unknown_root,
            schemas[TRAINING_OUTCOME_SCHEMA_ID],
            registry,
            f"{label}.unknown_training_field",
        ),
        "Additional properties are not allowed",
        f"{label}.unknown_training_field",
    )
    unknown_binding = copy.deepcopy(training_refit)
    unknown_binding["outputs"][0]["binding"]["opaque_handle"] = "host:model:1"
    expect_contract_error(
        lambda: validate_draft_2020_instance(
            unknown_binding,
            schemas[TRAINING_OUTCOME_SCHEMA_ID],
            registry,
            f"{label}.unknown_output_binding_field",
        ),
        "Additional properties are not allowed",
        f"{label}.unknown_output_binding_field",
    )
