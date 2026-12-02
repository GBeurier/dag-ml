"""Validate W1 training requests, portable packages and their conformance evidence."""

from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry

from .common import (
    ContractError,
    dagml_tcv1_sha256,
    require,
    require_identifier,
    require_no_unknown_keys,
    require_non_empty_string,
    require_sha256,
    validate_draft_2020_instance,
)
from .evidence import validate_artifact_pack_schema_dependency_closure
from .paths import (
    CACHE_NAMESPACE_SCHEMA_ID,
    PARAMETER_PROJECTION_SCHEMA_ID,
    PORTABLE_PREDICTOR_PACKAGE_SCHEMA_ID,
    TRAINING_OUTCOME_SCHEMA_ID,
    TRAINING_REQUEST_SCHEMA_ID,
    W10_CAPABILITY_ORDER,
    W10_INFLUENCE_ORDER,
    W10_NAMESPACE_ORDER,
    W10_PHASE_ORDER,
)
from .plan import (
    _validate_controller_manifest_deserialize_shape,
    _validate_search_space_fingerprint,
    execution_plan_transitive_node_ids,
    validate_controller_manifest,
    validate_execution_plan,
)
from .training import (
    derive_replayable_phases,
    validate_bundle_prediction_cache_record,
    validate_bundle_prediction_requirement,
    validate_training_influence_against_plan,
    validate_training_outcome,
)
from .training_bindings import (
    validate_output_binding,
    validate_w10_data_identity,
    w10_fingerprint_without,
    w10_predictor_closure,
)
from .wire_encoding import (
    _norm_execution_bundle,
    _norm_output_binding,
    _norm_predictor_template,
    _normalize_execution_plan,
    _normalize_portable_predictor_package,
    _normalize_training_request,
)


def w10_selector_matches(selector: dict[str, Any], operator: Any) -> bool:
    if not isinstance(operator, (str, dict)):
        return False
    if isinstance(operator, str):
        descriptors: dict[str, list[str]] = {"aliases": [operator]}
    else:
        descriptors = {
            "aliases": [
                value
                for field in ("type", "ref", "class", "function")
                if isinstance((value := operator.get(field)), str)
            ],
            "types": [operator.get("type")],
            "refs": [operator.get("ref")],
            "classes": [operator.get("class")],
            "functions": [operator.get("function")],
        }
    for field in ("aliases", "types", "refs", "classes", "functions"):
        expected = {str(value).strip().lower() for value in selector.get(field, [])}
        actual = {
            str(value).strip().lower()
            for value in descriptors.get(field, [])
            if isinstance(value, str)
        }
        if expected & actual:
            return True
    operator_class = operator.get("class") if isinstance(operator, dict) else None
    return isinstance(operator_class, str) and any(
        operator_class.strip().lower().startswith(str(prefix).strip().lower())
        for prefix in selector.get("class_prefixes", [])
    )


def w10_controller_for_node(
    request: dict[str, Any], node: dict[str, Any]
) -> dict[str, Any]:
    explicit = node.get("metadata", {}).get("controller_id")
    if explicit is not None:
        candidates = [
            (0, manifest)
            for manifest in request["controller_manifests"]
            if manifest["controller_id"] == explicit
            and manifest["operator_kind"] == node["kind"]
        ]
    else:
        candidates = []
        for manifest in request["controller_manifests"]:
            if manifest["operator_kind"] != node["kind"]:
                continue
            selectors = manifest.get("operator_selectors", [])
            if selectors:
                if not any(
                    w10_selector_matches(selector, node.get("operator"))
                    for selector in selectors
                ):
                    continue
                rank = 0
            else:
                rank = 1
            candidates.append((rank, manifest))
    candidates.sort(
        key=lambda item: (
            item[0],
            item[1].get("priority", 0),
            item[1]["controller_id"],
        )
    )
    require(candidates, f"W1 training node `{node['id']}` has no generic controller")
    if len(candidates) > 1:
        require(
            (candidates[0][0], candidates[0][1].get("priority", 0))
            != (candidates[1][0], candidates[1][1].get("priority", 0)),
            f"W1 training node `{node['id']}` has ambiguous controllers",
        )
    return candidates[0][1]


def validate_w10_parameter_patches(request: dict[str, Any], label: str) -> None:
    patches = request["parameter_patches"]
    policies = request["patch_policies"]
    graph_nodes = {node["id"]: node for node in request["graph"]["nodes"]}
    patch_keys: list[tuple[str, int, tuple[str, ...]]] = []
    for index, patch in enumerate(patches):
        path = patch["path"]
        require(
            isinstance(path, list)
            and path
            and all(
                isinstance(segment, str) and bool(segment.strip()) and segment != "-"
                for segment in path
            ),
            f"{label}.parameter_patches[{index}].path is invalid",
        )
        require(
            patch["node_id"] in graph_nodes,
            f"{label}.parameter patch references unknown node",
        )
        patch_keys.append(
            (
                patch["node_id"],
                W10_NAMESPACE_ORDER[patch["namespace"]],
                tuple(path),
            )
        )
    require(
        patch_keys == sorted(patch_keys) and len(patch_keys) == len(set(patch_keys)),
        f"{label}.parameter patches must be sorted and unique",
    )
    for left, right in zip(patch_keys, patch_keys[1:]):
        if left[:2] != right[:2]:
            continue
        shorter, longer = sorted((left[2], right[2]), key=len)
        require(
            longer[: len(shorter)] != shorter,
            f"{label}.parameter patches contain a parent/child conflict",
        )
    policy_ids = [policy["node_id"] for policy in policies]
    require(
        policy_ids == sorted(set(policy_ids)),
        f"{label}.patch policies must be sorted and unique",
    )
    require(
        policy_ids == sorted({patch["node_id"] for patch in patches}),
        f"{label}.patch policies must exactly cover patched nodes",
    )
    allowed = {
        policy["node_id"]: set(policy["allowed_namespaces"]) for policy in policies
    }
    for policy in policies:
        namespaces = policy["allowed_namespaces"]
        require(
            namespaces == sorted(set(namespaces), key=W10_NAMESPACE_ORDER.__getitem__),
            f"{label}.allowed_namespaces are not in canonical BTreeSet wire order",
        )
        require(
            policy["node_id"] in graph_nodes,
            f"{label}.patch policy references unknown node",
        )
    roots = {
        node_id: {
            "operator": copy.deepcopy(node.get("params", {})),
            "fit": {},
            "control": {},
            "structural": {},
        }
        for node_id, node in graph_nodes.items()
    }
    for patch in patches:
        require(
            patch["namespace"] in allowed[patch["node_id"]],
            f"{label}.parameter namespace is forbidden by patch policy",
        )
        cursor = roots[patch["node_id"]][patch["namespace"]]
        for segment in patch["path"][:-1]:
            require(
                segment in cursor and isinstance(cursor[segment], dict),
                f"{label}.parameter patch has missing/non-object intermediate path",
            )
            cursor = cursor[segment]
        cursor[patch["path"][-1]] = copy.deepcopy(patch["value"])


def w10_base_influence_kind(
    request: dict[str, Any], node_id: str, manifest: dict[str, Any]
) -> str | None:
    if manifest["fit_scope"] in {"stateless", "inference_only"}:
        return None
    oof_consumers = {
        edge["target"]["node_id"]
        for edge in request["graph"].get("edges", [])
        if edge["contract"].get("requires_oof") is True
    }
    if node_id in oof_consumers or "trains_aggregation" in manifest["capabilities"]:
        return "trained_meta_aggregation"
    node = next(node for node in request["graph"]["nodes"] if node["id"] == node_id)
    if node["kind"] == "model":
        return "model_fit"
    if node["kind"] == "tuner":
        return "hpo_selection"
    return "transform_fit"


def validate_w10_influence_requirements(
    request: dict[str, Any], closure: list[str], label: str
) -> None:
    fold_set = request["campaign"]["split_invocation"]["fold_set"]
    all_samples = set(fold_set["sample_ids"])
    folds = {fold["fold_id"]: fold for fold in fold_set["folds"]}
    nodes = {node["id"]: node for node in request["graph"]["nodes"]}
    expected: dict[tuple[str, str, str, str | None], set[str]] = {}
    capability_kinds = {
        "performs_internal_tuning": "hpo_selection",
        "uses_early_stopping": "early_stopping",
        "uses_training_weights": "weighting_resampling",
    }
    for node_id in closure:
        manifest = w10_controller_for_node(request, nodes[node_id])
        base_kind = w10_base_influence_kind(request, node_id, manifest)
        if base_kind is None:
            continue
        kinds = {
            kind
            for capability, kind in capability_kinds.items()
            if capability in manifest["capabilities"]
        }
        if base_kind == "hpo_selection":
            kinds.discard("hpo_selection")
        if "FIT_CV" in manifest["supported_phases"]:
            for fold in folds.values():
                for kind in kinds:
                    expected[(node_id, kind, "FIT_CV", fold["fold_id"])] = set(
                        fold["train_sample_ids"]
                    )
        if request["options"]["refit"] and "REFIT" in manifest["supported_phases"]:
            for kind in kinds:
                expected[(node_id, kind, "REFIT", None)] = set(all_samples)
    previous: tuple[int, str, str] | None = None
    actual: set[tuple[str, str, str, str | None]] = set()
    for index, requirement in enumerate(request["influence_requirements"]):
        item_label = f"{label}.influence_requirements[{index}]"
        order_key = (
            W10_INFLUENCE_ORDER[requirement["kind"]],
            requirement["scope_id"],
            requirement["node_id"],
        )
        require(
            previous is None or previous < order_key,
            f"{label}.influence requirements are not canonically sorted",
        )
        previous = order_key
        physical_sample_ids = requirement["physical_sample_ids"]
        require(
            physical_sample_ids == sorted(set(physical_sample_ids))
            and bool(physical_sample_ids),
            f"{item_label}.physical_sample_ids must be sorted and unique",
        )
        slot = (
            requirement["node_id"],
            requirement["kind"],
            requirement["phase"],
            requirement["fold_id"],
        )
        require(
            slot in expected,
            f"{item_label} is not required by active controller capabilities",
        )
        samples = set(physical_sample_ids)
        eligible = expected[slot]
        if not samples <= eligible:
            fold = folds.get(requirement["fold_id"])
            if fold and samples & set(fold["validation_sample_ids"]):
                raise ContractError(f"{item_label} leaks outer validation samples")
            raise ContractError(
                f"{item_label} uses samples outside its training cohort"
            )
        if requirement["kind"] == "weighting_resampling":
            require(
                samples == eligible,
                f"{item_label} must cover its complete fit cohort",
            )
        if requirement["kind"] == "early_stopping":
            require(
                len(samples) < len(eligible),
                f"{item_label} must be a strict training-cohort subset",
            )
        require(slot not in actual, f"{item_label} duplicates a capability slot")
        actual.add(slot)
    require(
        actual == set(expected),
        f"{label}.influence requirements do not exactly cover active capability scopes",
    )


def validate_w10_manifest_wire(manifest: dict[str, Any], label: str) -> None:
    phases = manifest["supported_phases"]
    capabilities = manifest.get("capabilities", [])
    require(
        phases == sorted(set(phases), key=W10_PHASE_ORDER.__getitem__),
        f"{label}.supported_phases are not in canonical BTreeSet wire order",
    )
    require(
        capabilities == sorted(set(capabilities), key=W10_CAPABILITY_ORDER.__getitem__),
        f"{label}.capabilities are not in canonical BTreeSet wire order",
    )
    for selector_index, selector in enumerate(manifest.get("operator_selectors", [])):
        for field, values in selector.items():
            require(
                values == sorted(set(values)),
                f"{label}.operator_selectors[{selector_index}].{field} is not canonical",
            )


def w10_resolve_output_port(
    output: dict[str, Any], graph: dict[str, Any], label: str
) -> str:
    node = next(
        (node for node in graph["nodes"] if node["id"] == output["node_id"]),
        None,
    )
    require(node is not None, f"{label} references an unknown output node")
    prediction_ports = [
        port["name"]
        for port in node["ports"]["outputs"]
        if port["kind"] == "prediction"
    ]
    port_name = output.get("port_name")
    if port_name is None:
        require(
            len(prediction_ports) == 1,
            f"{label} output port is ambiguous or absent",
        )
        return prediction_ports[0]
    require(
        port_name in prediction_ports,
        f"{label}.port_name is not a prediction output",
    )
    return port_name


def validate_w10_training_request(request: Any, label: str) -> None:
    require(isinstance(request, dict), f"{label} must be an object")
    _normalize_training_request(request)  # fail closed on serde container types
    require_no_unknown_keys(
        request["options"],
        {
            "refit",
            "refit_strategy",
            "seed",
            "selection",
            "selection_output_id",
            "outputs",
            "scheduler",
            "resources",
            "artifacts",
        },
        f"{label}.options",
    )
    require(
        request["request_fingerprint"]
        == w10_fingerprint_without(request, "request_fingerprint"),
        f"{label}.request_fingerprint mismatch",
    )
    _validate_search_space_fingerprint(request["graph"], request["campaign"], label)
    controller_ids = [
        manifest["controller_id"] for manifest in request["controller_manifests"]
    ]
    require(
        controller_ids == sorted(set(controller_ids)),
        f"{label}.controller manifests must be sorted and unique",
    )
    for index, manifest in enumerate(request["controller_manifests"]):
        _validate_controller_manifest_deserialize_shape(
            manifest, f"{label}.controller_manifests[{index}]"
        )
        validate_controller_manifest(manifest, f"{label}.controller_manifests[{index}]")
        validate_w10_manifest_wire(manifest, f"{label}.controller_manifests[{index}]")
    bindings = {
        f"{binding['node_id']}.{binding['input_name']}": binding
        for values in request["campaign"].get("data_bindings", {}).values()
        for binding in values
    }
    identities = [
        validate_w10_data_identity(identity, f"{label}.data_identities[{index}]")
        for index, identity in enumerate(request["data_identities"])
    ]
    identity_keys = [identity["requirement_key"] for identity in identities]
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
            f"{label}.data identity does not match data binding fingerprints",
        )
    validate_w10_parameter_patches(request, label)
    options = request["options"]
    require(
        options["seed"] == request["campaign"]["root_seed"],
        f"{label}.options.seed differs from campaign.root_seed",
    )
    require(
        options["scheduler"]["workers"] <= options["resources"]["cpu_threads"],
        f"{label}.scheduler workers exceeds cpu_threads",
    )
    gpu_devices = options["resources"]["gpu_devices"]
    require(
        gpu_devices == sorted(set(gpu_devices)),
        f"{label}.resources.gpu_devices must be sorted and unique",
    )
    output_ids = [output["output_id"] for output in options["outputs"]]
    require(
        output_ids == sorted(set(output_ids)),
        f"{label}.outputs must be strictly sorted by output_id and unique",
    )
    coordinates: set[tuple[str, str]] = set()
    output_nodes: list[str] = []
    graph_nodes = {node["id"]: node for node in request["graph"]["nodes"]}
    for index, output in enumerate(options["outputs"]):
        require(
            "unit_level" in output,
            f"{label}.outputs[{index}].unit_level must be explicit",
        )
        if output["prediction_level"] == "sample":
            require(
                output.get("unit_level") == "physical_sample",
                f"{label}.outputs[{index}].unit_level must be physical_sample for sample predictions",
            )
        elif output["prediction_level"] in {"target", "group"}:
            require(
                output.get("unit_level") is None,
                f"{label}.outputs[{index}].unit_level must be null for target/group predictions",
            )
        class_labels = output["class_labels"]
        if output["prediction_kind"] == "class_probability":
            require(
                all(bool(labels) for labels in class_labels),
                f"{label}.outputs[{index}].class labels must be non-empty for class_probability",
            )
        elif output["prediction_kind"] == "regression_point":
            require(
                all(not labels for labels in class_labels),
                f"{label}.outputs[{index}].regression class vocabularies must be empty",
            )
        port_name = w10_resolve_output_port(
            output, request["graph"], f"{label}.outputs[{index}]"
        )
        coordinate = (output["node_id"], port_name)
        require(
            coordinate not in coordinates,
            f"{label}.outputs duplicate producer/port coordinates",
        )
        coordinates.add(coordinate)
        output_nodes.append(output["node_id"])
    require_identifier(
        options["selection_output_id"], f"{label}.options.selection_output_id"
    )
    selection_outputs = [
        output
        for output in options["outputs"]
        if output["output_id"] == options["selection_output_id"]
    ]
    require(
        len(selection_outputs) == 1,
        f"{label}.selection_output_id does not identify a declared output",
    )
    selection_output = selection_outputs[0]
    selection_node = graph_nodes[selection_output["node_id"]]
    selection_manifest = w10_controller_for_node(request, selection_node)
    require(
        "FIT_CV" in selection_manifest["supported_phases"],
        f"{label}.selection output is not scorable in FIT_CV",
    )
    prediction_ports = [
        port
        for port in selection_node["ports"]["outputs"]
        if port["kind"] == "prediction"
    ]
    require(
        len(prediction_ports) == 1,
        f"{label}.selection output producer must expose exactly one prediction port",
    )
    campaign_level = request["campaign"]["aggregation_policy"]["selection_metric_level"]
    require(
        selection_output["prediction_level"] == campaign_level,
        f"{label}.selection output does not match campaign selection_metric_level",
    )
    required_level = options["selection"].get("required_metric_level")
    require(
        required_level is None or required_level == campaign_level,
        f"{label}.selection output does not match required_metric_level",
    )
    metric = options["selection"]["metric"]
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
        },
    }
    prediction_kind_label = {
        "regression_point": "RegressionPoint",
        "class_label": "ClassLabel",
        "class_probability": "ClassProbability",
        "decision_score": "DecisionScore",
    }[selection_output["prediction_kind"]]
    require(
        (metric["name"], metric["objective"])
        in supported_metric.get(selection_output["prediction_kind"], set()),
        f"{label}.selection metric is not supported for {prediction_kind_label}",
    )
    closure = w10_predictor_closure(request["graph"], output_nodes)
    for output_node in output_nodes:
        manifest = w10_controller_for_node(request, graph_nodes[output_node])
        require(
            "emits_predictions" in manifest["capabilities"],
            f"{label}.output controller does not emit predictions",
        )
    validate_w10_influence_requirements(request, closure, label)
    require(
        dagml_tcv1_sha256(request)
        == dagml_tcv1_sha256(_normalize_training_request(request)),
        f"{label} wire content does not match its typed Rust serde representation",
    )


def validate_w10_cache_namespace(namespace: Any, label: str) -> None:
    require(isinstance(namespace, dict), f"{label} must be an object")
    require(namespace["phase"] == "FIT_CV", f"{label} is FIT_CV-only")
    expected_key = (
        f"{namespace['producer_node_id']}.{namespace['source_port_name']}->"
        f"{namespace['consumer_node_id']}.{namespace['target_port_name']}"
    )
    require(
        namespace["prediction_requirement_key"] == expected_key,
        f"{label}.prediction_requirement_key mismatch",
    )
    require(
        namespace["namespace_fingerprint"]
        == w10_fingerprint_without(namespace, "namespace_fingerprint"),
        f"{label}.namespace_fingerprint mismatch",
    )


def validate_w10_parameter_projection(projection: Any, label: str) -> None:
    require(isinstance(projection, dict), f"{label} must be an object")
    require(
        projection["requires_recompile"] == (projection["structural_patch_count"] > 0),
        f"{label}.requires_recompile mismatch",
    )
    require(
        projection["projection_fingerprint"]
        == w10_fingerprint_without(projection, "projection_fingerprint"),
        f"{label}.projection_fingerprint mismatch",
    )


def w10_contains_runtime_handle(value: Any) -> bool:
    if isinstance(value, list):
        return any(w10_contains_runtime_handle(member) for member in value)
    if not isinstance(value, dict):
        return False
    if any(
        key.lower() == "handle"
        or key.lower().endswith("_handle")
        or key.lower().endswith("_handles")
        for key in value
    ):
        return True
    return any(w10_contains_runtime_handle(member) for member in value.values())


def w10_validate_portable_uri(uri: Any, label: str) -> None:
    require_non_empty_string(uri, label)
    require(not uri.startswith(("/", "\\")), f"{label} must be relative")
    require(
        not (len(uri) >= 2 and uri[0].isalpha() and uri[1] == ":"),
        f"{label} must be relative",
    )
    segments = re.split(r"[/\\]", uri)
    require(":" not in segments[0], f"{label} must not contain a scheme")
    require(".." not in segments, f"{label} must not traverse parents")


def validate_w10_bundle_data_requirements_against_plan(
    bundle: dict[str, Any], plan: dict[str, Any], label: str
) -> None:
    expected: dict[str, dict[str, Any]] = {}
    for node_id, node_plan in plan["node_plans"].items():
        for binding in node_plan.get("data_bindings", []):
            key = f"{node_id}.{binding['input_name']}"
            require(key not in expected, f"{label} duplicate plan data requirement")
            expected[key] = binding
    actual: dict[str, dict[str, Any]] = {}
    for index, requirement in enumerate(bundle.get("data_requirements", [])):
        key = f"{requirement['node_id']}.{requirement['input_name']}"
        require(
            key not in actual,
            f"{label}.data_requirements[{index}] duplicates `{key}`",
        )
        actual[key] = requirement
    require(
        set(actual) == set(expected),
        f"{label}.data_requirements do not exactly cover plan data bindings",
    )
    for key, requirement in actual.items():
        binding = expected[key]
        for field in (
            "node_id",
            "input_name",
            "schema_fingerprint",
            "plan_fingerprint",
            "relation_fingerprint",
            "output_representation",
            "feature_set_id",
        ):
            require(
                requirement.get(field) == binding.get(field),
                f"{label}.data_requirements[{key}].{field} does not match plan",
            )


def validate_w10_bundle_selection_and_prediction_links(
    bundle: dict[str, Any], label: str
) -> None:
    selections = bundle.get("selections")
    require(isinstance(selections, dict), f"{label}.selections must be an object")
    for key, decision in selections.items():
        ranked = decision.get("ranked_candidates")
        require(
            isinstance(ranked, list) and bool(ranked),
            f"{label}.selections[{key}].ranked_candidates must be non-empty",
        )
        require(
            ranked[0].get("candidate_id") == decision.get("selected_candidate_id"),
            f"{label}.selections[{key}] first ranked candidate does not match selected candidate",
        )

    requirements = [
        validate_bundle_prediction_requirement(
            requirement, f"{label}.prediction_requirements[{index}]"
        )
        for index, requirement in enumerate(bundle.get("prediction_requirements", []))
    ]
    records = [
        validate_bundle_prediction_cache_record(
            record, f"{label}.prediction_caches[{index}]"
        )
        for index, record in enumerate(bundle.get("prediction_caches", []))
    ]
    requirements_by_key = {
        requirement["requirement_key"]: requirement for requirement in requirements
    }
    records_by_key = {record["requirement_key"]: record for record in records}
    require(
        len(requirements_by_key) == len(requirements),
        f"{label}.prediction_requirements contain duplicates",
    )
    require(
        len(records_by_key) == len(records),
        f"{label}.prediction_caches contain duplicates",
    )
    require(
        set(records_by_key) == set(requirements_by_key),
        f"{label}.prediction_caches do not exactly cover requirements",
    )
    for key, record in records_by_key.items():
        requirement = requirements_by_key[key]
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
                f"{label}.prediction_caches[{key}].{field} does not match requirement",
            )


def validate_w10_portable_package(package: Any, label: str) -> None:
    require(isinstance(package, dict), f"{label} must be an object")
    _normalize_portable_predictor_package(
        package
    )  # fail closed on serde container types
    require(
        package["package_fingerprint"]
        == w10_fingerprint_without(package, "package_fingerprint"),
        f"{label}.package_fingerprint mismatch",
    )
    require(
        not w10_contains_runtime_handle(package), f"{label} contains runtime handles"
    )
    template = package["template"]
    require(
        template["template_fingerprint"]
        == w10_fingerprint_without(
            _norm_predictor_template(template), "template_fingerprint"
        ),
        f"{label}.template fingerprint mismatch",
    )
    for controller_id, manifest in template["controller_manifests"].items():
        _validate_controller_manifest_deserialize_shape(
            manifest, f"{label}.template.controller_manifests[{controller_id}]"
        )
        require(
            controller_id == manifest["controller_id"],
            f"{label}.template controller key mismatch",
        )
    plan = package["effective_plan"]
    # A portable package is a deployable predictor: independently re-validate the
    # embedded plan (graph topology, manifests, node-plan/manifest copies,
    # adjacency, params fingerprints) instead of trusting the outcome crosslink.
    validate_execution_plan(plan, f"{label}.effective_plan")
    require(
        template["graph"] == plan["graph_plan"]["graph"]
        and template["campaign"] == plan["campaign"]
        and template["controller_manifests"] == plan["controller_manifests"],
        f"{label}.template does not exactly match effective plan",
    )
    outcome = package["training_outcome"]
    bundle = package["execution_bundle"]
    validate_w10_bundle_data_requirements_against_plan(
        bundle, plan, f"{label}.execution_bundle"
    )
    validate_w10_bundle_selection_and_prediction_links(
        bundle, f"{label}.execution_bundle"
    )
    require(
        package["training_request_fingerprint"]
        == outcome["training_request_fingerprint"],
        f"{label}.request fingerprint is not cross-linked",
    )
    require(
        dagml_tcv1_sha256(_normalize_execution_plan(plan))
        == outcome["effective_plan_fingerprint"],
        f"{label}.effective plan crosslink mismatch",
    )
    require(
        bundle["bundle_id"] == outcome["execution_bundle_id"],
        f"{label}.bundle crosslink mismatch",
    )
    require(
        dagml_tcv1_sha256(_norm_execution_bundle(bundle))
        == outcome["execution_bundle_fingerprint"],
        f"{label}.execution bundle content is not cross-linked",
    )
    require(
        bundle["plan_id"] == plan["id"]
        and bundle["graph_fingerprint"] == plan["graph_fingerprint"]
        and bundle["campaign_fingerprint"] == plan["campaign_fingerprint"]
        and bundle["controller_fingerprint"] == plan["controller_fingerprint"],
        f"{label}.bundle does not match effective plan fingerprints",
    )
    # Mirror ExecutionBundle::validate_against_plan (and RefitArtifactRecord::
    # validate): a re-signed package must not forge refit-artifact provenance.
    # Each record's node must exist in the plan, and its controller_id, nested
    # artifact.controller_id and params_fingerprint must match the owning NodePlan
    # (the effective plan is materialized, so the expected params fingerprint is
    # the node plan's own params_fingerprint).
    package_node_plans = plan["node_plans"]
    for artifact_index, artifact_record in enumerate(bundle.get("refit_artifacts", [])):
        artifact_record_label = (
            f"{label}.execution_bundle.refit_artifacts[{artifact_index}]"
        )
        artifact_node_id = artifact_record["node_id"]
        require(
            artifact_node_id in package_node_plans,
            f"{artifact_record_label} references unknown node {artifact_node_id}",
        )
        artifact_node_plan = package_node_plans[artifact_node_id]
        require(
            artifact_record["artifact"]["controller_id"]
            == artifact_record["controller_id"],
            f"{artifact_record_label} nested artifact controller does not match record controller",
        )
        require(
            artifact_record["controller_id"] == artifact_node_plan["controller_id"],
            f"{artifact_record_label} artifact controller does not match plan",
        )
        require(
            artifact_record["params_fingerprint"]
            == artifact_node_plan["params_fingerprint"],
            f"{artifact_record_label} artifact params do not match plan",
        )
    bindings = package["output_bindings"]
    binding_ids = [binding["binding_id"] for binding in bindings]
    require(binding_ids == sorted(set(binding_ids)), f"{label}.bindings are not sorted")
    coordinates: set[tuple[str, str]] = set()
    for binding in bindings:
        validate_output_binding(
            binding, f"{label}.output_binding[{binding['binding_id']}]"
        )
        require(
            binding["binding_fingerprint"]
            == w10_fingerprint_without(
                _norm_output_binding(binding), "binding_fingerprint"
            ),
            f"{label}.output binding fingerprint mismatch",
        )
        coordinate = (binding["node_id"], binding["port_name"])
        require(
            coordinate not in coordinates, f"{label} binds an output more than once"
        )
        coordinates.add(coordinate)
        w10_resolve_output_port(
            binding,
            plan["graph_plan"]["graph"],
            f"{label}.output binding `{binding['binding_id']}`",
        )
        if binding["prediction_source"] == "final_refit":
            require(
                bool(bundle["refit_artifacts"]),
                f"{label}.final_refit binding requires refit artifacts",
            )
    require(
        [binding["binding_fingerprint"] for binding in bindings]
        == outcome["output_binding_fingerprints"],
        f"{label}.output binding crosslink mismatch",
    )
    influence = package["training_influence"]
    require(
        influence["manifest_fingerprint"]
        == w10_fingerprint_without(influence, "manifest_fingerprint"),
        f"{label}.influence fingerprint mismatch",
    )
    require(
        influence["manifest_fingerprint"] == outcome["training_influence_fingerprint"],
        f"{label}.influence outcome crosslink mismatch",
    )
    previous: tuple[int, str, tuple[int, str]] | None = None
    for entry in influence["entries"]:
        node_key = (0, "") if entry["node_id"] is None else (1, entry["node_id"])
        key = (W10_INFLUENCE_ORDER[entry["kind"]], entry["scope_id"], node_key)
        require(
            previous is None or previous < key,
            f"{label}.influence entries are not canonically sorted",
        )
        previous = key
        for field in ("physical_sample_ids", "origin_sample_ids", "group_ids"):
            values = entry[field]
            require(
                values == sorted(set(values))
                and (field != "physical_sample_ids" or bool(values)),
                f"{label}.influence {field} must be sorted and unique",
            )
    closure = sorted(
        execution_plan_transitive_node_ids(
            plan,
            {binding["node_id"] for binding in bindings},
            label,
        )
    )
    require(
        package["predictor_node_ids"] == closure,
        f"{label}.predictor closure mismatch",
    )
    # A portable package must independently prove PREDICT-replayability from its
    # own plan/closure/retained artifacts — never infer it from an outcome claim.
    # PREDICT replay never consumes OOF payloads, so no portable caches are read.
    require(
        "PREDICT"
        in derive_replayable_phases(plan, set(closure), True, bundle, None, label),
        f"{label} is not PREDICT-replayable: its predictor closure does not "
        "support PREDICT with self-contained retained artifacts",
    )
    require(
        all(
            entry["node_id"] is None or entry["node_id"] in closure
            for entry in influence["entries"]
        ),
        f"{label}.influence references node outside predictor closure",
    )
    validate_training_influence_against_plan(influence, plan, set(closure), label)
    requirements = {
        f"{requirement['node_id']}.{requirement['input_name']}": requirement
        for requirement in package["execution_bundle"]["data_requirements"]
    }
    identities = [
        validate_w10_data_identity(identity, f"{label}.data_identities[{index}]")
        for index, identity in enumerate(package["data_identities"])
    ]
    identity_keys = [identity["requirement_key"] for identity in identities]
    require(
        identity_keys == sorted(set(identity_keys)),
        f"{label}.data identities must be sorted by requirement_key",
    )
    require(identity_keys == sorted(requirements), f"{label}.data identity coverage")
    for identity in identities:
        requirement = requirements[identity["requirement_key"]]
        require(
            identity["schema_fingerprint"] == requirement["schema_fingerprint"]
            and identity["plan_fingerprint"] == requirement["plan_fingerprint"]
            and identity["relation_fingerprint"]
            == requirement.get("relation_fingerprint")
            == influence["relation_fingerprint"],
            f"{label}.data identity does not match bundle fingerprints",
        )
    require(
        dagml_tcv1_sha256(identities) == outcome["data_identities_fingerprint"],
        f"{label}.data identity content is not cross-linked",
    )
    records = {
        record["artifact"]["id"]: record
        for record in package["execution_bundle"]["refit_artifacts"]
    }
    artifact_ids = [binding["artifact_id"] for binding in package["artifact_bindings"]]
    require(
        artifact_ids == sorted(set(artifact_ids)) == sorted(records),
        f"{label}.artifact coverage/order",
    )
    for binding in package["artifact_bindings"]:
        record = records[binding["artifact_id"]]
        artifact = record["artifact"]
        if binding["load_mode"] == "native_portable":
            require(
                artifact.get("backend") is not None
                and artifact.get("uri") is not None
                and artifact.get("content_fingerprint") is not None,
                f"{label}.native artifact is not portable",
            )
            require_sha256(
                artifact["content_fingerprint"],
                f"{label}.native artifact content_fingerprint",
            )
            w10_validate_portable_uri(artifact["uri"], f"{label}.native artifact uri")
            require(
                plan["node_plans"][record["node_id"]]["artifact_policy"] != "host_only",
                f"{label}.host_only artifact is not native portable",
            )
        else:
            require(
                package["fitted_artifact_mode"] == "allow_host_sidecar",
                f"{label}.portable_required package forbids host sidecar",
            )
    require(
        dagml_tcv1_sha256(package)
        == dagml_tcv1_sha256(_normalize_portable_predictor_package(package)),
        f"{label} wire content does not match its typed Rust serde representation",
    )


def w10_semantic_validator(contract: str) -> Any:
    validators = {
        "training_request": validate_w10_training_request,
        "cache_namespace": validate_w10_cache_namespace,
        "parameter_projection": validate_w10_parameter_projection,
        "portable_predictor_package": validate_w10_portable_package,
        "training_outcome": validate_training_outcome,
    }
    require(contract in validators, f"unknown W1 training contract `{contract}`")
    validator = validators[contract]
    return lambda document: validator(document, f"W1 {contract}")


def validate_w10_training_snapshot(
    registry: Registry,
    schemas_by_id: dict[str, dict[str, Any]],
    positive_fixtures: dict[str, Any],
    negatives: Any,
) -> None:
    """Validate the W1-0 schemas, deterministic fixtures and semantic refusals."""

    fixture_contracts = {
        "training_request_refit.v1.json": (
            TRAINING_REQUEST_SCHEMA_ID,
            "training_request",
        ),
        "training_request_no_refit.v1.json": (
            TRAINING_REQUEST_SCHEMA_ID,
            "training_request",
        ),
        "training_request_active_influence.v1.json": (
            TRAINING_REQUEST_SCHEMA_ID,
            "training_request",
        ),
        "training_request_package_refit.v1.json": (
            TRAINING_REQUEST_SCHEMA_ID,
            "training_request",
        ),
        "cache_namespace_fit_cv.v1.json": (
            CACHE_NAMESPACE_SCHEMA_ID,
            "cache_namespace",
        ),
        "parameter_projection_empty.v1.json": (
            PARAMETER_PROJECTION_SCHEMA_ID,
            "parameter_projection",
        ),
        "portable_predictor_package.v1.json": (
            PORTABLE_PREDICTOR_PACKAGE_SCHEMA_ID,
            "portable_predictor_package",
        ),
        "training_outcome_refit.v1.json": (
            TRAINING_OUTCOME_SCHEMA_ID,
            "training_outcome",
        ),
    }
    for filename, (schema_id, contract) in fixture_contracts.items():
        require(
            schema_id in schemas_by_id, f"W1 schema `{schema_id}` is not registered"
        )
        document = positive_fixtures[filename]
        validate_draft_2020_instance(
            document,
            schemas_by_id[schema_id],
            registry,
            f"W1 positive fixture {filename}",
        )
        w10_semantic_validator(contract)(document)
    namespace = positive_fixtures["cache_namespace_fit_cv.v1.json"]
    package = positive_fixtures["portable_predictor_package.v1.json"]
    matching_identities = [
        identity
        for identity in package["data_identities"]
        if identity["requirement_key"] == namespace["data_requirement_key"]
    ]
    require(
        len(matching_identities) == 1
        and matching_identities[0]["identity_fingerprint"]
        == namespace["data_identity_fingerprint"],
        "W1 cache namespace does not bind one complete package data identity",
    )
    require(
        package["training_request_fingerprint"]
        == positive_fixtures["training_request_package_refit.v1.json"][
            "request_fingerprint"
        ],
        "W1 portable package does not bind the committed refit request",
    )
    outcome_fixture = positive_fixtures["training_outcome_refit.v1.json"]
    require(
        package["training_outcome"]["outcome_fingerprint"]
        == outcome_fixture["outcome_fingerprint"]
        and package["training_outcome"]["training_request_fingerprint"]
        == outcome_fixture["training_request_fingerprint"]
        and package["data_identities"] == outcome_fixture["data_identities"],
        "W1 portable package does not bind the committed training outcome",
    )
    require(
        isinstance(negatives, dict)
        and negatives.get("schema_version") == 1
        and isinstance(negatives.get("cases"), list)
        and negatives["cases"],
        "W1 negative fixture is malformed",
    )
    schema_by_contract = {
        "training_request": TRAINING_REQUEST_SCHEMA_ID,
        "cache_namespace": CACHE_NAMESPACE_SCHEMA_ID,
        "portable_predictor_package": PORTABLE_PREDICTOR_PACKAGE_SCHEMA_ID,
        "training_outcome": TRAINING_OUTCOME_SCHEMA_ID,
    }
    seen: set[str] = set()
    for case in negatives["cases"]:
        case_id = case.get("id")
        require_non_empty_string(case_id, "W1 negative case id")
        require(case_id not in seen, f"duplicate W1 negative id `{case_id}`")
        seen.add(case_id)
        contract = case["contract"]
        document = case["document"]
        fingerprint_field = {
            "training_request": "request_fingerprint",
            "cache_namespace": "namespace_fingerprint",
            "portable_predictor_package": "package_fingerprint",
            "training_outcome": "outcome_fingerprint",
        }[contract]
        require(
            document[fingerprint_field]
            == w10_fingerprint_without(document, fingerprint_field),
            f"W1 negative `{case_id}` is not re-fingerprinted",
        )
        schema = schemas_by_id[schema_by_contract[contract]]
        validator = Draft202012Validator(schema, registry=registry)
        schema_errors = list(validator.iter_errors(document))
        semantic_error = ""
        try:
            w10_semantic_validator(contract)(document)
        except (ContractError, KeyError, IndexError, TypeError) as exc:
            semantic_error = str(exc)
        require(schema_errors or semantic_error, f"W1 negative `{case_id}` passed")
        combined = "\n".join(error.message for error in schema_errors)
        combined = f"{combined}\n{semantic_error}".lower()
        expected_error = case.get("expected_error")
        require_non_empty_string(
            expected_error, f"W1 negative `{case_id}` expected_error"
        )
        require(
            expected_error.lower() in combined,
            f"W1 negative `{case_id}` failed for the wrong cause: {combined}",
        )


def validate_w10_training_pack(
    pack: Any, negatives: dict[str, Any], *, root: Path
) -> None:
    require(isinstance(pack, dict), "W1 training conformance pack must be an object")
    require(
        set(pack)
        == {
            "schema_version",
            "pack_id",
            "hash_algorithm",
            "canonical_profile",
            "artifacts",
            "positive_fixture_ids",
            "negative_case_ids",
            "pack_checksum",
        },
        "W1 training conformance pack fields drifted",
    )
    require(pack["schema_version"] == 1, "W1 training pack version must be 1")
    require(
        pack["pack_id"] == "dag-ml.training-contracts.v1",
        "W1 training pack id drifted",
    )
    require(
        pack["hash_algorithm"] == "sha256-file-bytes",
        "W1 training pack hash algorithm drifted",
    )
    require(
        pack["canonical_profile"] == "DAG-ML TCV1",
        "W1 training pack canonical profile drifted",
    )
    artifacts = pack["artifacts"]
    require(isinstance(artifacts, list) and artifacts, "W1 training pack is empty")
    paths = [entry.get("path") for entry in artifacts]
    require(paths == sorted(set(paths)), "W1 training pack paths are not canonical")
    resolved_root = root.resolve()
    for index, entry in enumerate(artifacts):
        entry_label = f"W1 training pack artifact[{index}]"
        require(
            set(entry) == {"path", "sha256", "kind"},
            f"{entry_label} fields drifted",
        )
        require_non_empty_string(entry["kind"], f"{entry_label}.kind")
        require_sha256(entry["sha256"], f"{entry_label}.sha256")
        raw_path = entry["path"]
        require(
            "\\" not in raw_path,
            f"{entry_label}.path must use portable separators",
        )
        relative = Path(entry["path"])
        require(
            not relative.is_absolute()
            and relative.as_posix() == raw_path
            and all(part not in {"", ".", ".."} for part in relative.parts),
            f"{entry_label}.path is not canonical or contains traversal",
        )
        path_cursor = root
        for part in relative.parts:
            path_cursor /= part
            require(
                not path_cursor.is_symlink(),
                f"{entry_label}.path must not traverse or name a symbolic link",
            )
        resolved = (root / relative).resolve()
        require(
            resolved.is_relative_to(resolved_root),
            f"{entry_label}.path escapes the repository root",
        )
        require(resolved.is_file(), f"{entry_label}.path is missing")
        require(
            hashlib.sha256(resolved.read_bytes()).hexdigest() == entry["sha256"],
            f"{entry_label}.sha256 does not match file bytes",
        )
    validate_artifact_pack_schema_dependency_closure(paths, "W1 training pack", root=root)
    required_paths = {
        "docs/contracts/abi_snapshot.v1.json",
        "docs/contracts/training_request.schema.json",
        "docs/contracts/cache_namespace.schema.json",
        "docs/contracts/conformal_presentation.v1.schema.json",
        "docs/contracts/coordinator_data_plan_envelope.v2.schema.json",
        "docs/contracts/parameter_projection.schema.json",
        "docs/contracts/portable_predictor_package.schema.json",
        "docs/contracts/training_outcome.schema.json",
        "examples/fixtures/training/negative_cases.v1.json",
        "parity/training/generate_fixtures.py",
        "parity/training/oracle.py",
        "parity/training/tests/test_training_contracts.py",
        "parity/schema_dependencies.py",
    }
    missing = required_paths - set(paths)
    require(
        not missing,
        f"W1 training pack misses required artifacts: {sorted(missing)}",
    )
    require(
        pack["positive_fixture_ids"]
        == [
            "cache_namespace_fit_cv.v1",
            "parameter_projection_empty.v1",
            "portable_predictor_package.v1",
            "python_training_multiport_smoke.v1",
            "python_training_smoke.v1",
            "training_outcome_refit.v1",
            "training_request_active_influence.v1",
            "training_request_no_refit.v1",
            "training_request_package_refit.v1",
            "training_request_refit.v1",
        ],
        "W1 training pack positive fixture ids drifted",
    )
    require(
        pack["negative_case_ids"] == [case["id"] for case in negatives["cases"]],
        "W1 training pack negative case ids drifted",
    )
    require(
        pack["pack_checksum"] == w10_fingerprint_without(pack, "pack_checksum"),
        "W1 training pack checksum mismatch",
    )
