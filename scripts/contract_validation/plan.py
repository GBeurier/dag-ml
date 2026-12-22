"""Validate graph, campaign, controller, and execution plan contracts."""

from __future__ import annotations

from typing import Any

from .common import (
    ContractError,
    require,
    require_identifier,
    require_no_unknown_keys,
    require_non_empty_string,
    require_optional_identifier,
    require_optional_non_empty_string,
    require_optional_unit_level,
    require_sha256,
)
from .identity import (
    validate_fold_set_extensions,
    validate_representation_plan,
)
from .paths import (
    CONTROLLER_CAPABILITIES,
    EVALUATION_SCOPES,
    FIT_INFLUENCE_POLICIES,
    MISSINGNESS_POLICIES,
    PREDICTION_LEVELS,
    SPLIT_UNITS,
    W10_CAPABILITY_ORDER,
    W10_PHASE_ORDER,
)
from .wire_encoding import (
    _BM,
    _V,
    _normalize_campaign_spec,
    _normalize_controller_manifests,
    _normalize_execution_plan,
    _normalize_graph_spec,
    _serde_sha256,
)


def execution_plan_graph_nodes(
    plan: dict[str, Any], label: str
) -> dict[str, dict[str, Any]]:
    graph_plan = plan.get("graph_plan")
    require(isinstance(graph_plan, dict), f"{label}.graph_plan must be an object")
    graph = graph_plan.get("graph")
    require(isinstance(graph, dict), f"{label}.graph_plan.graph must be an object")
    nodes = graph.get("nodes")
    require(isinstance(nodes, list), f"{label}.graph_plan.graph.nodes must be an array")
    indexed: dict[str, dict[str, Any]] = {}
    for index, node in enumerate(nodes):
        node_label = f"{label}.graph_plan.graph.nodes[{index}]"
        require(isinstance(node, dict), f"{node_label} must be an object")
        node_id = node.get("id")
        require_identifier(node_id, f"{node_label}.id")
        require(
            node_id not in indexed, f"{label} contains duplicate graph node `{node_id}`"
        )
        indexed[node_id] = node
    return indexed


def validate_output_binding_against_plan(
    binding: dict[str, Any],
    plan: dict[str, Any],
    label: str,
) -> None:
    """Bind an OutputBinding to one real prediction output in the frozen plan."""

    nodes = execution_plan_graph_nodes(plan, label)
    node_id = binding["node_id"]
    require(
        node_id in nodes, f"{label}.node_id `{node_id}` is absent from effective plan"
    )
    ports = nodes[node_id].get("ports")
    require(isinstance(ports, dict), f"{label} graph node `{node_id}` has no ports")
    outputs = ports.get("outputs")
    require(
        isinstance(outputs, list), f"{label} graph node `{node_id}` has no output ports"
    )
    matches = [port for port in outputs if port.get("name") == binding["port_name"]]
    require(
        len(matches) == 1,
        f"{label}.port_name `{binding['port_name']}` is not a unique output of `{node_id}`",
    )
    require(
        matches[0].get("kind") == "prediction",
        f"{label}.port_name `{binding['port_name']}` is not a prediction output",
    )
    node_plans = plan.get("node_plans")
    require(
        isinstance(node_plans, dict) and node_id in node_plans,
        f"{label}.node_id `{node_id}` has no executable node plan",
    )


def graph_edge_adjacency(
    graph: dict[str, Any],
) -> tuple[list[str], dict[str, list[str]], dict[str, int]]:
    """Return sorted node ids, downstream adjacency and in-degrees from edges.

    Adjacency preserves edge multiplicity and in-degree counts every edge, so a
    multiedge is counted once per occurrence — exactly matching the Rust core's
    ``Graph::topological_order``/``parallel_levels`` construction.
    """

    node_ids = sorted(node["id"] for node in graph.get("nodes", []))
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    indegree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    for edge in graph.get("edges", []):
        source = edge["source"]["node_id"]
        target = edge["target"]["node_id"]
        require(
            source in adjacency and target in indegree,
            "graph edge references an unknown node",
        )
        adjacency[source].append(target)
        indegree[target] += 1
    return node_ids, adjacency, indegree


def graph_canonical_topological_order(graph: dict[str, Any]) -> list[str]:
    """Deterministic lexicographic Kahn order (mirrors ``Graph::topological_order``)."""

    node_ids, adjacency, indegree = graph_edge_adjacency(graph)
    ready = sorted(node_id for node_id in node_ids if indegree[node_id] == 0)
    order: list[str] = []
    while ready:
        node_id = ready.pop(0)
        order.append(node_id)
        newly: list[str] = []
        for target in adjacency[node_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                newly.append(target)
        if newly:
            ready = sorted(ready + newly)
    return order


def graph_canonical_parallel_levels(graph: dict[str, Any]) -> list[list[str]]:
    """Canonical dependency levels (mirrors ``Graph::parallel_levels``)."""

    node_ids, adjacency, indegree = graph_edge_adjacency(graph)
    current = sorted(node_id for node_id in node_ids if indegree[node_id] == 0)
    levels: list[list[str]] = []
    while current:
        levels.append(list(current))
        nxt: list[str] = []
        for node_id in current:
            for target in adjacency[node_id]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    nxt.append(target)
        current = sorted(nxt)
    return levels


def graph_upstream_node_ids(graph: dict[str, Any], node_id: str) -> list[str]:
    """Sorted, de-duplicated direct predecessors of ``node_id`` from edges."""

    return sorted(
        {
            edge["source"]["node_id"]
            for edge in graph.get("edges", [])
            if edge["target"]["node_id"] == node_id
        }
    )


def graph_downstream_node_ids(graph: dict[str, Any], node_id: str) -> list[str]:
    """Sorted, de-duplicated direct successors of ``node_id`` from edges."""

    return sorted(
        {
            edge["target"]["node_id"]
            for edge in graph.get("edges", [])
            if edge["source"]["node_id"] == node_id
        }
    )


def execution_plan_transitive_node_ids(
    plan: dict[str, Any],
    output_node_ids: set[str],
    label: str,
) -> set[str]:
    """Return the predictor closure for bound outputs from real graph edges.

    The walk uses the graph adjacency (never the serialized ``input_nodes``
    node-plan copies), so a doctored copy cannot silently change the closure.
    ``validate_execution_plan`` separately proves each copy equals the adjacency.
    """

    node_plans = plan.get("node_plans")
    require(isinstance(node_plans, dict), f"{label}.node_plans must be an object")
    graph = plan.get("graph_plan", {}).get("graph", {})
    incoming: dict[str, list[str]] = {}
    for edge in graph.get("edges", []):
        incoming.setdefault(edge["target"]["node_id"], []).append(
            edge["source"]["node_id"]
        )
    pending = list(output_node_ids)
    closure: set[str] = set()
    while pending:
        node_id = pending.pop()
        require(
            node_id in node_plans,
            f"{label} predictor closure node `{node_id}` has no executable node plan",
        )
        if node_id in closure:
            continue
        closure.add(node_id)
        pending.extend(incoming.get(node_id, []))
    return closure


def _node_params_fingerprint(params: Any) -> str:
    """Fingerprint node-plan params (a BTreeMap<String, Value>) via serde bytes."""

    return _serde_sha256(_BM(params, _V))


def _validate_search_space_fingerprint(
    graph: dict[str, Any], campaign: dict[str, Any], label: str
) -> None:
    expected = graph.get("search_space_fingerprint")
    if expected is None:
        return
    actual = _serde_sha256(_normalize_campaign_spec(campaign)["generation"])
    require(
        expected == actual,
        f"{label}.graph.search_space_fingerprint does not match campaign generation spec",
    )


def _deny_unknown_fields(value: Any, allowed: set[str], label: str) -> None:
    if not isinstance(value, dict):
        return
    unknown = set(value) - allowed
    require(not unknown, f"{label} has unknown field(s): {sorted(unknown)}")


def _validate_representation_plan_deserialize_shape(value: Any, label: str) -> None:
    if not isinstance(value, dict):
        return
    kind = value.get("kind")
    allowed = {"kind"}
    if kind == "aggregate":
        allowed |= {
            "input_unit_level",
            "output_unit_level",
            "reducer_id",
            "method",
            "cardinality",
        }
    elif kind in {"cartesian_product", "monte_carlo_cartesian"}:
        allowed |= {
            "combination_plan",
            "output_unit_level",
            "cardinality",
            "preserve_provenance",
        }
        combination = value.get("combination_plan")
        _deny_unknown_fields(
            combination,
            {
                "mode",
                "component_source_ids",
                "component_unit_ids",
                "match_key",
                "reference_source_id",
                "seed",
                "cap",
                "budget",
                "missing_source_policy",
                "metadata",
            },
            f"{label}.combination_plan",
        )
    elif kind == "stack_fixed":
        allowed |= {
            "output_unit_level",
            "cardinality",
            "expected_cardinality",
            "component_source_ids",
        }
    elif kind == "stack_padded_masked":
        allowed |= {
            "output_unit_level",
            "cardinality",
            "expected_cardinality",
            "missing_source_policy",
            "requires_missing_masks",
            "component_source_ids",
        }
    _deny_unknown_fields(value, allowed, label)


def _validate_model_input_spec_deserialize_shape(value: Any, label: str) -> None:
    if not isinstance(value, dict):
        return
    _deny_unknown_fields(
        value,
        {
            "schema_version",
            "ports",
            "default_fusion",
            "fit_influence_policy",
            "metadata",
        },
        label,
    )
    ports = value.get("ports")
    if isinstance(ports, list):
        for index, port in enumerate(ports):
            _deny_unknown_fields(
                port,
                {
                    "name",
                    "accepted_representations",
                    "accepted_types",
                    "rank",
                    "multi_source",
                    "optional",
                    "metadata",
                },
                f"{label}.ports[{index}]",
            )
    fusion = value.get("default_fusion")
    if isinstance(fusion, dict):
        _deny_unknown_fields(
            fusion,
            {"mode", "alignment", "adapter_id", "representation_plan", "params"},
            f"{label}.default_fusion",
        )
        _validate_representation_plan_deserialize_shape(
            fusion.get("representation_plan"),
            f"{label}.default_fusion.representation_plan",
        )


def _validate_controller_manifest_deserialize_shape(value: Any, label: str) -> None:
    if not isinstance(value, dict):
        return
    _deny_unknown_fields(
        value,
        {
            "controller_id",
            "controller_version",
            "operator_kind",
            "priority",
            "supported_phases",
            "input_ports",
            "output_ports",
            "data_requirements",
            "capabilities",
            "operator_selectors",
            "fit_scope",
            "rng_policy",
            "artifact_policy",
        },
        label,
    )
    selectors = value.get("operator_selectors")
    if isinstance(selectors, list):
        for index, selector in enumerate(selectors):
            _deny_unknown_fields(
                selector,
                {"aliases", "classes", "class_prefixes", "functions", "refs", "types"},
                f"{label}.operator_selectors[{index}]",
            )
    _validate_model_input_spec_deserialize_shape(
        value.get("data_requirements"), f"{label}.data_requirements"
    )


def validate_graph_spec(graph: Any, label: str) -> None:
    require(isinstance(graph, dict), f"{label} GraphSpec must be a JSON object")
    require_non_empty_string(graph.get("id"), f"{label}.id")
    nodes = graph.get("nodes")
    require(isinstance(nodes, list) and nodes, f"{label}.nodes must be non-empty")

    interface = graph.get("interface", {})
    require(
        isinstance(interface, dict), f"{label}.interface must be an object when present"
    )
    graph_port_specs(interface.get("inputs", []), f"{label}.interface.inputs")
    graph_port_specs(interface.get("outputs", []), f"{label}.interface.outputs")

    node_ports: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for index, node in enumerate(nodes):
        node_label = f"{label}.nodes[{index}]"
        require(isinstance(node, dict), f"{node_label} must be an object")
        node_id = node.get("id")
        require_identifier(node_id, f"{node_label}.id")
        require(node_id not in node_ports, f"{label} has duplicate node id `{node_id}`")
        require(
            node.get("kind")
            in {
                "transform",
                "y_transform",
                "split",
                "model",
                "fork",
                "map",
                "feature_join",
                "prediction_join",
                "mixed_join",
                "source_join",
                "tag",
                "exclude",
                "augmentation",
                "adapter",
                "aggregator",
                "generator",
                "restructure",
                "tuner",
                "subgraph",
                "chart",
            },
            f"{node_label}.kind is invalid",
        )
        ports = node.get("ports", {})
        require(
            isinstance(ports, dict),
            f"{node_label}.ports must be an object when present",
        )
        node_ports[node_id] = {
            "inputs": graph_port_specs(
                ports.get("inputs", []), f"{node_label}.ports.inputs"
            ),
            "outputs": graph_port_specs(
                ports.get("outputs", []),
                f"{node_label}.ports.outputs",
            ),
        }

    edges = graph.get("edges", [])
    require(isinstance(edges, list), f"{label}.edges must be an array when present")
    for index, edge in enumerate(edges):
        edge_label = f"{label}.edges[{index}]"
        require(isinstance(edge, dict), f"{edge_label} must be an object")
        source = edge.get("source")
        target = edge.get("target")
        contract = edge.get("contract")
        require(isinstance(source, dict), f"{edge_label}.source must be an object")
        require(isinstance(target, dict), f"{edge_label}.target must be an object")
        require(isinstance(contract, dict), f"{edge_label}.contract must be an object")

        source_node = source.get("node_id")
        target_node = target.get("node_id")
        require_identifier(source_node, f"{edge_label}.source.node_id")
        require_identifier(target_node, f"{edge_label}.target.node_id")
        require(
            source_node in node_ports,
            f"{edge_label} references missing source `{source_node}`",
        )
        require(
            target_node in node_ports,
            f"{edge_label} references missing target `{target_node}`",
        )
        source_port = source.get("port_name")
        target_port = target.get("port_name")
        require_non_empty_string(source_port, f"{edge_label}.source.port_name")
        require_non_empty_string(target_port, f"{edge_label}.target.port_name")
        source_spec = node_ports[source_node]["outputs"].get(source_port)
        target_spec = node_ports[target_node]["inputs"].get(target_port)
        require(
            source_spec is not None,
            f"{edge_label} source port `{source_port}` is missing",
        )
        require(
            target_spec is not None,
            f"{edge_label} target port `{target_port}` is missing",
        )
        source_kind = source_spec["kind"]
        target_kind = target_spec["kind"]
        edge_kind = contract.get("kind")
        require(
            edge_kind == source_kind == target_kind,
            f"{edge_label} kind `{edge_kind}` does not match endpoint ports",
        )
        validate_graph_edge_contract(edge_label, contract, source_spec, target_spec)
        if contract.get("requires_oof") is True:
            require(
                edge_kind == "prediction",
                f"{edge_label} requires OOF on non-prediction edge",
            )


def graph_port_specs(ports: Any, label: str) -> dict[str, dict[str, Any]]:
    require(isinstance(ports, list), f"{label} must be an array")
    seen: dict[str, dict[str, Any]] = {}
    for index, port in enumerate(ports):
        port_label = f"{label}[{index}]"
        require(isinstance(port, dict), f"{port_label} must be an object")
        name = port.get("name")
        require_non_empty_string(name, f"{port_label}.name")
        require(name not in seen, f"{label} contains duplicate port `{name}`")
        kind = port.get("kind")
        require(
            kind in {"data", "target", "prediction", "artifact", "metric", "control"},
            f"{port_label}.kind is invalid",
        )
        require_optional_non_empty_string(
            port.get("representation"),
            f"{port_label}.representation",
        )
        require_optional_unit_level(port.get("unit_level"), f"{port_label}.unit_level")
        require_optional_identifier(
            port.get("alignment_key"), f"{port_label}.alignment_key"
        )
        require_optional_unit_level(
            port.get("target_level"), f"{port_label}.target_level"
        )
        seen[name] = {
            "kind": kind,
            "unit_level": port.get("unit_level"),
            "alignment_key": port.get("alignment_key"),
            "target_level": port.get("target_level"),
        }
    return seen


def validate_graph_edge_contract(
    label: str,
    contract: dict[str, Any],
    source_port: dict[str, Any],
    target_port: dict[str, Any],
) -> None:
    require_optional_non_empty_string(
        contract.get("representation"),
        f"{label}.contract.representation",
    )
    require_optional_unit_level(
        contract.get("unit_level"), f"{label}.contract.unit_level"
    )
    require_optional_identifier(
        contract.get("alignment_key"), f"{label}.contract.alignment_key"
    )
    require_optional_unit_level(
        contract.get("target_level"), f"{label}.contract.target_level"
    )
    if "allows_broadcast" in contract:
        require(
            isinstance(contract.get("allows_broadcast"), bool),
            f"{label}.contract.allows_broadcast must be a boolean",
        )
    missingness_policy = contract.get("missingness_policy")
    if missingness_policy is not None:
        require(
            missingness_policy in MISSINGNESS_POLICIES,
            f"{label}.contract.missingness_policy is invalid",
        )

    relation_contract = contract.get("relation_contract")
    if relation_contract is not None:
        require(
            isinstance(relation_contract, dict),
            f"{label}.contract.relation_contract must be an object when present",
        )
        require_no_unknown_keys(
            relation_contract,
            {"relation_fingerprint", "required"},
            f"{label}.contract.relation_contract",
        )
        relation_fingerprint = relation_contract.get("relation_fingerprint")
        if relation_fingerprint is not None:
            require_sha256(
                relation_fingerprint,
                f"{label}.contract.relation_contract.relation_fingerprint",
            )
        elif relation_contract.get("required") is True:
            raise ContractError(
                f"{label}.contract.relation_contract is required but has no relation_fingerprint"
            )
        if "required" in relation_contract:
            require(
                isinstance(relation_contract.get("required"), bool),
                f"{label}.contract.relation_contract.required must be a boolean",
            )

    allows_broadcast = contract.get("allows_broadcast") is True
    contract_unit = contract.get("unit_level")
    for endpoint, port in (("source", source_port), ("target", target_port)):
        port_unit = port.get("unit_level")
        if contract_unit is not None and port_unit is not None:
            require(
                port_unit == contract_unit or allows_broadcast,
                f"{label} {endpoint} unit `{port_unit}` does not match edge unit `{contract_unit}`",
            )

    source_unit = source_port.get("unit_level")
    target_unit = target_port.get("unit_level")
    require(
        source_unit is None
        or target_unit is None
        or source_unit == target_unit
        or allows_broadcast,
        f"{label} joins incompatible unit levels `{source_unit}` and `{target_unit}`",
    )

    contract_target = contract.get("target_level")
    for endpoint, port in (("source", source_port), ("target", target_port)):
        port_target = port.get("target_level")
        if contract_target is not None and port_target is not None:
            require(
                port_target == contract_target,
                (
                    f"{label} {endpoint} target level `{port_target}` "
                    f"does not match edge target level `{contract_target}`"
                ),
            )
    source_target = source_port.get("target_level")
    target_target = target_port.get("target_level")
    require(
        source_target is None
        or target_target is None
        or source_target == target_target,
        f"{label} joins incompatible target levels `{source_target}` and `{target_target}`",
    )

    contract_alignment = contract.get("alignment_key")
    for endpoint, port in (("source", source_port), ("target", target_port)):
        port_alignment = port.get("alignment_key")
        if contract_alignment is not None and port_alignment is not None:
            require(
                port_alignment == contract_alignment or allows_broadcast,
                (
                    f"{label} {endpoint} alignment `{port_alignment}` "
                    f"does not match edge alignment `{contract_alignment}`"
                ),
            )
    source_alignment = source_port.get("alignment_key")
    target_alignment = target_port.get("alignment_key")
    require(
        source_alignment is None
        or target_alignment is None
        or source_alignment == target_alignment
        or allows_broadcast,
        f"{label} joins incompatible alignment keys `{source_alignment}` and `{target_alignment}`",
    )
    if allows_broadcast:
        require(
            contract_alignment is not None
            or source_alignment is not None
            or target_alignment is not None,
            f"{label} allows broadcast but declares no alignment key",
        )

    if graph_edge_is_relation_aware(contract, source_port, target_port):
        relation_fingerprint = None
        if isinstance(relation_contract, dict):
            relation_fingerprint = relation_contract.get("relation_fingerprint")
        require(
            relation_fingerprint is not None,
            f"{label} is relation-aware but has no relation_fingerprint",
        )
        require(
            has_graph_edge_unit_metadata(contract, source_port, target_port),
            f"{label} is relation-aware but has no unit_level metadata",
        )
        require(
            has_graph_edge_alignment_key(contract, source_port, target_port),
            f"{label} is relation-aware but has no alignment_key",
        )


def graph_edge_is_relation_aware(
    contract: dict[str, Any],
    source_port: dict[str, Any],
    target_port: dict[str, Any],
) -> bool:
    if (
        contract.get("relation_contract") is not None
        or contract.get("allows_broadcast") is True
    ):
        return True
    if contract.get("alignment_key") is not None:
        return True
    if (
        contract.get("unit_level") is not None
        and contract.get("unit_level") != "physical_sample"
    ):
        return True
    if (
        contract.get("target_level") is not None
        and contract.get("target_level") != "physical_sample"
    ):
        return True
    for port in (source_port, target_port):
        if port.get("alignment_key") is not None:
            return True
        if (
            port.get("unit_level") is not None
            and port.get("unit_level") != "physical_sample"
        ):
            return True
        if (
            port.get("target_level") is not None
            and port.get("target_level") != "physical_sample"
        ):
            return True
    return False


def has_graph_edge_unit_metadata(
    contract: dict[str, Any],
    source_port: dict[str, Any],
    target_port: dict[str, Any],
) -> bool:
    return (
        contract.get("unit_level") is not None
        or source_port.get("unit_level") is not None
        or target_port.get("unit_level") is not None
    )


def has_graph_edge_alignment_key(
    contract: dict[str, Any],
    source_port: dict[str, Any],
    target_port: dict[str, Any],
) -> bool:
    return (
        contract.get("alignment_key") is not None
        or source_port.get("alignment_key") is not None
        or target_port.get("alignment_key") is not None
    )


def validate_pipeline_dsl_fixture(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} Pipeline DSL fixture must be an object")
    require_non_empty_string(value.get("id"), f"{label}.id")
    pipeline = value.get("pipeline")
    require(
        isinstance(pipeline, list) and pipeline, f"{label}.pipeline must be non-empty"
    )
    keys_seen: set[str] = set()
    for index, step in enumerate(pipeline):
        step_label = f"{label}.pipeline[{index}]"
        if isinstance(step, dict):
            keys_seen.update(step)
        elif isinstance(step, str) or step is None or isinstance(step, list):
            continue
        else:
            raise ContractError(f"{step_label} has unsupported JSON type")
    for required_key in (
        "_comment",
        "class",
        "_cartesian_",
        "split",
        "_chain_",
        "merge",
        "model",
    ):
        require(
            required_key in keys_seen, f"{label} fixture must exercise `{required_key}`"
        )
    require(
        any(
            isinstance(step, dict)
            and step.get("class") == "sklearn.model_selection.KFold"
            for step in pipeline
        ),
        f"{label} fixture must exercise a plain class splitter alias",
    )

    generator_keys = {
        key
        for step in pipeline
        if isinstance(step, dict)
        for key in step
        if key.startswith("_")
    }
    for expected in ("_cartesian_", "_chain_"):
        require(
            expected in generator_keys, f"{label} fixture must exercise `{expected}`"
        )
    chain = next(
        step["_chain_"]
        for step in pipeline
        if isinstance(step, dict) and "_chain_" in step
    )
    require(isinstance(chain, list), f"{label}._chain_ must be an array")
    chain_keys = {key for step in chain if isinstance(step, dict) for key in step}
    # `_sample_` is refused by the structural lowering; the ordered template owns sampling.
    for expected in ("_grid_", "_or_"):
        require(expected in chain_keys, f"{label}._chain_ must exercise `{expected}`")
    require(
        "_sample_" not in chain_keys,
        f"{label}._chain_ must not use `_sample_`, which the structural lowering refuses",
    )


def validate_leakage_policy(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} leakage policy must be an object")
    split_unit = value.get("split_unit", "sample")
    require(
        split_unit in SPLIT_UNITS,
        f"{label}.split_unit is invalid",
    )
    for field in (
        "forbid_origin_cross_fold",
        "allow_observation_split_with_shared_target",
        "require_group_ids",
    ):
        if field in value:
            require(isinstance(value[field], bool), f"{label}.{field} must be boolean")
    flags = value.get("unsafe_flags", [])
    require(isinstance(flags, list), f"{label}.unsafe_flags must be an array")
    require(len(set(flags)) == len(flags), f"{label}.unsafe_flags contain duplicates")
    for index, flag in enumerate(flags):
        require_non_empty_string(flag, f"{label}.unsafe_flags[{index}]")
    if split_unit == "observation" and not value.get(
        "allow_observation_split_with_shared_target", False
    ):
        raise ContractError(
            f"{label} observation split requires explicit shared-target allowance"
        )
    if value.get("require_group_ids", False) and split_unit != "group":
        raise ContractError(f"{label} require_group_ids=true requires split_unit=group")


def validate_aggregation_policy(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} aggregation policy must be an object")
    level = value.get("aggregation_level", "sample")
    method = value.get("method", "mean")
    weights = value.get("weights", "none")
    for field, field_value in (
        ("aggregation_level", level),
        ("selection_metric_level", value.get("selection_metric_level", "sample")),
    ):
        require(
            field_value in {"observation", "sample", "target", "group"},
            f"{label}.{field} is invalid",
        )
    require(
        method
        in {"none", "mean", "weighted_mean", "median", "vote", "custom_controller"},
        f"{label}.method is invalid",
    )
    require(
        weights in {"none", "quality", "repetition_count", "controller_emitted"},
        f"{label}.weights is invalid",
    )
    for field in (
        "emit_parallel_metrics",
        "store_raw_predictions",
        "store_aggregated_predictions",
    ):
        if field in value:
            require(isinstance(value[field], bool), f"{label}.{field} must be boolean")
    if method == "none" and level != "observation":
        raise ContractError(f"{label} method=none is only valid at observation level")
    if method == "weighted_mean" and weights == "none":
        raise ContractError(f"{label} weighted_mean requires explicit weights")
    if method != "weighted_mean" and weights != "none":
        raise ContractError(f"{label} weights require weighted_mean")
    if (
        value.get("store_raw_predictions", True) is False
        and value.get("store_aggregated_predictions", True) is False
    ):
        raise ContractError(f"{label} must store raw and/or aggregated predictions")


def validate_fold_set(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} fold_set must be an object")
    require_non_empty_string(value.get("id"), f"{label}.id")
    sample_ids = value.get("sample_ids")
    require(
        isinstance(sample_ids, list) and sample_ids,
        f"{label}.sample_ids must be non-empty",
    )
    require(
        len(set(sample_ids)) == len(sample_ids),
        f"{label}.sample_ids contain duplicates",
    )
    for index, sample_id in enumerate(sample_ids):
        require_identifier(sample_id, f"{label}.sample_ids[{index}]")
    sample_set = set(sample_ids)
    partition_mode = validate_fold_set_extensions(value, sample_set, label)
    folds = value.get("folds")
    require(isinstance(folds, list) and folds, f"{label}.folds must be non-empty")
    validation_counts = {sample_id: 0 for sample_id in sample_ids}
    fold_ids: set[str] = set()
    for index, fold in enumerate(folds):
        fold_label = f"{label}.folds[{index}]"
        require(isinstance(fold, dict), f"{fold_label} must be an object")
        fold_id = fold.get("fold_id")
        require_identifier(fold_id, f"{fold_label}.fold_id")
        require(fold_id not in fold_ids, f"{label} duplicate fold id `{fold_id}`")
        fold_ids.add(fold_id)
        train = fold.get("train_sample_ids")
        validation = fold.get("validation_sample_ids")
        require(
            isinstance(train, list), f"{fold_label}.train_sample_ids must be an array"
        )
        require(
            isinstance(validation, list) and validation,
            f"{fold_label}.validation_sample_ids must be non-empty",
        )
        require(
            len(set(train)) == len(train),
            f"{fold_label}.train_sample_ids duplicate samples",
        )
        require(
            len(set(validation)) == len(validation),
            f"{fold_label}.validation_sample_ids duplicate samples",
        )
        train_set = set(train)
        validation_set = set(validation)
        require(
            train_set.isdisjoint(validation_set),
            f"{fold_label} has train/validation overlap",
        )
        for sample_id in train_set | validation_set:
            require(
                sample_id in sample_set,
                f"{fold_label} references unknown sample `{sample_id}`",
            )
        for sample_id in validation:
            validation_counts[sample_id] += 1
        metadata = fold.get("metadata", {})
        require(isinstance(metadata, dict), f"{fold_label}.metadata must be an object")
    if partition_mode == "partition":
        for sample_id, count in validation_counts.items():
            require(
                count == 1,
                f"{label} sample `{sample_id}` validation count is {count}, expected 1",
            )
    sample_groups = value.get("sample_groups", {})
    require(isinstance(sample_groups, dict), f"{label}.sample_groups must be an object")
    for sample_id, group_id in sample_groups.items():
        require(
            sample_id in sample_set,
            f"{label}.sample_groups references unknown sample `{sample_id}`",
        )
        require_identifier(group_id, f"{label}.sample_groups[{sample_id}]")


def validate_generation_spec(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} generation spec must be an object")
    strategy = value.get("strategy", "none")
    require(strategy in {"none", "cartesian", "zip"}, f"{label}.strategy is invalid")
    dimensions = value.get("dimensions", [])
    require(isinstance(dimensions, list), f"{label}.dimensions must be an array")
    max_variants = value.get("max_variants", 1)
    if max_variants is not None:
        require(
            isinstance(max_variants, int) and max_variants >= 1,
            f"{label}.max_variants invalid",
        )
    if strategy == "none":
        require(not dimensions, f"{label} strategy=none must not declare dimensions")
        return
    require(dimensions, f"{label} non-none strategy requires dimensions")
    names: list[str] = []
    choice_counts: list[int] = []
    for index, dimension in enumerate(dimensions):
        dimension_label = f"{label}.dimensions[{index}]"
        require(isinstance(dimension, dict), f"{dimension_label} must be an object")
        name = dimension.get("name")
        require_non_empty_string(name, f"{dimension_label}.name")
        names.append(name)
        choices = dimension.get("choices", [])
        require(
            isinstance(choices, list) and choices,
            f"{dimension_label}.choices must be non-empty",
        )
        choice_counts.append(len(choices))
        labels: list[str] = []
        for choice_index, choice in enumerate(choices):
            choice_label = f"{dimension_label}.choices[{choice_index}]"
            require(isinstance(choice, dict), f"{choice_label} must be an object")
            label_value = choice.get("label")
            require_non_empty_string(label_value, f"{choice_label}.label")
            labels.append(label_value)
            require("value" in choice, f"{choice_label}.value is required")
            overrides = choice.get("param_overrides", [])
            require(
                isinstance(overrides, list),
                f"{choice_label}.param_overrides must be an array",
            )
            for override_index, override in enumerate(overrides):
                override_label = f"{choice_label}.param_overrides[{override_index}]"
                require(
                    isinstance(override, dict), f"{override_label} must be an object"
                )
                require_identifier(override.get("node_id"), f"{override_label}.node_id")
                params = override.get("params")
                require(
                    isinstance(params, dict) and params,
                    f"{override_label}.params non-empty",
                )
            if "active_subsequence" in choice:
                active_subsequence = choice.get("active_subsequence")
                require_non_empty_string(
                    active_subsequence, f"{choice_label}.active_subsequence"
                )
                # Mirror Rust GenerationChoice::validate (trim().is_empty()): reject
                # whitespace-only, matching the schema `\\S` pattern.
                require(
                    active_subsequence.strip() != "",
                    f"{choice_label}.active_subsequence must not be whitespace-only",
                )
                require(
                    not overrides,
                    f"{choice_label} cannot set both param_overrides and active_subsequence",
                )
        require(
            len(set(labels)) == len(labels),
            f"{dimension_label}.choices duplicate labels",
        )
    require(len(set(names)) == len(names), f"{label}.dimensions duplicate names")
    if strategy == "zip":
        require(
            len(set(choice_counts)) == 1,
            f"{label} zip dimensions must have equal lengths",
        )


def validate_data_model_shape_plan(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} shape plan must be an object")
    require_identifier(value.get("node_id"), f"{label}.node_id")
    for field in ("input_granularity", "target_granularity"):
        field_value = value.get(field, "sample")
        require(
            field_value in {"observation", "sample", "target", "group"},
            f"{label}.{field} invalid",
        )
    for field in ("fit_rows", "predict_rows"):
        field_value = value.get(
            field, "fold_train" if field == "fit_rows" else "fold_validation"
        )
        require(
            field_value in {"fold_train", "fold_validation", "full_train", "predict"},
            f"{label}.{field} invalid",
        )
    namespace = value.get("feature_namespace")
    if namespace is not None:
        require_non_empty_string(namespace, f"{label}.feature_namespace")
    fingerprint = value.get("feature_schema_fingerprint")
    if fingerprint is not None:
        require_sha256(fingerprint, f"{label}.feature_schema_fingerprint")
    require_non_empty_string(value.get("target_space", "raw"), f"{label}.target_space")
    validate_aggregation_policy(
        value.get("aggregation_policy", {}), f"{label}.aggregation_policy"
    )
    augmentation = value.get("augmentation_policy", {})
    require(
        isinstance(augmentation, dict), f"{label}.augmentation_policy must be an object"
    )
    for field in ("sample_scope", "feature_scope"):
        field_value = augmentation.get(field, "train_only")
        require(
            field_value in {"none", "train_only", "all_partitions"},
            f"{label}.augmentation_policy.{field} invalid",
        )
    for field in ("require_origin_id", "inherit_group", "inherit_target"):
        if field in augmentation:
            require(
                isinstance(augmentation[field], bool),
                f"{label}.augmentation_policy.{field} boolean",
            )
    selection = value.get("selection_policy", {})
    require(isinstance(selection, dict), f"{label}.selection_policy must be an object")
    scope = selection.get("scope", "none")
    require(
        scope in {"none", "unsupervised", "supervised_fold_train"},
        f"{label}.selection_policy.scope invalid",
    )
    for field in ("store_masks", "allow_schema_mismatch_on_join"):
        if field in selection:
            require(
                isinstance(selection[field], bool),
                f"{label}.selection_policy.{field} boolean",
            )
    if (
        scope == "supervised_fold_train"
        and value.get("fit_rows", "fold_train") != "fold_train"
    ):
        raise ContractError(
            f"{label} supervised feature selection must fit on fold_train"
        )


def validate_data_binding(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} data binding must be an object")
    require_identifier(value.get("node_id"), f"{label}.node_id")
    require_non_empty_string(value.get("input_name"), f"{label}.input_name")
    require_non_empty_string(value.get("request_id"), f"{label}.request_id")
    require_sha256(value.get("schema_fingerprint"), f"{label}.schema_fingerprint")
    require_sha256(value.get("plan_fingerprint"), f"{label}.plan_fingerprint")
    relation_fingerprint = value.get("relation_fingerprint")
    if relation_fingerprint is not None:
        require_sha256(relation_fingerprint, f"{label}.relation_fingerprint")
    require_non_empty_string(
        value.get("output_representation"), f"{label}.output_representation"
    )
    feature_set_id = value.get("feature_set_id")
    if feature_set_id is not None:
        require_non_empty_string(feature_set_id, f"{label}.feature_set_id")
    source_ids = value.get("source_ids", [])
    require(isinstance(source_ids, list), f"{label}.source_ids must be an array")
    require(
        len(set(source_ids)) == len(source_ids),
        f"{label}.source_ids contain duplicates",
    )
    for index, source_id in enumerate(source_ids):
        require_non_empty_string(source_id, f"{label}.source_ids[{index}]")
    if "require_relations" in value:
        require(
            isinstance(value["require_relations"], bool),
            f"{label}.require_relations boolean",
        )
    if value.get("require_relations", False):
        require(
            relation_fingerprint is not None, f"{label} requires relation_fingerprint"
        )
    view_policy = value.get("view_policy", {})
    require(isinstance(view_policy, dict), f"{label}.view_policy must be an object")
    fit_partition = view_policy.get("fit_partition", "fold_train")
    predict_partition = view_policy.get("predict_partition", "fold_validation")
    require(
        fit_partition in {"fold_train", "fold_validation", "full_train", "predict"},
        f"{label}.view_policy.fit_partition invalid",
    )
    require(
        predict_partition in {"fold_train", "fold_validation", "full_train", "predict"},
        f"{label}.view_policy.predict_partition invalid",
    )
    for field in (
        "include_augmented_train",
        "include_augmented_validation",
        "include_excluded",
        "require_sample_ids",
    ):
        if field in view_policy:
            require(
                isinstance(view_policy[field], bool),
                f"{label}.view_policy.{field} boolean",
            )


def validate_data_view_selector(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} selector must be an object")
    source_ids = value.get("source_ids", [])
    require(isinstance(source_ids, list), f"{label}.source_ids must be an array")
    for index, source_id in enumerate(source_ids):
        require_non_empty_string(source_id, f"{label}.source_ids[{index}]")
    require(
        len(set(source_ids)) == len(source_ids),
        f"{label}.source_ids contain duplicates",
    )
    metadata = value.get("metadata", {})
    require(isinstance(metadata, dict), f"{label}.metadata must be an object")
    for key in metadata:
        require_non_empty_string(key, f"{label}.metadata key")
    tags = value.get("tags", [])
    require(isinstance(tags, list), f"{label}.tags must be an array")
    for index, tag in enumerate(tags):
        require_non_empty_string(tag, f"{label}.tags[{index}]")
    require(len(set(tags)) == len(tags), f"{label}.tags contain duplicates")
    if "filter" in value:
        require(value["filter"] is not None, f"{label}.filter must not be null")
    require(
        bool(source_ids) or bool(metadata) or bool(tags) or "filter" in value,
        f"{label} selector must constrain source_ids, metadata, tags or filter",
    )


def validate_branch_view_plan(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} branch view plan must be an object")
    require_non_empty_string(value.get("view_id"), f"{label}.view_id")
    require_non_empty_string(value.get("branch_id"), f"{label}.branch_id")
    mode = value.get("mode")
    require(
        mode in {"separation", "by_source", "by_metadata", "by_tag", "by_filter"},
        f"{label}.mode is invalid",
    )
    selector = value.get("selector")
    validate_data_view_selector(selector, f"{label}.selector")
    if mode == "by_source":
        require(
            bool(selector.get("source_ids")), f"{label}.selector.source_ids required"
        )
    if mode == "by_metadata":
        require(bool(selector.get("metadata")), f"{label}.selector.metadata required")
    if mode == "by_tag":
        require(bool(selector.get("tags")), f"{label}.selector.tags required")
    if mode == "by_filter":
        require("filter" in selector, f"{label}.selector.filter required")
    allow_overlap = value.get("allow_overlap", False)
    require(isinstance(allow_overlap, bool), f"{label}.allow_overlap must be boolean")
    metadata = value.get("metadata", {})
    require(isinstance(metadata, dict), f"{label}.metadata must be an object")


def validate_campaign_spec(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} CampaignSpec must be an object")
    require_non_empty_string(value.get("id"), f"{label}.id")
    root_seed = value.get("root_seed")
    if root_seed is not None:
        require(
            isinstance(root_seed, int) and root_seed >= 0, f"{label}.root_seed invalid"
        )
    validate_leakage_policy(value.get("leakage_policy", {}), f"{label}.leakage_policy")
    validate_aggregation_policy(
        value.get("aggregation_policy", {}), f"{label}.aggregation_policy"
    )
    split_invocation = value.get("split_invocation")
    if split_invocation is not None:
        require(
            isinstance(split_invocation, dict),
            f"{label}.split_invocation must be object",
        )
        require_non_empty_string(
            split_invocation.get("id"), f"{label}.split_invocation.id"
        )
        controller_id = split_invocation.get("controller_id")
        if controller_id is not None:
            require_identifier(controller_id, f"{label}.split_invocation.controller_id")
        validate_leakage_policy(
            split_invocation.get("leakage_policy", {}),
            f"{label}.split_invocation.leakage_policy",
        )
        params = split_invocation.get("params", {})
        require(
            isinstance(params, dict), f"{label}.split_invocation.params must be object"
        )
        fold_set = split_invocation.get("fold_set")
        if fold_set is not None:
            validate_fold_set(fold_set, f"{label}.split_invocation.fold_set")
    validate_generation_spec(value.get("generation", {}), f"{label}.generation")
    shape_plans = value.get("shape_plans", {})
    require(isinstance(shape_plans, dict), f"{label}.shape_plans must be an object")
    for key, shape_plan in shape_plans.items():
        validate_data_model_shape_plan(shape_plan, f"{label}.shape_plans[{key}]")
        require(
            shape_plan.get("node_id") == key,
            f"{label}.shape_plans key `{key}` mismatch",
        )
    data_bindings = value.get("data_bindings", {})
    require(isinstance(data_bindings, dict), f"{label}.data_bindings must be an object")
    for key, bindings in data_bindings.items():
        require(
            isinstance(bindings, list), f"{label}.data_bindings[{key}] must be an array"
        )
        for index, binding in enumerate(bindings):
            validate_data_binding(binding, f"{label}.data_bindings[{key}][{index}]")
            require(
                binding.get("node_id") == key,
                f"{label}.data_bindings key `{key}` mismatch",
            )
    branch_view_plans = value.get("branch_view_plans", [])
    require(
        isinstance(branch_view_plans, list),
        f"{label}.branch_view_plans must be an array",
    )
    seen_branch_views: set[str] = set()
    for index, view_plan in enumerate(branch_view_plans):
        validate_branch_view_plan(view_plan, f"{label}.branch_view_plans[{index}]")
        view_id = view_plan["view_id"]
        require(
            view_id not in seen_branch_views,
            f"{label}.branch_view_plans duplicate `{view_id}`",
        )
        seen_branch_views.add(view_id)
    metadata = value.get("metadata", {})
    require(isinstance(metadata, dict), f"{label}.metadata must be an object")


def validate_execution_plan(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} ExecutionPlan must be an object")
    raw_manifests = value.get("controller_manifests")
    if isinstance(raw_manifests, dict):
        for controller_id, manifest in raw_manifests.items():
            _validate_controller_manifest_deserialize_shape(
                manifest, f"{label}.controller_manifests[{controller_id}]"
            )
    # ExecutionPlan has no self-fingerprint parse boundary. Rust validates its
    # deserialized typed value, while the signed request/outcome/package parents
    # separately refuse any raw-vs-typed wire drift.
    value = _normalize_execution_plan(value)
    require_non_empty_string(value.get("id"), f"{label}.id")
    graph_plan = value.get("graph_plan")
    require(isinstance(graph_plan, dict), f"{label}.graph_plan must be an object")
    graph = graph_plan.get("graph")
    validate_graph_spec(graph, f"{label}.graph_plan.graph")
    graph_node_ids = [node["id"] for node in graph["nodes"]]
    graph_node_id_set = set(graph_node_ids)

    topological_order = graph_plan.get("topological_order")
    require(
        isinstance(topological_order, list) and topological_order,
        f"{label}.graph_plan.topological_order must be non-empty",
    )
    for index, node_id in enumerate(topological_order):
        require_identifier(node_id, f"{label}.graph_plan.topological_order[{index}]")
    require(
        set(topological_order) == graph_node_id_set,
        f"{label}.graph_plan.topological_order must cover graph nodes",
    )
    # Recompute the canonical order from real edges (deterministic lexicographic
    # Kahn, counting multiedges); a serialized order is never trusted.
    require(
        topological_order == graph_canonical_topological_order(graph),
        f"{label}.graph_plan topological_order does not match the graph canonical order",
    )

    parallel_levels = graph_plan.get("parallel_levels", [])
    require(
        isinstance(parallel_levels, list),
        f"{label}.graph_plan.parallel_levels must be an array",
    )
    flattened_levels: list[str] = []
    for level_index, level in enumerate(parallel_levels):
        require(
            isinstance(level, list),
            f"{label}.graph_plan.parallel_levels[{level_index}] array",
        )
        for node_index, node_id in enumerate(level):
            require_identifier(
                node_id,
                f"{label}.graph_plan.parallel_levels[{level_index}][{node_index}]",
            )
            flattened_levels.append(node_id)
    # Gate on the raw serialized outer list, never on the flattened node ids:
    # Rust rejects any non-empty outer list (e.g. `[[]]`) unless it is exactly the
    # canonical levels, so `[[]]` must not slip through by flattening to `[]`.
    if parallel_levels:
        require(
            set(flattened_levels) == graph_node_id_set,
            f"{label}.graph_plan.parallel_levels must cover graph nodes",
        )
        # A serialized non-empty level list must be exactly the canonical levels.
        require(
            parallel_levels == graph_canonical_parallel_levels(graph),
            f"{label}.graph_plan.parallel_levels are not the canonical dependency levels",
        )

    validate_campaign_spec(value.get("campaign"), f"{label}.campaign")
    node_plans = value.get("node_plans")
    require(
        isinstance(node_plans, dict) and node_plans,
        f"{label}.node_plans must be non-empty",
    )
    require(
        set(node_plans.keys()) == graph_node_id_set,
        f"{label}.node_plans must match graph nodes",
    )
    controllers = value.get("controller_manifests")
    require(
        isinstance(controllers, dict) and controllers,
        f"{label}.controller_manifests must be non-empty",
    )
    for controller_id, manifest in controllers.items():
        require_identifier(controller_id, f"{label}.controller_manifests key")
        validate_controller_manifest(
            manifest, f"{label}.controller_manifests[{controller_id}]"
        )
        require(
            manifest.get("controller_id") == controller_id,
            f"{label}.controller_manifests key `{controller_id}` mismatch",
        )
        # Plan manifests are BTreeSet-backed on the wire: phases/capabilities
        # must already be in canonical enum order (and unique).
        manifest_phases = manifest.get("supported_phases", [])
        require(
            manifest_phases
            == sorted(set(manifest_phases), key=W10_PHASE_ORDER.__getitem__),
            f"{label}.controller_manifests[{controller_id}].supported_phases must be in canonical order",
        )
        manifest_capabilities = manifest.get("capabilities", [])
        require(
            manifest_capabilities
            == sorted(set(manifest_capabilities), key=W10_CAPABILITY_ORDER.__getitem__),
            f"{label}.controller_manifests[{controller_id}].capabilities must be in canonical order",
        )

    graph_nodes_by_id = {node["id"]: node for node in graph["nodes"]}
    for key, node_plan in node_plans.items():
        node_label = f"{label}.node_plans[{key}]"
        require(isinstance(node_plan, dict), f"{node_label} must be an object")
        require(node_plan.get("node_id") == key, f"{node_label}.node_id must match key")
        require(
            node_plan.get("kind") == graph_nodes_by_id[key].get("kind"),
            f"{node_label} node plan kind does not match graph node kind",
        )
        require(
            node_plan.get("kind")
            in {
                "transform",
                "y_transform",
                "split",
                "model",
                "fork",
                "map",
                "feature_join",
                "prediction_join",
                "mixed_join",
                "source_join",
                "tag",
                "exclude",
                "augmentation",
                "adapter",
                "aggregator",
                "generator",
                "restructure",
                "tuner",
                "subgraph",
                "chart",
            },
            f"{node_label}.kind invalid",
        )
        controller_id = node_plan.get("controller_id")
        require_identifier(controller_id, f"{node_label}.controller_id")
        require(
            controller_id in controllers, f"{node_label}.controller_id has no manifest"
        )
        require_non_empty_string(
            node_plan.get("controller_version"), f"{node_label}.controller_version"
        )
        phases = node_plan.get("supported_phases")
        require(
            isinstance(phases, list) and phases,
            f"{node_label}.supported_phases non-empty",
        )
        for phase_index, phase in enumerate(phases):
            require(
                phase
                in {
                    "COMPILE",
                    "PLAN",
                    "FIT_CV",
                    "SELECT",
                    "REFIT",
                    "PREDICT",
                    "EXPLAIN",
                },
                f"{node_label}.supported_phases[{phase_index}] invalid",
            )
        capabilities = node_plan.get("controller_capabilities", [])
        require(
            isinstance(capabilities, list),
            f"{node_label}.controller_capabilities array",
        )
        require(
            node_plan.get("fit_scope")
            in {"stateless", "fold_train", "full_train", "inference_only"},
            f"{node_label}.fit_scope invalid",
        )
        require(
            node_plan.get("rng_policy")
            in {
                "uses_core_seed",
                "ignores_seed",
                "externally_deterministic",
                "nondeterministic",
            },
            f"{node_label}.rng_policy invalid",
        )
        require(
            node_plan.get("artifact_policy")
            in {"serializable", "host_only", "content_addressed", "replay_required"},
            f"{node_label}.artifact_policy invalid",
        )
        # The node plan copies each capability-bearing ControllerManifest field
        # (version, phases, capabilities, the policy triple and kind); every one
        # must match exactly so replay derivation can trust either source.
        manifest = controllers[controller_id]
        require(
            node_plan.get("controller_version") == manifest.get("controller_version")
            and phases == manifest.get("supported_phases")
            and capabilities == manifest.get("capabilities")
            and node_plan.get("fit_scope") == manifest.get("fit_scope")
            and node_plan.get("rng_policy") == manifest.get("rng_policy")
            and node_plan.get("artifact_policy") == manifest.get("artifact_policy")
            and node_plan.get("kind") == manifest.get("operator_kind"),
            f"{node_label} node plan does not match controller manifest {controller_id}",
        )
        # input/output adjacency copies must equal the graph edges exactly
        # (sorted, de-duplicated) — never merely "each ref is some node id".
        require(
            node_plan.get("input_nodes") == graph_upstream_node_ids(graph, key)
            and node_plan.get("output_nodes") == graph_downstream_node_ids(graph, key),
            f"{node_label} input/output adjacency does not match the graph",
        )
        shape_plan = node_plan.get("shape_plan")
        if shape_plan is not None:
            validate_data_model_shape_plan(shape_plan, f"{node_label}.shape_plan")
            require(
                shape_plan.get("node_id") == key,
                f"{node_label}.shape_plan node_id mismatch",
            )
        data_bindings = node_plan.get("data_bindings", [])
        require(
            isinstance(data_bindings, list),
            f"{node_label}.data_bindings must be an array",
        )
        for binding_index, binding in enumerate(data_bindings):
            validate_data_binding(
                binding, f"{node_label}.data_bindings[{binding_index}]"
            )
            require(
                binding.get("node_id") == key,
                f"{node_label}.data_bindings node_id mismatch",
            )
        params = node_plan.get("params", {})
        require(isinstance(params, dict), f"{node_label}.params must be an object")
        require_sha256(
            node_plan.get("params_fingerprint"), f"{node_label}.params_fingerprint"
        )
        require(
            node_plan.get("params_fingerprint") == _node_params_fingerprint(params),
            f"{node_label} node plan params fingerprint does not match params",
        )

    variants = value.get("variants")
    require(
        isinstance(variants, list) and variants, f"{label}.variants must be non-empty"
    )
    for index, variant in enumerate(variants):
        variant_label = f"{label}.variants[{index}]"
        require(isinstance(variant, dict), f"{variant_label} must be an object")
        require_identifier(variant.get("variant_id"), f"{variant_label}.variant_id")
        require_sha256(variant.get("fingerprint"), f"{variant_label}.fingerprint")
        seed = variant.get("seed")
        if seed is not None:
            require(
                isinstance(seed, int) and seed >= 0, f"{variant_label}.seed invalid"
            )
        choices = variant.get("choices", {})
        require(isinstance(choices, dict), f"{variant_label}.choices must be an object")
        for dimension_name, choice in choices.items():
            choice_label = f"{variant_label}.choices[{dimension_name}]"
            require_non_empty_string(dimension_name, f"{choice_label}.dimension")
            require(isinstance(choice, dict), f"{choice_label} must be an object")
            require_non_empty_string(choice.get("label"), f"{choice_label}.label")
            overrides = choice.get("param_overrides", [])
            require(
                isinstance(overrides, list),
                f"{choice_label}.param_overrides must be an array",
            )
            for override_index, override in enumerate(overrides):
                override_label = f"{choice_label}.param_overrides[{override_index}]"
                require(
                    isinstance(override, dict), f"{override_label} must be an object"
                )
                override_node = override.get("node_id")
                require_identifier(override_node, f"{override_label}.node_id")
                require(
                    override_node in graph_node_id_set,
                    f"{override_label}.node_id unknown",
                )
                override_params = override.get("params", {})
                require(
                    isinstance(override_params, dict),
                    f"{override_label}.params must be object",
                )
            if "active_subsequence" in choice:
                active_subsequence = choice.get("active_subsequence")
                require_non_empty_string(
                    active_subsequence, f"{choice_label}.active_subsequence"
                )
                # Mirror Rust GenerationChoice::validate (trim().is_empty()): reject
                # whitespace-only, matching the schema `\\S` pattern.
                require(
                    active_subsequence.strip() != "",
                    f"{choice_label}.active_subsequence must not be whitespace-only",
                )
                require(
                    not overrides,
                    f"{choice_label} cannot set both param_overrides and active_subsequence",
                )

    fold_set = value.get("fold_set")
    if fold_set is not None:
        validate_fold_set(fold_set, f"{label}.fold_set")
    require_sha256(value.get("graph_fingerprint"), f"{label}.graph_fingerprint")
    require_sha256(value.get("campaign_fingerprint"), f"{label}.campaign_fingerprint")
    require_sha256(
        value.get("controller_fingerprint"), f"{label}.controller_fingerprint"
    )
    # Recompute the three embedded top-level plan fingerprints exactly as Rust
    # ExecutionPlan::validate does: SHA-256 of serde_json::to_vec of the typed
    # value in Rust struct field order (graph, campaign) and BTreeMap key order
    # (controller_manifests). This is the historical serde profile, NOT TCV1 and
    # NOT global sort_keys; a serialized value is never trusted, so a stale or
    # forged graph/campaign/controller fingerprint is rejected here.
    require(
        value.get("graph_fingerprint") == _serde_sha256(_normalize_graph_spec(graph)),
        f"{label}.graph_fingerprint does not match the embedded graph",
    )
    require(
        value.get("campaign_fingerprint")
        == _serde_sha256(_normalize_campaign_spec(value.get("campaign"))),
        f"{label}.campaign_fingerprint does not match the embedded campaign",
    )
    require(
        value.get("controller_fingerprint")
        == _serde_sha256(
            _normalize_controller_manifests(value.get("controller_manifests"))
        ),
        f"{label}.controller_fingerprint does not match the embedded controller manifests",
    )


def validate_model_input_spec(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} ModelInputSpec must be an object")
    require(value.get("schema_version") == 1, f"{label}.schema_version must be 1")
    ports = value.get("ports")
    require(isinstance(ports, list) and ports, f"{label}.ports must be non-empty")
    port_names: list[str] = []
    for index, port in enumerate(ports):
        port_label = f"{label}.ports[{index}]"
        require(isinstance(port, dict), f"{port_label} must be an object")
        require_non_empty_string(port.get("name"), f"{port_label}.name")
        port_names.append(port["name"])
        for field in ("accepted_representations", "accepted_types"):
            values = port.get(field)
            require(
                isinstance(values, list) and values,
                f"{port_label}.{field} must be non-empty",
            )
            require(
                len(set(values)) == len(values), f"{port_label}.{field} has duplicates"
            )
            for value_index, item in enumerate(values):
                require_non_empty_string(item, f"{port_label}.{field}[{value_index}]")
        rank = port.get("rank")
        if rank is not None:
            require(
                isinstance(rank, int) and 0 <= rank <= 16,
                f"{port_label}.rank is invalid",
            )
        for field in ("multi_source", "optional"):
            if field in port:
                require(
                    isinstance(port[field], bool),
                    f"{port_label}.{field} must be boolean",
                )
        metadata = port.get("metadata")
        if metadata is not None:
            require(
                isinstance(metadata, dict), f"{port_label}.metadata must be an object"
            )
    require(
        len(set(port_names)) == len(port_names),
        f"{label}.ports contain duplicate names",
    )

    fusion = value.get("default_fusion")
    if fusion is not None:
        require(isinstance(fusion, dict), f"{label}.default_fusion must be an object")
        mode = fusion.get("mode")
        require(
            mode
            in {
                "single_source",
                "concatenate_features",
                "stack_samples",
                "dict_by_source",
                "custom",
            },
            f"{label}.default_fusion.mode is invalid",
        )
        for field in ("alignment", "adapter_id"):
            field_value = fusion.get(field)
            if field_value is not None:
                require_non_empty_string(field_value, f"{label}.default_fusion.{field}")
        if mode == "custom":
            require_non_empty_string(
                fusion.get("adapter_id"),
                f"{label}.default_fusion.adapter_id",
            )
        representation_plan = fusion.get("representation_plan")
        if representation_plan is not None:
            validate_representation_plan(
                representation_plan,
                f"{label}.default_fusion.representation_plan",
            )
    fit_influence_policy = value.get("fit_influence_policy")
    if fit_influence_policy is not None:
        require(
            fit_influence_policy in FIT_INFLUENCE_POLICIES,
            f"{label}.fit_influence_policy is invalid",
        )


def validate_data_plan(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} DataPlan must be an object")
    require(value.get("schema_version") == 1, f"{label}.schema_version must be 1")
    require_non_empty_string(value.get("id"), f"{label}.id")
    steps = value.get("steps")
    require(isinstance(steps, list) and steps, f"{label}.steps must be non-empty")
    outputs: set[str] = set()
    for index, step in enumerate(steps):
        step_label = f"{label}.steps[{index}]"
        require(isinstance(step, dict), f"{step_label} must be an object")
        kind = step.get("kind")
        require(
            kind in {"materialize", "adapt", "align", "join", "collate"},
            f"{step_label}.kind is invalid",
        )
        inputs = step.get("inputs", [])
        require(isinstance(inputs, list), f"{step_label}.inputs must be an array")
        if kind != "materialize":
            require(inputs, f"{step_label}.inputs must be non-empty")
        for input_index, input_name in enumerate(inputs):
            require_non_empty_string(input_name, f"{step_label}.inputs[{input_index}]")
            if kind != "materialize":
                require(
                    input_name in outputs,
                    f"{step_label}.inputs[{input_index}] references an unknown prior output",
                )
        output = step.get("output")
        require_non_empty_string(output, f"{step_label}.output")
        require(output not in outputs, f"{step_label}.output duplicates a prior output")
        outputs.add(output)
        adapter_id = step.get("adapter_id")
        if adapter_id is not None:
            require_non_empty_string(adapter_id, f"{step_label}.adapter_id")
        params = step.get("params")
        if params is not None:
            require(isinstance(params, dict), f"{step_label}.params must be an object")

    output_ports = value.get("output_ports")
    require(
        isinstance(output_ports, dict) and output_ports,
        f"{label}.output_ports must be non-empty",
    )
    for port_name, output in output_ports.items():
        require_non_empty_string(port_name, f"{label}.output_ports key")
        require_non_empty_string(output, f"{label}.output_ports[{port_name}]")
        require(
            output in outputs,
            f"{label}.output_ports[{port_name}] references unknown output",
        )
    for field in ("warnings", "requires_user_choice"):
        values = value.get(field, [])
        require(isinstance(values, list), f"{label}.{field} must be an array")
        for index, item in enumerate(values):
            require_non_empty_string(item, f"{label}.{field}[{index}]")


def validate_controller_manifest(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} ControllerManifest must be an object")
    require_identifier(value.get("controller_id"), f"{label}.controller_id")
    require_non_empty_string(
        value.get("controller_version"), f"{label}.controller_version"
    )
    require(
        value.get("operator_kind")
        in {
            "transform",
            "y_transform",
            "split",
            "model",
            "fork",
            "map",
            "feature_join",
            "prediction_join",
            "mixed_join",
            "source_join",
            "tag",
            "exclude",
            "augmentation",
            "adapter",
            "aggregator",
            "generator",
            "restructure",
            "tuner",
            "subgraph",
            "chart",
        },
        f"{label}.operator_kind is invalid",
    )
    priority = value.get("priority", 0)
    require(
        isinstance(priority, int) and 0 <= priority <= 4294967295,
        f"{label}.priority invalid",
    )

    phases = value.get("supported_phases")
    require(
        isinstance(phases, list) and phases,
        f"{label}.supported_phases must be non-empty",
    )
    require(
        len(set(phases)) == len(phases), f"{label}.supported_phases contain duplicates"
    )
    for index, phase in enumerate(phases):
        require(
            phase
            in {"COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"},
            f"{label}.supported_phases[{index}] is invalid",
        )

    for field in ("input_ports", "output_ports"):
        ports = value.get(field, [])
        require(isinstance(ports, list), f"{label}.{field} must be an array")
        seen: set[str] = set()
        for index, port in enumerate(ports):
            port_label = f"{label}.{field}[{index}]"
            require(isinstance(port, dict), f"{port_label} must be an object")
            name = port.get("name")
            require_non_empty_string(name, f"{port_label}.name")
            require(name not in seen, f"{label}.{field} duplicate port `{name}`")
            seen.add(name)
            require(
                port.get("kind")
                in {"data", "target", "prediction", "artifact", "metric", "control"},
                f"{port_label}.kind is invalid",
            )
            representation = port.get("representation")
            if representation is not None:
                require_non_empty_string(representation, f"{port_label}.representation")
            require(
                port.get("cardinality") in {"one", "many", "optional"},
                f"{port_label}.cardinality is invalid",
            )

    data_requirements = value.get("data_requirements")
    if data_requirements is not None:
        validate_model_input_spec(data_requirements, f"{label}.data_requirements")

    capabilities = value.get("capabilities", [])
    require(isinstance(capabilities, list), f"{label}.capabilities must be an array")
    require(
        len(set(capabilities)) == len(capabilities),
        f"{label}.capabilities contain duplicates",
    )
    for index, capability in enumerate(capabilities):
        require(
            capability in CONTROLLER_CAPABILITIES,
            f"{label}.capabilities[{index}] is invalid",
        )
    require(
        value.get("fit_scope")
        in {"stateless", "fold_train", "full_train", "inference_only"},
        f"{label}.fit_scope is invalid",
    )
    require(
        value.get("rng_policy")
        in {
            "uses_core_seed",
            "ignores_seed",
            "externally_deterministic",
            "nondeterministic",
        },
        f"{label}.rng_policy is invalid",
    )
    require(
        value.get("artifact_policy")
        in {"serializable", "host_only", "content_addressed", "replay_required"},
        f"{label}.artifact_policy is invalid",
    )
    if (
        "deterministic" in capabilities
        and value.get("rng_policy") == "nondeterministic"
    ):
        raise ContractError(
            f"{label} cannot be deterministic with nondeterministic RNG"
        )
    if any(port.get("kind") == "prediction" for port in value.get("output_ports", [])):
        require(
            "emits_predictions" in capabilities,
            f"{label} prediction outputs require emits_predictions capability",
        )
    if any(port.get("kind") == "artifact" for port in value.get("output_ports", [])):
        require(
            "emits_artifacts" in capabilities,
            f"{label} artifact outputs require emits_artifacts capability",
        )
    active_training_capabilities = {
        "uses_training_weights",
        "uses_early_stopping",
        "performs_internal_tuning",
        "trains_aggregation",
    }
    if value.get("fit_scope") in {"stateless", "inference_only"}:
        require(
            not (set(capabilities) & active_training_capabilities),
            f"{label} inactive fit scope has active training-influence capabilities",
        )
    if "uses_training_weights" in capabilities:
        require(
            bool(
                set(capabilities)
                & {
                    "supports_sample_weights",
                    "supports_row_resampling",
                    "supports_backend_loss_weights",
                }
            ),
            f"{label} uses training weights without a supported weighting mechanism",
        )
    if "trains_aggregation" in capabilities:
        require(
            "aggregates_predictions" in capabilities,
            f"{label} trains aggregation without aggregates_predictions",
        )


def validate_controller_manifest_list(value: Any, label: str) -> None:
    require(
        isinstance(value, list) and value, f"{label} must be a non-empty manifest array"
    )
    seen: set[str] = set()
    for index, manifest in enumerate(value):
        manifest_label = f"{label}[{index}]"
        validate_controller_manifest(manifest, manifest_label)
        controller_id = manifest["controller_id"]
        require(
            controller_id not in seen,
            f"{label} duplicate controller id `{controller_id}`",
        )
        seen.add(controller_id)


def validate_selection_policy(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} SelectionPolicy must be an object")
    require_non_empty_string(value.get("id"), f"{label}.id")
    metric = value.get("metric")
    validate_selection_metric(metric, f"{label}.metric")
    level = value.get("required_metric_level")
    if level is not None:
        require(level in PREDICTION_LEVELS, f"{label}.required_metric_level invalid")
    if "require_finite" in value:
        require(
            isinstance(value["require_finite"], bool),
            f"{label}.require_finite must be boolean",
        )
    evaluation_scope = value.get("evaluation_scope")
    if evaluation_scope is not None:
        require(
            evaluation_scope in EVALUATION_SCOPES, f"{label}.evaluation_scope invalid"
        )
    validate_refit_slot_plan(
        value.get("refit_slot_plan"), f"{label}.refit_slot_plan", optional=True
    )
    validate_stacking_fit_contract(
        value.get("stacking_fit_contract"),
        f"{label}.stacking_fit_contract",
        optional=True,
    )
    require_optional_non_empty_string(
        value.get("reduction_id"), f"{label}.reduction_id"
    )


def validate_selection_decision(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} SelectionDecision must be an object")
    require_non_empty_string(value.get("policy_id"), f"{label}.policy_id")
    selected_candidate = value.get("selected_candidate_id")
    require_non_empty_string(selected_candidate, f"{label}.selected_candidate_id")
    require_non_empty_string(value.get("metric_name"), f"{label}.metric_name")
    require(
        value.get("objective") in {"minimize", "maximize"}, f"{label}.objective invalid"
    )
    metric_level = value.get("metric_level")
    if metric_level is not None:
        require(metric_level in PREDICTION_LEVELS, f"{label}.metric_level invalid")
    evaluation_scope = value.get("evaluation_scope")
    if evaluation_scope is not None:
        require(
            evaluation_scope in EVALUATION_SCOPES, f"{label}.evaluation_scope invalid"
        )
    validate_refit_slot_plan(
        value.get("refit_slot_plan"), f"{label}.refit_slot_plan", optional=True
    )
    require_optional_non_empty_string(
        value.get("reduction_id"), f"{label}.reduction_id"
    )
    selected_score = value.get("selected_score")
    require(
        isinstance(selected_score, (int, float)),
        f"{label}.selected_score must be numeric",
    )
    ranked = value.get("ranked_candidates")
    require(
        isinstance(ranked, list) and ranked,
        f"{label}.ranked_candidates must be non-empty",
    )
    require(
        ranked[0].get("candidate_id") == selected_candidate,
        f"{label} first ranked candidate must match selected_candidate_id",
    )
    seen: set[str] = set()
    for index, candidate in enumerate(ranked):
        candidate_label = f"{label}.ranked_candidates[{index}]"
        require(isinstance(candidate, dict), f"{candidate_label} must be an object")
        candidate_id = candidate.get("candidate_id")
        require_non_empty_string(candidate_id, f"{candidate_label}.candidate_id")
        require(
            candidate_id not in seen,
            f"{label} duplicate ranked candidate `{candidate_id}`",
        )
        seen.add(candidate_id)
        require(
            isinstance(candidate.get("score"), (int, float)),
            f"{candidate_label}.score numeric",
        )
        require(
            candidate.get("rank") == index + 1,
            f"{candidate_label}.rank must be {index + 1}",
        )


def validate_selection_metric(value: Any, label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object")
    require_non_empty_string(value.get("name"), f"{label}.name")
    require(
        value.get("objective") in {"minimize", "maximize"}, f"{label}.objective invalid"
    )


def validate_refit_slot_plan(value: Any, label: str, *, optional: bool = False) -> None:
    if value is None:
        require(optional, f"{label} must be an object")
        return
    require(isinstance(value, dict), f"{label} must be an object")
    strategy = value.get("strategy")
    require(strategy in {"refit_one", "refit_ensemble"}, f"{label}.strategy invalid")
    selection_level = value.get("selection_level")
    require(selection_level in PREDICTION_LEVELS, f"{label}.selection_level invalid")
    member_count = value.get("member_count")
    require(
        isinstance(member_count, int) and member_count >= 1,
        f"{label}.member_count invalid",
    )
    if strategy == "refit_one":
        require(member_count == 1, f"{label}.refit_one requires member_count=1")
    if strategy == "refit_ensemble":
        require(member_count >= 2, f"{label}.refit_ensemble requires member_count>=2")
    validate_selection_metric(
        value.get("selection_metric"), f"{label}.selection_metric"
    )
    require_optional_non_empty_string(
        value.get("reduction_id"), f"{label}.reduction_id"
    )


def validate_stacking_fit_contract(
    value: Any, label: str, *, optional: bool = False
) -> None:
    if value is None:
        require(optional, f"{label} must be an object")
        return
    require(isinstance(value, dict), f"{label} must be an object")
    require(
        value.get("meta_training_features") == "oof",
        f"{label}.meta_training_features invalid",
    )
    require(
        value.get("inference_features") == "refit_base_predictions",
        f"{label}.inference_features invalid",
    )
    protocol = value.get("selection_protocol")
    require(
        protocol in {"nested", "holdout", "reuse_oof"},
        f"{label}.selection_protocol invalid",
    )
    domain = value.get("meta_row_domain")
    require(domain in {"sample", "combo"}, f"{label}.meta_row_domain invalid")
    final_reduction_id = value.get("final_reduction_id")
    require_optional_non_empty_string(final_reduction_id, f"{label}.final_reduction_id")
    unsafe_allow_reuse_oof = value.get("unsafe_allow_reuse_oof", False)
    require(
        isinstance(unsafe_allow_reuse_oof, bool),
        f"{label}.unsafe_allow_reuse_oof boolean",
    )
    if protocol == "reuse_oof" and not unsafe_allow_reuse_oof:
        raise ContractError(f"{label} reuse_oof requires unsafe_allow_reuse_oof=true")
    if domain == "combo" and final_reduction_id is None:
        raise ContractError(
            f"{label} combo meta_row_domain requires final_reduction_id"
        )
