"""Check published schemas and their compatibility invariants."""

from __future__ import annotations

import json
from typing import Any

from .common import require
from .paths import (
    AGGREGATION_CONTROLLER_RESULT_SCHEMA_ID,
    AGGREGATION_CONTROLLER_TASK_SCHEMA_ID,
    CAMPAIGN_SPEC_SCHEMA_ID,
    COMBINATION_MODES,
    CONTROLLER_CAPABILITIES,
    CONTROLLER_MANIFEST_SCHEMA_ID,
    DATA_OUTPUT_PROVENANCE_SCHEMA_ID,
    DATA_PLAN_SCHEMA_ID,
    EARLY_STOPPING_RECORD_SCHEMA_ID,
    EXECUTION_BUNDLE_SCHEMA_ID,
    EXECUTION_PLAN_SCHEMA_ID,
    FIT_INFLUENCE_MECHANISMS,
    FIT_INFLUENCE_POLICIES,
    GRAPH_SPEC_SCHEMA_ID,
    MODEL_INPUT_SPEC_SCHEMA_ID,
    NODE_RESULT_SCHEMA_ID,
    NODE_TASK_SCHEMA_ID,
    OPENLINEAGE_FACETS_SCHEMA_ID,
    OUTPUT_BINDING_SCHEMA_ID,
    PARAMETER_PATCH_SCHEMA_ID,
    PIPELINE_DSL_SCHEMA_ID,
    PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_ID,
    PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_ID,
    PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_ID,
    PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID,
    PROCESS_ADAPTER_FRAME_SCHEMA_ID,
    REPLAY_OUTCOME_SCHEMA_ID,
    REPRESENTATION_CARDINALITIES,
    REPRESENTATION_COMPATIBILITY_OUTCOMES,
    REPRESENTATION_COMPATIBILITY_SEVERITIES,
    REPRESENTATION_MISSING_SOURCE_POLICIES,
    SCORE_SET_SCHEMA_ID,
    SELECTION_DECISION_SCHEMA_ID,
    SELECTION_POLICY_SCHEMA_ID,
    TRAINING_INFLUENCE_SCHEMA_ID,
    TRAINING_OUTCOME_SCHEMA_ID,
)


def validate_schema_artifact(schema: Any, expected_id: str, label: str) -> None:
    require(isinstance(schema, dict), f"{label} schema must be a JSON object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} schema must declare Draft 2020-12",
    )
    require(schema.get("$id") == expected_id, f"{label} schema has unexpected $id")
    require(schema.get("type") == "object", f"{label} schema root must be an object")

    required = schema.get("required")
    require(isinstance(required, list), f"{label} schema required list is missing")
    for field in ("schema_version", "schema_fingerprint", "plan_fingerprint", "plan"):
        require(field in required, f"{label} schema does not require `{field}`")

    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} schema properties are missing")
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} schema_version const must be 1",
    )

    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} schema $defs are missing")
    require(
        defs.get("sha256", {}).get("pattern") == "^[0-9A-Fa-f]{64}$",
        f"{label} sha256 definition is not the expected contract",
    )

    relation = defs.get("coordinator_relation")
    require(isinstance(relation, dict), f"{label} relation definition is missing")
    relation_required = relation.get("required")
    require(
        isinstance(relation_required, list)
        and "observation_id" in relation_required
        and "sample_id" in relation_required,
        f"{label} relation must require observation_id and sample_id",
    )
    require(
        relation.get("additionalProperties") is False,
        f"{label} relation must reject unknown identity fields",
    )


def validate_predict_cohort_envelope_v2_schema(
    schema: Any, expected_id: str, label: str
) -> None:
    require(isinstance(schema, dict), f"{label} V2 schema must be a JSON object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} V2 schema must declare Draft 2020-12",
    )
    require(schema.get("$id") == expected_id, f"{label} V2 schema has unexpected $id")
    require(schema.get("type") == "object", f"{label} V2 schema root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} V2 envelope root must be closed",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} V2 required list is missing")
    for field in (
        "schema_version",
        "schema_fingerprint",
        "plan_fingerprint",
        "plan",
        "predict_cohort",
    ):
        require(field in required, f"{label} V2 does not require `{field}`")
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} V2 properties are missing")
    require(
        properties.get("schema_version", {}).get("const") == 2,
        f"{label} V2 schema_version const must be 2",
    )
    require(
        properties.get("predict_cohort", {}).get("$ref") == "#/$defs/predict_cohort",
        f"{label} V2 must reference the closed predict_cohort definition",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} V2 schema defs are missing")
    cohort = defs.get("predict_cohort")
    require(isinstance(cohort, dict), f"{label} V2 predict_cohort definition is missing")
    require(
        cohort.get("additionalProperties") is False,
        f"{label} V2 predict_cohort must reject unknown fields",
    )
    cohort_required = cohort.get("required")
    require(
        isinstance(cohort_required, list),
        f"{label} V2 predict_cohort required list is missing",
    )
    for field in (
        "role",
        "physical_sample_ids",
        "origin_sample_ids",
        "target_names",
        "relation_fingerprint",
        "relations",
        "data_content_fingerprint",
        "cohort_fingerprint",
    ):
        require(
            field in cohort_required,
            f"{label} V2 predict_cohort does not require `{field}`",
        )
    cohort_properties = cohort.get("properties")
    require(
        isinstance(cohort_properties, dict)
        and cohort_properties.get("role", {}).get("enum")
        == ["external_test", "inference"],
        f"{label} V2 predict_cohort roles must be external_test/inference",
    )
    require(
        cohort_properties.get("relations", {}).get("$ref")
        == "#/$defs/coordinator_relation_set",
        f"{label} V2 predict_cohort must carry closed relation records",
    )
    require(
        isinstance(cohort.get("allOf"), list) and cohort["allOf"],
        f"{label} V2 predict_cohort must distinguish external_test targets from inference",
    )


def validate_feature_fusion_schema_artifact(
    schema: Any, expected_id: str, label: str
) -> None:
    require(
        isinstance(schema, dict), f"{label} feature-fusion schema must be a JSON object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} feature-fusion schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == expected_id,
        f"{label} feature-fusion schema has unexpected $id",
    )
    require(
        schema.get("type") == "object", f"{label} feature-fusion root must be an object"
    )
    required = schema.get("required")
    require(
        isinstance(required, list), f"{label} feature-fusion required list is missing"
    )
    for field in ("schema_version", "feature_set_id", "sources", "alignment"):
        require(
            field in required,
            f"{label} feature-fusion schema does not require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict), f"{label} feature-fusion properties are missing"
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} feature-fusion schema_version const must be 1",
    )
    for field in ("combination_plan", "representation_plan", "source_layout"):
        require(
            field in properties,
            f"{label} feature-fusion schema must declare optional `{field}`",
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} feature-fusion $defs are missing")
    for name in (
        "source",
        "alignment",
        "presence_mask",
        "combination_plan",
        "representation_plan",
        "combination_mode",
        "representation_missing_source_policy",
        "representation_cardinality",
        "source_layout",
    ):
        require(
            name in defs, f"{label} feature-fusion schema misses `{name}` definition"
        )
    require(
        set(defs.get("combination_mode", {}).get("enum", [])) == COMBINATION_MODES,
        f"{label} feature-fusion combination modes are not aligned",
    )
    require(
        set(defs.get("representation_missing_source_policy", {}).get("enum", []))
        == REPRESENTATION_MISSING_SOURCE_POLICIES,
        f"{label} feature-fusion missing-source policies are not aligned",
    )
    require(
        set(defs.get("representation_cardinality", {}).get("enum", []))
        == REPRESENTATION_CARDINALITIES,
        f"{label} feature-fusion representation cardinalities are not aligned",
    )


def validate_branch_view_schema_artifact(
    schema: Any, expected_id: str, label: str
) -> None:
    require(
        isinstance(schema, dict), f"{label} branch-view schema must be a JSON object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} branch-view schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == expected_id,
        f"{label} branch-view schema has unexpected $id",
    )
    require(
        schema.get("type") == "object", f"{label} branch-view root must be an object"
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} branch-view required list is missing")
    for field in ("view_id", "branch_id", "mode", "selector"):
        require(
            field in required, f"{label} branch-view schema does not require `{field}`"
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} branch-view $defs are missing")
    for name in ("branch_view_mode", "branch_view_selector"):
        require(name in defs, f"{label} branch-view schema misses `{name}` definition")
    modes = defs.get("branch_view_mode", {}).get("enum")
    require(isinstance(modes, list), f"{label} branch-view mode enum is missing")
    for expected in ("separation", "by_source", "by_metadata", "by_tag", "by_filter"):
        require(
            expected in modes,
            f"{label} branch-view mode enum must include `{expected}`",
        )


def validate_fitted_adapter_ref_schema_artifact(
    schema: Any, expected_id: str, label: str
) -> None:
    require(
        isinstance(schema, dict), f"{label} fitted-adapter schema must be a JSON object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} fitted-adapter schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == expected_id,
        f"{label} fitted-adapter schema has unexpected $id",
    )
    require(
        schema.get("type") == "object", f"{label} fitted-adapter root must be an object"
    )
    required = schema.get("required")
    require(
        isinstance(required, list), f"{label} fitted-adapter required list is missing"
    )
    for field in ("adapter_id", "adapter_version", "params_fingerprint"):
        require(
            field in required,
            f"{label} fitted-adapter schema does not require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict), f"{label} fitted-adapter properties are missing"
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} fitted-adapter schema_version const must be 1",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} fitted-adapter $defs are missing")
    for name in ("non_empty_id", "hex_fingerprint", "backend"):
        require(
            name in defs, f"{label} fitted-adapter schema misses `{name}` definition"
        )
    backends = defs.get("backend", {}).get("enum")
    require(
        isinstance(backends, list), f"{label} fitted-adapter backend enum is missing"
    )
    for expected in ("joblib", "pickle", "json", "numpy", "onnx", "raw"):
        require(
            expected in backends,
            f"{label} fitted-adapter backend enum must include `{expected}`",
        )


def validate_graph_spec_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} GraphSpec schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} GraphSpec schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == GRAPH_SPEC_SCHEMA_ID,
        f"{label} GraphSpec schema $id mismatch",
    )
    require(schema.get("type") == "object", f"{label} GraphSpec root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} GraphSpec root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} GraphSpec required list is missing")
    for field in ("id", "nodes"):
        require(field in required, f"{label} GraphSpec schema must require `{field}`")
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} GraphSpec schema definitions are missing")
    expected_node_kinds = [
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
    ]
    require(
        defs.get("node_kind", {}).get("enum") == expected_node_kinds,
        f"{label} GraphSpec node_kind enum is not aligned with Rust",
    )
    require(
        defs.get("port_kind", {}).get("enum")
        == ["data", "target", "prediction", "artifact", "metric", "control"],
        f"{label} GraphSpec port_kind enum is not aligned with Rust",
    )
    require(
        defs.get("port_cardinality", {}).get("enum") == ["one", "many", "optional"],
        f"{label} GraphSpec port_cardinality enum is not aligned with Rust",
    )
    require(
        defs.get("entity_unit_level", {}).get("enum")
        == ["physical_sample", "source_sample", "observation", "combo"],
        f"{label} GraphSpec entity_unit_level enum is not aligned with Rust",
    )
    require(
        defs.get("missingness_policy", {}).get("enum")
        == [
            "strict",
            "warn",
            "impute_declared",
            "mask",
            "partial_model",
            "pad_representation",
        ],
        f"{label} GraphSpec missingness_policy enum is not aligned with Rust",
    )
    for definition_name in (
        "port_spec",
        "port_schema",
        "port_ref",
        "edge_contract",
        "edge_spec",
        "graph_interface",
        "node_spec",
        "relation_contract",
    ):
        require(
            definition_name in defs,
            f"{label} GraphSpec schema misses `{definition_name}`",
        )
    relation_contract = defs.get("relation_contract")
    require(
        isinstance(relation_contract, dict)
        and relation_contract.get("additionalProperties") is False,
        f"{label} GraphSpec relation_contract must reject unknown fields",
    )
    relation_props = relation_contract.get("properties", {})
    require(
        isinstance(relation_props, dict)
        and "relation_fingerprint" in relation_props
        and "required" in relation_props,
        f"{label} GraphSpec relation_contract properties are incomplete",
    )
    port_props = defs.get("port_spec", {}).get("properties")
    require(
        isinstance(port_props, dict), f"{label} GraphSpec port_spec properties missing"
    )
    for property_name in ("unit_level", "alignment_key", "target_level"):
        require(
            property_name in port_props,
            f"{label} GraphSpec port_spec misses `{property_name}`",
        )
    edge_props = defs.get("edge_contract", {}).get("properties")
    require(
        isinstance(edge_props, dict),
        f"{label} GraphSpec edge_contract properties missing",
    )
    for property_name in (
        "unit_level",
        "alignment_key",
        "target_level",
        "relation_contract",
        "allows_broadcast",
        "missingness_policy",
    ):
        require(
            property_name in edge_props,
            f"{label} GraphSpec edge_contract misses `{property_name}`",
        )


def validate_pipeline_dsl_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} Pipeline DSL schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} Pipeline DSL schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == PIPELINE_DSL_SCHEMA_ID,
        f"{label} Pipeline DSL $id mismatch",
    )
    require(
        isinstance(schema.get("oneOf"), list),
        f"{label} Pipeline DSL root must use oneOf",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} Pipeline DSL $defs missing")
    expected_step_kinds = [
        "transform",
        "y_transform",
        "tag",
        "exclude",
        "filter",
        "sample_filter",
        "augmentation",
        "feature_augmentation",
        "sample_augmentation",
        "data_generation",
        "generation",
        "concat_transform",
        "model",
        "tuner",
        "finetune",
        "branch",
        "generator",
        "sequential",
        "merge",
        "merge_model",
        "chart",
    ]
    require(
        defs.get("canonical_step_kind", {}).get("enum") == expected_step_kinds,
        f"{label} Pipeline DSL canonical step enum is not aligned",
    )
    expected_generator_keys = [
        "_or_",
        "_cartesian_",
        "_chain_",
        "_grid_",
        "_range_",
        "_log_range_",
        "_zip_",
        "_sample_",
    ]
    require(
        defs.get("compat_generator_key", {}).get("enum") == expected_generator_keys,
        f"{label} Pipeline DSL compat generator enum is not aligned",
    )
    for definition_name in (
        "canonical_pipeline_dsl",
        "canonical_step",
        "canonical_branch",
        "canonical_stage",
        "compat_pipeline_object",
        "compat_step",
        "compat_step_array",
        "compat_step_object",
        "pipeline_unit_contract",
    ):
        require(
            definition_name in defs,
            f"{label} Pipeline DSL schema misses `{definition_name}`",
        )
    require(
        defs.get("entity_unit_level", {}).get("enum")
        == ["physical_sample", "source_sample", "observation", "combo"],
        f"{label} Pipeline DSL entity_unit_level enum is not aligned",
    )
    unit_contract_props = defs.get("pipeline_unit_contract", {}).get("properties")
    require(
        isinstance(unit_contract_props, dict),
        f"{label} Pipeline DSL unit contract properties missing",
    )
    for property_name in (
        "name",
        "representation",
        "unit_level",
        "alignment_key",
        "target_level",
    ):
        require(
            property_name in unit_contract_props,
            f"{label} Pipeline DSL unit contract misses `{property_name}`",
        )
    for pipeline_def in ("canonical_pipeline_dsl", "compat_pipeline_object"):
        pipeline_props = defs.get(pipeline_def, {}).get("properties")
        require(
            isinstance(pipeline_props, dict),
            f"{label} Pipeline DSL {pipeline_def} properties missing",
        )
        for property_name in ("input", "output"):
            require(
                pipeline_props.get(property_name, {}).get("$ref")
                == "#/$defs/pipeline_unit_contract",
                f"{label} Pipeline DSL {pipeline_def}.{property_name} must use pipeline_unit_contract",
            )
    compat_properties = defs.get("compat_step_object", {}).get("properties")
    require(
        isinstance(compat_properties, dict),
        f"{label} Pipeline DSL compat properties missing",
    )
    for property_name in (
        "class",
        "function",
        "ref",
        "type",
        "name",
        "step",
        "tuner",
        "finetune",
    ):
        require(
            property_name in compat_properties,
            f"{label} Pipeline DSL compat schema misses `{property_name}` alias property",
        )


def validate_campaign_spec_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} CampaignSpec schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} CampaignSpec schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == CAMPAIGN_SPEC_SCHEMA_ID,
        f"{label} CampaignSpec $id mismatch",
    )
    require(
        schema.get("type") == "object", f"{label} CampaignSpec root must be an object"
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} CampaignSpec root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} CampaignSpec required list missing")
    require("id" in required, f"{label} CampaignSpec schema must require `id`")
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} CampaignSpec properties missing")
    require(
        "branch_view_plans" in properties,
        f"{label} CampaignSpec schema must declare branch_view_plans",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} CampaignSpec $defs missing")
    require(
        defs.get("split_unit", {}).get("enum")
        == ["physical_sample", "observation", "sample", "target", "group"],
        f"{label} CampaignSpec split_unit enum is not aligned",
    )
    require(
        defs.get("prediction_level", {}).get("enum")
        == ["observation", "sample", "target", "group"],
        f"{label} CampaignSpec prediction_level enum is not aligned",
    )
    require(
        defs.get("aggregation_method", {}).get("enum")
        == ["none", "mean", "weighted_mean", "median", "vote", "custom_controller"],
        f"{label} CampaignSpec aggregation_method enum is not aligned",
    )
    require(
        defs.get("aggregation_weights", {}).get("enum")
        == ["none", "quality", "repetition_count", "controller_emitted"],
        f"{label} CampaignSpec aggregation_weights enum is not aligned",
    )
    require(
        defs.get("generation_strategy", {}).get("enum") == ["none", "cartesian", "zip"],
        f"{label} CampaignSpec generation_strategy enum is not aligned",
    )
    require(
        defs.get("branch_view_mode", {}).get("enum")
        == ["separation", "by_source", "by_metadata", "by_tag", "by_filter"],
        f"{label} CampaignSpec branch_view_mode enum is not aligned",
    )
    for definition_name in (
        "leakage_policy",
        "aggregation_policy",
        "aggregation_controller_spec",
        "fold_set",
        "split_invocation",
        "generation_spec",
        "generation_constraints",
        "choice_ref",
        "data_model_shape_plan",
        "data_view_policy",
        "data_binding",
        "data_view_selector",
        "branch_view_plan",
    ):
        require(
            definition_name in defs,
            f"{label} CampaignSpec schema misses `{definition_name}`",
        )
    branch_view_properties = defs.get("branch_view_plan", {}).get("properties")
    require(
        isinstance(branch_view_properties, dict)
        and "selector" in branch_view_properties,
        f"{label} CampaignSpec branch_view_plan must declare selector",
    )
    # Lock the view_id/branch_id identifier pattern to the strict pattern that
    # dag-ml-data's `coordinator_branch_view.schema.json` uses. Without this
    # check, dag-ml could accept identifiers with spaces or other characters
    # that dag-ml-data would reject on the same payload.
    for field in ("view_id", "branch_id"):
        ref = branch_view_properties.get(field, {}).get("$ref")
        require(
            ref == "#/$defs/identifier",
            f"{label} CampaignSpec branch_view_plan.{field} must $ref identifier pattern, got `{ref}`",
        )


def validate_execution_plan_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} ExecutionPlan schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} ExecutionPlan schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == EXECUTION_PLAN_SCHEMA_ID,
        f"{label} ExecutionPlan schema $id mismatch",
    )
    require(
        schema.get("type") == "object", f"{label} ExecutionPlan root must be an object"
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} ExecutionPlan root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} ExecutionPlan required list missing")
    for field in (
        "id",
        "graph_plan",
        "campaign",
        "node_plans",
        "controller_manifests",
        "variants",
        "graph_fingerprint",
        "campaign_fingerprint",
        "controller_fingerprint",
    ):
        require(
            field in required, f"{label} ExecutionPlan schema must require `{field}`"
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} ExecutionPlan $defs missing")
    require(
        defs.get("phase", {}).get("enum")
        == ["COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"],
        f"{label} ExecutionPlan phase enum is not aligned",
    )
    require(
        set(defs.get("controller_capability", {}).get("enum", []))
        == CONTROLLER_CAPABILITIES,
        f"{label} ExecutionPlan capability enum is not aligned",
    )
    require(
        defs.get("node_kind", {}).get("enum")
        == [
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
        ],
        f"{label} ExecutionPlan node_kind enum is not aligned",
    )
    for definition_name in (
        "graph_plan",
        "node_plan",
        "variant_plan",
        "generation_choice",
        "generation_param_override",
        "fold_set",
    ):
        require(
            definition_name in defs,
            f"{label} ExecutionPlan schema misses `{definition_name}`",
        )


def validate_model_input_spec_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict), f"{label} ModelInputSpec schema must be an object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} ModelInputSpec schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == MODEL_INPUT_SPEC_SCHEMA_ID,
        f"{label} ModelInputSpec schema $id mismatch",
    )
    require(
        schema.get("type") == "object", f"{label} ModelInputSpec root must be an object"
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} ModelInputSpec root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} ModelInputSpec required list missing")
    for field in ("schema_version", "ports"):
        require(
            field in required, f"{label} ModelInputSpec schema must require `{field}`"
        )
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} ModelInputSpec properties missing")
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} ModelInputSpec schema_version const must be 1",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} ModelInputSpec $defs missing")
    require("input_port" in defs, f"{label} ModelInputSpec schema misses input_port")
    require(
        "fusion_policy" in defs, f"{label} ModelInputSpec schema misses fusion_policy"
    )
    for definition_name in (
        "combination_plan",
        "representation_plan",
        "combination_mode",
        "representation_missing_source_policy",
        "representation_cardinality",
    ):
        require(
            definition_name in defs,
            f"{label} ModelInputSpec schema misses {definition_name}",
        )
    require(
        "fit_influence_policy" in properties,
        f"{label} ModelInputSpec schema misses fit_influence_policy property",
    )
    require(
        set(defs.get("fit_influence_policy", {}).get("enum", []))
        == FIT_INFLUENCE_POLICIES,
        f"{label} ModelInputSpec fit influence enum is not aligned",
    )
    require(
        defs.get("fusion_policy", {}).get("properties", {}).get("mode", {}).get("enum")
        == [
            "single_source",
            "concatenate_features",
            "stack_samples",
            "dict_by_source",
            "custom",
        ],
        f"{label} ModelInputSpec fusion modes are not aligned",
    )
    require(
        "representation_plan" in defs.get("fusion_policy", {}).get("properties", {}),
        f"{label} ModelInputSpec fusion policy misses representation_plan",
    )


def validate_data_plan_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} DataPlan schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} DataPlan schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == DATA_PLAN_SCHEMA_ID,
        f"{label} DataPlan schema $id mismatch",
    )
    require(schema.get("type") == "object", f"{label} DataPlan root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} DataPlan root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} DataPlan required list missing")
    for field in ("schema_version", "id", "steps", "output_ports"):
        require(field in required, f"{label} DataPlan schema must require `{field}`")
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} DataPlan properties missing")
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} DataPlan schema_version const must be 1",
    )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} DataPlan $defs missing")
    require("data_plan_step" in defs, f"{label} DataPlan schema misses data_plan_step")
    require(
        defs.get("data_plan_step_kind", {}).get("enum")
        == ["materialize", "adapt", "align", "join", "collate"],
        f"{label} DataPlan step kinds are not aligned",
    )


def validate_controller_manifest_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict), f"{label} ControllerManifest schema must be an object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} ControllerManifest schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == CONTROLLER_MANIFEST_SCHEMA_ID,
        f"{label} ControllerManifest schema $id mismatch",
    )
    require(
        schema.get("type") == "object",
        f"{label} ControllerManifest root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} ControllerManifest root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list), f"{label} ControllerManifest required list missing"
    )
    for field in (
        "controller_id",
        "controller_version",
        "operator_kind",
        "supported_phases",
        "fit_scope",
        "rng_policy",
        "artifact_policy",
    ):
        require(
            field in required,
            f"{label} ControllerManifest schema must require `{field}`",
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} ControllerManifest $defs missing")
    require(
        defs.get("node_kind", {}).get("enum")
        == [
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
        ],
        f"{label} ControllerManifest node_kind enum is not aligned",
    )
    require(
        set(defs.get("controller_capability", {}).get("enum", []))
        == CONTROLLER_CAPABILITIES,
        f"{label} ControllerManifest capability enum is not aligned",
    )
    require(
        set(defs.get("fit_influence_policy", {}).get("enum", []))
        == FIT_INFLUENCE_POLICIES,
        f"{label} ControllerManifest fit influence enum is not aligned",
    )
    require(
        defs.get("controller_fit_scope", {}).get("enum")
        == ["stateless", "fold_train", "full_train", "inference_only"],
        f"{label} ControllerManifest fit_scope enum is not aligned",
    )
    require(
        defs.get("rng_policy", {}).get("enum")
        == [
            "uses_core_seed",
            "ignores_seed",
            "externally_deterministic",
            "nondeterministic",
        ],
        f"{label} ControllerManifest rng_policy enum is not aligned",
    )
    require(
        defs.get("artifact_policy", {}).get("enum")
        == ["serializable", "host_only", "content_addressed", "replay_required"],
        f"{label} ControllerManifest artifact_policy enum is not aligned",
    )
    for definition_name in (
        "port_spec",
        "model_input_spec",
        "model_input_fusion_policy",
        "fit_influence_policy",
        "combination_plan",
        "representation_plan",
        "combination_mode",
        "representation_missing_source_policy",
        "representation_cardinality",
    ):
        require(
            definition_name in defs,
            f"{label} ControllerManifest schema misses `{definition_name}`",
        )
    require(
        "representation_plan"
        in defs.get("model_input_fusion_policy", {}).get("properties", {}),
        f"{label} ControllerManifest model input fusion policy misses representation_plan",
    )


def validate_selection_policy_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict), f"{label} SelectionPolicy schema must be an object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} SelectionPolicy schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == SELECTION_POLICY_SCHEMA_ID,
        f"{label} SelectionPolicy $id mismatch",
    )
    require(
        schema.get("type") == "object",
        f"{label} SelectionPolicy root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} SelectionPolicy root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list), f"{label} SelectionPolicy required list missing"
    )
    for field in ("id", "metric"):
        require(
            field in required, f"{label} SelectionPolicy schema must require `{field}`"
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} SelectionPolicy $defs missing")
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} SelectionPolicy properties missing")
    for field in (
        "evaluation_scope",
        "refit_slot_plan",
        "stacking_fit_contract",
        "reduction_id",
    ):
        require(
            field in properties,
            f"{label} SelectionPolicy schema must declare `{field}`",
        )
    require(
        defs.get("metric_objective", {}).get("enum") == ["minimize", "maximize"],
        f"{label} SelectionPolicy objective enum is not aligned",
    )
    require(
        defs.get("prediction_level", {}).get("enum")
        == ["observation", "sample", "target", "group"],
        f"{label} SelectionPolicy prediction level enum is not aligned",
    )
    require(
        defs.get("entity_unit_level", {}).get("enum")
        == ["physical_sample", "source_sample", "observation", "combo"],
        f"{label} SelectionPolicy entity unit enum is not aligned",
    )
    require(
        defs.get("evaluation_scope", {}).get("enum")
        == ["oof", "holdout", "final", "train", "refit"],
        f"{label} SelectionPolicy evaluation scope enum is not aligned",
    )
    require(
        defs.get("refit_strategy", {}).get("enum") == ["refit_one", "refit_ensemble"],
        f"{label} SelectionPolicy refit strategy enum is not aligned",
    )
    require(
        defs.get("meta_row_domain", {}).get("enum") == ["sample", "combo"],
        f"{label} SelectionPolicy meta row domain enum is not aligned",
    )
    require(
        "selection_metric" in defs, f"{label} SelectionPolicy misses selection_metric"
    )
    for definition_name in (
        "evaluation_result",
        "refit_slot_plan",
        "stacking_fit_contract",
    ):
        require(
            definition_name in defs,
            f"{label} SelectionPolicy misses {definition_name}",
        )


def validate_selection_decision_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict), f"{label} SelectionDecision schema must be an object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} SelectionDecision schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == SELECTION_DECISION_SCHEMA_ID,
        f"{label} SelectionDecision $id mismatch",
    )
    require(
        schema.get("type") == "object",
        f"{label} SelectionDecision root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} SelectionDecision root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list), f"{label} SelectionDecision required list missing"
    )
    for field in (
        "policy_id",
        "selected_candidate_id",
        "metric_name",
        "objective",
        "selected_score",
        "ranked_candidates",
    ):
        require(
            field in required,
            f"{label} SelectionDecision schema must require `{field}`",
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} SelectionDecision $defs missing")
    properties = schema.get("properties")
    require(
        isinstance(properties, dict), f"{label} SelectionDecision properties missing"
    )
    for field in ("evaluation_scope", "refit_slot_plan", "reduction_id"):
        require(
            field in properties,
            f"{label} SelectionDecision schema must declare `{field}`",
        )
    require(
        defs.get("metric_objective", {}).get("enum") == ["minimize", "maximize"],
        f"{label} SelectionDecision objective enum is not aligned",
    )
    require(
        defs.get("prediction_level", {}).get("enum")
        == ["observation", "sample", "target", "group"],
        f"{label} SelectionDecision prediction level enum is not aligned",
    )
    require(
        defs.get("evaluation_scope", {}).get("enum")
        == ["oof", "holdout", "final", "train", "refit"],
        f"{label} SelectionDecision evaluation scope enum is not aligned",
    )
    require(
        defs.get("refit_strategy", {}).get("enum") == ["refit_one", "refit_ensemble"],
        f"{label} SelectionDecision refit strategy enum is not aligned",
    )
    require(
        "ranked_candidate" in defs, f"{label} SelectionDecision misses ranked_candidate"
    )
    require(
        "refit_slot_plan" in defs, f"{label} SelectionDecision misses refit_slot_plan"
    )


def validate_openlineage_facets_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict), f"{label} OpenLineage facets schema must be an object"
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} OpenLineage facets schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == OPENLINEAGE_FACETS_SCHEMA_ID,
        f"{label} OpenLineage facets schema has unexpected $id",
    )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict), f"{label} OpenLineage facets schema $defs are missing"
    )
    for definition_name in (
        "DagmlReproducibilityRunFacet",
        "DagmlOofSafetyRunFacet",
        "DagmlPlanJobFacet",
        "DagmlDatasetContractFacet",
    ):
        definition = defs.get(definition_name)
        require(
            isinstance(definition, dict),
            f"{label} OpenLineage facets schema misses `{definition_name}`",
        )
        required = definition.get("required")
        require(
            isinstance(required, list) and "_schemaURL" in required,
            f"{label} `{definition_name}` must require _schemaURL",
        )
        require(
            definition.get("additionalProperties") in {False, True},
            f"{label} `{definition_name}` must declare additionalProperties explicitly",
        )


def validate_prediction_cache_tensor_metadata_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} prediction-cache tensor metadata schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} prediction-cache tensor metadata schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_ID,
        f"{label} prediction-cache tensor metadata schema has unexpected $id",
    )
    require(
        schema.get("type") == "object",
        f"{label} prediction-cache tensor metadata root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} prediction-cache tensor metadata root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} prediction-cache tensor metadata required list is missing",
    )
    for field in (
        "schema_version",
        "requirement_key",
        "cache_id",
        "prediction_level",
        "rows",
        "cols",
        "blocks",
    ):
        require(
            field in required,
            f"{label} prediction-cache tensor metadata must require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict),
        f"{label} prediction-cache tensor metadata properties are missing",
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} prediction-cache tensor metadata schema_version const must be 1",
    )
    require(
        properties.get("prediction_level", {}).get("enum")
        == ["sample", "target", "group"],
        f"{label} prediction-cache tensor metadata prediction_level enum mismatch",
    )
    for field in ("relation_fingerprint", "evaluation_scope", "reduction_id"):
        require(
            field in properties,
            f"{label} prediction-cache tensor metadata must declare optional `{field}`",
        )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict)
        and "block_metadata" in defs
        and "prediction_unit_id" in defs
        and "sha256" in defs
        and "evaluation_scope" in defs,
        f"{label} prediction-cache tensor metadata schema definitions are incomplete",
    )
    require(
        defs.get("sha256", {}).get("pattern") == "^[0-9A-Fa-f]{64}$",
        f"{label} prediction-cache tensor metadata sha256 definition mismatch",
    )
    require(
        defs.get("evaluation_scope", {}).get("enum")
        == ["oof", "holdout", "final", "train", "refit"],
        f"{label} prediction-cache tensor metadata evaluation scope enum mismatch",
    )
    block_properties = defs.get("block_metadata", {}).get("properties")
    require(
        isinstance(block_properties, dict),
        f"{label} prediction-cache tensor metadata block properties missing",
    )
    for field in ("relation_fingerprint", "evaluation_scope", "reduction_id"):
        require(
            field in block_properties,
            f"{label} prediction-cache tensor block metadata must declare optional `{field}`",
        )


def validate_prediction_cache_columnar_tensor_metadata_schema(
    schema: Any, label: str
) -> None:
    require(
        isinstance(schema, dict),
        f"{label} prediction-cache columnar tensor metadata schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} prediction-cache columnar tensor metadata schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_ID,
        f"{label} prediction-cache columnar tensor metadata schema has unexpected $id",
    )
    require(
        schema.get("type") == "object",
        f"{label} prediction-cache columnar tensor metadata root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} prediction-cache columnar tensor metadata root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} prediction-cache columnar tensor metadata required list is missing",
    )
    for field in (
        "schema_version",
        "requirement_key",
        "cache_id",
        "prediction_level",
        "rows",
        "cols",
        "layout",
        "column_offsets",
        "blocks",
    ):
        require(
            field in required,
            f"{label} prediction-cache columnar tensor metadata must require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict),
        f"{label} prediction-cache columnar tensor metadata properties are missing",
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} prediction-cache columnar tensor metadata schema_version const must be 1",
    )
    require(
        properties.get("layout", {}).get("const") == "column_major_f64",
        f"{label} prediction-cache columnar tensor metadata layout const mismatch",
    )
    require(
        properties.get("prediction_level", {}).get("enum")
        == ["sample", "target", "group"],
        f"{label} prediction-cache columnar tensor metadata prediction_level enum mismatch",
    )
    for field in ("relation_fingerprint", "evaluation_scope", "reduction_id"):
        require(
            field in properties,
            f"{label} prediction-cache columnar tensor metadata must declare optional `{field}`",
        )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict)
        and "block_metadata" in defs
        and "prediction_unit_id" in defs
        and "sha256" in defs
        and "evaluation_scope" in defs,
        f"{label} prediction-cache columnar tensor metadata schema definitions are incomplete",
    )
    require(
        defs.get("sha256", {}).get("pattern") == "^[0-9A-Fa-f]{64}$",
        f"{label} prediction-cache columnar tensor metadata sha256 definition mismatch",
    )
    require(
        defs.get("evaluation_scope", {}).get("enum")
        == ["oof", "holdout", "final", "train", "refit"],
        f"{label} prediction-cache columnar tensor metadata evaluation scope enum mismatch",
    )
    block_properties = defs.get("block_metadata", {}).get("properties")
    require(
        isinstance(block_properties, dict),
        f"{label} prediction-cache columnar tensor metadata block properties missing",
    )
    for field in ("relation_fingerprint", "evaluation_scope", "reduction_id"):
        require(
            field in block_properties,
            f"{label} prediction-cache columnar tensor block metadata must declare optional `{field}`",
        )


def validate_aggregation_controller_task_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} aggregation-controller task schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} aggregation-controller task schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == AGGREGATION_CONTROLLER_TASK_SCHEMA_ID,
        f"{label} aggregation-controller task schema has unexpected $id",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} aggregation-controller task schema root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} aggregation-controller task schema required list is missing",
    )
    for field in ("schema_version", "task_id", "controller_id", "policy", "input"):
        require(
            field in required,
            f"{label} aggregation-controller task schema must require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict),
        f"{label} aggregation-controller task schema properties are missing",
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} aggregation-controller task schema_version const must be 1",
    )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict), f"{label} aggregation-controller task $defs missing"
    )
    for definition_name in (
        "aggregation_policy",
        "aggregation_controller_spec",
        "reduction_plan",
        "reduction_role",
        "reduction_axis",
        "reduction_method",
        "reduction_task_compatibility",
        "entity_unit_level",
        "observation_to_sample_input",
        "sample_to_unit_input",
        "observation_prediction_block",
        "prediction_block",
        "sample_relation_set",
        "prediction_unit_id",
    ):
        require(
            definition_name in defs,
            f"{label} aggregation-controller task schema misses `{definition_name}`",
        )
    require(
        defs["aggregation_policy"]["properties"]["method"].get("const")
        == "custom_controller",
        f"{label} aggregation-controller task policy must pin custom_controller method",
    )
    require(
        defs.get("aggregation_method", {}).get("enum")
        == [
            "none",
            "mean",
            "weighted_mean",
            "median",
            "vote",
            "robust_mean",
            "exclude_outliers",
            "custom_controller",
        ],
        f"{label} aggregation-controller task aggregation methods are not aligned",
    )
    require(
        defs.get("reduction_method", {}).get("enum")
        == [
            "mean",
            "weighted_mean",
            "median",
            "vote",
            "robust_mean",
            "exclude_outliers",
            "custom",
        ],
        f"{label} aggregation-controller task reduction methods are not aligned",
    )
    require(
        defs.get("reduction_role", {}).get("enum")
        == ["score", "persist", "fold_ensemble", "meta_feature", "final_output"],
        f"{label} aggregation-controller task reduction roles are not aligned",
    )
    require(
        defs.get("reduction_axis", {}).get("enum")
        == ["unit", "fold", "model", "metric"],
        f"{label} aggregation-controller task reduction axes are not aligned",
    )
    require(
        defs.get("entity_unit_level", {}).get("enum")
        == ["physical_sample", "source_sample", "observation", "combo"],
        f"{label} aggregation-controller task entity unit levels are not aligned",
    )


def validate_aggregation_controller_result_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} aggregation-controller result schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} aggregation-controller result schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == AGGREGATION_CONTROLLER_RESULT_SCHEMA_ID,
        f"{label} aggregation-controller result schema has unexpected $id",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} aggregation-controller result schema root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} aggregation-controller result schema required list is missing",
    )
    for field in ("schema_version", "task_id", "output"):
        require(
            field in required,
            f"{label} aggregation-controller result schema must require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict),
        f"{label} aggregation-controller result schema properties are missing",
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} aggregation-controller result schema_version const must be 1",
    )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict), f"{label} aggregation-controller result $defs missing"
    )
    for definition_name in (
        "sample_output",
        "unit_output",
        "reduction_plan",
        "reduction_role",
        "reduction_axis",
        "reduction_method",
        "reduction_task_compatibility",
        "entity_unit_level",
        "prediction_block",
        "aggregated_prediction_block",
        "prediction_unit_id",
    ):
        require(
            definition_name in defs,
            f"{label} aggregation-controller result schema misses `{definition_name}`",
        )
    require(
        defs.get("reduction_method", {}).get("enum")
        == [
            "mean",
            "weighted_mean",
            "median",
            "vote",
            "robust_mean",
            "exclude_outliers",
            "custom",
        ],
        f"{label} aggregation-controller result reduction methods are not aligned",
    )
    require(
        defs.get("reduction_role", {}).get("enum")
        == ["score", "persist", "fold_ensemble", "meta_feature", "final_output"],
        f"{label} aggregation-controller result reduction roles are not aligned",
    )
    require(
        defs.get("reduction_axis", {}).get("enum")
        == ["unit", "fold", "model", "metric"],
        f"{label} aggregation-controller result reduction axes are not aligned",
    )
    require(
        defs.get("entity_unit_level", {}).get("enum")
        == ["physical_sample", "source_sample", "observation", "combo"],
        f"{label} aggregation-controller result entity unit levels are not aligned",
    )


def validate_versioned_object_schema(
    schema: Any,
    expected_id: str,
    required_fields: set[str],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    require(isinstance(schema, dict), f"{label} schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} schema must declare Draft 2020-12",
    )
    require(schema.get("$id") == expected_id, f"{label} schema $id mismatch")
    require(schema.get("type") == "object", f"{label} root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} required list is missing")
    require(
        required_fields <= set(required),
        f"{label} required fields drifted: {sorted(required_fields - set(required))}",
    )
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} properties are missing")
    version = properties.get("schema_version")
    require(
        isinstance(version, dict)
        and version.get("type") == "integer"
        and version.get("const") == 1,
        f"{label} schema_version must be integer const 1",
    )
    defs = schema.get("$defs", {})
    require(isinstance(defs, dict), f"{label} $defs must be an object")
    return properties, defs


def validate_parameter_patch_schema(schema: Any, label: str) -> None:
    properties, defs = validate_versioned_object_schema(
        schema,
        PARAMETER_PATCH_SCHEMA_ID,
        {"schema_version", "node_id", "namespace", "path", "value"},
        label,
    )
    require(
        properties.get("namespace", {}).get("$ref") == "#/$defs/parameter_namespace",
        f"{label} namespace must use the canonical definition",
    )
    require(
        defs.get("parameter_namespace", {}).get("enum")
        == ["operator", "fit", "control", "structural"],
        f"{label} namespace enum drifted",
    )
    path = properties.get("path", {})
    require(
        path.get("type") == "array" and path.get("minItems") == 1,
        f"{label} path must be a non-empty array",
    )
    target = defs.get("parameter_patch_target", {})
    require(
        set(target.get("required", [])) == {"node_id", "namespace", "path"},
        f"{label} ParameterPatchTarget shape drifted",
    )


def validate_training_influence_schema(schema: Any, label: str) -> None:
    properties, defs = validate_versioned_object_schema(
        schema,
        TRAINING_INFLUENCE_SCHEMA_ID,
        {"schema_version", "relation_fingerprint", "entries", "manifest_fingerprint"},
        label,
    )
    require(
        "training_outcome_fingerprint" not in properties,
        f"{label} must not expose recursive training_outcome_fingerprint",
    )
    require(
        "training_outcome_fingerprint" not in json.dumps(schema, sort_keys=True),
        f"{label} must reject even an optional recursive outcome property",
    )
    entry = defs.get("training_influence_entry", {})
    require(
        {
            "kind",
            "scope_id",
            "node_id",
            "physical_sample_ids",
            "origin_sample_ids",
            "group_ids",
        }
        <= set(entry.get("required", [])),
        f"{label} influence entry required fields drifted",
    )
    entry_properties = entry.get("properties", {})
    require(
        "default" not in entry_properties.get("node_id", {}),
        f"{label} required node_id must not declare a default",
    )
    for field in ("origin_sample_ids", "group_ids"):
        reference = entry_properties.get(field, {}).get("$ref")
        require(reference == "#/$defs/sorted_identifiers", f"{label} {field} drifted")
    require(
        "default" not in defs.get("sorted_identifiers", {}),
        f"{label} required identity sets must not declare defaults",
    )


def validate_output_binding_schema(schema: Any, label: str) -> None:
    required = {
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
    properties, defs = validate_versioned_object_schema(
        schema, OUTPUT_BINDING_SCHEMA_ID, required, label
    )
    require(
        "default" in properties.get("unit_level", {})
        and properties.get("unit_level", {}).get("default") is None,
        f"{label} unit_level must default explicitly to null",
    )
    require(
        "default" in properties.get("refit_strategy", {})
        and properties.get("refit_strategy", {}).get("default") is None,
        f"{label} refit_strategy must default explicitly to null",
    )
    require(
        defs.get("prediction_kind", {}).get("enum")
        == [
            "regression_point",
            "class_label",
            "class_probability",
            "decision_score",
        ],
        f"{label} prediction kinds drifted",
    )
    bound = defs.get("bound_output", {})
    require(
        {
            "binding",
            "predictions",
            "observation_predictions",
            "aggregated_predictions",
        }
        <= set(bound.get("required", [])),
        f"{label} bound_output fields drifted",
    )


def validate_estimator_support_schema(
    schema: Any,
    expected_id: str,
    required_fields: set[str],
    label: str,
) -> None:
    _properties, defs = validate_versioned_object_schema(
        schema, expected_id, required_fields, label
    )
    if expected_id == EXECUTION_BUNDLE_SCHEMA_ID:
        for definition_name in (
            "prediction_requirement",
            "prediction_cache_block_record",
            "prediction_cache_record",
        ):
            definition = defs.get(definition_name, {})
            properties = definition.get("properties", {})
            require(
                properties.get("prediction_level", {}).get("default") == "sample"
                and properties.get("unit_ids", {}).get("default") == [],
                f"{label} {definition_name} legacy prediction defaults drifted",
            )
            required = set(definition.get("required", []))
            require(
                "prediction_level" not in required and "unit_ids" not in required,
                f"{label} {definition_name} additive prediction fields must stay optional",
            )
    if expected_id == PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_ID:
        payload = defs.get("cache_payload", {})
        properties = payload.get("properties", {})
        require(
            properties.get("prediction_level", {}).get("default") == "sample"
            and properties.get("blocks", {}).get("default") == []
            and properties.get("aggregated_blocks", {}).get("default") == [],
            f"{label} cache payload legacy defaults drifted",
        )
        required = set(payload.get("required", []))
        require(
            not {"prediction_level", "blocks", "aggregated_blocks"} & required,
            f"{label} cache payload additive fields must stay optional",
        )


def validate_training_outcome_schema(schema: Any, label: str) -> None:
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
    properties, _defs = validate_versioned_object_schema(
        schema, TRAINING_OUTCOME_SCHEMA_ID, required, label
    )
    require(
        properties.get("parameter_patches", {}).get("default") == [],
        f"{label} parameter_patches must default explicitly to []",
    )
    require(
        "default" in properties.get("portable_prediction_caches", {})
        and properties.get("portable_prediction_caches", {}).get("default") is None,
        f"{label} portable caches must default explicitly to null",
    )
    require(
        properties.get("score_set", {}).get("$ref") == SCORE_SET_SCHEMA_ID,
        f"{label} score_set must be mandatory and non-null",
    )
    require(
        properties.get("warnings", {}).get("default") == []
        and properties.get("diagnostics", {}).get("default") == {},
        f"{label} warning/diagnostic defaults drifted",
    )


def validate_replay_outcome_schema(schema: Any, label: str) -> None:
    required = {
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
    properties, _defs = validate_versioned_object_schema(
        schema, REPLAY_OUTCOME_SCHEMA_ID, required, label
    )
    require(
        properties.get("warnings", {}).get("default") == []
        and properties.get("diagnostics", {}).get("default") == {},
        f"{label} warning/diagnostic defaults drifted",
    )


def validate_data_output_provenance_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} data-output provenance schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} data-output provenance schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == DATA_OUTPUT_PROVENANCE_SCHEMA_ID,
        f"{label} data-output provenance schema has unexpected $id",
    )
    require(
        schema.get("type") == "object",
        f"{label} data-output provenance root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} data-output provenance root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} data-output provenance required list is missing",
    )
    for field in ("schema_version", "producer_node", "producer_port", "producer_phase"):
        require(
            field in required,
            f"{label} data-output provenance schema must require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict),
        f"{label} data-output provenance properties are missing",
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} data-output provenance schema_version const must be 1",
    )
    require(
        properties.get("producer_phase", {}).get("enum")
        == ["COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"],
        f"{label} data-output provenance phase enum mismatch",
    )
    for field in (
        "representation_plan",
        "representation_replay_manifest",
        "representation_compatibility",
        "relation_delta_fingerprint",
    ):
        require(
            field in properties,
            f"{label} data-output provenance must declare optional `{field}`",
        )
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} data-output provenance $defs are missing")
    for definition_name in (
        "combination_plan",
        "representation_plan",
        "representation_replay_manifest",
        "representation_compatibility_report",
        "representation_sample_observation_mapping",
        "representation_combo_selection_record",
        "representation_compatibility_severity",
        "representation_compatibility_outcome",
        "combination_mode",
        "representation_missing_source_policy",
        "representation_cardinality",
    ):
        require(
            definition_name in defs,
            f"{label} data-output provenance misses `{definition_name}` definition",
        )
    require(
        defs.get("identifier", {}).get("pattern") == "^[A-Za-z0-9_.:-]+$",
        f"{label} data-output provenance identifier definition mismatch",
    )
    require(
        defs.get("sha256", {}).get("pattern") == "^[0-9A-Fa-f]{64}$",
        f"{label} data-output provenance sha256 definition mismatch",
    )
    require(
        set(defs.get("representation_compatibility_severity", {}).get("enum", []))
        == REPRESENTATION_COMPATIBILITY_SEVERITIES,
        f"{label} data-output provenance compatibility severities mismatch",
    )
    require(
        set(defs.get("representation_compatibility_outcome", {}).get("enum", []))
        == REPRESENTATION_COMPATIBILITY_OUTCOMES,
        f"{label} data-output provenance compatibility outcomes mismatch",
    )
    shape_delta = defs.get("shape_delta")
    require(
        isinstance(shape_delta, dict),
        f"{label} data-output shape_delta definition missing",
    )
    require(
        shape_delta.get("additionalProperties") is False,
        f"{label} data-output shape_delta must reject unknown fields",
    )
    shape_delta_required = shape_delta.get("required")
    require(
        isinstance(shape_delta_required, list)
        and "node_id" in shape_delta_required
        and "kind" in shape_delta_required
        and "before_fingerprint" in shape_delta_required
        and "after_fingerprint" in shape_delta_required,
        f"{label} data-output shape_delta required fields mismatch",
    )


def validate_node_task_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} NodeTask schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} NodeTask schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == NODE_TASK_SCHEMA_ID,
        f"{label} NodeTask schema $id mismatch",
    )
    require(schema.get("type") == "object", f"{label} NodeTask root must be an object")
    require(
        schema.get("additionalProperties") is False,
        f"{label} NodeTask root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} NodeTask required list is missing")
    for field in ("run_id", "node_plan", "phase", "variant_id", "fold_id", "seed"):
        require(field in required, f"{label} NodeTask schema must require `{field}`")
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} NodeTask $defs missing")
    for definition_name in (
        "node_plan",
        "handle_ref",
        "variant_execution_spec",
        "data_provider_view_spec",
        "prediction_input_spec",
        "artifact_input_spec",
        "fit_influence_task",
    ):
        require(
            definition_name in defs,
            f"{label} NodeTask schema misses `{definition_name}`",
        )
    properties = schema.get("properties")
    require(isinstance(properties, dict), f"{label} NodeTask properties missing")
    require(
        "fit_influence" in properties, f"{label} NodeTask schema misses fit_influence"
    )
    require(
        defs.get("handle_kind", {}).get("enum")
        == ["data", "data_view", "model", "artifact", "prediction", "relation"],
        f"{label} NodeTask handle_kind enum mismatch",
    )
    require(
        defs.get("phase", {}).get("enum")
        == ["COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN"],
        f"{label} NodeTask phase enum mismatch",
    )
    require(
        set(defs.get("controller_capability", {}).get("enum", []))
        == CONTROLLER_CAPABILITIES,
        f"{label} NodeTask capability enum mismatch",
    )
    require(
        set(defs.get("fit_influence_policy", {}).get("enum", []))
        == FIT_INFLUENCE_POLICIES,
        f"{label} NodeTask fit influence policy enum mismatch",
    )
    require(
        set(defs.get("fit_influence_mechanism", {}).get("enum", []))
        == FIT_INFLUENCE_MECHANISMS,
        f"{label} NodeTask fit influence mechanism enum mismatch",
    )


def validate_node_result_schema(schema: Any, label: str) -> None:
    require(isinstance(schema, dict), f"{label} NodeResult schema must be an object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} NodeResult schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == NODE_RESULT_SCHEMA_ID,
        f"{label} NodeResult schema $id mismatch",
    )
    require(
        schema.get("type") == "object", f"{label} NodeResult root must be an object"
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} NodeResult root must reject unknown fields",
    )
    required = schema.get("required")
    require(isinstance(required, list), f"{label} NodeResult required list is missing")
    for field in ("node_id", "lineage"):
        require(field in required, f"{label} NodeResult schema must require `{field}`")
    defs = schema.get("$defs")
    require(isinstance(defs, dict), f"{label} NodeResult $defs missing")
    for definition_name in (
        "handle_ref",
        "prediction_block",
        "observation_prediction_block",
        "aggregated_prediction_block",
        "prediction_unit_id",
        "explanation_block",
        "shape_delta",
        "artifact_ref",
        "lineage_record",
        "fit_influence_diagnostic",
    ):
        require(
            definition_name in defs,
            f"{label} NodeResult schema misses `{definition_name}`",
        )
    properties = schema.get("properties")
    mask = defs.get("regression_target_block", {}).get("properties", {}).get("validity_masks", {})
    require(
        mask.get("type") == ["array", "null"]
        and mask.get("items", {}).get("type") == "array"
        and mask.get("items", {}).get("items", {}).get("type") == "boolean"
        and "validity_masks" not in defs.get("regression_target_block", {}).get("required", []),
        f"{label} NodeResult target validity_masks must be optional sample-major booleans",
    )
    require(isinstance(properties, dict), f"{label} NodeResult properties missing")
    require(
        "fit_influence_diagnostics" in properties,
        f"{label} NodeResult schema misses fit_influence_diagnostics",
    )
    lineage_properties = defs.get("lineage_record", {}).get("properties", {})
    early_stopping_records = lineage_properties.get("early_stopping_records")
    require(
        isinstance(early_stopping_records, dict)
        and early_stopping_records.get("type") == "array"
        and early_stopping_records.get("items", {}).get("$ref")
        == EARLY_STOPPING_RECORD_SCHEMA_ID,
        f"{label} NodeResult early-stopping record schema mismatch",
    )
    require(
        defs.get("prediction_partition", {}).get("enum")
        == ["train", "validation", "test", "final"],
        f"{label} NodeResult prediction_partition enum mismatch",
    )
    require(
        defs.get("shape_delta_kind", {}).get("enum")
        == ["row", "feature", "target", "prediction"],
        f"{label} NodeResult shape_delta_kind enum mismatch",
    )
    require(
        set(defs.get("fit_influence_policy", {}).get("enum", []))
        == FIT_INFLUENCE_POLICIES,
        f"{label} NodeResult fit influence policy enum mismatch",
    )
    require(
        set(defs.get("fit_influence_mechanism", {}).get("enum", []))
        == FIT_INFLUENCE_MECHANISMS,
        f"{label} NodeResult fit influence mechanism enum mismatch",
    )


def validate_process_adapter_description_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} process-adapter description schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} process-adapter description schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID,
        f"{label} process-adapter description schema has unexpected $id",
    )
    require(
        schema.get("type") == "object",
        f"{label} process-adapter description root must be an object",
    )
    require(
        schema.get("additionalProperties") is False,
        f"{label} process-adapter description root must reject unknown fields",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} process-adapter description required list is missing",
    )
    for field in (
        "schema_version",
        "protocol",
        "adapter_id",
        "supported_modes",
        "capabilities",
    ):
        require(
            field in required,
            f"{label} process-adapter description must require `{field}`",
        )
    properties = schema.get("properties")
    require(
        isinstance(properties, dict),
        f"{label} process-adapter description properties are missing",
    )
    require(
        properties.get("schema_version", {}).get("const") == 1,
        f"{label} process-adapter description schema_version const must be 1",
    )
    require(
        properties.get("protocol", {}).get("const") == "dag-ml-process-adapter",
        f"{label} process-adapter protocol const mismatch",
    )
    supported_modes = properties.get("supported_modes")
    require(
        isinstance(supported_modes, dict)
        and supported_modes.get("uniqueItems") is True
        and supported_modes.get("items", {}).get("enum") == ["one_shot", "jsonl"],
        f"{label} process-adapter supported_modes contract mismatch",
    )
    capabilities = properties.get("capabilities")
    require(
        isinstance(capabilities, dict)
        and capabilities.get("uniqueItems") is True
        and capabilities.get("minItems") == 2,
        f"{label} process-adapter capabilities contract mismatch",
    )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict) and "identifier" in defs and "capability" in defs,
        f"{label} process-adapter schema definitions are incomplete",
    )


def validate_process_adapter_frame_schema(schema: Any, label: str) -> None:
    require(
        isinstance(schema, dict),
        f"{label} process-adapter frame schema must be an object",
    )
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        f"{label} process-adapter frame schema must declare Draft 2020-12",
    )
    require(
        schema.get("$id") == PROCESS_ADAPTER_FRAME_SCHEMA_ID,
        f"{label} process-adapter frame schema has unexpected $id",
    )
    require(
        schema.get("type") == "object",
        f"{label} process-adapter frame root must be an object",
    )
    required = schema.get("required")
    require(
        isinstance(required, list),
        f"{label} process-adapter frame required list is missing",
    )
    for field in ("type", "schema_version"):
        require(
            field in required, f"{label} process-adapter frame must require `{field}`"
        )

    one_of = schema.get("oneOf")
    require(
        isinstance(one_of, list) and len(one_of) == 8,
        f"{label} process-adapter frame must declare eight concrete frame variants",
    )
    defs = schema.get("$defs")
    require(
        isinstance(defs, dict), f"{label} process-adapter frame definitions are missing"
    )
    for definition_name in (
        "schema_version",
        "identifier",
        "non_empty_string",
        "worker_index",
        "worker_count",
        "node_task",
        "node_result",
        "init_frame",
        "task_frame",
        "portable_artifact_task",
        "portable_artifact_request_frame",
        "portable_artifact_result",
        "portable_artifact_response_frame",
        "close_frame",
        "ack_frame",
        "result_frame",
        "adapter_error",
        "error_frame",
        "request_frame",
        "response_frame",
    ):
        require(
            definition_name in defs,
            f"{label} process-adapter frame schema misses `{definition_name}`",
        )
    require(
        defs["schema_version"].get("const") == 1,
        f"{label} process-adapter frame schema_version const must be 1",
    )
    require(
        defs["node_task"].get("$ref") == NODE_TASK_SCHEMA_ID,
        f"{label} process-adapter frame NodeTask reference mismatch",
    )
    require(
        defs["node_result"].get("$ref") == NODE_RESULT_SCHEMA_ID,
        f"{label} process-adapter frame NodeResult reference mismatch",
    )
    expected_frame_defs = {
        "init_frame": (
            "init",
            {"type", "schema_version", "controller_id", "worker_index", "worker_count"},
        ),
        "task_frame": ("task", {"type", "schema_version", "task"}),
        "portable_artifact_request_frame": ("portable_artifact", {"type", "schema_version", "task"}),
        "close_frame": ("close", {"type", "schema_version"}),
        "ack_frame": ("ack", {"type", "schema_version", "status"}),
        "result_frame": ("result", {"type", "schema_version", "result"}),
        "portable_artifact_response_frame": ("portable_artifact", {"type", "schema_version", "result"}),
        "error_frame": ("error", {"type", "schema_version", "error"}),
    }
    for definition_name, (frame_type, required_fields) in expected_frame_defs.items():
        definition = defs[definition_name]
        require(
            definition.get("type") == "object",
            f"{label} {definition_name} must be an object",
        )
        require(
            definition.get("additionalProperties") is False,
            f"{label} {definition_name} must reject unknown fields",
        )
        variant_required = definition.get("required")
        require(
            isinstance(variant_required, list)
            and set(variant_required) == required_fields,
            f"{label} {definition_name} required fields mismatch",
        )
        properties = definition.get("properties")
        require(
            isinstance(properties, dict),
            f"{label} {definition_name} properties are missing",
        )
        require(
            properties.get("type", {}).get("const") == frame_type,
            f"{label} {definition_name} type const mismatch",
        )
        require(
            properties.get("schema_version", {}).get("$ref")
            == "#/$defs/schema_version",
            f"{label} {definition_name} schema_version reference mismatch",
        )
    require(
        defs["ack_frame"]["properties"].get("status", {}).get("enum")
        == ["initialized", "closed"],
        f"{label} process-adapter ack status enum mismatch",
    )
