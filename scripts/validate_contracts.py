#!/usr/bin/env python3
"""Validate local and shared contract artifacts with dag-ml-data.

Draft 2020-12 schemas are checked and resolved through an offline registry built
from ``docs/contracts``.  The remaining validators enforce cross-object and
runtime invariants that JSON Schema cannot express, then compare shared artifacts
with a sibling dag-ml-data checkout when one is available.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import (
    SchemaError,
    ValidationError,
)
from referencing import Registry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.contract_validation.abi import (  # noqa: E402
    validate_dag_ml_aggregation_controller_header,
    validate_dag_ml_campaign_header,
    validate_dag_ml_controller_result_header,
    validate_dag_ml_data_output_provenance_header,
    validate_dag_ml_data_shape_header,
    validate_dag_ml_data_tensor_header,
    validate_dag_ml_execution_plan_header,
    validate_dag_ml_graph_header,
    validate_dag_ml_pipeline_dsl_header,
    validate_dag_ml_prediction_cache_tensor_header,
    validate_dag_ml_process_adapter_header,
    validate_dag_ml_selection_header,
    validate_dag_ml_training_header,
    validate_data_provider_header,
)
from scripts.contract_validation.common import (  # noqa: E402
    ContractError,
    build_local_schema_registry as _build_local_schema_registry,
    dagml_tcv1_sha256,
    load_json,
    load_text,
    normalize_schema,
    require,
    require_exact_keys as require_exact_keys,
    require_data_name as require_data_name,
    require_identifier as require_identifier,
    require_non_empty_string as require_non_empty_string,
    require_non_negative_int as require_non_negative_int,
    require_optional_identifier as require_optional_identifier,
    require_optional_non_empty_string as require_optional_non_empty_string,
    require_sha256 as require_sha256,
    require_version_one as require_version_one,
    validate_draft_2020_instance as validate_draft_2020_instance,
    validate_metadata_object as validate_metadata_object,
    validate_ordered_unique_strings as validate_ordered_unique_strings,
    validate_strict_json_value as validate_strict_json_value,
)
from scripts.contract_validation.conformal import (  # noqa: E402
    validate_conformal_calibration_fixture,
    validate_conformal_calibration_schema,
)
from scripts.contract_validation.evidence import (  # noqa: E402
    validate_conformance_pack,
    validate_parity_oracle_manifest,
    validate_research_provenance_profile,
)
from scripts.contract_validation.host_hpo import validate_host_hpo_capture_contract  # noqa: E402
from scripts.contract_validation.identity import (  # noqa: E402
    canonical_fold_set_fingerprint,
    validate_envelope,
    validate_feature_fusion_selector,
    validate_fold_set_fixture,
    validate_operator_variant_label_fixture,
)
from scripts.contract_validation.paths import (  # noqa: E402
    AGGREGATION_CONTROLLER_RESULT_SCHEMA_REL,
    AGGREGATION_CONTROLLER_TASK_SCHEMA_REL,
    BRANCH_VIEW_SCHEMA_REL,
    CAMPAIGN_SPEC_SCHEMA_REL,
    CANONICAL_PROFILE_GOLDEN_REL,
    CHAIN_EFFECT_ANALYSIS_FIXTURE_REL,
    CHAIN_EFFECT_ANALYSIS_SCHEMA_REL,
    CONFORMAL_CALIBRATION_FIXTURE_REL,
    CONFORMAL_CALIBRATION_SCHEMA_REL,
    CONFORMAL_METRICS_GOLDEN_REL,
    CONFORMAL_ROBUSTNESS_CONTRACTS,
    CONFORMAL_ROBUSTNESS_GOLDEN_REL,
    CONFORMAL_ROBUSTNESS_PACK_REL,
    CONFORMANCE_PACK_REL,
    CONTROLLER_MANIFEST_SCHEMA_REL,
    DATA_OUTPUT_PROVENANCE_SCHEMA_REL,
    DATA_PLAN_SCHEMA_REL,
    DATA_VIEW_REQUEST_V3_FIXTURE_REL,
    DSL_TRAINING_RECIPE_FIXTURE_REL,
    DSL_TRAINING_RECIPE_REFUSALS_REL,
    DATA_VIEW_REQUEST_V3_SCHEMA_REL,
    EXECUTION_BUNDLE_SCHEMA_ID,
    EXECUTION_BUNDLE_SCHEMA_REL,
    EXECUTION_PLAN_SCHEMA_REL,
    FEATURE_FUSION_SCHEMA_REL,
    FITTED_ADAPTER_SCHEMA_REL,
    GENERATED_VIEW_MANIFEST_FIXTURE_REL,
    GENERATED_VIEW_MANIFEST_SCHEMA_REL,
    SPLIT_CONTROLLER_FIXTURE_REL,
    SPLIT_CONTROLLER_RESULT_SCHEMA_ID,
    SPLIT_CONTROLLER_TASK_SCHEMA_ID,
    GRAPH_SPEC_SCHEMA_REL,
    HOST_HPO_CAPTURE_FIXTURE_REL,
    LOCAL_BRANCH_VIEW_SCHEMA_ID,
    LOCAL_CAMPAIGN_SPEC_FIXTURE_REL,
    LOCAL_CONTROLLER_MANIFEST_FIXTURE_REL,
    LOCAL_CONTROLLER_MANIFEST_LIST_FIXTURE_REL,
    LOCAL_C_HEADER_REL,
    LOCAL_DATA_OUTPUT_PROVENANCE_FIXTURE_REL,
    LOCAL_DATA_PLAN_FIXTURE_REL,
    LOCAL_EXECUTION_PLAN_FIXTURE_REL,
    LOCAL_FEATURE_FUSION_FIXTURE_REL,
    LOCAL_FEATURE_FUSION_SCHEMA_ID,
    LOCAL_FITTED_ADAPTER_SCHEMA_ID,
    LOCAL_FIXTURE_REL,
    LOCAL_GRAPH_SPEC_FIXTURE_REL,
    LOCAL_MODEL_INPUT_SPEC_FIXTURE_REL,
    LOCAL_MULTISOURCE_FIXTURE_REL,
    LOCAL_NODE_RESULT_FIXTURE_REL,
    LOCAL_NODE_TASK_FIXTURE_REL,
    LOCAL_OOF_SUCCESS_FIXTURE_REL,
    LOCAL_OOF_TRAIN_REFUSAL_FIXTURE_REL,
    LOCAL_PIPELINE_DSL_FIXTURE_REL,
    LOCAL_PREDICT_COHORT_ENVELOPE_V2_SCHEMA_ID,
    LOCAL_PROCESS_ADAPTER_DESCRIPTION_FIXTURE_REL,
    LOCAL_PROCESS_ADAPTER_FRAME_FIXTURE_RELS,
    LOCAL_SCHEMA_ID,
    LOCAL_SELECTION_DECISION_FIXTURE_REL,
    LOCAL_SELECTION_POLICY_FIXTURE_REL,
    MODEL_INPUT_SPEC_SCHEMA_REL,
    NODE_RESULT_SCHEMA_REL,
    NODE_TASK_SCHEMA_REL,
    OPENLINEAGE_FACETS_SCHEMA_REL,
    OPERATOR_VARIANT_LABEL_FIXTURE_REL,
    OUTPUT_BINDING_FIXTURE_REL,
    OUTPUT_BINDING_SCHEMA_REL,
    PARAMETER_PATCH_FIXTURE_REL,
    PARAMETER_PATCH_SCHEMA_REL,
    PARITY_ORACLE_REL,
    PIPELINE_DSL_SCHEMA_REL,
    PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_REL,
    PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_ID,
    PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_REL,
    PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_REL,
    PREDICT_COHORT_ENVELOPE_V2_SCHEMA_REL,
    PROCESS_ADAPTER_DESCRIPTION_SCHEMA_REL,
    PROCESS_ADAPTER_FRAME_SCHEMA_REL,
    REPLAY_OUTCOME_FIXTURE_RELS,
    REPLAY_OUTCOME_SCHEMA_REL,
    REPRESENTATION_REGISTRY_REL,
    RESEARCH_PROVENANCE_PROFILE_REL,
    SCHEMA_REL,
    BINARY_SCORE_FIXTURE_REL,
    SCORE_PROFILE_FIXTURE_REL,
    SCORE_SET_FIXTURE_REL,
    SCORE_SET_SCHEMA_REL,
    SCORE_SET_V2_SCHEMA_REL,
    SELECTION_DECISION_SCHEMA_REL,
    SELECTION_POLICY_SCHEMA_REL,
    SHARED_FOLD_SET_FINGERPRINT,
    SHARED_FOLD_SET_FIXTURE_REL,
    SHARED_TARGET_MISSING_FOLD_SET_FINGERPRINT,
    SHARED_TARGET_MISSING_FOLD_SET_FIXTURE_REL,
    SIBLING_C_HEADER_REL,
    SIBLING_FEATURE_FUSION_FIXTURE_REL,
    SIBLING_FEATURE_FUSION_SCHEMA_ID,
    SIBLING_FIXTURE_REL,
    SIBLING_MODEL_INPUT_SPEC_FIXTURE_REL,
    SIBLING_PREDICT_COHORT_ENVELOPE_V2_SCHEMA_ID,
    SIBLING_SCHEMA_ID,
    TRAINING_INFLUENCE_SCHEMA_REL,
    TRAINING_OUTCOME_NO_REFIT_FIXTURE_REL,
    TRAINING_OUTCOME_REFIT_FIXTURE_REL,
    TRAINING_OUTCOME_SCHEMA_REL,
    W10_TRAINING_NEGATIVE_FIXTURE_REL,
    W10_TRAINING_PACK_REL,
    W10_TRAINING_POSITIVE_FIXTURE_RELS,
)
from scripts.contract_validation.plan import (  # noqa: E402
    execution_plan_graph_nodes as execution_plan_graph_nodes,
    execution_plan_transitive_node_ids as execution_plan_transitive_node_ids,
    validate_campaign_spec,
    validate_controller_manifest,
    validate_controller_manifest_list,
    validate_data_plan,
    validate_execution_plan,
    validate_graph_spec,
    validate_model_input_spec,
    validate_output_binding_against_plan as validate_output_binding_against_plan,
    validate_pipeline_dsl_fixture,
    validate_selection_decision,
    validate_selection_policy,
)
from scripts.contract_validation.robustness import (  # noqa: E402
    validate_conformal_robustness_pack as _validate_conformal_robustness_pack,
    validate_conformal_robustness_snapshot,
    validate_w06_decision_block as validate_w06_decision_block,
    validate_w06_domain_assessment as validate_w06_domain_assessment,
)
from scripts.contract_validation.runtime import (  # noqa: E402
    validate_data_output_provenance,
    validate_node_task_result_pair,
    validate_process_adapter_description,
    validate_process_adapter_frame_fixtures,
)
from scripts.contract_validation.schema import (  # noqa: E402
    validate_aggregation_controller_result_schema,
    validate_aggregation_controller_task_schema,
    validate_branch_view_schema_artifact,
    validate_campaign_spec_schema,
    validate_controller_manifest_schema,
    validate_data_output_provenance_schema,
    validate_data_plan_schema,
    validate_estimator_support_schema,
    validate_execution_plan_schema,
    validate_feature_fusion_schema_artifact,
    validate_fitted_adapter_ref_schema_artifact,
    validate_graph_spec_schema,
    validate_model_input_spec_schema,
    validate_node_result_schema,
    validate_node_task_schema,
    validate_openlineage_facets_schema,
    validate_output_binding_schema,
    validate_parameter_patch_schema,
    validate_pipeline_dsl_schema,
    validate_predict_cohort_envelope_v2_schema,
    validate_prediction_cache_columnar_tensor_metadata_schema,
    validate_prediction_cache_tensor_metadata_schema,
    validate_process_adapter_description_schema,
    validate_process_adapter_frame_schema,
    validate_replay_outcome_schema,
    validate_schema_artifact,
    validate_selection_decision_schema,
    validate_selection_policy_schema,
    validate_training_influence_schema,
    validate_training_outcome_schema,
)
from scripts.contract_validation.scores import (  # noqa: E402
    validate_chain_effect_analysis_fixture,
    validate_chain_effect_analysis_schema,
    validate_score_set_fixture,
    validate_score_set_schema,
)
from scripts.contract_validation.training import (  # noqa: E402
    contains_runtime_handle as contains_runtime_handle,
    derive_replayable_phases as derive_replayable_phases,
    validate_estimator_contract_fixtures,
    validate_dsl_training_recipe_contract,
    validate_estimator_draft_2020_contracts,
    validate_portable_lineage_record as validate_portable_lineage_record,
    validate_portable_prediction_caches as validate_portable_prediction_caches,
    validate_training_outcome as validate_training_outcome,
)
from scripts.contract_validation.training_bindings import (  # noqa: E402
    expected_output_columns as expected_output_columns,
    validate_output_binding as validate_output_binding,
    validate_prediction_matrix as validate_prediction_matrix,
    validate_w10_data_identity as validate_w10_data_identity,
    w10_fingerprint_without as w10_fingerprint_without,
    w10_predictor_closure as w10_predictor_closure,
)
from scripts.contract_validation.w10 import (  # noqa: E402
    validate_w10_portable_package as validate_w10_portable_package,
    validate_w10_training_pack as _validate_w10_training_pack,
    validate_w10_training_request as validate_w10_training_request,
    validate_w10_training_snapshot,
)
from scripts.contract_validation.wire_encoding import (  # noqa: E402
    _norm_aggregation_policy as _norm_aggregation_policy,
    _norm_execution_bundle as _norm_execution_bundle,
    _normalize_campaign_spec as _normalize_campaign_spec,
    _normalize_graph_spec as _normalize_graph_spec,
    _serde_encode as _serde_encode,
    _serde_sha256 as _serde_sha256,
    legacy_serde_json_sha256 as legacy_serde_json_sha256,
    replay_outcome_fingerprint as replay_outcome_fingerprint,
    training_outcome_fingerprint as training_outcome_fingerprint,
)


# The CLI and importing replay/oracle callers share the same repository root.
def build_local_schema_registry() -> tuple[Registry, dict[str, dict[str, Any]]]:
    return _build_local_schema_registry(ROOT)


def validate_conformal_robustness_pack(pack: Any) -> None:
    _validate_conformal_robustness_pack(pack, root=ROOT)


def validate_w10_training_pack(pack: Any, negatives: dict[str, Any]) -> None:
    _validate_w10_training_pack(pack, negatives, root=ROOT)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-sibling",
        action="store_true",
        help="Fail when the sibling dag-ml-data checkout is not available.",
    )
    parser.add_argument(
        "--sibling-root",
        type=Path,
        default=None,
        help="Explicit dag-ml-data checkout path; overrides env/default candidates.",
    )
    return parser.parse_args(argv)


def candidate_sibling_roots(explicit_root: Path | None = None) -> list[Path]:
    if explicit_root is not None:
        return [explicit_root.expanduser()]
    candidates = []
    env_path = os.environ.get("DAG_ML_DATA_REPO")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(ROOT.parent / "dag-ml-data")
    candidates.append(ROOT / "external" / "dag-ml-data")
    return candidates


def sibling_root(explicit_root: Path | None = None) -> Path | None:
    env_path = os.environ.get("DAG_ML_DATA_REPO")
    for candidate in candidate_sibling_roots(explicit_root):
        if candidate.exists():
            return candidate.resolve()
    if explicit_root is not None:
        raise ContractError(
            f"--sibling-root points to a missing checkout: {explicit_root}"
        )
    if env_path:
        raise ContractError(
            f"DAG_ML_DATA_REPO points to a missing checkout: {env_path}"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        local_schema = load_json(ROOT / SCHEMA_REL)
        local_predict_cohort_envelope_v2_schema = load_json(
            ROOT / PREDICT_COHORT_ENVELOPE_V2_SCHEMA_REL
        )
        local_feature_fusion_schema = load_json(ROOT / FEATURE_FUSION_SCHEMA_REL)
        local_data_view_request_v3_schema = load_json(ROOT / DATA_VIEW_REQUEST_V3_SCHEMA_REL)
        local_data_view_request_v3_fixture = load_json(ROOT / DATA_VIEW_REQUEST_V3_FIXTURE_REL)
        local_generated_view_manifest_schema = load_json(ROOT / GENERATED_VIEW_MANIFEST_SCHEMA_REL)
        local_generated_view_manifest_fixture = load_json(ROOT / GENERATED_VIEW_MANIFEST_FIXTURE_REL)
        local_branch_view_schema = load_json(ROOT / BRANCH_VIEW_SCHEMA_REL)
        local_fitted_adapter_schema = load_json(ROOT / FITTED_ADAPTER_SCHEMA_REL)
        local_graph_spec_schema = load_json(ROOT / GRAPH_SPEC_SCHEMA_REL)
        local_pipeline_dsl_schema = load_json(ROOT / PIPELINE_DSL_SCHEMA_REL)
        local_campaign_spec_schema = load_json(ROOT / CAMPAIGN_SPEC_SCHEMA_REL)
        local_execution_plan_schema = load_json(ROOT / EXECUTION_PLAN_SCHEMA_REL)
        local_model_input_spec_schema = load_json(ROOT / MODEL_INPUT_SPEC_SCHEMA_REL)
        local_data_plan_schema = load_json(ROOT / DATA_PLAN_SCHEMA_REL)
        local_controller_manifest_schema = load_json(
            ROOT / CONTROLLER_MANIFEST_SCHEMA_REL
        )
        local_representation_registry = load_json(ROOT / REPRESENTATION_REGISTRY_REL)
        local_selection_policy_schema = load_json(ROOT / SELECTION_POLICY_SCHEMA_REL)
        local_selection_decision_schema = load_json(
            ROOT / SELECTION_DECISION_SCHEMA_REL
        )
        local_pack = load_json(ROOT / CONFORMANCE_PACK_REL)
        local_parity_oracle = load_json(ROOT / PARITY_ORACLE_REL)
        local_openlineage_facets_schema = load_json(
            ROOT / OPENLINEAGE_FACETS_SCHEMA_REL
        )
        local_prediction_cache_tensor_metadata_schema = load_json(
            ROOT / PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_REL
        )
        local_prediction_cache_columnar_tensor_metadata_schema = load_json(
            ROOT / PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_REL
        )
        local_aggregation_controller_task_schema = load_json(
            ROOT / AGGREGATION_CONTROLLER_TASK_SCHEMA_REL
        )
        local_aggregation_controller_result_schema = load_json(
            ROOT / AGGREGATION_CONTROLLER_RESULT_SCHEMA_REL
        )
        local_data_output_provenance_schema = load_json(
            ROOT / DATA_OUTPUT_PROVENANCE_SCHEMA_REL
        )
        local_node_task_schema = load_json(ROOT / NODE_TASK_SCHEMA_REL)
        local_node_result_schema = load_json(ROOT / NODE_RESULT_SCHEMA_REL)
        local_score_set_schema = load_json(ROOT / SCORE_SET_SCHEMA_REL)
        local_score_set_fixture = load_json(ROOT / SCORE_SET_FIXTURE_REL)
        local_chain_effect_analysis_schema = load_json(
            ROOT / CHAIN_EFFECT_ANALYSIS_SCHEMA_REL
        )
        local_chain_effect_analysis_fixture = load_json(
            ROOT / CHAIN_EFFECT_ANALYSIS_FIXTURE_REL
        )
        local_conformal_calibration_schema = load_json(
            ROOT / CONFORMAL_CALIBRATION_SCHEMA_REL
        )
        local_conformal_calibration_fixture = load_json(
            ROOT / CONFORMAL_CALIBRATION_FIXTURE_REL
        )
        local_conformal_robustness_fixtures = {
            fixture_rel.as_posix(): load_json(ROOT / fixture_rel)
            for _schema_rel, fixture_rel, _schema_id in CONFORMAL_ROBUSTNESS_CONTRACTS
        }
        local_conformal_robustness_golden = load_json(
            ROOT / CONFORMAL_ROBUSTNESS_GOLDEN_REL
        )
        local_conformal_metrics_golden = load_json(ROOT / CONFORMAL_METRICS_GOLDEN_REL)
        local_canonical_profile_golden = load_json(ROOT / CANONICAL_PROFILE_GOLDEN_REL)
        local_conformal_robustness_pack = load_json(
            ROOT / CONFORMAL_ROBUSTNESS_PACK_REL
        )
        local_w10_training_fixtures = {
            fixture_rel.name: load_json(ROOT / fixture_rel)
            for fixture_rel in W10_TRAINING_POSITIVE_FIXTURE_RELS
        }
        local_w10_training_negatives = load_json(
            ROOT / W10_TRAINING_NEGATIVE_FIXTURE_REL
        )
        local_w10_training_pack = load_json(ROOT / W10_TRAINING_PACK_REL)
        local_parameter_patch_schema = load_json(ROOT / PARAMETER_PATCH_SCHEMA_REL)
        local_output_binding_schema = load_json(ROOT / OUTPUT_BINDING_SCHEMA_REL)
        local_training_influence_schema = load_json(
            ROOT / TRAINING_INFLUENCE_SCHEMA_REL
        )
        local_execution_bundle_schema = load_json(ROOT / EXECUTION_BUNDLE_SCHEMA_REL)
        local_prediction_cache_payload_set_schema = load_json(
            ROOT / PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_REL
        )
        local_training_outcome_schema = load_json(ROOT / TRAINING_OUTCOME_SCHEMA_REL)
        local_replay_outcome_schema = load_json(ROOT / REPLAY_OUTCOME_SCHEMA_REL)
        local_parameter_patch_fixture = load_json(ROOT / PARAMETER_PATCH_FIXTURE_REL)
        local_output_binding_fixture = load_json(ROOT / OUTPUT_BINDING_FIXTURE_REL)
        local_training_outcome_refit_fixture = load_json(
            ROOT / TRAINING_OUTCOME_REFIT_FIXTURE_REL
        )
        local_training_outcome_no_refit_fixture = load_json(
            ROOT / TRAINING_OUTCOME_NO_REFIT_FIXTURE_REL
        )
        local_replay_outcome_fixtures = [
            (fixture_rel, load_json(ROOT / fixture_rel))
            for fixture_rel in REPLAY_OUTCOME_FIXTURE_RELS
        ]
        local_operator_variant_label_fixture = load_json(
            ROOT / OPERATOR_VARIANT_LABEL_FIXTURE_REL
        )
        local_process_adapter_description_schema = load_json(
            ROOT / PROCESS_ADAPTER_DESCRIPTION_SCHEMA_REL
        )
        local_process_adapter_frame_schema = load_json(
            ROOT / PROCESS_ADAPTER_FRAME_SCHEMA_REL
        )
        local_research_provenance_profile = load_json(
            ROOT / RESEARCH_PROVENANCE_PROFILE_REL
        )
        local_fixture = load_json(ROOT / LOCAL_FIXTURE_REL)
        local_multisource_fixture = load_json(ROOT / LOCAL_MULTISOURCE_FIXTURE_REL)
        local_feature_fusion_fixture = load_json(
            ROOT / LOCAL_FEATURE_FUSION_FIXTURE_REL
        )
        local_fold_set_fixture = load_json(ROOT / SHARED_FOLD_SET_FIXTURE_REL)
        local_target_missing_fold_set_fixture = load_json(
            ROOT / SHARED_TARGET_MISSING_FOLD_SET_FIXTURE_REL
        )
        local_graph_spec_fixture = load_json(ROOT / LOCAL_GRAPH_SPEC_FIXTURE_REL)
        local_pipeline_dsl_fixture = load_json(ROOT / LOCAL_PIPELINE_DSL_FIXTURE_REL)
        local_campaign_spec_fixture = load_json(ROOT / LOCAL_CAMPAIGN_SPEC_FIXTURE_REL)
        local_execution_plan_fixture = load_json(
            ROOT / LOCAL_EXECUTION_PLAN_FIXTURE_REL
        )
        local_model_input_spec_fixture = load_json(
            ROOT / LOCAL_MODEL_INPUT_SPEC_FIXTURE_REL
        )
        local_data_plan_fixture = load_json(ROOT / LOCAL_DATA_PLAN_FIXTURE_REL)
        local_controller_manifest_fixture = load_json(
            ROOT / LOCAL_CONTROLLER_MANIFEST_FIXTURE_REL
        )
        local_controller_manifest_list_fixture = load_json(
            ROOT / LOCAL_CONTROLLER_MANIFEST_LIST_FIXTURE_REL
        )
        local_selection_policy_fixture = load_json(
            ROOT / LOCAL_SELECTION_POLICY_FIXTURE_REL
        )
        local_selection_decision_fixture = load_json(
            ROOT / LOCAL_SELECTION_DECISION_FIXTURE_REL
        )
        local_data_output_provenance_fixture = load_json(
            ROOT / LOCAL_DATA_OUTPUT_PROVENANCE_FIXTURE_REL
        )
        local_oof_success_fixture = load_json(ROOT / LOCAL_OOF_SUCCESS_FIXTURE_REL)
        local_oof_train_refusal_fixture = load_json(
            ROOT / LOCAL_OOF_TRAIN_REFUSAL_FIXTURE_REL
        )
        local_node_task_fixture = load_json(ROOT / LOCAL_NODE_TASK_FIXTURE_REL)
        local_node_result_fixture = load_json(ROOT / LOCAL_NODE_RESULT_FIXTURE_REL)
        local_process_adapter_description_fixture = load_json(
            ROOT / LOCAL_PROCESS_ADAPTER_DESCRIPTION_FIXTURE_REL
        )
        local_process_adapter_frame_fixtures = [
            (fixture_rel, load_json(ROOT / fixture_rel))
            for fixture_rel in LOCAL_PROCESS_ADAPTER_FRAME_FIXTURE_RELS
        ]
        local_header = load_text(ROOT / LOCAL_C_HEADER_REL)
        local_schema_registry, local_schemas_by_id = build_local_schema_registry()
        validate_host_hpo_capture_contract(
            local_schema_registry,
            local_schemas_by_id,
            load_json(ROOT / HOST_HPO_CAPTURE_FIXTURE_REL),
        )
        validate_dsl_training_recipe_contract(
            local_schema_registry,
            local_schemas_by_id,
            load_json(ROOT / DSL_TRAINING_RECIPE_FIXTURE_REL),
            load_json(ROOT / DSL_TRAINING_RECIPE_REFUSALS_REL),
        )
        validate_estimator_draft_2020_contracts(
            local_schema_registry,
            local_schemas_by_id,
            local_parameter_patch_fixture,
            local_output_binding_fixture,
            local_training_outcome_refit_fixture,
            local_training_outcome_no_refit_fixture,
            local_replay_outcome_fixtures,
            local_conformal_calibration_fixture,
            "dag-ml estimator Draft 2020-12",
        )
        validate_conformal_robustness_snapshot(
            local_schema_registry,
            local_schemas_by_id,
            local_conformal_robustness_fixtures,
            local_conformal_robustness_golden,
            local_conformal_metrics_golden,
            local_canonical_profile_golden,
            local_conformal_robustness_pack,
            root=ROOT,
        )
        validate_w10_training_snapshot(
            local_schema_registry,
            local_schemas_by_id,
            local_w10_training_fixtures,
            local_w10_training_negatives,
        )
        validate_w10_training_pack(
            local_w10_training_pack,
            local_w10_training_negatives,
        )
        validate_schema_artifact(local_schema, LOCAL_SCHEMA_ID, "dag-ml")
        validate_predict_cohort_envelope_v2_schema(
            local_predict_cohort_envelope_v2_schema,
            LOCAL_PREDICT_COHORT_ENVELOPE_V2_SCHEMA_ID,
            "dag-ml",
        )
        validate_feature_fusion_schema_artifact(
            local_feature_fusion_schema,
            LOCAL_FEATURE_FUSION_SCHEMA_ID,
            "dag-ml",
        )
        validate_branch_view_schema_artifact(
            local_branch_view_schema,
            LOCAL_BRANCH_VIEW_SCHEMA_ID,
            "dag-ml",
        )
        validate_fitted_adapter_ref_schema_artifact(
            local_fitted_adapter_schema,
            LOCAL_FITTED_ADAPTER_SCHEMA_ID,
            "dag-ml",
        )
        validate_graph_spec_schema(local_graph_spec_schema, "dag-ml")
        validate_pipeline_dsl_schema(local_pipeline_dsl_schema, "dag-ml")
        validate_campaign_spec_schema(local_campaign_spec_schema, "dag-ml")
        validate_execution_plan_schema(local_execution_plan_schema, "dag-ml")
        validate_model_input_spec_schema(local_model_input_spec_schema, "dag-ml")
        validate_data_plan_schema(local_data_plan_schema, "dag-ml")
        validate_controller_manifest_schema(local_controller_manifest_schema, "dag-ml")
        validate_selection_policy_schema(local_selection_policy_schema, "dag-ml")
        validate_selection_decision_schema(local_selection_decision_schema, "dag-ml")
        validate_openlineage_facets_schema(local_openlineage_facets_schema, "dag-ml")
        validate_prediction_cache_tensor_metadata_schema(
            local_prediction_cache_tensor_metadata_schema,
            "dag-ml",
        )
        validate_prediction_cache_columnar_tensor_metadata_schema(
            local_prediction_cache_columnar_tensor_metadata_schema,
            "dag-ml",
        )
        validate_aggregation_controller_task_schema(
            local_aggregation_controller_task_schema,
            "dag-ml",
        )
        validate_aggregation_controller_result_schema(
            local_aggregation_controller_result_schema,
            "dag-ml",
        )
        validate_data_output_provenance_schema(
            local_data_output_provenance_schema,
            "dag-ml",
        )
        validate_node_task_schema(local_node_task_schema, "dag-ml")
        validate_node_result_schema(local_node_result_schema, "dag-ml")
        validate_score_set_schema(local_score_set_schema, "dag-ml")
        validate_score_set_fixture(local_score_set_fixture, "dag-ml")
        profile_fixture = load_json(ROOT / SCORE_PROFILE_FIXTURE_REL)
        validate_score_set_fixture(profile_fixture, "dag-ml population RMSE ratios")
        binary_fixture = load_json(ROOT / BINARY_SCORE_FIXTURE_REL)
        validate_score_set_fixture(binary_fixture, "dag-ml binary target classification")
        validate_score_set_schema(
            load_json(ROOT / SCORE_SET_V2_SCHEMA_REL), "dag-ml V2",
            "https://github.com/GBeurier/dag-ml/schemas/score_set.v2.schema.json",
        )
        try:
            Draft202012Validator(local_score_set_schema).validate(profile_fixture)
            Draft202012Validator(local_score_set_schema).validate(binary_fixture)
        except ValidationError as exc:
            raise ContractError(f"dag-ml score profile fixture: {exc}") from exc

        try:
            Draft202012Validator.check_schema(local_data_view_request_v3_schema)
            Draft202012Validator(local_data_view_request_v3_schema).validate(
                local_data_view_request_v3_fixture
            )
        except (SchemaError, ValidationError) as exc:
            raise ContractError(f"dag-ml C ABI v3 data-view request contract: {exc}") from exc
        try:
            Draft202012Validator.check_schema(local_generated_view_manifest_schema)
            Draft202012Validator(local_generated_view_manifest_schema).validate(
                local_generated_view_manifest_fixture
            )
        except (SchemaError, ValidationError) as exc:
            raise ContractError(f"dag-ml generated-view manifest contract: {exc}") from exc
        manifest_views = local_generated_view_manifest_fixture["views"]
        manifest_keys = [view["view_key"] for view in manifest_views]
        if manifest_keys != sorted(set(manifest_keys)):
            raise ContractError("dag-ml generated-view manifest keys must be unique and sorted")
        if dagml_tcv1_sha256(["generated-view-manifest-v1", manifest_views]) != local_generated_view_manifest_fixture["fingerprint"]:
            raise ContractError("dag-ml generated-view manifest fingerprint does not match its views")
        # Split controller task/result: the fixture is the Rust contract
        # (split.rs split_contract_fixture_matches_the_rust_types).
        split_fixture = load_json(ROOT / SPLIT_CONTROLLER_FIXTURE_REL)
        for name, schema_id in (
            ("task", SPLIT_CONTROLLER_TASK_SCHEMA_ID),
            ("result", SPLIT_CONTROLLER_RESULT_SCHEMA_ID),
        ):
            validate_draft_2020_instance(
                split_fixture[name],
                local_schemas_by_id[schema_id],
                local_schema_registry,
                f"dag-ml split controller {name} fixture",
            )
        split_task = split_fixture["task"]
        if dagml_tcv1_sha256(
            {key: value for key, value in split_task.items() if key != "task_fingerprint"}
        ) != split_task["task_fingerprint"]:
            raise ContractError("dag-ml split controller task fingerprint does not match its task")
        indices = [
            index
            for fold in split_fixture["result"]["folds"]
            for index in fold["train"] + fold["validation"]
        ]
        if max(indices) >= len(split_task["sample_ids"]) or len(
            split_task.get("group_codes", split_task["sample_ids"])
        ) != len(split_task["sample_ids"]):
            raise ContractError("dag-ml split controller fixture indices or group codes are not row-aligned")
        validate_chain_effect_analysis_schema(
            local_chain_effect_analysis_schema, "dag-ml"
        )
        validate_chain_effect_analysis_fixture(
            local_chain_effect_analysis_fixture, "dag-ml"
        )
        validate_conformal_calibration_schema(
            local_conformal_calibration_schema,
            "dag-ml",
        )
        validate_conformal_calibration_fixture(
            local_conformal_calibration_fixture,
            "dag-ml",
        )
        validate_parameter_patch_schema(local_parameter_patch_schema, "dag-ml")
        validate_output_binding_schema(local_output_binding_schema, "dag-ml")
        validate_training_influence_schema(local_training_influence_schema, "dag-ml")
        validate_estimator_support_schema(
            local_execution_bundle_schema,
            EXECUTION_BUNDLE_SCHEMA_ID,
            {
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
                "data_requirements",
                "unsafe_flags",
                "metadata",
            },
            "dag-ml",
        )
        validate_estimator_support_schema(
            local_prediction_cache_payload_set_schema,
            PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_ID,
            {"bundle_id", "schema_version", "caches"},
            "dag-ml",
        )
        validate_training_outcome_schema(local_training_outcome_schema, "dag-ml")
        validate_replay_outcome_schema(local_replay_outcome_schema, "dag-ml")
        validate_estimator_contract_fixtures(
            local_parameter_patch_fixture,
            local_output_binding_fixture,
            local_training_outcome_refit_fixture,
            local_training_outcome_no_refit_fixture,
            local_replay_outcome_fixtures,
            local_conformal_calibration_fixture,
            "dag-ml estimator contracts",
        )
        validate_operator_variant_label_fixture(
            local_operator_variant_label_fixture, "dag-ml"
        )
        validate_process_adapter_description_schema(
            local_process_adapter_description_schema,
            "dag-ml",
        )
        validate_process_adapter_frame_schema(
            local_process_adapter_frame_schema, "dag-ml"
        )
        validate_envelope(local_fixture, "dag-ml")
        validate_envelope(local_multisource_fixture, "dag-ml multisource")
        validate_feature_fusion_selector(local_feature_fusion_fixture, "dag-ml")
        validate_fold_set_fixture(local_fold_set_fixture, "dag-ml shared")
        require(
            canonical_fold_set_fingerprint(local_fold_set_fixture)
            == SHARED_FOLD_SET_FINGERPRINT,
            "dag-ml shared fold set fingerprint drifted",
        )
        validate_fold_set_fixture(
            local_target_missing_fold_set_fixture, "dag-ml shared target-missing"
        )
        require(
            canonical_fold_set_fingerprint(local_target_missing_fold_set_fixture)
            == SHARED_TARGET_MISSING_FOLD_SET_FINGERPRINT,
            "dag-ml shared target-missing fold set fingerprint drifted",
        )
        validate_graph_spec(local_graph_spec_fixture, "dag-ml")
        validate_pipeline_dsl_fixture(local_pipeline_dsl_fixture, "dag-ml")
        validate_campaign_spec(local_campaign_spec_fixture, "dag-ml")
        validate_execution_plan(local_execution_plan_fixture, "dag-ml")
        validate_model_input_spec(local_model_input_spec_fixture, "dag-ml")
        validate_data_plan(local_data_plan_fixture, "dag-ml")
        validate_controller_manifest(local_controller_manifest_fixture, "dag-ml")
        validate_controller_manifest_list(
            local_controller_manifest_list_fixture,
            "dag-ml controller manifest list",
        )
        validate_selection_policy(local_selection_policy_fixture, "dag-ml")
        validate_selection_decision(local_selection_decision_fixture, "dag-ml")
        validate_data_output_provenance(local_data_output_provenance_fixture, "dag-ml")
        validate_node_task_result_pair(
            local_node_task_fixture,
            local_node_result_fixture,
            "dag-ml node task/result",
        )
        validate_process_adapter_description(
            local_process_adapter_description_fixture,
            "dag-ml",
        )
        validate_process_adapter_frame_fixtures(
            local_process_adapter_frame_fixtures,
            local_node_task_fixture,
            local_node_result_fixture,
            "dag-ml",
        )
        validate_data_provider_header(local_header, "dag-ml")
        validate_dag_ml_prediction_cache_tensor_header(local_header, "dag-ml")
        validate_dag_ml_controller_result_header(local_header, "dag-ml")
        validate_dag_ml_process_adapter_header(local_header, "dag-ml")
        validate_dag_ml_aggregation_controller_header(local_header, "dag-ml")
        validate_dag_ml_graph_header(local_header, "dag-ml")
        validate_dag_ml_pipeline_dsl_header(local_header, "dag-ml")
        validate_dag_ml_campaign_header(local_header, "dag-ml")
        validate_dag_ml_execution_plan_header(local_header, "dag-ml")
        validate_dag_ml_training_header(local_header, "dag-ml")
        validate_dag_ml_data_shape_header(local_header, "dag-ml")
        validate_dag_ml_data_output_provenance_header(local_header, "dag-ml")
        validate_dag_ml_selection_header(local_header, "dag-ml")
        validate_parity_oracle_manifest(
            local_parity_oracle,
            {"dag-ml": ROOT},
            "dag-ml",
        )
        validate_conformance_pack(
            local_pack,
            local_schema,
            local_feature_fusion_schema,
            local_branch_view_schema,
            local_fitted_adapter_schema,
            local_data_output_provenance_schema,
            local_parity_oracle,
            local_representation_registry,
            local_fixture,
            local_multisource_fixture,
            local_feature_fusion_fixture,
            local_model_input_spec_fixture,
            local_data_output_provenance_fixture,
            local_oof_success_fixture,
            local_oof_train_refusal_fixture,
            local_header,
            "dag-ml",
        )
        validate_research_provenance_profile(
            local_research_provenance_profile,
            local_openlineage_facets_schema,
            "dag-ml",
        )

        sibling = sibling_root(args.sibling_root)
        if sibling is None:
            if args.require_sibling:
                raise ContractError(
                    "sibling dag-ml-data checkout is required but was not found"
                )
            print("validated dag-ml contract; sibling dag-ml-data checkout not present")
            return 0

        sibling_schema = load_json(sibling / SCHEMA_REL)
        sibling_predict_cohort_envelope_v2_schema = load_json(
            sibling / PREDICT_COHORT_ENVELOPE_V2_SCHEMA_REL
        )
        sibling_feature_fusion_schema = load_json(sibling / FEATURE_FUSION_SCHEMA_REL)
        sibling_pack = load_json(sibling / CONFORMANCE_PACK_REL)
        sibling_parity_oracle = load_json(sibling / PARITY_ORACLE_REL)
        sibling_representation_registry = load_json(
            sibling / REPRESENTATION_REGISTRY_REL
        )
        sibling_fixture = load_json(sibling / SIBLING_FIXTURE_REL)
        sibling_feature_fusion_fixture = load_json(
            sibling / SIBLING_FEATURE_FUSION_FIXTURE_REL
        )
        sibling_model_input_spec_fixture = load_json(
            sibling / SIBLING_MODEL_INPUT_SPEC_FIXTURE_REL
        )
        sibling_fold_set_fixture = load_json(sibling / SHARED_FOLD_SET_FIXTURE_REL)
        sibling_target_missing_fold_set_fixture = load_json(
            sibling / SHARED_TARGET_MISSING_FOLD_SET_FIXTURE_REL
        )
        sibling_header = load_text(sibling / SIBLING_C_HEADER_REL)
        validate_schema_artifact(sibling_schema, SIBLING_SCHEMA_ID, "dag-ml-data")
        validate_predict_cohort_envelope_v2_schema(
            sibling_predict_cohort_envelope_v2_schema,
            SIBLING_PREDICT_COHORT_ENVELOPE_V2_SCHEMA_ID,
            "dag-ml-data",
        )
        validate_feature_fusion_schema_artifact(
            sibling_feature_fusion_schema,
            SIBLING_FEATURE_FUSION_SCHEMA_ID,
            "dag-ml-data",
        )
        validate_envelope(sibling_fixture, "dag-ml-data")
        validate_feature_fusion_selector(sibling_feature_fusion_fixture, "dag-ml-data")
        validate_model_input_spec(sibling_model_input_spec_fixture, "dag-ml-data")
        validate_fold_set_fixture(sibling_fold_set_fixture, "dag-ml-data shared")
        require(
            canonical_fold_set_fingerprint(sibling_fold_set_fixture)
            == SHARED_FOLD_SET_FINGERPRINT,
            "dag-ml-data shared fold set fingerprint drifted",
        )
        validate_fold_set_fixture(
            sibling_target_missing_fold_set_fixture, "dag-ml-data shared target-missing"
        )
        validate_data_provider_header(sibling_header, "dag-ml-data")
        validate_dag_ml_data_tensor_header(sibling_header, "dag-ml-data")
        validate_parity_oracle_manifest(
            sibling_parity_oracle,
            {"dag-ml": ROOT, "dag-ml-data": sibling},
            "dag-ml-data",
        )
        validate_conformance_pack(
            sibling_pack,
            sibling_schema,
            sibling_feature_fusion_schema,
            local_branch_view_schema,
            local_fitted_adapter_schema,
            local_data_output_provenance_schema,
            sibling_parity_oracle,
            sibling_representation_registry,
            sibling_fixture,
            local_multisource_fixture,
            sibling_feature_fusion_fixture,
            sibling_model_input_spec_fixture,
            local_data_output_provenance_fixture,
            local_oof_success_fixture,
            local_oof_train_refusal_fixture,
            sibling_header,
            "dag-ml-data",
        )
        require(
            normalize_schema(local_schema) == normalize_schema(sibling_schema),
            "coordinator envelope schemas diverge beyond repository-specific $id",
        )
        require(
            normalize_schema(local_predict_cohort_envelope_v2_schema)
            == normalize_schema(sibling_predict_cohort_envelope_v2_schema),
            "predict-cohort V2 envelope schemas diverge beyond repository-specific $id",
        )
        require(
            normalize_schema(local_feature_fusion_schema)
            == normalize_schema(sibling_feature_fusion_schema),
            "feature fusion selector schemas diverge beyond repository-specific $id",
        )
        require(
            local_fixture == sibling_fixture,
            "coordinator envelope fixtures diverge",
        )
        require(
            local_feature_fusion_fixture == sibling_feature_fusion_fixture,
            "feature fusion selector fixtures diverge",
        )
        require(
            local_representation_registry == sibling_representation_registry,
            "representation registries diverge",
        )
        require(
            local_model_input_spec_fixture == sibling_model_input_spec_fixture,
            "model input spec fixtures diverge",
        )
        require(
            canonical_fold_set_fingerprint(local_fold_set_fixture)
            == canonical_fold_set_fingerprint(sibling_fold_set_fixture),
            "shared fold set canonical fingerprints diverge",
        )
        require(
            local_target_missing_fold_set_fixture == sibling_target_missing_fold_set_fixture,
            "shared target-missing fold set fixtures diverge",
        )
        require(local_pack == sibling_pack, "shared conformance packs diverge")
        require(
            local_parity_oracle == sibling_parity_oracle,
            "parity oracle manifests diverge",
        )
        print(f"validated dag-ml contract against dag-ml-data at {sibling}")
        return 0
    except ContractError as exc:
        print(f"contract validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
