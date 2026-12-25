"""Schema and fixture locations, wire identifiers, and contract constants."""

from __future__ import annotations

import re
from pathlib import Path


SCHEMA_REL = Path("docs/contracts/coordinator_data_plan_envelope.schema.json")
PREDICT_COHORT_ENVELOPE_V2_SCHEMA_REL = Path(
    "docs/contracts/coordinator_data_plan_envelope.v2.schema.json"
)
HOST_HPO_CAPTURE_FIXTURE_REL = Path("examples/fixtures/training/host_hpo_capture.v1.json")
HOST_HPO_CAPTURE_SCHEMA_BASE = "https://github.com/GBeurier/dag-ml/schemas/"
HOST_HPO_FAILED_ATTEMPT_REF = (
    "https://dag-ml.org/contracts/realization_evidence.v1.schema.json#/$defs/FailedAttempt"
)
HOST_HPO_TERMINAL_STATUSES = {"completed", "failed", "pruned", "cancelled"}
FEATURE_FUSION_SCHEMA_REL = Path("docs/contracts/feature_fusion_selector.schema.json")
DATA_VIEW_REQUEST_V3_SCHEMA_REL = Path("docs/contracts/data_view_request.v3.schema.json")
DATA_VIEW_REQUEST_V3_FIXTURE_REL = Path("examples/fixtures/data/data_view_request_v3.json")
GENERATED_VIEW_MANIFEST_SCHEMA_REL = Path("docs/contracts/generated_view_manifest.v1.schema.json")
SPLIT_CONTROLLER_TASK_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/split_controller_task.v1.schema.json"
)
SPLIT_CONTROLLER_RESULT_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/split_controller_result.v1.schema.json"
)
SPLIT_CONTROLLER_FIXTURE_REL = Path("examples/fixtures/split/split_controller_contract.v1.json")
GENERATED_VIEW_MANIFEST_FIXTURE_REL = Path("examples/fixtures/data/generated_view_manifest_v1.json")
BRANCH_VIEW_SCHEMA_REL = Path("docs/contracts/coordinator_branch_view.schema.json")
FITTED_ADAPTER_SCHEMA_REL = Path("docs/contracts/fitted_adapter_ref.schema.json")
GRAPH_SPEC_SCHEMA_REL = Path("docs/contracts/graph_spec.schema.json")
PIPELINE_DSL_SCHEMA_REL = Path("docs/contracts/pipeline_dsl.schema.json")
CAMPAIGN_SPEC_SCHEMA_REL = Path("docs/contracts/campaign_spec.schema.json")
EXECUTION_PLAN_SCHEMA_REL = Path("docs/contracts/execution_plan.schema.json")
MODEL_INPUT_SPEC_SCHEMA_REL = Path("docs/contracts/model_input_spec.schema.json")
DATA_PLAN_SCHEMA_REL = Path("docs/contracts/data_plan.schema.json")
CONTROLLER_MANIFEST_SCHEMA_REL = Path("docs/contracts/controller_manifest.schema.json")
REPRESENTATION_REGISTRY_REL = Path("docs/contracts/representation_registry.v1.json")
SELECTION_POLICY_SCHEMA_REL = Path("docs/contracts/selection_policy.schema.json")
SELECTION_DECISION_SCHEMA_REL = Path("docs/contracts/selection_decision.schema.json")
CONFORMANCE_PACK_REL = Path("docs/contracts/conformance_pack.v1.json")
PARITY_ORACLE_REL = Path("docs/contracts/parity_oracle.v1.json")
OPENLINEAGE_FACETS_SCHEMA_REL = Path(
    "docs/contracts/openlineage_dagml_facets.schema.json"
)
PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_REL = Path(
    "docs/contracts/prediction_cache_tensor_metadata.schema.json"
)
PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_REL = Path(
    "docs/contracts/prediction_cache_columnar_tensor_metadata.schema.json"
)
AGGREGATION_CONTROLLER_TASK_SCHEMA_REL = Path(
    "docs/contracts/aggregation_controller_task.schema.json"
)
AGGREGATION_CONTROLLER_RESULT_SCHEMA_REL = Path(
    "docs/contracts/aggregation_controller_result.schema.json"
)
DATA_OUTPUT_PROVENANCE_SCHEMA_REL = Path(
    "docs/contracts/data_output_provenance.schema.json"
)
NODE_TASK_SCHEMA_REL = Path("docs/contracts/node_task.schema.json")
NODE_RESULT_SCHEMA_REL = Path("docs/contracts/node_result.schema.json")
SCORE_SET_SCHEMA_REL = Path("docs/contracts/score_set.schema.json")
SCORE_SET_FIXTURE_REL = Path("examples/fixtures/score_set.json")
SCORE_SET_V2_SCHEMA_REL = Path("docs/contracts/score_set.v2.schema.json")
SCORE_PROFILE_FIXTURE_REL = Path("examples/fixtures/score_set_population_rmse_ratios.v1.json")
BINARY_SCORE_FIXTURE_REL = Path("examples/fixtures/score_set_binary_targets.v1.json")
POPULATION_RMSE_RATIOS_PROFILE = "regression_report.population_rmse_ratios.v1"
BINARY_TARGETS_PROFILE = "classification_report.binary_targets.v1"

CHAIN_EFFECT_ANALYSIS_SCHEMA_REL = Path(
    "docs/contracts/chain_effect_analysis.schema.json"
)
CHAIN_EFFECT_ANALYSIS_FIXTURE_REL = Path(
    "examples/fixtures/chain_effect_analysis.json"
)
CONFORMAL_CALIBRATION_SCHEMA_REL = Path(
    "docs/contracts/conformal_calibration.schema.json"
)
CONFORMAL_CALIBRATION_FIXTURE_REL = Path(
    "examples/fixtures/conformal/split_absolute_residual_physical_sample.v1.json"
)
PARAMETER_PATCH_SCHEMA_REL = Path("docs/contracts/parameter_patch.schema.json")
OUTPUT_BINDING_SCHEMA_REL = Path("docs/contracts/output_binding.schema.json")
TRAINING_INFLUENCE_SCHEMA_REL = Path(
    "docs/contracts/training_influence_manifest.schema.json"
)
EXECUTION_BUNDLE_SCHEMA_REL = Path("docs/contracts/execution_bundle.schema.json")
PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_REL = Path(
    "docs/contracts/prediction_cache_payload_set.schema.json"
)
TRAINING_OUTCOME_SCHEMA_REL = Path("docs/contracts/training_outcome.schema.json")
REPLAY_OUTCOME_SCHEMA_REL = Path("docs/contracts/replay_outcome.schema.json")
TRAINING_REQUEST_SCHEMA_REL = Path("docs/contracts/training_request.schema.json")
DSL_TRAINING_RECIPE_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/dsl_training_recipe.v1.schema.json"
)
DSL_TRAINING_RECIPE_FIXTURE_REL = Path(
    "examples/fixtures/training/dsl_training_recipe.v1.json"
)
DSL_TRAINING_RECIPE_REFUSALS_REL = Path(
    "examples/fixtures/training/dsl_training_recipe_refusals.v1.json"
)
CACHE_NAMESPACE_SCHEMA_REL = Path("docs/contracts/cache_namespace.schema.json")
PARAMETER_PROJECTION_SCHEMA_REL = Path(
    "docs/contracts/parameter_projection.schema.json"
)
PORTABLE_PREDICTOR_PACKAGE_SCHEMA_REL = Path(
    "docs/contracts/portable_predictor_package.schema.json"
)
W10_TRAINING_POSITIVE_FIXTURE_RELS = (
    Path("examples/fixtures/training/training_request_refit.v1.json"),
    Path("examples/fixtures/training/training_request_no_refit.v1.json"),
    Path("examples/fixtures/training/training_request_active_influence.v1.json"),
    Path("examples/fixtures/training/training_request_package_refit.v1.json"),
    Path("examples/fixtures/training/cache_namespace_fit_cv.v1.json"),
    Path("examples/fixtures/training/parameter_projection_empty.v1.json"),
    Path("examples/fixtures/training/portable_predictor_package.v1.json"),
    Path("examples/fixtures/training/training_outcome_refit.v1.json"),
)
W10_TRAINING_NEGATIVE_FIXTURE_REL = Path(
    "examples/fixtures/training/negative_cases.v1.json"
)
W10_TRAINING_PACK_REL = Path(
    "docs/contracts/training_contract_conformance_pack.v1.json"
)
PARAMETER_PATCH_FIXTURE_REL = Path(
    "examples/fixtures/estimator/parameter_patch_operator_alpha.v1.json"
)
OUTPUT_BINDING_FIXTURE_REL = Path(
    "examples/fixtures/estimator/output_binding_regression_final_refit.v1.json"
)
TRAINING_OUTCOME_REFIT_FIXTURE_REL = Path(
    "examples/fixtures/estimator/training_outcome_refit.v1.json"
)
TRAINING_OUTCOME_NO_REFIT_FIXTURE_REL = Path(
    "examples/fixtures/estimator/training_outcome_no_refit.v1.json"
)
REPLAY_OUTCOME_FIXTURE_RELS = [
    Path("examples/fixtures/estimator/replay_outcome_predict.v1.json"),
    Path("examples/fixtures/estimator/replay_outcome_class_probability.v1.json"),
    Path("examples/fixtures/estimator/replay_outcome_explain.v1.json"),
]
CONFORMAL_ROBUSTNESS_CONTRACTS = (
    (
        Path("docs/contracts/conformal_calibration.schema.json"),
        Path("examples/fixtures/conformal/calibration_artifacts.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/"
        "conformal_calibration.v1.schema.json",
    ),
    (
        Path("docs/contracts/cohort_manifest.schema.json"),
        Path("examples/fixtures/conformal/cohort_manifest_roles.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/cohort_manifest.v1.schema.json",
    ),
    (
        Path("docs/contracts/conformal_prediction_block.schema.json"),
        Path("examples/fixtures/conformal/conformal_prediction_blocks.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/"
        "conformal_prediction_block.v1.schema.json",
    ),
    (
        Path("docs/contracts/conformal_metric_set.schema.json"),
        Path("examples/fixtures/conformal/conformal_metric_sets.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/conformal_metric_set.v1.schema.json",
    ),
    (
        Path("docs/contracts/domain_assessment_block.schema.json"),
        Path("examples/fixtures/conformal/domain_assessment_blocks.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/"
        "domain_assessment_block.v1.schema.json",
    ),
    (
        Path("docs/contracts/decision_block.schema.json"),
        Path("examples/fixtures/conformal/decision_blocks.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/decision_block.v1.schema.json",
    ),
    (
        Path("docs/contracts/robustness_scenario_spec.schema.json"),
        Path("examples/fixtures/robustness/robustness_scenarios.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/"
        "robustness_scenario_spec.v1.schema.json",
    ),
    (
        Path("docs/contracts/robustness_report.schema.json"),
        Path("examples/fixtures/robustness/robustness_reports.v1.json"),
        "https://github.com/GBeurier/dag-ml/schemas/robustness_report.v1.schema.json",
    ),
)
CONFORMAL_ROBUSTNESS_PACK_REL = Path(
    "docs/contracts/conformal_robustness_conformance_pack.v1.json"
)
CONFORMAL_ROBUSTNESS_GOLDEN_REL = Path(
    "parity/conformal/golden/split_absolute_residual.v1.json"
)
CONFORMAL_METRICS_GOLDEN_REL = Path(
    "parity/conformal/golden/regression_conformal_metrics.v1.json"
)
CANONICAL_PROFILE_GOLDEN_REL = Path(
    "parity/canonical/golden/tcv1_jcs_cross_language.v1.json"
)
CANONICAL_ORACLE_ARTIFACT_RELS = (
    Path("parity/canonical/README.md"),
    CANONICAL_PROFILE_GOLDEN_REL,
    Path("parity/canonical/rust-oracle/.gitignore"),
    Path("parity/canonical/rust-oracle/Cargo.lock"),
    Path("parity/canonical/rust-oracle/Cargo.toml"),
    Path("parity/canonical/rust-oracle/src/lib.rs"),
    Path("parity/canonical/rust-oracle/src/main.rs"),
    Path("parity/canonical/tests/test_rust_oracle_parity.py"),
)
ROBUSTNESS_RNG_ORACLE_ARTIFACT_RELS = (
    Path("parity/robustness_rng/golden/philox4x32_10_counter.v1.json"),
    Path("parity/robustness_rng/oracle.py"),
    Path("parity/robustness_rng/tests/test_robustness_rng_contract.py"),
)
OPERATOR_VARIANT_LABEL_FIXTURE_REL = Path(
    "docs/contracts/operator_variant_label.v1.json"
)
OPERATOR_VARIANT_LABEL_FIXTURE_ID = "dag-ml.operator_variant_label.v1"
PROCESS_ADAPTER_DESCRIPTION_SCHEMA_REL = Path(
    "docs/contracts/process_adapter_description.schema.json"
)
PROCESS_ADAPTER_FRAME_SCHEMA_REL = Path(
    "docs/contracts/process_adapter_frame.schema.json"
)
RESEARCH_PROVENANCE_PROFILE_REL = Path(
    "docs/contracts/research_provenance_package_profile.v1.json"
)
LOCAL_FIXTURE_REL = Path(
    "examples/fixtures/data/coordinator_data_plan_envelope_nir.json"
)
LOCAL_MULTISOURCE_FIXTURE_REL = Path(
    "examples/fixtures/data/coordinator_data_plan_envelope_multisource_repetitions.json"
)
LOCAL_FEATURE_FUSION_FIXTURE_REL = Path(
    "examples/fixtures/data/feature_fusion_selector_nir_chem.json"
)
SHARED_FOLD_SET_FIXTURE_REL = Path(
    "examples/fixtures/shared/fold_set_cv_partition.json"
)
SHARED_TARGET_MISSING_FOLD_SET_FIXTURE_REL = Path(
    "examples/fixtures/shared/fold_set_target_missing_resampled.json"
)
LOCAL_GRAPH_SPEC_FIXTURE_REL = Path("examples/branch_merge_oof_graph.json")
LOCAL_PIPELINE_DSL_FIXTURE_REL = Path("examples/pipeline_dsl_nirs4all_compat.json")
LOCAL_CAMPAIGN_SPEC_FIXTURE_REL = Path("examples/campaign_oof_generation.json")
LOCAL_EXECUTION_PLAN_FIXTURE_REL = Path(
    "examples/fixtures/runtime/execution_plan_branch_merge_executable.json"
)
LOCAL_MODEL_INPUT_SPEC_FIXTURE_REL = Path(
    "examples/fixtures/data/model_input_spec_tabular_regressor.json"
)
LOCAL_DATA_PLAN_FIXTURE_REL = Path(
    "examples/fixtures/data/data_plan_tabular_fusion.json"
)
LOCAL_CONTROLLER_MANIFEST_FIXTURE_REL = Path(
    "examples/fixtures/runtime/controller_manifest_data_aware_model.json"
)
LOCAL_CONTROLLER_MANIFEST_LIST_FIXTURE_REL = Path("examples/controller_manifests.json")
LOCAL_SELECTION_POLICY_FIXTURE_REL = Path(
    "examples/fixtures/bundle/selection_policy_rmse.json"
)
LOCAL_SELECTION_DECISION_FIXTURE_REL = Path(
    "examples/fixtures/bundle/selection_decision_branch_b0.json"
)
LOCAL_DATA_OUTPUT_PROVENANCE_FIXTURE_REL = Path(
    "examples/fixtures/runtime/data_output_provenance_augmented_view.json"
)
LOCAL_OOF_SUCCESS_FIXTURE_REL = Path(
    "examples/fixtures/oof_campaign/uc6_oof_success_predictions.json"
)
LOCAL_OOF_TRAIN_REFUSAL_FIXTURE_REL = Path(
    "examples/fixtures/oof_campaign/uc11_train_prediction_refusal.json"
)
LOCAL_NODE_TASK_FIXTURE_REL = Path(
    "examples/fixtures/runtime/node_task_transform_scale.json"
)
LOCAL_NODE_RESULT_FIXTURE_REL = Path(
    "examples/fixtures/runtime/node_result_transform_scale.json"
)
LOCAL_PROCESS_ADAPTER_DESCRIPTION_FIXTURE_REL = Path(
    "examples/fixtures/runtime/process_adapter_description_python.json"
)
LOCAL_PROCESS_ADAPTER_FRAME_FIXTURE_RELS = [
    Path("examples/fixtures/runtime/process_adapter_frame_init.json"),
    Path("examples/fixtures/runtime/process_adapter_frame_task_transform_scale.json"),
    Path("examples/fixtures/runtime/process_adapter_frame_result_transform_scale.json"),
    Path("examples/fixtures/runtime/process_adapter_frame_ack_initialized.json"),
    Path(
        "examples/fixtures/runtime/process_adapter_frame_error_retryable_timeout.json"
    ),
    Path("examples/fixtures/runtime/process_adapter_frame_close.json"),
]
LOCAL_C_HEADER_REL = Path("crates/dag-ml-capi/include/dag_ml.h")
SIBLING_FIXTURE_REL = Path(
    "examples/fixtures/oof_campaign/coordinator_data_plan_envelope_nir.json"
)
SIBLING_FEATURE_FUSION_FIXTURE_REL = Path(
    "examples/fixtures/oof_campaign/feature_fusion_selector_nir_chem.json"
)
SIBLING_MODEL_INPUT_SPEC_FIXTURE_REL = Path(
    "examples/fixtures/data/model_input_spec_tabular_regressor.json"
)
SIBLING_C_HEADER_REL = Path("crates/dag-ml-data-capi/include/dag_ml_data.h")
LOCAL_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "coordinator_data_plan_envelope.v1.schema.json"
)
LOCAL_PREDICT_COHORT_ENVELOPE_V2_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "coordinator_data_plan_envelope.v2.schema.json"
)
LOCAL_FEATURE_FUSION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/feature_fusion_selector.v1.schema.json"
)
LOCAL_BRANCH_VIEW_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/coordinator_branch_view.v1.schema.json"
)
LOCAL_FITTED_ADAPTER_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/fitted_adapter_ref.v1.schema.json"
)
GRAPH_SPEC_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/graph_spec.v1.schema.json"
)
PIPELINE_DSL_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/pipeline_dsl.v1.schema.json"
)
CAMPAIGN_SPEC_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/campaign_spec.v1.schema.json"
)
EXECUTION_PLAN_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/execution_plan.v1.schema.json"
)
MODEL_INPUT_SPEC_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/model_input_spec.v1.schema.json"
)
DATA_PLAN_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/data_plan.v1.schema.json"
)
CONTROLLER_MANIFEST_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/controller_manifest.v1.schema.json"
)
SELECTION_POLICY_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/selection_policy.v1.schema.json"
)
SELECTION_DECISION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/selection_decision.v1.schema.json"
)
SIBLING_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml-data/schemas/"
    "coordinator_data_plan_envelope.v1.schema.json"
)
SIBLING_PREDICT_COHORT_ENVELOPE_V2_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml-data/schemas/"
    "coordinator_data_plan_envelope.v2.schema.json"
)
SIBLING_FEATURE_FUSION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml-data/schemas/"
    "feature_fusion_selector.v1.schema.json"
)
SHA256_RE = re.compile(r"^[0-9A-Fa-f]{64}$")
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
DATA_NAME_RE = re.compile(r"(?=.*\S)[^\x00-\x1f\x7f-\x9f]{1,128}")
ENTITY_UNIT_LEVELS = {"physical_sample", "source_sample", "observation", "combo"}
EVALUATION_SCOPES = {"oof", "holdout", "final", "train", "refit"}
PREDICTION_LEVELS = {"observation", "sample", "target", "group"}
SPLIT_UNITS = {"physical_sample", "observation", "sample", "target", "group"}
FIT_INFLUENCE_POLICIES = {
    "auto",
    "uniform_rows",
    "equal_sample_influence",
    "resample_equalized",
    "backend_loss_weight",
    "scorer_only",
    "strict_weight_support",
}
COMBINATION_MODES = {
    "cartesian",
    "zip",
    "match_by",
    "sample_k",
    "reference_broadcast",
}
REPRESENTATION_MISSING_SOURCE_POLICIES = {
    "strict",
    "warn",
    "drop_incomplete",
    "impute_declared",
    "mask",
    "partial_model",
    "pad",
}
REPRESENTATION_CARDINALITIES = {
    "one_to_one",
    "one_to_many",
    "many_to_one",
    "many_to_many",
    "bounded_many",
}
REPRESENTATION_KINDS = {
    "aggregate",
    "cartesian_product",
    "monte_carlo_cartesian",
    "stack_fixed",
    "stack_padded_masked",
}
REPRESENTATION_COMPATIBILITY_SEVERITIES = {"info", "warning", "error"}
REPRESENTATION_COMPATIBILITY_OUTCOMES = {
    "compatible",
    "compatible_with_fallback",
    "incompatible",
}
FIT_INFLUENCE_MECHANISMS = {
    "uniform_rows",
    "sample_weights",
    "row_resampling",
    "backend_loss_weights",
    "scorer_only",
}
CONTROLLER_CAPABILITIES = {
    "deterministic",
    "thread_safe",
    "process_safe",
    "needs_python_gil",
    "emits_predictions",
    "consumes_oof_predictions",
    "emits_artifacts",
    "stateful",
    "emits_relation",
    "uses_core_rng",
    "shape_changing",
    "generates_data",
    "generates_model",
    "expands_variants",
    "aggregates_predictions",
    "supports_sample_weights",
    "supports_row_resampling",
    "supports_backend_loss_weights",
    "supports_missing_masks",
    "supports_configurable_loss",
    "supports_custom_loss",
    "supports_differentiable_loss",
    "uses_training_weights",
    "uses_early_stopping",
    "performs_internal_tuning",
    "trains_aggregation",
    "supports_portable_full_refit",
    "appends_samples",
}
MISSINGNESS_POLICIES = {
    "strict",
    "warn",
    "impute_declared",
    "mask",
    "partial_model",
    "pad_representation",
}
CONFORMANCE_PACK_ID = "dag-ml.shared.conformance.v1"
PARITY_ORACLE_ID = "dag-ml.nirs4all.parity_oracle.v1"
D8_CONFORMANCE_SCENARIOS = (
    "multisource_a2_b3_c2.v1",
    "sample_level_late_fusion.v1",
    "cartesian_combo_to_sample_reducer.v1",
    "missing_source_with_fallback.v1",
    "stacking_oof_contract.v1",
    "invalid_unit_join.v1",
    "row_vs_sample_selection_mismatch.v1",
    "operator_level_variant_additive_fields.v1",
    "generation_constraints_prune_variants.v1",
)
REQUIRED_PARITY_CASE_IDS = {
    "nirs4all_core_browser_compile_plan",
    "repetition_group_leakage_refusal",
    "controller_registry_selector_parity",
    "branch_merge_oof_refit_replay",
    "python_wheel_facade_integration",
}
EXPECTED_PARITY_TOLERANCE_PROFILES = {
    "regression.cross_impl": {
        "metric": "prediction",
        "absolute_tolerance": 1e-3,
        "relative_tolerance": 1e-3,
        "owner": "nirs4all compatibility ledger",
    },
    "regression.kernel": {
        "metric": "prediction",
        "absolute_tolerance": 1e-9,
        "relative_tolerance": 1e-9,
        "owner": "nirs4all compatibility ledger",
    },
    "regression.native_export": {
        "metric": "prediction",
        "absolute_tolerance": 1e-6,
        "relative_tolerance": 1e-6,
        "owner": "nirs4all compatibility ledger",
    },
    "classification.default": {
        "metric": "class_label",
        "absolute_tolerance": 0,
        "relative_tolerance": 0,
        "owner": "nirs4all compatibility ledger",
    },
}
OPENLINEAGE_FACETS_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/openlineage_dagml_facets.v1.schema.json"
)
PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "prediction_cache_tensor_metadata.v1.schema.json"
)
PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "prediction_cache_columnar_tensor_metadata.v1.schema.json"
)
AGGREGATION_CONTROLLER_TASK_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "aggregation_controller_task.v1.schema.json"
)
AGGREGATION_CONTROLLER_RESULT_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "aggregation_controller_result.v1.schema.json"
)
DATA_OUTPUT_PROVENANCE_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/data_output_provenance.v1.schema.json"
)
SCORE_SET_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/score_set.v1.schema.json"
)
CHAIN_EFFECT_ANALYSIS_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/chain_effect_analysis.v1.schema.json"
)
CONFORMAL_CALIBRATION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/conformal_calibration.v1.schema.json"
)
CONFORMAL_CALIBRATION_FIXTURE_ID = (
    "dag-ml.conformal.split_absolute_residual.physical_sample.v1"
)
PARAMETER_PATCH_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/parameter_patch.v1.schema.json"
)
OUTPUT_BINDING_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/output_binding.v1.schema.json"
)
TRAINING_INFLUENCE_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "training_influence_manifest.v1.schema.json"
)
EXECUTION_BUNDLE_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/execution_bundle.v1.schema.json"
)
PREDICTION_CACHE_PAYLOAD_SET_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "prediction_cache_payload_set.v1.schema.json"
)
TRAINING_OUTCOME_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/training_outcome.v1.schema.json"
)
REPLAY_OUTCOME_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/replay_outcome.v1.schema.json"
)
TRAINING_REQUEST_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/training_request.v1.schema.json"
)
CACHE_NAMESPACE_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/cache_namespace.v1.schema.json"
)
PARAMETER_PROJECTION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/parameter_projection.v1.schema.json"
)
PORTABLE_PREDICTOR_PACKAGE_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "portable_predictor_package.v1.schema.json"
)
NODE_TASK_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/node_task.v1.schema.json"
)
NODE_RESULT_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/node_result.v1.schema.json"
)
LOSS_EXECUTION_ATTESTATION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "loss_execution_attestation.v1.schema.json"
)
EARLY_STOPPING_RECORD_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/early_stopping_record.v1.schema.json"
)
PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/"
    "process_adapter_description.v1.schema.json"
)
PROCESS_ADAPTER_FRAME_SCHEMA_ID = (
    "https://github.com/GBeurier/dag-ml/schemas/process_adapter_frame.v1.schema.json"
)
RESEARCH_PROVENANCE_PROFILE_ID = "dag-ml.research_provenance_package.v1"
SHARED_FOLD_SET_FINGERPRINT = (
    "54d3185d6c628ef0df848828a8d8ae650222a283a78bbd3ab3bc2256f222c05c"
)
SHARED_TARGET_MISSING_FOLD_SET_FINGERPRINT = (
    "316839e75f30271a949f07ccd9068f3152d9c60c3334318d05a4faf7256153ef"
)


CONFORMAL_COHORT_ROLES = {
    "development",
    "calibration",
    "external_test",
    "production",
}
CONFORMAL_INFLUENCE_KINDS = (
    "transform_fit",
    "model_fit",
    "hpo_selection",
    "early_stopping",
    "weighting_resampling",
    "trained_meta_aggregation",
)
CONFORMAL_PARAMETER_NAMESPACES = {"operator", "fit", "control", "structural"}
CONFORMAL_PREDICTION_SOURCES = {"final_refit", "cv_ensemble"}
CONFORMAL_TCV1_PREFIX = b"DAGML-TCV1\0"
CONFORMAL_INT_MIN = -(2**63)
CONFORMAL_INT_MAX = 2**64 - 1
CONFORMAL_PORTABLE_INT_MAX = 2**53 - 1


W10_INFLUENCE_ORDER = {
    "transform_fit": 0,
    "model_fit": 1,
    "hpo_selection": 2,
    "early_stopping": 3,
    "weighting_resampling": 4,
    "trained_meta_aggregation": 5,
}
W10_NAMESPACE_ORDER = {
    "operator": 0,
    "fit": 1,
    "control": 2,
    "structural": 3,
}
W10_CAPABILITY_ORDER = {
    capability: index
    for index, capability in enumerate(
        (
            "deterministic",
            "thread_safe",
            "process_safe",
            "needs_python_gil",
            "emits_predictions",
            "consumes_oof_predictions",
            "emits_artifacts",
            "stateful",
            "emits_relation",
            "uses_core_rng",
            "shape_changing",
            "generates_data",
            "generates_model",
            "expands_variants",
            "aggregates_predictions",
            "supports_sample_weights",
            "supports_row_resampling",
            "supports_backend_loss_weights",
            "supports_missing_masks",
            "uses_training_weights",
            "uses_early_stopping",
            "performs_internal_tuning",
            "trains_aggregation",
        )
    )
}
W10_PHASE_ORDER = {
    phase: index
    for index, phase in enumerate(
        ("COMPILE", "PLAN", "FIT_CV", "SELECT", "REFIT", "PREDICT", "EXPLAIN")
    )
}
