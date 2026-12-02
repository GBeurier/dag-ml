use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use super::*;
use crate::aggregation::{aggregate_observation_predictions, ObservationPredictionBlock};
use crate::bundle::{
    build_aggregated_prediction_cache_payload, build_aggregated_prediction_cache_record,
    build_execution_bundle, build_execution_bundle_with_prediction_contracts,
    build_prediction_cache_payload, build_prediction_cache_record, BundlePredictionCachePayloadSet,
    BundlePredictionRequirement, RefitArtifactRecord, ReplayPhaseRequest,
    PREDICTION_CACHE_PAYLOAD_SCHEMA_VERSION,
};
use crate::controller::{
    ArtifactPolicy, ControllerCapability, ControllerFitScope, ControllerManifest,
    ControllerRegistry, RngPolicy,
};
#[cfg(dag_ml_workspace_contract_fixtures)]
use crate::criteria::{ImplementationCapability, TrainingLossRoleReference};
use crate::data::{
    DataViewPolicy, ExternalDataPlanEnvelope, InMemoryDataProvider, PredictCohort,
    PredictCohortRole, SOURCE_INDEX_METADATA_KEY,
};
use crate::fold::{FoldAssignment, FoldPartitionMode, FoldSet, FoldTrainExclusion};
use crate::generation::{
    GenerationChoice, GenerationConstraints, GenerationDimension, GenerationSpec,
    GenerationStrategy,
};
use crate::graph::{
    EdgeContract, EdgeSpec, GraphInterface, GraphSpec, NodeKind, NodeSpec, PortCardinality,
    PortKind, PortRef, PortSchema, PortSpec,
};
use crate::ids::{
    ArtifactId, ControllerId, FoldId, GroupId, NodeId, ObservationId, SampleId, TargetId,
};
#[cfg(dag_ml_workspace_contract_fixtures)]
use crate::implementation_registry::LocalImplementationRegistry;
use crate::oof::{PredictionBlock, PredictionPartition, STACKING_OOF_REFIT_CONTRACT_METADATA_KEY};
use crate::plan::{build_execution_plan, CampaignSpec, SplitInvocation};
use crate::policy::{
    AggregationControllerSpec, AggregationMethod, AggregationPolicy, DataModelShapePlan,
    FitBoundary, FitInfluencePolicy, Granularity, LeakageUnitPolicy, ShapeDelta, ShapeDeltaKind,
    SplitUnit,
};
use crate::relation::{SampleRelation, SampleRelationSet};
use serde_json::json;

#[path = "tests/structural_source_subsets/tests.rs"]
mod structural_source_subsets;

mod aggregation;
mod artifacts;
mod branch_concat;
mod branch_fusion;
mod controller_fixtures;
mod data_views;
mod host_hpo;
mod lineage;
#[cfg(dag_ml_workspace_contract_fixtures)]
mod named_dense_inputs;
mod native_scoring;
mod nested_stacking;
mod off_fold_merge;
mod off_fold_stacking;
mod oof_edges;
mod oof_fixtures;
mod operator_selection;
mod plan_fixtures;
mod prediction_cache;
mod replay;
mod sample_exclusion;
mod scheduling;
mod stacking_selection;
mod structural_hpo;
mod task_contracts;
mod variant_selection;

/// MM05: sparse predictions remain real observations; only native feature
/// inputs carry zero placeholders and availability indicators.
mod prediction_availability_contract;

mod independent_unit_contract;

#[path = "single_holdout_tests.rs"]
mod single_holdout_tests;

use self::branch_concat::{
    branch_model_node, branch_to_merge_edge, concat_merge_node, merge_controller_manifest,
    merge_sample_sites, ScoringBranchController,
};
use self::branch_fusion::{duplication_model_node, fusion_merge_node};
use self::controller_fixtures::{
    DataViewProbeController, MockController, OofSampleMode, ReplayMockController,
    ShapeDataController, VariantProbeController,
};
#[cfg(dag_ml_workspace_contract_fixtures)]
use self::controller_fixtures::{
    LossRequirementEchoController, RustLocalLossController, RustLossFn,
};
use self::host_hpo::{durable_host_fixture, DurableHostProgress};
use self::nested_stacking::nested_stacking_test_plan;
use self::off_fold_stacking::sample_relations_envelope;
use self::oof_fixtures::{
    aligned_validation_samples, CaptureOofValuesController, CustomAggregationController,
    ExpectedRefitOofController, GroupAggregatedOofController,
    ObservationPredictionRuntimeController, OofEdgeController,
};
use self::plan_fixtures::{
    aggregation_dispatch_plan, controller_manifest, custom_aggregation_policy, data_binding,
    expected_refit_oof_runtime_controllers, fixture_plan, grouped_leakage_policy,
    grouped_oof_campaign, grouped_repetition_fold_set, grouped_repetition_relations,
    independent_parallel_graph, live_group_oof_runtime_plan, manifests, node,
    observation_prediction_runtime_plan, oof_edge_campaign, oof_edge_graph,
    oof_edge_graph_with_ambiguous_prediction_port, oof_edge_graph_with_auxiliary_port,
    oof_edge_graph_with_refit_policy, oof_edge_manifests, oof_edge_runtime_controllers,
    parallel_stress_campaign, parallel_stress_graph, parallel_stress_manifests, port,
    replay_runtime_controllers, runtime_controllers, sample_relation, simple_graph,
    temp_prediction_cache_dir, three_fold_stress_set, two_fold_set,
};
use self::replay::{
    replay_artifact_store, replay_bundle, replay_data_provider, replay_envelopes, replay_request,
};
use self::sample_exclusion::ExcludedRelationProvider;
use self::structural_hpo::{
    structural_host_fixture, structural_score_controllers, StructuralHostProposals,
    StructuralScoreController,
};
use self::task_contracts::fit_influence_validation_task;
use self::variant_selection::{
    single_fold_variant_scoring_campaign, variant_scoring_campaign, variant_scoring_controllers,
    VariantScoringController,
};
