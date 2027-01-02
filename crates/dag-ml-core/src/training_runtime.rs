//! Native training orchestration outcome and common runtime entry point.
//!
//! The portable contracts in this module use Typed Canonical Value v1 (TCV1).
//! Historical graph, plan, controller, parameter, and bundle fingerprints keep
//! their pre-existing algorithms.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use dag_ml_data_core::Shared;

use crate::aggregation::{AggregatedPredictionBlock, ObservationPredictionBlock, PredictionUnitId};
use crate::bundle::NativeHpoResumeSelection;
use crate::bundle::{
    build_aggregated_prediction_cache_payload, build_aggregated_prediction_cache_record,
    build_execution_bundle_with_prediction_contracts, build_prediction_cache_payload,
    build_prediction_cache_record, validate_prediction_cache_payload_matches_record,
    BundlePredictionCachePayload, BundlePredictionCachePayloadSet, BundlePredictionCacheRecord,
    BundlePredictionRequirement, ExecutionBundle, NativeHpoResumeState, RefitArtifactRecord,
    PREDICTION_CACHE_PAYLOAD_SCHEMA_VERSION,
};
use crate::campaign::stable_json_fingerprint;
use crate::canonical::{parse_typed_json, portable_signature, signature};
use crate::conformal_runtime::ConformalCalibration;
use crate::controller::ControllerCapability;
use crate::cv_refit::{RefitCriterion, RefitRanking};
use crate::data::data_binding_requirement_key;
use crate::error::{DagMlError, Result};
use crate::fold::fold_set_fingerprint;
use crate::graph::{NodeKind, PortKind};
use crate::hpo::HpoStudyConfig;
use crate::ids::{BundleId, FoldId, LineageId, NodeId, RunId, SampleId, VariantId};
use crate::metrics::{
    Criterion, OofAverageBlock, RegressionMetricKind, RegressionMetricReport, ScoreSet,
    SCORE_SET_SCHEMA_VERSION,
};
use crate::oof::{PredictionBlock, PredictionPartition};
use crate::phase::Phase;
use crate::plan::ExecutionPlan;
use crate::policy::PredictionLevel;
use crate::replay::native_hpo_resume_state_from_package_json;
use crate::replay::{replay_request_from_outcome, TrainingReplayOutcome};
use crate::runtime::{
    capture_scored_predictions, fold_artifact_records, fold_model_params, folds_to_keep,
    is_nested_stacking_meta_node, nested_campaigns, nested_stacking_campaign_plan,
    nodes_kept_by_fold, select_best_variant_outcome_by_cv_for_target, stack_choices, with_units,
    FoldModels, FoldSearches, InMemoryArtifactStore, LineageRecord, NodeResult, Observer,
    RunContext, RuntimeControllerRegistry, RuntimeDataProvider, ScopeOptimizer,
    SequentialScheduler, TrainingSupport, UnitMaker, VariantExecutionSpec, VariantSelection,
    VariantSelectionOutcome, FOLD_PARAMS, SCORE_METRICS, STACK_CHOICES,
};
use crate::runtime::{RuntimeHpoExecutionContext, RuntimeHpoProvenance, RuntimeHpoSelectionTarget};
use crate::selection::{
    select_candidate, EvaluationScope, MetricObjective, RefitStrategy, SelectionDecision,
    SelectionMetric, SelectionPolicy,
};
use crate::state_bytes::{signed_form, FittedStates, StatesBeside};
use crate::training::{
    contains_runtime_handle, ArtifactLoadMode, CacheNamespace, CvArtifactRetention,
    FittedArtifactMode, OutputBinding, PackageArtifactBinding, ParameterNamespace, ParameterPatch,
    PortablePredictorPackage, PortableRefitProvenance, PortableRefitRecipe,
    PredictionCacheRetention, PredictionKind, PredictionSource, PredictorTemplate,
    ResolvedTrainingOutput, TrainingContractProjection, TrainingDataIdentity,
    TrainingInfluenceKind, TrainingInfluenceManifest, TrainingOutcomeRef, TrainingRequest,
    TrainingSchedulerBackend, TrainingSchedulerKind, TrainingSchedulerOptions,
    OUTPUT_BINDING_SCHEMA_VERSION, PARAMETER_PATCH_SCHEMA_VERSION,
    PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION,
};

pub const TRAINING_OUTCOME_SCHEMA_VERSION: u32 = 2;
pub const BOUND_TRAINING_OUTPUT_SCHEMA_VERSION: u32 = 2;
pub const TRAINING_OUTCOME_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/training_outcome.v2.schema.json";
/// A refit child has its own outcome, execution bundle and package.
pub const PORTABLE_REFIT_OUTCOME_V3_SCHEMA_VERSION: u32 = 3;
/// Version 4 has its states in base64 or beside its JSON, and signs their SHA-256 and size
/// alone.
pub const PORTABLE_REFIT_EXECUTION_BUNDLE_V3_SCHEMA_VERSION: u32 = 4;
pub const PORTABLE_REFIT_PACKAGE_V3_SCHEMA_VERSION: u32 = 3;

/// One resolved output binding and the actual portable blocks it selected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundTrainingOutput {
    pub schema_version: u32,
    pub binding: OutputBinding,
    pub predictions: Vec<PredictionBlock>,
    pub observation_predictions: Vec<ObservationPredictionBlock>,
    pub aggregated_predictions: Vec<AggregatedPredictionBlock>,
    /// A deployed OOF learner fitted without a held-out prediction cohort.
    /// Valid only inside a completed training outcome, never a replay result.
    #[serde(default, skip_serializing_if = "is_false")]
    pub artifact_only: bool,
    /// Retained external-test authority for actual REFIT Test blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit_test_cohort: Option<crate::data::PredictCohort>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingRefitStatus {
    Completed,
    Skipped,
}

/// Exact W0 refit state embedded in [`TrainingOutcome`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingRefitOutcome {
    pub requested: bool,
    pub status: TrainingRefitStatus,
    pub strategy: Option<RefitStrategy>,
}

/// Exact native CV evidence retained for one non-selected scored variant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantOofAverages {
    pub variant_id: VariantId,
    pub oof_averages: Vec<OofAverageBlock>,
}

/// How a run chose its models: what it compared, on which rows, and what it refits. Every outcome
/// of one run has the same record. The variant of an outcome is its `selected_variant_id`.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectionRecord {
    /// The score that ranks the variants, as in `cv.rmse`, or `validation.rmse` when rows that the
    /// dataset keeps for the validation decide.
    pub score: String,
    pub objective: MetricObjective,
    /// The divisor of each target, when a score of the run is `rmse_scaled`.
    pub scales: Option<Vec<f64>>,
    /// The rows that every ranked variant predicts. They give the values of `ranked`.
    pub common_rows: usize,
    /// The best variant first. Equal values keep the order of the decision.
    pub ranked: Vec<RankedVariant>,
    pub excluded: Vec<ExcludedVariant>,
    /// The variants to refit, in the order of their choice. Empty without a refit.
    pub refits: Vec<SelectedRefit>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankedVariant {
    pub variant_id: VariantId,
    pub value: f64,
}

/// A variant without a rank: it failed, its score is undefined or it predicts too few rows.
#[derive(Clone, Debug, PartialEq)]
pub struct ExcludedVariant {
    pub variant_id: VariantId,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelectedRefit {
    pub variant_id: VariantId,
    /// The first criterion that chose it: `cv.rmse`, `cv_mean.rmse` for the mean of the folds,
    /// or `each model` for the best variant of a model that the recipe writes.
    pub selected_by: String,
}

impl SelectionRecord {
    /// `common_rows` counts the rows that the choice of a variant read.
    fn of(
        outcome: &VariantSelectionOutcome,
        held_out: bool,
        scales: Option<&[f64]>,
        common_rows: impl Fn(&VariantId) -> usize,
    ) -> Self {
        let (selection, decision) = (&outcome.selection, &outcome.decision);
        let ranked = decision.ranked_candidates.iter().map(|one| RankedVariant {
            variant_id: VariantId::new(one.candidate_id.clone()).expect("the id of a variant"),
            value: one.score,
        });
        let excluded = selection.failed.variants.iter().map(|one| ExcludedVariant {
            variant_id: one.variant_id.clone(),
            reason: one.error.clone(),
        });
        Self {
            score: score_name(format!("cv.{}", decision.metric_name), held_out),
            objective: decision.objective,
            scales: scales.map(<[f64]>::to_vec),
            common_rows: common_rows(&selection.selected_variant_id),
            ranked: ranked.collect(),
            excluded: excluded.collect(),
            refits: Vec::new(),
        }
    }
}

/// The name of a score of the folds. With `held_out`, the only fold is the rows that the dataset
/// keeps for the validation.
fn score_name(name: String, held_out: bool) -> String {
    match name.split_once('.') {
        Some(("cv" | "cv_mean", metric)) if held_out => format!("validation.{metric}"),
        _ => name,
    }
}

/// Portable result of COMPILE/PLAN/FIT_CV/SELECT and optional REFIT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingOutcome {
    pub schema_version: u32,
    pub outcome_id: String,
    pub run_id: RunId,
    pub training_request_fingerprint: String,
    pub data_identities: Vec<TrainingDataIdentity>,
    pub selection_output_id: String,
    pub effective_plan: ExecutionPlan,
    pub effective_plan_fingerprint: String,
    pub selected_variant_id: VariantId,
    pub selected_variant_fingerprint: String,
    pub parameter_patches: Vec<ParameterPatch>,
    pub refit: TrainingRefitOutcome,
    pub score_set: ScoreSet,
    /// Selected variant's exact per-sample CV averages, retained even when REFIT runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub oof_averages: Vec<OofAverageBlock>,
    /// Non-selected variants' report-grade CV averages captured during SELECT.
    /// These never feed the selected predictor's training or replay closure.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variant_oof_averages: Vec<VariantOofAverages>,
    /// Selected variant's native train/test CV ensembles; never selection evidence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ensemble_averages: Vec<OofAverageBlock>,
    pub outputs: Vec<BoundTrainingOutput>,
    pub lineage: Vec<LineageRecord>,
    pub portable_prediction_caches: Option<BundlePredictionCachePayloadSet>,
    pub training_influence: Shared<TrainingInfluenceManifest>,
    pub execution_bundle: ExecutionBundle,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_calibration: Option<ConformalCalibration>,
    /// Complete pre-calibration replay evidence. V2 calibration attachment
    /// retains this beside the derived quantiles so a loaded package can
    /// independently revalidate the replay/source/sample closure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_calibration_replay: Option<TrainingReplayOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_hpo_resume_state: Option<NativeHpoResumeState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_fold_hpo_state: Option<crate::fold_hpo::NativeFoldHpoState>,
    pub replayable_phases: Vec<Phase>,
    pub warnings: Vec<String>,
    /// The test rows that a step or the model cannot compute, with the node and its reason. No
    /// test prediction and no test score has them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub test_rows_without_prediction: BTreeMap<SampleId, String>,
    pub diagnostics: BTreeMap<String, serde_json::Value>,
    /// Controller call durations of the selected run (FIT_CV and REFIT), in
    /// execution order. Diagnostic only: excluded from `outcome_fingerprint`
    /// and equality. Serialized outcome bytes therefore differ between
    /// identical runs; compare runs by `outcome_fingerprint`.
    #[serde(default, skip_serializing_if = "NodeTimings::is_empty")]
    pub node_timings: NodeTimings,
    /// The variants that SELECT compared, with their choices and their time, for
    /// display. Excluded from `outcome_fingerprint`. The trials of a native HPO
    /// study are in its resume state, those of a [`crate::StructureSearch`] here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variant_records: Vec<crate::runtime::VariantRecord>,
    /// The searches of the selected variant with `finetune_params`: one for each
    /// outer fold, then one for the final model. Excluded from `outcome_fingerprint`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fold_searches: Vec<crate::runtime::FoldSearch>,
    /// The scored predictions of each variant and fold. In memory only: a stored
    /// outcome has none.
    #[serde(skip)]
    pub fold_predictions: FoldPredictions,
    /// How the run chose its models. In memory only: a stored outcome has none.
    #[serde(skip)]
    pub selection: Option<SelectionRecord>,
    /// Present for a `holdout_train` REFIT scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout: Option<HoldoutEvaluation>,
    pub outcome_fingerprint: String,
}

/// The single resampled holdout fold of a `holdout_train` REFIT scope. Its
/// validation score is an independent test score only when nothing was
/// selected on it: one variant and no tuner, HPO campaign or search before it.
/// Otherwise it is a selection score. The flag does not consider other consumers
/// of the holdout predictions, such as a calibration fitted on them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoldoutEvaluation {
    pub fold_id: FoldId,
    pub independent_test: bool,
    /// native splitter that produced the holdout, when one did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_method_id: Option<String>,
}

/// Wall-clock node timings of one execution. Diagnostic only: never part of
/// an outcome's identity, so two outcomes compare equal whatever their
/// timings, and the outcome fingerprint excludes them.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeTimings(pub Vec<crate::runtime::NodeTiming>);

impl NodeTimings {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl PartialEq for NodeTimings {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl std::ops::Deref for NodeTimings {
    type Target = [crate::runtime::NodeTiming];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// The scored predictions behind the reports of an outcome, for every variant: one entry for the
/// validation rows of a variant that is not selected and one for its other rows. Never part of
/// the fingerprint.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FoldPredictions(pub Vec<crate::runtime::VariantValidationPredictions>);

/// Test rows without a prediction that a warning names; the outcome lists all of them.
const FAILED_ROWS_SHOWN: usize = 10;

/// The fields of an outcome whose times are not deterministic.
const UNSIGNED_OUTCOME_FIELDS: &[&str] = &["node_timings", "variant_records", "fold_searches"];

/// Self-fingerprint of a training outcome: its TCV1 preimage without the
/// fingerprint itself and without `node_timings`, `variant_records` and
/// `fold_searches`, whose times are not deterministic.
pub(crate) fn training_outcome_fingerprint(
    mut typed: crate::canonical::TypedCanonicalValue,
) -> std::result::Result<String, crate::canonical::Tcv1Error> {
    if let crate::canonical::TypedCanonicalValue::Object(entries) = &mut typed {
        entries.retain(|(key, _)| !UNSIGNED_OUTCOME_FIELDS.contains(&key.as_str()));
    }
    typed.fingerprint_without("outcome_fingerprint")
}

/// Host-owned resources and portable identifiers for one native training run.
///
/// The operation deliberately accepts controllers and data through the same
/// runtime abstractions as ordinary phase execution. It never invokes a
/// controller directly and never implements a second fold/node loop.
pub struct TrainingExecutionInput<'a> {
    pub request: &'a TrainingRequest,
    pub outcome_id: String,
    pub run_id: RunId,
    pub bundle_id: BundleId,
    pub controllers: &'a RuntimeControllerRegistry,
    pub data_provider: &'a dyn RuntimeDataProvider,
    pub relations: &'a crate::relation::Relations,
    /// The influence that the host declares. It must be the one that the run derives.
    pub training_influence: Option<&'a TrainingInfluenceManifest>,
    pub artifact_store: &'a mut InMemoryArtifactStore,
    pub warnings: Vec<String>,
    pub diagnostics: BTreeMap<String, serde_json::Value>,
}

// Keep these implementation sections in this module's privacy scope.
include!("training_runtime/native_hpo.rs");
include!("training_runtime/scheduler.rs");
include!("training_runtime/portable_refit.rs");
include!("training_runtime/execution.rs");
include!("training_runtime/admission.rs");
include!("training_runtime/selection.rs");
include!("training_runtime/outputs.rs");
include!("training_runtime/prediction_cache.rs");
include!("training_runtime/outcome.rs");
include!("training_runtime/bound_output.rs");
include!("training_runtime/parameter_patches.rs");
include!("training_runtime/replay_closure.rs");
include!("training_runtime/validation.rs");

#[cfg(test)]
mod replay_phase_tests {
    use super::{
        derive_replayable_phases_from_facts, ClosureReplayFacts, NodeReplayFacts,
        OofEdgeReplayFacts,
    };
    use crate::phase::Phase;
    use std::collections::BTreeSet;

    fn node(
        supported: &[Phase],
        requires_retained_state: bool,
        has_retained_artifact: bool,
    ) -> NodeReplayFacts {
        NodeReplayFacts {
            supported_phases: supported.iter().copied().collect::<BTreeSet<_>>(),
            requires_retained_state,
            has_retained_artifact,
        }
    }

    fn oof(
        has_bundle_requirement: bool,
        has_cache_record: bool,
        has_portable_payload: bool,
    ) -> OofEdgeReplayFacts {
        OofEdgeReplayFacts {
            has_bundle_requirement,
            has_cache_record,
            has_portable_payload,
        }
    }

    // Completed refit whose full closure supports both forward phases and whose
    // state-retaining nodes (`Stateful || EmitsArtifacts`) all have a retained
    // artifact exposes PREDICT then EXPLAIN in canonical order and never
    // re-advertises REFIT.
    #[test]
    fn completed_refit_full_support_matrix_predict_then_explain() {
        let facts = ClosureReplayFacts {
            nodes: vec![
                node(
                    &[Phase::FitCv, Phase::Refit, Phase::Predict, Phase::Explain],
                    true,
                    true,
                ),
                node(
                    &[Phase::FitCv, Phase::Refit, Phase::Predict, Phase::Explain],
                    true,
                    true,
                ),
            ],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(true, false, &facts),
            vec![Phase::Predict, Phase::Explain]
        );
    }

    // The current completed-refit fixture: every closure node supports
    // FIT_CV/REFIT/PREDICT but not EXPLAIN, so only PREDICT is honest.
    #[test]
    fn completed_refit_predict_only_when_explain_unsupported() {
        let facts = ClosureReplayFacts {
            nodes: vec![
                node(&[Phase::FitCv, Phase::Refit, Phase::Predict], true, true),
                // A train-only augmentation node emits no artifact, so it does not
                // require retained inference state and must not block PREDICT.
                node(&[Phase::FitCv, Phase::Refit, Phase::Predict], false, false),
            ],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(true, false, &facts),
            vec![Phase::Predict]
        );
    }

    // A downstream node supporting PREDICT cannot rescue an upstream required
    // node that does not support it: the whole closure must support the phase.
    #[test]
    fn upstream_node_missing_phase_blocks_whole_closure() {
        let facts = ClosureReplayFacts {
            nodes: vec![
                // downstream predictor supports PREDICT and EXPLAIN
                node(
                    &[Phase::FitCv, Phase::Refit, Phase::Predict, Phase::Explain],
                    true,
                    true,
                ),
                // upstream required transform supports neither
                node(&[Phase::FitCv, Phase::Refit], false, false),
            ],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(true, false, &facts),
            Vec::<Phase>::new()
        );
    }

    // A completed refit whose closure supports PREDICT but is missing the
    // retained artifact of a state-retaining node (here `requires_retained_state`)
    // has no honest replay mode: [] is the correct, preferable answer.
    #[test]
    fn completed_refit_missing_artifact_yields_empty() {
        let facts = ClosureReplayFacts {
            nodes: vec![node(
                &[Phase::FitCv, Phase::Refit, Phase::Predict],
                true,
                false,
            )],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(true, false, &facts),
            Vec::<Phase>::new()
        );
    }

    // No-refit outcome never advertises PREDICT/EXPLAIN even when supported, and
    // advertises REFIT only when every OOF dependency is fully self-contained
    // (exact bundle requirement + cache record + portable payload).
    #[test]
    fn no_refit_refit_requires_self_contained_oof_payload() {
        let supported = [Phase::FitCv, Phase::Refit, Phase::Predict, Phase::Explain];
        let backed = ClosureReplayFacts {
            nodes: vec![node(&supported, true, false), node(&supported, true, false)],
            oof_edges: vec![oof(true, true, true)],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(false, false, &backed),
            vec![Phase::Refit]
        );

        // Missing portable payload -> not self-contained -> [].
        let missing_payload = ClosureReplayFacts {
            nodes: vec![node(&supported, true, false), node(&supported, true, false)],
            oof_edges: vec![oof(true, true, false)],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(false, false, &missing_payload),
            Vec::<Phase>::new()
        );

        // Missing cache record -> [].
        let missing_record = ClosureReplayFacts {
            nodes: vec![node(&supported, true, false)],
            oof_edges: vec![oof(true, false, true)],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(false, false, &missing_record),
            Vec::<Phase>::new()
        );
    }

    // A no-refit outcome with no OOF edges is vacuously self-contained: REFIT can
    // re-fit from data alone, so REFIT is honest when every node supports it.
    #[test]
    fn no_refit_without_oof_edges_is_vacuously_refit() {
        let facts = ClosureReplayFacts {
            nodes: vec![node(
                &[Phase::FitCv, Phase::Refit, Phase::Predict],
                false,
                false,
            )],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(false, false, &facts),
            vec![Phase::Refit]
        );
    }

    // A no-refit closure that does not fully support REFIT yields [].
    #[test]
    fn no_refit_without_refit_support_yields_empty() {
        let facts = ClosureReplayFacts {
            nodes: vec![
                node(&[Phase::FitCv, Phase::Refit], false, false),
                node(&[Phase::FitCv, Phase::Predict], false, false),
            ],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(false, false, &facts),
            Vec::<Phase>::new()
        );
    }

    // A stateless `replay_required` operator (e.g. prospectr): it is neither
    // `stateful` nor an artifact emitter, so `requires_retained_state` is false
    // and it stays PREDICT-replayable with no retained artifact — the operation
    // simply replays its deterministic transform at inference time.
    #[test]
    fn stateless_replay_required_operator_without_artifact_stays_predict_replayable() {
        let facts = ClosureReplayFacts {
            nodes: vec![node(
                &[Phase::FitCv, Phase::Refit, Phase::Predict],
                false,
                false,
            )],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(true, false, &facts),
            vec![Phase::Predict]
        );
    }

    // A `stateful` (or artifact-emitting) node that has no retained artifact
    // carries no reloadable inference state, so PREDICT must not be advertised.
    #[test]
    fn stateful_non_emitter_without_artifact_cannot_advertise_predict() {
        let facts = ClosureReplayFacts {
            nodes: vec![node(
                &[Phase::FitCv, Phase::Refit, Phase::Predict],
                true,
                false,
            )],
            oof_edges: vec![],
        };
        assert_eq!(
            derive_replayable_phases_from_facts(true, false, &facts),
            Vec::<Phase>::new()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rescoring_accepts_rounding_but_rejects_changed_metrics_and_nonfinite_values() {
        let original = BTreeMap::from([("rmse".to_owned(), 0.5)]);
        for (value, expected) in [
            (0.5 + f64::EPSILON, true),
            (0.5001, false),
            (f64::NAN, false),
            (f64::INFINITY, false),
        ] {
            assert_eq!(
                metric_maps_match(&original, &BTreeMap::from([("rmse".into(), value)])),
                expected
            );
        }
        assert!(!metric_maps_match(
            &original,
            &BTreeMap::from([("mae".into(), 0.5)])
        ));
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    const REFIT_FIXTURE: &str =
        include_str!("../../../examples/fixtures/estimator/training_outcome_refit.v1.json");
    #[cfg(dag_ml_workspace_contract_fixtures)]
    const NO_REFIT_FIXTURE: &str =
        include_str!("../../../examples/fixtures/estimator/training_outcome_no_refit.v1.json");

    #[test]
    fn cv_ensemble_partition_truth_table_retains_validation_only() {
        for (partition, expected) in [
            (PredictionPartition::Validation, true),
            (PredictionPartition::Train, false),
            (PredictionPartition::Test, false),
            (PredictionPartition::Final, false),
        ] {
            assert_eq!(
                is_cv_ensemble_partition(&partition),
                expected,
                "unexpected CvEnsemble retention decision for {partition:?}"
            );
        }
    }

    #[test]
    fn refit_output_binding_retains_only_unfolded_final_blocks() {
        let fold = crate::ids::FoldId::new("fold:0").unwrap();
        assert!(is_bound_output_partition(
            true,
            &PredictionPartition::Final,
            None,
        ));
        assert!(!is_bound_output_partition(
            true,
            &PredictionPartition::Final,
            Some(&fold),
        ));
        for partition in [
            PredictionPartition::Train,
            PredictionPartition::Validation,
            PredictionPartition::Test,
        ] {
            assert!(!is_bound_output_partition(true, &partition, None));
        }
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn replay_outputs_refuse_training_only_artifact_and_cohort_markers() {
        let outcome = TrainingOutcome::from_json(REFIT_FIXTURE).unwrap();
        let mut output = outcome.outputs[0].clone();
        output.artifact_only = true;
        output.predictions.clear();
        output.observation_predictions.clear();
        output.aggregated_predictions.clear();
        assert!(output
            .validate(&outcome.effective_plan)
            .unwrap_err()
            .to_string()
            .contains("training-only REFIT scope"));
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn independent_w0_training_outcomes_parse_and_round_trip_fingerprint() {
        for fixture in [REFIT_FIXTURE, NO_REFIT_FIXTURE] {
            let outcome = TrainingOutcome::from_json(fixture).expect("valid W0 outcome");
            assert_eq!(
                outcome.compute_fingerprint().unwrap(),
                outcome.outcome_fingerprint
            );
            let serialized = serde_json::to_string(&outcome).unwrap();
            let reparsed = TrainingOutcome::from_json(&serialized).unwrap();
            assert_eq!(reparsed, outcome);
        }
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn strict_parser_rejects_tamper_and_unknown_field() {
        let mut tampered: serde_json::Value = serde_json::from_str(REFIT_FIXTURE).unwrap();
        tampered["warnings"] = serde_json::json!(["tampered"]);
        assert!(TrainingOutcome::from_json(&serde_json::to_string(&tampered).unwrap()).is_err());

        let mut unknown: serde_json::Value = serde_json::from_str(REFIT_FIXTURE).unwrap();
        unknown["unknown_field"] = serde_json::json!(true);
        assert!(TrainingOutcome::from_json(&serde_json::to_string(&unknown).unwrap()).is_err());
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn outcome_rejects_nested_runtime_handle_keys_defense_in_depth() {
        let mut outcome = TrainingOutcome::from_json(REFIT_FIXTURE).unwrap();
        outcome.diagnostics.insert(
            "nested".to_string(),
            serde_json::json!({"runtime_handle": "process-local"}),
        );
        outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
        let error = outcome.validate().unwrap_err();
        assert!(error.to_string().contains("runtime handles"), "{error}");
    }

    #[test]
    fn readers_name_the_version_before_decoding_the_record() {
        let json = r#"{"schema_version":1}"#;
        for (error, name, version) in [
            (
                TrainingOutcome::from_json(json).unwrap_err(),
                "training outcome",
                2,
            ),
            (
                crate::TrainingReplayOutcome::from_json(json).unwrap_err(),
                "training replay outcome",
                3,
            ),
            (
                crate::PortablePredictorPackage::from_json(json).unwrap_err(),
                "portable predictor package",
                2,
            ),
            (
                crate::InitialFullRefitPackage::from_json(json).unwrap_err(),
                "initial full-refit package",
                2,
            ),
            (
                crate::ExecutionBundle::from_json(json).unwrap_err(),
                "execution bundle",
                3,
            ),
        ] {
            assert!(
                error.to_string().contains(&format!(
                    "{name} uses unsupported schema_version 1, expected {version}"
                )),
                "{error}"
            );
        }
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn strict_parser_rejects_future_version_even_when_resigned() {
        let mut future: serde_json::Value = serde_json::from_str(REFIT_FIXTURE).unwrap();
        future["schema_version"] = serde_json::json!(TRAINING_OUTCOME_SCHEMA_VERSION + 1);
        let mut provisional: TrainingOutcome = serde_json::from_value(future.clone()).unwrap();
        provisional.outcome_fingerprint = provisional.compute_fingerprint().unwrap();
        future["outcome_fingerprint"] =
            serde_json::Value::String(provisional.outcome_fingerprint.clone());
        assert!(TrainingOutcome::from_json(&serde_json::to_string(&future).unwrap()).is_err());
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn select_lineage_is_portable_but_foreign_phase_is_rejected() {
        let mut outcome = TrainingOutcome::from_json(REFIT_FIXTURE).unwrap();
        let mut select = outcome.lineage[0].clone();
        select.record_id = LineageId::new("lineage:select:audit").unwrap();
        select.phase = Phase::Select;
        select.fold_id = None;
        select.input_lineage.clear();
        select.artifact_refs.clear();
        outcome.lineage.push(select.clone());
        outcome
            .lineage
            .sort_by(|left, right| left.record_id.cmp(&right.record_id));
        outcome.outcome_fingerprint = zero_fingerprint();
        outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
        outcome.validate().unwrap();

        let added = outcome
            .lineage
            .iter_mut()
            .find(|record| record.record_id.as_str() == "lineage:select:audit")
            .unwrap();
        added.phase = Phase::Predict;
        added.record_id = LineageId::new("lineage:predict:foreign").unwrap();
        outcome
            .lineage
            .sort_by(|left, right| left.record_id.cmp(&right.record_id));
        outcome.outcome_fingerprint = zero_fingerprint();
        outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
        assert!(outcome.validate().is_err());
    }

    #[test]
    fn every_data_identity_must_bind_the_global_relation() {
        let relation = "a".repeat(64);
        let identity = |key: &str, relation_fingerprint: String| TrainingDataIdentity {
            requirement_key: key.to_string(),
            schema_fingerprint: "b".repeat(64),
            plan_fingerprint: "c".repeat(64),
            relation_fingerprint,
            data_content_fingerprint: "d".repeat(64),
            target_content_fingerprint: "e".repeat(64),
            identity_fingerprint: "f".repeat(64),
        };
        let identities = vec![
            identity("model:a.x", relation.clone()),
            identity("model:b.x", "9".repeat(64)),
        ];
        assert!(validate_all_identity_relations(&identities, &relation).is_err());
        let identities = vec![
            identity("model:a.x", relation.clone()),
            identity("model:b.x", relation.clone()),
        ];
        validate_all_identity_relations(&identities, &relation).unwrap();
    }

    fn report(producer: &str, level: PredictionLevel) -> crate::metrics::RegressionMetricReport {
        crate::metrics::RegressionMetricReport {
            metric_profile: None,
            undefined_metrics: BTreeMap::new(),
            target_domain: None,
            prediction_id: Some(format!("prediction:{producer}")),
            producer_node: NodeId::new(producer).unwrap(),
            producer_port: None,
            variant_id: Some(VariantId::new("variant:test").unwrap()),
            variant_label: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(crate::ids::FoldId::new("avg").unwrap()),
            level,
            grouping_key: None,
            row_count: 2,
            target_width: 1,
            target_names: vec!["y".to_string()],
            metrics: BTreeMap::from([("rmse".to_string(), 0.1)]),
        }
    }

    #[test]
    fn native_study_reconstruction_still_rejects_divergent_selected_oof_scores() {
        let expected = [report("model:target", PredictionLevel::Sample)];
        let variant = expected[0].variant_id.as_ref().unwrap();
        let mut actual = expected.clone();
        actual[0].variant_id = None;
        let kinds = crate::runtime::TrainingScoreKinds::default();
        validate_selected_rerun_reports(&expected, &actual, variant, &kinds).unwrap();
        actual[0].metrics.insert("rmse".to_string(), 1.0);
        let err = validate_selected_rerun_reports(&expected, &actual, variant, &kinds).unwrap_err();
        assert!(err.to_string().contains("rerun diverged"));
    }

    #[test]
    fn auxiliary_report_levels_do_not_override_selection_target_level() {
        let reports = vec![
            report("model:target", PredictionLevel::Sample),
            report("model:target", PredictionLevel::Group),
            report("model:aux", PredictionLevel::Group),
        ];
        validate_selection_report_levels(
            &reports,
            &NodeId::new("model:target").unwrap(),
            &None,
            PredictionLevel::Sample,
        )
        .unwrap();
        assert!(validate_selection_report_levels(
            &reports,
            &NodeId::new("model:target").unwrap(),
            &None,
            PredictionLevel::Target,
        )
        .is_err());
    }
}
