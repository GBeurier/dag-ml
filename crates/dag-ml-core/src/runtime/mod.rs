//! Runtime execution: schedulers, controllers, stores, OOF/merge logic.
//!
//! Split from the former monolithic `runtime.rs` into cohesive submodules
//! (pure refactor — code moved verbatim). `mod.rs` owns the run context,
//! the controller registry, the custom-aggregation dispatch entry points,
//! native variant selection, and re-exports the full runtime surface so
//! `pub use runtime::*` in `lib.rs` resolves identically.

pub(crate) use std::cell::RefCell;
pub(crate) use std::collections::{BTreeMap, BTreeSet};
pub(crate) use std::fs;
pub(crate) use std::io::Read;
pub(crate) use std::path::{Path, PathBuf};

pub(crate) use dag_ml_data_core::{NameHashSet, NameMap};
pub(crate) use serde::{Deserialize, Serialize};
pub(crate) use sha2::{Digest, Sha256};

pub(crate) use crate::aggregation::{
    aggregate_observation_predictions, aggregate_sample_predictions_by_unit,
    reduce_predictions_across_branches, reduce_proba_mean_across_branches,
    AggregatedPredictionBlock, AggregationControllerInput, AggregationControllerOutput,
    AggregationControllerResult, AggregationControllerTask, ObservationPredictionBlock,
    PredictionUnitId,
};
pub(crate) use crate::bundle::{
    build_aggregated_prediction_cache_payload, build_prediction_cache_payload,
    bundle_prediction_requirement_key, validate_prediction_cache_payload_matches_record,
    BundlePredictionCachePayload, BundlePredictionCachePayloadSet, BundlePredictionCacheRecord,
    BundlePredictionRequirement, ExecutionBundle, RefitArtifactRecord, ReplayPhaseRequest,
};
pub(crate) use crate::campaign::stable_json_fingerprint;
pub(crate) use crate::controller::{capabilities_support_fit_influence, ControllerCapability};
pub(crate) use crate::criteria::{EarlyStoppingRecord, LossExecutionAttestation};
pub(crate) use crate::data::{
    data_binding_requirement_key, DataBinding, DataRequestPartition, ExternalDataPlanEnvelope,
    RepresentationCompatibilityReport, RepresentationPlan, RepresentationReplayManifest,
};
pub(crate) use crate::error::{DagMlError, Result};
pub(crate) use crate::fold::{FoldAssignment, FoldPartitionMode, FoldSet, FoldTrainExclusion};
pub(crate) use crate::generation::{
    enumerate_variants, GenerationChoice, GenerationConstraints, GenerationSpec,
    GenerationStrategy, OperatorVariantModel, VariantPlan,
};
pub(crate) use crate::graph::{EdgeSpec, NodeKind, NodeSpec, PortKind};
pub(crate) use crate::ids::{
    ArtifactId, BranchId, BundleId, ControllerId, FoldId, LineageId, NodeId, RunId, SampleId,
    VariantId,
};
#[cfg(test)]
pub(crate) use crate::metrics::cross_fold_validation_reports;
pub(crate) use crate::metrics::{
    cross_fold_ensemble_reports, reassemble_merge_targets, score_regression_prediction_block,
    Criterion, FailedVariant, HostMetric, OofAverageBlock, RegressionMetricKind,
    RegressionMetricReport, RegressionTargetBlock, RegressionTargetRecord, ScoreSet, ScoredRows,
    Scoring, Undefined, SCORE_SET_SCHEMA_VERSION,
};
pub(crate) use crate::oof::{
    PredictionBlock, PredictionPartition, StackingOofRefitContract, StackingOofRefitDecision,
    StackingOofRefitPolicy,
};
pub(crate) use crate::phase::Phase;
pub(crate) use crate::plan::{CampaignSpec, ExecutionPlan, NodePlan, Pruning};
pub(crate) use crate::policy::{
    AggregationPolicy, FitInfluencePolicy, PredictionLevel, ShapeDelta, ShapeDeltaKind,
};
pub(crate) use crate::relation::Relations;
pub(crate) use crate::rng::SeedContext;
pub(crate) use crate::selection::{
    select_candidate, CandidateScore, SelectionDecision, SelectionMetric, SelectionPolicy,
};
pub(crate) use crate::state_bytes::StateBytes;
pub(crate) use crate::training::TrainingResourceLimits;
pub(crate) use crate::Matrix;

mod artifact;
mod cv_score;
mod data_provider_bootstrap;
mod dataview;
mod experimental_units;
mod fold_models;
mod fold_search;
mod grid_search;
mod host_hpo;
mod host_hpo_structural;
mod interval_objective;
mod merge;
pub(crate) use merge::class_id_of_distribution;
mod oof;
mod prediction_store;
mod run_checkpoint;
mod run_progress;
mod run_units;
mod scheduler;
mod scoring;
mod single_holdout;
mod stacking;
mod stacking_features;
mod structure_search;
mod task;
mod unit_features;

pub use artifact::*;
pub use cv_score::CV_SCORE;
pub(crate) use cv_score::*;
pub use data_provider_bootstrap::*;
pub use dataview::*;
pub use experimental_units::equal_unit_weights;
pub(crate) use experimental_units::*;
pub use fold_models::ALL_FOLD_MODELS;
pub(crate) use fold_models::*;
pub(crate) use fold_search::{only_variant, FoldSearcher, FoldSearches};
pub use fold_search::{FoldSearch, KeptTrials, ScopeHost, ScopeOptimizer};
pub use host_hpo::*;
pub use host_hpo_structural::*;
pub use interval_objective::{IntervalMetric, IntervalObjective};
pub(crate) use merge::*;
pub use oof::*;
pub use prediction_store::*;
pub use run_checkpoint::RunCheckpoint;
pub(crate) use run_progress::Observer;
pub use run_progress::{observe_tasks, RunListener, TaskEvent};
pub(crate) use run_units::*;
pub use run_units::{TrainingSupport, WorkerSetup};
pub use scheduler::*;
pub(crate) use scoring::*;
pub use scoring::{aggregate_scored_sample_block, finalize_variant_scores};
pub use single_holdout::*;
pub(crate) use stacking::*;
pub use stacking::{
    nested_stacking_campaign_plans, NestedStackingCampaignPlan, NestedStackingOuterScope,
};
pub use stacking_features::*;
pub use structure_search::*;
pub use task::*;
pub(crate) use unit_features::one_prediction_per_unit;

pub struct BundleReplayExecution<'a> {
    pub plan: &'a ExecutionPlan,
    pub bundle: &'a ExecutionBundle,
    pub replay_request: &'a ReplayPhaseRequest,
    pub prediction_cache_store: Option<&'a dyn RuntimePredictionCacheStore>,
    pub controllers: &'a RuntimeControllerRegistry,
    pub data_provider: &'a dyn RuntimeDataProvider,
    pub artifact_store: &'a dyn RuntimeArtifactStore,
    pub data_envelopes: &'a BTreeMap<String, ExternalDataPlanEnvelope>,
}

#[derive(Default)]
pub struct RuntimeControllerRegistry {
    controllers: BTreeMap<ControllerId, Box<dyn RuntimeController>>,
    metrics: Vec<std::sync::Arc<dyn HostMetric>>,
}

impl RuntimeControllerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, controller: Box<dyn RuntimeController>) -> Result<()> {
        let id = controller.controller_id().clone();
        if self.controllers.insert(id.clone(), controller).is_some() {
            return Err(DagMlError::RuntimeValidation(format!(
                "duplicate runtime controller `{id}`"
            )));
        }
        Ok(())
    }

    pub fn get(&self, controller_id: &ControllerId) -> Option<&dyn RuntimeController> {
        self.controllers.get(controller_id).map(Box::as_ref)
    }

    /// Give a metric that a recipe can name to select a model, a refit or the values of a search.
    pub fn register_metric(&mut self, metric: std::sync::Arc<dyn HostMetric>) -> Result<()> {
        let name = metric.name();
        let known = crate::metrics::describe_score_metric(name).is_some();
        if known || self.metrics.iter().any(|one| one.name() == name) {
            return Err(DagMlError::RuntimeValidation(format!(
                "the metric `{name}` already exists: give yours another name"
            )));
        }
        // A report names the score of one target `metric:target`.
        if name.trim().is_empty() || name.contains(':') {
            return Err(DagMlError::RuntimeValidation(format!(
                "`{name}` cannot name a metric: use a name without `:`"
            )));
        }
        self.metrics.push(metric);
        Ok(())
    }

    /// The metric that a selection names.
    pub fn criterion(&self, metric: &SelectionMetric) -> Result<Criterion> {
        metric.resolve(&self.metrics)
    }

    /// The metric of this name.
    pub(crate) fn metric(&self, name: &str) -> Result<Criterion> {
        Criterion::named(name, &self.metrics)
    }
}

pub fn dispatch_custom_observation_aggregation(
    plan: &ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    task_id: impl Into<String>,
    block: ObservationPredictionBlock,
    relations: Relations,
    policy: AggregationPolicy,
    requested_sample_order: Vec<SampleId>,
) -> Result<PredictionBlock> {
    let controller_id = custom_aggregation_controller_id(&policy)?;
    ensure_aggregation_controller_capability(plan, controller_id)?;
    let task = AggregationControllerTask {
        schema_version: crate::aggregation::AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION,
        task_id: task_id.into(),
        controller_id: controller_id.clone(),
        policy,
        reduction_plan: None,
        input: AggregationControllerInput::ObservationToSample {
            block,
            relations,
            requested_sample_order,
        },
    };
    let result = dispatch_custom_aggregation_task(controllers, &task)?;
    match result.output {
        AggregationControllerOutput::Sample { block } => Ok(block),
        AggregationControllerOutput::Unit { .. } => Err(DagMlError::RuntimeValidation(format!(
            "aggregation controller task `{}` returned unit output for observation input",
            task.task_id
        ))),
    }
}

pub fn dispatch_custom_sample_aggregation(
    plan: &ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    task_id: impl Into<String>,
    block: PredictionBlock,
    relations: Relations,
    policy: AggregationPolicy,
    requested_unit_order: Vec<PredictionUnitId>,
) -> Result<AggregatedPredictionBlock> {
    let controller_id = custom_aggregation_controller_id(&policy)?;
    ensure_aggregation_controller_capability(plan, controller_id)?;
    let task = AggregationControllerTask {
        schema_version: crate::aggregation::AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION,
        task_id: task_id.into(),
        controller_id: controller_id.clone(),
        policy,
        reduction_plan: None,
        input: AggregationControllerInput::SampleToUnit {
            block,
            relations,
            requested_unit_order,
        },
    };
    let result = dispatch_custom_aggregation_task(controllers, &task)?;
    match result.output {
        AggregationControllerOutput::Unit { block } => Ok(block),
        AggregationControllerOutput::Sample { .. } => Err(DagMlError::RuntimeValidation(format!(
            "aggregation controller task `{}` returned sample output for sample input",
            task.task_id
        ))),
    }
}

pub fn dispatch_custom_aggregation_task(
    controllers: &RuntimeControllerRegistry,
    task: &AggregationControllerTask,
) -> Result<AggregationControllerResult> {
    task.validate()?;
    let controller = controllers.get(&task.controller_id).ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "aggregation runtime controller `{}` is not registered",
            task.controller_id
        ))
    })?;
    let result = controller.invoke_aggregation(task)?;
    result.validate_for_task(task)?;
    Ok(result)
}

pub(crate) fn custom_aggregation_controller_id(
    policy: &AggregationPolicy,
) -> Result<&ControllerId> {
    policy.validate()?;
    policy
        .custom_controller
        .as_ref()
        .map(|controller| &controller.controller_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "custom aggregation dispatch requires a custom_controller policy".to_string(),
            )
        })
}

pub(crate) fn ensure_aggregation_controller_capability(
    plan: &ExecutionPlan,
    controller_id: &ControllerId,
) -> Result<()> {
    let manifest = plan
        .controller_manifests
        .get(controller_id)
        .ok_or_else(|| {
            DagMlError::Planning(format!(
                "missing aggregation controller manifest `{controller_id}`"
            ))
        })?;
    if !manifest
        .capabilities
        .contains(&ControllerCapability::AggregatesPredictions)
    {
        return Err(DagMlError::Planning(format!(
            "aggregation controller `{controller_id}` must declare aggregates_predictions"
        )));
    }
    Ok(())
}

type ControllerResources =
    BTreeMap<ControllerId, std::sync::Arc<dyn std::fmt::Debug + Send + Sync>>;

#[derive(Clone, Debug)]
pub struct RunContext {
    /// Bound output kinds for fold reduction and report retention. Class
    /// decisions never enter a numerical scoring family.
    pub(crate) training_score_kinds: TrainingScoreKinds,
    /// The fold that gives its fitted model to the final fit of each such node.
    pub(crate) warm_start_folds: BTreeMap<NodeId, FoldId>,
    /// The parameters that the search of a model chose for each fold that fits it.
    searched: BTreeMap<(NodeId, FoldId), BTreeMap<String, serde_json::Value>>,
    /// What becomes of the models of the folds that a stack reads for new rows.
    pub(crate) fold_models: FoldModels,
    pub(crate) target_domain_policy: Option<crate::target_domain::TargetDomainPolicy>,
    pub(crate) target_domain_folds: BTreeSet<FoldId>,
    executed_variants: BTreeSet<VariantId>,
    pub(crate) run_resources: BTreeMap<Option<VariantId>, ControllerResources>,
    pub run_id: RunId,
    pub root_seed: Option<u64>,
    pub variant_id: Option<VariantId>,
    /// Training-wide resource declaration forwarded unchanged to every host task.
    pub resource_limits: Option<TrainingResourceLimits>,
    pub prediction_store: InMemoryPredictionStore,
    pub aggregated_prediction_store: InMemoryAggregatedPredictionStore,
    pub lineage: InMemoryLineageRecorder,
    /// Native per-fold/per-partition score reports collected during the run (when the host emits
    /// `regression_targets`).
    pub score_collector: Vec<RegressionMetricReport>,
    /// Training scores imported from an execution bundle for deterministic
    /// weighted stacking during a fresh PREDICT replay.
    pub(crate) stacking_weight_scores: Vec<RegressionMetricReport>,
    /// The same for a stack that ranks its models on other folds.
    pub(crate) stack_choices: BTreeMap<NodeId, Vec<RegressionMetricReport>>,
    /// The folds whose scores chose or weighed the models of each stack, in each of its fits.
    pub(crate) ranking_folds: BTreeMap<StackFit, BTreeSet<FoldId>>,
    /// Per-fold `y_true` records, kept so cross-fold ensembles (the OOF average) can be scored.
    pub regression_target_records: Vec<RegressionTargetRecord>,
    /// Class probability evidence, retained for class-aligned CV test ensembles.
    pub classification_probability_blocks: Vec<ClassificationProbabilityBlock>,
    /// The per-sample cross-fold OOF average blocks (+ `y_true`) collected alongside the scalar OOF
    /// average reports — one per scored producer. Surfaced so the host can fill the `(validation, avg)`
    /// row's per-sample y_pred; populated by `collect_cross_fold_validation_scores`, empty otherwise.
    pub oof_average_blocks: Vec<OofAverageBlock>,
    /// Fold-estimator held-out test averages, kept distinct from OOF validation averages.
    pub test_ensemble_blocks: Vec<OofAverageBlock>,
    /// The part of each fold in the `w_avg` predictions of the blocks above.
    pub fold_weights: Vec<crate::metrics::FoldWeights>,
    /// Descriptive in-sample CV fold ensembles; never selection evidence.
    pub train_ensemble_blocks: Vec<OofAverageBlock>,
    /// Declarative per-producer aggregation contracts that are applied only after every
    /// validation fold has contributed its raw sample-level OOF block.  This is deliberately
    /// separate from the per-task aggregation path: a semantic unit may span CV folds, so
    /// reducing it inside one fold would change the experiment being scored.
    pub(crate) global_oof_aggregation: BTreeMap<NodeId, GlobalOofAggregationSpec>,
    /// When nested stacking retains child-fold evidence in this shared context,
    /// only the listed parent folds are report-grade CV evidence.  Child OOF is
    /// still available to the scheduler/meta learner, but can never enter
    /// selection or cross-fold score aggregation.
    pub(crate) validation_scoring_fold_ids: Option<BTreeSet<FoldId>>,
    /// A `holdout_train` REFIT scope and a training request of one fold score
    /// that fold as the validation score; every other plan needs two folds.
    pub(crate) holdout_scoring: bool,
    /// The cross-validation that each fold is a part of, when folds hold a row out several times.
    pub(crate) cv_repetitions: BTreeMap<FoldId, u32>,
    /// Wall-clock controller call durations, in execution order. Never part of
    /// a fingerprint, lineage or content digest.
    pub(crate) node_timings: Vec<NodeTiming>,
    /// The test rows that a node could not compute, with the first node and its reason.
    pub(crate) rows_without_prediction: BTreeMap<SampleId, String>,
    /// The training rows that the models of the groups cannot predict.
    pub(crate) unpredicted: std::sync::Arc<crate::dsl::UnpredictedRows>,
    /// Deployment order frozen from the inner validation reports at the CV boundary.
    pub(crate) mixed_columns: BTreeMap<VariantId, BTreeMap<NodeId, Vec<NodeId>>>,
    /// The rows of a replay whose merge joins the models of the groups, as requested.
    pub(crate) request_order: Vec<SampleId>,
    /// Calibrated residual weights, keyed by the variant and evaluation fold.
    /// `None` fold is the full-training refit weight.
    pub(crate) residual_gates:
        BTreeMap<(Option<VariantId>, Option<FoldId>), crate::residual::ResidualGateResult>,
    /// Data steps whose inputs and parameters stay fixed across the trials of this search.
    pub(crate) shared_trial_nodes: BTreeSet<NodeId>,
    /// Opaque data-edge results retained by scheduler scope for nested learners and trials.
    pub(crate) data_output_cache: BTreeMap<DataOutputScopeKey, CachedDataOutput>,
    /// Explicitly selected terminal Data ports per model node. Only an initial
    /// full-refit capture or replay selects them; every other run requests none,
    /// so an unselected port is never computed or retained by a controller.
    pub(crate) terminal_data_outputs: BTreeMap<NodeId, Vec<String>>,
    /// Explicitly selected terminal procedures per model node, with the same
    /// selection rule as `terminal_data_outputs`.
    pub(crate) terminal_procedures:
        BTreeMap<NodeId, Vec<crate::terminal_procedure::TerminalProcedureRequest>>,
    /// Whether the controllers compute the tasks of this context or a unit did it before.
    pub(crate) calls: Calls,
    pub(crate) observer: Option<Observer>,
    /// Whether the folds of this context are those of the cross-validation that `observer` counts.
    pub(crate) counts_folds: bool,
}

pub(crate) type DataOutputScopeKey = (NodeId, Phase, Option<VariantId>, Option<FoldId>, String);

#[derive(Clone, Debug)]
pub(crate) struct CachedDataOutput {
    pub(crate) handles: BTreeMap<String, HandleRef>,
    pub(crate) views: BTreeMap<String, DataProviderViewSpec>,
    pub(crate) lineage_id: LineageId,
}

#[derive(Clone, Debug)]
pub(crate) struct GlobalOofAggregationSpec {
    pub(crate) class_labels: Option<Vec<f64>>,
    /// See [`TrainingScoreKinds::further`].
    pub(crate) further: Scoring,
    pub(crate) policy: AggregationPolicy,
    pub(crate) relations: Relations,
}

/// Monotonic in-process duration of one controller call for one node in one
/// phase, variant and fold. Diagnostic only: excluded from every fingerprint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeTiming {
    pub node_id: NodeId,
    pub phase: Phase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_id: Option<VariantId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_id: Option<FoldId>,
    /// DAG-ML's monotonic clock around the whole controller call.
    pub elapsed_ns: u64,
    /// The controller's own clock around the operator alone, when reported
    /// ([`NodeResult::operator_elapsed_ns`]); compare implementations on this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator_elapsed_ns: Option<u64>,
}

impl NodeTiming {
    pub(crate) fn new(
        task: &NodeTask,
        elapsed: std::time::Duration,
        operator_elapsed_ns: Option<u64>,
    ) -> Self {
        Self {
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            variant_id: task.variant_id.clone(),
            fold_id: task.fold_id.clone(),
            elapsed_ns: duration_ns(elapsed),
            operator_elapsed_ns,
        }
    }
}

/// Monotonic stopwatch around one controller call. A target without a
/// monotonic clock (`wasm32-unknown-unknown`) records no timing; its host
/// times the call itself.
pub(crate) struct CallClock(
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))] std::time::Instant,
);

impl CallClock {
    pub(crate) fn start() -> Self {
        Self(
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            std::time::Instant::now(),
        )
    }

    pub(crate) fn elapsed(&self) -> Option<std::time::Duration> {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        return Some(self.0.elapsed());
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        None
    }
}

/// Saturating nanosecond count of a monotonic duration.
pub fn duration_ns(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

impl RunContext {
    /// Controller call durations recorded so far, in execution order.
    pub fn node_timings(&self) -> &[NodeTiming] {
        &self.node_timings
    }

    /// Persist the exact deployment producers without re-ranking during replay.
    pub fn mixed_columns(&self) -> &BTreeMap<VariantId, BTreeMap<NodeId, Vec<NodeId>>> {
        &self.mixed_columns
    }

    /// Return calibrated gates, including the full-training (foldless) gate
    /// needed by portable bundle replay and host archive export.
    pub fn residual_gate_records(&self) -> Vec<crate::residual::ResidualGateRecord> {
        self.residual_gates
            .iter()
            .map(
                |((variant_id, fold_id), result)| crate::residual::ResidualGateRecord {
                    variant_id: variant_id.clone(),
                    fold_id: fold_id.clone(),
                    gate: result.gate,
                    rli: result.rli,
                },
            )
            .collect()
    }

    /// Restore calibrated full-training gates from an attested execution
    /// bundle before a fresh replay context evaluates its fusion node.
    pub fn import_residual_gate_records(&mut self, value: &serde_json::Value) -> Result<()> {
        let records: Vec<crate::residual::ResidualGateRecord> =
            serde_json::from_value(value.clone()).map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "bundle has invalid residual gate records: {error}"
                ))
            })?;
        for record in records {
            if !record.gate.is_finite()
                || !(0.0..=1.0).contains(&record.gate)
                || !record.rli.is_finite()
            {
                return Err(DagMlError::RuntimeValidation(
                    "bundle has non-finite or out-of-range automatic residual gate".to_string(),
                ));
            }
            let key = (record.variant_id, record.fold_id);
            let calibrated = crate::residual::ResidualGateResult {
                gate: record.gate,
                rli: record.rli,
            };
            if self
                .residual_gates
                .get(&key)
                .is_some_and(|existing| existing != &calibrated)
            {
                return Err(DagMlError::RuntimeValidation(
                    "bundle contradicts an existing residual gate scope".to_string(),
                ));
            }
            self.residual_gates.insert(key, calibrated);
        }
        Ok(())
    }

    pub(crate) fn retain_controller_resources(
        &mut self,
        controllers: &RuntimeControllerRegistry,
        variant_id: Option<&VariantId>,
    ) -> Result<()> {
        let resources = self.run_resources.entry(variant_id.cloned()).or_default();
        for (id, controller) in &controllers.controllers {
            if !resources.contains_key(id) {
                if let Some(resource) = controller.retain_run_resources(&self.run_id, variant_id)? {
                    resources.insert(id.clone(), resource);
                }
            }
        }
        Ok(())
    }

    fn record_variant_scope(&mut self, variant_id: Option<&VariantId>) {
        if let Some(id) = variant_id {
            self.executed_variants.insert(id.clone());
        }
    }

    fn validate_ensemble_variant_scope(&self) -> Result<()> {
        if self.executed_variants.len() > 1 {
            return Err(DagMlError::RuntimeValidation(
                "cross-fold ensembles require one variant per run context".into(),
            ));
        }
        Ok(())
    }

    /// [`NodeTask::warm_start_fold`] of the task of `node` in this phase and fold.
    pub(crate) fn warm_start_fold(
        &self,
        node: &NodeId,
        phase: Phase,
        fold: Option<&FoldId>,
    ) -> Option<FoldId> {
        let source = self.warm_start_folds.get(node)?;
        let concerned = match phase {
            Phase::FitCv => fold == Some(source),
            Phase::Refit => fold.is_none(),
            _ => false,
        };
        concerned.then(|| source.clone())
    }

    /// Fit the folds with the winners of these searches.
    pub(crate) fn use_searches<'a>(&mut self, searches: impl IntoIterator<Item = &'a FoldSearch>) {
        let of_folds = searches.into_iter().filter_map(|search| {
            let fold = search.fold_id.clone()?;
            Some(((search.node_id.clone(), fold), search.params.clone()))
        });
        self.searched.extend(of_folds);
    }

    /// `plan` with the searched parameters of this fold, for the nodes that `runs` accepts.
    /// None without a search.
    fn plan_of_fold(
        &self,
        plan: &ExecutionPlan,
        fold: &FoldId,
        runs: impl Fn(&NodeId) -> bool,
    ) -> Result<Option<ExecutionPlan>> {
        let nodes = self.searched.keys().map(|(node, _)| node);
        let nodes = nodes.filter(|node| plan.node_plans.contains_key(node) && runs(node));
        let nodes = nodes.collect::<BTreeSet<_>>();
        if nodes.is_empty() {
            return Ok(None);
        }
        let mut plan = plan.clone();
        for id in nodes {
            let params = self.searched.get(&(id.clone(), fold.clone()));
            let params = params.ok_or_else(|| {
                DagMlError::RuntimeValidation(format!("`{id}` has no search for fold `{fold}`"))
            })?;
            let node = plan.node_plans.get_mut(id).expect("filtered above");
            node.params.extend(params.clone());
            node.params_fingerprint = stable_json_fingerprint(&node.params)?;
        }
        Ok(Some(plan))
    }

    pub fn new(run_id: RunId, root_seed: Option<u64>) -> Self {
        Self {
            training_score_kinds: TrainingScoreKinds::default(),
            warm_start_folds: BTreeMap::new(),
            searched: BTreeMap::new(),
            fold_models: FoldModels::Dropped,
            executed_variants: BTreeSet::new(),
            target_domain_policy: None,
            target_domain_folds: BTreeSet::new(),
            run_resources: BTreeMap::new(),
            run_id,
            root_seed,
            variant_id: None,
            resource_limits: None,
            prediction_store: InMemoryPredictionStore::new(),
            aggregated_prediction_store: InMemoryAggregatedPredictionStore::new(),
            lineage: InMemoryLineageRecorder::new(),
            score_collector: Vec::new(),
            stacking_weight_scores: Vec::new(),
            stack_choices: BTreeMap::new(),
            ranking_folds: BTreeMap::new(),
            regression_target_records: Vec::new(),
            classification_probability_blocks: Vec::new(),
            oof_average_blocks: Vec::new(),
            test_ensemble_blocks: Vec::new(),
            fold_weights: Vec::new(),
            train_ensemble_blocks: Vec::new(),
            global_oof_aggregation: BTreeMap::new(),
            validation_scoring_fold_ids: None,
            holdout_scoring: false,
            cv_repetitions: BTreeMap::new(),
            node_timings: Vec::new(),
            rows_without_prediction: BTreeMap::new(),
            unpredicted: Default::default(),
            mixed_columns: BTreeMap::new(),
            request_order: Vec::new(),
            residual_gates: BTreeMap::new(),
            shared_trial_nodes: BTreeSet::new(),
            data_output_cache: BTreeMap::new(),
            terminal_data_outputs: BTreeMap::new(),
            terminal_procedures: BTreeMap::new(),
            calls: Calls::default(),
            observer: Observer::current(),
            counts_folds: false,
        }
    }

    /// Bind the relation-attested aggregation policies needed for global OOF scoring before the
    /// caller executes `FIT_CV`.  The provider remains the authority for relations; this method
    /// only records a validated, immutable snapshot in the run context so finalisation cannot
    /// silently use a different grouping from execution.
    pub(crate) fn configure_global_oof_aggregation(
        &mut self,
        plan: &ExecutionPlan,
        data_provider: &dyn RuntimeDataProvider,
    ) -> Result<()> {
        self.training_score_kinds
            .bind_classification_report(&plan.graph_plan.graph)?;
        self.target_domain_policy = crate::target_domain::TargetDomainPolicy::from_metadata(
            &plan.graph_plan.graph.metadata,
        )?;
        self.target_domain_folds = plan
            .fold_set
            .as_ref()
            .map(|set| set.folds.iter().map(|fold| fold.fold_id.clone()).collect())
            .unwrap_or_default();
        self.global_oof_aggregation = global_oof_aggregation_specs(plan, data_provider)?;
        for spec in self.global_oof_aggregation.values_mut() {
            spec.further = self.training_score_kinds.further.clone();
        }
        self.holdout_scoring = plan
            .campaign
            .split_invocation
            .as_ref()
            .is_some_and(|split| split.refit_scope == crate::plan::RefitScope::HoldoutTrain);
        self.read_repetitions(plan);
        Ok(())
    }

    /// Finalize a CV campaign with one selection metric for all scored producers.
    /// Use the same validation reduction as variant selection. In particular,
    /// repeated hard class predictions vote by sample identity before scoring.
    /// Training and test reports remain separate from the selection evidence.
    pub fn collect_cv_refit_scores(
        &mut self,
        partition_mode: FoldPartitionMode,
        selection_metric: RegressionMetricKind,
    ) -> Result<()> {
        let nodes = self.class_producers(&selection_metric.into(), None);
        self.collect_cross_fold_validation_scores_scoped(partition_mode, &nodes)?;
        self.collect_refit_scores(selection_metric)
    }

    /// Complete a run whose validation scores were already collected for selection.
    pub fn collect_refit_scores(&mut self, selection_metric: RegressionMetricKind) -> Result<()> {
        self.collect_cross_fold_train_scores(&selection_metric.into())?;
        self.collect_cross_fold_test_scores(&selection_metric.into())
    }

    /// Score the cross-fold OOF average from the collected per-fold validation predictions + targets
    /// and append the reports (one per producer, `fold_id = "avg"`) to the score collector, plus —
    /// additively — the per-sample OOF average block + `y_true` each report was computed from to
    /// [`oof_average_blocks`](Self::oof_average_blocks) (so the host can fill the `(validation, avg)`
    /// row's per-sample y_pred). Call after FIT_CV; a no-op when nothing was scored or no producer has
    /// more than one fold. When folds hold a row out several times, the report `fold_id = "cv"` of
    /// each producer has the score that ranks models.
    ///
    /// `partition_mode` is the campaign's [`FoldPartitionMode`]: `Partition` (KFold) requires a unique
    /// per-producer OOF set, while `Resampled` (ShuffleSplit / repeated CV) permits a sample to be
    /// validated in multiple folds (averaged when scored). Pass the plan's
    /// [`fold_set`](ExecutionPlan::fold_set) mode (default `Partition` when there is no fold set).
    pub fn collect_cross_fold_validation_scores(
        &mut self,
        partition_mode: FoldPartitionMode,
    ) -> Result<()> {
        self.collect_cross_fold_validation_scores_scoped(partition_mode, &BTreeSet::new())
    }

    pub(crate) fn collect_cross_fold_validation_scores_for_target(
        &mut self,
        plan: &ExecutionPlan,
        metric: &Criterion,
        producer: Option<&NodeId>,
    ) -> Result<()> {
        self.read_repetitions(plan);
        let nodes = self.class_producers(metric, producer);
        self.collect_cross_fold_validation_scores_scoped(plan_oof_partition_mode(plan), &nodes)
    }

    /// The nodes that predict classes, when the metric scores classes.
    fn class_producers(&self, metric: &Criterion, producer: Option<&NodeId>) -> BTreeSet<NodeId> {
        let classification = metric.native().is_some_and(|own| !own.is_regression());
        if classification {
            match producer {
                Some(node) => BTreeSet::from([node.clone()]),
                None => self
                    .prediction_store
                    .blocks()
                    .iter()
                    .map(|block| block.producer_node.clone())
                    .collect(),
            }
        } else {
            BTreeSet::new()
        }
    }

    fn collect_cross_fold_validation_scores_scoped(
        &mut self,
        partition_mode: FoldPartitionMode,
        classification_producers: &BTreeSet<NodeId>,
    ) -> Result<()> {
        self.validate_ensemble_variant_scope()?;
        if let Some(policy) = &self.target_domain_policy {
            let report = crate::target_domain::macro_fold_report(
                &self.score_collector,
                policy,
                &self.target_domain_folds,
            )?;
            self.score_collector.push(report);
            return Ok(());
        }
        let scoring_blocks = self
            .prediction_store
            .blocks()
            .iter()
            .filter(|block| {
                block.partition != PredictionPartition::Validation
                    || self
                        .validation_scoring_fold_ids
                        .as_ref()
                        .is_none_or(|allowed| {
                            block
                                .fold_id
                                .as_ref()
                                .is_some_and(|fold_id| allowed.contains(fold_id))
                        })
            })
            .cloned()
            .collect::<Vec<_>>();
        let outcome = crate::metrics::cross_fold_validation_reports_min_folds(
            if self.holdout_scoring { 1 } else { 2 },
            &scoring_blocks,
            &self.classification_probability_blocks,
            &self
                .regression_target_records
                .iter()
                .filter(|record| {
                    record.partition != PredictionPartition::Validation
                        || self
                            .validation_scoring_fold_ids
                            .as_ref()
                            .is_none_or(|allowed| {
                                record
                                    .fold_id
                                    .as_ref()
                                    .is_some_and(|fold| allowed.contains(fold))
                            })
                })
                .cloned()
                .collect::<Vec<_>>(),
            ScoreMetrics::Typed(&self.training_score_kinds),
            partition_mode,
            classification_producers,
        )?;
        let outcome = apply_global_oof_aggregation(outcome, &self.global_oof_aggregation)?;
        // Every OOF sample is scored by its held-out estimator(s). The legacy
        // weighted ensemble therefore uses the same validation OOF surface as
        // the ordinary average, even when no external test cohort exists.
        // Persist both report identities in Core so every binding sees the
        // same parity contract without reconstructing scores in a host.
        let weighted_fold = FoldId::new("w_avg")?;
        let weighted_reports = outcome
            .reports
            .iter()
            .cloned()
            .map(|mut report| {
                report.fold_id = Some(weighted_fold.clone());
                report
            })
            .collect::<Vec<_>>();
        let weighted_blocks = outcome
            .oof_averages
            .iter()
            .cloned()
            .map(|mut block| {
                block.predictions.fold_id = Some(weighted_fold.clone());
                if let Some(probabilities) = &mut block.classification_probabilities {
                    probabilities.fold_id = Some(weighted_fold.clone());
                }
                block
            })
            .collect::<Vec<_>>();
        let scoped = apply_independent_unit_scope_reports(
            Default::default(),
            &self.global_oof_aggregation,
            &scoring_blocks,
            &self.regression_target_records,
        )?;
        for report in scoped.reports {
            let existing = self.score_collector.iter().find(|existing| {
                existing.producer_node == report.producer_node
                    && existing.producer_port == report.producer_port
                    && existing.variant_id == report.variant_id
                    && existing.partition == report.partition
                    && existing.fold_id == report.fold_id
                    && existing.level == report.level
                    && existing.grouping_key == report.grouping_key
            });
            if let Some(existing) = existing {
                if existing != &report {
                    return Err(DagMlError::OofValidation(
                        "independent-unit scope score changed after emission".into(),
                    ));
                }
            } else {
                self.score_collector.push(report);
            }
        }
        self.score_collector.extend(outcome.reports);
        self.score_collector.extend(weighted_reports);
        self.oof_average_blocks.extend(outcome.oof_averages);
        self.oof_average_blocks.extend(weighted_blocks);
        if !self.cv_repetitions.is_empty() {
            let reports = self.cv_reports(&BTreeSet::new(), classification_producers)?;
            self.score_collector.extend(reports);
        }
        Ok(())
    }

    /// Take the test rows that a node could not compute out of every test prediction, and score
    /// the others again. `results` has all results of this context. Gives the number of test
    /// rows before.
    pub(crate) fn leave_out_failed_rows<'a>(
        &mut self,
        plan: &ExecutionPlan,
        results: impl Iterator<Item = &'a mut NodeResult>,
    ) -> Result<usize> {
        let failed = &self.rows_without_prediction;
        if failed.is_empty() {
            return Ok(0);
        }
        let test = PredictionPartition::Test;
        let trained = plan.fold_set.iter().flat_map(|folds| &folds.sample_ids);
        if let Some(row) = trained.into_iter().find(|row| failed.contains_key(row)) {
            return Err(DagMlError::RuntimeValidation(format!(
                "`{row}` is a training row, and only a test row can be without a prediction: {}",
                failed[row]
            )));
        }
        let mut reports = self.score_collector.iter();
        let grouped = self.aggregated_prediction_store.blocks().iter();
        if reports.any(|one| one.partition == test && one.level != PredictionLevel::Sample)
            || grouped.into_iter().any(|block| block.partition == test)
        {
            return Err(DagMlError::RuntimeValidation(
                "test rows without a prediction cannot be left out of the test scores of groups or targets"
                    .into(),
            ));
        }
        let tested = self.prediction_store.blocks().iter();
        let tested = tested.filter(|block| block.partition == test);
        let tested = tested.flat_map(|block| &block.sample_ids);
        let tested = tested.chain(failed.keys()).collect::<BTreeSet<_>>().len();
        for result in results {
            let mut blocks = result.predictions.iter();
            if !blocks.any(|block| has_failed_test_row(block, failed)) {
                continue;
            }
            leave_rows_out(
                &mut result.predictions,
                &mut result.classification_probabilities,
                failed,
            );
            for targets in &mut result.regression_targets {
                targets.leave_out(|row| failed.contains_key(row));
            }
            let of_result = |node: &NodeId, partition: &PredictionPartition, fold: &Option<_>| {
                (node, partition, fold) == (&result.node_id, &test, &result.lineage.fold_id)
            };
            self.score_collector
                .retain(|one| !of_result(&one.producer_node, &one.partition, &one.fold_id));
            self.regression_target_records
                .retain(|one| !of_result(&one.producer_node, &one.partition, &one.fold_id));
            let mut scored = result.clone();
            scored.predictions.retain(|block| block.partition == test);
            apply_result_scoring(
                &scored,
                &auxiliary_prediction_ports_for_node(plan, &result.node_id)?,
                ScoreMetrics::Typed(&self.training_score_kinds),
                &mut self.score_collector,
                &mut self.regression_target_records,
            )?;
        }
        leave_rows_out(
            &mut self.prediction_store.blocks,
            &mut self.classification_probability_blocks,
            failed,
        );
        Ok(tested)
    }

    /// Score equal and validation-weighted ensembles of the fold estimators on the held-out test
    /// cohort. Each test fold is scored as it runs; this finalizer adds the `avg` and `w_avg` rows.
    pub fn collect_cross_fold_test_scores(&mut self, selection_metric: &Criterion) -> Result<()> {
        if let Some(outcome) = self.test_ensembles(selection_metric)? {
            self.score_collector.extend(outcome.reports);
            self.test_ensemble_blocks.extend(outcome.oof_averages);
            self.fold_weights.extend(outcome.fold_weights);
        }
        Ok(())
    }

    fn test_ensembles(
        &self,
        selection_metric: &Criterion,
    ) -> Result<Option<crate::metrics::CrossFoldValidation>> {
        if self.target_domain_policy.is_some() {
            return Ok(None);
        }
        let allowed = |fold: &Option<FoldId>| {
            self.validation_scoring_fold_ids
                .as_ref()
                .is_none_or(|ids| fold.as_ref().is_some_and(|id| ids.contains(id)))
        };
        let blocks = self
            .prediction_store
            .blocks()
            .iter()
            .filter(|block| allowed(&block.fold_id))
            .collect::<Vec<_>>();
        let targets = self
            .regression_target_records
            .iter()
            .filter(|record| allowed(&record.fold_id))
            .collect::<Vec<_>>();
        let reports = self
            .score_collector
            .iter()
            .filter(|report| allowed(&report.fold_id))
            .cloned()
            .collect::<Vec<_>>();
        self.validate_ensemble_variant_scope()?;
        let outcome = cross_fold_ensemble_reports(
            PredictionPartition::Test,
            &blocks,
            &self.classification_probability_blocks,
            &targets,
            &reports,
            selection_metric,
            ScoreMetrics::Typed(&self.training_score_kinds),
            &|node| self.unpredicted.is_partial(node),
        )?;
        let mut blocks = blocks.iter();
        if blocks.any(|block| has_failed_test_row(block, &self.rows_without_prediction)) {
            return Err(DagMlError::RuntimeValidation(
                "only a training outcome leaves out test rows without a prediction".into(),
            ));
        }
        self.with_unit_scores(outcome).map(Some)
    }

    /// Score in-sample CV fold ensembles without affecting OOF selection.
    pub fn collect_cross_fold_train_scores(&mut self, selection_metric: &Criterion) -> Result<()> {
        if let Some(outcome) = self.train_ensembles(selection_metric)? {
            self.score_collector.extend(outcome.reports);
            self.train_ensemble_blocks.extend(outcome.oof_averages);
            self.fold_weights.extend(outcome.fold_weights);
        }
        Ok(())
    }

    fn train_ensembles(
        &self,
        selection_metric: &Criterion,
    ) -> Result<Option<crate::metrics::CrossFoldValidation>> {
        if self.target_domain_policy.is_some() {
            return Ok(None);
        }
        // A stack also fits its base models on folds inside each training part.
        let allowed = |fold: &Option<FoldId>| {
            self.validation_scoring_fold_ids
                .as_ref()
                .is_none_or(|ids| fold.as_ref().is_some_and(|id| ids.contains(id)))
        };
        let blocks = self.prediction_store.blocks().iter();
        let blocks = blocks.filter(|block| allowed(&block.fold_id));
        let blocks = blocks.collect::<Vec<_>>();
        let targets = self.regression_target_records.iter();
        let targets = targets.filter(|record| allowed(&record.fold_id));
        let targets = targets.collect::<Vec<_>>();
        self.validate_ensemble_variant_scope()?;
        let outcome = cross_fold_ensemble_reports(
            PredictionPartition::TrainPool,
            &blocks,
            &self.classification_probability_blocks,
            &targets,
            &self.score_collector,
            selection_metric,
            ScoreMetrics::Typed(&self.training_score_kinds),
            &|node| self.unpredicted.is_partial(node),
        )?;
        self.with_unit_scores(outcome).map(Some)
    }

    /// The scores of the training rows and of the test rows of this cross-validation, with their
    /// predictions. They describe a variant that the run does not choose, so a score that cannot
    /// be computed is left out and stops nothing.
    fn measured(
        &mut self,
        plan: &ExecutionPlan,
        results: &mut [NodeResult],
        selection_metric: &Criterion,
        variant_id: &VariantId,
        variant_label: Option<String>,
    ) -> MeasuredVariant {
        let complete = self.leave_out_failed_rows(plan, results.iter_mut()).is_ok();
        let keep = |partition: &PredictionPartition| match partition {
            PredictionPartition::Train => true,
            PredictionPartition::Test => complete,
            _ => false,
        };
        let mut reports = self.score_collector.clone();
        let (mut averages, mut fold_weights) = (Vec::new(), Vec::new());
        let train = self.train_ensembles(selection_metric);
        let test = self.test_ensembles(selection_metric);
        for outcome in [train, test].into_iter().filter_map(Result::ok).flatten() {
            reports.extend(outcome.reports);
            averages.extend(outcome.oof_averages);
            fold_weights.extend(outcome.fold_weights);
        }
        reports.retain(|report| {
            let metric = selection_metric.name();
            keep(&report.partition) && !report.undefined_metrics.contains_key(metric)
        });
        for report in &mut reports {
            report.variant_id = Some(variant_id.clone());
            report.variant_label = variant_label.clone();
        }
        retain_metric_families(&self.training_score_kinds, &mut reports);
        let predictions = capture_scored_predictions(variant_id, variant_label, self, keep);
        MeasuredVariant {
            reports,
            predictions: VariantValidationPredictions {
                oof_average: None,
                oof_averages: averages,
                ..predictions
            },
            fold_weights,
        }
    }

    /// The scores by independent unit beside those of the rows.
    fn with_unit_scores(
        &self,
        outcome: crate::metrics::CrossFoldValidation,
    ) -> Result<crate::metrics::CrossFoldValidation> {
        let mut specs = self.global_oof_aggregation.values();
        if specs.any(|spec| spec.policy.grouping_key.is_some()) {
            return apply_global_oof_aggregation(outcome, &self.global_oof_aggregation);
        }
        Ok(outcome)
    }

    /// Build a [`ScoreSet`] from the collected reports (or `None` if scoring was off / produced
    /// nothing), e.g. to attach to the [`ExecutionBundle`].
    pub fn build_score_set(
        &self,
        plan_id: impl Into<String>,
        selection_metric: Option<String>,
    ) -> Option<ScoreSet> {
        if self.score_collector.is_empty() {
            return None;
        }
        let mut reports = self.score_collector.clone();
        if self.training_score_kinds.regression {
            retain_metric_families(&self.training_score_kinds, &mut reports);
        }
        Some(ScoreSet {
            schema_version: SCORE_SET_SCHEMA_VERSION,
            plan_id: plan_id.into(),
            selection_metric,
            reports,
            failed_variants: Vec::new(),
        })
    }
}

/// Outcome of native variant selection: the winning variant plus EVERY scored variant's
/// cross-validation reports, each tagged with its own `variant_id`.
///
/// The reports are the per-fold + cross-fold-OOF-average VALIDATION (OOF) reports collected while
/// ranking. They are emitted so a generated sweep can surface every variant's CV score — not only
/// the winner's — to match the legacy per-variant `num_predictions`. These are REPORT-ONLY
/// validation scores of non-selected models: they never feed any downstream training/feature path
/// (no prediction blocks, no `RegressionTargetRecord`s, no handles leave selection — see
/// [`select_best_variant_by_cv`]), so the OOF/leakage invariants are unaffected.
#[derive(Clone, Debug)]
pub struct VariantSelection {
    /// The winning variant, ranked by `selection_metric`. The SELECT DECISION is identical to the
    /// pre-existing behavior; `validation_reports` is purely additive context.
    pub selected_variant_id: VariantId,
    /// Per-variant VALIDATION (OOF) reports for ALL ranked variants (winner included), each tagged
    /// with its `variant_id`. The cross-fold OOF average per producer is re-tagged with the variant
    /// id (its native form has `variant_id = None`); the per-fold reports already carry it.
    pub validation_reports: Vec<RegressionMetricReport>,
    /// Per-variant VALIDATION (OOF) PREDICTIONS for ALL ranked variants (winner included), captured
    /// from each variant's transient FIT_CV [`RunContext`] BEFORE it is dropped, re-tagged with the
    /// variant's id + content fingerprint. The scalar [`validation_reports`](Self::validation_reports)
    /// above carry only the score; these carry the per-sample y_pred (+ id-matched y_true) so a host
    /// can fill a non-selected variant's per-fold prediction rows, not just its CV score.
    ///
    /// LEAKAGE: these are each variant's OWN validation (OOF) predictions, re-tagged with that
    /// variant's id (which prevents cross-variant mixing). They are surfaced for host
    /// persistence/display only — every transient CV run executes FIT_CV ONLY (no Final/Test/refit),
    /// so by construction this carries no train/refit predictions, and the captured blocks never feed
    /// a training/feature path or cross a `requires_oof` edge. This is strictly ADDITIVE — the same
    /// values the scalar reports were computed from, exposed per sample — analogous to the additive
    /// OOF-average block surfacing; no leakage validator is relaxed.
    pub variant_validation_predictions: Vec<VariantValidationPredictions>,
    /// What each variant gives on its training rows and on the test rows. No choice reads it.
    pub measured: Vec<MeasuredVariant>,
    /// The variants that are not ranked: an operator failed, or they have a score for fewer rows
    /// than another one.
    pub failed: FailedVariants,
    /// Every variant of the comparison.
    pub variant_records: Vec<VariantRecord>,
}

/// One variant of a comparison, for display. The records are in the order of the
/// variants, outside every fingerprint. One variant alone has no record.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantRecord {
    pub variant_id: VariantId,
    /// The parameters or the steps that the variant chose.
    pub choices: Vec<VariantChoice>,
    pub status: VariantStatus,
    /// The parameters that a search proposed for a trial, by their names in its space.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, serde_json::Value>,
    /// The parameters that the variant chose for each node. The others are those of the recipe.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_params: BTreeMap<NodeId, BTreeMap<String, serde_json::Value>>,
    /// Why the variant failed, or why it is not ranked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The fold where an operator of the variant failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_fold: Option<FoldId>,
    /// Mean of the fold scores of a trial. The scores of the variants of a sweep
    /// are in the score set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// DAG-ML's monotonic clock around the cross-validation of the variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ns: Option<u64>,
}

/// Two records of the same variant are equal whatever their time.
impl PartialEq for VariantRecord {
    fn eq(&self, other: &Self) -> bool {
        (&self.variant_id, &self.choices, self.status, self.score)
            == (&other.variant_id, &other.choices, other.status, other.score)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariantStatus {
    Scored,
    /// The error is in [`ScoreSet::failed_variants`], or in the warnings for a trial.
    Failed,
    /// A trial that the optimiser stopped before its last fold.
    Pruned,
}

/// Values of a parameter sweep, or one step of a chosen pipeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantChoice {
    /// The class of the step, or its whole operator when it has no class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<serde_json::Value>,
    pub params: BTreeMap<String, serde_json::Value>,
}

impl std::fmt::Display for VariantChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(operator) = &self.operator {
            // The method of a class is the class.
            let params = self.params.iter().filter(|(name, _)| *name != "method_id");
            let params = params.collect::<BTreeMap<_, _>>();
            return match params.is_empty() {
                true => write!(f, "{operator}"),
                false => write!(f, "{operator} {}", serde_json::json!(params)),
            };
        }
        let params = self.params.iter();
        let params = params.map(|(name, value)| format!("{name}={value}"));
        f.write_str(&params.collect::<Vec<_>>().join(", "))
    }
}

/// The variants that a comparison left out.
#[derive(Clone, Debug, Default)]
pub struct FailedVariants {
    /// For [`ScoreSet::failed_variants`].
    pub variants: Vec<FailedVariant>,
    /// The sentence for the user, when a variant failed.
    pub warning: Option<String>,
}

/// Extended result of native variant selection.
///
/// The historical [`VariantSelection`] remains source-compatible for callers
/// that construct or destructure it. Training orchestration uses this additive
/// result to retain the exact [`SelectionDecision`] produced by the one and
/// only ranking pass.
#[derive(Clone, Debug)]
pub struct VariantSelectionOutcome {
    pub selection: VariantSelection,
    pub decision: SelectionDecision,
}

/// One scored variant's VALIDATION (OOF) predictions, captured from its transient FIT_CV
/// [`RunContext`] and re-tagged with the variant's id + content fingerprint so a host can fill that
/// variant's per-sample prediction rows. REPORT-grade output paired with
/// [`VariantSelection::validation_reports`]: it never feeds a training/feature path (see the field
/// docs on [`VariantSelection::variant_validation_predictions`]).
#[derive(Clone, Debug, PartialEq)]
pub struct VariantValidationPredictions {
    /// The variant these predictions belong to — the re-tag that keeps them from mixing with another
    /// variant's predictions.
    pub variant_id: VariantId,
    /// The variant's Phase-5 content fingerprint (`variant_label`), `None` for param-variant /
    /// single-variant SELECT (which carry no operator-variant fingerprint).
    pub variant_label: Option<String>,
    /// Per-fold VALIDATION (OOF) prediction blocks (`partition = Validation`), one per `(producer,
    /// fold)`, paired POSITION-FOR-POSITION with [`regression_targets`](Self::regression_targets) (the
    /// matching y_true for the same producer/fold/samples).
    pub predictions: Vec<PredictionBlock>,
    /// The id-matched y_true blocks for [`predictions`](Self::predictions), one per prediction block in
    /// the SAME order.
    pub regression_targets: Vec<RegressionTargetBlock>,
    /// The predictions of test rows that have no score, because none of them has a target.
    pub unscored: Vec<PredictionBlock>,
    /// Matching validation distributions, keyed by producer, port and fold.
    pub classification_probabilities: Vec<ClassificationProbabilityBlock>,
    /// The per-sample cross-fold OOF AVERAGE block (+ id-matched y_true), if the variant produced one
    /// (`None` for a single-fold splitter). The same averaged values the variant's scalar `avg` report
    /// was computed from, exposed per sample.
    pub oof_average: Option<OofAverageBlock>,
    /// Every per-producer OOF average. A graph with independent terminal models
    /// can produce several averages for one operator variant.
    pub oof_averages: Vec<OofAverageBlock>,
}

/// The scores of a variant on the training rows and on the test rows of its folds, with their
/// predictions: the same fields, whose `oof_averages` are the means of the folds.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredVariant {
    pub reports: Vec<RegressionMetricReport>,
    pub predictions: VariantValidationPredictions,
    /// The part of each fold in the averages `w_avg`.
    pub fold_weights: Vec<crate::metrics::FoldWeights>,
}

/// Pick the best variant of a multi-variant plan by its cross-validation score, natively.
///
/// "Option A": each variant is scored with its OWN single-variant FIT_CV — the plan is cloned with
/// `variants = vec![variant]` so the existing per-producer cross-fold OOF averaging
/// ([`RunContext::collect_cross_fold_validation_scores`]) is unambiguous (one variant in scope, so a
/// validation `PredictionBlock` belongs to exactly one variant). The OOF-average report per variant
/// becomes a [`CandidateScore`], and [`select_candidate`] ranks them by `selection_metric` (the
/// metric's [`objective`](RegressionMetricKind::objective) drives the direction — RMSE minimizes,
/// accuracy maximizes). The winning candidate id maps back to its [`VariantId`].
///
/// Beyond ranking, every scored variant's VALIDATION (OOF) reports — the per-fold reports and the
/// cross-fold OOF average, each tagged with its `variant_id` — are accumulated and returned in
/// [`VariantSelection::validation_reports`] so the caller can surface ALL variants' CV scores (not
/// just the winner's) in the final bundle. Each variant has a separate context.
/// The returned validation frames are for reporting only.
///
/// Native scoring is opt-in: it only happens when the host emits `regression_targets`. So this
/// returns `Ok(None)` when NO variant produced a cross-fold OOF average (scoring is off, the normal
/// case today) — the caller should then fall back to its default variant, behaving exactly as before.
/// When EVERY variant scored, it returns `Ok(Some(best))`. A partially-scored set (some variants
/// scored, others not) is an inconsistent host and is rejected so variants are never ranked unfairly.
///
/// `run_single_variant_fit_cv` runs FIT_CV for the single-variant plan into the supplied context
/// (the caller supplies the scheduler/data-provider wiring); this keeps the selection logic free of
/// host runtime details and unit-testable with mock controllers. Cloning a one-variant plan is
/// valid: `node_plans`/`fold_set` are plan-level (not keyed per variant) and variant params are
/// applied per-node at task build time, so the per-variant CV is isolated.
pub fn select_best_variant_by_cv<F>(
    plan: &ExecutionPlan,
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelection>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    Ok(select_best_variant_outcome_by_cv(
        plan,
        run_id,
        root_seed,
        selection_metric,
        run_single_variant_fit_cv,
    )?
    .map(|outcome| outcome.selection))
}

/// Select the best plan variant and retain the exact decision produced by the
/// shared native ranking pass.
///
/// This is the training-operation counterpart of
/// [`select_best_variant_by_cv`]. It does not perform an additional SELECT;
/// the legacy helper simply projects this result back to its historical type.
pub fn select_best_variant_outcome_by_cv<F>(
    plan: &ExecutionPlan,
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    mut run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelectionOutcome>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    rank_cv_plans(
        plan,
        &[],
        run_id,
        root_seed,
        &selection_metric.into(),
        None,
        None,
        &mut |plan, ctx| run_single_variant_fit_cv(plan, ctx).map(|()| Vec::new()),
    )
}

/// Select a plan variant using only the cross-fold OOF average emitted by one
/// explicitly resolved score-target producer. All producers' validation
/// reports remain retained in the returned outcome for audit.
#[allow(clippy::too_many_arguments)]
pub fn select_best_variant_outcome_by_cv_for_target<F>(
    plan: &ExecutionPlan,
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    score_target: &NodeId,
    score_target_port: Option<&str>,
    score_target_level: PredictionLevel,
    mut run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelectionOutcome>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    rank_cv_plans(
        plan,
        &[],
        run_id,
        root_seed,
        &selection_metric.into(),
        Some(ScoreTarget {
            node: score_target,
            port: score_target_port,
            level: score_target_level,
            uncompared: &BTreeSet::new(),
        }),
        None,
        &mut |plan, ctx| run_single_variant_fit_cv(plan, ctx).map(|()| Vec::new()),
    )
}

/// Pick the best OPERATOR variant of an operator-generator UNION plan by its cross-validation score.
///
/// Where [`select_best_variant_by_cv`] narrows the SAME union plan to one variant (Mechanism A: param
/// variants), operator-SELECT scores each candidate on its PRUNED plan: the Mechanism-B union
/// compiles an operator generator as a STACKING graph (`choice -> merge:generator_predictions ->
/// model:meta`), but operator `_or_` is SELECT, not stacking — so each candidate is the union pruned
/// down to one choice's sub-sequence + the shared prefix, with the generator merge + meta-model +
/// every inactive choice ELIDED (see [`crate::plan::prune_plan_to_active`]). The pruned candidate has exactly ONE
/// terminal producer, so the single-producer guard in the shared ranking loop is satisfied.
///
/// `model` is the [`OperatorVariantModel`] lowered from the (single, flat) operator generator;
/// `union_plan` is the compiled UNION plan; `selection_metric` drives the ranking direction
/// (`RegressionMetricKind::objective`). MULTIPLE operator generators are REJECTED here (consistent
/// with the Phase-3 nested-rejection: this phase scopes to a flat single operator generator).
///
/// LEAKAGE: each variant runs in a fresh, variant-pinned [`RunContext`] over its PRUNED graph — the
/// inactive choices' models are physically absent, so they are never fit and no `requires_oof` edge
/// can pull an inactive variant's OOF. The non-selected variants' OOF predictions never leave their
/// transient contexts as training inputs. Reporting retains scores and validation frames, as in
/// [`select_best_variant_by_cv`].
///
/// Returns `Ok(None)` when scoring is off (no host targets) — the caller keeps its default — and
/// `Ok(Some(best))` when every variant scored.
pub fn select_best_operator_variant_by_cv<F>(
    union_plan: &ExecutionPlan,
    model: &OperatorVariantModel,
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelection>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    Ok(select_best_operator_variant_outcome_by_cv(
        union_plan,
        model,
        run_id,
        root_seed,
        selection_metric,
        run_single_variant_fit_cv,
    )?
    .map(|outcome| outcome.selection))
}

/// Select an operator variant while retaining the native ranking for multi-refit callers.
pub fn select_best_operator_variant_outcome_by_cv<F>(
    union_plan: &ExecutionPlan,
    model: &OperatorVariantModel,
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelectionOutcome>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    select_best_operator_variant_outcome_from_models(
        union_plan,
        std::slice::from_ref(model),
        run_id,
        root_seed,
        selection_metric,
        run_single_variant_fit_cv,
    )
}

/// Resolve the `active_subsequence` (choice key) of an enumerated operator variant against its
/// model's single operator dimension. Shared by the prune-plan and the `variant_label` resolvers so
/// both agree on the choice a variant names.
fn operator_variant_active_subsequence<'a>(
    model: &OperatorVariantModel,
    variant: &'a VariantPlan,
) -> Result<&'a str> {
    let dimension_name = &model.dimension.name;
    let choice = variant.choices.get(dimension_name).ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "operator variant `{}` is missing the operator dimension `{dimension_name}`",
            variant.variant_id
        ))
    })?;
    choice.active_subsequence.as_deref().ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "operator variant `{}` choice `{}` has no active_subsequence",
            variant.variant_id, choice.label
        ))
    })
}

/// Enumerate the Cartesian product of independent operator generators. A generator
/// copied by data fan-out is a separate decision site; each combination is one
/// complete pipeline candidate, scored with all of its selected branches together.
pub fn enumerate_operator_variants(
    models: &[OperatorVariantModel],
    root_seed: Option<u64>,
) -> Result<Vec<VariantPlan>> {
    if models.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "operator-SELECT requires at least one operator generator".to_string(),
        ));
    }
    let mut max_variants = 1usize;
    for model in models {
        model.validate()?;
        max_variants = max_variants
            .checked_mul(model.dimension.choices.len())
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "operator-SELECT candidate count overflows usize".to_string(),
                )
            })?;
    }
    enumerate_variants(
        &GenerationSpec {
            strategy: GenerationStrategy::Cartesian,
            dimensions: models.iter().map(|model| model.dimension.clone()).collect(),
            max_variants: Some(max_variants),
            constraints: GenerationConstraints::default(),
        },
        root_seed,
    )
}

/// Prune every inactive operator choice, retaining the complete selected set
/// across independent generators. This is also the refit plan for the winner.
pub fn pruned_plan_for_operator_models(
    union_plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    variant: &VariantPlan,
) -> Result<ExecutionPlan> {
    let active = active_operator_nodes(models, variant)?;
    union_plan.validate()?;
    Pruning::operators(union_plan, models).prune(&active, variant)
}

impl<'a> Pruning<'a> {
    pub(crate) fn operators(plan: &'a ExecutionPlan, models: &'a [OperatorVariantModel]) -> Self {
        let choices = models
            .iter()
            .flat_map(|model| model.active_nodes.values().flatten());
        Self::new(plan, choices.collect())
    }

    pub(crate) fn candidate(
        &self,
        models: &[OperatorVariantModel],
        variant: &VariantPlan,
    ) -> Result<ExecutionPlan> {
        self.prune(&active_operator_nodes(models, variant)?, variant)
    }
}

fn active_operator_nodes(
    models: &[OperatorVariantModel],
    variant: &VariantPlan,
) -> Result<BTreeSet<NodeId>> {
    let mut active_nodes = BTreeSet::new();
    for model in models {
        let active_subsequence = operator_variant_active_subsequence(model, variant)?;
        active_nodes.extend(
            model
                .active_nodes
                .get(active_subsequence)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "operator variant model `{}` has no active-node set for `{active_subsequence}`",
                        model.generator_id
                    ))
                })?
                .iter()
                .cloned(),
        );
    }
    Ok(active_nodes)
}

/// Route operator-SELECT from the operator-variant models lowered off a pipeline DSL
/// ([`compile_operator_variant_models`](crate::compile_operator_variant_models)).
///
/// An empty slice means the spec has no operator generator. One model retains
/// the historical single-producer behavior. Multiple independent models are
/// enumerated as a Cartesian product and ranked on their pooled, id-aligned
/// out-of-fold predictions. Nested generators remain invalid at DSL compile time.
pub fn select_best_operator_variant_from_models<F>(
    union_plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelection>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    Ok(select_best_operator_variant_outcome_from_models(
        union_plan,
        models,
        run_id,
        root_seed,
        selection_metric,
        run_single_variant_fit_cv,
    )?
    .map(|outcome| outcome.selection))
}

/// Select an operator variant and expose its full native ranking to refit orchestration.
pub fn select_best_operator_variant_outcome_from_models<F>(
    union_plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: RegressionMetricKind,
    mut run_single_variant_fit_cv: F,
) -> Result<Option<VariantSelectionOutcome>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<()>,
{
    if models.is_empty() {
        return Ok(None);
    }
    rank_cv_plans(
        union_plan,
        models,
        run_id,
        root_seed,
        &selection_metric.into(),
        None,
        None,
        &mut |plan, ctx| run_single_variant_fit_cv(plan, ctx).map(|()| Vec::new()),
    )
}

/// Name the variant and its choices after the cause of an execution error. A
/// host can recognize its own errors by their first words, so these stay first.
fn error_in_variant(
    error: DagMlError,
    variant: &VariantPlan,
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
) -> DagMlError {
    if variant.choices.is_empty() {
        return error;
    }
    let choices = describe_variant(variant, plan, models);
    error_in(
        error,
        format_args!("variant `{}` ({choices})", variant.variant_id),
    )
}

fn error_in(mut error: DagMlError, place: std::fmt::Arguments<'_>) -> DagMlError {
    if let DagMlError::RuntimeValidation(message) | DagMlError::OperatorFailure { message, .. } =
        &mut error
    {
        let cause = message.trim_end();
        *message = format!("{cause}\nThis error occurred in {place}");
    }
    error
}

/// The parameters or the steps that make a variant differ from the others.
fn readable_choices(
    variant: &VariantPlan,
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
) -> Vec<VariantChoice> {
    let mut choices = swept_choices(variant, models);
    let steps = generated_steps(variant, plan, models);
    choices.extend(steps.filter_map(|node| step_choice(node, node.params.clone())));
    choices
}

/// The values of the parameter sweeps.
fn swept_choices(variant: &VariantPlan, models: &[OperatorVariantModel]) -> Vec<VariantChoice> {
    let mut choices = Vec::new();
    for (dimension, choice) in &variant.choices {
        if choice.param_overrides.is_empty() && models.is_empty() {
            choices.push(VariantChoice {
                operator: None,
                params: BTreeMap::from([(dimension.clone(), choice.label.clone().into())]),
            });
        }
        for item in &choice.param_overrides {
            choices.push(VariantChoice {
                operator: None,
                params: item.params.clone(),
            });
        }
    }
    choices
}

/// The steps of a chosen pipeline.
fn generated_steps<'a>(
    variant: &'a VariantPlan,
    plan: &'a ExecutionPlan,
    models: &'a [OperatorVariantModel],
) -> impl Iterator<Item = &'a crate::graph::NodeSpec> {
    let generated = models.iter().filter_map(|model| {
        let key = operator_variant_active_subsequence(model, variant).ok()?;
        model.active_nodes.get(key)
    });
    let nodes = plan.graph_plan.graph.nodes.iter();
    nodes.filter(move |node| generated.clone().any(|nodes| nodes.contains(&node.id)))
}

/// The choices of a variant for a reader. A step that several branches repeat comes once, with
/// the names of these branches.
pub(crate) fn describe_variant(
    variant: &VariantPlan,
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
) -> String {
    let swept = swept_choices(variant, models);
    let mut found = Vec::from_iter(swept.iter().map(|choice| (choice.to_string(), Vec::new())));
    for node in generated_steps(variant, plan, models) {
        let Some(choice) = step_choice(node, node.params.clone()) else {
            continue;
        };
        let (text, branch) = (choice.to_string(), branch_name(&node.metadata));
        let mut known = found.iter_mut();
        let known = known.find(|(known, branches)| *known == text && !branches.is_empty());
        match (known, branch) {
            (Some((_, branches)), Some(branch)) => branches.push(branch),
            (_, branch) => found.push((text, branch.into_iter().collect())),
        }
    }
    let texts = found.into_iter().map(|(text, branches)| {
        let names = branches.iter().map(|name| format!("`{name}`"));
        let names = names.collect::<Vec<_>>().join(", ");
        match branches.len() {
            0 => text,
            1 => format!("{text} in the branch {names}"),
            _ => format!("{text} in the branches {names}"),
        }
    });
    texts.collect::<Vec<_>>().join(", ")
}

/// The branch of a step, read from the metadata of its node: its group in a branch by metadata,
/// or the name in the recipe. A choice of a generator is no branch.
pub fn branch_name(metadata: &BTreeMap<String, serde_json::Value>) -> Option<&str> {
    let group = metadata.get("dsl_branch_selector");
    let group = group.and_then(|by| by["metadata"].as_object());
    let group = group.filter(|columns| columns.len() == 1);
    let group = group.and_then(|columns| columns.values().next()?.as_str());
    let choice = metadata.get("dsl_generator_choice");
    let branch = metadata.get("dsl_branch");
    let branch = branch.filter(|name| Some(*name) != choice);
    let written = branch.and(metadata.get(crate::dsl::BRANCH_NAME));
    group.or(written.or(branch).and_then(|name| name.as_str()))
}

/// The branches around a step, from the outer one.
pub fn branch_path(metadata: &BTreeMap<String, serde_json::Value>) -> Vec<&str> {
    let path = metadata.get(crate::dsl::BRANCH_PATH);
    match path.and_then(|path| path.as_array()) {
        Some(path) => path.iter().filter_map(|name| name.as_str()).collect(),
        None => branch_name(metadata).into_iter().collect(),
    }
}

/// A join of columns has no operator, and is no choice.
fn step_choice(
    node: &crate::graph::NodeSpec,
    params: BTreeMap<String, serde_json::Value>,
) -> Option<VariantChoice> {
    let operator = node.operator.as_ref()?;
    Some(VariantChoice {
        operator: Some(operator.get("class").unwrap_or(operator).clone()),
        params,
    })
}

fn describe(choices: &[VariantChoice]) -> String {
    let choices = choices.iter().map(ToString::to_string);
    choices.collect::<Vec<_>>().join(", ")
}

/// Records the variants of a comparison, and those that it leaves out.
pub(crate) struct Comparison {
    size: usize,
    records: Vec<VariantRecord>,
    variants: Vec<FailedVariant>,
    descriptions: Vec<String>,
    /// The text of each record for a reader.
    texts: Vec<String>,
    /// The scored variants that are not comparable with the others.
    unranked: Vec<String>,
    first_error: Option<DagMlError>,
}

impl Comparison {
    pub(crate) fn new(size: usize) -> Self {
        Self {
            size,
            records: Vec::new(),
            variants: Vec::new(),
            descriptions: Vec::new(),
            texts: Vec::new(),
            unranked: Vec::new(),
            first_error: None,
        }
    }

    /// Record a variant and give its result, or nothing when an operator failed.
    /// Every other error stops the run, and so does any error of a single variant.
    pub(crate) fn record<T>(
        &mut self,
        result: Result<T>,
        clock: CallClock,
        variant: &VariantPlan,
        plan: &ExecutionPlan,
        models: &[OperatorVariantModel],
    ) -> Result<Option<T>> {
        let elapsed_ns = clock.elapsed().map(duration_ns);
        if self.size == 1 {
            return result.map(Some);
        }
        let choices = readable_choices(variant, plan, models);
        let text = describe_variant(variant, plan, models);
        let mut failed_fold = None;
        let result = match result {
            Ok(result) => Some(result),
            Err(error) => {
                let DagMlError::OperatorFailure { summary, fold, .. } = &error else {
                    return Err(error);
                };
                failed_fold = fold.as_deref().cloned();
                let description = format!("{text} ({summary})");
                self.descriptions.push(description);
                self.variants.push(FailedVariant {
                    variant_id: variant.variant_id.clone(),
                    choices: variant.choices.clone(),
                    error: summary.clone(),
                });
                self.first_error.get_or_insert(error);
                None
            }
        };
        let failure = self.variants.last().filter(|_| result.is_none());
        self.texts.push(text);
        self.records.push(VariantRecord {
            variant_id: variant.variant_id.clone(),
            choices,
            status: match result {
                Some(_) => VariantStatus::Scored,
                None => VariantStatus::Failed,
            },
            params: BTreeMap::new(),
            node_params: variant.param_overrides_by_node()?,
            error: failure.map(|failure| failure.error.clone()),
            failed_fold,
            score: None,
            elapsed_ns,
        });
        Ok(result)
    }

    /// Leave a scored variant out of the ranking, for `reason`.
    pub(crate) fn leave_out(&mut self, variant: &VariantPlan, reason: String) {
        let mut records = self.records.iter_mut().zip(&self.texts);
        if let Some((record, text)) = records.find(|(one, _)| one.variant_id == variant.variant_id)
        {
            record.status = VariantStatus::Failed;
            record.error = Some(reason.clone());
            self.unranked.push(format!("{text} has {reason}"));
        }
        self.variants.push(FailedVariant {
            variant_id: variant.variant_id.clone(),
            choices: variant.choices.clone(),
            error: format!("not ranked: {reason}"),
        });
    }

    /// Leave a variant without the score of the selection out of the ranking.
    pub(crate) fn leave_undefined(&mut self, variant: &VariantPlan, metric: &str, reason: &str) {
        let place = format!(" for the variant `{}`", variant.variant_id);
        self.first_error.get_or_insert_with(|| {
            DagMlError::RuntimeValidation(crate::metrics::no_choice(metric, &place, Some(reason)))
        });
        self.leave_out(variant, format!("no `{metric}`: {reason}"));
    }

    /// End the ranking. Without a scored variant the first error is the result:
    /// the caller would refit a variant that nobody chose.
    pub(crate) fn close(self, scored: usize) -> Result<(FailedVariants, Vec<VariantRecord>)> {
        if let Some(error) = self.first_error.filter(|_| scored == 0) {
            return Err(error);
        }
        let total = self.variants.len() + scored;
        let failures = failure_warning("variant", &self.descriptions, total, scored);
        let unranked = (!self.unranked.is_empty())
            .then(|| format!("Not ranked: {}", self.unranked.join("; ")));
        let warning = [failures, unranked].into_iter().flatten();
        let warning = warning.reduce(|all, one| format!("{all} {one}"));
        let failed = FailedVariants {
            variants: self.variants,
            warning,
        };
        Ok((failed, self.records))
    }
}

/// The sentence for the user when a `kind` of candidate failed.
pub fn failure_warning(
    kind: &str,
    failures: &[String],
    total: usize,
    scored: usize,
) -> Option<String> {
    (!failures.is_empty()).then(|| {
        format!(
            "{} of {total} {kind}s failed and {} not in the comparison: {}. The best {kind} is chosen among the {scored} that worked.",
            failures.len(),
            if failures.len() == 1 { "is" } else { "are" },
            failures.join("; ")
        )
    })
}

/// The prediction that ranks a variant.
#[derive(Clone, Copy)]
pub(crate) struct ScoreTarget<'a> {
    pub(crate) node: &'a NodeId,
    pub(crate) port: Option<&'a str>,
    pub(crate) level: PredictionLevel,
    /// The rows that another variant does not predict: the comparison leaves them out, and the
    /// reports count them.
    pub(crate) uncompared: &'a BTreeSet<SampleId>,
}

/// The cross-validations of the variants of a plan, before their ranking.
pub(crate) struct ScoredVariants {
    pub(crate) reports: Vec<RegressionMetricReport>,
    pub(crate) predictions: Vec<VariantValidationPredictions>,
    pub(crate) measured: Vec<MeasuredVariant>,
    pub(crate) candidates: Vec<CandidateScore>,
    /// Why a variant has no score to rank by.
    pub(crate) undefined: BTreeMap<VariantId, String>,
    comparison: Comparison,
    /// Whether any variant emitted scores, to tell a run whose host gives no targets from one
    /// that cannot rank.
    any_scores: bool,
}

/// Rank the variants of a plan by their cross-validation. A variant whose score is undefined is
/// not ranked, unless no variant has one: the metric then cannot choose, and this is an error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rank_cv_plans<F>(
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: &Criterion,
    score_target: Option<ScoreTarget<'_>>,
    retained: Option<&mut crate::cv_refit::RetainedCv>,
    run_single_variant_fit_cv: &mut F,
) -> Result<Option<VariantSelectionOutcome>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<Vec<NodeResult>>,
{
    let scored = score_cv_plans(
        plan,
        models,
        run_id,
        root_seed,
        selection_metric,
        score_target,
        retained,
        plan.variants.len(),
        run_single_variant_fit_cv,
    )?;
    let candidates = scored.candidates;
    let (failed, variant_records) = scored.comparison.close(candidates.len())?;
    if candidates.is_empty() {
        if scored.any_scores {
            // Targets WERE emitted, but no producer yielded a cross-fold average (e.g. a single fold,
            // where the average is skipped). We cannot rank — surface it instead of falling back.
            return Err(DagMlError::RuntimeValidation(
                "variants produced scores but no cross-fold OOF average; cannot rank — need >=2 folds or an explicit score target".to_string(),
            ));
        }
        // Native scoring is genuinely off (no host targets) — let the caller keep its default variant.
        return Ok(None);
    }
    let total = plan.variants.len().max(variant_records.len());
    if models.is_empty() && candidates.len() + failed.variants.len() != total {
        return Err(DagMlError::RuntimeValidation(format!(
            "native variant SELECT scored only {} of {total} variants; cannot rank variants fairly",
            candidates.len(),
        )));
    }

    let policy = SelectionPolicy {
        id: format!("select:variant:{}", selection_metric.name()),
        metric: selection_metric.selection()?,
        required_metric_level: None,
        require_finite: true,
        evaluation_scope: None,
        refit_slot_plan: None,
        requested_rank: None,
        stacking_fit_contract: None,
        reduction_id: None,
    };
    let decision = select_candidate(&policy, &candidates)?;
    let selected_variant_id =
        VariantId::new(decision.selected_candidate_id.clone()).map_err(|error| {
            DagMlError::RuntimeValidation(format!("selected variant id is invalid: {error}"))
        })?;
    Ok(Some(VariantSelectionOutcome {
        selection: VariantSelection {
            selected_variant_id,
            validation_reports: scored.reports,
            variant_validation_predictions: scored.predictions,
            measured: scored.measured,
            failed,
            variant_records,
        },
        decision,
    }))
}

/// Score each variant on its own plan. Selection-only callers discard the live
/// contexts. Execution retains at most the requested refit quota while scoring. `compared` counts
/// the variants of the whole selection, when this plan holds one of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_cv_plans<F>(
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: Option<u64>,
    selection_metric: &Criterion,
    score_target: Option<ScoreTarget<'_>>,
    mut retained: Option<&mut crate::cv_refit::RetainedCv>,
    compared: usize,
    run_single_variant_fit_cv: &mut F,
) -> Result<ScoredVariants>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<Vec<NodeResult>>,
{
    if let Some(ScoreTarget { node: target, .. }) = score_target {
        if !plan.node_plans.contains_key(target) {
            return Err(DagMlError::RuntimeValidation(format!(
                "native SELECT score target `{target}` is absent from plan"
            )));
        }
    }
    plan.validate()?;
    let operator_variants;
    let variants = if models.is_empty() {
        &plan.variants
    } else {
        operator_variants = enumerate_operator_variants(models, root_seed)?;
        &operator_variants
    };
    let ranking_fold = ranking_fold(plan);
    if variants.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "cannot select a variant for a plan with no variants".to_string(),
        ));
    }

    let mut candidates: Vec<CandidateScore> = Vec::with_capacity(variants.len());
    // Every ranked variant's VALIDATION (OOF) reports, each tagged with its variant_id, accumulated
    // so the caller can emit ALL variants' CV scores (not just the winner's) in the bundle.
    let mut variant_validation_reports: Vec<RegressionMetricReport> = Vec::new();
    // Every ranked variant's VALIDATION (OOF) PREDICTIONS, captured from its transient ctx and
    // re-tagged with its variant id + content fingerprint, so the caller can fill a non-selected
    // variant's per-sample prediction rows (not just its scalar CV score). Captured per variant; the
    // caller filters to the other variants when publishing the selected context.
    let mut variant_validation_predictions: Vec<VariantValidationPredictions> = Vec::new();
    let mut measured = Vec::new();
    // Tracks whether ANY variant emitted scores at all (host targets present), so an empty candidate
    // set can be told apart from "scoring genuinely off" (no targets) — see the post-loop branch.
    let mut any_scores_seen = false;
    let mut undefined = BTreeMap::new();
    let ranking = selection_metric.selection()?;
    let mut comparison = Comparison::new(variants.len());
    let pruning = (!models.is_empty()).then(|| Pruning::operators(plan, models));
    for variant in variants {
        let candidate;
        let variant_plan = if let Some(pruning) = &pruning {
            candidate = pruning.candidate(models, variant)?;
            &candidate
        } else if variants.len() == 1 {
            plan
        } else {
            candidate = plan.for_variant(variant);
            &candidate
        };
        let variant_label = if let [model] = models {
            let key = operator_variant_active_subsequence(model, variant)?;
            model.variant_labels.get(key).cloned()
        } else {
            None
        };
        let mut ctx = RunContext::new(run_id.clone(), root_seed);
        ctx.variant_id = Some(variant.variant_id.clone());
        let clock = CallClock::start();
        let results = run_single_variant_fit_cv(variant_plan, &mut ctx)
            .map_err(|error| error_in_variant(error, variant, variant_plan, models));
        let Some(mut results) = comparison.record(results, clock, variant, variant_plan, models)?
        else {
            continue;
        };
        ctx.collect_cross_fold_validation_scores_for_target(
            plan,
            selection_metric,
            score_target.map(|target| target.node),
        )?;
        if !ctx.score_collector.is_empty() {
            any_scores_seen = true;
        }
        // ADDITIVE prediction capture (paired with the scalar report retention below). Each per-fold
        // VALIDATION (OOF) `PredictionBlock` in this variant's transient store is captured together
        // with its id-matched y_true, plus the cross-fold OOF AVERAGE block — re-tagged with the
        // variant's id + content fingerprint. Only `Validation` blocks are captured: the transient run
        // executes FIT_CV ONLY (no Final/Test/refit), so this is OOF-only by construction, and the
        // re-tag prevents cross-variant mixing. The same values the scalar reports were computed from,
        // exposed per sample — strictly additive (the captured blocks never feed a training/feature
        // path or cross a `requires_oof` edge).
        let captured = capture_variant_validation_predictions(
            &variant.variant_id,
            variant_label.clone(),
            &ctx,
        );
        if !captured.predictions.is_empty() || !captured.oof_averages.is_empty() {
            variant_validation_predictions.push(captured);
        }
        // `cross_fold_validation_reports` emits one cross-fold OOF average PER producer. Native SELECT
        // ranks a variant by a single score, so a multi-producer DAG is ambiguous and refused rather
        // than silently ranked on whichever producer happened to be first (an explicit score-target
        // producer is a future extension). For operator-SELECT the pruned candidate has exactly one
        // terminal producer, so this guard is satisfied by construction.
        let avg_reports = ctx
            .score_collector
            .iter()
            .filter(|report| {
                report.partition == PredictionPartition::Validation
                    && score_target.is_none_or(|target| {
                        &report.producer_node == target.node
                            && target
                                .port
                                .is_none_or(|port| report.producer_port.as_deref() == Some(port))
                            && report.level == target.level
                            && (target.level != PredictionLevel::Group
                                || report.grouping_key
                                    == variant_plan.campaign.aggregation_policy.grouping_key)
                    })
                    && report
                        .fold_id
                        .as_ref()
                        .is_some_and(|fold| fold.as_str() == ranking_fold)
            })
            .collect::<Vec<_>>();
        let missing = || {
            DagMlError::OofValidation(format!(
                "variant `{}` has no prediction to compare on the common rows",
                variant.variant_id
            ))
        };
        let on_common_rows = match (score_target, avg_reports.as_slice()) {
            (Some(target), [report])
                if !target.uncompared.is_empty() && ranking_fold == CV_SCORE =>
            {
                let nodes = ctx.class_producers(selection_metric, Some(target.node));
                let reports = ctx.cv_reports(target.uncompared, &nodes)?;
                let mut reports = reports.into_iter();
                let own = reports.find(|own| own.key() == report.key());
                Some(own.ok_or_else(missing)?)
            }
            (Some(target), [report]) if !target.uncompared.is_empty() => {
                let mut average = ctx.oof_average_blocks.iter().filter(|average| {
                    let own = &average.predictions;
                    own.level == PredictionLevel::Sample
                        && own.producer_node == report.producer_node
                        && own.producer_port == report.producer_port
                        && own.fold_id == report.fold_id
                });
                let average = average.next().ok_or_else(missing)?;
                // The other criteria of a refit read these rows too.
                let mut asked = ctx.training_score_kinds.further.clone();
                asked.add(selection_metric);
                let units = Some(&ctx.global_oof_aggregation);
                let units = units.filter(|_| target.level != PredictionLevel::Sample);
                let binary =
                    ScoreMetrics::Typed(&ctx.training_score_kinds).binary_targets(target.node);
                Some(score_without_rows(
                    average,
                    target.uncompared,
                    &asked,
                    binary,
                    units,
                )?)
            }
            _ => None,
        };
        let avg_reports = match &on_common_rows {
            Some(report) => vec![report],
            None => avg_reports,
        };
        let candidate = match avg_reports.as_slice() {
            [] => None,
            _ if models.len() > 1 => Some(pooled_operator_candidate_score(
                variant,
                models,
                &ctx,
                selection_metric,
            )?),
            [report] => Some(
                (*report)
                    .clone()
                    .into_candidate_score(variant.variant_id.as_str())?,
            ),
            _ => {
                return Err(DagMlError::RuntimeValidation(format!(
                    "variant `{}` produced {} cross-fold OOF averages (multiple prediction producers); native SELECT needs a single score target",
                    variant.variant_id, avg_reports.len()
                )));
            }
        };
        // Retain this variant's VALIDATION reports (per-fold + cross-fold avg) tagged with its own
        // variant_id. The avg report's native form has `variant_id = None`, so stamp it here; the
        // per-fold reports already carry it from `apply_result_scoring`. Only Validation reports are
        // kept — the transient CV runs FIT_CV only (no Final/Test), so this is OOF-only by
        // construction, but the filter makes the report-only guarantee explicit.
        for report in &ctx.score_collector {
            if report.partition != PredictionPartition::Validation {
                continue;
            }
            let mut report = report.clone();
            report.variant_id = Some(variant.variant_id.clone());
            report.variant_label = variant_label.clone();
            retain_metric_families(&ctx.training_score_kinds, std::slice::from_mut(&mut report));
            variant_validation_reports.push(report);
        }
        if let Some(policy) = &ctx.target_domain_policy {
            crate::target_domain::validate_candidate_domains(&variant_validation_reports, policy)?;
        }
        // These scores are kept of the variants that are not chosen.
        if variants.len().max(compared) > 1 {
            measured.push(ctx.measured(
                variant_plan,
                &mut results,
                selection_metric,
                &variant.variant_id,
                variant_label,
            ));
        }
        if let Some(fits) = retained.as_deref_mut() {
            fits.record_calls(ctx.node_timings());
        }
        let name = selection_metric.name();
        if let Some(one) = candidate
            .as_ref()
            .filter(|one| !one.metrics.contains_key(name))
        {
            let reason = one.undefined(name).unwrap_or("no score was computed");
            comparison.leave_undefined(variant, name, reason);
            undefined.insert(variant.variant_id.clone(), reason.to_string());
            continue;
        }
        if let Some(fits) = retained.as_deref_mut() {
            fits.consider(candidate.as_ref(), &ranking, score_target, ctx, results);
        }
        candidates.extend(candidate);
    }
    Ok(ScoredVariants {
        reports: variant_validation_reports,
        predictions: variant_validation_predictions,
        measured,
        candidates,
        undefined,
        comparison,
        any_scores: any_scores_seen,
    })
}

/// Rank a multi-branch operator combination on the metric of the pooled OOF
/// observations, never on an unweighted mean of already-reduced branch scores.
/// This preserves RMSE's squared-error weighting, R2's global target baseline,
/// and balanced accuracy's class counts. The synthetic unit ids are scoped by
/// branch so the same physical sample in two sources is counted twice without
/// colliding; the original, id-aligned blocks remain in the audit reports.
fn pooled_operator_candidate_score(
    variant: &VariantPlan,
    models: &[OperatorVariantModel],
    ctx: &RunContext,
    metric: &Criterion,
) -> Result<CandidateScore> {
    let mut asked = ctx.training_score_kinds.further.clone();
    asked.add(metric);
    let report = if ctx.cv_repetitions.is_empty() {
        pooled_operator_report(variant, models, &ctx.oof_average_blocks, &asked)?
    } else {
        let nodes = ctx.class_producers(metric, None);
        let repetitions = ctx.scored_repetitions(&BTreeSet::new(), &nodes)?;
        let pooled = repetitions
            .iter()
            .map(|one| pooled_operator_report(variant, models, &one.oof_averages, &asked));
        let pooled = pooled.collect::<Result<Vec<_>>>()?;
        mean_of_repetitions(&pooled.iter().map(Some).collect::<Vec<_>>())?
    };
    let mut candidate = report.into_candidate_score(variant.variant_id.as_str())?;
    candidate.metadata.insert(
        "operator_branch_count".to_string(),
        serde_json::json!(models.len()),
    );
    Ok(candidate)
}

fn pooled_operator_report(
    variant: &VariantPlan,
    models: &[OperatorVariantModel],
    averages: &[OofAverageBlock],
    asked: &Scoring,
) -> Result<RegressionMetricReport> {
    let mut unit_ids = Vec::new();
    let mut predictions = Vec::new();
    let mut targets = Vec::new();
    let mut masks = Vec::new();
    let mut has_missing = false;
    let mut target_names: Option<Vec<String>> = None;
    let mut target_width: Option<usize> = None;
    for (branch_index, model) in models.iter().enumerate() {
        let key = operator_variant_active_subsequence(model, variant)?;
        let active = model.active_nodes.get(key).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "operator-SELECT branch `{}` has no active nodes for `{key}`",
                model.generator_id
            ))
        })?;
        let branch_averages = averages
            .iter()
            .filter(|average| {
                active.contains(&average.predictions.producer_node)
                    && average.predictions.level == PredictionLevel::Sample
                    && average
                        .predictions
                        .fold_id
                        .as_ref()
                        .is_some_and(|fold| fold.as_str() == "avg")
            })
            .collect::<Vec<_>>();
        let [average] = branch_averages.as_slice() else {
            return Err(DagMlError::RuntimeValidation(format!(
                "operator-SELECT variant `{}` requires exactly one sample-level OOF producer for branch `{}`; found {}",
                variant.variant_id,
                model.generator_id,
                branch_averages.len()
            )));
        };
        let block = &average.predictions;
        let truth = &average.y_true;
        let width = block.validate_shape()?;
        truth.validate_shape()?;
        if block.level != truth.level || block.unit_ids != truth.unit_ids {
            return Err(DagMlError::OofValidation(format!(
                "operator-SELECT branch `{}` has unaligned OOF predictions and targets",
                model.generator_id
            )));
        }
        if target_width.is_some_and(|previous| previous != width)
            || target_names.as_ref().is_some_and(|previous| {
                !previous.is_empty()
                    && !block.target_names.is_empty()
                    && previous != &block.target_names
            })
        {
            return Err(DagMlError::OofValidation(
                "operator-SELECT branches have incompatible target shapes or names".to_string(),
            ));
        }
        target_width = Some(width);
        if target_names.as_ref().is_none_or(Vec::is_empty) && !block.target_names.is_empty() {
            target_names = Some(block.target_names.clone());
        }
        for (row_index, (prediction, target)) in block.values.iter().zip(&truth.values).enumerate()
        {
            unit_ids.push(PredictionUnitId::Sample(SampleId::new(format!(
                "select:{branch_index}:{row_index}"
            ))?));
            predictions.push(prediction);
            targets.push(target);
            let mask = truth
                .validity_masks
                .as_ref()
                .map_or_else(|| vec![true; width], |rows| rows[row_index].clone());
            has_missing |= mask.iter().any(|valid| !valid);
            masks.push(mask);
        }
    }
    let names = target_names.unwrap_or_default();
    let pooled_predictions = AggregatedPredictionBlock {
        prediction_id: None,
        producer_node: NodeId::new("select:pooled")?,
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("avg")?),
        level: PredictionLevel::Sample,
        unit_ids: unit_ids.clone(),
        values: predictions.into_iter().collect(),
        target_names: names.clone(),
    };
    let pooled_targets = RegressionTargetBlock {
        level: PredictionLevel::Sample,
        unit_ids,
        values: targets.into_iter().collect(),
        validity_masks: has_missing.then_some(masks),
        target_names: names,
    };
    let (blocks, truth) = (&pooled_predictions, &pooled_targets);
    crate::metrics::score_aggregate_block(blocks, truth, asked, false, None)
}

/// Capture one variant's per-fold VALIDATION (OOF) predictions (paired with id-matched y_true) and
/// its cross-fold OOF AVERAGE block from a transient FIT_CV [`RunContext`], re-tagged with the
/// variant's id + content fingerprint. ADDITIVE + leakage-safe: only `Validation` blocks are read (a
/// transient run is FIT_CV-only, so no Final/Test/refit block exists), and the captured blocks are
/// copies surfaced for host display — they never feed a training/feature path. The per-fold y_true is
/// the same record `apply_result_scoring` retained for the score, found by `(producer, fold)`; a
/// prediction with no matching record is skipped (it could not have been scored either).
///
/// The matched target record covers exactly the prediction block's SAMPLE SET (see
/// `sample_targets_match_block`) but its rows may be in a DIFFERENT ORDER than `block.sample_ids` — a
/// host controller may validly emit its `regression_targets` in any order. The scoring path realigns
/// by unit id, but the host surfaces these blocks POSITIONALLY (y_pred from `block.sample_ids`/`values`
/// paired row-for-row with `regression_targets.values`), so the y_true is REBUILT in `block.sample_ids`
/// order here — exactly as [`oof_average_block`](crate::metrics) does for the avg — so a host pairs
/// y_pred ↔ y_true per sample without re-sorting.
pub(crate) fn capture_variant_validation_predictions(
    variant_id: &VariantId,
    variant_label: Option<String>,
    ctx: &RunContext,
) -> VariantValidationPredictions {
    capture_scored_predictions(variant_id, variant_label, ctx, |partition| {
        *partition == PredictionPartition::Validation
    })
}

/// [`capture_variant_validation_predictions`] for the partitions that `keep` accepts.
pub(crate) fn capture_scored_predictions(
    variant_id: &VariantId,
    variant_label: Option<String>,
    ctx: &RunContext,
    keep: impl Fn(&PredictionPartition) -> bool,
) -> VariantValidationPredictions {
    let mut predictions = Vec::new();
    let mut regression_targets = Vec::new();
    let mut unscored = Vec::new();
    for block in ctx.prediction_store.blocks() {
        if !keep(&block.partition) {
            continue;
        }
        let Some(record) = ctx.regression_target_records.iter().find(|record| {
            record.producer_node == block.producer_node
                && record.producer_port == block.producer_port
                && record.partition == block.partition
                && record.fold_id == block.fold_id
        }) else {
            if block.partition == PredictionPartition::Test {
                unscored.push(block.clone());
            }
            continue;
        };
        predictions.push(block.clone());
        regression_targets.push(target_block_aligned_to_samples(
            &block.sample_ids,
            &record.block,
        ));
    }
    VariantValidationPredictions {
        variant_id: variant_id.clone(),
        variant_label,
        predictions,
        regression_targets,
        unscored,
        classification_probabilities: ctx
            .classification_probability_blocks
            .iter()
            .filter(|block| keep(&block.partition))
            .cloned()
            .collect(),
        // A target/group global OOF aggregate is appended after its source sample average.  Prefer
        // that semantic score surface when present; legacy/sample-only executions retain the
        // historical first average unchanged.
        oof_average: ctx
            .oof_average_blocks
            .iter()
            .rev()
            .find(|block| block.predictions.level != PredictionLevel::Sample)
            .cloned()
            .or_else(|| ctx.oof_average_blocks.first().cloned()),
        oof_averages: ctx.oof_average_blocks.clone(),
    }
}

/// Rebuild a per-fold VALIDATION `y_true` block in `sample_ids` ORDER so a host can pair it
/// POSITIONALLY with the prediction block's `values` (the host surfaces direct prediction/target pairs
/// by row position, not by id). `targets` covers exactly the same SAMPLE SET as `sample_ids` (the
/// `sample_targets_match_block` precondition under which this record was retained), so every sample has
/// a row; a missing one would indicate a broken invariant, so the original block is returned unchanged
/// rather than dropping rows. Mirrors the avg realignment in [`oof_average_block`](crate::metrics).
fn target_block_aligned_to_samples(
    sample_ids: &[SampleId],
    targets: &RegressionTargetBlock,
) -> RegressionTargetBlock {
    let value_by_sample: NameMap<&SampleId, &[f64]> = targets
        .unit_ids
        .iter()
        .zip(&targets.values)
        .filter_map(|(unit_id, row)| match unit_id {
            PredictionUnitId::Sample(sample_id) => Some((sample_id, row)),
            _ => None,
        })
        .collect();
    if sample_ids
        .iter()
        .any(|sample_id| !value_by_sample.contains_key(sample_id))
    {
        return targets.clone();
    }
    let mask_by_sample = targets.validity_masks.as_ref().map(|masks| {
        targets
            .unit_ids
            .iter()
            .zip(masks)
            .filter_map(|(unit, mask)| match unit {
                PredictionUnitId::Sample(sample) => Some((sample, mask)),
                _ => None,
            })
            .collect::<NameMap<_, _>>()
    });
    RegressionTargetBlock {
        validity_masks: mask_by_sample.map(|masks| {
            sample_ids
                .iter()
                .map(|sample| masks[sample].clone())
                .collect()
        }),
        level: PredictionLevel::Sample,
        unit_ids: sample_ids
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        values: sample_ids
            .iter()
            .map(|sample_id| value_by_sample[sample_id])
            .collect(),
        target_names: targets.target_names.clone(),
    }
}

#[cfg(test)]
mod explain_contract_tests {
    use super::*;

    fn block(method: &str) -> ExplanationBlock {
        ExplanationBlock {
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            method: method.to_string(),
            target_name: Some("y".to_string()),
            payload: serde_json::json!({"feature_importance": [0.5, 0.3, 0.2]}),
        }
    }

    #[test]
    fn validates_well_formed_explanation() {
        assert!(block("shap").validate().is_ok());
    }

    #[test]
    fn rejects_empty_method() {
        assert!(block("  ").validate().is_err());
    }

    #[test]
    fn rejects_empty_target_name() {
        let mut b = block("shap");
        b.target_name = Some(String::new());
        assert!(b.validate().is_err());
    }

    #[test]
    fn round_trips_through_json() {
        let b = block("permutation_importance");
        let json = serde_json::to_string(&b).expect("serialize");
        let parsed: ExplanationBlock = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, b);
        // `target_name` is omitted when absent.
        let mut without = block("shap");
        without.target_name = None;
        let json = serde_json::to_string(&without).expect("serialize");
        assert!(!json.contains("target_name"));
    }
}

#[cfg(test)]
mod tests;
