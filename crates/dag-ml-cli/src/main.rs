use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command as ProcessCommand, Stdio};
use std::rc::Rc;
use std::sync::{
    mpsc::{self, Receiver, RecvTimeoutError},
    Mutex,
};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use dag_ml_arrow::{ArrowPredictionCacheStore, ARROW_PREDICTION_CACHE_MANIFEST_FILE};
use dag_ml_core::{
    build_execution_bundle, build_execution_bundle_with_prediction_contracts, build_execution_plan,
    build_openlineage_run_event_from_package_files, build_research_provenance_package,
    compile_operator_variant_models, compile_pipeline_dsl,
    compile_pipeline_dsl_with_controller_registry, compile_pipeline_dsl_with_generation,
    compile_pipeline_dsl_with_generation_and_controller_registry, enumerate_operator_variants,
    oof_campaign_fingerprint, parse_pipeline_dsl_json, plan_oof_partition_mode,
    pruned_plan_for_operator_models, regression_report_to_candidate_score,
    score_regression_aggregated_block, score_regression_prediction_block,
    select_best_operator_variant_outcome_from_models, select_best_variant_outcome_by_cv,
    select_candidate, select_candidate_groups, validate_oof_campaign,
    validate_research_provenance_package_files, AggregatedPredictionBlock, ArtifactId,
    ArtifactMaterializationRequest, BundleId, BundlePredictionCachePayload,
    BundlePredictionCachePayloadSet, BundlePredictionCacheRecord, BundlePredictionRequirement,
    BundleReplayExecution, CacheNamespace, CampaignSpec, CandidateScore,
    ColumnarPredictionCacheStore, ControllerId, ControllerManifest, ControllerRegistry, DagMlError,
    DataRequestPartition, ExecutionBundle, ExplanationBlock, ExplicitPhaseDataProvider,
    ExternalDataPlanEnvelope, FileArtifactManifestStore, FileArtifactPayloadStore,
    FilePredictionCacheStore, GraphSpec, HandleKind, HandleRef, HostHpoCandidateControllerFactory,
    HostHpoCandidateProviderFactory, HostHpoCheckpoint, HostHpoProgress, HostHpoProposalSource,
    HostHpoResumeOptions, HostHpoSearchRequest, HostHpoSearchStatus, InMemoryArtifactStore,
    InMemoryDataProvider, LineageId, LineageRecord, LossSpec, MetricObjective, MetricSpec, NodeId,
    NodeResult, NodeTask, OofCampaign, OperatorVariantModel, ParallelScheduler, Phase,
    PipelineDslSpec, PortableArtifactBridgeResult, PortableArtifactBridgeTask,
    PortablePredictorPackage, PredictionBlock, PredictionLevel, PredictionPartition,
    PredictionUnitId, RefitArtifactRecord, RegressionMetricKind, RegressionMetricReport,
    RegressionTargetBlock, ReplayPhaseRequest, ResearchProvenancePackage, RunContext, RunId,
    RuntimeArtifactStore, RuntimeController, RuntimeControllerRegistry, RuntimeDataProvider,
    RuntimePredictionCacheStore, RuntimeTunerSession, SampleId, SelectionDecision, SelectionMetric,
    SelectionPolicy, SequentialScheduler, TrainingRequest, TrainingResourceLimits, VariantId,
};
use serde::{Deserialize, Serialize};

mod commands;
mod cv_refit;
mod host_hpo;
mod process_adapter;

use commands::Cli;
#[cfg(test)]
use commands::Command;
use cv_refit::{
    build_bundle_from_captured_refit, build_bundle_from_cv_then_captured_refit,
    build_bundle_from_cv_with_refit_count, replay_envelope_map_for_bundle,
    CapturedRefitBundleInput,
};
#[cfg(test)]
use cv_refit::{
    build_bundle_from_cv_with_optional_refit, oof_prediction_cache_payloads, oof_prediction_caches,
    oof_prediction_requirements, oof_prediction_summary,
};
use host_hpo::run_host_hpo_cli;
use process_adapter::{
    configured_persistent_process_workers, observed_persistent_process_worker_count,
    observed_process_worker_count, persistent_process_runtime_controllers,
    process_adapter_runtime_config, process_runtime_controllers_for_mode,
    require_portable_process_adapter,
};
#[cfg(test)]
use process_adapter::{
    is_transient_spawn_error, spawn_adapter_with_retry, PersistentProcessRuntimeController,
    PersistentProcessSession, ProcessAdapterRuntimeConfig, PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS,
};

// A model fit can legitimately take hours. Keep execution unbounded unless the
// caller explicitly opts into a process timeout with --process-timeout-ms.
const DEFAULT_PROCESS_TIMEOUT_MS: u64 = 0;
/// Detached, prediction-only replay shared by Package V2 and V3. There are no
/// sidecar/mock handles, fitting flags or host-selected scheduler on this route.
#[derive(Debug, clap::Args)]
struct LoadedProcessReplayArgs {
    #[arg(long)]
    package: PathBuf,
    #[arg(long)]
    request: PathBuf,
    /// Exact native map of requirement keys to current, target-free envelopes.
    #[arg(long)]
    envelopes: PathBuf,
    /// Independently installed current manifests, never inferred from a package.
    #[arg(long)]
    trusted_controllers: PathBuf,
    #[arg(long)]
    adapter: PathBuf,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long, default_value = "outcome:cli.loaded.replay")]
    outcome_id: String,
    #[arg(long, default_value = "run:cli.loaded.replay")]
    run_id: String,
    #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
    process_timeout_ms: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum CliScheduler {
    Sequential,
    Parallel,
}

impl CliScheduler {
    fn label(self) -> &'static str {
        match self {
            Self::Sequential => "sequential",
            Self::Parallel => "parallel",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum CliPredictionBlockKind {
    Sample,
    Aggregated,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum CliPredictionCacheStoreFormat {
    Json,
    Arrow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum CliRegressionMetricKind {
    Mse,
    Rmse,
    Mae,
    R2,
}

impl From<CliRegressionMetricKind> for RegressionMetricKind {
    fn from(value: CliRegressionMetricKind) -> Self {
        match value {
            CliRegressionMetricKind::Mse => Self::Mse,
            CliRegressionMetricKind::Rmse => Self::Rmse,
            CliRegressionMetricKind::Mae => Self::Mae,
            CliRegressionMetricKind::R2 => Self::R2,
        }
    }
}

/// Metric that native variant SELECT optimizes when the caller does not pin a variant. `rmse`
/// (minimized) is the default for regression; `accuracy` / `balanced_accuracy` (maximized) are for
/// classification. `balanced_accuracy` mirrors nirs4all's default classification ranking metric — the
/// clap value uses the SAME underscore spelling as the core metric name / Python `parse_selection_metric`
/// / legacy `_resolve_effective_metric`, so the host passes one string verbatim across every surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum CliVariantSelectionMetric {
    Rmse,
    Accuracy,
    #[value(name = "balanced_accuracy")]
    BalancedAccuracy,
}

impl From<CliVariantSelectionMetric> for RegressionMetricKind {
    fn from(value: CliVariantSelectionMetric) -> Self {
        match value {
            CliVariantSelectionMetric::Rmse => Self::Rmse,
            CliVariantSelectionMetric::Accuracy => Self::Accuracy,
            CliVariantSelectionMetric::BalancedAccuracy => Self::BalancedAccuracy,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SchedulerConfig {
    scheduler: CliScheduler,
    workers: usize,
}

impl SchedulerConfig {
    fn new(scheduler: CliScheduler, workers: usize) -> Result<Self> {
        if workers == 0 {
            bail!("--scheduler-workers must be at least 1");
        }
        Ok(Self { scheduler, workers })
    }
}

fn execute_campaign_phase_with_scheduler(
    scheduler: SchedulerConfig,
    plan: &dag_ml_core::ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    ctx: &mut RunContext,
    phase: Phase,
) -> Result<Vec<NodeResult>> {
    match scheduler.scheduler {
        CliScheduler::Sequential => Ok(SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                plan,
                controllers,
                data_provider,
                ctx,
                phase,
            )?),
        CliScheduler::Parallel => Ok(ParallelScheduler::new(scheduler.workers)?
            .execute_campaign_phase_with_data_provider(
                plan,
                controllers,
                data_provider,
                ctx,
                phase,
            )?),
    }
}

fn execute_campaign_phase_with_artifact_store_and_scheduler(
    scheduler: SchedulerConfig,
    plan: &dag_ml_core::ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    artifact_store: &mut InMemoryArtifactStore,
    ctx: &mut RunContext,
    phase: Phase,
) -> Result<Vec<NodeResult>> {
    match scheduler.scheduler {
        CliScheduler::Sequential => Ok(SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                plan,
                controllers,
                data_provider,
                artifact_store,
                ctx,
                phase,
            )?),
        CliScheduler::Parallel => Ok(ParallelScheduler::new(scheduler.workers)?
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                plan,
                controllers,
                data_provider,
                artifact_store,
                ctx,
                phase,
            )?),
    }
}

fn execute_bundle_replay_with_scheduler(
    scheduler: SchedulerConfig,
    replay: BundleReplayExecution<'_>,
    ctx: &mut RunContext,
) -> Result<Vec<NodeResult>> {
    match scheduler.scheduler {
        CliScheduler::Sequential => Ok(SequentialScheduler.execute_bundle_replay(replay, ctx)?),
        CliScheduler::Parallel => {
            Ok(ParallelScheduler::new(scheduler.workers)?.execute_bundle_replay(replay, ctx)?)
        }
    }
}

/// Install the ADR-12 `tracing` sink driven by `RUST_LOG`. Emits JSON-logfmt span
/// events to stderr. No-op when `RUST_LOG` is unset/empty or a global subscriber
/// is already installed, so ordinary runs stay quiet.
fn init_tracing() {
    use tracing_subscriber::fmt::format::FmtSpan;
    use tracing_subscriber::{fmt, EnvFilter};
    let Ok(filter) = EnvFilter::try_from_default_env() else {
        return;
    };
    let _ = fmt()
        .json()
        .with_env_filter(filter)
        .with_span_events(FmtSpan::CLOSE)
        .with_writer(std::io::stderr)
        .try_init();
}

fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    if let Some(library) = &cli.methods_library {
        process_adapter::configure_methods_runtime(library)?;
    }
    commands::run(cli.command)
}

#[derive(Debug, Serialize)]
struct RegressionScoreCliOutput {
    pub report: RegressionMetricReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_score: Option<CandidateScore>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BundleBuildSpec {
    pub bundle_id: BundleId,
    #[serde(default)]
    pub selected_variant_id: Option<VariantId>,
    #[serde(default)]
    pub selections: BTreeMap<String, SelectionDecision>,
    #[serde(default)]
    pub refit_artifacts: Vec<RefitArtifactRecord>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

struct SklearnComplexDemoSummary {
    sample_count: usize,
    oof_column_count: usize,
    branch_selection_count: usize,
    selected_merge_node: String,
}

fn validate_sklearn_complex_demo(
    campaign: &OofCampaign,
    report: &serde_json::Value,
) -> Result<SklearnComplexDemoSummary> {
    let matrix = validate_oof_campaign(campaign)?;
    let sample_count = json_usize(report, "sample_count")?;
    if sample_count != matrix.sample_ids.len() {
        bail!(
            "report sample_count={} but OOF campaign has {} sample(s)",
            sample_count,
            matrix.sample_ids.len()
        );
    }
    if json_usize(report, "observation_count")? < sample_count {
        bail!("observation_count must be greater than or equal to sample_count");
    }

    let policy = SelectionPolicy {
        id: "select:sklearn_complex.rmse".to_string(),
        metric: SelectionMetric {
            name: "rmse".to_string(),
            objective: MetricObjective::Minimize,
        },
        required_metric_level: Some(dag_ml_core::PredictionLevel::Sample),
        require_finite: true,
        evaluation_scope: None,
        refit_slot_plan: None,
        requested_rank: None,
        stacking_fit_contract: None,
        reduction_id: None,
    };
    let branch_candidates = metric_candidates(report, "branch_variant_metrics")?;
    let branch_groups = branch_groups_from_report(report)?;
    let branch_decisions = select_candidate_groups(&policy, &branch_candidates, &branch_groups)?;
    assert_report_branch_selections(report, &branch_decisions)?;

    let merge_candidates = metric_candidates(report, "merge_variant_metrics")?;
    let merge_decision = select_candidate(&policy, &merge_candidates)?;
    assert_report_merge_selection(report, &merge_decision)?;
    assert_report_refit_contract(report, &branch_decisions, &merge_decision)?;
    assert_report_leakage_controls(report)?;

    Ok(SklearnComplexDemoSummary {
        sample_count,
        oof_column_count: matrix.columns.len(),
        branch_selection_count: branch_decisions.len(),
        selected_merge_node: merge_decision.selected_candidate_id,
    })
}

fn metric_candidates(report: &serde_json::Value, key: &str) -> Result<Vec<CandidateScore>> {
    let metrics = report
        .get(key)
        .and_then(serde_json::Value::as_object)
        .with_context(|| format!("report `{key}` must be an object"))?;
    metrics
        .iter()
        .map(|(candidate_id, metrics)| {
            let metrics = metrics.as_object().with_context(|| {
                format!("report `{key}.{candidate_id}` must be a metric object")
            })?;
            Ok(CandidateScore {
                candidate_id: candidate_id.clone(),
                metrics: metrics
                    .iter()
                    .map(|(name, value)| {
                        let value = value.as_f64().with_context(|| {
                            format!("metric `{key}.{candidate_id}.{name}` must be numeric")
                        })?;
                        Ok((name.clone(), value))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()?,
                metadata: BTreeMap::from([(
                    "metric_level".to_string(),
                    serde_json::Value::String("sample".to_string()),
                )]),
            })
        })
        .collect()
}

fn branch_groups_from_report(report: &serde_json::Value) -> Result<BTreeMap<String, Vec<String>>> {
    let groups = report
        .pointer("/sklearn_workflow/branch_variants")
        .and_then(serde_json::Value::as_object)
        .with_context(|| "report sklearn_workflow.branch_variants must be an object")?;
    groups
        .iter()
        .map(|(group_id, candidates)| {
            let candidates = candidates.as_array().with_context(|| {
                format!("report sklearn_workflow.branch_variants.{group_id} must be an array")
            })?;
            Ok((
                group_id.clone(),
                candidates
                    .iter()
                    .map(|candidate| {
                        candidate
                            .as_str()
                            .map(ToString::to_string)
                            .with_context(|| {
                                format!(
                                    "report sklearn_workflow.branch_variants.{group_id} must contain strings"
                                )
                            })
                    })
                    .collect::<Result<Vec<_>>>()?,
            ))
        })
        .collect()
}

fn assert_report_branch_selections(
    report: &serde_json::Value,
    decisions: &BTreeMap<String, SelectionDecision>,
) -> Result<()> {
    let selected = report
        .get("selected_branch_variants")
        .and_then(serde_json::Value::as_object)
        .with_context(|| "report selected_branch_variants must be an object")?;
    if selected.len() != decisions.len() {
        bail!(
            "report has {} branch selection(s), core recomputed {}",
            selected.len(),
            decisions.len()
        );
    }
    for (branch_id, decision) in decisions {
        let reported = selected
            .get(branch_id)
            .with_context(|| format!("report missing selected branch `{branch_id}`"))?;
        let reported_node = json_string_at(reported, "producer_node")?;
        if reported_node != decision.selected_candidate_id {
            bail!(
                "branch `{branch_id}` selected `{reported_node}` in report but core selected `{}`",
                decision.selected_candidate_id
            );
        }
        let reported_score = json_f64_at(reported, "/score/rmse")?;
        assert_close(
            reported_score,
            decision.selected_score,
            &format!("branch `{branch_id}` selected rmse"),
        )?;
    }
    Ok(())
}

fn assert_report_merge_selection(
    report: &serde_json::Value,
    decision: &SelectionDecision,
) -> Result<()> {
    let selected = report
        .get("selected_merge_variant")
        .with_context(|| "report missing selected_merge_variant")?;
    let reported_node = json_string_at(selected, "producer_node")?;
    if reported_node != decision.selected_candidate_id {
        bail!(
            "report selected merge `{reported_node}` but core selected `{}`",
            decision.selected_candidate_id
        );
    }
    let reported_score = json_f64_at(selected, "/score/rmse")?;
    assert_close(
        reported_score,
        decision.selected_score,
        "merge selected rmse",
    )
}

fn assert_report_refit_contract(
    report: &serde_json::Value,
    branch_decisions: &BTreeMap<String, SelectionDecision>,
    merge_decision: &SelectionDecision,
) -> Result<()> {
    let final_refit = report
        .get("final_refit")
        .with_context(|| "report missing final_refit")?;
    let reported_base_nodes = final_refit
        .get("selected_base_nodes")
        .and_then(serde_json::Value::as_array)
        .with_context(|| "report final_refit.selected_base_nodes must be an array")?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(ToString::to_string)
                .with_context(|| "final_refit.selected_base_nodes must contain strings")
        })
        .collect::<Result<BTreeSet<_>>>()?;
    let expected_base_nodes = branch_decisions
        .values()
        .map(|decision| decision.selected_candidate_id.clone())
        .collect::<BTreeSet<_>>();
    if reported_base_nodes != expected_base_nodes {
        bail!("final_refit selected_base_nodes do not match core branch selections");
    }
    let selected_merge_node = json_string_at(final_refit, "selected_merge_node")?;
    if selected_merge_node != merge_decision.selected_candidate_id {
        bail!(
            "final_refit selected merge `{selected_merge_node}` but core selected `{}`",
            merge_decision.selected_candidate_id
        );
    }
    let sample_count = json_usize(report, "sample_count")?;
    let merge_refit_samples = json_usize_at(final_refit, "merge_refit_samples")?;
    if merge_refit_samples != sample_count {
        bail!(
            "final_refit merge_refit_samples={merge_refit_samples} but sample_count={sample_count}"
        );
    }

    let raw_shape = report
        .get("original_sample_feature_shape")
        .and_then(serde_json::Value::as_array)
        .with_context(|| "report original_sample_feature_shape must be an array")?;
    let raw_width = raw_shape
        .get(1)
        .and_then(serde_json::Value::as_u64)
        .with_context(|| "report original_sample_feature_shape[1] must be an integer")?
        as usize;
    let original_mode = report
        .pointer("/selected_merge_variant/original_feature_mode")
        .and_then(serde_json::Value::as_str)
        .with_context(|| "report selected_merge_variant.original_feature_mode must be a string")?;
    let expected_width = match original_mode {
        "none" => branch_decisions.len(),
        "metadata" => branch_decisions.len() + 4,
        "all" => branch_decisions.len() + raw_width,
        other => bail!("unknown selected merge original_feature_mode `{other}`"),
    };
    let reported_width = json_usize_at(final_refit, "merge_refit_features")?;
    if reported_width != expected_width {
        bail!("final_refit merge_refit_features={reported_width} but expected {expected_width}");
    }
    Ok(())
}

fn assert_report_leakage_controls(report: &serde_json::Value) -> Result<()> {
    let controls = report
        .get("leakage_controls")
        .and_then(serde_json::Value::as_object)
        .with_context(|| "report leakage_controls must be an object")?;
    for key in [
        "split_unit",
        "group_boundary",
        "validation_augmentation",
        "branch_selection",
        "merge_selection",
        "stacking_features",
        "heterogeneous_merge",
        "aggregation",
        "refit",
    ] {
        if !controls.contains_key(key) {
            bail!("report leakage_controls missing `{key}`");
        }
    }
    if controls
        .get("validation_augmentation")
        .and_then(serde_json::Value::as_str)
        != Some("disabled")
    {
        bail!("report leakage_controls.validation_augmentation must be disabled");
    }
    Ok(())
}

fn json_usize(value: &serde_json::Value, key: &str) -> Result<usize> {
    value
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .map(|value| value as usize)
        .with_context(|| format!("report `{key}` must be an integer"))
}

fn json_usize_at(value: &serde_json::Value, key: &str) -> Result<usize> {
    value
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .map(|value| value as usize)
        .with_context(|| format!("report field `{key}` must be an integer"))
}

fn json_string_at(value: &serde_json::Value, key: &str) -> Result<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(ToString::to_string)
        .with_context(|| format!("report field `{key}` must be a string"))
}

fn json_f64_at(value: &serde_json::Value, pointer: &str) -> Result<f64> {
    value
        .pointer(pointer)
        .and_then(serde_json::Value::as_f64)
        .with_context(|| format!("report field `{pointer}` must be numeric"))
}

fn assert_close(actual: f64, expected: f64, label: &str) -> Result<()> {
    let tolerance = 1.0e-12_f64.max(expected.abs() * 1.0e-12);
    if (actual - expected).abs() > tolerance {
        bail!("{label} mismatch: report={actual}, core={expected}");
    }
    Ok(())
}

fn mock_runtime_controllers(
    plan: &dag_ml_core::ExecutionPlan,
) -> Result<RuntimeControllerRegistry> {
    mock_runtime_controllers_with_options(plan, false)
}

fn mock_runtime_controllers_with_refit_artifacts(
    plan: &dag_ml_core::ExecutionPlan,
) -> Result<RuntimeControllerRegistry> {
    mock_runtime_controllers_with_options(plan, true)
}

fn mock_runtime_controllers_with_options(
    plan: &dag_ml_core::ExecutionPlan,
    emit_refit_artifacts: bool,
) -> Result<RuntimeControllerRegistry> {
    let mut registry = RuntimeControllerRegistry::new();
    for controller_id in plan.controller_manifests.keys() {
        registry.register(Box::new(CliMockController {
            id: controller_id.clone(),
            emit_refit_artifact: emit_refit_artifacts,
        }))?;
    }
    Ok(registry)
}

/// Run the owning native loaded-package replay, with all contract refusals
/// completed before the adapter handshake can start any persistent worker.
fn run_loaded_process_replay(args: LoadedProcessReplayArgs, refit_v3: bool) -> Result<()> {
    let request = read_external_contract(
        &args.request,
        "loaded package replay request",
        dag_ml_core::TrainingReplayRequest::from_json,
    )?;
    if request.phase != Phase::Predict {
        bail!("loaded process replay admits PREDICT only; FIT/REFIT/EXPLAIN are refused");
    }
    let envelopes: BTreeMap<String, ExternalDataPlanEnvelope> =
        read_json(&args.envelopes, "loaded replay envelope map")?;
    if envelopes.keys().collect::<BTreeSet<_>>()
        != request.data_envelope_keys.iter().collect::<BTreeSet<_>>()
    {
        bail!("loaded replay envelopes must exactly cover the signed request keys");
    }
    for envelope in envelopes.values() {
        envelope.validate()?;
        if envelope.target_content_fingerprint.is_some()
            || envelope.predict_cohort.as_ref().is_none_or(|cohort| {
                cohort.role != dag_ml_core::PredictCohortRole::Inference
                    || cohort.target_content_fingerprint.is_some()
            })
        {
            bail!("loaded process replay requires explicit target-free inference cohorts");
        }
    }
    let manifests: Vec<ControllerManifest> = read_json(
        &args.trusted_controllers,
        "independently trusted replay manifests",
    )?;
    let mut trusted = ControllerRegistry::new();
    for manifest in manifests {
        trusted.register(manifest)?;
    }
    let run_id = RunId::new(args.run_id.clone())?;
    // Native outcome identifiers use the same strict identifier grammar.
    RunId::new(args.outcome_id.clone())?;
    let mut provider = InMemoryDataProvider::new(ControllerId::new("controller:data.provider")?);
    for envelope in envelopes.values() {
        provider.register_envelope(envelope.clone())?;
    }
    let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1)?;
    let config = process_adapter_runtime_config(1, args.process_timeout_ms, 0)?;
    if refit_v3 {
        let package = read_external_contract(
            &args.package,
            "portable refit Package V3",
            dag_ml_core::PortableRefitPackageV3::from_json,
        )?;
        dag_ml_core::validate_runtime_controller_manifests(
            &package.outcome.effective_plan,
            &trusted,
        )?;
        dag_ml_core::preflight_loaded_portable_refit_replay_v3(&package, &request, &envelopes)?;
        require_portable_process_adapter(&args.adapter)?;
        let controllers = process_runtime_controllers_for_mode(
            &package.outcome.effective_plan,
            args.adapter,
            true,
            config,
            scheduler,
        )?;
        let outcome = dag_ml_core::execute_loaded_portable_refit_replay_v3(
            dag_ml_core::LoadedPortableRefitReplayInputV3 {
                package: &package,
                request: &request,
                outcome_id: args.outcome_id,
                run_id,
                controllers: &controllers,
                data_provider: &provider,
                data_envelopes: &envelopes,
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            },
        )?;
        emit_json(
            args.output.as_ref(),
            &outcome,
            "native loaded Package V3 replay",
        )?;
    } else {
        let package = read_external_contract(
            &args.package,
            "portable predictor package",
            PortablePredictorPackage::from_json,
        )?;
        dag_ml_core::validate_runtime_controller_manifests(&package.effective_plan, &trusted)?;
        dag_ml_core::preflight_loaded_predictor_replay(&package, &request, &envelopes)?;
        // No fake handles, RDS sidecars or Python objects can satisfy a portable
        // archive. Native RAW payloads are hydrated by the existing scheduler.
        let predictor = dag_ml_core::LoadedPredictor::new(package, BTreeMap::new())?;
        require_portable_process_adapter(&args.adapter)?;
        let controllers = process_runtime_controllers_for_mode(
            &predictor.package().effective_plan,
            args.adapter,
            true,
            config,
            scheduler,
        )?;
        let outcome = dag_ml_core::execute_loaded_predictor_replay(
            dag_ml_core::LoadedPredictorReplayInput {
                predictor: &predictor,
                request: &request,
                outcome_id: args.outcome_id,
                run_id,
                controllers: &controllers,
                data_provider: &provider,
                data_envelopes: &envelopes,
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            },
        )?;
        emit_json(
            args.output.as_ref(),
            &outcome,
            "native loaded predictor replay",
        )?;
    }
    Ok(())
}

fn host_artifact_store(
    plan: &dag_ml_core::ExecutionPlan,
    bundle: &ExecutionBundle,
    path: &Path,
) -> Result<InMemoryArtifactStore> {
    bundle.validate_against_plan(plan)?;
    let handles: BTreeMap<ArtifactId, HandleRef> =
        read_json(&path.to_path_buf(), "host sidecar artifact handles")?;
    let expected = bundle
        .refit_artifacts
        .iter()
        .map(|artifact| artifact.artifact.id.clone())
        .collect::<BTreeSet<_>>();
    let supplied = handles.keys().cloned().collect::<BTreeSet<_>>();
    if supplied != expected {
        bail!(
            "host sidecar artifact handles must exactly cover bundle refit artifacts (expected {expected:?}, supplied {supplied:?})"
        );
    }
    let mut store = InMemoryArtifactStore::new();
    for artifact in &bundle.refit_artifacts {
        store.register(artifact, handles[&artifact.artifact.id].clone())?;
    }
    Ok(store)
}

fn mock_artifact_store(
    plan: &dag_ml_core::ExecutionPlan,
    bundle: &ExecutionBundle,
) -> Result<InMemoryArtifactStore> {
    bundle.validate_against_plan(plan)?;
    let mut store = InMemoryArtifactStore::new();
    for artifact in &bundle.refit_artifacts {
        let node_plan = plan.node_plans.get(&artifact.node_id).with_context(|| {
            format!(
                "bundle artifact `{}` references unknown node `{}`",
                artifact.artifact.id, artifact.node_id
            )
        })?;
        let kind = if matches!(node_plan.kind, dag_ml_core::NodeKind::Model) {
            HandleKind::Model
        } else {
            HandleKind::Artifact
        };
        store.register(
            artifact,
            HandleRef {
                handle: stable_handle(artifact.artifact.id.as_str()),
                kind,
                owner_controller: artifact.controller_id.clone(),
            },
        )?;
    }
    Ok(store)
}

fn parse_phase(value: &str) -> Result<Phase> {
    match value {
        "COMPILE" => Ok(Phase::Compile),
        "PLAN" => Ok(Phase::Plan),
        "FIT_CV" => Ok(Phase::FitCv),
        "SELECT" => Ok(Phase::Select),
        "REFIT" => Ok(Phase::Refit),
        "PREDICT" => Ok(Phase::Predict),
        "EXPLAIN" => Ok(Phase::Explain),
        _ => bail!("unsupported phase `{value}`"),
    }
}

fn stable_handle(value: &str) -> u64 {
    value.bytes().fold(17u64, |acc, byte| {
        acc.wrapping_mul(31).wrapping_add(byte as u64)
    })
}

fn build_plan_from_paths(
    graph: &PathBuf,
    campaign: &PathBuf,
    controllers: &PathBuf,
    plan_id: String,
) -> Result<dag_ml_core::ExecutionPlan> {
    let graph_spec = read_external_contract(graph, "graph", GraphSpec::from_json)?;
    let campaign_spec = read_external_contract(campaign, "campaign", CampaignSpec::from_json)?;
    let registry = controller_registry_from_path(controllers)?;
    build_execution_plan(plan_id, graph_spec, campaign_spec, &registry)
        .with_context(|| "failed to build execution plan")
}

fn build_plan_from_dsl_path(
    dsl: &PathBuf,
    controllers: &PathBuf,
    plan_id: String,
) -> Result<dag_ml_core::ExecutionPlan> {
    Ok(build_plan_and_operator_models_from_dsl_path(dsl, controllers, plan_id)?.0)
}

/// Build a plan from a pipeline DSL AND lower its (flat, single) operator generator into operator
/// variant models, off the SAME spec the plan is compiled from. The models are empty when the spec
/// has no operator generator; the cv-refit path uses them to route native operator-SELECT.
fn build_plan_and_operator_models_from_dsl_path(
    dsl: &PathBuf,
    controllers: &PathBuf,
    plan_id: String,
) -> Result<(dag_ml_core::ExecutionPlan, Vec<OperatorVariantModel>)> {
    let spec = read_pipeline_dsl_json(dsl)?;
    let registry = controller_registry_from_path(controllers)?;
    let operator_variant_models = compile_operator_variant_models(&spec).with_context(|| {
        format!(
            "failed to lower operator variant models at {}",
            dsl.display()
        )
    })?;
    let compiled =
        compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
            .with_context(|| format!("failed to compile pipeline DSL at {}", dsl.display()))?;
    let plan = build_execution_plan(
        plan_id,
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .with_context(|| {
        format!(
            "failed to build execution plan from pipeline DSL at {}",
            dsl.display()
        )
    })?;
    Ok((plan, operator_variant_models))
}

/// Build a plan from a pipeline DSL, first applying plan-time data-aware branch
/// fan-out against the training envelope. Any auto-separation branch step in the
/// DSL is expanded into one concrete branch per discovered partition value
/// BEFORE compile/plan, since the envelope (which carries the metadata/tag
/// values) is not visible at compile or `build_execution_plan` time. Specs with
/// no auto-separation branch compile identically to `build_plan_from_dsl_path`.
///
/// Also lowers the (flat, single) operator generator into operator variant models off the SAME
/// (fanned-out) spec — so the active node ids match the compiled graph — for native operator-SELECT
/// routing; the models are empty when the spec has no operator generator.
fn build_plan_and_operator_models_from_dsl_path_with_envelope(
    dsl: &PathBuf,
    controllers: &PathBuf,
    envelope: &ExternalDataPlanEnvelope,
    plan_id: String,
) -> Result<(dag_ml_core::ExecutionPlan, Vec<OperatorVariantModel>)> {
    let spec = read_pipeline_dsl_json(dsl)?;
    let spec = dag_ml_core::fan_out_data_aware_branches(&spec, envelope).with_context(|| {
        format!(
            "failed to fan out data-aware branches for pipeline DSL at {}",
            dsl.display()
        )
    })?;
    let registry = controller_registry_from_path(controllers)?;
    let operator_variant_models = compile_operator_variant_models(&spec).with_context(|| {
        format!(
            "failed to lower operator variant models at {}",
            dsl.display()
        )
    })?;
    let compiled =
        compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
            .with_context(|| format!("failed to compile pipeline DSL at {}", dsl.display()))?;
    let plan = build_execution_plan(
        plan_id,
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .with_context(|| {
        format!(
            "failed to build execution plan from pipeline DSL at {}",
            dsl.display()
        )
    })?;
    Ok((plan, operator_variant_models))
}

fn data_provider_for_training_envelope(
    plan: &dag_ml_core::ExecutionPlan,
    envelope: ExternalDataPlanEnvelope,
) -> Result<InMemoryDataProvider> {
    plan.campaign
        .validate_data_envelope_relations(&envelope)
        .with_context(|| "training data envelope relations violate campaign folds")?;
    InMemoryDataProvider::with_envelope(ControllerId::new("controller:data.provider")?, envelope)
        .with_context(|| "failed to register training data envelope")
}

fn controller_registry_from_path(path: &PathBuf) -> Result<ControllerRegistry> {
    let controller_manifests: Vec<ControllerManifest> =
        read_json(path, "controller manifest list")?;
    let mut registry = ControllerRegistry::new();
    for manifest in controller_manifests {
        registry.register(manifest)?;
    }
    Ok(registry)
}

fn read_replay_envelopes(args: &[String]) -> Result<BTreeMap<String, ExternalDataPlanEnvelope>> {
    let mut envelopes = BTreeMap::new();
    for arg in args {
        let (key, path) = arg
            .split_once('=')
            .with_context(|| format!("envelope `{arg}` must use KEY=PATH format"))?;
        if key.trim().is_empty() {
            bail!("envelope key is empty in `{arg}`");
        }
        if path.trim().is_empty() {
            bail!("envelope path is empty for key `{key}`");
        }
        let envelope_path = PathBuf::from(path);
        let envelope: ExternalDataPlanEnvelope =
            read_json(&envelope_path, "external data-plan envelope")?;
        if envelopes.insert(key.to_string(), envelope).is_some() {
            bail!("duplicate envelope key `{key}`");
        }
    }
    Ok(envelopes)
}

fn read_selection_decisions(path: Option<&PathBuf>) -> Result<BTreeMap<String, SelectionDecision>> {
    let Some(path) = path else {
        return Ok(BTreeMap::new());
    };
    let decisions: BTreeMap<String, SelectionDecision> = read_json(path, "selection decisions")?;
    for (key, decision) in &decisions {
        if key.trim().is_empty() {
            bail!("selection decision map contains an empty key");
        }
        decision
            .validate()
            .with_context(|| format!("invalid selection decision `{key}`"))?;
    }
    Ok(decisions)
}

fn read_optional_prediction_cache_payload(
    path: Option<&PathBuf>,
) -> Result<Option<BundlePredictionCachePayloadSet>> {
    path.map(|path| read_json(path, "prediction cache payload set"))
        .transpose()
}

enum CliArtifactStore {
    InMemory(InMemoryArtifactStore),
    File(FileArtifactPayloadStore),
}

impl CliArtifactStore {
    fn artifact_handle_count(&self) -> usize {
        match self {
            Self::InMemory(store) => store.len(),
            Self::File(store) => store.materialization_records().len(),
        }
    }
}

impl RuntimeArtifactStore for CliArtifactStore {
    fn materialize(
        &self,
        request: &dag_ml_core::ArtifactMaterializationRequest,
    ) -> dag_ml_core::Result<HandleRef> {
        match self {
            Self::InMemory(store) => store.materialize(request),
            Self::File(store) => store.materialize(request),
        }
    }
}

fn optional_mock_artifact_store(
    plan: &dag_ml_core::ExecutionPlan,
    bundle: &ExecutionBundle,
    payload_store_dir: Option<&PathBuf>,
) -> Result<CliArtifactStore> {
    if let Some(store_dir) = payload_store_dir {
        return validate_file_artifact_payload_store(bundle, store_dir).map(CliArtifactStore::File);
    }
    mock_artifact_store(plan, bundle).map(CliArtifactStore::InMemory)
}

enum CliPredictionCacheStore {
    Columnar(ColumnarPredictionCacheStore),
    File(FilePredictionCacheStore),
    Arrow(ArrowPredictionCacheStore),
}

impl CliPredictionCacheStore {
    fn materialization_record_count(&self) -> usize {
        match self {
            Self::Columnar(store) => store.materialization_records().len(),
            Self::File(store) => store.materialization_records().len(),
            Self::Arrow(store) => store.materialization_records().len(),
        }
    }

    fn bundle_id(&self) -> &BundleId {
        match self {
            Self::Columnar(_) => unreachable!("in-memory payload stores have no file manifest"),
            Self::File(store) => &store.manifest().bundle_id,
            Self::Arrow(store) => &store.manifest().bundle_id,
        }
    }

    fn entry_count(&self) -> usize {
        match self {
            Self::Columnar(store) => store.entry_count(),
            Self::File(store) => store.manifest().caches.len(),
            Self::Arrow(store) => store.manifest().caches.len(),
        }
    }

    fn format_label(&self) -> &'static str {
        match self {
            Self::Columnar(_) => "memory-columnar",
            Self::File(_) => "json",
            Self::Arrow(_) => "arrow-ipc",
        }
    }
}

impl RuntimePredictionCacheStore for CliPredictionCacheStore {
    fn load_blocks(&self, requirement_key: &str) -> dag_ml_core::Result<Vec<PredictionBlock>> {
        match self {
            Self::Columnar(store) => store.load_blocks(requirement_key),
            Self::File(store) => store.load_blocks(requirement_key),
            Self::Arrow(store) => store.load_blocks(requirement_key),
        }
    }

    fn load_aggregated_blocks(
        &self,
        requirement_key: &str,
    ) -> dag_ml_core::Result<Vec<dag_ml_core::AggregatedPredictionBlock>> {
        match self {
            Self::Columnar(store) => store.load_aggregated_blocks(requirement_key),
            Self::File(store) => store.load_aggregated_blocks(requirement_key),
            Self::Arrow(store) => store.load_aggregated_blocks(requirement_key),
        }
    }

    fn materialize(
        &self,
        request: &dag_ml_core::PredictionCacheMaterializationRequest,
    ) -> dag_ml_core::Result<HandleRef> {
        match self {
            Self::Columnar(store) => store.materialize(request),
            Self::File(store) => store.materialize(request),
            Self::Arrow(store) => store.materialize(request),
        }
    }
}

fn optional_prediction_cache_store(
    bundle: &ExecutionBundle,
    payloads: Option<BundlePredictionCachePayloadSet>,
    file_store_dir: Option<&PathBuf>,
) -> Result<Option<CliPredictionCacheStore>> {
    if payloads.is_some() && file_store_dir.is_some() {
        bail!("use either --prediction-cache-payload or --prediction-cache-store, not both");
    }
    if let Some(payloads) = payloads {
        return ColumnarPredictionCacheStore::from_payloads(bundle, payloads)
            .map(CliPredictionCacheStore::Columnar)
            .map(Some)
            .with_context(|| "prediction cache payload set does not match bundle");
    }
    file_store_dir
        .map(|store_dir| validate_prediction_cache_store(bundle, store_dir))
        .transpose()
}

fn validate_prediction_cache_store(
    bundle: &ExecutionBundle,
    store_dir: &Path,
) -> Result<CliPredictionCacheStore> {
    let arrow_manifest = store_dir.join(ARROW_PREDICTION_CACHE_MANIFEST_FILE);
    let json_manifest = store_dir.join(dag_ml_core::FILE_PREDICTION_CACHE_MANIFEST_FILE);
    if arrow_manifest.is_file() && json_manifest.is_file() {
        bail!(
            "prediction cache store is ambiguous at {}: both JSON and Arrow manifests exist",
            store_dir.display()
        );
    }
    if arrow_manifest.is_file() {
        return ArrowPredictionCacheStore::open(store_dir.to_path_buf(), bundle)
            .map(CliPredictionCacheStore::Arrow)
            .with_context(|| {
                format!(
                    "Arrow prediction cache store is invalid at {}",
                    store_dir.display()
                )
            });
    }
    validate_file_prediction_cache_store(bundle, store_dir).map(CliPredictionCacheStore::File)
}

fn validate_file_prediction_cache_store(
    bundle: &ExecutionBundle,
    store_dir: &Path,
) -> Result<FilePredictionCacheStore> {
    let store =
        FilePredictionCacheStore::open(store_dir.to_path_buf(), bundle).with_context(|| {
            format!(
                "prediction cache store is invalid at {}",
                store_dir.display()
            )
        })?;
    for entry in &store.manifest().caches {
        if entry.prediction_level == PredictionLevel::Sample {
            store.load_blocks(&entry.requirement_key).with_context(|| {
                format!(
                    "prediction cache store cannot load `{}`",
                    entry.requirement_key
                )
            })?;
        } else {
            store
                .load_aggregated_blocks(&entry.requirement_key)
                .with_context(|| {
                    format!(
                        "prediction cache store cannot load aggregated `{}`",
                        entry.requirement_key
                    )
                })?;
        }
    }
    Ok(store)
}

fn validate_file_artifact_manifest_store(
    bundle: &ExecutionBundle,
    manifest_dir: &Path,
) -> Result<FileArtifactManifestStore> {
    FileArtifactManifestStore::open(manifest_dir.to_path_buf(), bundle).with_context(|| {
        format!(
            "artifact manifest store is invalid at {}",
            manifest_dir.display()
        )
    })
}

fn validate_file_artifact_payload_store(
    bundle: &ExecutionBundle,
    store_dir: &Path,
) -> Result<FileArtifactPayloadStore> {
    let store =
        FileArtifactPayloadStore::open(store_dir.to_path_buf(), bundle).with_context(|| {
            format!(
                "artifact payload store is invalid at {}",
                store_dir.display()
            )
        })?;
    store.validate_payloads().with_context(|| {
        format!(
            "artifact payload store cannot validate payloads at {}",
            store_dir.display()
        )
    })?;
    Ok(store)
}

fn read_json<T>(path: &PathBuf, label: &str) -> Result<T>
where
    T: serde::de::DeserializeOwned + serde::Serialize,
{
    let json = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {label} JSON at {}", path.display()))?;
    dag_ml_core::deserialize_external_contract(&json, label, DagMlError::RuntimeValidation)
        .with_context(|| format!("failed to parse {label} JSON at {}", path.display()))
}

fn read_external_contract<T>(
    path: &PathBuf,
    label: &str,
    parse: impl FnOnce(&str) -> dag_ml_core::Result<T>,
) -> Result<T> {
    let json = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {label} JSON at {}", path.display()))?;
    parse(&json).with_context(|| format!("failed to parse {label} JSON at {}", path.display()))
}

fn read_pipeline_dsl_json(path: &PathBuf) -> Result<PipelineDslSpec> {
    let data = std::fs::read(path)
        .with_context(|| format!("failed to read pipeline DSL JSON at {}", path.display()))?;
    parse_pipeline_dsl_json(&data)
        .with_context(|| format!("failed to parse pipeline DSL JSON at {}", path.display()))
}

fn write_research_provenance_package(
    output_dir: &Path,
    package: &ResearchProvenancePackage,
) -> Result<()> {
    std::fs::create_dir_all(output_dir).with_context(|| {
        format!(
            "failed to create research provenance output dir {}",
            output_dir.display()
        )
    })?;
    for file in package.files.values() {
        let relative_path = Path::new(&file.path);
        let safe_relative_path = !relative_path.is_absolute()
            && relative_path
                .components()
                .all(|component| matches!(component, Component::Normal(_)));
        if !safe_relative_path {
            bail!(
                "research provenance package contains unsafe output path `{}`",
                file.path
            );
        }
        let output = output_dir.join(relative_path);
        if let Some(parent) = output.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create research provenance package directory {}",
                    parent.display()
                )
            })?;
        }
        std::fs::write(&output, &file.bytes).with_context(|| {
            format!(
                "failed to write research provenance package file {}",
                output.display()
            )
        })?;
    }
    Ok(())
}

fn read_research_provenance_package_dir(input_dir: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    if !input_dir.is_dir() {
        bail!(
            "research provenance package dir `{}` is not a directory",
            input_dir.display()
        );
    }
    let mut files = BTreeMap::new();
    read_research_provenance_package_dir_inner(input_dir, input_dir, &mut files)?;
    if files.is_empty() {
        bail!(
            "research provenance package dir `{}` contains no files",
            input_dir.display()
        );
    }
    Ok(files)
}

fn read_research_provenance_package_dir_inner(
    root: &Path,
    current: &Path,
    files: &mut BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let mut entries = std::fs::read_dir(current)
        .with_context(|| {
            format!(
                "failed to read research provenance package directory {}",
                current.display()
            )
        })?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| {
            format!(
                "failed to enumerate research provenance package directory {}",
                current.display()
            )
        })?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let entry_path = entry.path();
        let file_type = entry.file_type().with_context(|| {
            format!(
                "failed to inspect research provenance package path {}",
                entry_path.display()
            )
        })?;
        if file_type.is_dir() {
            read_research_provenance_package_dir_inner(root, &entry_path, files)?;
            continue;
        }
        if !file_type.is_file() {
            bail!(
                "research provenance package path `{}` is not a regular file",
                entry_path.display()
            );
        }
        let relative = entry_path.strip_prefix(root).with_context(|| {
            format!(
                "failed to relativize research provenance package file {}",
                entry_path.display()
            )
        })?;
        let package_path = package_relative_path(relative)?;
        let previous = files.insert(
            package_path.clone(),
            std::fs::read(&entry_path).with_context(|| {
                format!(
                    "failed to read research provenance package file {}",
                    entry_path.display()
                )
            })?,
        );
        if previous.is_some() {
            bail!("duplicate research provenance package file `{package_path}`");
        }
    }
    Ok(())
}

fn package_relative_path(path: &Path) -> Result<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        let Component::Normal(part) = component else {
            bail!(
                "research provenance package contains unsafe relative path `{}`",
                path.display()
            );
        };
        let part = part.to_str().ok_or_else(|| {
            anyhow::anyhow!(
                "research provenance package path `{}` is not valid UTF-8",
                path.display()
            )
        })?;
        parts.push(part.to_string());
    }
    if parts.is_empty() {
        bail!("research provenance package contains empty relative path");
    }
    Ok(parts.join("/"))
}

fn emit_json<T: Serialize>(output: Option<&PathBuf>, value: &T, label: &str) -> Result<()> {
    let mut data = serde_json::to_vec_pretty(value)?;
    data.push(b'\n');
    if let Some(output) = output {
        std::fs::write(output, &data)
            .with_context(|| format!("failed to write {label} JSON at {}", output.display()))?;
        println!("wrote {label}: {}", output.display());
    } else {
        println!("{}", String::from_utf8(data)?);
    }
    Ok(())
}

mod mock_controller;
use mock_controller::CliMockController;

#[cfg(test)]
mod tests;
