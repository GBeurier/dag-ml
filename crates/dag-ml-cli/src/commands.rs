//! Clap command declarations and dispatch to the native coordinator and adapter families.

use super::*;

#[derive(Debug, Parser)]
#[command(author, version, about)]
pub(super) struct Cli {
    #[command(subcommand)]
    pub(super) command: Command,
}

#[derive(Debug, Subcommand)]
pub(super) enum Command {
    /// List stored score names, aliases, ranking directions and native selection capabilities as JSON.
    ScoreMetrics,
    /// Execute a signed TrainingRequest with real host controllers and emit its original outcome/package.
    ExecuteTraining {
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        data_envelopes: PathBuf,
        #[arg(long)]
        relations: PathBuf,
        #[arg(long)]
        influence: PathBuf,
        #[command(flatten)]
        adapters: process_adapter::AdapterSelection,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        outcome_id: String,
        #[arg(long)]
        run_id: String,
        #[arg(long)]
        bundle_id: String,
        #[arg(long)]
        package_id: String,
    },
    /// Run staged candidate selection with a persistent staged-task JSONL adapter.
    ExecuteStagedSelection {
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
    },
    /// Run scheduler-owned HPO with host optimizer and operator JSONL adapters.
    RunHostHpo {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        operator_adapter: PathBuf,
        #[arg(long)]
        operator_persistent: bool,
        #[arg(long)]
        optimizer_adapter: PathBuf,
        #[arg(long, default_value_t = 1)]
        parallel_trials: usize,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 30_000)]
        adapter_timeout_ms: u64,
        /// Per-operator timeout; 0 permits long fits.
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        operator_timeout_ms: u64,
    },
    ValidateGraph {
        path: PathBuf,
    },
    /// Strictly validate a versioned training-loss semantic contract.
    ValidateLossSpec {
        path: PathBuf,
    },
    /// Strictly validate a versioned metric semantic contract.
    ValidateMetricSpec {
        path: PathBuf,
    },
    /// Strictly parse, fingerprint and semantically validate a W1 TrainingRequest.
    ValidateTrainingRequest {
        path: PathBuf,
    },
    /// Validate a W1 TrainingRequest and emit its immutable contract projection.
    ProjectTrainingRequest {
        path: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compile a DSL recipe and attested data facts to a signed TrainingRequest.
    CompileTrainingRequest {
        /// Recipe JSON (`dag-ml.pipeline-dsl.v1`).
        #[arg(long)]
        recipe: PathBuf,
        /// Controller manifest list JSON.
        #[arg(long)]
        controllers: PathBuf,
        /// Attested data facts JSON (`TrainingDataFacts`).
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Strictly validate a persisted W1 PortablePredictorPackage.
    ValidatePortablePredictorPackage {
        path: PathBuf,
    },
    /// Strictly validate an independent no-splitter full-refit package.
    ValidateInitialFullRefitPackage {
        path: PathBuf,
    },
    /// Validate a results-only terminal-procedure record on its own, then
    /// against its package and a cold re-fit record when given.
    ValidateProcedureRecord {
        path: PathBuf,
        #[arg(long)]
        package: Option<PathBuf>,
        #[arg(long)]
        reproduction: Option<PathBuf>,
    },
    /// Strictly validate a FIT_CV-only W1 cache namespace.
    ValidateCacheNamespace {
        path: PathBuf,
    },
    /// Walk `<dir>/*.controller.yaml` files, deserialize each into a
    /// `ControllerManifest`, run `ControllerManifest::validate`, and
    /// reject duplicate `controller_id`s.
    ValidateControllersYaml {
        #[arg(long)]
        dir: PathBuf,
    },
    CompilePipelineDsl {
        #[arg(long)]
        dsl: PathBuf,
        #[arg(long)]
        controllers: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        artifact: bool,
    },
    BuildPipelineDslPlan {
        #[arg(long)]
        dsl: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long, default_value = "plan:cli.dsl")]
        plan_id: String,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    ValidateOofCampaign {
        path: PathBuf,
        #[arg(long)]
        expect_leakage: bool,
    },
    FingerprintOofCampaign {
        path: PathBuf,
    },
    ValidateSklearnComplexDemo {
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        report: PathBuf,
    },
    ValidateExecutionPlan {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long, default_value = "plan:cli")]
        plan_id: String,
    },
    PrintExecutionSchedule {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long, default_value = "FIT_CV")]
        phase: String,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli")]
        plan_id: String,
    },
    ValidateDataBinding {
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        node: String,
        #[arg(long)]
        input: String,
    },
    RunMockCampaign {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long, default_value = "plan:cli.mock")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.mock")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    /// Run a FIT_CV campaign whose `inner_cv` policy makes the runtime build a
    /// nested (inner) FoldSet per outer fold from outer-train samples only, and
    /// report how many node-tasks received an inner FoldSet (delivered via
    /// `NodeTask.inner_fold_set`). Demonstrates nested-CV declaration + delivery.
    RunMockNestedCv {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long, default_value = "plan:cli.nested.cv")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.nested.cv")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    RunProcessCampaign {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long, default_value = "plan:cli.process")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    SelectCandidates {
        #[arg(long)]
        policy: PathBuf,
        #[arg(long)]
        candidates: PathBuf,
        #[arg(long)]
        groups: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    ScoreRegression {
        #[arg(long, value_enum)]
        prediction_block: CliPredictionBlockKind,
        #[arg(long)]
        predictions: PathBuf,
        #[arg(long)]
        targets: PathBuf,
        #[arg(long, value_enum, required = true)]
        metric: Vec<CliRegressionMetricKind>,
        #[arg(long)]
        candidate_id: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    BuildBundle {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        bundle_spec: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli.bundle")]
        plan_id: String,
    },
    RunMockRefitBundle {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        lineage_output: Option<PathBuf>,
        #[arg(long, default_value = "bundle:cli.refit")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, default_value = "plan:cli.refit")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.refit")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    RunProcessRefitBundle {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        lineage_output: Option<PathBuf>,
        #[arg(long, default_value = "bundle:cli.process.refit")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, default_value = "plan:cli.process.refit")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.refit")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    RunProcessCvRefitBundle {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        lineage_output: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_output: Option<PathBuf>,
        #[arg(long, default_value = "bundle:cli.process.cv.refit")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, value_enum, default_value = "rmse")]
        selection_metric: CliVariantSelectionMetric,
        #[arg(long)]
        selections: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli.process.cv.refit")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.cv.refit")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    RunProcessCvRefitReplay {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long, default_value = "bundle:cli.process.cv.refit.replay")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, value_enum, default_value = "rmse")]
        selection_metric: CliVariantSelectionMetric,
        #[arg(long)]
        selections: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli.process.cv.refit.replay")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.cv.refit.replay")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    /// Plan identity-preserving interleaved or group-disjoint validation folds.
    PlanFolds {
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Expand a page of an ordered JSON template without changing key order.
    ExpandTemplate {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = 0)]
        start: usize,
        #[arg(long)]
        stop: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Partition an ordered cohort by the default linear-stack fold policy.
    ContiguousStackFolds {
        #[arg(long)]
        sample_ids: PathBuf,
        #[arg(long, default_value_t = 3)]
        splits: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Partition each outer training pool using ordered contiguous inner folds.
    ContiguousStackTrainingScopes {
        #[arg(long)]
        outer_folds: PathBuf,
        #[arg(long)]
        inner_splits: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Tune independent stack branches using an existing process adapter.
    RunProcessNestedStackSelection {
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        /// Select a single estimator on these explicit fit folds. In this mode
        /// request is a nested selection declaration for that estimator.
        #[arg(long)]
        fit_only_folds: Option<PathBuf>,
        /// Use a JSON list of the declared joint responses.
        #[arg(long, conflicts_with = "fit_only_folds")]
        responses: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    RunProcessDslCvRefitBundle {
        #[arg(long)]
        dsl: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        /// Score CV folds without executing REFIT or capturing fitted artifacts.
        #[arg(long)]
        no_refit: bool,
        /// Refit the first N candidates in native CV ranking order.
        #[arg(long, default_value_t = 1)]
        refit_top_k: usize,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        lineage_output: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_output: Option<PathBuf>,
        /// Native sample-level OOF average frames for host result projection.
        #[arg(long)]
        oof_average_output: Option<PathBuf>,
        /// Native per-node FIT_CV and REFIT results, including core-generated nodes, followed by the
        /// out-of-fold predictions and targets of every non-selected variant, keyed by variant_id.
        #[arg(long)]
        node_results_output: Option<PathBuf>,
        #[arg(long, default_value = "bundle:cli.process.dsl.cv.refit")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, value_enum, default_value = "rmse")]
        selection_metric: CliVariantSelectionMetric,
        #[arg(long)]
        selections: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli.process.dsl.cv.refit")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.dsl.cv.refit")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
        #[arg(long, default_value_t = 1)]
        cpu_threads: u32,
        #[arg(long = "gpu-device")]
        gpu_devices: Vec<String>,
    },
    /// Execute one concrete no-splitter REFIT phase with explicit attested row order.
    RunProcessDslRefitPhase {
        #[arg(long)]
        dsl: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        training_sample_ids: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write an independently attested package for this no-splitter full refit.
        #[arg(long)]
        package_output: Option<PathBuf>,
        #[arg(long, default_value = "package:cli.process.dsl.initial.refit")]
        package_id: String,
        #[arg(long, default_value = "plan:cli.process.dsl.refit.phase")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.dsl.refit.phase")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
        #[arg(long, default_value_t = 1)]
        cpu_threads: u32,
        #[arg(long = "gpu-device")]
        gpu_devices: Vec<String>,
    },
    /// Replay PREDICT from an independently captured no-CV full-refit package.
    RunProcessInitialFullRefitPredict {
        #[arg(long)]
        package: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        artifact_handles: PathBuf,
        #[arg(long)]
        output_ids: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value = "run:cli.initial.refit.predict")]
        run_id: String,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
    },
    /// Run FIT_CV only on one concrete DSL pipeline whose split invocation carries a
    /// precomputed FoldSet (for example a single resampled holdout from a host splitter).
    /// DAG-ML validates and schedules the folds and scores each validation fold; nothing is
    /// selected, refitted or averaged, so one fixed candidate is evaluated, never ranked.
    RunProcessDslFitCv {
        #[arg(long)]
        dsl: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        /// Write the effective plan, node results, validation prediction blocks and scores.
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long, default_value = "plan:cli.process.dsl.fit.cv")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.dsl.fit.cv")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
    },
    RunProcessDslCvRefitReplay {
        #[arg(long)]
        dsl: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        /// Write the native bundle, replay results, prediction blocks and scores.
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long, default_value = "bundle:cli.process.dsl.cv.refit.replay")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, value_enum, default_value = "rmse")]
        selection_metric: CliVariantSelectionMetric,
        #[arg(long)]
        selections: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli.process.dsl.cv.refit.replay")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.dsl.cv.refit.replay")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
        #[arg(long, default_value_t = 1)]
        cpu_threads: u32,
        #[arg(long = "gpu-device")]
        gpu_devices: Vec<String>,
    },
    RunProcessRefitReplay {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        envelope: PathBuf,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long, default_value = "bundle:cli.process.refit.replay")]
        bundle_id: String,
        #[arg(long)]
        variant_id: Option<String>,
        #[arg(long, default_value = "plan:cli.process.refit.replay")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.refit.replay")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    ValidateBundle {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long = "envelope")]
        envelopes: Vec<String>,
        #[arg(long)]
        replay_request: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_payload: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_store: Option<PathBuf>,
        #[arg(long)]
        artifact_manifest: Option<PathBuf>,
        #[arg(long, default_value = "plan:cli.bundle")]
        plan_id: String,
    },
    ValidatePredictionCache {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    ExportPredictionCacheStore {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        payload: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, value_enum, default_value = "json")]
        format: CliPredictionCacheStoreFormat,
    },
    ValidatePredictionCacheStore {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        store_dir: PathBuf,
    },
    ExportArtifactManifest {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
    },
    ValidateArtifactManifest {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        manifest_dir: PathBuf,
    },
    ExportArtifactPayloadStore {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        source_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
    },
    ValidateArtifactPayloadStore {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        store_dir: PathBuf,
    },
    ExportResearchProvenance {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        lineage: Option<PathBuf>,
        #[arg(long)]
        artifact_manifest: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_store: Option<PathBuf>,
        #[arg(long = "envelope")]
        envelopes: Vec<String>,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, default_value = "plan:cli.bundle")]
        plan_id: String,
    },
    ValidateResearchProvenance {
        #[arg(long)]
        input_dir: PathBuf,
    },
    ExportOpenLineage {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        event_time: String,
        #[arg(long, default_value = "dag-ml")]
        namespace: String,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    RunMockReplay {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        replay_request: PathBuf,
        #[arg(long)]
        prediction_cache_payload: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_store: Option<PathBuf>,
        #[arg(long)]
        artifact_payload_store: Option<PathBuf>,
        #[arg(long = "envelope")]
        envelopes: Vec<String>,
        #[arg(long, default_value = "plan:cli.bundle")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.replay")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
    },
    /// Replay an exact portable predictor package through native process callbacks.
    RunProcessLoadedPredictorReplay(LoadedProcessReplayArgs),
    /// Replay an exact portable full-refit Package V3 through the same lifecycle.
    RunProcessLoadedRefitReplay(LoadedProcessReplayArgs),
    RunProcessReplay {
        #[arg(long)]
        graph: PathBuf,
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        controllers: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        /// Invocation-local handles supplied by the host after loading sidecars.
        /// Without this, replay uses mock handles for conformance demos only.
        #[arg(long)]
        artifact_handles: Option<PathBuf>,
        #[arg(long)]
        replay_request: PathBuf,
        #[arg(long)]
        prediction_cache_payload: Option<PathBuf>,
        #[arg(long)]
        prediction_cache_store: Option<PathBuf>,
        #[arg(long = "envelope")]
        envelopes: Vec<String>,
        #[arg(long)]
        adapter: PathBuf,
        #[arg(long)]
        persistent: bool,
        #[arg(long, default_value_t = 1)]
        process_workers: usize,
        #[arg(long, default_value_t = DEFAULT_PROCESS_TIMEOUT_MS)]
        process_timeout_ms: u64,
        #[arg(long, default_value_t = 0)]
        process_retries: usize,
        #[arg(long, default_value = "plan:cli.bundle")]
        plan_id: String,
        #[arg(long, default_value = "run:cli.process.replay")]
        run_id: String,
        #[arg(long, default_value_t = 12345)]
        root_seed: u64,
        #[arg(long, value_enum, default_value = "sequential")]
        scheduler: CliScheduler,
        #[arg(long, default_value_t = 1)]
        scheduler_workers: usize,
        /// Write the native ScoreSet (e.g. the final-test score from a PREDICT replay) to this path.
        #[arg(long)]
        score_output: Option<PathBuf>,
        /// Write replay node results, prediction blocks, and scores as JSON.
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

pub(super) fn run(command: Command) -> Result<()> {
    match command {
        Command::ExecuteStagedSelection {
            request,
            adapter,
            output,
            process_timeout_ms,
        } => process_adapter::execute_staged_selection_process(
            &request,
            &adapter,
            &output,
            process_timeout_ms,
        )?,
        Command::RunHostHpo {
            plan,
            envelope,
            request,
            operator_adapter,
            operator_persistent,
            optimizer_adapter,
            parallel_trials,
            checkpoint,
            output,
            adapter_timeout_ms,
            operator_timeout_ms,
        } => run_host_hpo_cli(
            &plan,
            &envelope,
            &request,
            &operator_adapter,
            operator_persistent,
            &optimizer_adapter,
            parallel_trials,
            checkpoint.as_deref(),
            output.as_deref(),
            Duration::from_millis(adapter_timeout_ms),
            Duration::from_millis(operator_timeout_ms),
        )?,
        Command::ScoreMetrics => {
            let metrics: Vec<_> = dag_ml_core::score_metric_descriptors().collect();
            println!("{}", serde_json::to_string_pretty(&metrics)?);
        }
        Command::ValidateGraph { path } => {
            let graph = read_external_contract(&path, "graph", GraphSpec::from_json)?;
            println!("valid graph: {}", graph.id);
        }
        Command::ValidateLossSpec { path } => {
            let spec = read_external_contract(&path, "loss spec", LossSpec::from_json)?;
            println!("valid loss spec: {}", spec.loss_id);
        }
        Command::ValidateMetricSpec { path } => {
            let spec = read_external_contract(&path, "metric spec", MetricSpec::from_json)?;
            println!("valid metric spec: {}", spec.metric_id);
        }
        Command::ExecuteTraining {
            request,
            data_envelopes,
            relations,
            influence,
            adapters,
            output,
            outcome_id,
            run_id,
            bundle_id,
            package_id,
        } => {
            let request = TrainingRequest::from_json(&std::fs::read_to_string(&request)?)?;
            let projection = request.project()?;
            let envelopes: BTreeMap<String, ExternalDataPlanEnvelope> =
                read_json(&data_envelopes, "training data envelopes")?;
            let relations: dag_ml_core::SampleRelationSet =
                read_json(&relations, "training relations")?;
            let influence: dag_ml_core::TrainingInfluenceManifest =
                read_json(&influence, "training influence")?;
            let mut inner =
                InMemoryDataProvider::new(ControllerId::new("controller:data.provider")?);
            for envelope in envelopes.values() {
                inner.register_envelope(envelope.clone())?;
            }
            let bindings = projection
                .plan
                .node_plans
                .values()
                .flat_map(|node| node.data_bindings.iter().cloned())
                .collect::<Vec<_>>();
            let provider =
                dag_ml_core::EnvelopeAttestedRuntimeDataProvider::new(inner, bindings, envelopes)?;
            let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1)?;
            let controllers = adapters.start(
                &projection.plan,
                process_adapter_runtime_config(1, DEFAULT_PROCESS_TIMEOUT_MS, 0)?,
                scheduler,
                false,
            )?;
            let mut store = InMemoryArtifactStore::new();
            let outcome = dag_ml_core::execute_training(dag_ml_core::TrainingExecutionInput {
                request: &request,
                outcome_id,
                run_id: RunId::new(run_id)?,
                bundle_id: BundleId::new(bundle_id)?,
                controllers: &controllers,
                data_provider: &provider,
                relations: &relations,
                training_influence: &influence,
                artifact_store: &mut store,
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            })?;
            let package = if request.options.refit {
                let mode = request.options.artifacts.fitted_artifacts;
                let load = match mode {
                    dag_ml_core::FittedArtifactMode::PortableRequired => {
                        dag_ml_core::ArtifactLoadMode::NativePortable
                    }
                    dag_ml_core::FittedArtifactMode::AllowHostSidecar => {
                        dag_ml_core::ArtifactLoadMode::HostSidecar
                    }
                };
                Some(outcome.to_portable_predictor_package(package_id, mode, load)?)
            } else {
                None
            };
            emit_json(
                Some(&output),
                &serde_json::json!({"outcome":outcome,"portable_package":package}),
                "native training capture",
            )?;
        }
        Command::ValidateTrainingRequest { path } => {
            let json = std::fs::read_to_string(&path).with_context(|| {
                format!("failed to read training request JSON at {}", path.display())
            })?;
            let request = TrainingRequest::from_json(&json)
                .with_context(|| format!("invalid training request at {}", path.display()))?;
            println!("valid training request: {}", request.request_id);
        }
        Command::ProjectTrainingRequest { path, output } => {
            let json = std::fs::read_to_string(&path).with_context(|| {
                format!("failed to read training request JSON at {}", path.display())
            })?;
            let request = TrainingRequest::from_json(&json)
                .with_context(|| format!("invalid training request at {}", path.display()))?;
            let projection = request.project().with_context(|| {
                format!("failed to project training request at {}", path.display())
            })?;
            emit_json(output.as_ref(), &projection, "training contract projection")?;
        }
        Command::CompileTrainingRequest {
            recipe: recipe_path,
            controllers,
            data,
            output,
        } => {
            let recipe = read_external_contract(
                &recipe_path,
                "DSL training recipe",
                DslTrainingRecipe::from_json,
            )?;
            let manifests: Vec<ControllerManifest> =
                read_json(&controllers, "controller manifest list")?;
            let facts =
                read_external_contract(&data, "training data facts", TrainingDataFacts::from_json)?;
            let request =
                compile_training_request(&recipe, &manifests, &facts).with_context(|| {
                    format!(
                        "failed to compile DSL training recipe at {}",
                        recipe_path.display()
                    )
                })?;
            emit_json(output.as_ref(), &request, "training request")?;
        }
        Command::ValidatePortablePredictorPackage { path } => {
            let json = std::fs::read_to_string(&path).with_context(|| {
                format!(
                    "failed to read portable predictor package at {}",
                    path.display()
                )
            })?;
            let package = PortablePredictorPackage::from_json(&json).with_context(|| {
                format!("invalid portable predictor package at {}", path.display())
            })?;
            println!("valid portable predictor package: {}", package.package_id);
        }
        Command::ValidateInitialFullRefitPackage { path } => {
            let json = std::fs::read_to_string(&path).with_context(|| {
                format!(
                    "failed to read initial full-refit package at {}",
                    path.display()
                )
            })?;
            let package =
                dag_ml_core::InitialFullRefitPackage::from_json(&json).with_context(|| {
                    format!("invalid initial full-refit package at {}", path.display())
                })?;
            println!("valid initial full-refit package: {}", package.package_id);
        }
        Command::ValidateProcedureRecord {
            path,
            package,
            reproduction,
        } => {
            let read = |path: &PathBuf| {
                std::fs::read_to_string(path)
                    .with_context(|| format!("failed to read {}", path.display()))
            };
            let record = read(&path)?;
            let package = package.as_ref().map(read).transpose()?;
            let reproduction = reproduction.as_ref().map(read).transpose()?;
            let parsed = dag_ml_core::validate_initial_refit_procedure_record_json(
                &record,
                package.as_deref(),
                reproduction.as_deref(),
            )
            .with_context(|| format!("invalid procedure record at {}", path.display()))?;
            println!(
                "valid procedure record: {} ({} result(s){}{})",
                parsed.package_id,
                parsed.procedure_results.len(),
                if package.is_some() {
                    ", bound to package"
                } else {
                    ""
                },
                if reproduction.is_some() {
                    ", reproduced by re-fit"
                } else {
                    ""
                }
            );
        }
        Command::ValidateCacheNamespace { path } => {
            let json = std::fs::read_to_string(&path).with_context(|| {
                format!("failed to read cache namespace JSON at {}", path.display())
            })?;
            let namespace = CacheNamespace::from_json(&json)
                .with_context(|| format!("invalid cache namespace at {}", path.display()))?;
            println!("valid cache namespace: {}", namespace.namespace_fingerprint);
        }
        Command::ValidateControllersYaml { dir } => {
            let manifests = dag_ml_core::controller_registry::load_yaml_manifests_from_dir(&dir)
                .with_context(|| {
                    format!("invalid controller YAML registry at {}", dir.display())
                })?;
            println!(
                "valid controller YAML registry: dir={} entries={}",
                dir.display(),
                manifests.len()
            );
            for manifest in &manifests {
                let kind = serde_json::to_string(&manifest.operator_kind)
                    .unwrap_or_else(|_| String::from("\"<unprintable>\""));
                let fit_scope = serde_json::to_string(&manifest.fit_scope)
                    .unwrap_or_else(|_| String::from("\"<unprintable>\""));
                println!(
                    "  controller_id={} version={} kind={} fit_scope={}",
                    manifest.controller_id.as_str(),
                    manifest.controller_version,
                    kind,
                    fit_scope
                );
            }
        }
        Command::CompilePipelineDsl {
            dsl,
            controllers,
            output,
            artifact,
        } => {
            let spec = read_pipeline_dsl_json(&dsl)?;
            if artifact {
                let compiled = if let Some(controllers) = controllers.as_ref() {
                    let registry = controller_registry_from_path(controllers)?;
                    compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
                } else {
                    compile_pipeline_dsl_with_generation(&spec)
                }
                .with_context(|| format!("failed to compile pipeline DSL at {}", dsl.display()))?;
                emit_json(output.as_ref(), &compiled, "compiled pipeline DSL artifact")?;
            } else {
                let graph = if let Some(controllers) = controllers.as_ref() {
                    let registry = controller_registry_from_path(controllers)?;
                    compile_pipeline_dsl_with_controller_registry(&spec, &registry)
                } else {
                    compile_pipeline_dsl(&spec)
                }
                .with_context(|| format!("failed to compile pipeline DSL at {}", dsl.display()))?;
                emit_json(output.as_ref(), &graph, "compiled graph")?;
            }
        }
        Command::BuildPipelineDslPlan {
            dsl,
            controllers,
            plan_id,
            output,
        } => {
            let plan = build_plan_from_dsl_path(&dsl, &controllers, plan_id)?;
            emit_json(output.as_ref(), &plan, "pipeline DSL execution plan")?;
        }
        Command::ValidateOofCampaign {
            path,
            expect_leakage,
        } => {
            let campaign: OofCampaign = read_json(&path, "OOF campaign")?;
            match validate_oof_campaign(&campaign) {
                Ok(matrix) if expect_leakage => {
                    bail!(
                        "expected OOF leakage but campaign joined {} samples and {} columns",
                        matrix.sample_ids.len(),
                        matrix.columns.len()
                    );
                }
                Ok(matrix) => {
                    println!(
                        "valid oof campaign: {} samples, {} columns",
                        matrix.sample_ids.len(),
                        matrix.columns.len()
                    );
                }
                Err(DagMlError::OofLeakage(report)) if expect_leakage => {
                    println!(
                        "expected oof leakage refused at {}: {} violator(s)",
                        report.node_id,
                        report.violators.len()
                    );
                }
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("invalid OOF campaign at {}", path.display()));
                }
            }
        }
        Command::FingerprintOofCampaign { path } => {
            let campaign: OofCampaign = read_json(&path, "OOF campaign")?;
            let fingerprint = oof_campaign_fingerprint(&campaign)
                .with_context(|| format!("invalid OOF campaign at {}", path.display()))?;
            println!("{fingerprint}");
        }
        Command::ValidateSklearnComplexDemo { campaign, report } => {
            let campaign: OofCampaign = read_json(&campaign, "sklearn complex OOF campaign")?;
            let report: serde_json::Value = read_json(&report, "sklearn complex report")?;
            let summary = validate_sklearn_complex_demo(&campaign, &report)
                .with_context(|| "sklearn complex demo validation failed")?;
            println!(
                "valid sklearn complex demo: {} sample(s), {} OOF column(s), {} branch selection(s), merge={}",
                summary.sample_count,
                summary.oof_column_count,
                summary.branch_selection_count,
                summary.selected_merge_node
            );
        }
        Command::ValidateExecutionPlan {
            graph,
            campaign,
            controllers,
            plan_id,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            println!(
                "valid execution plan: {} node(s), {} controller(s), {} variant(s), fold_set={}",
                plan.node_plans.len(),
                plan.controller_manifests.len(),
                plan.variants.len(),
                plan.fold_set
                    .as_ref()
                    .map(|fold_set| fold_set.id.as_str())
                    .unwrap_or("none")
            );
        }
        Command::PrintExecutionSchedule {
            graph,
            campaign,
            controllers,
            phase,
            output,
            plan_id,
        } => {
            let phase = parse_phase(&phase)?;
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let schedule = plan.campaign_phase_schedule(phase)?;
            emit_json(output.as_ref(), &schedule, "execution schedule")?;
        }
        Command::ValidateDataBinding {
            campaign,
            envelope,
            node,
            input,
        } => {
            let campaign_spec =
                read_external_contract(&campaign, "campaign", CampaignSpec::from_json)?;
            let node_id = NodeId::new(node)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let binding = campaign_spec
                .data_bindings
                .get(&node_id)
                .and_then(|bindings| bindings.iter().find(|binding| binding.input_name == input))
                .with_context(|| format!("no data binding for node `{node_id}` input `{input}`"))?;
            binding.validate_envelope(&envelope)?;
            campaign_spec
                .validate_data_envelope_relations(&envelope)
                .with_context(|| "data envelope relations violate campaign folds")?;
            println!(
                "valid data binding: {}.{} -> {}",
                node_id, binding.input_name, binding.plan_fingerprint
            );
        }
        Command::RunMockCampaign {
            graph,
            campaign,
            controllers,
            envelope,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let graph_spec = read_external_contract(&graph, "graph", GraphSpec::from_json)?;
            let campaign_spec =
                read_external_contract(&campaign, "campaign", CampaignSpec::from_json)?;
            let registry = controller_registry_from_path(&controllers)?;
            let plan = build_execution_plan(plan_id, graph_spec, campaign_spec, &registry)
                .with_context(|| "failed to build execution plan")?;

            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let runtime_controllers = mock_runtime_controllers(&plan)?;
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let results = execute_campaign_phase_with_scheduler(
                scheduler,
                &plan,
                &runtime_controllers,
                &data_provider,
                &mut ctx,
                Phase::FitCv,
            )
            .with_context(|| "mock campaign execution failed")?;
            println!(
                "mock campaign run: {} result(s), {} lineage record(s), {} prediction block(s), {} data handle(s), {} data view(s), scheduler={}, scheduler worker(s)={}",
                results.len(),
                ctx.lineage.len(),
                ctx.prediction_store.blocks().len(),
                data_provider.handle_records().len(),
                data_provider.view_records().len(),
                scheduler.scheduler.label(),
                scheduler.workers
            );
        }
        Command::RunMockNestedCv {
            graph,
            campaign,
            controllers,
            envelope,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let graph_spec = read_external_contract(&graph, "graph", GraphSpec::from_json)?;
            let campaign_spec =
                read_external_contract(&campaign, "campaign", CampaignSpec::from_json)?;
            if campaign_spec.inner_cv.is_none() {
                bail!("run-mock-nested-cv requires a campaign with an `inner_cv` policy");
            }
            let registry = controller_registry_from_path(&controllers)?;
            let plan = build_execution_plan(plan_id, graph_spec, campaign_spec, &registry)
                .with_context(|| "failed to build execution plan")?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let runtime_controllers = mock_runtime_controllers(&plan)?;
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let results = execute_campaign_phase_with_scheduler(
                scheduler,
                &plan,
                &runtime_controllers,
                &data_provider,
                &mut ctx,
                Phase::FitCv,
            )
            .with_context(|| "mock nested-cv execution failed")?;
            let inner_cv_records = ctx
                .lineage
                .records()
                .filter(|record| record.metrics.contains_key("inner_fold_count"))
                .count();
            let total_inner_folds: f64 = ctx
                .lineage
                .records()
                .filter_map(|record| record.metrics.get("inner_fold_count"))
                .sum();
            if inner_cv_records == 0 {
                bail!("nested-cv smoke delivered no inner FoldSet to any node-task");
            }
            println!(
                "mock nested-cv run: {} result(s), {} lineage record(s), {} node-task(s) received an inner FoldSet, {} total inner fold(s), {} prediction block(s), scheduler={}, scheduler worker(s)={}",
                results.len(),
                ctx.lineage.len(),
                inner_cv_records,
                total_inner_folds as u64,
                ctx.prediction_store.blocks().len(),
                scheduler.scheduler.label(),
                scheduler.workers
            );
        }
        Command::RunProcessCampaign {
            graph,
            campaign,
            controllers,
            envelope,
            adapter,
            persistent,
            process_workers,
            process_timeout_ms,
            process_retries,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers = process_runtime_controllers_for_mode(
                &plan,
                adapter,
                persistent,
                process_config,
                scheduler,
            )?;
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            let results = execute_campaign_phase_with_scheduler(
                scheduler,
                &plan,
                &runtime_controllers,
                &data_provider,
                &mut ctx,
                Phase::FitCv,
            )
            .with_context(|| "process campaign execution failed")?;
            println!(
                "process campaign run: {} result(s), {} lineage record(s), {} prediction block(s), {} data handle(s), {} data view(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}",
                results.len(),
                ctx.lineage.len(),
                ctx.prediction_store.blocks().len(),
                data_provider.handle_records().len(),
                data_provider.view_records().len(),
                scheduler.scheduler.label(),
                scheduler.workers,
                configured_persistent_process_workers(persistent, process_workers),
                observed_persistent_process_worker_count(persistent, &ctx)
            );
        }
        Command::SelectCandidates {
            policy,
            candidates,
            groups,
            output,
        } => {
            let policy: SelectionPolicy = read_json(&policy, "selection policy")?;
            let candidates: Vec<CandidateScore> = read_json(&candidates, "candidate scores")?;
            if let Some(groups) = groups {
                let groups: BTreeMap<String, Vec<String>> = read_json(&groups, "candidate groups")?;
                let decisions = select_candidate_groups(&policy, &candidates, &groups)
                    .with_context(|| "selection failed")?;
                emit_json(output.as_ref(), &decisions, "selection decisions")?;
            } else {
                let decision =
                    select_candidate(&policy, &candidates).with_context(|| "selection failed")?;
                emit_json(output.as_ref(), &decision, "selection decision")?;
            }
        }
        Command::ScoreRegression {
            prediction_block,
            predictions,
            targets,
            metric,
            candidate_id,
            output,
        } => {
            let targets: RegressionTargetBlock = read_json(&targets, "regression target block")?;
            let metrics = metric.into_iter().map(Into::into).collect::<Vec<_>>();
            let report = match prediction_block {
                CliPredictionBlockKind::Sample => {
                    let predictions: PredictionBlock =
                        read_json(&predictions, "sample prediction block")?;
                    score_regression_prediction_block(&predictions, &targets, &metrics)
                }
                CliPredictionBlockKind::Aggregated => {
                    let predictions: AggregatedPredictionBlock =
                        read_json(&predictions, "aggregated prediction block")?;
                    score_regression_aggregated_block(&predictions, &targets, &metrics)
                }
            }
            .with_context(|| "regression scoring failed")?;
            let candidate_score = candidate_id
                .map(|candidate_id| {
                    regression_report_to_candidate_score(candidate_id, report.clone())
                })
                .transpose()
                .with_context(|| "failed to convert regression report to candidate score")?;
            emit_json(
                output.as_ref(),
                &RegressionScoreCliOutput {
                    report,
                    candidate_score,
                },
                "regression score",
            )?;
        }
        Command::BuildBundle {
            graph,
            campaign,
            controllers,
            bundle_spec,
            output,
            plan_id,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let spec: BundleBuildSpec = read_json(&bundle_spec, "bundle build spec")?;
            let mut bundle = build_execution_bundle(
                spec.bundle_id,
                &plan,
                spec.selected_variant_id,
                spec.selections,
                spec.refit_artifacts,
            )
            .with_context(|| "failed to build execution bundle")?;
            bundle.metadata = spec.metadata;
            bundle.validate_against_plan(&plan)?;
            emit_json(output.as_ref(), &bundle, "execution bundle")?;
        }
        Command::RunMockRefitBundle {
            graph,
            campaign,
            controllers,
            envelope,
            output,
            lineage_output,
            bundle_id,
            variant_id,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let runtime_controllers = mock_runtime_controllers_with_refit_artifacts(&plan)?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let captured = build_bundle_from_captured_refit(CapturedRefitBundleInput {
                plan: &plan,
                data_provider: &data_provider,
                runtime_controllers: &runtime_controllers,
                bundle_id,
                variant_id,
                selections: BTreeMap::new(),
                run_id,
                root_seed,
                scheduler,
                selection_metric: RegressionMetricKind::Rmse,
                operator_variant_models: Vec::new(),
                resource_limits: None,
            })
            .with_context(|| "mock refit bundle capture failed")?;
            emit_json(output.as_ref(), &captured.bundle, "execution bundle")?;
            if let Some(path) = lineage_output.as_ref() {
                emit_json(Some(path), &captured.lineage_records, "lineage records")?;
            }
        }
        Command::RunProcessRefitBundle {
            graph,
            campaign,
            controllers,
            envelope,
            adapter,
            persistent,
            process_workers,
            process_timeout_ms,
            process_retries,
            output,
            lineage_output,
            bundle_id,
            variant_id,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers = process_runtime_controllers_for_mode(
                &plan,
                adapter,
                persistent,
                process_config,
                scheduler,
            )?;
            let captured = build_bundle_from_captured_refit(CapturedRefitBundleInput {
                plan: &plan,
                data_provider: &data_provider,
                runtime_controllers: &runtime_controllers,
                bundle_id,
                variant_id,
                selections: BTreeMap::new(),
                run_id,
                root_seed,
                scheduler,
                selection_metric: RegressionMetricKind::Rmse,
                operator_variant_models: Vec::new(),
                resource_limits: None,
            })
            .with_context(|| "process refit bundle capture failed")?;
            emit_json(output.as_ref(), &captured.bundle, "execution bundle")?;
            if let Some(path) = lineage_output.as_ref() {
                emit_json(Some(path), &captured.lineage_records, "lineage records")?;
            }
        }
        Command::RunProcessCvRefitBundle {
            graph,
            campaign,
            controllers,
            envelope,
            adapter,
            persistent,
            process_workers,
            process_timeout_ms,
            process_retries,
            output,
            lineage_output,
            prediction_cache_output,
            bundle_id,
            variant_id,
            selection_metric,
            selections,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers = process_runtime_controllers_for_mode(
                &plan,
                adapter,
                persistent,
                process_config,
                scheduler,
            )?;
            let selections = read_selection_decisions(selections.as_ref())?;
            let captured = build_bundle_from_cv_then_captured_refit(CapturedRefitBundleInput {
                plan: &plan,
                data_provider: &data_provider,
                runtime_controllers: &runtime_controllers,
                bundle_id,
                variant_id,
                selections,
                run_id,
                root_seed,
                scheduler,
                selection_metric: selection_metric.into(),
                operator_variant_models: Vec::new(),
                resource_limits: None,
            })
            .with_context(|| "process CV+refit bundle capture failed")?;
            println!(
                "process cv refit bundle run: {} fit_cv result(s), {} OOF prediction block(s), {} refit result(s), {} captured artifact handle(s), {} prediction cache(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}",
                captured.fit_cv_result_count,
                captured.fit_cv_oof_prediction_block_count,
                captured.refit_result_count,
                captured.artifact_store.len(),
                captured.bundle.prediction_caches.len(),
                scheduler.scheduler.label(),
                scheduler.workers,
                configured_persistent_process_workers(persistent, process_workers),
                if persistent {
                    captured.observed_process_worker_count
                } else {
                    0
                }
            );
            emit_json(output.as_ref(), &captured.bundle, "execution bundle")?;
            if let Some(path) = lineage_output.as_ref() {
                emit_json(Some(path), &captured.lineage_records, "lineage records")?;
            }
            if let Some(path) = prediction_cache_output.as_ref() {
                let payload_set = BundlePredictionCachePayloadSet {
                    bundle_id: captured.bundle.bundle_id.clone(),
                    schema_version: dag_ml_core::PREDICTION_CACHE_PAYLOAD_SCHEMA_VERSION,
                    caches: captured.prediction_cache_payloads.clone(),
                };
                payload_set
                    .validate_against_bundle(&captured.bundle)
                    .with_context(|| "prediction cache payloads do not match captured bundle")?;
                emit_json(Some(path), &payload_set, "prediction cache payload set")?;
            }
        }
        Command::RunProcessCvRefitReplay {
            graph,
            campaign,
            controllers,
            envelope,
            adapter,
            process_workers,
            process_timeout_ms,
            process_retries,
            bundle_id,
            variant_id,
            selection_metric,
            selections,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope.clone())?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers =
                persistent_process_runtime_controllers(&plan, adapter, process_config, scheduler)?;
            let selections = read_selection_decisions(selections.as_ref())?;
            let captured = build_bundle_from_cv_then_captured_refit(CapturedRefitBundleInput {
                plan: &plan,
                data_provider: &data_provider,
                runtime_controllers: &runtime_controllers,
                bundle_id,
                variant_id,
                selections,
                run_id: run_id.clone(),
                root_seed,
                scheduler,
                selection_metric: selection_metric.into(),
                operator_variant_models: Vec::new(),
                resource_limits: None,
            })
            .with_context(|| "process CV+refit capture before replay failed")?;
            // This graph/campaign path carries no operator models, so `effective_plan` is always
            // `None` and the replay binds to the union `plan` (unchanged). The `unwrap_or` keeps the
            // binding consistent with the DSL path should that ever change.
            let replay_plan = captured.effective_plan.as_ref().unwrap_or(&plan);
            let envelope_map = replay_envelope_map_for_bundle(&captured.bundle, &envelope);
            let replay_request = ReplayPhaseRequest {
                bundle_id: captured.bundle.bundle_id.clone(),
                phase: Phase::Predict,
                data_envelope_keys: envelope_map.keys().cloned().collect(),
            };
            let mut replay_ctx =
                RunContext::new(RunId::new(format!("{run_id}:predict"))?, Some(root_seed));
            let replay_results = execute_bundle_replay_with_scheduler(
                scheduler,
                BundleReplayExecution {
                    plan: replay_plan,
                    bundle: &captured.bundle,
                    replay_request: &replay_request,
                    prediction_cache_store: None,
                    controllers: &runtime_controllers,
                    data_provider: &data_provider,
                    artifact_store: &captured.artifact_store,
                    data_envelopes: &envelope_map,
                },
                &mut replay_ctx,
            )
            .with_context(|| "process replay after CV+refit capture failed")?;
            println!(
                "process cv refit replay run: {} fit_cv result(s), {} OOF prediction block(s), {} refit result(s), {} replay result(s), {} replay prediction block(s), {} captured artifact handle(s), {} prediction cache(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}, replay observed process worker(s)={}",
                captured.fit_cv_result_count,
                captured.fit_cv_oof_prediction_block_count,
                captured.refit_result_count,
                replay_results.len(),
                replay_ctx.prediction_store.blocks().len(),
                captured.artifact_store.len(),
                captured.bundle.prediction_caches.len(),
                scheduler.scheduler.label(),
                scheduler.workers,
                process_workers,
                captured.observed_process_worker_count,
                observed_process_worker_count(&replay_ctx)
            );
        }
        Command::PlanFolds { request, output } => {
            let plan: dag_ml_core::FoldPlanRequest =
                read_external_contract(&request, "fold plan", |text| {
                    dag_ml_core::canonical::deserialize_external_contract(
                        text,
                        "fold plan",
                        DagMlError::CampaignValidation,
                    )
                })?;
            emit_json(output.as_ref(), &plan.plan()?, "planned folds")?;
        }
        Command::ExpandTemplate {
            input,
            start,
            stop,
            output,
        } => {
            let template = read_external_contract(&input, "ordered template", |text| {
                dag_ml_core::generation::template::OrderedTemplate::from_ordered_json(text)
                    .map_err(DagMlError::GraphValidation)
            })?;
            let page = template
                .page(start, stop)
                .map_err(DagMlError::RuntimeValidation)?;
            emit_json(output.as_ref(), &page, "ordered template page")?;
        }
        Command::ContiguousStackFolds {
            sample_ids,
            splits,
            output,
        } => {
            let ids = read_external_contract(&sample_ids, "ordered stack sample IDs", |text| {
                dag_ml_core::canonical::deserialize_external_contract(
                    text,
                    "ordered stack sample IDs",
                    DagMlError::CampaignValidation,
                )
            })?;
            let folds = dag_ml_core::contiguous_stack_folds(ids, splits)?;
            emit_json(output.as_ref(), &folds, "ordered stack folds")?;
        }
        Command::ContiguousStackTrainingScopes {
            outer_folds,
            inner_splits,
            output,
        } => {
            let folds =
                read_external_contract(&outer_folds, "ordered stack outer folds", |text| {
                    dag_ml_core::canonical::deserialize_external_contract(
                        text,
                        "ordered stack outer folds",
                        DagMlError::CampaignValidation,
                    )
                })?;
            let scopes = dag_ml_core::contiguous_stack_training_scopes(&folds, inner_splits)?;
            emit_json(output.as_ref(), &scopes, "ordered stack training scopes")?;
        }
        Command::RunProcessNestedStackSelection {
            request,
            controllers,
            envelope,
            adapter,
            persistent,
            process_timeout_ms,
            fit_only_folds,
            responses,
            output,
        } => {
            let manifests: Vec<dag_ml_core::ControllerManifest> =
                read_json(&controllers, "trusted controller manifests")?;
            let mut registry = ControllerRegistry::new();
            for manifest in manifests {
                registry.register(manifest)?;
            }
            let envelope: ExternalDataPlanEnvelope = read_json(&envelope, "data envelope")?;
            let provider = InMemoryDataProvider::with_envelope(
                ControllerId::new("controller:process.nested_stack_selection.provider")?,
                envelope,
            )?;
            let config = process_adapter_runtime_config(1, process_timeout_ms, 0)?;
            let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1)?;
            let ids = registry.manifests().map(|manifest| &manifest.controller_id);
            let controllers = if persistent {
                process_adapter::persistent_process_runtime_controllers_for_ids(
                    ids, adapter, config, scheduler,
                )?
            } else {
                process_adapter::process_runtime_controllers_for_ids(
                    ids, adapter, config, scheduler,
                )?
            };
            if let Some(folds) = fit_only_folds {
                let request =
                    read_external_contract(&request, "fit-only selection request", |text| {
                        dag_ml_core::canonical::deserialize_external_contract(
                            text,
                            "fit-only selection request",
                            DagMlError::CampaignValidation,
                        )
                    })?;
                let folds = read_external_contract(&folds, "fit-only folds", |text| {
                    dag_ml_core::canonical::deserialize_external_contract(
                        text,
                        "fit-only folds",
                        DagMlError::CampaignValidation,
                    )
                })?;
                let result = dag_ml_core::select_parameters_for_full_fit(
                    &request,
                    &folds,
                    &registry,
                    &controllers,
                    &provider,
                    &dag_ml_core::BuiltinNestedSelectionMetrics,
                )?;
                emit_json(output.as_ref(), &result, "fit-only selection")?;
            } else {
                let request: dag_ml_core::NestedStackSelectionRequest =
                    read_external_contract(&request, "nested stack selection request", |text| {
                        dag_ml_core::canonical::deserialize_external_contract(
                            text,
                            "nested stack selection request",
                            DagMlError::CampaignValidation,
                        )
                    })?;
                if let Some(responses) = responses {
                    let names: Vec<String> = read_json(&responses, "joint response names")?;
                    let result = dag_ml_core::execute_nested_response_stack_selection(
                        &request,
                        &names,
                        &registry,
                        &controllers,
                        &provider,
                        &dag_ml_core::BuiltinNestedSelectionMetrics,
                    )?;
                    emit_json(output.as_ref(), &result, "nested response stack selection")?;
                } else {
                    let result = dag_ml_core::execute_nested_stack_selection(
                        &request,
                        &registry,
                        &controllers,
                        &provider,
                        &dag_ml_core::BuiltinNestedSelectionMetrics,
                    )?;
                    emit_json(output.as_ref(), &result, "nested stack selection")?;
                }
            }
        }
        Command::RunProcessDslCvRefitBundle {
            dsl,
            controllers,
            envelope,
            adapter,
            persistent,
            no_refit,
            refit_top_k,
            process_workers,
            process_timeout_ms,
            process_retries,
            output,
            lineage_output,
            prediction_cache_output,
            oof_average_output,
            node_results_output,
            bundle_id,
            variant_id,
            selection_metric,
            selections,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
            cpu_threads,
            gpu_devices,
        } => {
            // Read the envelope first so plan-time data-aware branch fan-out can
            // discover partition values from its coordinator relations before the
            // plan is built.
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let (plan, operator_variant_models) =
                build_plan_and_operator_models_from_dsl_path_with_envelope(
                    &dsl,
                    &controllers,
                    &envelope,
                    plan_id,
                )?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers = process_runtime_controllers_for_mode(
                &plan,
                adapter,
                persistent,
                process_config,
                scheduler,
            )?;
            let selections = read_selection_decisions(selections.as_ref())?;
            let captured = build_bundle_from_cv_with_refit_count(
                CapturedRefitBundleInput {
                    plan: &plan,
                    data_provider: &data_provider,
                    runtime_controllers: &runtime_controllers,
                    bundle_id,
                    variant_id,
                    selections,
                    run_id,
                    root_seed,
                    scheduler,
                    selection_metric: selection_metric.into(),
                    operator_variant_models,
                    resource_limits: Some(TrainingResourceLimits {
                        cpu_threads,
                        memory_bytes: None,
                        gpu_devices,
                        wall_time_ms: None,
                    }),
                },
                !no_refit,
                refit_top_k,
            )
            .with_context(|| "process DSL CV+refit bundle capture failed")?;
            println!(
                "process DSL cv refit bundle run: {} fit_cv result(s), {} OOF prediction block(s), {} refit result(s), {} captured artifact handle(s), {} prediction cache(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}",
                captured.fit_cv_result_count,
                captured.fit_cv_oof_prediction_block_count,
                captured.refit_result_count,
                captured.artifact_store.len(),
                captured.bundle.prediction_caches.len(),
                scheduler.scheduler.label(),
                scheduler.workers,
                configured_persistent_process_workers(persistent, process_workers),
                if persistent {
                    captured.observed_process_worker_count
                } else {
                    0
                }
            );
            emit_json(output.as_ref(), &captured.bundle, "execution bundle")?;
            if let Some(path) = oof_average_output.as_ref() {
                emit_json(
                    Some(path),
                    &captured.oof_average_results,
                    "OOF average results",
                )?;
            }
            if let Some(path) = node_results_output.as_ref() {
                emit_json(
                    Some(path),
                    &captured.node_result_rows(),
                    "native node results",
                )?;
            }
            if let Some(path) = lineage_output.as_ref() {
                emit_json(Some(path), &captured.lineage_records, "lineage records")?;
            }
            if let Some(path) = prediction_cache_output.as_ref() {
                let payload_set = BundlePredictionCachePayloadSet {
                    bundle_id: captured.bundle.bundle_id.clone(),
                    schema_version: dag_ml_core::PREDICTION_CACHE_PAYLOAD_SCHEMA_VERSION,
                    caches: captured.prediction_cache_payloads.clone(),
                };
                payload_set
                    .validate_against_bundle(&captured.bundle)
                    .with_context(|| "prediction cache payloads do not match captured bundle")?;
                emit_json(Some(path), &payload_set, "prediction cache payload set")?;
            }
        }
        Command::RunProcessDslRefitPhase {
            dsl,
            controllers,
            envelope,
            training_sample_ids,
            adapter,
            persistent,
            process_workers,
            process_timeout_ms,
            process_retries,
            output,
            package_output,
            package_id,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
            cpu_threads,
            gpu_devices,
        } => {
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let ids: Vec<String> = read_json(&training_sample_ids, "training sample ids")?;
            let ids = ids
                .into_iter()
                .map(SampleId::new)
                .collect::<dag_ml_core::Result<Vec<_>>>()?;
            let (plan, operator_models) =
                build_plan_and_operator_models_from_dsl_path_with_envelope(
                    &dsl,
                    &controllers,
                    &envelope,
                    plan_id,
                )?;
            if !operator_models.is_empty() || plan.variants.len() != 1 || plan.fold_set.is_some() {
                bail!("explicit REFIT phase requires one concrete no-splitter pipeline without unresolved operator choices");
            }
            plan.campaign.validate_data_envelope_relations(&envelope)?;
            let provider = ExplicitPhaseDataProvider::new(
                ControllerId::new("controller:data.provider")?,
                envelope.clone(),
                Some(ids.clone()),
            )?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers = process_runtime_controllers_for_mode(
                &plan,
                adapter,
                persistent,
                process_config,
                scheduler,
            )?;
            let resource_limits = TrainingResourceLimits {
                cpu_threads,
                memory_bytes: None,
                gpu_devices,
                wall_time_ms: None,
            };
            if let Some(path) = package_output.as_ref() {
                let execution = dag_ml_core::execute_initial_full_refit(
                    dag_ml_core::InitialFullRefitExecutionInput {
                        package_id,
                        run_id: RunId::new(run_id)?,
                        plan: &plan,
                        training_envelope: &envelope,
                        training_sample_ids: &ids,
                        controllers: &runtime_controllers,
                        data_provider: &provider,
                        root_seed: Some(root_seed),
                        resource_limits: Some(resource_limits),
                        scheduler: match scheduler.scheduler {
                            CliScheduler::Sequential => {
                                dag_ml_core::InitialRefitScheduler::Sequential
                            }
                            CliScheduler::Parallel => {
                                dag_ml_core::InitialRefitScheduler::Parallel {
                                    workers: scheduler.workers,
                                }
                            }
                        },
                    },
                )
                .with_context(|| "explicit process DSL initial full-refit package failed")?;
                emit_json(Some(path), &execution.package, "initial full-refit package")?;
                emit_json(
                    output.as_ref(),
                    &dag_ml_core::attach_initial_refit_procedure_record(
                        dag_ml_core::attach_initial_refit_data_outputs(
                            serde_json::json!({
                                "node_results": execution.results, "phase": Phase::Refit,
                                "effective_plan": plan, "initial_full_refit_package": execution.package,
                                "scores": execution.scores,
                            }),
                            &execution.data_outputs,
                        )?,
                        execution.procedure_record.as_ref(),
                    )?,
                    "explicit phase outcome",
                )?;
                return Ok(());
            }
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            ctx.resource_limits = Some(resource_limits);
            let results = execute_campaign_phase_with_scheduler(
                scheduler,
                &plan,
                &runtime_controllers,
                &provider,
                &mut ctx,
                Phase::Refit,
            )
            .with_context(|| "explicit process DSL REFIT phase failed")?;
            let scores = ctx.build_score_set(plan.id.clone(), None);
            emit_json(
                output.as_ref(),
                &serde_json::json!({
                    "node_results": results, "scores": scores, "phase": Phase::Refit,
                    "effective_plan": plan,
                }),
                "explicit phase outcome",
            )?;
        }
        Command::RunProcessInitialFullRefitPredict {
            package,
            envelope,
            adapter,
            artifact_handles,
            output_ids,
            output,
            run_id,
            persistent,
            process_workers,
            process_timeout_ms,
            process_retries,
        } => {
            let package_json = std::fs::read_to_string(&package)?;
            let package = dag_ml_core::InitialFullRefitPackage::from_json(&package_json)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "PREDICT data-plan envelope")?;
            let handles: BTreeMap<ArtifactId, HandleRef> =
                read_json(&artifact_handles, "REFIT artifact handles")?;
            let output_ids: Vec<String> = read_json(&output_ids, "PREDICT output IDs")?;
            if handles.keys().collect::<BTreeSet<_>>()
                != package
                    .artifacts
                    .iter()
                    .filter(|artifact| {
                        artifact.load_mode == dag_ml_core::ArtifactLoadMode::HostSidecar
                    })
                    .map(|artifact| &artifact.record.artifact.id)
                    .collect()
            {
                bail!("initial full-refit PREDICT handles must exactly cover package host-sidecar artifacts");
            }
            let provider = ExplicitPhaseDataProvider::new(
                ControllerId::new("controller:data.provider")?,
                envelope.clone(),
                None,
            )?;
            let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1)?;
            let controllers = process_runtime_controllers_for_mode(
                &package.effective_plan,
                adapter,
                persistent,
                process_adapter_runtime_config(
                    process_workers,
                    process_timeout_ms,
                    process_retries,
                )?,
                scheduler,
            )?;
            let mut artifact_store = InMemoryArtifactStore::new();
            for artifact in &package.artifacts {
                if artifact.load_mode != dag_ml_core::ArtifactLoadMode::HostSidecar {
                    continue;
                }
                artifact_store.register(
                    &artifact.record,
                    handles[&artifact.record.artifact.id].clone(),
                )?;
            }
            let replay = dag_ml_core::execute_initial_full_refit_prediction(
                dag_ml_core::InitialRefitReplayInput {
                    package: &package,
                    envelope: &envelope,
                    output_ids: &output_ids,
                    run_id: RunId::new(run_id)?,
                    controllers: &controllers,
                    data_provider: &provider,
                    artifact_store: &artifact_store,
                },
            )?;
            emit_json(
                output.as_ref(),
                &dag_ml_core::attach_initial_refit_data_outputs(
                    serde_json::json!({
                        "replay_outcome": replay.outcome, "node_results": replay.results,
                    }),
                    &replay.data_outputs,
                )?,
                "initial full-refit PREDICT outcome",
            )?;
        }
        Command::RunProcessDslFitCv {
            dsl,
            controllers,
            envelope,
            adapter,
            output,
            process_workers,
            process_timeout_ms,
            process_retries,
            plan_id,
            run_id,
            root_seed,
        } => {
            let (plan, operator_models) =
                build_plan_and_operator_models_from_dsl_path(&dsl, &controllers, plan_id)?;
            if !operator_models.is_empty() || plan.variants.len() != 1 {
                bail!("explicit FIT_CV evaluates one concrete pipeline variant; it never selects");
            }
            if plan.fold_set.is_none() {
                bail!("explicit FIT_CV requires a split invocation with a FoldSet");
            }
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope)?;
            let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1)?;
            let runtime_controllers = persistent_process_runtime_controllers(
                &plan,
                adapter,
                process_adapter_runtime_config(
                    process_workers,
                    process_timeout_ms,
                    process_retries,
                )?,
                scheduler,
            )?;
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            ctx.variant_id = Some(plan.variants[0].variant_id.clone());
            let results = execute_campaign_phase_with_scheduler(
                scheduler,
                &plan,
                &runtime_controllers,
                &data_provider,
                &mut ctx,
                Phase::FitCv,
            )
            .with_context(|| "explicit process DSL FIT_CV phase failed")?;
            let scores = ctx.build_score_set(plan.id.clone(), None);
            emit_json(
                output.as_ref(),
                &serde_json::json!({
                    "phase": Phase::FitCv, "effective_plan": plan, "node_results": results,
                    "prediction_blocks": ctx.prediction_store.blocks(), "scores": scores,
                }),
                "explicit FIT_CV outcome",
            )?;
        }
        Command::RunProcessDslCvRefitReplay {
            dsl,
            controllers,
            envelope,
            adapter,
            output,
            process_workers,
            process_timeout_ms,
            process_retries,
            bundle_id,
            variant_id,
            selection_metric,
            selections,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
            cpu_threads,
            gpu_devices,
        } => {
            let (plan, operator_variant_models) =
                build_plan_and_operator_models_from_dsl_path(&dsl, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope.clone())?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers =
                persistent_process_runtime_controllers(&plan, adapter, process_config, scheduler)?;
            let selections = read_selection_decisions(selections.as_ref())?;
            let captured = build_bundle_from_cv_then_captured_refit(CapturedRefitBundleInput {
                plan: &plan,
                data_provider: &data_provider,
                runtime_controllers: &runtime_controllers,
                bundle_id,
                variant_id,
                selections,
                run_id: run_id.clone(),
                root_seed,
                scheduler,
                selection_metric: selection_metric.into(),
                operator_variant_models,
                resource_limits: Some(TrainingResourceLimits {
                    cpu_threads,
                    memory_bytes: None,
                    gpu_devices,
                    wall_time_ms: None,
                }),
            })
            .with_context(|| "process DSL CV+refit capture before replay failed")?;
            // For operator-SELECT the captured bundle carries the pruned winner graph + the selected
            // operator variant, so the replay MUST bind to that pruned plan (it is what capture used);
            // otherwise it replays against the union `plan`, unchanged.
            let replay_plan = captured.effective_plan.as_ref().unwrap_or(&plan);
            let envelope_map = replay_envelope_map_for_bundle(&captured.bundle, &envelope);
            let replay_request = ReplayPhaseRequest {
                bundle_id: captured.bundle.bundle_id.clone(),
                phase: Phase::Predict,
                data_envelope_keys: envelope_map.keys().cloned().collect(),
            };
            let mut replay_ctx =
                RunContext::new(RunId::new(format!("{run_id}:predict"))?, Some(root_seed));
            let replay_results = execute_bundle_replay_with_scheduler(
                scheduler,
                BundleReplayExecution {
                    plan: replay_plan,
                    bundle: &captured.bundle,
                    replay_request: &replay_request,
                    prediction_cache_store: None,
                    controllers: &runtime_controllers,
                    data_provider: &data_provider,
                    artifact_store: &captured.artifact_store,
                    data_envelopes: &envelope_map,
                },
                &mut replay_ctx,
            )
            .with_context(|| "process DSL replay after CV+refit capture failed")?;
            println!(
                "process DSL cv refit replay run: {} fit_cv result(s), {} OOF prediction block(s), {} refit result(s), {} replay result(s), {} replay prediction block(s), {} captured artifact handle(s), {} prediction cache(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}, replay observed process worker(s)={}",
                captured.fit_cv_result_count,
                captured.fit_cv_oof_prediction_block_count,
                captured.refit_result_count,
                replay_results.len(),
                replay_ctx.prediction_store.blocks().len(),
                captured.artifact_store.len(),
                captured.bundle.prediction_caches.len(),
                scheduler.scheduler.label(),
                scheduler.workers,
                process_workers,
                captured.observed_process_worker_count,
                observed_process_worker_count(&replay_ctx)
            );
            if let Some(path) = output.as_ref() {
                emit_json(
                    Some(path),
                    &serde_json::json!({
                        "bundle": captured.bundle,
                        "fit_cv_result_count": captured.fit_cv_result_count,
                        "refit_result_count": captured.refit_result_count,
                        "oof_average_results": captured.oof_average_results,
                        "replay_node_results": replay_results,
                        "replay_prediction_blocks": replay_ctx.prediction_store.blocks(),
                        "replay_scores": replay_ctx.build_score_set(plan.id.clone(), None),
                    }),
                    "process DSL CV+REFIT+PREDICT outcome",
                )?;
            }
        }
        Command::RunProcessRefitReplay {
            graph,
            campaign,
            controllers,
            envelope,
            adapter,
            process_workers,
            process_timeout_ms,
            process_retries,
            bundle_id,
            variant_id,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let envelope: ExternalDataPlanEnvelope =
                read_json(&envelope, "external data-plan envelope")?;
            let data_provider = data_provider_for_training_envelope(&plan, envelope.clone())?;
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers =
                persistent_process_runtime_controllers(&plan, adapter, process_config, scheduler)?;
            let captured = build_bundle_from_captured_refit(CapturedRefitBundleInput {
                plan: &plan,
                data_provider: &data_provider,
                runtime_controllers: &runtime_controllers,
                bundle_id,
                variant_id,
                selections: BTreeMap::new(),
                run_id: run_id.clone(),
                root_seed,
                scheduler,
                selection_metric: RegressionMetricKind::Rmse,
                operator_variant_models: Vec::new(),
                resource_limits: None,
            })
            .with_context(|| "process refit capture before replay failed")?;
            let envelope_map = replay_envelope_map_for_bundle(&captured.bundle, &envelope);
            let replay_request = ReplayPhaseRequest {
                bundle_id: captured.bundle.bundle_id.clone(),
                phase: Phase::Predict,
                data_envelope_keys: envelope_map.keys().cloned().collect(),
            };
            let mut replay_ctx =
                RunContext::new(RunId::new(format!("{run_id}:predict"))?, Some(root_seed));
            let replay_results = execute_bundle_replay_with_scheduler(
                scheduler,
                BundleReplayExecution {
                    plan: &plan,
                    bundle: &captured.bundle,
                    replay_request: &replay_request,
                    prediction_cache_store: None,
                    controllers: &runtime_controllers,
                    data_provider: &data_provider,
                    artifact_store: &captured.artifact_store,
                    data_envelopes: &envelope_map,
                },
                &mut replay_ctx,
            )
            .with_context(|| "process replay after refit capture failed")?;
            println!(
                "process refit replay run: {} refit result(s), {} replay result(s), {} replay prediction block(s), {} captured artifact handle(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}, replay observed process worker(s)={}",
                captured.refit_result_count,
                replay_results.len(),
                replay_ctx.prediction_store.blocks().len(),
                captured.artifact_store.len(),
                scheduler.scheduler.label(),
                scheduler.workers,
                process_workers,
                captured.observed_process_worker_count,
                observed_process_worker_count(&replay_ctx)
            );
        }
        Command::ValidateBundle {
            bundle,
            graph,
            campaign,
            controllers,
            envelopes,
            replay_request,
            prediction_cache_payload,
            prediction_cache_store,
            artifact_manifest,
            plan_id,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            bundle
                .validate_against_plan(&plan)
                .with_context(|| "execution bundle does not match plan")?;
            let envelope_map = read_replay_envelopes(&envelopes)?;
            if !envelope_map.is_empty() {
                bundle
                    .validate_replay_envelopes(&envelope_map)
                    .with_context(|| "replay envelopes do not match bundle")?;
            }
            let prediction_cache_payloads =
                read_optional_prediction_cache_payload(prediction_cache_payload.as_ref())?;
            if let Some(payloads) = prediction_cache_payloads.as_ref() {
                payloads
                    .validate_against_bundle(&bundle)
                    .with_context(|| "prediction cache payload set does not match bundle")?;
            }
            let file_prediction_cache_store = prediction_cache_store
                .as_ref()
                .map(|store_dir| validate_prediction_cache_store(&bundle, store_dir))
                .transpose()?;
            if prediction_cache_payloads.is_some() && file_prediction_cache_store.is_some() {
                bail!(
                    "use either --prediction-cache-payload or --prediction-cache-store, not both"
                );
            }
            let file_artifact_manifest_store = artifact_manifest
                .as_ref()
                .map(|manifest_dir| validate_file_artifact_manifest_store(&bundle, manifest_dir))
                .transpose()?;
            if let Some(replay_request) = replay_request {
                let request: ReplayPhaseRequest =
                    read_json(&replay_request, "replay phase request")?;
                if prediction_cache_payloads.is_some() {
                    request
                        .validate_for_bundle_with_prediction_cache_payloads(
                            &bundle,
                            prediction_cache_payloads.as_ref(),
                        )
                        .with_context(|| "replay request does not match bundle")?;
                } else {
                    request
                        .validate_for_bundle_with_prediction_cache_store(
                            &bundle,
                            file_prediction_cache_store.is_some(),
                        )
                        .with_context(|| "replay request does not match bundle")?;
                }
            }
            println!(
                "valid bundle: {}, selection(s)={}, artifact(s)={}, prediction requirement(s)={}, prediction cache(s)={}, prediction cache payload(s)={}, prediction cache store cache(s)={}, data requirement(s)={}, replay envelope(s)={}, artifact manifest entries={}",
                bundle.bundle_id,
                bundle.selections.len(),
                bundle.refit_artifacts.len(),
                bundle.prediction_requirements.len(),
                bundle.prediction_caches.len(),
                prediction_cache_payloads
                    .as_ref()
                    .map_or(0, |payloads| payloads.caches.len()),
                file_prediction_cache_store
                    .as_ref()
                    .map_or(0, CliPredictionCacheStore::entry_count),
                bundle.data_requirements.len(),
                envelope_map.len(),
                file_artifact_manifest_store
                    .as_ref()
                    .map_or(0, |store| store.manifest().artifacts.len())
            );
        }
        Command::ValidatePredictionCache { bundle, payload } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let payload: BundlePredictionCachePayloadSet =
                read_json(&payload, "prediction cache payload set")?;
            payload
                .validate_against_bundle(&bundle)
                .with_context(|| "prediction cache payload set does not match bundle")?;
            println!(
                "valid prediction cache payload set: bundle={}, cache(s)={}",
                payload.bundle_id,
                payload.caches.len()
            );
        }
        Command::ExportPredictionCacheStore {
            bundle,
            payload,
            output_dir,
            format,
        } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let payload: BundlePredictionCachePayloadSet =
                read_json(&payload, "prediction cache payload set")?;
            let (bundle_id, cache_count, format_label) = match format {
                CliPredictionCacheStoreFormat::Json => {
                    let manifest =
                        FilePredictionCacheStore::write_payload_set(&output_dir, &bundle, &payload)
                            .with_context(|| "failed to export JSON prediction cache store")?;
                    (manifest.bundle_id, manifest.caches.len(), "json")
                }
                CliPredictionCacheStoreFormat::Arrow => {
                    let manifest = ArrowPredictionCacheStore::write_payload_set(
                        &output_dir,
                        &bundle,
                        &payload,
                    )
                    .with_context(|| "failed to export Arrow prediction cache store")?;
                    (manifest.bundle_id, manifest.caches.len(), "arrow-ipc")
                }
            };
            println!(
                "wrote prediction cache store: bundle={}, cache(s)={}, format={}, dir={}",
                bundle_id,
                cache_count,
                format_label,
                output_dir.display()
            );
        }
        Command::ValidatePredictionCacheStore { bundle, store_dir } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let store = validate_prediction_cache_store(&bundle, &store_dir)?;
            println!(
                "valid prediction cache store: bundle={}, cache(s)={}, format={}, dir={}",
                store.bundle_id(),
                store.entry_count(),
                store.format_label(),
                store_dir.display()
            );
        }
        Command::ExportArtifactManifest { bundle, output_dir } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let manifest = FileArtifactManifestStore::write(&output_dir, &bundle)
                .with_context(|| "failed to export artifact manifest")?;
            println!(
                "wrote artifact manifest: bundle={}, artifact(s)={}, dir={}",
                manifest.bundle_id,
                manifest.artifacts.len(),
                output_dir.display()
            );
        }
        Command::ValidateArtifactManifest {
            bundle,
            manifest_dir,
        } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let store = validate_file_artifact_manifest_store(&bundle, &manifest_dir)?;
            println!(
                "valid artifact manifest: bundle={}, artifact(s)={}, dir={}",
                store.manifest().bundle_id,
                store.manifest().artifacts.len(),
                manifest_dir.display()
            );
        }
        Command::ExportArtifactPayloadStore {
            bundle,
            source_dir,
            output_dir,
        } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let store =
                FileArtifactPayloadStore::write_from_source(&output_dir, &source_dir, &bundle)
                    .with_context(|| "failed to export artifact payload store")?;
            println!(
                "wrote artifact payload store: bundle={}, artifact(s)={}, dir={}",
                store.manifest().bundle_id,
                store.payload_count(),
                output_dir.display()
            );
        }
        Command::ValidateArtifactPayloadStore { bundle, store_dir } => {
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let store = validate_file_artifact_payload_store(&bundle, &store_dir)?;
            println!(
                "valid artifact payload store: bundle={}, artifact(s)={}, dir={}",
                store.manifest().bundle_id,
                store.payload_count(),
                store_dir.display()
            );
        }
        Command::ExportResearchProvenance {
            graph,
            campaign,
            controllers,
            bundle,
            lineage,
            artifact_manifest,
            prediction_cache_store,
            envelopes,
            output_dir,
            plan_id,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let lineage_records: Vec<LineageRecord> = lineage
                .as_ref()
                .map(|path| read_json(path, "lineage record list"))
                .transpose()?
                .unwrap_or_default();
            let envelope_map = read_replay_envelopes(&envelopes)?;
            let prediction_cache_store = prediction_cache_store
                .as_ref()
                .map(|store_dir| validate_file_prediction_cache_store(&bundle, store_dir))
                .transpose()?;
            let artifact_manifest_store = artifact_manifest
                .as_ref()
                .map(|manifest_dir| validate_file_artifact_manifest_store(&bundle, manifest_dir))
                .transpose()?;
            let package = build_research_provenance_package(
                &plan,
                &bundle,
                &lineage_records,
                &envelope_map,
                prediction_cache_store
                    .as_ref()
                    .map(|store| store.manifest()),
                artifact_manifest_store
                    .as_ref()
                    .map(|store| store.manifest()),
            )
            .with_context(|| "failed to build research provenance export")?;

            write_research_provenance_package(&output_dir, &package)?;
            println!(
                "wrote research provenance export: bundle={}, lineage record(s)={}, data envelope(s)={}, prediction cache manifest={}, artifact manifest={}, file(s)={}, dir={}",
                bundle.bundle_id,
                lineage_records.len(),
                envelope_map.len(),
                prediction_cache_store.is_some(),
                artifact_manifest_store.is_some(),
                package.files.len(),
                output_dir.display()
            );
        }
        Command::ValidateResearchProvenance { input_dir } => {
            let files = read_research_provenance_package_dir(&input_dir)?;
            let validation = validate_research_provenance_package_files(&files)
                .with_context(|| "failed to validate research provenance package")?;
            println!(
                "valid research provenance package: bundle={}, plan={}, file(s)={}, checksummed file(s)={}, lineage record(s)={}, data envelope(s)={}, prediction cache manifest={}, artifact manifest={}, dir={}",
                validation.bundle_id,
                validation.plan_id,
                validation.file_count,
                validation.checksummed_file_count,
                validation.lineage_record_count,
                validation.data_envelope_count,
                validation.has_prediction_cache_manifest,
                validation.has_artifact_manifest,
                input_dir.display()
            );
        }
        Command::ExportOpenLineage {
            input_dir,
            event_time,
            namespace,
            output,
        } => {
            let files = read_research_provenance_package_dir(&input_dir)?;
            let event = build_openlineage_run_event_from_package_files(
                &files,
                namespace.as_str(),
                event_time.as_str(),
            )
            .with_context(|| "failed to build OpenLineage run event")?;
            emit_json(output.as_ref(), &event, "OpenLineage run event")?;
        }
        Command::RunMockReplay {
            graph,
            campaign,
            controllers,
            bundle,
            replay_request,
            prediction_cache_payload,
            prediction_cache_store,
            artifact_payload_store,
            envelopes,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let replay_request: ReplayPhaseRequest =
                read_json(&replay_request, "replay phase request")?;
            let prediction_cache_payloads =
                read_optional_prediction_cache_payload(prediction_cache_payload.as_ref())?;
            let prediction_cache_store = optional_prediction_cache_store(
                &bundle,
                prediction_cache_payloads,
                prediction_cache_store.as_ref(),
            )?;
            let envelope_map = read_replay_envelopes(&envelopes)?;
            if envelope_map.is_empty() {
                bail!("run-mock-replay requires at least one --envelope KEY=PATH argument");
            }

            let mut data_provider =
                InMemoryDataProvider::new(ControllerId::new("controller:data.provider")?);
            for envelope in envelope_map.values() {
                data_provider.register_envelope(envelope.clone())?;
            }
            let artifact_store =
                optional_mock_artifact_store(&plan, &bundle, artifact_payload_store.as_ref())?;
            let runtime_controllers = mock_runtime_controllers(&plan)?;
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let results = execute_bundle_replay_with_scheduler(
                scheduler,
                BundleReplayExecution {
                    plan: &plan,
                    bundle: &bundle,
                    replay_request: &replay_request,
                    prediction_cache_store: prediction_cache_store
                        .as_ref()
                        .map(|store| store as &dyn RuntimePredictionCacheStore),
                    controllers: &runtime_controllers,
                    data_provider: &data_provider,
                    artifact_store: &artifact_store,
                    data_envelopes: &envelope_map,
                },
                &mut ctx,
            )
            .with_context(|| "mock replay execution failed")?;
            let explanation_blocks: usize =
                results.iter().map(|result| result.explanations.len()).sum();
            println!(
                "mock replay run: {} result(s), {} lineage record(s), {} prediction block(s), {} explanation block(s), {} data handle(s), {} data view(s), {} artifact handle(s), {} prediction cache handle(s), scheduler={}, scheduler worker(s)={}",
                results.len(),
                ctx.lineage.len(),
                ctx.prediction_store.blocks().len(),
                explanation_blocks,
                data_provider.handle_records().len(),
                data_provider.view_records().len(),
                artifact_store.artifact_handle_count(),
                prediction_cache_store
                    .as_ref()
                    .map(CliPredictionCacheStore::materialization_record_count)
                    .unwrap_or(0),
                scheduler.scheduler.label(),
                scheduler.workers
            );
        }
        Command::RunProcessLoadedPredictorReplay(args) => {
            run_loaded_process_replay(args, false)?;
        }
        Command::RunProcessLoadedRefitReplay(args) => {
            run_loaded_process_replay(args, true)?;
        }
        Command::RunProcessReplay {
            graph,
            campaign,
            controllers,
            bundle,
            artifact_handles,
            replay_request,
            prediction_cache_payload,
            prediction_cache_store,
            envelopes,
            adapter,
            persistent,
            process_workers,
            process_timeout_ms,
            process_retries,
            plan_id,
            run_id,
            root_seed,
            scheduler,
            scheduler_workers,
            score_output,
            output,
        } => {
            let plan = build_plan_from_paths(&graph, &campaign, &controllers, plan_id)?;
            let bundle =
                read_external_contract(&bundle, "execution bundle", ExecutionBundle::from_json)?;
            let replay_request: ReplayPhaseRequest =
                read_json(&replay_request, "replay phase request")?;
            let prediction_cache_payloads =
                read_optional_prediction_cache_payload(prediction_cache_payload.as_ref())?;
            let prediction_cache_store = optional_prediction_cache_store(
                &bundle,
                prediction_cache_payloads,
                prediction_cache_store.as_ref(),
            )?;
            let envelope_map = read_replay_envelopes(&envelopes)?;
            if envelope_map.is_empty() {
                bail!("run-process-replay requires at least one --envelope KEY=PATH argument");
            }

            let mut data_provider =
                InMemoryDataProvider::new(ControllerId::new("controller:data.provider")?);
            for envelope in envelope_map.values() {
                data_provider.register_envelope(envelope.clone())?;
            }
            let artifact_store = if let Some(path) = artifact_handles.as_ref() {
                host_artifact_store(&plan, &bundle, path)?
            } else {
                mock_artifact_store(&plan, &bundle)?
            };
            let process_config = process_adapter_runtime_config(
                process_workers,
                process_timeout_ms,
                process_retries,
            )?;
            let scheduler = SchedulerConfig::new(scheduler, scheduler_workers)?;
            let runtime_controllers = process_runtime_controllers_for_mode(
                &plan,
                adapter,
                persistent,
                process_config,
                scheduler,
            )?;
            let mut ctx = RunContext::new(RunId::new(run_id)?, Some(root_seed));
            let results = execute_bundle_replay_with_scheduler(
                scheduler,
                BundleReplayExecution {
                    plan: &plan,
                    bundle: &bundle,
                    replay_request: &replay_request,
                    prediction_cache_store: prediction_cache_store
                        .as_ref()
                        .map(|store| store as &dyn RuntimePredictionCacheStore),
                    controllers: &runtime_controllers,
                    data_provider: &data_provider,
                    artifact_store: &artifact_store,
                    data_envelopes: &envelope_map,
                },
                &mut ctx,
            )
            .with_context(|| "process replay execution failed")?;
            println!(
                "process replay run: {} result(s), {} lineage record(s), {} prediction block(s), {} data handle(s), {} data view(s), {} artifact handle(s), {} prediction cache handle(s), scheduler={}, scheduler worker(s)={}, configured process worker(s)={}, observed process worker(s)={}",
                results.len(),
                ctx.lineage.len(),
                ctx.prediction_store.blocks().len(),
                data_provider.handle_records().len(),
                data_provider.view_records().len(),
                artifact_store.len(),
                prediction_cache_store
                    .as_ref()
                    .map(CliPredictionCacheStore::materialization_record_count)
                    .unwrap_or(0),
                scheduler.scheduler.label(),
                scheduler.workers,
                configured_persistent_process_workers(persistent, process_workers),
                observed_persistent_process_worker_count(persistent, &ctx)
            );
            // Persist the native scores collected during replay (e.g. the final-test score from a
            // PREDICT replay) when the host requested it.
            let scores = ctx.build_score_set(plan.id.clone(), None);
            if let Some(score_path) = score_output {
                emit_json(Some(&score_path), &scores, "replay scores")?;
            }
            if let Some(path) = output.as_ref() {
                emit_json(
                    Some(path),
                    &serde_json::json!({
                        "bundle_id": bundle.bundle_id,
                        "node_results": results,
                        "prediction_blocks": ctx.prediction_store.blocks(),
                        "scores": scores,
                    }),
                    "process bundle replay outcome",
                )?;
            }
        }
    }

    Ok(())
}
