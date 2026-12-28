//! Nonportable host-optimizer search with scheduler-owned candidate execution.
//!
//! The host proposes parameter values and receives native scores only. It never
//! supplies predictions, folds, or scalar scores through the tuner interface.
//! The host owns its optimizer and checkpoint format.

use super::*;
use crate::realization_evidence as realization;

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostHpoFoldReduction {
    Mean,
    Best,
    RobustBest,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoParameterBinding {
    pub node_id: NodeId,
    pub param_path: String,
    /// The other nodes of the same written step, one for each source or view. They take the value too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub copies: Vec<NodeId>,
}

impl HostHpoParameterBinding {
    pub(crate) fn nodes(&self) -> impl Iterator<Item = &NodeId> {
        std::iter::once(&self.node_id).chain(&self.copies)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoSearchRequest {
    pub target_node: NodeId,
    pub trial_budget: u32,
    pub metric: RegressionMetricKind,
    pub direction: crate::selection::MetricObjective,
    pub optimizer_descriptor: BTreeMap<String, serde_json::Value>,
    /// Consecutive trial budgets for a phased optimizer. Empty means one
    /// implicit phase. The budgets must sum to `trial_budget`; core owns the
    /// phase boundary while the proposal source owns sampler-specific state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phase_trial_budgets: Vec<u32>,
    /// Ask the host optimizer for a pruning decision after each native fold.
    #[serde(default, skip_serializing_if = "is_false")]
    pub progressive_pruning: bool,
    /// None preserves the original global OOF objective. Fold reductions are
    /// explicit selection evidence, never synthetic OOF ScoreSet reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_score_reduction: Option<HostHpoFoldReduction>,
    /// Public proposal paths mapped to operator-local parameters. Empty retains
    /// the original single-target routing and its serialized fingerprints.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameter_bindings: BTreeMap<String, HostHpoParameterBinding>,
    /// Compiler-owned immutable recipes. Absent preserves fixed-topology wire
    /// bytes, objective hashes and schema-1 checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_catalogue: Option<HostHpoStructuralCatalogue>,
    /// Score the trials by their intervals, and not by `metric`. The serial search does it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intervals: Option<IntervalObjective>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HostHpoBuildProfile {
    schema_version: u32,
    blas: bool,
    openmp: bool,
    cuda: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HostHpoParallelExecutionProfile {
    schema_version: u32,
    profile: String,
    workers: usize,
    cpu_threads: u32,
    gpu_devices: Vec<String>,
    build: HostHpoBuildProfile,
}

fn require_parallel_graph(graph: &crate::GraphSpec) -> Result<()> {
    for operator in graph.nodes.iter().filter_map(|node| node.operator.as_ref()) {
        if crate::operator_classification(operator)?.is_some() {
            return Err(DagMlError::RuntimeValidation("classification requires serial candidate execution regardless of the objective metric".into()));
        }
    }
    Ok(())
}

impl HostHpoSearchRequest {
    fn validated_phase_budgets(&self) -> Result<()> {
        if !self.phase_trial_budgets.is_empty()
            && (self.phase_trial_budgets.contains(&0)
                || self
                    .phase_trial_budgets
                    .iter()
                    .try_fold(0u32, |n, budget| n.checked_add(*budget))
                    != Some(self.trial_budget))
        {
            return Err(DagMlError::RuntimeValidation(
                "phase trial budgets must be positive and sum to the trial budget without overflow"
                    .into(),
            ));
        }
        Ok(())
    }

    fn validate_browser_execution(&self) -> Result<()> {
        if self.structural_catalogue.as_ref().is_some_and(|catalogue| {
            catalogue
                .entries
                .iter()
                .any(|entry| entry.graph.metadata.contains_key("python_torch_profile"))
        }) {
            return Err(DagMlError::RuntimeValidation(
                "Python Torch topology requires native serial host execution".into(),
            ));
        }
        if self
            .structural_catalogue
            .as_ref()
            .is_some_and(|catalogue| catalogue.topology_contract.is_some())
        {
            return Err(DagMlError::RuntimeValidation(
                "topology HPO currently requires serial candidate execution".into(),
            ));
        }
        if self.optimizer_descriptor.contains_key("parallel_execution") {
            return Err(DagMlError::RuntimeValidation(
                "parallel_execution is a native-only profile and is not supported by browser HPO"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Admit only the declared bounded sequential-numerics profile for typed
    /// recipes. The host attests its library build. The runtime signs
    /// that declaration into the objective/checkpoint and enforces its budget.
    /// Historical serial descriptors and generic host parallelism stay intact.
    pub fn validate_parallel_execution(
        &self,
        workers: usize,
    ) -> Result<Option<crate::training::TrainingResourceLimits>> {
        if workers > 1
            && self.structural_catalogue.as_ref().is_some_and(|catalogue| {
                catalogue
                    .entries
                    .iter()
                    .any(|entry| entry.graph.metadata.contains_key("python_torch_profile"))
            })
        {
            return Err(DagMlError::RuntimeValidation(
                "Python Torch topology requires serial candidate execution".into(),
            ));
        }
        if workers > 1 {
            if let Some(catalogue) = &self.structural_catalogue {
                for entry in &catalogue.entries {
                    require_parallel_graph(&entry.graph)?;
                }
            }
        }
        let typed = self
            .structural_catalogue
            .as_ref()
            .is_some_and(|catalogue| catalogue.topology_contract.is_some());
        let declaration = self.optimizer_descriptor.get("parallel_execution");
        if typed || declaration.is_some() {
            let declared_workers = match self.optimizer_descriptor.get("n_jobs") {
                None => Some(1),
                Some(value) => value.as_u64().and_then(|value| usize::try_from(value).ok()),
            };
            if declared_workers != Some(workers) {
                return Err(DagMlError::RuntimeValidation(
                    "typed host HPO n_jobs must match the actual worker budget".into(),
                ));
            }
            if workers > 1 && declaration.is_none() {
                return Err(DagMlError::RuntimeValidation(
                    "typed parallel host HPO requires a sequential build profile".into(),
                ));
            }
        }
        let Some(declaration) = declaration else {
            return Ok(None);
        };
        let profile: HostHpoParallelExecutionProfile = serde_json::from_value(declaration.clone())
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "invalid typed host HPO parallel_execution declaration: {error}"
                ))
            })?;
        if profile.schema_version != 1
            || profile.profile != "sequential_cpu_v1"
            || !(2..=4).contains(&workers)
            || profile.workers != workers
            || profile.cpu_threads != 1
            || !profile.gpu_devices.is_empty()
            || profile.build.schema_version != 1
            || profile.build.blas
            || profile.build.openmp
            || profile.build.cuda
            || !matches!(
                self.metric,
                RegressionMetricKind::Mse
                    | RegressionMetricKind::Rmse
                    | RegressionMetricKind::Mae
                    | RegressionMetricKind::R2
            )
            || self
                .optimizer_descriptor
                .get("sampler")
                .and_then(serde_json::Value::as_str)
                != Some("random")
            || self
                .optimizer_descriptor
                .get("pruner")
                .is_some_and(|value| !value.is_null() && value.as_str() != Some("none"))
            || self.progressive_pruning
            || self
                .optimizer_descriptor
                .contains_key("generated_view_mode")
        {
            return Err(DagMlError::RuntimeValidation(
                "typed parallel host HPO requires regression, workers 2..4, random sampling, no pruning, and the sequential CPU profile".into(),
            ));
        }
        Ok(Some(crate::training::TrainingResourceLimits {
            cpu_threads: 1,
            memory_bytes: None,
            gpu_devices: Vec::new(),
            wall_time_ms: None,
        }))
    }

    /// Inspect the actual graph as well as the signed catalogue. A regression
    /// metric or an absent catalogue cannot relabel a classifier as parallel-safe.
    pub fn validate_parallel_execution_for_plan(
        &self,
        workers: usize,
        plan: &ExecutionPlan,
    ) -> Result<Option<crate::training::TrainingResourceLimits>> {
        if workers > 1 && crate::python_torch_profile::has_torch_profile(plan) {
            return Err(DagMlError::RuntimeValidation(
                "Python Torch topology requires serial candidate execution".into(),
            ));
        }
        if workers > 1 {
            require_parallel_graph(&plan.graph_plan.graph)?;
        }
        self.validate_parallel_execution(workers)
    }

    pub(super) fn phase_index(&self, trial_index: u32) -> Option<u32> {
        if self.phase_trial_budgets.is_empty() {
            return None;
        }
        let mut end = 0u32;
        for (index, budget) in self.phase_trial_budgets.iter().enumerate() {
            end = end.checked_add(*budget)?;
            if trial_index < end {
                return Some(index as u32);
            }
        }
        None
    }

    pub(super) fn validate_parameter_bindings(&self, plan: &ExecutionPlan) -> Result<()> {
        crate::campaign::refuse_retired_wire_keys(
            &self.optimizer_descriptor,
            "optimizer descriptor",
        )?;
        if self.direction != self.objective() {
            return Err(DagMlError::RuntimeValidation(
                "host HPO direction must match metric objective".into(),
            ));
        }
        self.validated_phase_budgets()?;
        if let Some(folds) = &plan.fold_set {
            // The score of all folds together has every row, so it needs no minimum per fold.
            if self.fold_score_reduction.is_some()
                || self.progressive_pruning
                || folds.folds.len() == 1
            {
                crate::metrics::refuse_undefined_r2_folds(self.metric, folds)?;
            }
        }
        crate::python_torch_profile::validate_torch_search(plan, self)?;
        if let Some(catalogue) = &self.structural_catalogue {
            if catalogue.topology_contract.is_some() && self.progressive_pruning {
                return Err(DagMlError::RuntimeValidation(
                    "topology HPO does not support progressive pruning of nested stacking".into(),
                ));
            }
            if !self.parameter_bindings.is_empty()
                || catalogue
                    .entries
                    .first()
                    .is_none_or(|entry| entry.target_node != self.target_node)
            {
                return Err(DagMlError::RuntimeValidation(
                    "structural HPO requires its first recipe target and recipe-local bindings"
                        .into(),
                ));
            }
            return catalogue.validate_for_plan(plan);
        }
        let mut destinations = BTreeSet::new();
        for (path, binding) in &self.parameter_bindings {
            if path.trim().is_empty() || binding.param_path.trim().is_empty() {
                return Err(DagMlError::RuntimeValidation(
                    "host HPO parameter binding paths must be nonempty".into(),
                ));
            }
            for node_id in binding.nodes() {
                if plan.node_plans.get(node_id).is_none_or(|node| {
                    !matches!(
                        node.kind,
                        NodeKind::Model | NodeKind::Transform | NodeKind::YTransform
                    ) || !node.supported_phases.contains(&Phase::FitCv)
                }) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "host HPO parameter binding `{path}` requires an existing FIT_CV model or transform node: `{node_id}`"
                    )));
                }
                if !destinations.insert((node_id, &binding.param_path)) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "host HPO parameter bindings collide at `{node_id}.{}`",
                        binding.param_path
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn parameter_overrides(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
    ) -> Result<Vec<crate::generation::GenerationParamOverride>> {
        if let Some(catalogue) = &self.structural_catalogue {
            let recipe = catalogue.recipe(params)?;
            let active = params
                .iter()
                .filter(|(path, _)| *path != &catalogue.selector_path)
                .map(|(path, value)| (path.clone(), value.clone()))
                .collect();
            let mut routed = self.clone();
            routed.structural_catalogue = None;
            routed.target_node = recipe.target_node.clone();
            routed.parameter_bindings = recipe.parameter_bindings.clone();
            if recipe.parameter_bindings.is_empty() {
                return Ok(Vec::new());
            }
            return routed.parameter_overrides(&active);
        }
        if params.is_empty() || params.keys().any(|key| key.trim().is_empty()) {
            return Err(DagMlError::RuntimeValidation(
                "host HPO proposal parameters must be nonempty".into(),
            ));
        }
        if self.parameter_bindings.is_empty() {
            return Ok(vec![crate::generation::GenerationParamOverride {
                node_id: self.target_node.clone(),
                params: params.clone(),
            }]);
        }
        let mut grouped: BTreeMap<NodeId, BTreeMap<String, serde_json::Value>> = BTreeMap::new();
        for (path, value) in params {
            let binding = self.parameter_bindings.get(path).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "host HPO proposed parameter `{path}` has no parameter binding"
                ))
            })?;
            for node_id in binding.nodes() {
                let params = grouped.entry(node_id.clone()).or_default();
                params.insert(binding.param_path.clone(), value.clone());
            }
        }
        Ok(grouped
            .into_iter()
            .map(|(node_id, params)| crate::generation::GenerationParamOverride { node_id, params })
            .collect())
    }

    pub(super) fn target_for_plan<'a>(&'a self, plan: &ExecutionPlan) -> Result<&'a NodeId> {
        let Some(catalogue) = &self.structural_catalogue else {
            return Ok(&self.target_node);
        };
        let recipe_id = plan
            .variants
            .first()
            .and_then(|variant| variant.choices.get("host_hpo"))
            .and_then(|choice| choice.value.get("recipe_id"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "structural HPO candidate lacks recipe identity".into(),
                )
            })?;
        let recipe = catalogue
            .entries
            .iter()
            .find(|entry| entry.recipe_id.as_str() == recipe_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation("structural HPO candidate recipe is unknown".into())
            })?;
        if !plan.node_plans.contains_key(&recipe.target_node) {
            return Err(DagMlError::RuntimeValidation(
                "structural HPO target is outside candidate plan".into(),
            ));
        }
        Ok(&recipe.target_node)
    }
}

pub trait HostHpoProposalSource {
    fn ask(&mut self, trial_index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>>;
    /// Receive the core-owned phase for a candidate. Existing one-phase
    /// sources remain source-compatible through the default implementation.
    fn ask_in_phase(
        &mut self,
        trial_index: u32,
        _phase_index: Option<u32>,
    ) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        self.ask(trial_index)
    }
    fn tell(&mut self, trial_index: u32, score: f64) -> Result<()>;
    /// Return true to prune this trial after a report-grade intermediate score.
    fn report_intermediate(&mut self, _trial_index: u32, _step: u32, _score: f64) -> Result<bool> {
        Ok(false)
    }
    fn pruned(&mut self, _trial_index: u32) -> Result<()> {
        Ok(())
    }
    /// Terminalize a failed candidate before pairing durable optimizer state.
    fn fail(&mut self, _trial_index: u32, _error: &str) -> Result<()> {
        Ok(())
    }
    /// Receive the planned candidate of a trial, before its evaluation.
    fn candidate_planned(&mut self, _trial_index: u32, _plan: &ExecutionPlan) -> Result<()> {
        Ok(())
    }
    /// Observe the coordinator stage of a failing edge. The result is the error
    /// of the trial.
    fn stage_failure(
        &mut self,
        _trial_index: u32,
        _stage: realization::FailureStage,
        error: DagMlError,
    ) -> DagMlError {
        error
    }
}

/// Creates a fresh data-provider namespace for one candidate. Implementations
/// must preserve the attested input envelope while keeping handle maps local
/// to the candidate; the returned provider may move to a worker thread.
pub trait HostHpoCandidateProviderFactory: Send + Sync {
    fn create(&self, trial_index: u32) -> Result<Box<dyn RuntimeDataProvider + Send>>;

    /// Snapshot the cumulative generated views after a parallel window joins.
    /// Every terminal in that window receives the same snapshot, even when
    /// candidates finished out of order or one failed after reading views.
    fn batch_generated_view_manifest(
        &self,
        _has_success: bool,
    ) -> Result<Option<serde_json::Value>> {
        Ok(None)
    }
}

fn host_hpo_provider_manifest(
    provider: &dyn RuntimeDataProvider,
) -> Result<Option<serde_json::Value>> {
    let manifest = provider.generated_view_manifest()?;
    if provider.generated_views_enabled() && manifest.is_none() {
        return Err(DagMlError::RuntimeValidation(
            "generated host HPO provider produced no view manifest".into(),
        ));
    }
    Ok(manifest)
}

/// Build a controller registry with candidate-local host callback state.
pub trait HostHpoCandidateControllerFactory: Send + Sync {
    fn create(&self, trial_index: u32) -> Result<RuntimeControllerRegistry>;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoTrialEvidence {
    pub trial_index: u32,
    pub params: BTreeMap<String, serde_json::Value>,
    pub score: f64,
    pub variant_id: VariantId,
    pub scores: ScoreSet,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub objective_fold_scores: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_view_manifest: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostHpoSearchResult {
    pub profile: String,
    pub portable: bool,
    pub request_fingerprint: String,
    pub graph_fingerprint: String,
    pub controller_fingerprint: String,
    pub campaign_fingerprint: String,
    pub fold_set_fingerprint: String,
    pub trials: Vec<HostHpoTrialEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pruned_trials: Vec<HostHpoPrunedTrialEvidence>,
    pub selected_trial_index: u32,
    pub selected_params: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoPrunedTrialEvidence {
    pub trial_index: u32,
    pub params: BTreeMap<String, serde_json::Value>,
    pub variant_id: VariantId,
    pub scores: ScoreSet,
    pub intermediate_scores: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_view_manifest: Option<serde_json::Value>,
}

enum HostHpoEvaluation {
    Complete(HostHpoTrialEvidence, crate::selection::CandidateScore),
    Pruned(HostHpoPrunedTrialEvidence),
}

/// A trial that its operator ended is a pruned one. Nothing scores it, and `reason` keeps the
/// error for a search that has no other trial.
fn pruned_by_operator(
    evaluated: Result<HostHpoEvaluation>,
    plan: &ExecutionPlan,
    trial_index: u32,
    params: &BTreeMap<String, serde_json::Value>,
    generated_view_manifest: Option<serde_json::Value>,
    reason: &mut Option<DagMlError>,
) -> Result<HostHpoEvaluation> {
    let error = match evaluated {
        Err(error @ DagMlError::OperatorFailure { pruned: true, .. }) => error,
        evaluated => return evaluated,
    };
    reason.get_or_insert(error);
    Ok(HostHpoEvaluation::Pruned(HostHpoPrunedTrialEvidence {
        trial_index,
        params: params.clone(),
        variant_id: VariantId::new(format!("host_hpo:trial:{trial_index:010}"))?,
        scores: ScoreSet {
            schema_version: crate::metrics::SCORE_SET_SCHEMA_VERSION,
            plan_id: plan.id.clone(),
            selection_metric: None,
            reports: Vec::new(),
            failed_variants: Vec::new(),
        },
        intermediate_scores: Vec::new(),
        generated_view_manifest,
    }))
}

enum ParallelHostHpoEvent {
    Intermediate {
        trial_index: u32,
        step: u32,
        score: f64,
        reply: std::sync::mpsc::Sender<Result<bool>>,
    },
    Completed {
        trial_index: u32,
        evaluated: Box<Result<HostHpoEvaluation>>,
    },
}

/// Operational stopping state; cancellation never requests a REFIT.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostHpoSearchStatus {
    Running,
    Completed,
    Cancelled,
    Exhausted,
    Failed,
}

/// A terminal candidate. Failed fits carry no manufactured score.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostHpoTerminalTrial {
    Complete {
        evidence: HostHpoTrialEvidence,
    },
    Pruned {
        evidence: HostHpoPrunedTrialEvidence,
    },
    Failed {
        trial_index: u32,
        params: BTreeMap<String, serde_json::Value>,
        variant_id: VariantId,
        error: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        generated_view_manifest: Option<serde_json::Value>,
    },
}

impl HostHpoTerminalTrial {
    pub fn trial_index(&self) -> u32 {
        match self {
            Self::Complete { evidence } => evidence.trial_index,
            Self::Pruned { evidence } => evidence.trial_index,
            Self::Failed { trial_index, .. } => *trial_index,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCheckpointBinding {
    pub objective_fingerprint: String,
    pub graph_fingerprint: String,
    pub controller_fingerprint: String,
    pub campaign_fingerprint: String,
    pub fold_set_fingerprint: String,
    /// Canonical host-data envelope including schemas, identities and relations.
    /// Host content-version descriptors belong in that envelope or the request.
    pub data_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_catalogue_fingerprint: Option<String>,
}

/// Native score evidence, independent of opaque host optimizer bytes.
/// Producers atomically pair this document with their optimizer checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCheckpoint {
    pub schema_version: u32,
    pub binding: HostHpoCheckpointBinding,
    pub trials: Vec<HostHpoTerminalTrial>,
    pub fingerprint: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoInterruptedTrial {
    pub trial_index: u32,
    pub params: BTreeMap<String, serde_json::Value>,
}

fn canonical_checkpoint_trials(trials: &[HostHpoTerminalTrial]) -> Vec<HostHpoTerminalTrial> {
    let mut trials = trials.to_vec();
    for trial in &mut trials {
        let (params, manifest) = match trial {
            HostHpoTerminalTrial::Complete { evidence } => {
                (&mut evidence.params, &mut evidence.generated_view_manifest)
            }
            HostHpoTerminalTrial::Pruned { evidence } => {
                (&mut evidence.params, &mut evidence.generated_view_manifest)
            }
            HostHpoTerminalTrial::Failed {
                params,
                generated_view_manifest,
                ..
            } => (params, generated_view_manifest),
        };
        for value in params.values_mut() {
            value.sort_all_objects();
        }
        if let Some(value) = manifest {
            value.sort_all_objects();
        }
    }
    trials
}

impl HostHpoCheckpoint {
    fn seal(&mut self) -> Result<()> {
        // Only dynamic JSON objects use canonical key ordering. Keep the
        // typed schema field order and every scientific array order unchanged,
        // matching checkpoints written before serde_json/preserve_order.
        let trials = canonical_checkpoint_trials(&self.trials);
        self.fingerprint = stable_json_fingerprint(&(self.schema_version, &self.binding, &trials))?;
        Ok(())
    }

    pub fn verify_seal(&self) -> Result<()> {
        let mut sealed = self.clone();
        sealed.seal()?;
        if sealed.fingerprint != self.fingerprint {
            return Err(DagMlError::RuntimeValidation(
                "host HPO checkpoint integrity fingerprint mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Recover a trial prepared before an optimizer transition, then account
    /// for any candidates that were still in flight when the host stopped.
    /// In-flight candidates have no score evidence and become failed trials.
    pub fn recover_interrupted_trials(
        mut self,
        prepared: Option<Self>,
        interrupted: Vec<HostHpoInterruptedTrial>,
    ) -> Result<Self> {
        self.verify_seal()?;
        if let Some(prepared) = prepared {
            prepared.verify_seal()?;
            if prepared.schema_version != self.schema_version
                || prepared.binding != self.binding
                || prepared.trials.len() != self.trials.len() + 1
                || stable_json_fingerprint(&canonical_checkpoint_trials(
                    &prepared.trials[..self.trials.len()],
                ))? != stable_json_fingerprint(&canonical_checkpoint_trials(&self.trials))?
                || prepared
                    .trials
                    .last()
                    .map(HostHpoTerminalTrial::trial_index)
                    != Some(self.trials.len() as u32)
            {
                return Err(DagMlError::RuntimeValidation(
                    "host HPO prepared terminal does not extend the paired checkpoint".into(),
                ));
            }
            self = prepared;
        }
        for orphan in interrupted {
            if orphan.trial_index != self.trials.len() as u32
                || orphan.params.keys().any(|key| key.trim().is_empty())
            {
                return Err(DagMlError::RuntimeValidation(
                    "host HPO interrupted trial indices must extend checkpoint contiguously".into(),
                ));
            }
            self.trials.push(HostHpoTerminalTrial::Failed {
                trial_index: orphan.trial_index,
                params: orphan.params,
                variant_id: VariantId::new(format!("host_hpo:trial:{:010}", orphan.trial_index))?,
                error: "interrupted_before_native_evaluation".into(),
                generated_view_manifest: None,
            });
        }
        self.seal()?;
        Ok(self)
    }
}

/// Return false only to request cancellation at this completed-trial boundary.
pub trait HostHpoProgress {
    /// Persist a sealed prospective terminal checkpoint before the host
    /// optimizer is told. A durable host can recover a crash between the
    /// optimizer transition and the ordinary checkpoint publication.
    fn prepare_terminal(
        &mut self,
        _checkpoint: &HostHpoCheckpoint,
        _status: HostHpoSearchStatus,
    ) -> Result<()> {
        Ok(())
    }

    fn checkpoint(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        status: HostHpoSearchStatus,
    ) -> Result<bool>;
}

pub struct HostHpoResumeOptions {
    pub data_fingerprint: String,
    pub checkpoint: Option<HostHpoCheckpoint>,
}

impl HostHpoResumeOptions {
    pub fn from_envelope(
        envelope: &crate::data::ExternalDataPlanEnvelope,
        checkpoint: Option<HostHpoCheckpoint>,
    ) -> Result<Self> {
        envelope.validate()?;
        Ok(Self {
            data_fingerprint: stable_json_fingerprint(envelope)?,
            checkpoint,
        })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct HostHpoSearchOutcome {
    /// Absent when cancelled/exhausted before any successful candidate.
    #[serde(flatten)]
    pub result: Option<HostHpoSearchResult>,
    pub status: HostHpoSearchStatus,
    pub checkpoint: Option<HostHpoCheckpoint>,
}

// Keep these implementation sections in this module's privacy scope.
include!("host_hpo/worker.rs");
include!("host_hpo/scheduler.rs");
include!("host_hpo/checkpoint.rs");
include!("host_hpo/scoring.rs");
include!("host_hpo/capture_contract.rs");
include!("host_hpo/capture_events.rs");
include!("host_hpo/capture_admission.rs");
include!("host_hpo/capture_session.rs");
include!("host_hpo/capture_execution.rs");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_json_object_order_preserves_legacy_seal_and_rejects_content_tamper() {
        let mut checkpoint: HostHpoCheckpoint = serde_json::from_str(
            r#"{"schema_version":1,"binding":{"objective_fingerprint":"objective",
            "graph_fingerprint":"graph","controller_fingerprint":"controllers",
            "campaign_fingerprint":"campaign","fold_set_fingerprint":"folds",
            "data_fingerprint":"data"},"trials":[{"state":"failed","trial_index":0,
            "params":{"model":{"z":2,"a":1}},"variant_id":"trial:0","error":"fit failed",
            "generated_view_manifest":{"views":[{"sample_ids":["s2","s1"],
            "content":{"z":"sha-z","a":"sha-a"}}],"schema_version":1}}],"fingerprint":""}"#,
        )
        .unwrap();
        checkpoint.seal().unwrap();
        assert_eq!(
            checkpoint.fingerprint,
            "c012ba760617bcc51bb630baa6341292eab941691f2ab3b0dadb6657e1e3485f"
        );
        // Legacy typed struct field order; only JSON object keys are sorted.
        let legacy: HostHpoCheckpoint = serde_json::from_str(
            r#"{"schema_version":1,"binding":{"objective_fingerprint":"objective",
            "graph_fingerprint":"graph","controller_fingerprint":"controllers",
            "campaign_fingerprint":"campaign","fold_set_fingerprint":"folds",
            "data_fingerprint":"data"},"trials":[{"state":"failed","trial_index":0,
            "params":{"model":{"a":1,"z":2}},"variant_id":"trial:0","error":"fit failed",
            "generated_view_manifest":{"schema_version":1,"views":[{"content":{"a":"sha-a","z":"sha-z"},
            "sample_ids":["s2","s1"]}]}}],"fingerprint":""}"#,
        ).unwrap();
        assert_eq!(
            checkpoint.fingerprint,
            stable_json_fingerprint(&(legacy.schema_version, &legacy.binding, &legacy.trials,))
                .unwrap()
        );
        let mut sorted_wire = serde_json::to_value(&checkpoint).unwrap();
        sorted_wire.sort_all_objects(); // SDK checkpoint json.dump(sort_keys=True).
        let restored: HostHpoCheckpoint = serde_json::from_value(sorted_wire.clone()).unwrap();
        restored.verify_seal().unwrap();
        assert_eq!(restored.fingerprint, checkpoint.fingerprint);
        let mut changed = sorted_wire.clone();
        changed["trials"][0]["generated_view_manifest"]["views"][0]["content"]["a"] =
            serde_json::json!("foreign-content");
        assert!(serde_json::from_value::<HostHpoCheckpoint>(changed)
            .unwrap()
            .verify_seal()
            .is_err());
        let mut changed = sorted_wire;
        changed["trials"][0]["generated_view_manifest"]["views"][0]["sample_ids"] =
            serde_json::json!(["s1", "s2"]);
        assert!(serde_json::from_value::<HostHpoCheckpoint>(changed)
            .unwrap()
            .verify_seal()
            .is_err());

        // Recovery must compare canonical prospective prefixes too, without
        // changing the original checkpoint or accepting a tampered prefix.
        let mut prepared = checkpoint.clone();
        prepared.trials.push(HostHpoTerminalTrial::Failed {
            trial_index: 1,
            params: BTreeMap::new(),
            variant_id: VariantId::new("trial:1").unwrap(),
            error: "fit failed".into(),
            generated_view_manifest: None,
        });
        prepared.seal().unwrap();
        assert_eq!(
            restored
                .clone()
                .recover_interrupted_trials(Some(prepared), Vec::new())
                .unwrap()
                .trials
                .len(),
            2
        );
        let mut malformed = restored.clone();
        if let HostHpoTerminalTrial::Failed { params, .. } = &mut malformed.trials[0] {
            params.insert("extra".into(), serde_json::json!(1));
        }
        assert!(malformed
            .recover_interrupted_trials(None, Vec::new())
            .is_err());
    }

    #[test]
    fn objective_identity_ignores_resume_controls_and_json_object_order() {
        let original: HostHpoSearchRequest = serde_json::from_str(
            r#"{"target_node":"model:base","trial_budget":2,"metric":"rmse","direction":"minimize",
            "optimizer_descriptor":{"sampler":"random","n_trials":2,"seed":7,"storage":"first",
            "model_params":{"n_components":[1,2],"alpha":[0,1]}}}"#,
        )
        .unwrap();
        let resumed: HostHpoSearchRequest = serde_json::from_str(
            r#"{"target_node":"model:base","trial_budget":3,"metric":"rmse","direction":"minimize",
            "optimizer_descriptor":{"resume":true,"storage":"second","n_trials":3,"seed":7,
            "model_params":{"alpha":[0,1],"n_components":[1,2]},"sampler":"random"}}"#,
        )
        .unwrap();
        let expected = host_hpo_objective_fingerprint(&original).unwrap();
        // SHA-256 of the legacy recursively key-sorted JSON objective; this
        // remains the same with and without serde_json's preserve_order feature.
        assert_eq!(
            expected,
            "db558102f5eb6cebc7047a8447d430e35573df3124d2009d63e4df9e958fb37c"
        );
        assert_eq!(expected, host_hpo_objective_fingerprint(&resumed).unwrap());
        let mut changed = resumed;
        changed
            .optimizer_descriptor
            .get_mut("model_params")
            .unwrap()["n_components"] = serde_json::json!([1, 3]);
        assert_ne!(expected, host_hpo_objective_fingerprint(&changed).unwrap());
    }

    #[cfg(dag_ml_workspace_contract_fixtures)]
    #[test]
    fn torch_effective_plan_cannot_bypass_serial_admission_with_a_regression_metric() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../examples/fixtures/training/python_training_smoke.v1.json"
        ))
        .unwrap();
        let training: crate::TrainingRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let mut manifests = crate::ControllerRegistry::new();
        for manifest in training.controller_manifests {
            manifests.register(manifest).unwrap();
        }
        let mut plan = crate::build_execution_plan(
            "plan:torch.refusal",
            training.graph,
            training.campaign,
            &manifests,
        )
        .unwrap();
        let request: HostHpoSearchRequest = serde_json::from_value(serde_json::json!({
            "target_node":"model:base","trial_budget":2,"metric":"rmse","direction":"minimize",
            "optimizer_descriptor":{"sampler":"random","n_jobs":2}}))
        .unwrap();
        assert!(
            request
                .validate_parallel_execution_for_plan(2, &plan)
                .is_ok(),
            "historical generic parallel route unchanged"
        );
        plan.node_plans
            .values_mut()
            .find(|node| node.kind == crate::NodeKind::Model)
            .unwrap()
            .params
            .insert(
                "factory_path".into(),
                serde_json::json!(crate::python_torch_profile::TORCH_FACTORY),
            );
        assert!(request
            .validate_parallel_execution_for_plan(2, &plan)
            .unwrap_err()
            .to_string()
            .contains("serial"));
        assert!(
            crate::python_torch_profile::validate_torch_plan(&plan).is_err(),
            "known factory without signed metadata must refuse"
        );
    }

    #[test]
    fn fold_reduction_is_not_global_oof_and_honors_metric_direction() {
        use crate::selection::MetricObjective::{Maximize, Minimize};
        let scores = BTreeMap::from([("fold0".into(), 1.0), ("fold1".into(), 3.0)]);
        assert_eq!(
            reduce_host_hpo_fold_scores(&scores, HostHpoFoldReduction::Mean, Minimize).unwrap(),
            2.0
        );
        assert_ne!(
            2.0,
            5_f64.sqrt(),
            "mean per-fold RMSE must not become pooled OOF RMSE"
        );
        for reduction in [HostHpoFoldReduction::Best, HostHpoFoldReduction::RobustBest] {
            assert_eq!(
                reduce_host_hpo_fold_scores(&scores, reduction, Minimize).unwrap(),
                1.0
            );
            assert_eq!(
                reduce_host_hpo_fold_scores(&scores, reduction, Maximize).unwrap(),
                3.0
            );
        }
        assert!(reduce_host_hpo_fold_scores(
            &BTreeMap::new(),
            HostHpoFoldReduction::Mean,
            Minimize
        )
        .is_err());
        let invalid = BTreeMap::from([("fold0".into(), f64::INFINITY)]);
        assert!(
            reduce_host_hpo_fold_scores(&invalid, HostHpoFoldReduction::RobustBest, Minimize)
                .is_err(),
            "failed trials cannot become synthetic penalties or disappear from a fold reduction"
        );
    }
}
