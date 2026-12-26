// Auto-split from the former monolithic `runtime.rs` (pure refactor).
use super::*;
use crate::initial_refit::InitialFullRefitPackage;

#[derive(Clone, Debug, Default)]
pub struct SequentialScheduler;

#[derive(Clone, Debug)]
pub struct ParallelScheduler {
    max_workers: usize,
}

impl ParallelScheduler {
    pub fn new(max_workers: usize) -> Result<Self> {
        if max_workers == 0 {
            return Err(DagMlError::RuntimeValidation(
                "parallel scheduler max_workers must be at least 1".to_string(),
            ));
        }
        Ok(Self { max_workers })
    }

    pub fn max_workers(&self) -> usize {
        self.max_workers
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PhaseScope {
    pub(crate) phase: Phase,
    pub(crate) variant_id: Option<VariantId>,
    pub(crate) variant: Option<VariantExecutionSpec>,
    pub(crate) fold_id: Option<FoldId>,
    pub(crate) seed_root: Option<u64>,
}

impl PhaseScope {
    /// Name the fold in the failure of an operator, or stop outside cross-validation.
    fn operator_error(&self, error: DagMlError) -> DagMlError {
        match (error, &self.fold_id) {
            (DagMlError::OperatorFailure { message, summary }, Some(fold))
                if self.phase == Phase::FitCv =>
            {
                let (error, fold) = (summary.trim_end_matches('.'), fold.as_str());
                let fold = fold.trim_start_matches("fold").trim_start_matches(':');
                DagMlError::OperatorFailure {
                    message,
                    summary: format!("{error}, fold {fold}"),
                }
            }
            (error, _) => error.outside_cross_validation(),
        }
    }

    /// In a fold, a model with a prediction that is not finite failed as a whole.
    fn refuse_non_finite_predictions(&self, result: &NodeResult) -> Result<()> {
        if self.phase != Phase::FitCv || self.fold_id.is_none() {
            return Ok(());
        }
        result.non_finite_predictions().map_or(Ok(()), |summary| {
            let message = format!(
                "producer `{}` emitted non-finite prediction values",
                result.node_id
            );
            Err(self.operator_error(DagMlError::operator_failure(message, &summary)))
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ReplayPredictionCacheContract {
    pub(crate) requirement: BundlePredictionRequirement,
    pub(crate) cache: BundlePredictionCacheRecord,
}

#[derive(Default)]
pub(crate) struct MaterializedReplayArtifacts {
    /// The final models.
    pub(crate) refitted: NodeArtifacts,
    /// The models of the folds that a stack reads.
    pub(crate) folds: BTreeMap<FoldId, NodeArtifacts>,
}

/// The fitted models of the nodes, and what each one was fitted on.
#[derive(Default)]
pub(crate) struct NodeArtifacts {
    pub(crate) handles: BTreeMap<NodeId, BTreeMap<String, HandleRef>>,
    pub(crate) inputs: BTreeMap<NodeId, BTreeMap<String, ArtifactInputSpec>>,
}

/// One replay of a bundle that was checked and whose artifacts are materialized.
pub(crate) struct BundleBatch<'a> {
    pub(crate) plan: &'a ExecutionPlan,
    pub(crate) bundle: &'a ExecutionBundle,
    pub(crate) phase: Phase,
    pub(crate) prediction_cache_store: Option<&'a dyn RuntimePredictionCacheStore>,
    pub(crate) controllers: &'a RuntimeControllerRegistry,
    pub(crate) data_provider: &'a dyn RuntimeDataProvider,
    pub(crate) artifacts: &'a MaterializedReplayArtifacts,
    pub(crate) data_envelopes: &'a BTreeMap<String, ExternalDataPlanEnvelope>,
    pub(crate) direct_sample_prediction_only: bool,
}

fn validate_replay_external_test_authority(replay: &BundleReplayExecution<'_>) -> Result<()> {
    if !matches!(replay.replay_request.phase, Phase::Predict | Phase::Explain) {
        return Ok(());
    }
    for requirement in &replay.bundle.data_requirements {
        let key = requirement.key();
        let envelope = replay.data_envelopes.get(&key).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "replay is missing external data envelope for `{key}`"
            ))
        })?;
        envelope.validate_external_test_training_authority(
            requirement.relation_fingerprint.as_deref(),
            None,
            replay.plan.fold_set.as_ref(),
        )?;
    }
    Ok(())
}

/// Like one model, the models of the groups answer in the order of the request. Each of
/// them sees its own rows only, so their merge needs the order of all rows.
fn replay_request_order(
    plan: &ExecutionPlan,
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
) -> Vec<SampleId> {
    let mut nodes = plan.graph_plan.graph.nodes.iter();
    let key = crate::training::GROUP_MODELS_METADATA_KEY;
    let mut envelopes = envelopes.values();
    let relations = envelopes.find_map(|envelope| envelope.coordinator_relations.as_ref());
    let relations = relations.filter(|_| nodes.any(|node| node.metadata.contains_key(key)));
    let records = relations.into_iter().flat_map(|set| &set.records);
    records.map(|record| record.sample_id.clone()).collect()
}

/// Terminal data observations are requested only when the run explicitly
/// selected them, and only from the final fitted model: REFIT rows and
/// PREDICT/replay rows, never fold-local FIT_CV state.
fn terminal_data_outputs_for_task(ctx: &RunContext, node_id: &NodeId, phase: Phase) -> Vec<String> {
    if matches!(phase, Phase::Refit | Phase::Predict) {
        ctx.terminal_data_outputs
            .get(node_id)
            .cloned()
            .unwrap_or_default()
    } else {
        Vec::new()
    }
}

/// Terminal procedures follow the same explicit REFIT/PREDICT-only selection.
fn terminal_procedures_for_task(
    ctx: &RunContext,
    node_id: &NodeId,
    phase: Phase,
) -> Vec<crate::terminal_procedure::TerminalProcedureRequest> {
    if matches!(phase, Phase::Refit | Phase::Predict) {
        ctx.terminal_procedures
            .get(node_id)
            .cloned()
            .unwrap_or_default()
    } else {
        Vec::new()
    }
}

fn prediction_output_ports_for_node(plan: &ExecutionPlan, node_id: &NodeId) -> Result<Vec<String>> {
    let node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == *node_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "node `{node_id}` is absent from the execution graph"
            ))
        })?;
    let mut ports = node
        .ports
        .outputs
        .iter()
        .filter(|port| port.kind == PortKind::Prediction)
        .map(|port| port.name.clone())
        .collect::<Vec<_>>();
    ports.sort();
    Ok(ports)
}

/// The scored primary prediction port of an ordinary node: `oof`, or
/// `prediction` for a native prediction merge that declares no `oof`.
fn primary_prediction_port(node: &crate::graph::NodeSpec, declared: &[String]) -> &'static str {
    if node.kind == NodeKind::PredictionJoin
        && !declared.iter().any(|port| port == "oof")
        && declared.iter().any(|port| port == "prediction")
    {
        "prediction"
    } else {
        "oof"
    }
}

pub(crate) fn auxiliary_prediction_ports_for_node(
    plan: &ExecutionPlan,
    node_id: &NodeId,
) -> Result<BTreeSet<String>> {
    let node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == *node_id)
        .ok_or_else(|| DagMlError::RuntimeValidation(format!("node `{node_id}` is absent")))?;
    if node
        .operator
        .as_ref()
        .map(crate::operator_classification)
        .transpose()?
        .flatten()
        .is_some()
    {
        let declared = prediction_output_ports_for_node(plan, node_id)?;
        return classifier_auxiliary_prediction_ports(&declared);
    }
    let Some(value) = node.metadata.get("auxiliary_prediction_ports") else {
        return Ok(BTreeSet::new());
    };
    let ports: Vec<String> = serde_json::from_value(value.clone()).map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "node `{node_id}` has malformed auxiliary prediction ports: {error}"
        ))
    })?;
    let declared = prediction_output_ports_for_node(plan, node_id)?;
    let primary = primary_prediction_port(node, &declared);
    if !declared.iter().any(|port| port == primary)
        || ports
            .iter()
            .any(|port| port == primary || !declared.contains(port))
        || ports.iter().collect::<BTreeSet<_>>().len() != ports.len()
    {
        return Err(DagMlError::RuntimeValidation(format!(
            "node `{node_id}` has auxiliary prediction ports outside its declared non-primary outputs"
        )));
    }
    Ok(ports.into_iter().collect())
}

pub(crate) fn collect_result_scores(
    ctx: &mut RunContext,
    plan: &ExecutionPlan,
    result: &NodeResult,
) -> Result<()> {
    for (row, reason) in &result.rows_without_prediction {
        let known = ctx.rows_without_prediction.entry(row.clone());
        known.or_insert_with(|| format!("`{}`: {reason}", result.node_id));
    }
    let ports = auxiliary_prediction_ports_for_node(plan, &result.node_id)?;
    let signed = crate::class_vocabulary::classification_for_node(plan, &result.node_id)?.is_some();
    let class_units = ctx
        .global_oof_aggregation
        .get(&result.node_id)
        .is_some_and(|spec| spec.class_labels.is_some());
    for block in &result.predictions {
        if block
            .producer_port
            .as_ref()
            .is_some_and(|port| ports.contains(port))
        {
            continue;
        }
        let hard_decision = result.classification_probabilities.iter().any(|evidence| {
            evidence.point_is_class_label && evidence.producer_port == block.producer_port
        });
        if signed || class_units || hard_decision {
            bind_class_score_kind(
                &mut ctx.training_score_kinds,
                &block.producer_node,
                &block.producer_port,
            )?;
        }
    }
    let scored = ctx.score_collector.len();
    apply_result_scoring(
        result,
        &ports,
        ScoreMetrics::Typed(&ctx.training_score_kinds),
        &mut ctx.score_collector,
        &mut ctx.regression_target_records,
    )?;
    add_ranking_scores(
        plan,
        result,
        &mut ctx.training_score_kinds,
        &mut ctx.score_collector[scored..],
    )?;
    ctx.classification_probability_blocks
        .extend(result.classification_probabilities.iter().cloned());
    Ok(())
}

/// Classifiers score labels and route distributions to OOF consumers. The DSL
/// retains its historical reserved `oof` declaration; it is not a classifier
/// output alias, and the signed classifier result validator refuses to emit it.
pub fn classifier_auxiliary_prediction_ports(declared: &[String]) -> Result<BTreeSet<String>> {
    if !declared
        .iter()
        .map(String::as_str)
        .eq(["probabilities", "y_hat"])
        && !declared
            .iter()
            .map(String::as_str)
            .eq(["oof", "probabilities", "y_hat"])
    {
        return Err(DagMlError::RuntimeValidation(
            "signed classifier requires exactly label and probability prediction ports".into(),
        ));
    }
    Ok(BTreeSet::from(["probabilities".into()]))
}

fn normalize_prediction_result_port(
    node_id: &NodeId,
    block_kind: &str,
    producer_port: &mut Option<String>,
    prediction_ports: &[String],
) -> Result<()> {
    if let Some(port) = producer_port.as_ref() {
        if port.trim().is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{node_id}` emitted {block_kind} with blank producer_port"
            )));
        }
        if !prediction_ports.iter().any(|candidate| candidate == port) {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{node_id}` emitted {block_kind} for undeclared or non-prediction output port `{port}`; declared prediction ports are {prediction_ports:?}"
            )));
        }
        return Ok(());
    }
    match prediction_ports {
        [only] => {
            *producer_port = Some(only.clone());
            Ok(())
        }
        [] => Err(DagMlError::RuntimeValidation(format!(
            "node `{node_id}` emitted {block_kind} without producer_port but declares no prediction output port"
        ))),
        _ => Err(DagMlError::RuntimeValidation(format!(
            "node `{node_id}` emitted {block_kind} without producer_port but declares {} prediction output ports {:?}; multi-output controllers must emit producer_port explicitly",
            prediction_ports.len(),
            prediction_ports
        ))),
    }
}

pub(crate) fn normalize_result_prediction_ports(
    plan: &ExecutionPlan,
    task: &NodeTask,
    result: &mut NodeResult,
) -> Result<()> {
    for targets in &mut result.regression_targets {
        *targets = targets.canonicalized()?;
        // Legacy prediction consumers require complete targets. Partial labels
        // require the independently signed availability admission below.
        if plan.graph_plan.graph.edges.iter().any(|edge| {
            edge.source.node_id == task.node_plan.node_id
                && edge.contract.kind == PortKind::Prediction
        }) && prediction_availability(plan)?.is_none()
        {
            targets.require_complete_targets("prediction merge/late fusion")?;
        }
    }
    validate_available_target_masks(plan, result)?;
    if result.predictions.is_empty()
        && result.classification_probabilities.is_empty()
        && result.observation_predictions.is_empty()
        && result.aggregated_predictions.is_empty()
        && result.explanations.is_empty()
    {
        crate::class_vocabulary::validate_classification_result(plan, task, result)?;
        return Ok(());
    }
    let prediction_ports = prediction_output_ports_for_node(plan, &task.node_plan.node_id)?;
    for block in &mut result.predictions {
        normalize_prediction_result_port(
            &task.node_plan.node_id,
            "prediction block",
            &mut block.producer_port,
            &prediction_ports,
        )?;
    }
    for block in &mut result.classification_probabilities {
        normalize_prediction_result_port(
            &task.node_plan.node_id,
            "classification probability block",
            &mut block.producer_port,
            &prediction_ports,
        )?;
    }
    for block in &mut result.observation_predictions {
        normalize_prediction_result_port(
            &task.node_plan.node_id,
            "observation prediction block",
            &mut block.producer_port,
            &prediction_ports,
        )?;
    }
    for block in &mut result.aggregated_predictions {
        normalize_prediction_result_port(
            &task.node_plan.node_id,
            "aggregated prediction block",
            &mut block.producer_port,
            &prediction_ports,
        )?;
    }
    for block in &mut result.explanations {
        normalize_prediction_result_port(
            &task.node_plan.node_id,
            "explanation block",
            &mut block.producer_port,
            &prediction_ports,
        )?;
    }
    let signed_classifier =
        crate::class_vocabulary::classification_for_node(plan, &task.node_plan.node_id)?.is_some();
    let primary_port = if signed_classifier {
        "y_hat"
    } else {
        let node = plan
            .graph_plan
            .graph
            .nodes
            .iter()
            .find(|node| node.id == task.node_plan.node_id)
            .expect("normalized node is in its execution graph");
        primary_prediction_port(node, &prediction_ports)
    };
    crate::class_vocabulary::validate_classification_result(plan, task, result)?;
    if signed_classifier {
        // A signed y_hat is always a hard decision, even for an older controller
        // that attests it by exact argmax agreement instead of a point marker.
        for evidence in &mut result.classification_probabilities {
            evidence.point_is_class_label = true;
        }
    }
    let auxiliary = auxiliary_prediction_ports_for_node(plan, &task.node_plan.node_id)?;
    for block in &result.predictions {
        if !block
            .producer_port
            .as_ref()
            .is_some_and(|port| auxiliary.contains(port))
        {
            continue;
        }
        let primary = result
            .predictions
            .iter()
            .filter(|candidate| {
                candidate.producer_port.as_deref() == Some(primary_port)
                    && candidate.partition == block.partition
                    && candidate.fold_id == block.fold_id
            })
            .collect::<Vec<_>>();
        if primary.len() != 1 || primary[0].sample_ids != block.sample_ids {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` auxiliary prediction port `{}` must match exactly one primary `oof` block's partition, fold and ordered sample IDs",
                task.node_plan.node_id,
                block.producer_port.as_deref().unwrap_or_default(),
            )));
        }
    }
    Ok(())
}

/// Reject non-direct prediction outputs before the scheduler can aggregate
/// them.  A terminal external cohort must never fall back to coordinator
/// relations or a custom aggregation controller simply because a controller
/// returned observation-level output.
fn validate_direct_sample_prediction_result(task: &NodeTask, result: &NodeResult) -> Result<()> {
    if !result.observation_predictions.is_empty() {
        return Err(DagMlError::RuntimeValidation(format!(
            "direct terminal PREDICT node `{}` emitted observation-level predictions; relation aggregation is not permitted",
            task.node_plan.node_id
        )));
    }
    if !result.aggregated_predictions.is_empty() {
        return Err(DagMlError::RuntimeValidation(format!(
            "direct terminal PREDICT node `{}` emitted aggregated predictions; relation aggregation is not permitted",
            task.node_plan.node_id
        )));
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct PhaseScopeResources<'a> {
    pub(crate) data_provider: Option<&'a dyn RuntimeDataProvider>,
    /// Scheduler-owned fold universe for a nested execution scope.  It is
    /// never inferred from a fold-id string: callers retain the parent-bound
    /// `NestedFoldSet` and pass only its validated inner set here.
    pub(crate) fold_set_override: Option<&'a FoldSet>,
    /// Restrict execution to one dependency-closed subgraph.  Nested stacking
    /// uses this for its base branches before invoking the meta node; ordinary
    /// phases leave it empty and keep the full plan topology.
    pub(crate) node_filter: Option<&'a BTreeSet<NodeId>>,
    /// Reuse scope-identical data-edge outputs when nested OOF execution
    /// invokes a residual learner separately from its base producer.
    pub(crate) cached_data_node_ids: Option<&'a BTreeSet<NodeId>>,
    /// An inner base pass must not recursively apply the plan's ordinary
    /// `inner_cv` policy.  Nested stacking owns that one level explicitly.
    pub(crate) suppress_inner_cv: bool,
    /// Explicit inner-OOF/outer-evaluation split for the one declared nested
    /// stacking meta node.  This is scheduler-private evidence, never a graph
    /// edge or a controller-selected policy.
    pub(crate) nested_stacking: Option<NestedStackingInput<'a>>,
    pub(crate) replay_artifact_handles: Option<&'a BTreeMap<NodeId, BTreeMap<String, HandleRef>>>,
    pub(crate) replay_artifact_inputs:
        Option<&'a BTreeMap<NodeId, BTreeMap<String, ArtifactInputSpec>>>,
    pub(crate) replay_bundle_id: Option<&'a BundleId>,
    pub(crate) data_envelopes: Option<&'a BTreeMap<String, ExternalDataPlanEnvelope>>,
    pub(crate) prediction_cache_store: Option<&'a dyn RuntimePredictionCacheStore>,
    pub(crate) prediction_cache_contracts:
        Option<&'a BTreeMap<String, ReplayPredictionCacheContract>>,
    /// Terminal replay is deliberately narrower than generic PREDICT: its
    /// selected result must be emitted as a direct sample-level block.  This
    /// prevents the scheduler from reading coordinator relations or invoking
    /// a custom aggregation controller for an external V2 cohort.
    pub(crate) direct_sample_prediction_only: bool,
    pub(crate) artifact_store: Option<&'a mut InMemoryArtifactStore>,
}

impl<'a> PhaseScopeResources<'a> {
    /// The nested inputs of the final model of a stack. The data steps that run in its scope
    /// have their ordinary inputs.
    fn nested_scope_of(&self, task: &NodeTask) -> Option<&NestedStackingInput<'a>> {
        let nested = self.nested_stacking.as_ref();
        nested.filter(|nested| *nested.meta_node_id == task.node_plan.node_id)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HpoCandidateFitCvOutcome {
    Completed,
    Pruned,
}

struct HpoFoldFeedback<'a> {
    trial_id: i64,
    selection: &'a RuntimeHpoSelectionTarget,
    prunes: bool,
    session: &'a mut dyn RuntimeTunerSession,
}

fn validate_hpo_progressive_fold_topology(plan: &ExecutionPlan) -> Result<()> {
    if !nested_stacking_campaign_plans(plan)?.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO progressive pruning does not support nested-stacking FIT_CV; the scheduler cannot attest one report-grade intermediate per outer fold"
                .to_string(),
        ));
    }
    let fold_set = plan.fold_set.as_ref().ok_or_else(|| {
        DagMlError::RuntimeValidation(
            "runtime HPO progressive pruning requires an explicit validated fold set".to_string(),
        )
    })?;
    if fold_set.partition_mode != FoldPartitionMode::Partition {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO progressive pruning requires FoldPartitionMode::Partition; resampled folds cannot attest one stable validation resource step per sample"
                .to_string(),
        ));
    }
    i32::try_from(fold_set.folds.len()).map_err(|_| {
        DagMlError::RuntimeValidation(
            "runtime HPO fold count exceeds the native intermediate step range".to_string(),
        )
    })?;
    Ok(())
}

impl SequentialScheduler {
    /// Run one local tuner session and evaluate every proposal through the
    /// ordinary FIT_CV scheduler.  The session remains on this thread; only a
    /// portable [`RuntimeHpoProposal`] and OOF-derived scalar feedback cross
    /// the controller boundary. SELECT and REFIT deliberately do not occur
    /// here, so callers can make exactly one selection and one refit after the
    /// returned report-grade candidate evidence has been audited.
    pub fn execute_hpo_campaign(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &RunContext,
        hpo: &RuntimeHpoExecutionContext,
    ) -> Result<RuntimeHpoCampaignResult> {
        plan.validate()?;
        hpo.validate_for_plan(plan)?;
        validate_hpo_progressive_fold_topology(plan)?;
        // Trials are compared by the score of all folds. Only a pruner compares single folds.
        let prunes = hpo.study.optimizer.pruner != crate::hpo::HpoPruner::None;
        if let (true, Some(folds)) = (prunes, &plan.fold_set) {
            crate::metrics::refuse_undefined_r2_folds(hpo.selection.metric, folds)?;
        }
        admit_plan_fold_set(plan, data_provider)?;
        let controller = controllers.get(&hpo.controller_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "runtime HPO campaign controller `{}` is not registered",
                hpo.controller_id
            ))
        })?;
        let task = RuntimeHpoCampaignTask {
            run_id: ctx.run_id.clone(),
            operation_id: hpo.operation_id.clone(),
            controller_id: hpo.controller_id.clone(),
            target_node_id: hpo.target_node_id.clone(),
            target_controller_id: plan.node_plans[&hpo.target_node_id].controller_id.clone(),
            seed: ctx.root_seed,
        };
        let mut session = controller.create_tuner_session(&task, hpo)?;
        let history_at_start = session.trial_history_len()?;
        if history_at_start > hpo.trial_budget_total {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO restored native history ({history_at_start}) exceeds total trial budget ({})",
                hpo.trial_budget_total
            )));
        }
        for node in plan
            .node_plans
            .values()
            .filter(|node| node.supported_phases.contains(&Phase::FitCv))
        {
            if controllers.get(&node.controller_id).is_none() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "native HPO FIT_CV controller `{}` for node `{}` is not registered",
                    node.controller_id, node.node_id
                )));
            }
        }
        let remaining_trials = hpo.trial_budget_total - history_at_start;
        let mut candidates = Vec::new();
        let mut proposed_variant_ids = BTreeSet::new();
        // Fresh proposals are checkpointed by this call.  The native study can
        // nevertheless retain an incumbent from a restored terminal trial, so
        // keep its persisted trial->variant binding separate from the new
        // checkpoint evidence and extend it as we ask new trials.
        let mut trial_variants = BTreeMap::new();
        let mut incumbent_variants = hpo.resume_variants.clone();
        let mut terminal_trials = BTreeMap::new();
        let mut completed_proposals = Vec::new();
        let mut completed_reports = Vec::new();
        let mut first_candidate_error: Option<String> = None;

        for _ in 0..remaining_trials {
            let Some(proposal) = session.ask()? else {
                break;
            };
            if trial_variants
                .insert(proposal.trial_id, proposal.variant.variant_id.clone())
                .is_some()
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "runtime HPO session proposed duplicate trial `{}`",
                    proposal.trial_id
                )));
            }
            if incumbent_variants
                .insert(proposal.trial_id, proposal.variant.variant_id.clone())
                .is_some()
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "runtime HPO session reused restored trial `{}`",
                    proposal.trial_id
                )));
            }
            if !proposed_variant_ids.insert(proposal.variant.variant_id.clone()) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "runtime HPO session proposed duplicate variant `{}`",
                    proposal.variant.variant_id
                )));
            }
            let allowed = hpo.parameter_paths.values().collect::<BTreeSet<_>>();
            for (dimension, choice) in &proposal.variant.choices {
                if hpo.base_variant.choices.get(dimension) == Some(choice) {
                    continue;
                }
                if choice.param_overrides.iter().any(|patch| {
                    patch.node_id != hpo.target_node_id
                        || patch.params.keys().any(|key| !allowed.contains(key))
                }) || choice.active_subsequence.is_some()
                {
                    return Err(DagMlError::RuntimeValidation(
                        "native HPO proposal changes undeclared parameters or topology".into(),
                    ));
                }
            }
            let mut candidate_plan = plan.clone();
            candidate_plan.variants = vec![proposal.variant.clone()];
            candidate_plan.validate()?;
            let mut candidate_ctx =
                RunContext::new(ctx.run_id.clone(), proposal.variant.seed.or(ctx.root_seed));
            candidate_ctx.resource_limits = ctx.resource_limits.clone();
            candidate_ctx.training_score_kinds = ctx.training_score_kinds.clone();
            candidate_ctx.variant_id = Some(proposal.variant.variant_id.clone());

            let evaluation = {
                let mut feedback = HpoFoldFeedback {
                    trial_id: proposal.trial_id,
                    selection: &hpo.selection,
                    prunes,
                    session: session.as_mut(),
                };
                self.execute_hpo_candidate_fit_cv(
                    &candidate_plan,
                    controllers,
                    data_provider,
                    &mut candidate_ctx,
                    &mut feedback,
                )
            };
            let evaluation = match evaluation {
                Ok(evaluation) => evaluation,
                Err(error) => {
                    // Runtime refusals can represent an invalid numerical
                    // candidate. OOF, graph, plan and contract errors are fatal.
                    if !matches!(
                        error,
                        DagMlError::RuntimeValidation(_) | DagMlError::OperatorFailure { .. }
                    ) {
                        return Err(error);
                    }
                    first_candidate_error.get_or_insert_with(|| error.to_string());
                    session.tell(
                        proposal.trial_id,
                        RuntimeHpoTerminal::Failed {
                            failure: RuntimeHpoFailure {
                                code: "DAGML_CV_ERROR".to_string(),
                                message: error.to_string(),
                                retryable: false,
                            },
                        },
                    )?;
                    terminal_trials.insert(proposal.trial_id, HpoTrialTerminalState::Failed);
                    continue;
                }
            };
            if evaluation == HpoCandidateFitCvOutcome::Pruned {
                terminal_trials.insert(proposal.trial_id, HpoTrialTerminalState::Pruned);
                continue;
            }
            if let Err(error) = candidate_ctx.collect_cross_fold_validation_scores_for_target(
                plan_oof_partition_mode(&candidate_plan),
                hpo.selection.metric,
                Some(&hpo.selection.producer_node),
            ) {
                session.tell(
                    proposal.trial_id,
                    RuntimeHpoTerminal::Failed {
                        failure: RuntimeHpoFailure {
                            code: "DAGML_SCORE_ERROR".to_string(),
                            message: error.to_string(),
                            retryable: false,
                        },
                    },
                )?;
                terminal_trials.insert(proposal.trial_id, HpoTrialTerminalState::Failed);
                return Err(error);
            }
            let report = candidate_ctx
                .score_collector
                .iter()
                .find(|report| {
                    report.producer_node == hpo.selection.producer_node
                        && report.producer_port.as_deref()
                            == Some(hpo.selection.producer_port.as_str())
                        && report.partition == PredictionPartition::Validation
                        && report.level == plan.campaign.aggregation_policy.selection_metric_level
                        && report.grouping_key == plan.campaign.aggregation_policy.grouping_key
                        && report
                            .fold_id
                            .as_ref()
                            .is_some_and(|fold| fold.as_str() == "avg")
                })
                .cloned();
            let Some(mut report) = report else {
                session.tell(
                    proposal.trial_id,
                    RuntimeHpoTerminal::Failed {
                        failure: RuntimeHpoFailure {
                            code: "DAGML_SCORE_MISSING".to_string(),
                            message: format!(
                                "runtime HPO trial `{}` emitted no target OOF average",
                                proposal.trial_id
                            ),
                            retryable: false,
                        },
                    },
                )?;
                terminal_trials.insert(proposal.trial_id, HpoTrialTerminalState::Failed);
                continue;
            };
            report.variant_id = Some(proposal.variant.variant_id.clone());
            let score = report
                .metrics
                .get(hpo.selection.metric.name())
                .copied()
                .filter(|score| score.is_finite());
            let Some(score) = score else {
                session.tell(
                    proposal.trial_id,
                    RuntimeHpoTerminal::Failed {
                        failure: RuntimeHpoFailure {
                            code: "DAGML_SCORE_NONFINITE".to_string(),
                            message: format!(
                                "runtime HPO trial `{}` emitted no finite `{}` score",
                                proposal.trial_id,
                                hpo.selection.metric.name()
                            ),
                            retryable: false,
                        },
                    },
                )?;
                terminal_trials.insert(proposal.trial_id, HpoTrialTerminalState::Failed);
                continue;
            };
            session.tell(proposal.trial_id, RuntimeHpoTerminal::Completed { score })?;
            terminal_trials.insert(proposal.trial_id, HpoTrialTerminalState::Completed);
            completed_proposals.push(proposal.clone());
            // New trials, including trials asked after resume, share this retention site.
            // Keep calculation reports untouched for weights and preserve inherited reports.
            retain_metric_families(
                &candidate_ctx.training_score_kinds,
                std::slice::from_mut(&mut report),
            );
            completed_reports.push(RuntimeHpoCompletedReport {
                trial_id: proposal.trial_id,
                variant_id: proposal.variant.variant_id.clone(),
                report: report.clone(),
            });

            let mut validation_reports = candidate_ctx
                .score_collector
                .iter()
                .filter(|item| item.partition == PredictionPartition::Validation)
                .cloned()
                .collect::<Vec<_>>();
            for item in &mut validation_reports {
                item.variant_id = Some(proposal.variant.variant_id.clone());
            }
            candidates.push(RuntimeHpoCandidateEvaluation {
                validation_predictions: capture_variant_validation_predictions(
                    &proposal.variant.variant_id,
                    None,
                    &candidate_ctx,
                ),
                lineage: candidate_ctx.lineage.records().cloned().collect(),
                proposal,
                score,
                validation_reports,
            });
        }

        let history_at_checkpoint = session.trial_history_len()?;
        if history_at_checkpoint > hpo.trial_budget_total {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO native history ended at {history_at_checkpoint}, expected total trial budget {}",
                hpo.trial_budget_total
            )));
        }

        let checkpoint = RuntimeHpoCheckpointResult {
            artifact: session.checkpoint()?,
            provenance: hpo.provenance.clone(),
            operation_id: hpo.operation_id.clone(),
            controller_id: hpo.controller_id.clone(),
            target_node_id: hpo.target_node_id.clone(),
            completed_proposals,
            completed_reports,
            trial_history_len: history_at_checkpoint,
        };
        validate_hpo_checkpoint_result(
            &checkpoint,
            hpo,
            plan,
            &trial_variants,
            &terminal_trials,
            history_at_start,
        )?;
        let incumbent = session.incumbent(&incumbent_variants)?.ok_or_else(|| {
            let detail = first_candidate_error.as_ref()
                .map(|error| format!("; first candidate failure: {error}"))
                .unwrap_or_default();
            DagMlError::RuntimeValidation(format!(
                "native HPO campaign has no completed native incumbent after terminalization{detail}"
            ))
        })?;
        if incumbent.metric != hpo.selection.metric.name()
            || incumbent.direction != hpo.selection.direction
            || incumbent_variants.get(&incumbent.trial_id) != Some(&incumbent.variant_id)
            || !incumbent.score.is_finite()
        {
            return Err(DagMlError::RuntimeValidation(
                "native HPO incumbent is not bound to this scheduler campaign's metric, direction, trial, and variant"
                    .to_string(),
            ));
        }
        let terminal_trials = session.terminal_trial_snapshots(&incumbent_variants)?;
        if terminal_trials.len() != history_at_checkpoint as usize
            || terminal_trials
                .windows(2)
                .any(|pair| pair[0].trial.id >= pair[1].trial.id)
        {
            return Err(DagMlError::RuntimeValidation(
                "native HPO terminal ledger is not a complete strictly ordered history".to_string(),
            ));
        }
        Ok(RuntimeHpoCampaignResult {
            operation_id: hpo.operation_id.clone(),
            controller_id: hpo.controller_id.clone(),
            target_node_id: hpo.target_node_id.clone(),
            candidates,
            checkpoint,
            incumbent,
            terminal_trials,
        })
    }

    fn execute_hpo_candidate_fit_cv(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        feedback: &mut HpoFoldFeedback<'_>,
    ) -> Result<HpoCandidateFitCvOutcome> {
        let candidate_plan = plan;
        ctx.configure_global_oof_aggregation(candidate_plan, data_provider)?;
        let fold_ids = candidate_plan
            .fold_set
            .as_ref()
            .expect("progressive HPO topology was validated")
            .folds
            .iter()
            .map(|fold| Some(fold.fold_id.clone()))
            .collect::<Vec<_>>();
        let variant = candidate_plan
            .variants
            .first()
            .expect("candidate plan has exactly one variant");
        for (step, fold_id) in fold_ids.into_iter().enumerate() {
            let score_start = ctx.score_collector.len();
            self.execute_phase_scope(
                candidate_plan,
                controllers,
                ctx,
                PhaseScope {
                    phase: Phase::FitCv,
                    variant_id: Some(variant.variant_id.clone()),
                    variant: Some(VariantExecutionSpec::from_plan(variant)),
                    fold_id: fold_id.clone(),
                    seed_root: variant.seed.or(ctx.root_seed),
                },
                PhaseScopeResources {
                    data_provider: Some(data_provider),
                    ..Default::default()
                },
            )?;
            let fold_reports = ctx.score_collector[score_start..]
                .iter()
                .filter(|report| {
                    report.producer_node == feedback.selection.producer_node
                        && report.producer_port.as_deref()
                            == Some(feedback.selection.producer_port.as_str())
                        && report.partition == PredictionPartition::Validation
                        && report.level == plan.campaign.aggregation_policy.selection_metric_level
                        && report.grouping_key == plan.campaign.aggregation_policy.grouping_key
                        && report.fold_id == fold_id
                })
                .collect::<Vec<_>>();
            let [fold_report] = fold_reports.as_slice() else {
                return Err(DagMlError::RuntimeValidation(format!(
                    "runtime HPO trial `{}` must emit exactly one target validation report per fold; fold {fold_id:?} emitted {}",
                    feedback.trial_id,
                    fold_reports.len()
                )));
            };
            if let Err(error) =
                fold_report.refuse_undefined_fold_r2(feedback.selection.metric.name())
            {
                if feedback.prunes {
                    return Err(error);
                }
                continue;
            }
            let score = fold_report
                .metrics
                .get(feedback.selection.metric.name())
                .copied()
                .filter(|score| score.is_finite())
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "runtime HPO trial `{}` fold {fold_id:?} emitted no finite `{}` intermediate score",
                        feedback.trial_id,
                        feedback.selection.metric.name()
                    ))
                })?;
            let step = i32::try_from(step).map_err(|_| {
                DagMlError::RuntimeValidation(
                    "runtime HPO fold intermediate count exceeds i32".to_string(),
                )
            })?;
            if feedback
                .session
                .report_intermediate(RuntimeHpoIntermediate {
                    trial_id: feedback.trial_id,
                    step,
                    score,
                })?
                == RuntimeHpoIntermediateOutcome::Pruned
            {
                return Ok(HpoCandidateFitCvOutcome::Pruned);
            }
        }
        Ok(HpoCandidateFitCvOutcome::Completed)
    }

    /// Evaluate one native candidate fold in an isolated worker namespace.
    /// The caller owns the inter-fold pause and optimizer decision; no later
    /// fold is run by this call.
    pub(super) fn execute_host_hpo_worker_fold(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        request: &HostHpoSearchRequest,
        fold_index: usize,
    ) -> Result<(ScoreSet, f64)> {
        plan.validate()?;
        let target_node = request.target_for_plan(plan)?;
        if !nested_stacking_campaign_plans(plan)?.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "host HPO progressive pruning cannot attest nested-stacking outer folds".into(),
            ));
        }
        let fold = plan
            .fold_set
            .as_ref()
            .and_then(|folds| folds.folds.get(fold_index))
            .ok_or_else(|| {
                DagMlError::RuntimeValidation("host HPO worker fold index is out of range".into())
            })?;
        let variant = &plan.variants[0];
        let mut context = RunContext::new(
            RunId::new(format!("run:host_hpo:worker:{}", variant.variant_id))?,
            variant.seed.or(plan.campaign.root_seed),
        );
        context.variant_id = Some(variant.variant_id.clone());
        context.training_score_kinds = TrainingScoreKinds::searching(request.metric);
        context.configure_global_oof_aggregation(plan, data_provider)?;
        self.execute_phase_scope(
            plan,
            controllers,
            &mut context,
            PhaseScope {
                phase: Phase::FitCv,
                variant_id: Some(variant.variant_id.clone()),
                variant: Some(VariantExecutionSpec::from_plan(variant)),
                fold_id: Some(fold.fold_id.clone()),
                seed_root: variant.seed.or(plan.campaign.root_seed),
            },
            PhaseScopeResources {
                data_provider: Some(data_provider),
                ..Default::default()
            },
        )?;
        let scores = context
            .build_score_set(plan.id.clone(), None)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "host HPO worker fold lost native score evidence".into(),
                )
            })?;
        scores.validate()?;
        let reports = scores
            .reports
            .iter()
            .filter(|report| {
                report.producer_node == *target_node
                    && report.partition == PredictionPartition::Validation
                    && report.level == plan.campaign.aggregation_policy.selection_metric_level
                    && report.grouping_key == plan.campaign.aggregation_policy.grouping_key
                    && report.fold_id.as_ref() == Some(&fold.fold_id)
            })
            .collect::<Vec<_>>();
        let [report] = reports.as_slice() else {
            return Err(DagMlError::RuntimeValidation(format!(
                "host HPO worker requires one target validation score in fold {}",
                fold.fold_id
            )));
        };
        report.refuse_undefined_fold_r2(request.metric.name())?;
        let score = report
            .metrics
            .get(request.metric.name())
            .copied()
            .filter(|score| score.is_finite())
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "host HPO worker requires a finite native fold score".into(),
                )
            })?;
        Ok((scores, score))
    }

    /// Execute a host-optimizer candidate one fold at a time so the host can
    /// decide whether to prune from native, report-grade intermediate scores.
    /// A pruned candidate never receives a fabricated OOF score.
    pub(super) fn execute_host_hpo_candidate_fit_cv(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        request: &HostHpoSearchRequest,
        on_fold: &mut dyn FnMut(u32, f64) -> Result<bool>,
    ) -> Result<bool> {
        let target_node = request.target_for_plan(plan)?;
        if !nested_stacking_campaign_plans(plan)?.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "host HPO progressive pruning cannot attest nested-stacking outer folds".into(),
            ));
        }
        let folds = &plan
            .fold_set
            .as_ref()
            .ok_or_else(|| {
                DagMlError::RuntimeValidation("host HPO pruning requires evaluation folds".into())
            })?
            .folds;
        ctx.configure_global_oof_aggregation(plan, data_provider)?;
        let variant = &plan.variants[0];
        for (step, fold) in folds.iter().enumerate() {
            let score_start = ctx.score_collector.len();
            self.execute_phase_scope(
                plan,
                controllers,
                ctx,
                PhaseScope {
                    phase: Phase::FitCv,
                    variant_id: Some(variant.variant_id.clone()),
                    variant: Some(VariantExecutionSpec::from_plan(variant)),
                    fold_id: Some(fold.fold_id.clone()),
                    seed_root: variant.seed.or(ctx.root_seed),
                },
                PhaseScopeResources {
                    data_provider: Some(data_provider),
                    ..Default::default()
                },
            )?;
            let reports = ctx.score_collector[score_start..]
                .iter()
                .filter(|report| {
                    report.producer_node == *target_node
                        && (plan.campaign.aggregation_policy.grouping_key.is_none()
                            || (report.level
                                == plan.campaign.aggregation_policy.selection_metric_level
                                && report.grouping_key
                                    == plan.campaign.aggregation_policy.grouping_key))
                        && report.partition == PredictionPartition::Validation
                        && report.fold_id.as_ref() == Some(&fold.fold_id)
                })
                .collect::<Vec<_>>();
            let [report] = reports.as_slice() else {
                return Err(DagMlError::RuntimeValidation(format!(
                    "host HPO pruning requires one target validation score in fold {}",
                    fold.fold_id
                )));
            };
            report.refuse_undefined_fold_r2(request.metric.name())?;
            let score = report
                .metrics
                .get(request.metric.name())
                .copied()
                .filter(|score| score.is_finite())
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "host HPO pruning requires a finite native fold score".into(),
                    )
                })?;
            let step = u32::try_from(step).map_err(|_| {
                DagMlError::RuntimeValidation("host HPO pruning fold count exceeds u32".into())
            })?;
            if on_fold(step, score)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn execute_phase(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        let variant_id = ctx.variant_id.clone();
        let seed_root = ctx.root_seed;
        self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            PhaseScope {
                phase,
                variant_id,
                variant: None,
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources::default(),
        )
    }

    pub fn execute_phase_with_data_provider(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        let variant_id = ctx.variant_id.clone();
        let seed_root = ctx.root_seed;
        self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            PhaseScope {
                phase,
                variant_id,
                variant: None,
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources {
                data_provider: Some(data_provider),
                ..Default::default()
            },
        )
    }

    /// Replay PREDICT from a no-CV full-refit package without fabricating an
    /// ExecutionBundle or a selected CV variant.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_initial_full_refit_predict(
        &self,
        package: &InitialFullRefitPackage,
        envelope: &ExternalDataPlanEnvelope,
        reference_envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        artifact_store: &dyn RuntimeArtifactStore,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        package.validate()?;
        let plan = &package.effective_plan;
        let package_context_id = BundleId::new(package.package_id.clone())?;
        let mut handles = BTreeMap::<NodeId, BTreeMap<String, HandleRef>>::new();
        let mut inputs = BTreeMap::<NodeId, BTreeMap<String, ArtifactInputSpec>>::new();
        for artifact in &package.artifacts {
            let record = &artifact.record;
            let handle = artifact_store.materialize(&ArtifactMaterializationRequest {
                run_id: ctx.run_id.clone(),
                bundle_id: package_context_id.clone(),
                node_id: record.node_id.clone(),
                phase: Phase::Predict,
                variant_id: Some(package.variant_id.clone()),
                controller_id: record.controller_id.clone(),
                artifact: record.artifact.clone(),
                params_fingerprint: record.params_fingerprint.clone(),
                training_loss_fingerprint: record.training_loss_fingerprint.clone(),
            })?;
            if !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact)
                || handle.owner_controller != record.controller_id
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "initial full-refit artifact `{}` materialized with invalid handle",
                    record.artifact.id
                )));
            }
            let key = refit_artifact_input_key(&record.artifact.id);
            if handles
                .entry(record.node_id.clone())
                .or_default()
                .insert(key.clone(), handle)
                .is_some()
                || inputs
                    .entry(record.node_id.clone())
                    .or_default()
                    .insert(key, ArtifactInputSpec::from_refit_record(record)?)
                    .is_some()
            {
                return Err(DagMlError::RuntimeValidation(
                    "duplicate initial full-refit replay artifact".into(),
                ));
            }
        }
        let data_envelopes = plan
            .node_plans
            .values()
            .flat_map(|node| node.data_bindings.iter())
            .map(|binding| {
                let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
                // A procedure role port keeps its own reference envelope.
                let envelope = reference_envelopes.get(&key).unwrap_or(envelope).clone();
                (key, envelope)
            })
            .collect::<BTreeMap<_, _>>();
        let variant = VariantExecutionSpec::from_plan(&plan.variants[0]);
        let seed_root = variant.seed.or(ctx.root_seed);
        self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            PhaseScope {
                phase: Phase::Predict,
                variant_id: Some(package.variant_id.clone()),
                variant: Some(variant),
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources {
                data_provider: Some(data_provider),
                replay_artifact_handles: Some(&handles),
                replay_artifact_inputs: Some(&inputs),
                replay_bundle_id: Some(&package_context_id),
                data_envelopes: Some(&data_envelopes),
                direct_sample_prediction_only: true,
                ..Default::default()
            },
        )
    }

    pub fn execute_campaign_phase(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        if plan.variants.len() > 1
            && ctx.variant_id.is_none()
            && (plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
                || plan.campaign.aggregation_policy.grouping_key.is_some())
        {
            return Err(DagMlError::RuntimeValidation("run context mixes several variants; prediction dependencies and grouped scoring require a variant-specific RunContext".into()));
        }
        if matches!(phase, Phase::FitCv | Phase::Refit)
            && !nested_stacking_campaign_plans(plan)?.is_empty()
        {
            return Err(DagMlError::RuntimeValidation(
                "nested stacking FIT_CV requires execute_campaign_phase_with_data_provider so the scheduler can materialize parent-bound inner folds"
                    .to_string(),
            ));
        }
        let mut results = Vec::new();
        let fold_ids = if phase == Phase::FitCv {
            plan.fold_set
                .as_ref()
                .map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| Some(fold.fold_id.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![None])
        } else {
            vec![None]
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            for fold_id in &fold_ids {
                let seed_root = variant.seed.or(ctx.root_seed);
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase,
                        variant_id: Some(variant.variant_id.clone()),
                        variant: Some(VariantExecutionSpec::from_plan(variant)),
                        fold_id: fold_id.clone(),
                        seed_root,
                    },
                    PhaseScopeResources::default(),
                )?);
            }
        }
        Ok(results)
    }

    /// Evaluate each external validation fold using its attested inner-study
    /// winner. The root variant identity is retained; differing fit parameters
    /// are explicit scope evidence rather than invented root variants.
    pub fn execute_fold_hpo_fit_cv(
        &self,
        plan: &ExecutionPlan,
        state: &crate::fold_hpo::NativeFoldHpoState,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        state.validate()?;
        plan.validate()?;
        let variant = plan
            .variants
            .iter()
            .find(|v| v.variant_id == state.selected_variant_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "local HPO outer evaluation lacks selected variant".into(),
                )
            })?;
        ctx.configure_global_oof_aggregation(plan, data_provider)?;
        let mut results = Vec::new();
        for scope in &state.outer_scopes {
            let params = scope.effective_params(&state.base_plan, &state.target_node_id)?;
            let mut execution = VariantExecutionSpec::from_plan(variant);
            let choice = execution.choices.get_mut("native_hpo").ok_or_else(|| {
                DagMlError::RuntimeValidation("local HPO selected variant lacks proposal".into())
            })?;
            let [proposal_override] = choice.param_overrides.as_mut_slice() else {
                return Err(DagMlError::RuntimeValidation(
                    "local HPO requires exactly one target override".into(),
                ));
            };
            if proposal_override.node_id != state.target_node_id {
                return Err(DagMlError::RuntimeValidation(
                    "local HPO override targets another node".into(),
                ));
            }
            proposal_override.params = scope.winner_params.clone();
            execution.fingerprint = stable_json_fingerprint(&(
                &variant.fingerprint,
                &scope.scope_id,
                &scope.params_fingerprint,
            ))?;
            results.extend(self.fit_fold_with_params(
                plan,
                (variant, execution),
                scope.outer_fold_id.clone(),
                (&state.target_node_id, params),
                controllers,
                data_provider,
                ctx,
            )?);
        }
        Ok(results)
    }

    /// FIT_CV of one variant whose folds have the parameters of their own search.
    pub(crate) fn execute_searched_fit_cv(
        &self,
        plan: &ExecutionPlan,
        variant: &crate::generation::VariantPlan,
        searches: &[FoldSearch],
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        admit_plan_fold_set(plan, data_provider)?;
        ctx.configure_global_oof_aggregation(plan, data_provider)?;
        let mut results = Vec::new();
        for search in searches {
            let node = plan.node_plans.get(&search.node_id).ok_or_else(|| {
                DagMlError::RuntimeValidation("the searched model is absent from the plan".into())
            })?;
            results.extend(self.fit_fold_with_params(
                plan,
                (variant, VariantExecutionSpec::from_plan(variant)),
                search.fold_id.clone(),
                (&search.node_id, search.apply(&node.params)),
                controllers,
                data_provider,
                ctx,
            )?);
        }
        Ok(results)
    }

    /// FIT_CV of one fold of the one variant of `plan`, whose folds do not depend on
    /// each other. `search` has parameters of this fold only.
    pub(crate) fn execute_fit_cv_fold(
        &self,
        plan: &ExecutionPlan,
        fold_id: &FoldId,
        search: Option<&FoldSearch>,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        let variant = only_variant(plan)?;
        if let Some(search) = search {
            let searches = std::slice::from_ref(search);
            return self.execute_searched_fit_cv(
                plan,
                variant,
                searches,
                controllers,
                data_provider,
                ctx,
            );
        }
        plan.validate()?;
        admit_plan_fold_set(plan, data_provider)?;
        ctx.configure_global_oof_aggregation(plan, data_provider)?;
        self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            PhaseScope {
                phase: Phase::FitCv,
                variant_id: Some(variant.variant_id.clone()),
                variant: Some(VariantExecutionSpec::from_plan(variant)),
                fold_id: Some(fold_id.clone()),
                seed_root: variant.seed.or(ctx.root_seed),
            },
            PhaseScopeResources {
                data_provider: Some(data_provider),
                ..Default::default()
            },
        )
    }

    /// FIT_CV of one outer fold, whose `target` has parameters of this fold only.
    #[allow(clippy::too_many_arguments)]
    fn fit_fold_with_params(
        &self,
        plan: &ExecutionPlan,
        (variant, execution): (&crate::generation::VariantPlan, VariantExecutionSpec),
        fold_id: Option<FoldId>,
        (target, params): (&NodeId, BTreeMap<String, serde_json::Value>),
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        let mut scoped_plan = plan.clone();
        let node = scoped_plan
            .node_plans
            .get_mut(target)
            .ok_or_else(|| DagMlError::RuntimeValidation("local HPO target absent".into()))?;
        node.params_fingerprint = stable_json_fingerprint(&params)?;
        node.params = params;
        self.execute_phase_scope(
            &scoped_plan,
            controllers,
            ctx,
            PhaseScope {
                phase: Phase::FitCv,
                variant_id: Some(variant.variant_id.clone()),
                variant: Some(execution),
                fold_id,
                seed_root: variant.seed.or(ctx.root_seed),
            },
            PhaseScopeResources {
                data_provider: Some(data_provider),
                suppress_inner_cv: true,
                ..Default::default()
            },
        )
    }

    pub fn execute_campaign_phase_with_data_provider(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        if phase == Phase::FitCv {
            admit_plan_fold_set(plan, data_provider)?;
        }
        if plan.variants.len() > 1
            && ctx.variant_id.is_none()
            && (plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
                || plan.campaign.aggregation_policy.grouping_key.is_some())
        {
            return Err(DagMlError::RuntimeValidation("run context mixes several variants; prediction dependencies and grouped scoring require a variant-specific RunContext".into()));
        }
        if phase == Phase::Refit {
            ctx.training_score_kinds
                .bind_classification_report(&plan.graph_plan.graph)?;
        }
        if phase == Phase::FitCv {
            ctx.configure_global_oof_aggregation(plan, data_provider)?;
            let campaigns = nested_stacking_campaign_plans(plan)?;
            if !campaigns.is_empty() {
                let mut results = Vec::new();
                for nested in &campaigns {
                    results.extend(self.execute_nested_stacking_fit_cv(
                        plan,
                        controllers,
                        data_provider,
                        ctx,
                        nested,
                    )?);
                }
                return Ok(results);
            }
        }
        let mut results = Vec::new();
        if phase == Phase::Refit {
            results.extend(
                self.execute_stacking_refit_oof(plan, controllers, data_provider, ctx)
                    .map_err(DagMlError::outside_cross_validation)?,
            );
        }
        let fold_ids = if phase == Phase::FitCv {
            plan.fold_set
                .as_ref()
                .map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| Some(fold.fold_id.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![None])
        } else {
            vec![None]
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            for fold_id in &fold_ids {
                let seed_root = variant.seed.or(ctx.root_seed);
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase,
                        variant_id: Some(variant.variant_id.clone()),
                        variant: Some(VariantExecutionSpec::from_plan(variant)),
                        fold_id: fold_id.clone(),
                        seed_root,
                    },
                    PhaseScopeResources {
                        data_provider: Some(data_provider),
                        ..Default::default()
                    },
                )?);
            }
        }
        Ok(results)
    }

    pub fn execute_campaign_phase_with_data_provider_and_artifact_store(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        artifact_store: &mut InMemoryArtifactStore,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        if phase == Phase::FitCv {
            admit_plan_fold_set(plan, data_provider)?;
        }
        if plan.variants.len() > 1
            && ctx.variant_id.is_none()
            && (plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
                || plan.campaign.aggregation_policy.grouping_key.is_some())
        {
            return Err(DagMlError::RuntimeValidation("run context mixes several variants; prediction dependencies and grouped scoring require a variant-specific RunContext".into()));
        }
        if phase == Phase::Refit {
            ctx.training_score_kinds
                .bind_classification_report(&plan.graph_plan.graph)?;
        }
        if phase == Phase::FitCv {
            ctx.configure_global_oof_aggregation(plan, data_provider)?;
            let campaigns = nested_stacking_campaign_plans(plan)?;
            if !campaigns.is_empty() {
                // FIT_CV produces no refit artifacts. Keep the data-provider
                // route canonical rather than silently using an artifact store
                // that cannot participate in the inner-OOF proof.
                if phase == Phase::FitCv {
                    ctx.configure_global_oof_aggregation(plan, data_provider)?;
                }
                let mut results = Vec::new();
                for nested in &campaigns {
                    results.extend(self.execute_nested_stacking_fit_cv(
                        plan,
                        controllers,
                        data_provider,
                        ctx,
                        nested,
                    )?);
                }
                return Ok(results);
            }
        }
        let mut results = Vec::new();
        if phase == Phase::Refit {
            results.extend(
                self.execute_stacking_refit_oof(plan, controllers, data_provider, ctx)
                    .map_err(DagMlError::outside_cross_validation)?,
            );
        }
        let fold_ids = if phase == Phase::FitCv {
            plan.fold_set
                .as_ref()
                .map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| Some(fold.fold_id.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![None])
        } else {
            vec![None]
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            for fold_id in &fold_ids {
                let seed_root = variant.seed.or(ctx.root_seed);
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase,
                        variant_id: Some(variant.variant_id.clone()),
                        variant: Some(VariantExecutionSpec::from_plan(variant)),
                        fold_id: fold_id.clone(),
                        seed_root,
                    },
                    PhaseScopeResources {
                        data_provider: Some(data_provider),
                        artifact_store: Some(&mut *artifact_store),
                        ..Default::default()
                    },
                )?);
            }
        }
        Ok(results)
    }

    /// Prepare explicit full-training OOF for the meta REFIT, never for CV selection.
    ///
    /// Logical model calls remain FIT_CV because each call fits a strict subset
    /// and predicts its held-out complement. The owning public phase is REFIT,
    /// and its fingerprinted policy/namespaced fold IDs distinguish preparation
    /// from outer evaluation. No raw train predictions are reused or imputed.
    fn execute_stacking_refit_oof(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        let mut results = Vec::new();
        for nested in nested_stacking_campaign_plans(plan)? {
            results.extend(self.execute_stacking_refit_oof_for_node(
                plan,
                controllers,
                data_provider,
                ctx,
                &nested,
            )?);
        }
        Ok(results)
    }

    fn execute_stacking_refit_oof_for_node(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        nested: &NestedStackingCampaignPlan,
    ) -> Result<Vec<NodeResult>> {
        let mut results = Vec::new();
        for level in plan.node_parallel_levels_for_phase(Phase::FitCv)? {
            for node_id in level {
                if nested.base_node_ids.contains(&node_id)
                    && is_nested_stacking_meta_node(plan, &node_id)?
                {
                    let dependent = nested_stacking_campaign_plan_for_node(plan, node_id)?
                        .expect("validated dependent meta node");
                    results.extend(self.execute_stacking_refit_oof_for_node(
                        plan,
                        controllers,
                        data_provider,
                        ctx,
                        &dependent,
                    )?);
                }
            }
        }
        let Some(folds) = &nested.refit_fold_set else {
            return Ok(results);
        };
        let outer_fold_ids = nested
            .outer_scopes
            .iter()
            .map(|scope| scope.outer_fold_id.clone())
            .collect::<BTreeSet<_>>();
        if let Some(existing) = &ctx.validation_scoring_fold_ids {
            if existing != &outer_fold_ids {
                return Err(DagMlError::RuntimeValidation(
                    "stacking REFIT OOF cannot reuse a different outer evaluation scope"
                        .to_string(),
                ));
            }
        } else {
            ctx.validation_scoring_fold_ids = Some(outer_fold_ids);
        }
        let auto_threshold = if nested.kind == NestedMetaKind::Residual {
            plan.graph_plan
                .graph
                .nodes
                .iter()
                .find(|node| node.id == nested.meta_node_id)
                .and_then(|node| {
                    (node
                        .metadata
                        .get("residual_gate")
                        .and_then(serde_json::Value::as_str)
                        == Some("auto"))
                    .then(|| {
                        node.metadata
                            .get("residual_rli_threshold")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0)
                    })
                })
        } else {
            None
        };
        results.extend(self.execute_dependent_meta_campaigns(
            plan,
            controllers,
            data_provider,
            ctx,
            nested,
            folds,
        )?);
        let base_node_ids = own_base_node_ids(plan, nested)?;
        let meta_data_to_run = nested
            .meta_data_node_ids
            .difference(&nested.base_node_ids)
            .cloned()
            .collect::<BTreeSet<_>>();
        let meta_data_cached = nested
            .meta_data_node_ids
            .intersection(&nested.base_node_ids)
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut active_nested = nested.clone();
        active_nested.base_node_ids = base_node_ids.clone();
        let feature_join = prediction_feature_join_plan(plan, &active_nested)?;
        let feature_inner_spec = if feature_join.is_some() {
            Some(&nested.inner_cv)
        } else {
            None
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|id| id != &variant.variant_id)
            {
                continue;
            }
            for fold in &folds.folds {
                if let Some(join) = feature_join.as_ref() {
                    results.extend(
                        self.execute_prediction_feature_base_scope(
                            plan,
                            controllers,
                            data_provider,
                            ctx,
                            join,
                            feature_inner_spec
                                .as_ref()
                                .expect("feature join needs inner CV"),
                            folds,
                            fold,
                            Some(variant.variant_id.clone()),
                            Some(VariantExecutionSpec::from_plan(variant)),
                            variant.seed.or(ctx.root_seed),
                        )?,
                    );
                } else if !self.nested_base_predictions_ready(plan, ctx, nested, &fold.fold_id)?
                    && !base_node_ids.is_empty()
                {
                    results.extend(self.execute_phase_scope(
                        plan,
                        controllers,
                        ctx,
                        PhaseScope {
                            phase: Phase::FitCv,
                            variant_id: Some(variant.variant_id.clone()),
                            variant: Some(VariantExecutionSpec::from_plan(variant)),
                            fold_id: Some(fold.fold_id.clone()),
                            seed_root: variant.seed.or(ctx.root_seed),
                        },
                        PhaseScopeResources {
                            data_provider: Some(data_provider),
                            fold_set_override: Some(folds),
                            node_filter: Some(&base_node_ids),
                            suppress_inner_cv: true,
                            ..Default::default()
                        },
                    )?);
                }
            }
            if let Some(threshold) = auto_threshold {
                let inner_spec = &nested.inner_cv;
                let meta_plan = plan
                    .node_plans
                    .get(&nested.meta_node_id)
                    .expect("validated residual learner");
                let mut learner_only = BTreeSet::from([nested.meta_node_id.clone()]);
                learner_only.extend(meta_data_to_run.iter().cloned());
                let variant_id = Some(variant.variant_id.clone());
                let variant_spec = Some(VariantExecutionSpec::from_plan(variant));
                let seed_root = variant.seed.or(ctx.root_seed);
                for fold in &folds.folds {
                    let subinner = folds.nested_fold_set(inner_spec, fold)?;
                    results.extend(self.execute_dependent_meta_campaigns(
                        plan,
                        controllers,
                        data_provider,
                        ctx,
                        nested,
                        &subinner.inner_fold_set,
                    )?);
                    for base_fold in &subinner.inner_fold_set.folds {
                        if let Some(join) = feature_join.as_ref() {
                            results.extend(
                                self.execute_prediction_feature_base_scope(
                                    plan,
                                    controllers,
                                    data_provider,
                                    ctx,
                                    join,
                                    feature_inner_spec
                                        .as_ref()
                                        .expect("feature join needs inner CV"),
                                    &subinner.inner_fold_set,
                                    base_fold,
                                    variant_id.clone(),
                                    variant_spec.clone(),
                                    seed_root,
                                )?,
                            );
                        } else if !self.nested_base_predictions_ready(
                            plan,
                            ctx,
                            nested,
                            &base_fold.fold_id,
                        )? && !base_node_ids.is_empty()
                        {
                            results.extend(self.execute_phase_scope(
                                plan,
                                controllers,
                                ctx,
                                PhaseScope {
                                    phase: Phase::FitCv,
                                    variant_id: variant_id.clone(),
                                    variant: variant_spec.clone(),
                                    fold_id: Some(base_fold.fold_id.clone()),
                                    seed_root,
                                },
                                PhaseScopeResources {
                                    data_provider: Some(data_provider),
                                    fold_set_override: Some(&subinner.inner_fold_set),
                                    node_filter: Some(&base_node_ids),
                                    suppress_inner_cv: true,
                                    ..Default::default()
                                },
                            )?);
                        }
                    }
                    results.extend(self.execute_phase_scope(
                        plan,
                        controllers,
                        ctx,
                        PhaseScope {
                            phase: Phase::FitCv,
                            variant_id: variant_id.clone(),
                            variant: variant_spec.clone(),
                            fold_id: Some(fold.fold_id.clone()),
                            seed_root,
                        },
                        PhaseScopeResources {
                            data_provider: Some(data_provider),
                            fold_set_override: Some(folds),
                            node_filter: Some(&learner_only),
                            cached_data_node_ids: Some(&meta_data_cached),
                            suppress_inner_cv: true,
                            nested_stacking: Some(NestedStackingInput {
                                meta_node_id: &nested.meta_node_id,
                                inner: &subinner,
                                parent_fold_set: folds,
                                kind: NestedMetaKind::Residual,
                            }),
                            ..Default::default()
                        },
                    )?);
                }
                let refit_scope = PhaseScope {
                    phase: Phase::Refit,
                    variant_id: variant_id.clone(),
                    variant: variant_spec,
                    fold_id: None,
                    seed_root,
                };
                let targets = nested_residual_targets(plan, meta_plan, ctx, &refit_scope, None)?
                    .expect("residual REFIT targets");
                let learner_oof = residual_learner_oof(ctx, &nested.meta_node_id, folds)?;
                let calibrated = crate::residual::calibrate_residual_gate(
                    &targets,
                    &learner_oof,
                    crate::residual::ResidualGate::Automatic {
                        rli_threshold: threshold,
                    },
                )?;
                ctx.residual_gates.insert((variant_id, None), calibrated);
            }
        }
        Ok(results)
    }

    /// Prepare prediction features one level below the base model's current
    /// fold. Source models produce strict inner OOF for its fit rows and a
    /// separate parent-validation block for its prediction rows. The join
    /// receives both classes under disjoint keys and the base consumes its
    /// cached Data output in the same parent scope.
    #[allow(clippy::too_many_arguments)]
    fn execute_prediction_feature_base_scope(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        join: &PredictionFeatureJoinPlan,
        inner_spec: &crate::fold::NestedCvSpec,
        parent_set: &FoldSet,
        parent_fold: &crate::fold::FoldAssignment,
        variant_id: Option<VariantId>,
        variant: Option<VariantExecutionSpec>,
        seed_root: Option<u64>,
    ) -> Result<Vec<NodeResult>> {
        let nested = parent_set.nested_fold_set(inner_spec, parent_fold)?;
        let mut results = Vec::new();
        for fold in &nested.inner_fold_set.folds {
            if prediction_feature_sources_ready(plan, join, ctx, &fold.fold_id)? {
                continue;
            }
            results.extend(self.execute_phase_scope(
                plan,
                controllers,
                ctx,
                PhaseScope {
                    phase: Phase::FitCv,
                    variant_id: variant_id.clone(),
                    variant: variant.clone(),
                    fold_id: Some(fold.fold_id.clone()),
                    seed_root,
                },
                PhaseScopeResources {
                    data_provider: Some(data_provider),
                    fold_set_override: Some(&nested.inner_fold_set),
                    node_filter: Some(&join.source_node_ids),
                    suppress_inner_cv: true,
                    ..Default::default()
                },
            )?);
        }
        let scope = PhaseScope {
            phase: Phase::FitCv,
            variant_id,
            variant,
            fold_id: Some(parent_fold.fold_id.clone()),
            seed_root,
        };
        if !prediction_feature_sources_ready(plan, join, ctx, &parent_fold.fold_id)? {
            results.extend(self.execute_phase_scope(
                plan,
                controllers,
                ctx,
                scope.clone(),
                PhaseScopeResources {
                    data_provider: Some(data_provider),
                    fold_set_override: Some(parent_set),
                    node_filter: Some(&join.source_node_ids),
                    suppress_inner_cv: true,
                    ..Default::default()
                },
            )?);
        }
        let join_only = BTreeSet::from([join.join_node_id.clone()]);
        results.extend(self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            scope.clone(),
            PhaseScopeResources {
                data_provider: Some(data_provider),
                fold_set_override: Some(parent_set),
                node_filter: Some(&join_only),
                suppress_inner_cv: true,
                nested_stacking: Some(NestedStackingInput {
                    meta_node_id: &join.join_node_id,
                    inner: &nested,
                    parent_fold_set: parent_set,
                    kind: NestedMetaKind::Stacking,
                }),
                ..Default::default()
            },
        )?);
        results.extend(self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            scope,
            PhaseScopeResources {
                data_provider: Some(data_provider),
                fold_set_override: Some(parent_set),
                node_filter: Some(&join.downstream_node_ids),
                cached_data_node_ids: Some(&join_only),
                suppress_inner_cv: true,
                ..Default::default()
            },
        )?);
        Ok(results)
    }

    /// Execute one explicitly declared nested-stacking FIT_CV campaign.
    ///
    /// For every outer fold, base nodes first produce their OOF predictions on
    /// the parent-bound inner folds (the only rows used to fit the meta-model),
    /// then independently produce outer-validation predictions (the only rows
    /// scored by the meta-model).  The meta invocation receives both evidence
    /// classes under separate keys; it cannot accidentally train on the outer
    /// validation rows through the generic OOF collector.
    fn execute_nested_stacking_fit_cv(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        nested: &NestedStackingCampaignPlan,
    ) -> Result<Vec<NodeResult>> {
        self.execute_nested_stacking_fit_cv_scoped(
            plan,
            controllers,
            data_provider,
            ctx,
            nested,
            true,
        )
    }

    fn execute_dependent_meta_campaigns(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        nested: &NestedStackingCampaignPlan,
        fold_set: &FoldSet,
    ) -> Result<Vec<NodeResult>> {
        let scoped_plan = super::stacking::plan_on_folds(plan, fold_set)?;
        let mut results = Vec::new();
        for level in plan.node_parallel_levels_for_phase(Phase::FitCv)? {
            for node_id in level {
                if !nested.base_node_ids.contains(&node_id)
                    || !is_nested_stacking_meta_node(plan, &node_id)?
                {
                    continue;
                }
                let present = fold_set
                    .folds
                    .iter()
                    .filter(|fold| {
                        !ctx.prediction_store
                            .find(
                                Some(&node_id),
                                Some(&PredictionPartition::Validation),
                                Some(&fold.fold_id),
                            )
                            .is_empty()
                    })
                    .count();
                if present == fold_set.folds.len() {
                    continue;
                }
                if present != 0 {
                    return Err(DagMlError::OofValidation(format!(
                        "dependent meta node `{node_id}` has partial OOF evidence in fold set `{}`",
                        fold_set.id
                    )));
                }
                let campaign = nested_stacking_campaign_plan_for_node(&scoped_plan, node_id)?
                    .expect("validated dependent meta node");
                results.extend(self.execute_nested_stacking_fit_cv_scoped(
                    &scoped_plan,
                    controllers,
                    data_provider,
                    ctx,
                    &campaign,
                    false,
                )?);
            }
        }
        Ok(results)
    }

    fn nested_base_predictions_ready(
        &self,
        plan: &ExecutionPlan,
        ctx: &RunContext,
        nested: &NestedStackingCampaignPlan,
        fold_id: &FoldId,
    ) -> Result<bool> {
        let mut sources = 0usize;
        for edge in
            plan.graph_plan.graph.edges.iter().filter(|edge| {
                edge.target.node_id == nested.meta_node_id && edge.contract.requires_oof
            })
        {
            sources += 1;
            let raw = ctx.prediction_store.find(
                Some(&edge.source.node_id),
                Some(&PredictionPartition::Validation),
                Some(fold_id),
            );
            let blocks = filter_prediction_blocks_for_edge_source_port(plan, edge, raw)?;
            if blocks.len() > 1 {
                return Err(DagMlError::OofValidation(format!(
                    "nested base `{}.{}` has duplicate evidence for fold `{fold_id}`",
                    edge.source.node_id, edge.source.port_name
                )));
            }
            if blocks.is_empty() {
                return Ok(false);
            }
        }
        Ok(sources > 0)
    }

    fn execute_nested_stacking_fit_cv_scoped(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        nested: &NestedStackingCampaignPlan,
        report_grade: bool,
    ) -> Result<Vec<NodeResult>> {
        let parent_fold_ids = nested
            .outer_scopes
            .iter()
            .map(|outer| outer.outer_fold_id.clone())
            .collect::<BTreeSet<_>>();
        // A dependent stage contributes training evidence, never a new
        // report-grade validation universe.
        if report_grade {
            if let Some(existing) = &ctx.validation_scoring_fold_ids {
                if existing != &parent_fold_ids {
                    return Err(DagMlError::RuntimeValidation(
                        "nested stacking cannot reuse a run context with a different report-grade outer fold set"
                            .to_string(),
                    ));
                }
            } else {
                ctx.validation_scoring_fold_ids = Some(parent_fold_ids);
            }
        }
        let residual_auto_threshold = if nested.kind == NestedMetaKind::Residual {
            plan.graph_plan
                .graph
                .nodes
                .iter()
                .find(|node| node.id == nested.meta_node_id)
                .and_then(|node| {
                    (node
                        .metadata
                        .get("residual_gate")
                        .and_then(serde_json::Value::as_str)
                        == Some("auto"))
                    .then(|| {
                        node.metadata
                            .get("residual_rli_threshold")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0)
                    })
                })
        } else {
            None
        };
        let coverage_contract = if report_grade && nested.kind == NestedMetaKind::Stacking {
            let meta_node = plan
                .graph_plan
                .graph
                .nodes
                .iter()
                .find(|node| node.id == nested.meta_node_id)
                .expect("validated nested stacking meta node");
            crate::oof::StackingOofCoverageContract::from_metadata(&meta_node.metadata)?
        } else {
            None
        };
        let mut results = Vec::new();
        if let Some(folds) = &plan.fold_set {
            results.extend(self.execute_dependent_meta_campaigns(
                plan,
                controllers,
                data_provider,
                ctx,
                nested,
                folds,
            )?);
        }
        let base_node_ids = own_base_node_ids(plan, nested)?;
        let meta_data_to_run = nested
            .meta_data_node_ids
            .difference(&nested.base_node_ids)
            .cloned()
            .collect::<BTreeSet<_>>();
        let meta_data_cached = nested
            .meta_data_node_ids
            .intersection(&nested.base_node_ids)
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut active_nested = nested.clone();
        active_nested.base_node_ids = base_node_ids.clone();
        let feature_join = prediction_feature_join_plan(plan, &active_nested)?;
        let inner_spec = if residual_auto_threshold.is_some() || feature_join.is_some() {
            Some(&nested.inner_cv)
        } else {
            None
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            let seed_root = variant.seed.or(ctx.root_seed);
            let variant_id = Some(variant.variant_id.clone());
            let variant_spec = Some(VariantExecutionSpec::from_plan(variant));
            for outer in &nested.outer_scopes {
                results.extend(self.execute_dependent_meta_campaigns(
                    plan,
                    controllers,
                    data_provider,
                    ctx,
                    nested,
                    &outer.inner.inner_fold_set,
                )?);
                for inner_fold in &outer.inner.inner_fold_set.folds {
                    if let Some(join) = feature_join.as_ref() {
                        results.extend(self.execute_prediction_feature_base_scope(
                            plan,
                            controllers,
                            data_provider,
                            ctx,
                            join,
                            inner_spec.as_ref().expect("feature join needs inner CV"),
                            &outer.inner.inner_fold_set,
                            inner_fold,
                            variant_id.clone(),
                            variant_spec.clone(),
                            seed_root,
                        )?);
                    } else if !self.nested_base_predictions_ready(
                        plan,
                        ctx,
                        nested,
                        &inner_fold.fold_id,
                    )? && !base_node_ids.is_empty()
                    {
                        results.extend(self.execute_phase_scope(
                            plan,
                            controllers,
                            ctx,
                            PhaseScope {
                                phase: Phase::FitCv,
                                variant_id: variant_id.clone(),
                                variant: variant_spec.clone(),
                                fold_id: Some(inner_fold.fold_id.clone()),
                                seed_root,
                            },
                            PhaseScopeResources {
                                data_provider: Some(data_provider),
                                fold_set_override: Some(&outer.inner.inner_fold_set),
                                node_filter: Some(&base_node_ids),
                                suppress_inner_cv: true,
                                ..Default::default()
                            },
                        )?);
                    }
                }

                if let (Some(threshold), Some(inner_spec)) =
                    (residual_auto_threshold, inner_spec.as_ref())
                {
                    let mut learner_only = BTreeSet::from([nested.meta_node_id.clone()]);
                    learner_only.extend(meta_data_to_run.iter().cloned());
                    for inner_fold in &outer.inner.inner_fold_set.folds {
                        // Cross-fit the learner on residuals derived entirely
                        // inside this inner fold's training universe.  The
                        // third CV level prevents its held-out target from
                        // influencing any base prediction used for fitting.
                        let subinner = outer
                            .inner
                            .inner_fold_set
                            .nested_fold_set(inner_spec, inner_fold)?;
                        results.extend(self.execute_dependent_meta_campaigns(
                            plan,
                            controllers,
                            data_provider,
                            ctx,
                            nested,
                            &subinner.inner_fold_set,
                        )?);
                        for base_fold in &subinner.inner_fold_set.folds {
                            if let Some(join) = feature_join.as_ref() {
                                results.extend(self.execute_prediction_feature_base_scope(
                                    plan,
                                    controllers,
                                    data_provider,
                                    ctx,
                                    join,
                                    inner_spec,
                                    &subinner.inner_fold_set,
                                    base_fold,
                                    variant_id.clone(),
                                    variant_spec.clone(),
                                    seed_root,
                                )?);
                            } else if !self.nested_base_predictions_ready(
                                plan,
                                ctx,
                                nested,
                                &base_fold.fold_id,
                            )? && !base_node_ids.is_empty()
                            {
                                results.extend(self.execute_phase_scope(
                                    plan,
                                    controllers,
                                    ctx,
                                    PhaseScope {
                                        phase: Phase::FitCv,
                                        variant_id: variant_id.clone(),
                                        variant: variant_spec.clone(),
                                        fold_id: Some(base_fold.fold_id.clone()),
                                        seed_root,
                                    },
                                    PhaseScopeResources {
                                        data_provider: Some(data_provider),
                                        fold_set_override: Some(&subinner.inner_fold_set),
                                        node_filter: Some(&base_node_ids),
                                        suppress_inner_cv: true,
                                        ..Default::default()
                                    },
                                )?);
                            }
                        }
                        results.extend(self.execute_phase_scope(
                            plan,
                            controllers,
                            ctx,
                            PhaseScope {
                                phase: Phase::FitCv,
                                variant_id: variant_id.clone(),
                                variant: variant_spec.clone(),
                                fold_id: Some(inner_fold.fold_id.clone()),
                                seed_root,
                            },
                            PhaseScopeResources {
                                data_provider: Some(data_provider),
                                fold_set_override: Some(&outer.inner.inner_fold_set),
                                node_filter: Some(&learner_only),
                                cached_data_node_ids: Some(&meta_data_cached),
                                suppress_inner_cv: true,
                                nested_stacking: Some(NestedStackingInput {
                                    meta_node_id: &nested.meta_node_id,
                                    inner: &subinner,
                                    parent_fold_set: &outer.inner.inner_fold_set,
                                    kind: NestedMetaKind::Residual,
                                }),
                                ..Default::default()
                            },
                        )?);
                    }
                    let outer_scope = PhaseScope {
                        phase: Phase::FitCv,
                        variant_id: variant_id.clone(),
                        variant: variant_spec.clone(),
                        fold_id: Some(outer.outer_fold_id.clone()),
                        seed_root,
                    };
                    let nested_input = NestedStackingInput {
                        meta_node_id: &nested.meta_node_id,
                        inner: &outer.inner,
                        parent_fold_set: plan.fold_set.as_ref().expect("validated outer folds"),
                        kind: NestedMetaKind::Residual,
                    };
                    let target_set = nested_residual_targets(
                        plan,
                        plan.node_plans
                            .get(&nested.meta_node_id)
                            .expect("validated learner"),
                        ctx,
                        &outer_scope,
                        Some(&nested_input),
                    )?
                    .expect("residual target campaign");
                    let learner_oof = residual_learner_oof(
                        ctx,
                        &nested.meta_node_id,
                        &outer.inner.inner_fold_set,
                    )?;
                    let calibrated = crate::residual::calibrate_residual_gate(
                        &target_set,
                        &learner_oof,
                        crate::residual::ResidualGate::Automatic {
                            rli_threshold: threshold,
                        },
                    )?;
                    ctx.residual_gates.insert(
                        (variant_id.clone(), Some(outer.outer_fold_id.clone())),
                        calibrated,
                    );
                }

                // Materialize outer-validation base features in a distinct
                // scope.  They stay out of the unsuffixed meta inputs.
                if let Some(join) = feature_join.as_ref() {
                    let parent_set = plan.fold_set.as_ref().expect("validated outer folds");
                    let parent_fold = parent_set
                        .folds
                        .iter()
                        .find(|fold| fold.fold_id == outer.outer_fold_id)
                        .expect("validated outer fold");
                    results.extend(self.execute_prediction_feature_base_scope(
                        plan,
                        controllers,
                        data_provider,
                        ctx,
                        join,
                        inner_spec.as_ref().expect("feature join needs inner CV"),
                        parent_set,
                        parent_fold,
                        variant_id.clone(),
                        variant_spec.clone(),
                        seed_root,
                    )?);
                } else if !self.nested_base_predictions_ready(
                    plan,
                    ctx,
                    nested,
                    &outer.outer_fold_id,
                )? && !base_node_ids.is_empty()
                {
                    results.extend(self.execute_phase_scope(
                        plan,
                        controllers,
                        ctx,
                        PhaseScope {
                            phase: Phase::FitCv,
                            variant_id: variant_id.clone(),
                            variant: variant_spec.clone(),
                            fold_id: Some(outer.outer_fold_id.clone()),
                            seed_root,
                        },
                        PhaseScopeResources {
                            data_provider: Some(data_provider),
                            node_filter: Some(&base_node_ids),
                            suppress_inner_cv: true,
                            ..Default::default()
                        },
                    )?);
                }

                let mut meta_only = BTreeSet::from([nested.meta_node_id.clone()]);
                let meta_plan = &plan.node_plans[&nested.meta_node_id];
                if meta_plan.kind == NodeKind::MixedJoin {
                    meta_only.extend(meta_plan.output_nodes.iter().cloned());
                }
                meta_only.extend(meta_data_to_run.iter().cloned());
                if nested.kind == NestedMetaKind::Residual {
                    let fusion = plan
                        .graph_plan
                        .graph
                        .nodes
                        .iter()
                        .filter(|node| {
                            node.metadata
                                .get("residual_fusion_for")
                                .and_then(serde_json::Value::as_str)
                                == Some(nested.meta_node_id.as_str())
                        })
                        .collect::<Vec<_>>();
                    if fusion.len() != 1 {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "residual learner `{}` requires one native fusion node, found {}",
                            nested.meta_node_id,
                            fusion.len()
                        )));
                    }
                    meta_only.insert(fusion[0].id.clone());
                }
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase: Phase::FitCv,
                        variant_id: variant_id.clone(),
                        variant: variant_spec.clone(),
                        fold_id: Some(outer.outer_fold_id.clone()),
                        seed_root,
                    },
                    PhaseScopeResources {
                        data_provider: Some(data_provider),
                        node_filter: Some(&meta_only),
                        cached_data_node_ids: Some(&meta_data_cached),
                        suppress_inner_cv: true,
                        nested_stacking: Some(NestedStackingInput {
                            meta_node_id: &nested.meta_node_id,
                            inner: &outer.inner,
                            parent_fold_set: plan.fold_set.as_ref().expect("validated outer folds"),
                            kind: nested.kind,
                        }),
                        ..Default::default()
                    },
                )?);
            }
            if plan.node_plans[&nested.meta_node_id].kind == NodeKind::MixedJoin {
                let folds = nested
                    .outer_scopes
                    .iter()
                    .flat_map(|outer| &outer.inner.inner_fold_set.folds)
                    .map(|fold| fold.fold_id.clone())
                    .collect();
                let selected = rank_mixed_columns(
                    plan,
                    &nested.meta_node_id,
                    &ctx.score_collector,
                    &folds,
                    &variant.variant_id,
                )?;
                ctx.mixed_columns
                    .entry(variant.variant_id.clone())
                    .or_default()
                    .insert(nested.meta_node_id.clone(), selected);
            }
            if let Some(contract) = &coverage_contract {
                let fold_set = plan.fold_set.as_ref().expect("validated outer folds");
                let blocks = nested
                    .outer_scopes
                    .iter()
                    .flat_map(|outer| {
                        ctx.prediction_store.find(
                            Some(&nested.meta_node_id),
                            Some(&PredictionPartition::Validation),
                            Some(&outer.outer_fold_id),
                        )
                    })
                    .filter(|block| {
                        block
                            .producer_port
                            .as_deref()
                            .is_none_or(|port| port == "oof")
                    })
                    .collect::<Vec<_>>();
                crate::oof::validate_stacking_oof_coverage_ratio(
                    &nested.meta_node_id,
                    &blocks,
                    fold_set,
                    contract,
                )?;
            }
        }
        Ok(results)
    }

    pub fn execute_bundle_replay(
        &self,
        replay: BundleReplayExecution<'_>,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        self.execute_bundle_replay_with_prediction_mode(replay, ctx, false)
    }

    /// Execute a PREDICT replay whose controller output is required to be a
    /// direct sample-level block.  This is an internal terminal boundary, not
    /// a change to the generic replay contract.
    pub(crate) fn execute_direct_sample_bundle_replay(
        &self,
        replay: BundleReplayExecution<'_>,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        if replay.replay_request.phase != Phase::Predict {
            return Err(DagMlError::RuntimeValidation(
                "direct sample bundle replay is valid only for PREDICT".to_string(),
            ));
        }
        self.execute_bundle_replay_with_prediction_mode(replay, ctx, true)
    }

    fn execute_bundle_replay_with_prediction_mode(
        &self,
        replay: BundleReplayExecution<'_>,
        ctx: &mut RunContext,
        direct_sample_prediction_only: bool,
    ) -> Result<Vec<NodeResult>> {
        replay.bundle.validate_against_plan(replay.plan)?;
        if replay.replay_request.phase == Phase::Refit {
            replay.bundle.validate_refit_oof_requirements(replay.plan)?;
        }
        replay
            .replay_request
            .validate_for_bundle_with_prediction_cache_store(
                replay.bundle,
                replay.prediction_cache_store.is_some(),
            )?;
        replay
            .bundle
            .validate_replay_envelopes(replay.data_envelopes)?;
        validate_replay_external_test_authority(&replay)?;
        let artifacts = materialize_replay_artifact_handles(
            replay.plan,
            replay.bundle,
            replay.replay_request.phase,
            replay.artifact_store,
            &ctx.run_id,
        )?;
        self.execute_bundle_batch(
            BundleBatch {
                plan: replay.plan,
                bundle: replay.bundle,
                phase: replay.replay_request.phase,
                prediction_cache_store: replay.prediction_cache_store,
                controllers: replay.controllers,
                data_provider: replay.data_provider,
                artifacts: &artifacts,
                data_envelopes: replay.data_envelopes,
                direct_sample_prediction_only,
            },
            ctx,
        )
    }

    /// The caller has checked the bundle against the plan, and the envelopes against the bundle.
    pub(crate) fn execute_bundle_batch(
        &self,
        replay: BundleBatch<'_>,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        ctx.stacking_weight_scores = replay
            .bundle
            .scores
            .as_ref()
            .map_or_else(Vec::new, |scores| scores.reports.clone());
        if let Some(value) = replay.bundle.metadata.get("mixed_columns") {
            ctx.mixed_columns = serde_json::from_value(value.clone())?;
        }
        if let Some(value) = replay.bundle.metadata.get("residual_gates") {
            ctx.import_residual_gate_records(value)?;
        }
        ctx.request_order = replay_request_order(replay.plan, replay.data_envelopes);
        let prediction_cache_contracts = if replay.phase == Phase::Refit {
            Some(replay_prediction_cache_contracts(replay.bundle)?)
        } else {
            None
        };
        if replay.phase == Phase::Refit {
            preload_replay_prediction_cache_store(
                replay.bundle,
                replay.prediction_cache_store,
                ctx,
            )?;
        }
        let selected_variant = replay
            .bundle
            .selected_variant_id
            .as_ref()
            .map(|selected| {
                replay
                    .plan
                    .variants
                    .iter()
                    .find(|variant| &variant.variant_id == selected)
                    .map(VariantExecutionSpec::from_plan)
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(format!(
                            "bundle `{}` selected unknown variant `{selected}`",
                            replay.bundle.bundle_id
                        ))
                    })
            })
            .transpose()?;
        let seed_root = selected_variant
            .as_ref()
            .and_then(|variant| variant.seed)
            .or(ctx.root_seed);

        if replay.phase == Phase::Predict {
            let folds = &replay.artifacts.folds;
            predict_folds(
                replay.plan,
                replay.bundle,
                folds,
                ctx,
                |ctx, nodes, artifacts| {
                    self.execute_phase_scope(
                        replay.plan,
                        replay.controllers,
                        ctx,
                        PhaseScope {
                            phase: Phase::Predict,
                            variant_id: replay.bundle.selected_variant_id.clone(),
                            variant: selected_variant.clone(),
                            fold_id: None,
                            seed_root,
                        },
                        PhaseScopeResources {
                            data_provider: Some(replay.data_provider),
                            node_filter: Some(nodes),
                            replay_artifact_handles: Some(&artifacts.handles),
                            replay_artifact_inputs: Some(&artifacts.inputs),
                            replay_bundle_id: Some(&replay.bundle.bundle_id),
                            data_envelopes: Some(replay.data_envelopes),
                            ..Default::default()
                        },
                    )
                },
            )?;
        }

        self.execute_phase_scope(
            replay.plan,
            replay.controllers,
            ctx,
            PhaseScope {
                phase: replay.phase,
                variant_id: replay.bundle.selected_variant_id.clone(),
                variant: selected_variant,
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources {
                data_provider: Some(replay.data_provider),
                replay_artifact_handles: Some(&replay.artifacts.refitted.handles),
                replay_artifact_inputs: Some(&replay.artifacts.refitted.inputs),
                replay_bundle_id: Some(&replay.bundle.bundle_id),
                data_envelopes: Some(replay.data_envelopes),
                prediction_cache_store: replay.prediction_cache_store,
                prediction_cache_contracts: prediction_cache_contracts.as_ref(),
                direct_sample_prediction_only: replay.direct_sample_prediction_only,
                ..Default::default()
            },
        )
    }

    fn execute_phase_scope(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        ctx: &mut RunContext,
        scope: PhaseScope,
        mut resources: PhaseScopeResources<'_>,
    ) -> Result<Vec<NodeResult>> {
        ctx.retain_controller_resources(controllers, scope.variant_id.as_ref())?;
        ctx.record_variant_scope(scope.variant_id.as_ref());
        if plan.campaign.aggregation_policy.grouping_key.is_some()
            && matches!(scope.phase, Phase::FitCv | Phase::Refit)
        {
            let provider = resources.data_provider.ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "independent-unit FIT requires relation-attested provider".into(),
                )
            })?;
            ctx.configure_global_oof_aggregation(plan, provider)?;
        }

        let _phase_span = crate::observability::phase_span(
            ctx.run_id.as_str(),
            plan.id.as_str(),
            scope.phase.as_str(),
            scope.variant_id.as_ref().map(VariantId::as_str),
            scope.fold_id.as_ref().map(FoldId::as_str),
        )
        .entered();
        let mut results = Vec::new();
        let mut output_handles = BTreeMap::<NodeId, BTreeMap<String, HandleRef>>::new();
        let mut output_data_views =
            BTreeMap::<NodeId, BTreeMap<String, DataProviderViewSpec>>::new();
        let mut input_lineage = BTreeMap::<NodeId, LineageId>::new();
        if let Some(node_ids) = resources.cached_data_node_ids {
            for node_id in node_ids {
                let key = data_output_scope_key(node_id, &scope, &resources, plan);
                // A graph transform without a provider view is reconstructed
                // by the host model and has no materialized data-edge payload.
                let Some(cached) = ctx.data_output_cache.get(&key) else {
                    continue;
                };
                output_handles.insert(node_id.clone(), cached.handles.clone());
                output_data_views.insert(node_id.clone(), cached.views.clone());
                input_lineage.insert(node_id.clone(), cached.lineage_id.clone());
            }
        }

        for level in plan.node_parallel_levels_for_phase(scope.phase)? {
            for node_id in &level {
                if resources
                    .node_filter
                    .is_some_and(|allowed| !allowed.contains(node_id))
                {
                    continue;
                }
                let node_plan = plan
                    .node_plans
                    .get(node_id)
                    .expect("execution plan was validated");
                // Sibling nested learners may share a fitted prefix. Reuse only
                // outputs from this exact FoldSet, fold, phase and variant.
                if resources.suppress_inner_cv
                    && scope.phase == Phase::FitCv
                    && matches!(node_plan.kind, NodeKind::Transform | NodeKind::YTransform)
                {
                    let key = data_output_scope_key(node_id, &scope, &resources, plan);
                    if let Some(cached) = ctx.data_output_cache.get(&key) {
                        output_handles.insert(node_id.clone(), cached.handles.clone());
                        output_data_views.insert(node_id.clone(), cached.views.clone());
                        input_lineage.insert(node_id.clone(), cached.lineage_id.clone());
                        continue;
                    }
                }
                // Cross-branch merge reassembly (concat or late-fusion) is a
                // scheduler/runtime handler, not a controller call: it reads the
                // upstream branch OOF blocks from the prediction store and emits
                // one merged per-sample OOF block. Intercept it before the
                // controller path (and before the `requires_oof` edge collection,
                // which is a stacking contract the branch inputs do not satisfy).
                if let Some(reduction) = merge_reduction_mode(plan, node_plan) {
                    if let Some(mut result) =
                        reassemble_branch_merge(plan, node_plan, ctx, &scope, reduction, &results)?
                    {
                        let task_node_plan = effective_node_plan_for_scope(node_plan, &scope)?;
                        let task = NodeTask {
                            inner_fold_set: None,
                            residual_targets: None,
                            run_id: ctx.run_id.clone(),
                            node_plan: task_node_plan.clone(),
                            phase: scope.phase,
                            resources: ctx.resource_limits.clone(),
                            variant_id: scope.variant_id.clone(),
                            variant: scope.variant.clone(),
                            fold_id: scope.fold_id.clone(),
                            branch_path: Vec::new(),
                            input_handles: BTreeMap::new(),
                            data_views: BTreeMap::new(),
                            data_view_receipts: BTreeMap::new(),
                            prediction_inputs: BTreeMap::new(),
                            prediction_feature_matrix: None,
                            stacking_features: Default::default(),
                            prediction_feature_off_fold_matrix: None,
                            artifact_inputs: BTreeMap::new(),
                            required_loss_attestations: NodeTask::required_loss_attestations_for(
                                &task_node_plan,
                                scope.phase,
                            )?,
                            fit_influence: FitInfluenceTask::default(),
                            terminal_data_outputs: Vec::new(),
                            terminal_procedures: Vec::new(),
                            warm_start_fold: None,
                            keep_fold_model: false,
                            seed: None,
                        };
                        normalize_result_prediction_ports(plan, &task, &mut result)?;
                        result.validate_for_task(&task)?;
                        crate::target_domain::validate_domain_result(&result, &task, plan)?;
                        admit_target_missing(plan, &task, &result, &resources)?;
                        for prediction in &result.predictions {
                            ctx.prediction_store.append(prediction.clone())?;
                        }
                        collect_result_scores(ctx, plan, &result)?;
                        ctx.lineage.record(result.lineage.clone())?;
                        output_handles.insert(node_id.clone(), result.outputs.clone());
                        input_lineage.insert(node_id.clone(), result.lineage.record_id.clone());
                        results.push(result);
                    }
                    continue;
                }
                let controller = controllers.get(&node_plan.controller_id).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "runtime controller `{}` is not registered",
                        node_plan.controller_id
                    ))
                })?;
                let collected_inputs = collect_input_handles(
                    plan,
                    node_plan,
                    &output_handles,
                    &output_data_views,
                    &resources,
                    ctx,
                    &scope,
                )?;
                if collected_inputs.skip_node {
                    continue;
                }
                let mut input_handles = collected_inputs.handles;
                let mut prediction_inputs = collected_inputs.prediction_inputs;
                if let Some(nested) = resources.nested_stacking.as_ref() {
                    replace_nested_stacking_fit_cv_inputs(
                        plan,
                        node_plan,
                        ctx,
                        &scope,
                        nested,
                        &mut input_handles,
                        &mut prediction_inputs,
                    )?;
                }
                let candidate_score_folds = resources
                    .nested_stacking
                    .as_ref()
                    .map(|nested| &nested.inner.inner_fold_set)
                    .or(plan.fold_set.as_ref())
                    .map(|fold_set| {
                        fold_set
                            .folds
                            .iter()
                            .map(|fold| fold.fold_id.clone())
                            .collect::<BTreeSet<_>>()
                    });
                let selection = apply_stacking_prediction_aggregations(
                    plan,
                    node_plan,
                    &mut prediction_inputs,
                    if ctx.score_collector.is_empty() {
                        &ctx.stacking_weight_scores
                    } else {
                        &ctx.score_collector
                    },
                    candidate_score_folds.as_ref(),
                    scope.variant_id.as_ref(),
                )?;
                let stacking_features = stacking_features_for_task(
                    plan,
                    node_plan,
                    &prediction_inputs,
                    &scope,
                    &resources,
                    selection,
                )?;
                let order = mixed_column_order(plan, node_plan, ctx, &scope, &resources)?;
                let prediction_feature_matrix = prediction_feature_matrix_for_task(
                    plan,
                    node_plan,
                    &prediction_inputs,
                    &scope,
                    resources.fold_set_override,
                    order.as_deref(),
                )?;
                let prediction_feature_off_fold_matrix =
                    prediction_feature_off_fold_matrix_for_task(
                        plan,
                        node_plan,
                        &prediction_inputs,
                        &scope,
                        resources.fold_set_override,
                        order.as_deref(),
                    )?;
                let mut artifact_inputs = BTreeMap::new();
                if let Some(node_artifact_handles) = resources
                    .replay_artifact_handles
                    .and_then(|handles| handles.get(node_id))
                {
                    for (key, handle) in node_artifact_handles {
                        if input_handles.insert(key.clone(), handle.clone()).is_some() {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "node `{node_id}` received duplicate replay artifact input `{key}`"
                            )));
                        }
                    }
                }
                if let Some(node_artifact_inputs) = resources
                    .replay_artifact_inputs
                    .and_then(|inputs| inputs.get(node_id))
                {
                    for (key, spec) in node_artifact_inputs {
                        if artifact_inputs.insert(key.clone(), spec.clone()).is_some() {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "node `{node_id}` received duplicate replay artifact metadata `{key}`"
                            )));
                        }
                    }
                }
                let task_node_plan = effective_node_plan_for_scope(node_plan, &scope)?;
                let inner_fold_set = (!resources.suppress_inner_cv)
                    .then(|| {
                        inner_fold_set_for_scope(
                            &plan.campaign,
                            plan.fold_set.as_ref(),
                            node_plan,
                            &scope,
                        )
                    })
                    .transpose()?
                    .flatten();
                let fit_influence = fit_influence_task_for_node(
                    plan,
                    &task_node_plan,
                    &collected_inputs.data_views,
                    &prediction_inputs,
                    scope.phase,
                )?;
                let task = NodeTask {
                    inner_fold_set,
                    residual_targets: nested_residual_targets(
                        plan,
                        &task_node_plan,
                        ctx,
                        &scope,
                        resources.nested_stacking.as_ref(),
                    )?,
                    run_id: ctx.run_id.clone(),
                    node_plan: task_node_plan.clone(),
                    phase: scope.phase,
                    resources: ctx.resource_limits.clone(),
                    variant_id: scope.variant_id.clone(),
                    variant: scope.variant.clone(),
                    fold_id: scope.fold_id.clone(),
                    branch_path: Vec::new(),
                    input_handles,
                    data_views: collected_inputs.data_views,
                    data_view_receipts: collected_inputs.data_view_receipts,
                    prediction_inputs,
                    prediction_feature_matrix,
                    stacking_features,
                    prediction_feature_off_fold_matrix,
                    artifact_inputs,
                    required_loss_attestations: NodeTask::required_loss_attestations_for(
                        &task_node_plan,
                        scope.phase,
                    )?,
                    fit_influence,
                    terminal_data_outputs: terminal_data_outputs_for_task(
                        ctx,
                        node_id,
                        scope.phase,
                    ),
                    terminal_procedures: terminal_procedures_for_task(ctx, node_id, scope.phase),
                    warm_start_fold: ctx.warm_start_fold(
                        node_id,
                        scope.phase,
                        scope.fold_id.as_ref(),
                    ),
                    keep_fold_model: ctx.keeps_fold_model(plan, node_id, &scope)?,
                    seed: derive_task_seed(
                        scope.seed_root,
                        scope.variant_id.as_ref(),
                        scope.fold_id.as_ref(),
                        &task_node_plan,
                        scope.phase,
                    ),
                };
                let _node_span = crate::observability::node_span(
                    task.run_id.as_str(),
                    plan.id.as_str(),
                    task.phase.as_str(),
                    task.node_plan.node_id.as_str(),
                    task.node_plan.controller_id.as_str(),
                )
                .entered();
                validate_mixed_views(&task)?;
                task.validate_dynamic_view_training_gate()?;
                let (result, elapsed) = if task.node_plan.kind == NodeKind::Tuner {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "tuner node `{}` requires execute_hpo_campaign with an explicit RuntimeHpoExecutionContext",
                        task.node_plan.node_id
                    )));
                } else {
                    let prediction_ports = match resources.data_provider {
                        Some(_) => prediction_output_ports_for_node(plan, &task.node_plan.node_id)?,
                        None => Vec::new(),
                    };
                    ctx.calls
                        .call(&task, controller, || match resources.data_provider {
                            Some(data_provider) => controller
                                .invoke_with_data_provider_and_prediction_ports(
                                    &task,
                                    data_provider,
                                    &prediction_ports,
                                ),
                            None => controller.invoke(&task),
                        })?
                };
                let mut result = result.map_err(|error| scope.operator_error(error))?;
                if let Some(elapsed) = elapsed {
                    ctx.node_timings.push(NodeTiming::new(
                        &task,
                        elapsed,
                        result.operator_elapsed_ns,
                    ));
                }
                record_fit_influence_diagnostic(&task, &mut result);
                normalize_result_prediction_ports(plan, &task, &mut result)?;
                result.validate_for_task(&task)?;
                scope.refuse_non_finite_predictions(&result)?;
                crate::target_domain::validate_domain_result(&result, &task, plan)?;
                if resources.direct_sample_prediction_only {
                    validate_direct_sample_prediction_result(&task, &result)?;
                } else {
                    apply_result_prediction_aggregation(
                        plan,
                        controllers,
                        &task,
                        &mut result,
                        &resources,
                    )?;
                }
                if let Some(nested) = resources.nested_scope_of(&task) {
                    attach_nested_stacking_input_lineage(&mut result, plan, &task, ctx, nested)?;
                } else {
                    attach_coordinator_input_lineage(
                        &mut result,
                        plan,
                        &task.node_plan.node_id,
                        &input_lineage,
                    )?;
                }
                admit_target_missing(plan, &task, &result, &resources)?;
                if let Some(store) = resources.artifact_store.as_deref_mut() {
                    if scope.phase == Phase::Refit {
                        store.capture_refit_artifacts(plan, &task, &result)?;
                    }
                }
                for prediction in &result.predictions {
                    ctx.prediction_store.append(prediction.clone())?;
                }
                for prediction in &result.aggregated_predictions {
                    ctx.aggregated_prediction_store.append(prediction.clone())?;
                }
                collect_result_scores(ctx, plan, &result)?;
                ctx.lineage.record(result.lineage.clone())?;
                let data_views = derive_output_data_views(plan, &task, &result)?;
                if !data_views.is_empty()
                    || (resources.suppress_inner_cv && node_plan.kind == NodeKind::YTransform)
                {
                    ctx.data_output_cache.insert(
                        data_output_scope_key(node_id, &scope, &resources, plan),
                        CachedDataOutput {
                            handles: result.outputs.clone(),
                            views: data_views.clone(),
                            lineage_id: result.lineage.record_id.clone(),
                        },
                    );
                }
                output_handles.insert(node_id.clone(), result.outputs.clone());
                output_data_views.insert(node_id.clone(), data_views);
                input_lineage.insert(node_id.clone(), result.lineage.record_id.clone());
                results.push(result);
                if let Some(observer) = &ctx.observer {
                    observer.finish(&task, elapsed)?;
                }
            }
        }

        if plan.campaign.aggregation_policy.grouping_key.is_some() {
            // As the scores of the rows, those of the units include the folds inside a stack.
            let blocks = results.iter().flat_map(|result| &result.predictions);
            let blocks = blocks.cloned().collect::<Vec<_>>();
            let grouped = apply_independent_unit_scope_reports(
                Default::default(),
                &ctx.global_oof_aggregation,
                &blocks,
                &ctx.regression_target_records,
            )?;
            ctx.score_collector.extend(grouped.reports);
        }

        Ok(results)
    }
}

impl ParallelScheduler {
    pub fn execute_phase(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        let variant_id = ctx.variant_id.clone();
        let seed_root = ctx.root_seed;
        self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            PhaseScope {
                phase,
                variant_id,
                variant: None,
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources::default(),
        )
    }

    pub fn execute_phase_with_data_provider(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        let variant_id = ctx.variant_id.clone();
        let seed_root = ctx.root_seed;
        self.execute_phase_scope(
            plan,
            controllers,
            ctx,
            PhaseScope {
                phase,
                variant_id,
                variant: None,
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources {
                data_provider: Some(data_provider),
                ..Default::default()
            },
        )
    }

    pub fn execute_campaign_phase(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        if plan.variants.len() > 1
            && ctx.variant_id.is_none()
            && (plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
                || plan.campaign.aggregation_policy.grouping_key.is_some())
        {
            return Err(DagMlError::RuntimeValidation("run context mixes several variants; prediction dependencies and grouped scoring require a variant-specific RunContext".into()));
        }
        if matches!(phase, Phase::FitCv | Phase::Refit)
            && !nested_stacking_campaign_plans(plan)?.is_empty()
        {
            return Err(DagMlError::RuntimeValidation(
                "nested stacking FIT_CV is scheduler-serial by construction; use SequentialScheduler so inner OOF evidence is retained before outer evaluation"
                    .to_string(),
            ));
        }
        let mut results = Vec::new();
        let fold_ids = if phase == Phase::FitCv {
            plan.fold_set
                .as_ref()
                .map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| Some(fold.fold_id.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![None])
        } else {
            vec![None]
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            for fold_id in &fold_ids {
                let seed_root = variant.seed.or(ctx.root_seed);
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase,
                        variant_id: Some(variant.variant_id.clone()),
                        variant: Some(VariantExecutionSpec::from_plan(variant)),
                        fold_id: fold_id.clone(),
                        seed_root,
                    },
                    PhaseScopeResources::default(),
                )?);
            }
        }
        Ok(results)
    }

    pub fn execute_campaign_phase_with_data_provider(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        if phase == Phase::FitCv {
            admit_plan_fold_set(plan, data_provider)?;
        }
        if plan.variants.len() > 1
            && ctx.variant_id.is_none()
            && (plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
                || plan.campaign.aggregation_policy.grouping_key.is_some())
        {
            return Err(DagMlError::RuntimeValidation("run context mixes several variants; prediction dependencies and grouped scoring require a variant-specific RunContext".into()));
        }
        if phase == Phase::Refit {
            ctx.training_score_kinds
                .bind_classification_report(&plan.graph_plan.graph)?;
        }
        if phase == Phase::FitCv {
            ctx.configure_global_oof_aggregation(plan, data_provider)?;
        }
        if matches!(phase, Phase::FitCv | Phase::Refit)
            && !nested_stacking_campaign_plans(plan)?.is_empty()
        {
            return Err(DagMlError::RuntimeValidation(
                "nested stacking FIT_CV is scheduler-serial by construction; use SequentialScheduler so inner OOF evidence is retained before outer evaluation"
                    .to_string(),
            ));
        }
        let mut results = Vec::new();
        let fold_ids = if phase == Phase::FitCv {
            plan.fold_set
                .as_ref()
                .map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| Some(fold.fold_id.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![None])
        } else {
            vec![None]
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            for fold_id in &fold_ids {
                let seed_root = variant.seed.or(ctx.root_seed);
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase,
                        variant_id: Some(variant.variant_id.clone()),
                        variant: Some(VariantExecutionSpec::from_plan(variant)),
                        fold_id: fold_id.clone(),
                        seed_root,
                    },
                    PhaseScopeResources {
                        data_provider: Some(data_provider),
                        ..Default::default()
                    },
                )?);
            }
        }
        Ok(results)
    }

    pub fn execute_campaign_phase_with_data_provider_and_artifact_store(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        data_provider: &dyn RuntimeDataProvider,
        artifact_store: &mut InMemoryArtifactStore,
        ctx: &mut RunContext,
        phase: Phase,
    ) -> Result<Vec<NodeResult>> {
        plan.validate()?;
        if phase == Phase::FitCv {
            admit_plan_fold_set(plan, data_provider)?;
        }
        if plan.variants.len() > 1
            && ctx.variant_id.is_none()
            && (plan
                .graph_plan
                .graph
                .edges
                .iter()
                .any(|edge| edge.contract.requires_oof)
                || plan.campaign.aggregation_policy.grouping_key.is_some())
        {
            return Err(DagMlError::RuntimeValidation("run context mixes several variants; prediction dependencies and grouped scoring require a variant-specific RunContext".into()));
        }
        if phase == Phase::Refit {
            ctx.training_score_kinds
                .bind_classification_report(&plan.graph_plan.graph)?;
        }
        if matches!(phase, Phase::FitCv | Phase::Refit)
            && !nested_stacking_campaign_plans(plan)?.is_empty()
        {
            return Err(DagMlError::RuntimeValidation(
                "nested stacking FIT_CV is scheduler-serial by construction; use SequentialScheduler so inner OOF evidence is retained before outer evaluation"
                    .to_string(),
            ));
        }
        let mut results = Vec::new();
        let fold_ids = if phase == Phase::FitCv {
            plan.fold_set
                .as_ref()
                .map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| Some(fold.fold_id.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![None])
        } else {
            vec![None]
        };
        for variant in &plan.variants {
            if ctx
                .variant_id
                .as_ref()
                .is_some_and(|requested| requested != &variant.variant_id)
            {
                continue;
            }
            for fold_id in &fold_ids {
                let seed_root = variant.seed.or(ctx.root_seed);
                results.extend(self.execute_phase_scope(
                    plan,
                    controllers,
                    ctx,
                    PhaseScope {
                        phase,
                        variant_id: Some(variant.variant_id.clone()),
                        variant: Some(VariantExecutionSpec::from_plan(variant)),
                        fold_id: fold_id.clone(),
                        seed_root,
                    },
                    PhaseScopeResources {
                        data_provider: Some(data_provider),
                        artifact_store: Some(&mut *artifact_store),
                        ..Default::default()
                    },
                )?);
            }
        }
        Ok(results)
    }

    pub fn execute_bundle_replay(
        &self,
        replay: BundleReplayExecution<'_>,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        replay.bundle.validate_against_plan(replay.plan)?;
        if replay.replay_request.phase == Phase::Refit {
            replay.bundle.validate_refit_oof_requirements(replay.plan)?;
        }
        ctx.stacking_weight_scores = replay
            .bundle
            .scores
            .as_ref()
            .map_or_else(Vec::new, |scores| scores.reports.clone());
        if let Some(value) = replay.bundle.metadata.get("mixed_columns") {
            ctx.mixed_columns = serde_json::from_value(value.clone())?;
        }
        if let Some(value) = replay.bundle.metadata.get("residual_gates") {
            ctx.import_residual_gate_records(value)?;
        }
        replay
            .replay_request
            .validate_for_bundle_with_prediction_cache_store(
                replay.bundle,
                replay.prediction_cache_store.is_some(),
            )?;
        replay
            .bundle
            .validate_replay_envelopes(replay.data_envelopes)?;
        validate_replay_external_test_authority(&replay)?;
        ctx.request_order = replay_request_order(replay.plan, replay.data_envelopes);
        let prediction_cache_contracts = if replay.replay_request.phase == Phase::Refit {
            Some(replay_prediction_cache_contracts(replay.bundle)?)
        } else {
            None
        };
        if replay.replay_request.phase == Phase::Refit {
            preload_replay_prediction_cache_store(
                replay.bundle,
                replay.prediction_cache_store,
                ctx,
            )?;
        }
        let replay_artifacts = materialize_replay_artifact_handles(
            replay.plan,
            replay.bundle,
            replay.replay_request.phase,
            replay.artifact_store,
            &ctx.run_id,
        )?;
        let selected_variant = replay
            .bundle
            .selected_variant_id
            .as_ref()
            .map(|selected| {
                replay
                    .plan
                    .variants
                    .iter()
                    .find(|variant| &variant.variant_id == selected)
                    .map(VariantExecutionSpec::from_plan)
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(format!(
                            "bundle `{}` selected unknown variant `{selected}`",
                            replay.bundle.bundle_id
                        ))
                    })
            })
            .transpose()?;
        let seed_root = selected_variant
            .as_ref()
            .and_then(|variant| variant.seed)
            .or(ctx.root_seed);

        if replay.replay_request.phase == Phase::Predict {
            let folds = &replay_artifacts.folds;
            predict_folds(
                replay.plan,
                replay.bundle,
                folds,
                ctx,
                |ctx, nodes, artifacts| {
                    self.execute_phase_scope(
                        replay.plan,
                        replay.controllers,
                        ctx,
                        PhaseScope {
                            phase: Phase::Predict,
                            variant_id: replay.bundle.selected_variant_id.clone(),
                            variant: selected_variant.clone(),
                            fold_id: None,
                            seed_root,
                        },
                        PhaseScopeResources {
                            data_provider: Some(replay.data_provider),
                            node_filter: Some(nodes),
                            replay_artifact_handles: Some(&artifacts.handles),
                            replay_artifact_inputs: Some(&artifacts.inputs),
                            replay_bundle_id: Some(&replay.bundle.bundle_id),
                            data_envelopes: Some(replay.data_envelopes),
                            ..Default::default()
                        },
                    )
                },
            )?;
        }

        self.execute_phase_scope(
            replay.plan,
            replay.controllers,
            ctx,
            PhaseScope {
                phase: replay.replay_request.phase,
                variant_id: replay.bundle.selected_variant_id.clone(),
                variant: selected_variant,
                fold_id: None,
                seed_root,
            },
            PhaseScopeResources {
                data_provider: Some(replay.data_provider),
                replay_artifact_handles: Some(&replay_artifacts.refitted.handles),
                replay_artifact_inputs: Some(&replay_artifacts.refitted.inputs),
                replay_bundle_id: Some(&replay.bundle.bundle_id),
                data_envelopes: Some(replay.data_envelopes),
                prediction_cache_store: replay.prediction_cache_store,
                prediction_cache_contracts: prediction_cache_contracts.as_ref(),
                ..Default::default()
            },
        )
    }

    fn execute_phase_scope(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        ctx: &mut RunContext,
        scope: PhaseScope,
        mut resources: PhaseScopeResources<'_>,
    ) -> Result<Vec<NodeResult>> {
        ctx.retain_controller_resources(controllers, scope.variant_id.as_ref())?;
        ctx.record_variant_scope(scope.variant_id.as_ref());
        if plan.campaign.aggregation_policy.grouping_key.is_some()
            && matches!(scope.phase, Phase::FitCv | Phase::Refit)
        {
            let provider = resources.data_provider.ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "independent-unit FIT requires relation-attested provider".into(),
                )
            })?;
            ctx.configure_global_oof_aggregation(plan, provider)?;
        }

        // Hold the phase span on the scheduler thread, and clone it into each
        // worker so worker-thread telemetry nests under the phase (tracing spans
        // are thread-local and do not auto-propagate across `thread::scope`).
        let phase_span = crate::observability::phase_span(
            ctx.run_id.as_str(),
            plan.id.as_str(),
            scope.phase.as_str(),
            scope.variant_id.as_ref().map(VariantId::as_str),
            scope.fold_id.as_ref().map(FoldId::as_str),
        );
        let _phase_entered = phase_span.clone().entered();
        // Borrowed for the `thread::scope` below; workers join before it ends.
        let plan_id = plan.id.as_str();
        plan.validate_parallel_controller_capabilities(self.max_workers, scope.phase)?;
        let mut results = Vec::new();
        let mut output_handles = BTreeMap::<NodeId, BTreeMap<String, HandleRef>>::new();
        let mut output_data_views =
            BTreeMap::<NodeId, BTreeMap<String, DataProviderViewSpec>>::new();
        let mut input_lineage = BTreeMap::<NodeId, LineageId>::new();

        for level in plan.node_parallel_levels_for_phase(scope.phase)? {
            let mut prepared = Vec::<PreparedNodeTask>::new();
            // Cross-branch merge nodes (concat or late-fusion) are not controller
            // tasks: they read the upstream branch OOF blocks from the prediction
            // store and reassemble them on the scheduler thread (no worker), AFTER
            // this level's worker tasks have populated the store. They are in a
            // later level than their branches, so the store already holds the
            // branch OOF by the time we reassemble — see `reassemble_branch_merge`.
            let mut merge_nodes = Vec::<(NodeId, MergeReduction)>::new();
            for node_id in &level {
                let node_plan = plan
                    .node_plans
                    .get(node_id)
                    .expect("execution plan was validated");
                if let Some(reduction) = merge_reduction_mode(plan, node_plan) {
                    merge_nodes.push((node_id.clone(), reduction));
                    continue;
                }
                let collected_inputs = collect_input_handles(
                    plan,
                    node_plan,
                    &output_handles,
                    &output_data_views,
                    &resources,
                    ctx,
                    &scope,
                )?;
                if collected_inputs.skip_node {
                    continue;
                }
                let mut input_handles = collected_inputs.handles;
                let mut prediction_inputs = collected_inputs.prediction_inputs;
                let candidate_score_folds = plan.fold_set.as_ref().map(|fold_set| {
                    fold_set
                        .folds
                        .iter()
                        .map(|fold| fold.fold_id.clone())
                        .collect::<BTreeSet<_>>()
                });
                let selection = apply_stacking_prediction_aggregations(
                    plan,
                    node_plan,
                    &mut prediction_inputs,
                    if ctx.score_collector.is_empty() {
                        &ctx.stacking_weight_scores
                    } else {
                        &ctx.score_collector
                    },
                    candidate_score_folds.as_ref(),
                    scope.variant_id.as_ref(),
                )?;
                let stacking_features = stacking_features_for_task(
                    plan,
                    node_plan,
                    &prediction_inputs,
                    &scope,
                    &resources,
                    selection,
                )?;
                let order = mixed_column_order(plan, node_plan, ctx, &scope, &resources)?;
                let prediction_feature_matrix = prediction_feature_matrix_for_task(
                    plan,
                    node_plan,
                    &prediction_inputs,
                    &scope,
                    resources.fold_set_override,
                    order.as_deref(),
                )?;
                let prediction_feature_off_fold_matrix =
                    prediction_feature_off_fold_matrix_for_task(
                        plan,
                        node_plan,
                        &prediction_inputs,
                        &scope,
                        resources.fold_set_override,
                        order.as_deref(),
                    )?;
                let mut artifact_inputs = BTreeMap::new();
                if let Some(node_artifact_handles) = resources
                    .replay_artifact_handles
                    .and_then(|handles| handles.get(node_id))
                {
                    for (key, handle) in node_artifact_handles {
                        if input_handles.insert(key.clone(), handle.clone()).is_some() {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "node `{node_id}` received duplicate replay artifact input `{key}`"
                            )));
                        }
                    }
                }
                if let Some(node_artifact_inputs) = resources
                    .replay_artifact_inputs
                    .and_then(|inputs| inputs.get(node_id))
                {
                    for (key, spec) in node_artifact_inputs {
                        if artifact_inputs.insert(key.clone(), spec.clone()).is_some() {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "node `{node_id}` received duplicate replay artifact metadata `{key}`"
                            )));
                        }
                    }
                }
                let task_node_plan = effective_node_plan_for_scope(node_plan, &scope)?;
                let inner_fold_set = inner_fold_set_for_scope(
                    &plan.campaign,
                    plan.fold_set.as_ref(),
                    node_plan,
                    &scope,
                )?;
                let fit_influence = fit_influence_task_for_node(
                    plan,
                    &task_node_plan,
                    &collected_inputs.data_views,
                    &prediction_inputs,
                    scope.phase,
                )?;
                prepared.push(PreparedNodeTask {
                    node_id: node_id.clone(),
                    task: NodeTask {
                        inner_fold_set,
                        residual_targets: None,
                        run_id: ctx.run_id.clone(),
                        node_plan: task_node_plan.clone(),
                        phase: scope.phase,
                        resources: ctx.resource_limits.clone(),
                        variant_id: scope.variant_id.clone(),
                        variant: scope.variant.clone(),
                        fold_id: scope.fold_id.clone(),
                        branch_path: Vec::new(),
                        input_handles,
                        data_views: collected_inputs.data_views,
                        data_view_receipts: collected_inputs.data_view_receipts,
                        prediction_inputs,
                        prediction_feature_matrix,
                        stacking_features,
                        prediction_feature_off_fold_matrix,
                        artifact_inputs,
                        required_loss_attestations: NodeTask::required_loss_attestations_for(
                            &task_node_plan,
                            scope.phase,
                        )?,
                        fit_influence,
                        terminal_data_outputs: terminal_data_outputs_for_task(
                            ctx,
                            node_id,
                            scope.phase,
                        ),
                        terminal_procedures: terminal_procedures_for_task(
                            ctx,
                            node_id,
                            scope.phase,
                        ),
                        warm_start_fold: ctx.warm_start_fold(
                            node_id,
                            scope.phase,
                            scope.fold_id.as_ref(),
                        ),
                        keep_fold_model: ctx.keeps_fold_model(plan, node_id, &scope)?,
                        seed: derive_task_seed(
                            scope.seed_root,
                            scope.variant_id.as_ref(),
                            scope.fold_id.as_ref(),
                            &task_node_plan,
                            scope.phase,
                        ),
                    },
                });
            }

            for chunk in prepared.chunks(self.max_workers) {
                let task_scope = &scope;
                let chunk_results = std::thread::scope(
                    |thread_scope| -> Result<Vec<(NodeResult, Option<std::time::Duration>)>> {
                        let mut handles = Vec::with_capacity(chunk.len());
                        for prepared_task in chunk {
                            let controller = controllers
                                .get(&prepared_task.task.node_plan.controller_id)
                                .ok_or_else(|| {
                                    DagMlError::RuntimeValidation(format!(
                                        "runtime controller `{}` is not registered",
                                        prepared_task.task.node_plan.controller_id
                                    ))
                                })?;
                            let worker_span = phase_span.clone();
                            handles.push(thread_scope.spawn(move || {
                                let _worker_span = worker_span.entered();
                                let _node_span = crate::observability::node_span(
                                    prepared_task.task.run_id.as_str(),
                                    plan_id,
                                    prepared_task.task.phase.as_str(),
                                    prepared_task.task.node_plan.node_id.as_str(),
                                    prepared_task.task.node_plan.controller_id.as_str(),
                                )
                                .entered();
                                validate_mixed_views(&prepared_task.task)?;
                                prepared_task.task.validate_dynamic_view_training_gate()?;
                                let started = CallClock::start();
                                let mut result =
                                    if prepared_task.task.node_plan.kind == NodeKind::Tuner {
                                        return Err(DagMlError::RuntimeValidation(format!(
                                            "tuner node `{}` requires execute_hpo_campaign with an explicit RuntimeHpoExecutionContext",
                                            prepared_task.task.node_plan.node_id
                                        )));
                                    } else {
                                        // A provider-aware controller may require a
                                        // non-Sync host provider.  Parallel native
                                        // numeric is deliberately refused by its
                                        // HPO preflight; ordinary controllers keep
                                        // their opaque-handle invocation here.
                                        controller
                                            .invoke(&prepared_task.task)
                                            .map_err(|error| task_scope.operator_error(error))?
                                    };
                                let elapsed = started.elapsed();
                                record_fit_influence_diagnostic(&prepared_task.task, &mut result);
                                normalize_result_prediction_ports(
                                    plan,
                                    &prepared_task.task,
                                    &mut result,
                                )?;
                                result.validate_for_task(&prepared_task.task)?;
                                task_scope.refuse_non_finite_predictions(&result)?;
                                Ok((result, elapsed))
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|handle| {
                                handle.join().map_err(|_| {
                                    DagMlError::RuntimeValidation(
                                        "parallel scheduler worker panicked".to_string(),
                                    )
                                })?
                            })
                            .collect()
                    },
                )?;

                for (prepared_task, (mut result, elapsed)) in chunk.iter().zip(chunk_results) {
                    if let Some(elapsed) = elapsed {
                        ctx.node_timings.push(NodeTiming::new(
                            &prepared_task.task,
                            elapsed,
                            result.operator_elapsed_ns,
                        ));
                    }
                    apply_result_prediction_aggregation(
                        plan,
                        controllers,
                        &prepared_task.task,
                        &mut result,
                        &resources,
                    )?;
                    if let Some(nested) = resources.nested_scope_of(&prepared_task.task) {
                        attach_nested_stacking_input_lineage(
                            &mut result,
                            plan,
                            &prepared_task.task,
                            ctx,
                            nested,
                        )?;
                    } else {
                        attach_coordinator_input_lineage(
                            &mut result,
                            plan,
                            &prepared_task.task.node_plan.node_id,
                            &input_lineage,
                        )?;
                    }
                    admit_target_missing(plan, &prepared_task.task, &result, &resources)?;
                    if let Some(store) = resources.artifact_store.as_deref_mut() {
                        if scope.phase == Phase::Refit {
                            store.capture_refit_artifacts(plan, &prepared_task.task, &result)?;
                        }
                    }
                    for prediction in &result.predictions {
                        ctx.prediction_store.append(prediction.clone())?;
                    }
                    for prediction in &result.aggregated_predictions {
                        ctx.aggregated_prediction_store.append(prediction.clone())?;
                    }
                    collect_result_scores(ctx, plan, &result)?;
                    ctx.lineage.record(result.lineage.clone())?;
                    let data_views = derive_output_data_views(plan, &prepared_task.task, &result)?;
                    if !data_views.is_empty() {
                        // Same scope-keyed record as the sequential path, so
                        // terminal data outputs keep their attested view.
                        ctx.data_output_cache.insert(
                            data_output_scope_key(&prepared_task.node_id, &scope, &resources, plan),
                            CachedDataOutput {
                                handles: result.outputs.clone(),
                                views: data_views.clone(),
                                lineage_id: result.lineage.record_id.clone(),
                            },
                        );
                    }
                    output_handles.insert(prepared_task.node_id.clone(), result.outputs.clone());
                    output_data_views.insert(prepared_task.node_id.clone(), data_views);
                    input_lineage.insert(
                        prepared_task.node_id.clone(),
                        result.lineage.record_id.clone(),
                    );
                    results.push(result);
                }
            }

            // Reassemble any cross-branch merge nodes in this level now that the
            // level's worker tasks have populated the prediction store. Merge nodes
            // sit in a later level than the branches they consume, so the upstream
            // branch OOF is already present.
            for (node_id, reduction) in &merge_nodes {
                let node_plan = plan
                    .node_plans
                    .get(node_id)
                    .expect("execution plan was validated");
                if let Some(mut result) =
                    reassemble_branch_merge(plan, node_plan, ctx, &scope, *reduction, &results)?
                {
                    let task_node_plan = effective_node_plan_for_scope(node_plan, &scope)?;
                    let task = NodeTask {
                        inner_fold_set: None,
                        residual_targets: None,
                        run_id: ctx.run_id.clone(),
                        node_plan: task_node_plan.clone(),
                        phase: scope.phase,
                        resources: ctx.resource_limits.clone(),
                        variant_id: scope.variant_id.clone(),
                        variant: scope.variant.clone(),
                        fold_id: scope.fold_id.clone(),
                        branch_path: Vec::new(),
                        input_handles: BTreeMap::new(),
                        data_views: BTreeMap::new(),
                        data_view_receipts: BTreeMap::new(),
                        prediction_inputs: BTreeMap::new(),
                        prediction_feature_matrix: None,
                        stacking_features: Default::default(),
                        prediction_feature_off_fold_matrix: None,
                        artifact_inputs: BTreeMap::new(),
                        required_loss_attestations: NodeTask::required_loss_attestations_for(
                            &task_node_plan,
                            scope.phase,
                        )?,
                        fit_influence: FitInfluenceTask::default(),
                        terminal_data_outputs: Vec::new(),
                        terminal_procedures: Vec::new(),
                        warm_start_fold: None,
                        keep_fold_model: false,
                        seed: None,
                    };
                    normalize_result_prediction_ports(plan, &task, &mut result)?;
                    result.validate_for_task(&task)?;
                    crate::target_domain::validate_domain_result(&result, &task, plan)?;
                    admit_target_missing(plan, &task, &result, &resources)?;
                    for prediction in &result.predictions {
                        ctx.prediction_store.append(prediction.clone())?;
                    }
                    collect_result_scores(ctx, plan, &result)?;
                    ctx.lineage.record(result.lineage.clone())?;
                    output_handles.insert(node_id.clone(), result.outputs.clone());
                    input_lineage.insert(node_id.clone(), result.lineage.record_id.clone());
                    results.push(result);
                }
            }
        }

        if plan.campaign.aggregation_policy.grouping_key.is_some() {
            // As the scores of the rows, those of the units include the folds inside a stack.
            let blocks = results.iter().flat_map(|result| &result.predictions);
            let blocks = blocks.cloned().collect::<Vec<_>>();
            let grouped = apply_independent_unit_scope_reports(
                Default::default(),
                &ctx.global_oof_aggregation,
                &blocks,
                &ctx.regression_target_records,
            )?;
            ctx.score_collector.extend(grouped.reports);
        }

        Ok(results)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HpoTrialTerminalState {
    Completed,
    Pruned,
    Failed,
}

fn validate_hpo_checkpoint_result(
    checkpoint: &RuntimeHpoCheckpointResult,
    hpo: &RuntimeHpoExecutionContext,
    plan: &ExecutionPlan,
    trial_variants: &BTreeMap<i64, VariantId>,
    terminal_trials: &BTreeMap<i64, HpoTrialTerminalState>,
    history_at_start: u32,
) -> Result<()> {
    checkpoint.artifact.validate().map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "runtime HPO checkpoint artifact is invalid: {error}"
        ))
    })?;
    if checkpoint.operation_id != hpo.operation_id
        || checkpoint.controller_id != hpo.controller_id
        || checkpoint.target_node_id != hpo.target_node_id
        || checkpoint.provenance != hpo.provenance
    {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO checkpoint provenance does not exactly match its execution context"
                .to_string(),
        ));
    }
    let proposed_count = u32::try_from(trial_variants.len()).map_err(|_| {
        DagMlError::RuntimeValidation(
            "runtime HPO scheduler proposal count does not fit u32".to_string(),
        )
    })?;
    if checkpoint.trial_history_len > hpo.trial_budget_total
        || checkpoint.trial_history_len < history_at_start
        || checkpoint.trial_history_len - history_at_start != proposed_count
    {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO checkpoint native history is inconsistent with scheduler-observed trials"
                .to_string(),
        ));
    }
    if checkpoint.artifact.binding.controller_id != hpo.controller_id.as_str()
        || checkpoint.artifact.binding.controller_id != hpo.study.controller_id
        || checkpoint.artifact.binding.study_id != hpo.study.study_id
        || checkpoint.artifact.backend_abi != hpo.study.backend_abi
    {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO checkpoint binding/controller/study does not match the active tuner"
                .to_string(),
        ));
    }
    let expected_search_space = hpo.study.search_space.fingerprint().map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "runtime HPO cannot fingerprint the configured search space: {error}"
        ))
    })?;
    if checkpoint.artifact.binding.search_space_fingerprint != expected_search_space {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO checkpoint search-space binding does not match the active study"
                .to_string(),
        ));
    }

    let completed_trial_ids = terminal_trials
        .iter()
        .filter_map(|(trial_id, state)| {
            (*state == HpoTrialTerminalState::Completed).then_some(*trial_id)
        })
        .collect::<BTreeSet<_>>();
    let mut proposal_trial_ids = BTreeSet::new();
    for proposal in &checkpoint.completed_proposals {
        if !proposal_trial_ids.insert(proposal.trial_id) {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO checkpoint has duplicate completed proposal for trial `{}`",
                proposal.trial_id
            )));
        }
        if trial_variants.get(&proposal.trial_id) != Some(&proposal.variant.variant_id) {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO checkpoint proposal for trial `{}` does not exactly match its scheduler proposal",
                proposal.trial_id
            )));
        }
    }
    if proposal_trial_ids != completed_trial_ids {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO checkpoint proposals must cover exactly the completed trials".to_string(),
        ));
    }

    let mut report_trial_ids = BTreeSet::new();
    for completed in &checkpoint.completed_reports {
        if !report_trial_ids.insert(completed.trial_id) {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO checkpoint has duplicate completed report for trial `{}`",
                completed.trial_id
            )));
        }
        if trial_variants.get(&completed.trial_id) != Some(&completed.variant_id)
            || !proposal_trial_ids.contains(&completed.trial_id)
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO checkpoint report for trial `{}` does not match a completed proposal",
                completed.trial_id
            )));
        }
        let report = &completed.report;
        if report.producer_node != hpo.selection.producer_node
            || report.producer_port.as_deref() != Some(hpo.selection.producer_port.as_str())
            || report.partition != PredictionPartition::Validation
            || report.level != plan.campaign.aggregation_policy.selection_metric_level
            || report.grouping_key != plan.campaign.aggregation_policy.grouping_key
            || report
                .fold_id
                .as_ref()
                .is_none_or(|fold| fold.as_str() != "avg")
            || report.variant_id.as_ref() != Some(&completed.variant_id)
            || !report
                .metrics
                .get(hpo.selection.metric.name())
                .is_some_and(|score| score.is_finite())
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime HPO checkpoint report for trial `{}` is not its one finite target OOF average",
                completed.trial_id
            )));
        }
    }
    if report_trial_ids != completed_trial_ids {
        return Err(DagMlError::RuntimeValidation(
            "runtime HPO checkpoint reports must cover exactly one OOF average per completed trial"
                .to_string(),
        ));
    }
    Ok(())
}

pub(crate) struct PreparedNodeTask {
    pub(crate) node_id: NodeId,
    pub(crate) task: NodeTask,
}

// This module stays adjacent to the scheduler-owned task preparation it
// exercises; the remaining helpers below are shared by both schedulers.
/// Refuse a controller result that trains on or scores a target-missing sample declared on the
/// plan fold set. Relations are resolved only when the result carries observation, group or
/// target rows.
fn admit_target_missing(
    plan: &ExecutionPlan,
    task: &NodeTask,
    result: &NodeResult,
    resources: &PhaseScopeResources<'_>,
) -> Result<()> {
    let Some(fold_set) = plan
        .fold_set
        .as_ref()
        .filter(|fold_set| !fold_set.target_missing_sample_ids.is_empty())
    else {
        return Ok(());
    };
    let relations = if result.target_missing_needs_relations() {
        coordinator_relations_for_node(&task.node_plan, resources)?
    } else {
        None
    };
    // Same precedence as native aggregation: a campaign grouping key overrides the node's.
    let grouping_key = plan
        .campaign
        .aggregation_policy
        .grouping_key
        .as_ref()
        .or_else(|| {
            task.node_plan
                .shape_plan
                .as_ref()
                .and_then(|shape| shape.aggregation_policy.grouping_key.as_ref())
        });
    result.validate_target_missing(fold_set, relations.as_ref(), grouping_key)
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod hpo_scheduler_tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex};

    use sha2::{Digest, Sha256};

    use super::*;
    use crate::controller::{
        ArtifactPolicy, ControllerCapability, ControllerFitScope, ControllerManifest,
        ControllerRegistry, RngPolicy,
    };
    use crate::data::InMemoryDataProvider;
    use crate::fold::{
        FoldAssignment, FoldPartitionMode, FoldTrainExclusion, KFoldSpec, NestedCvSpec,
    };
    use crate::graph::{
        EdgeContract, EdgeSpec, GraphInterface, GraphSpec, NodeSpec, PortRef, PortSchema, PortSpec,
    };
    use crate::hpo::{
        HpoCheckpointArtifact, HpoDirection, HpoMetric, HpoOptimizerConfig, HpoParameter,
        HpoPruner, HpoSampler, HpoSearchSpace, HpoStudyBinding, HpoStudyConfig,
        HPO_CHECKPOINT_SCHEMA_VERSION,
    };
    use crate::metrics::RegressionTargetBlock;
    use crate::oof::PredictionBlock;
    use crate::plan::{build_execution_plan, SplitInvocation};

    struct HpoTestModel {
        id: ControllerId,
        trace: Arc<Mutex<Vec<String>>>,
        fail_variant: Option<VariantId>,
        score_by_trial: bool,
    }

    impl RuntimeController for HpoTestModel {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            self.trace.lock().unwrap().push("model_cv".to_string());
            if task.variant_id.as_ref() == self.fail_variant.as_ref() {
                return Err(DagMlError::RuntimeValidation(
                    "controlled HPO fold failure".to_string(),
                ));
            }
            let sample_id = match task.fold_id.as_ref().map(FoldId::as_str) {
                Some("fold:0") => SampleId::new("sample:one").unwrap(),
                Some("fold:1") => SampleId::new("sample:two").unwrap(),
                other => {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "HPO test model received unexpected fold {other:?}"
                    )));
                }
            };
            let prediction = if self.score_by_trial {
                let trial_id = task
                    .variant_id
                    .as_ref()
                    .and_then(|variant| variant.as_str().strip_prefix("hpo:trial:"))
                    .and_then(|value| value.parse::<i64>().ok())
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "native HPO test model received no trial variant".to_string(),
                        )
                    })?;
                let magnitude = (trial_id + 1) as f64;
                1.0 + magnitude * magnitude
            } else {
                1.0
            };
            Ok(NodeResult {
                schema_version: None,
                classification_probabilities: Vec::new(),
                consumed_data_views: std::collections::BTreeMap::new(),
                node_id: task.node_plan.node_id.clone(),
                outputs: BTreeMap::from([(
                    "prediction".to_string(),
                    HandleRef {
                        handle: 2,
                        kind: HandleKind::Prediction,
                        owner_controller: self.id.clone(),
                    },
                )]),
                predictions: vec![PredictionBlock {
                    prediction_id: Some(format!("prediction:{}", task.fold_id.as_ref().unwrap())),
                    producer_node: task.node_plan.node_id.clone(),
                    producer_port: None,
                    partition: PredictionPartition::Validation,
                    fold_id: task.fold_id.clone(),
                    sample_ids: vec![sample_id.clone()],
                    values: vec![vec![prediction]],
                    target_names: vec!["target".to_string()],
                }],
                observation_predictions: Vec::new(),
                aggregated_predictions: Vec::new(),
                explanations: Vec::new(),
                shape_deltas: Vec::new(),
                artifacts: Vec::new(),
                artifact_handles: BTreeMap::new(),
                fit_influence_diagnostics: Vec::new(),
                regression_targets: vec![RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: vec![PredictionUnitId::Sample(sample_id)],
                    values: vec![vec![1.0]],
                    target_names: vec!["target".to_string()],
                }],
                procedure_results: Vec::new(),
                operator_elapsed_ns: None,
                rows_without_prediction: Default::default(),
                lineage: LineageRecord {
                    record_id: LineageId::new(format!(
                        "lineage:hpo-model:{}",
                        task.fold_id.as_ref().unwrap()
                    ))
                    .unwrap(),
                    run_id: task.run_id.clone(),
                    node_id: task.node_plan.node_id.clone(),
                    phase: task.phase,
                    controller_id: self.id.clone(),
                    controller_version: task.node_plan.controller_version.clone(),
                    variant_id: task.variant_id.clone(),
                    fold_id: task.fold_id.clone(),
                    branch_path: Vec::new(),
                    input_lineage: Vec::new(),
                    artifact_refs: Vec::new(),
                    params_fingerprint: task.node_plan.params_fingerprint.clone(),
                    data_model_shape_fingerprint: None,
                    aggregation_policy_fingerprint: None,
                    seed: task.seed,
                    unsafe_flags: BTreeSet::new(),
                    metrics: BTreeMap::new(),
                    loss_attestations: Vec::new(),
                    early_stopping_records: Vec::new(),
                    fit_observation: None,
                    target_domain: None,
                },
            })
        }
    }

    struct HpoTestTuner {
        id: ControllerId,
        trace: Arc<Mutex<Vec<String>>>,
        history_len: u32,
        proposal_count: u32,
        prune_at: Option<(i64, i32)>,
    }

    struct HpoTestSession {
        proposals: Vec<RuntimeHpoProposal>,
        trace: Arc<Mutex<Vec<String>>>,
        checkpoint: HpoCheckpointArtifact,
        history_len: u32,
        metric: RegressionMetricKind,
        direction: HpoDirection,
        completed: BTreeMap<i64, f64>,
        failed: BTreeMap<i64, RuntimeHpoFailure>,
        prune_at: Option<(i64, i32)>,
        pruned: BTreeSet<i64>,
        intermediates: BTreeMap<i64, Vec<crate::hpo::HpoIntermediate>>,
    }

    impl RuntimeController for HpoTestTuner {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            Err(DagMlError::RuntimeValidation(format!(
                "HPO test tuner `{}` was dispatched through generic invoke",
                task.node_plan.node_id
            )))
        }

        fn create_tuner_session(
            &self,
            task: &RuntimeHpoCampaignTask,
            context: &RuntimeHpoExecutionContext,
        ) -> Result<Box<dyn RuntimeTunerSession>> {
            assert_eq!(task.operation_id, context.operation_id);
            self.trace
                .lock()
                .unwrap()
                .push("session_factory".to_string());
            let payload = vec![7_u8];
            let proposals = (0..self.proposal_count)
                .map(|offset| {
                    let trial_id = i64::from(self.history_len + offset + 1);
                    let mut variant = context.base_variant.clone();
                    if self.history_len != 0 || self.proposal_count != 1 {
                        variant.variant_id = VariantId::new(format!("hpo:trial:{trial_id}"))
                            .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))?;
                        variant.choices.insert(
                            "native_hpo".into(),
                            crate::generation::GenerationChoice {
                                label: format!("trial:{trial_id}"),
                                value: serde_json::json!({"trial_id": trial_id}),
                                param_overrides: vec![crate::generation::GenerationParamOverride {
                                    node_id: context.target_node_id.clone(),
                                    params: BTreeMap::from([(
                                        "n_components".into(),
                                        serde_json::json!(1),
                                    )]),
                                }],
                                active_subsequence: None,
                            },
                        );
                        variant.fingerprint = stable_json_fingerprint(&(
                            context.base_variant.fingerprint.as_str(),
                            &variant.choices,
                            trial_id,
                        ))?;
                    }
                    Ok(RuntimeHpoProposal { trial_id, variant })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Box::new(HpoTestSession {
                proposals: proposals.into_iter().rev().collect(),
                trace: Arc::clone(&self.trace),
                history_len: self.history_len,
                metric: context.selection.metric,
                direction: context.selection.direction,
                completed: BTreeMap::new(),
                failed: BTreeMap::new(),
                prune_at: self.prune_at,
                pruned: BTreeSet::new(),
                intermediates: BTreeMap::new(),
                checkpoint: HpoCheckpointArtifact {
                    schema_version: HPO_CHECKPOINT_SCHEMA_VERSION,
                    artifact_kind: "optimizer_state".to_string(),
                    format: "test-checkpoint".to_string(),
                    abi_major: 2,
                    abi_min_minor: 2,
                    binding: HpoStudyBinding {
                        controller_id: context.study.controller_id.clone(),
                        study_id: context.study.study_id.clone(),
                        search_space_fingerprint: context
                            .study
                            .search_space
                            .fingerprint()
                            .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))?,
                        optimizer_fingerprint: "optimizer:test".to_string(),
                    },
                    backend_abi: context.study.backend_abi.clone(),
                    payload_sha256: format!("{:x}", Sha256::digest(&payload)),
                    opaque_payload: payload,
                },
            }))
        }
    }

    impl RuntimeTunerSession for HpoTestSession {
        fn trial_history_len(&self) -> Result<u32> {
            Ok(self.history_len)
        }

        fn ask(&mut self) -> Result<Option<RuntimeHpoProposal>> {
            self.trace.lock().unwrap().push("ask".to_string());
            let proposal = self.proposals.pop();
            if proposal.is_some() {
                self.history_len += 1;
            }
            Ok(proposal)
        }

        fn report_intermediate(
            &mut self,
            intermediate: RuntimeHpoIntermediate,
        ) -> Result<RuntimeHpoIntermediateOutcome> {
            assert!(intermediate.score.is_finite());
            let should_prune = self.prune_at == Some((intermediate.trial_id, intermediate.step));
            self.trace.lock().unwrap().push(format!(
                "intermediate:{}:{}",
                intermediate.trial_id, intermediate.step
            ));
            self.intermediates
                .entry(intermediate.trial_id)
                .or_default()
                .push(crate::hpo::HpoIntermediate {
                    sequence: i64::from(intermediate.step) + 1,
                    step: intermediate.step,
                    score: intermediate.score,
                    should_prune,
                });
            if should_prune {
                self.pruned.insert(intermediate.trial_id);
                Ok(RuntimeHpoIntermediateOutcome::Pruned)
            } else {
                Ok(RuntimeHpoIntermediateOutcome::Continue)
            }
        }

        fn tell(&mut self, trial_id: i64, terminal: RuntimeHpoTerminal) -> Result<()> {
            assert!(trial_id > 0);
            match terminal {
                RuntimeHpoTerminal::Completed { score } if score.is_finite() => {
                    self.trace.lock().unwrap().push("tell".to_string());
                    self.completed.insert(trial_id, score);
                }
                RuntimeHpoTerminal::Failed { failure } => {
                    self.trace.lock().unwrap().push("tell_failed".to_string());
                    self.failed.insert(trial_id, failure);
                }
                other => {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "test HPO session received unsupported terminal state {other:?}"
                    )));
                }
            }
            Ok(())
        }

        fn checkpoint(&self) -> Result<HpoCheckpointArtifact> {
            self.trace.lock().unwrap().push("checkpoint".to_string());
            Ok(self.checkpoint.clone())
        }

        fn incumbent(
            &self,
            variants: &BTreeMap<i64, VariantId>,
        ) -> Result<Option<RuntimeHpoIncumbent>> {
            let Some((&trial_id, &score)) = self
                .completed
                .iter()
                .min_by(|left, right| left.1.total_cmp(right.1).then_with(|| left.0.cmp(right.0)))
            else {
                return Ok(None);
            };
            Ok(Some(RuntimeHpoIncumbent {
                trial_id,
                score,
                metric: self.metric.name().to_string(),
                direction: self.direction,
                variant_id: variants.get(&trial_id).cloned().unwrap(),
            }))
        }

        fn terminal_trial_snapshots(
            &self,
            variants: &BTreeMap<i64, VariantId>,
        ) -> Result<Vec<RuntimeHpoTerminalSnapshot>> {
            if self.completed.is_empty() {
                return Err(DagMlError::RuntimeValidation(
                    "test HPO session has no completed trial".to_string(),
                ));
            }
            let completed = &self.completed;
            let failed = &self.failed;
            Ok((1..=i64::from(self.history_len))
                .map(|id| {
                    let score = completed.get(&id).copied();
                    let is_completed = score.is_some();
                    let pruned = self.pruned.contains(&id);
                    let failure = failed
                        .get(&id)
                        .map(|failure| crate::hpo::HpoFailure {
                            code: failure.code.clone(),
                            message: failure.message.clone(),
                            retryable: failure.retryable,
                        })
                        .or_else(|| {
                            (!is_completed && !pruned).then(|| crate::hpo::HpoFailure {
                                code: "RESTORED_TEST_FAILURE".to_string(),
                                message: "synthetic restored terminal".to_string(),
                                retryable: false,
                            })
                        });
                    RuntimeHpoTerminalSnapshot {
                        trial: crate::hpo::HpoTrial {
                            id,
                            ask_sequence: id,
                            terminal_sequence: Some(id),
                            parameters: BTreeMap::new(),
                            parameter_order: Vec::new(),
                            status: if is_completed {
                                crate::hpo::HpoTrialStatus::Completed
                            } else if pruned {
                                crate::hpo::HpoTrialStatus::Pruned
                            } else {
                                crate::hpo::HpoTrialStatus::Failed
                            },
                            score,
                            rung: 0,
                            duration: 0.0,
                            intermediates: self.intermediates.get(&id).cloned().unwrap_or_default(),
                            failure,
                        },
                        variant_id: variants.get(&id).cloned(),
                    }
                })
                .collect())
        }
    }

    fn node(id: &str, kind: NodeKind, outputs: Vec<PortSpec>) -> NodeSpec {
        NodeSpec {
            id: NodeId::new(id).unwrap(),
            kind,
            operator: None,
            params: BTreeMap::new(),
            ports: PortSchema {
                inputs: Vec::new(),
                outputs,
            },
            metadata: BTreeMap::new(),
            seed_label: None,
        }
    }

    fn prediction_port(name: &str) -> PortSpec {
        PortSpec {
            name: name.to_string(),
            kind: PortKind::Prediction,
            representation: None,
            cardinality: crate::graph::PortCardinality::One,
            unit_level: None,
            alignment_key: None,
            target_level: None,
            description: String::new(),
        }
    }

    fn manifest(id: &str, kind: NodeKind) -> ControllerManifest {
        ControllerManifest {
            controller_id: ControllerId::new(id).unwrap(),
            controller_version: "test".to_string(),
            operator_kind: kind,
            priority: 0,
            supported_phases: BTreeSet::from([Phase::FitCv]),
            input_ports: Vec::new(),
            output_ports: Vec::new(),
            data_requirements: None,
            capabilities: BTreeSet::from([
                ControllerCapability::Deterministic,
                ControllerCapability::EmitsPredictions,
            ]),
            operator_selectors: Vec::new(),
            terminal_procedures: Default::default(),
            terminal_procedure_roles: Default::default(),
            fit_scope: ControllerFitScope::FoldTrain,
            rng_policy: RngPolicy::UsesCoreSeed,
            artifact_policy: ArtifactPolicy::Serializable,
        }
    }

    #[test]
    fn hpo_campaign_invokes_registered_session_and_routes_oof_feedback() {
        let target = NodeId::new("model:score").unwrap();
        let graph = GraphSpec {
            id: "graph:hpo.scheduler".to_string(),
            interface: GraphInterface::default(),
            nodes: vec![node(
                "model:score",
                NodeKind::Model,
                vec![PortSpec {
                    name: "prediction".to_string(),
                    kind: PortKind::Prediction,
                    representation: None,
                    cardinality: crate::graph::PortCardinality::One,
                    unit_level: None,
                    alignment_key: None,
                    target_level: None,
                    description: String::new(),
                }],
            )],
            edges: Vec::new(),
            search_space_fingerprint: None,
            metadata: BTreeMap::new(),
        };
        let fold_set = FoldSet {
            id: "folds:hpo".to_string(),
            sample_ids: vec![
                SampleId::new("sample:one").unwrap(),
                SampleId::new("sample:two").unwrap(),
            ],
            folds: vec![
                FoldAssignment {
                    fold_id: FoldId::new("fold:0").unwrap(),
                    train_sample_ids: vec![SampleId::new("sample:two").unwrap()],
                    validation_sample_ids: vec![SampleId::new("sample:one").unwrap()],
                    metadata: BTreeMap::new(),
                },
                FoldAssignment {
                    fold_id: FoldId::new("fold:1").unwrap(),
                    train_sample_ids: vec![SampleId::new("sample:one").unwrap()],
                    validation_sample_ids: vec![SampleId::new("sample:two").unwrap()],
                    metadata: BTreeMap::new(),
                },
            ],
            sample_groups: BTreeMap::new(),
            partition_mode: FoldPartitionMode::Partition,
            train_exclusion: FoldTrainExclusion::Relations,
            target_missing_sample_ids: Vec::new(),
        };
        let mut registry = ControllerRegistry::new();
        registry
            .register(manifest("controller:model", NodeKind::Model))
            .unwrap();
        let plan = build_execution_plan(
            "plan:hpo.scheduler",
            graph,
            CampaignSpec {
                inner_cv: None,
                id: "campaign:hpo.scheduler".to_string(),
                root_seed: Some(13),
                leakage_policy: Default::default(),
                aggregation_policy: Default::default(),
                split_invocation: Some(SplitInvocation {
                    split_record: None,
                    refit_scope: Default::default(),
                    id: "split:hpo".to_string(),
                    controller_id: None,
                    leakage_policy: Default::default(),
                    params: BTreeMap::new(),
                    fold_set: Some(fold_set),
                }),
                generation: Default::default(),
                shape_plans: BTreeMap::new(),
                data_bindings: BTreeMap::new(),
                branch_view_plans: Vec::new(),
                metadata: BTreeMap::new(),
            },
            &registry,
        )
        .unwrap();
        let trace = Arc::new(Mutex::new(Vec::new()));
        let mut controllers = RuntimeControllerRegistry::new();
        controllers
            .register(Box::new(HpoTestTuner {
                id: ControllerId::new("controller:tuner").unwrap(),
                trace: Arc::clone(&trace),
                history_len: 0,
                proposal_count: 1,
                prune_at: None,
            }))
            .unwrap();
        controllers
            .register(Box::new(HpoTestModel {
                id: ControllerId::new("controller:model").unwrap(),
                trace: Arc::clone(&trace),
                fail_variant: None,
                score_by_trial: false,
            }))
            .unwrap();
        let hpo = RuntimeHpoExecutionContext {
            proposal_namespace: None,
            portable_profile: None,
            operation_id: "hpo:test".to_string(),
            controller_id: ControllerId::new("controller:tuner").unwrap(),
            target_node_id: target.clone(),
            base_variant: plan.variants[0].clone(),
            trial_budget_total: 1,
            study: HpoStudyConfig {
                controller_id: "controller:tuner".to_string(),
                study_id: "study:hpo.scheduler".to_string(),
                backend_abi: "test-abi".to_string(),
                search_space: HpoSearchSpace {
                    parameters: vec![HpoParameter::Int {
                        name: "n_components".to_string(),
                        low: 1,
                        high: 1,
                        step: 1,
                        log: false,
                    }],
                },
                optimizer: HpoOptimizerConfig {
                    sampler: HpoSampler::Random,
                    pruner: HpoPruner::None,
                    direction: HpoDirection::Minimize,
                    metric: HpoMetric::Rmse,
                    seed: 13,
                    n_startup_trials: 1,
                    max_resource: 0,
                    reduction_factor: 1,
                },
            },
            parameter_paths: BTreeMap::from([(
                "n_components".to_string(),
                "n_components".to_string(),
            )]),
            resume_checkpoint: None,
            resume_variants: BTreeMap::new(),
            resume_terminal_trials: Vec::new(),
            selection: RuntimeHpoSelectionTarget {
                producer_node: target,
                producer_port: "prediction".to_string(),
                metric: RegressionMetricKind::Rmse,
                direction: HpoDirection::Minimize,
            },
            provenance: RuntimeHpoProvenance {
                graph_fingerprint: plan.graph_fingerprint.clone(),
                campaign_fingerprint: plan.campaign_fingerprint.clone(),
                controller_fingerprint: plan.controller_fingerprint.clone(),
                data_identities_fingerprint: "identity:test".to_string(),
                fold_set_fingerprint: plan
                    .fold_set
                    .as_ref()
                    .map(stable_json_fingerprint)
                    .transpose()
                    .unwrap(),
                training_influence_fingerprint: "influence:test".to_string(),
                relation_fingerprint: "relation:test".to_string(),
            },
        };
        let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
        let ctx = RunContext::new(RunId::new("run:hpo.scheduler").unwrap(), Some(13));

        let result = SequentialScheduler
            .execute_hpo_campaign(&plan, &controllers, &provider, &ctx, &hpo)
            .unwrap();

        assert_eq!(result.operation_id, "hpo:test");
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.checkpoint.completed_proposals.len(), 1);
        assert_eq!(result.checkpoint.completed_reports.len(), 1);
        assert_eq!(result.candidates[0].lineage.len(), 2);
        assert_eq!(result.incumbent.variant_id, plan.variants[0].variant_id);
        let mut selected_ctx = RunContext::new(RunId::new("run:hpo.scheduler").unwrap(), Some(13));
        selected_ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let selected_results = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut selected_ctx,
                Phase::FitCv,
            )
            .unwrap();
        assert_eq!(selected_results.len(), 2);
        assert_eq!(selected_ctx.lineage.len(), 2);
        assert_eq!(
            trace.lock().unwrap().as_slice(),
            [
                "session_factory",
                "ask",
                "model_cv",
                "intermediate:1:0",
                "model_cv",
                "intermediate:1:1",
                "tell",
                "checkpoint",
                "model_cv",
                "model_cv"
            ]
        );

        // A native prune decision after the first validation fold must stop
        // the candidate before the second fold is materialized.  The prior
        // completed trial remains the native incumbent and the pruned trial
        // never enters report-grade candidate evidence.
        let prune_trace = Arc::new(Mutex::new(Vec::new()));
        let mut prune_controllers = RuntimeControllerRegistry::new();
        prune_controllers
            .register(Box::new(HpoTestTuner {
                id: ControllerId::new("controller:tuner").unwrap(),
                trace: Arc::clone(&prune_trace),
                history_len: 0,
                proposal_count: 2,
                prune_at: Some((2, 0)),
            }))
            .unwrap();
        prune_controllers
            .register(Box::new(HpoTestModel {
                id: ControllerId::new("controller:model").unwrap(),
                trace: Arc::clone(&prune_trace),
                fail_variant: None,
                score_by_trial: false,
            }))
            .unwrap();
        let mut pruning_hpo = hpo.clone();
        pruning_hpo.trial_budget_total = 2;
        let pruned = SequentialScheduler
            .execute_hpo_campaign(
                &plan,
                &prune_controllers,
                &provider,
                &RunContext::new(RunId::new("run:hpo.pruned").unwrap(), Some(13)),
                &pruning_hpo,
            )
            .unwrap();
        assert_eq!(pruned.candidates.len(), 1);
        assert_eq!(pruned.checkpoint.completed_proposals.len(), 1);
        assert_eq!(pruned.checkpoint.completed_reports.len(), 1);
        assert_eq!(pruned.incumbent.trial_id, 1);
        assert_eq!(
            pruned
                .terminal_trials
                .iter()
                .map(|entry| (entry.trial.id, entry.trial.status))
                .collect::<Vec<_>>(),
            vec![
                (1, crate::hpo::HpoTrialStatus::Completed),
                (2, crate::hpo::HpoTrialStatus::Pruned),
            ]
        );
        assert_eq!(
            prune_trace
                .lock()
                .unwrap()
                .iter()
                .filter(|event| event.as_str() == "model_cv")
                .count(),
            3,
            "the pruned second trial must execute one fold, not both"
        );

        // A controller/data failure after ask is terminalized as FAILED in
        // the native session.  It contributes neither candidate evidence nor
        // completed checkpoint entries, and no later fold/opaque output
        // handle from that variant can be scheduled.
        let failed_trace = Arc::new(Mutex::new(Vec::new()));
        let mut failed_controllers = RuntimeControllerRegistry::new();
        failed_controllers
            .register(Box::new(HpoTestTuner {
                id: ControllerId::new("controller:tuner").unwrap(),
                trace: Arc::clone(&failed_trace),
                history_len: 0,
                proposal_count: 2,
                prune_at: None,
            }))
            .unwrap();
        failed_controllers
            .register(Box::new(HpoTestModel {
                id: ControllerId::new("controller:model").unwrap(),
                trace: Arc::clone(&failed_trace),
                fail_variant: Some(VariantId::new("hpo:trial:2").unwrap()),
                score_by_trial: false,
            }))
            .unwrap();
        let failed = SequentialScheduler
            .execute_hpo_campaign(
                &plan,
                &failed_controllers,
                &provider,
                &RunContext::new(RunId::new("run:hpo.failed").unwrap(), Some(13)),
                &pruning_hpo,
            )
            .unwrap();
        assert_eq!(failed.candidates.len(), 1);
        assert_eq!(
            failed.candidates[0]
                .validation_predictions
                .predictions
                .len(),
            2
        );
        assert_eq!(failed.checkpoint.completed_proposals.len(), 1);
        assert_eq!(failed.checkpoint.completed_reports.len(), 1);
        assert_eq!(
            failed
                .terminal_trials
                .iter()
                .map(|entry| (entry.trial.id, entry.trial.status))
                .collect::<Vec<_>>(),
            vec![
                (1, crate::hpo::HpoTrialStatus::Completed),
                (2, crate::hpo::HpoTrialStatus::Failed),
            ]
        );
        let failed_trial = &failed.terminal_trials[1].trial;
        assert_eq!(
            failed_trial.failure.as_ref().unwrap().code,
            "DAGML_CV_ERROR"
        );
        assert!(failed_trial.intermediates.is_empty());
        assert_eq!(
            failed_trace
                .lock()
                .unwrap()
                .iter()
                .filter(|event| event.as_str() == "model_cv")
                .count(),
            3,
            "the failed second trial must not schedule another fold or output handle"
        );
        assert!(failed_trace
            .lock()
            .unwrap()
            .iter()
            .any(|event| event == "tell_failed"));

        // Each fold validates one row, so its R2 is undefined. A pruner would compare it. Without
        // a pruner the trials are compared by the R2 of both folds together.
        let r2_trace = Arc::new(Mutex::new(Vec::new()));
        let mut r2_controllers = RuntimeControllerRegistry::new();
        r2_controllers
            .register(Box::new(HpoTestTuner {
                id: ControllerId::new("controller:tuner").unwrap(),
                trace: Arc::clone(&r2_trace),
                history_len: 0,
                proposal_count: 1,
                prune_at: None,
            }))
            .unwrap();
        r2_controllers
            .register(Box::new(HpoTestModel {
                id: ControllerId::new("controller:model").unwrap(),
                trace: Arc::clone(&r2_trace),
                fail_variant: None,
                score_by_trial: false,
            }))
            .unwrap();
        let mut r2_hpo = hpo.clone();
        r2_hpo.selection.metric = RegressionMetricKind::R2;
        r2_hpo.selection.direction = HpoDirection::Maximize;
        r2_hpo.study.optimizer.metric = HpoMetric::R2;
        r2_hpo.study.optimizer.direction = HpoDirection::Maximize;
        r2_hpo.study.optimizer.pruner = HpoPruner::Median;
        let error = SequentialScheduler
            .execute_hpo_campaign(&plan, &r2_controllers, &provider, &ctx, &r2_hpo)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("validation fold `fold:0`, which has 1 row"),
            "{error}"
        );
        assert!(r2_trace.lock().unwrap().is_empty());
        r2_hpo.study.optimizer.pruner = HpoPruner::None;
        let pooled = SequentialScheduler
            .execute_hpo_campaign(&plan, &r2_controllers, &provider, &ctx, &r2_hpo)
            .unwrap();
        assert_eq!(pooled.incumbent.score, 1.0);
        assert_eq!(
            r2_trace.lock().unwrap().as_slice(),
            [
                "session_factory",
                "ask",
                "model_cv",
                "model_cv",
                "tell",
                "checkpoint"
            ]
        );

        // A resampled fold set has no stable resource meaning across steps:
        // refuse it before the session factory, model or intermediate path.
        let mut resampled_plan = plan.clone();
        resampled_plan.fold_set.as_mut().unwrap().partition_mode = FoldPartitionMode::Resampled;
        resampled_plan
            .campaign
            .split_invocation
            .as_mut()
            .unwrap()
            .fold_set = resampled_plan.fold_set.clone();
        resampled_plan.campaign_fingerprint =
            stable_json_fingerprint(&resampled_plan.campaign).unwrap();
        let mut resampled_hpo = hpo.clone();
        resampled_hpo.provenance.campaign_fingerprint = resampled_plan.campaign_fingerprint.clone();
        resampled_hpo.provenance.fold_set_fingerprint =
            Some(stable_json_fingerprint(resampled_plan.fold_set.as_ref().unwrap()).unwrap());
        let trace_len_before = trace.lock().unwrap().len();
        let error = SequentialScheduler
            .execute_hpo_campaign(
                &resampled_plan,
                &controllers,
                &provider,
                &ctx,
                &resampled_hpo,
            )
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("requires FoldPartitionMode::Partition"));
        assert_eq!(trace.lock().unwrap().len(), trace_len_before);

        // An empty fold topology is rejected by plan validation even earlier,
        // with the same zero-session/zero-model/zero-intermediate guarantee.
        let mut empty_plan = plan.clone();
        empty_plan.fold_set.as_mut().unwrap().folds.clear();
        empty_plan
            .campaign
            .split_invocation
            .as_mut()
            .unwrap()
            .fold_set = empty_plan.fold_set.clone();
        empty_plan.campaign_fingerprint = stable_json_fingerprint(&empty_plan.campaign).unwrap();
        let trace_len_before = trace.lock().unwrap().len();
        let error = SequentialScheduler
            .execute_hpo_campaign(&empty_plan, &controllers, &provider, &ctx, &hpo)
            .unwrap_err();
        assert!(error.to_string().contains("fold set contains no folds"));
        assert_eq!(trace.lock().unwrap().len(), trace_len_before);

        // Refuse a no-CV topology before the tuner session is constructed:
        // a final aggregate is not a substitute for real fold progression.
        let mut no_fold_plan = plan.clone();
        no_fold_plan.fold_set = None;
        no_fold_plan
            .campaign
            .split_invocation
            .as_mut()
            .unwrap()
            .fold_set = None;
        no_fold_plan.campaign_fingerprint =
            stable_json_fingerprint(&no_fold_plan.campaign).unwrap();
        let mut no_fold_hpo = hpo.clone();
        no_fold_hpo.provenance.campaign_fingerprint = no_fold_plan.campaign_fingerprint.clone();
        no_fold_hpo.provenance.fold_set_fingerprint = None;
        let trace_len_before = trace.lock().unwrap().len();
        let error = SequentialScheduler
            .execute_hpo_campaign(&no_fold_plan, &controllers, &provider, &ctx, &no_fold_hpo)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("requires an explicit validated fold set"));
        assert_eq!(trace.lock().unwrap().len(), trace_len_before);

        // Nested stacking has inner and outer fold identities. Until the HPO
        // contract can bind one exact report-grade outer resource sequence,
        // it too must be refused before any native handle is constructed.
        let samples = (1..=6)
            .map(|index| SampleId::new(format!("nested:{index}")).unwrap())
            .collect::<Vec<_>>();
        let outer_folds = KFoldSpec {
            n_splits: 3,
            shuffle: false,
            seed: Some(7),
        }
        .split("folds:hpo.nested", &samples)
        .unwrap();
        let base_a = NodeId::new("model:nested.base.a").unwrap();
        let base_b = NodeId::new("model:nested.base.b").unwrap();
        let meta = NodeId::new("model:nested.meta").unwrap();
        let mut meta_node = NodeSpec {
            id: meta.clone(),
            kind: NodeKind::Model,
            operator: None,
            params: BTreeMap::new(),
            ports: PortSchema {
                inputs: vec![prediction_port("a"), prediction_port("b")],
                outputs: vec![prediction_port("prediction")],
            },
            metadata: BTreeMap::new(),
            seed_label: None,
        };
        meta_node.metadata.insert(
            NESTED_STACKING_EXECUTION_METADATA_KEY.to_string(),
            serde_json::json!(NESTED_STACKING_EXECUTION_V1),
        );
        let nested_graph = GraphSpec {
            id: "graph:hpo.nested".to_string(),
            interface: GraphInterface::default(),
            nodes: vec![
                node(
                    base_a.as_str(),
                    NodeKind::Model,
                    vec![prediction_port("prediction")],
                ),
                node(
                    base_b.as_str(),
                    NodeKind::Model,
                    vec![prediction_port("prediction")],
                ),
                meta_node,
            ],
            edges: vec![
                EdgeSpec {
                    source: PortRef {
                        node_id: base_a,
                        port_name: "prediction".to_string(),
                    },
                    target: PortRef {
                        node_id: meta.clone(),
                        port_name: "a".to_string(),
                    },
                    contract: EdgeContract {
                        requires_oof: true,
                        requires_fold_alignment: true,
                        ..EdgeContract::new(PortKind::Prediction, None)
                    },
                },
                EdgeSpec {
                    source: PortRef {
                        node_id: base_b,
                        port_name: "prediction".to_string(),
                    },
                    target: PortRef {
                        node_id: meta.clone(),
                        port_name: "b".to_string(),
                    },
                    contract: EdgeContract {
                        requires_oof: true,
                        requires_fold_alignment: true,
                        ..EdgeContract::new(PortKind::Prediction, None)
                    },
                },
            ],
            search_space_fingerprint: None,
            metadata: BTreeMap::new(),
        };
        let mut nested_campaign = plan.campaign.clone();
        nested_campaign.id = "campaign:hpo.nested".to_string();
        nested_campaign.inner_cv = Some(NestedCvSpec::KFold(KFoldSpec {
            n_splits: 2,
            shuffle: false,
            seed: Some(11),
        }));
        nested_campaign.split_invocation.as_mut().unwrap().fold_set = Some(outer_folds);
        let mut nested_registry = ControllerRegistry::new();
        let mut nested_model_manifest = manifest("controller:model", NodeKind::Model);
        nested_model_manifest
            .capabilities
            .insert(ControllerCapability::ConsumesOofPredictions);
        nested_registry.register(nested_model_manifest).unwrap();
        let nested_plan = build_execution_plan(
            "plan:hpo.nested",
            nested_graph,
            nested_campaign,
            &nested_registry,
        )
        .unwrap();
        let mut nested_hpo = hpo.clone();
        nested_hpo.target_node_id = meta.clone();
        nested_hpo.base_variant = nested_plan.variants[0].clone();
        nested_hpo.selection.producer_node = meta;
        nested_hpo.provenance.graph_fingerprint = nested_plan.graph_fingerprint.clone();
        nested_hpo.provenance.campaign_fingerprint = nested_plan.campaign_fingerprint.clone();
        nested_hpo.provenance.controller_fingerprint = nested_plan.controller_fingerprint.clone();
        nested_hpo.provenance.fold_set_fingerprint = nested_plan
            .fold_set
            .as_ref()
            .map(stable_json_fingerprint)
            .transpose()
            .unwrap();
        let trace_len_before = trace.lock().unwrap().len();
        let error = SequentialScheduler
            .execute_hpo_campaign(&nested_plan, &controllers, &provider, &ctx, &nested_hpo)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("does not support nested-stacking FIT_CV"));
        assert_eq!(trace.lock().unwrap().len(), trace_len_before);

        // The native study may restore failed/pruned history that has no
        // completed proposal evidence. Its local count, not the coordinator's
        // persisted completed list, determines the remaining global budget.
        let resumed_trace = Arc::new(Mutex::new(Vec::new()));
        let mut resumed_controllers = RuntimeControllerRegistry::new();
        resumed_controllers
            .register(Box::new(HpoTestTuner {
                id: ControllerId::new("controller:tuner").unwrap(),
                trace: Arc::clone(&resumed_trace),
                history_len: 2,
                proposal_count: 2,
                prune_at: None,
            }))
            .unwrap();
        resumed_controllers
            .register(Box::new(HpoTestModel {
                id: ControllerId::new("controller:model").unwrap(),
                trace: Arc::clone(&resumed_trace),
                fail_variant: None,
                score_by_trial: false,
            }))
            .unwrap();
        let mut resumed_hpo = hpo.clone();
        resumed_hpo.trial_budget_total = 4;
        let resumed_ctx = RunContext::new(RunId::new("run:hpo.resumed").unwrap(), Some(13));
        let resumed = SequentialScheduler
            .execute_hpo_campaign(
                &plan,
                &resumed_controllers,
                &provider,
                &resumed_ctx,
                &resumed_hpo,
            )
            .unwrap();
        assert_eq!(resumed.candidates.len(), 2);
        assert_eq!(resumed.checkpoint.trial_history_len, 4);
        assert_eq!(
            resumed_trace
                .lock()
                .unwrap()
                .iter()
                .filter(|event| event.as_str() == "ask")
                .count(),
            2
        );

        let mut over_budget_controllers = RuntimeControllerRegistry::new();
        over_budget_controllers
            .register(Box::new(HpoTestTuner {
                id: ControllerId::new("controller:tuner").unwrap(),
                trace: Arc::new(Mutex::new(Vec::new())),
                history_len: 5,
                proposal_count: 0,
                prune_at: None,
            }))
            .unwrap();
        let error = SequentialScheduler
            .execute_hpo_campaign(
                &plan,
                &over_budget_controllers,
                &provider,
                &resumed_ctx,
                &resumed_hpo,
            )
            .unwrap_err();
        assert!(error.to_string().contains("exceeds total trial budget"));
    }
}

pub(crate) fn attach_coordinator_input_lineage(
    result: &mut NodeResult,
    plan: &ExecutionPlan,
    node_id: &NodeId,
    upstream_lineage: &BTreeMap<NodeId, LineageId>,
) -> Result<()> {
    let inferred = inferred_input_lineage_for_node(plan, node_id, upstream_lineage);
    if result.lineage.input_lineage.is_empty() {
        result.lineage.input_lineage = inferred;
        return Ok(());
    }

    let declared = result
        .lineage
        .input_lineage
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    if declared != inferred {
        return Err(DagMlError::RuntimeValidation(format!(
            "lineage for node `{}` declared input lineage {:?}, expected {:?}",
            result.node_id, declared, inferred
        )));
    }
    result.lineage.input_lineage = declared;
    Ok(())
}

/// The meta invocation in a nested-stacking FIT_CV scope consumes parent-bound
/// *inner* OOF blocks, not the outer blocks emitted immediately before it. The
/// ordinary per-scope lineage map cannot represent those records because every
/// inner fold ran in its own prior scope. Reconstruct the exact dependency set
/// from scheduler-owned nested evidence and attach it before recording the
/// meta result.
fn attach_nested_stacking_input_lineage(
    result: &mut NodeResult,
    plan: &ExecutionPlan,
    task: &NodeTask,
    ctx: &RunContext,
    nested: &NestedStackingInput<'_>,
) -> Result<()> {
    if task.phase != Phase::FitCv || task.node_plan.node_id != *nested.meta_node_id {
        return Ok(());
    }
    let inner_fold_ids = nested
        .inner
        .inner_fold_set
        .folds
        .iter()
        .map(|fold| fold.fold_id.clone())
        .collect::<BTreeSet<_>>();
    let source_nodes = incoming_oof_edges(plan, &task.node_plan)?
        .into_iter()
        .map(|edge| edge.source.node_id.clone())
        .collect::<BTreeSet<_>>();
    let expected = source_nodes
        .iter()
        .flat_map(|node_id| {
            inner_fold_ids
                .iter()
                .cloned()
                .map(move |fold_id| (node_id.clone(), fold_id))
        })
        .collect::<BTreeSet<_>>();
    let mut actual = BTreeMap::new();
    for record in ctx.lineage.records().filter(|record| {
        record.phase == Phase::FitCv
            && record.variant_id == task.variant_id
            && source_nodes.contains(&record.node_id)
            && record
                .fold_id
                .as_ref()
                .is_some_and(|fold_id| inner_fold_ids.contains(fold_id))
    }) {
        let fold_id = record
            .fold_id
            .clone()
            .expect("inner-fold predicate requires a fold id");
        if actual
            .insert((record.node_id.clone(), fold_id), record.record_id.clone())
            .is_some()
        {
            return Err(DagMlError::RuntimeValidation(
                "nested stacking meta input lineage contains duplicate inner-fold evidence"
                    .to_string(),
            ));
        }
    }
    if actual.keys().cloned().collect::<BTreeSet<_>>() != expected {
        return Err(DagMlError::RuntimeValidation(
            "nested stacking meta input lineage does not exactly cover inner OOF evidence"
                .to_string(),
        ));
    }
    let inferred = actual.into_values().collect::<Vec<_>>();
    if result.lineage.input_lineage.is_empty() {
        result.lineage.input_lineage = inferred;
        return Ok(());
    }
    let declared = result
        .lineage
        .input_lineage
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    if declared != inferred.iter().cloned().collect::<BTreeSet<_>>() {
        return Err(DagMlError::RuntimeValidation(format!(
            "nested stacking meta lineage for node `{}` does not match inner OOF evidence",
            task.node_plan.node_id
        )));
    }
    result.lineage.input_lineage = inferred;
    Ok(())
}

pub(crate) fn inferred_input_lineage_for_node(
    plan: &ExecutionPlan,
    node_id: &NodeId,
    upstream_lineage: &BTreeMap<NodeId, LineageId>,
) -> Vec<LineageId> {
    plan.graph_plan
        .graph
        .edges
        .iter()
        .filter(|edge| &edge.target.node_id == node_id && edge.contract.propagates_lineage)
        .filter_map(|edge| upstream_lineage.get(&edge.source.node_id).cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}
fn data_output_scope_key(
    node_id: &NodeId,
    scope: &PhaseScope,
    resources: &PhaseScopeResources<'_>,
    plan: &ExecutionPlan,
) -> DataOutputScopeKey {
    let fold_set_id = resources
        .fold_set_override
        .or(plan.fold_set.as_ref())
        .map(|fold_set| fold_set.id.clone())
        .unwrap_or_default();
    (
        node_id.clone(),
        scope.phase,
        scope.variant_id.clone(),
        scope.fold_id.clone(),
        fold_set_id,
    )
}

/// Admit a FoldSet against relations that may describe a wider cohort, as
/// for a nested or derived FoldSet: only the records of its own universe
/// take part.
pub(crate) fn admit_scoped_fold_set(
    relations: &crate::SampleRelationSet,
    folds: &FoldSet,
    policies: &[&crate::LeakageUnitPolicy],
) -> Result<()> {
    let universe = folds.sample_ids.iter();
    let scoped = relations.of_samples(universe.chain(&folds.target_missing_sample_ids));
    crate::admit_fold_set(folds, Some(&scoped), policies)
}

/// Admit the plan FoldSet once at a FIT_CV entry, before any data is
/// materialized, against every relation set the plan's bindings resolve.
pub(crate) fn admit_plan_fold_set(
    plan: &ExecutionPlan,
    data_provider: &dyn RuntimeDataProvider,
) -> Result<()> {
    let Some(folds) = plan.fold_set.as_ref() else {
        return Ok(());
    };
    let policies = plan.campaign.leakage_policies();
    let resources = PhaseScopeResources {
        data_provider: Some(data_provider),
        ..Default::default()
    };
    let mut relation_sets = Vec::new();
    for node_plan in plan.node_plans.values() {
        let procedure_role_ports = procedure_role_ports_for_node(plan, node_plan)?;
        if let Some(relations) =
            coordinator_relations_for_node_excluding(node_plan, &resources, &procedure_role_ports)?
        {
            if !relation_sets.contains(&relations) {
                relation_sets.push(relations);
            }
        }
    }
    if relation_sets.is_empty() {
        return crate::admit_fold_set(folds, None, &policies);
    }
    relation_sets
        .iter()
        .try_for_each(|relations| admit_scoped_fold_set(relations, folds, &policies))
}

pub(crate) fn collect_input_handles(
    plan: &ExecutionPlan,
    node_plan: &NodePlan,
    output_handles: &BTreeMap<NodeId, BTreeMap<String, HandleRef>>,
    output_data_views: &BTreeMap<NodeId, BTreeMap<String, DataProviderViewSpec>>,
    resources: &PhaseScopeResources<'_>,
    ctx: &RunContext,
    scope: &PhaseScope,
) -> Result<CollectedInputs> {
    let mut inputs = BTreeMap::new();
    let mut data_views = BTreeMap::new();
    let mut data_view_receipts = BTreeMap::new();
    let mut prediction_inputs = BTreeMap::new();
    let training_oof_edges = incoming_training_oof_edges(plan, node_plan, scope)?;
    // An OOF edge replaces exactly one raw producer port. Do not hide sibling
    // outputs from the same producer: a meta-node may legally consume both an
    // OOF prediction port and an auxiliary non-OOF port. PREDICT has no
    // Validation-OOF input, but its raw prediction port must still be masked so
    // only the explicit `:predict` off-fold input reaches the controller.
    let masked_oof_source_ports = if scope.phase == Phase::Predict {
        incoming_oof_edges(plan, node_plan)?
    } else {
        training_oof_edges.clone()
    }
    .into_iter()
    .map(|edge| (edge.source.node_id.clone(), edge.source.port_name.clone()))
    .collect::<BTreeSet<_>>();
    let bound_data_inputs = node_plan
        .data_bindings
        .iter()
        .map(|binding| binding.input_name.clone())
        .collect::<BTreeSet<_>>();
    // Only forward upstream handles for ports this node DECLARES an edge to.
    // A controller must never see a handle outside its declared port contract,
    // so a sibling consumer of the same producer cannot expose extra ports here.
    let declared_source_ports = plan
        .graph_plan
        .graph
        .edges
        .iter()
        .filter(|edge| edge.target.node_id == node_plan.node_id)
        .map(|edge| (edge.source.node_id.clone(), edge.source.port_name.clone()))
        .collect::<BTreeSet<_>>();
    for upstream in &node_plan.input_nodes {
        if let Some(handles) = output_handles.get(upstream) {
            for (port, handle) in handles {
                if !declared_source_ports.contains(&(upstream.clone(), port.clone())) {
                    continue;
                }
                if masked_oof_source_ports.contains(&(upstream.clone(), port.clone())) {
                    continue;
                }
                inputs.insert(format!("{upstream}.{port}"), handle.clone());
            }
        }
    }
    for edge in plan
        .graph_plan
        .graph
        .edges
        .iter()
        .filter(|edge| edge.target.node_id == node_plan.node_id)
        .filter(|edge| edge.contract.kind == PortKind::Data && !edge.contract.requires_oof)
    {
        if bound_data_inputs.contains(&edge.target.port_name) {
            continue;
        }
        let Some(handles) = output_handles.get(&edge.source.node_id) else {
            continue;
        };
        let Some(handle) = handles.get(&edge.source.port_name) else {
            continue;
        };
        let key = data_view_key(&edge.target.port_name);
        if inputs.insert(key.clone(), handle.clone()).is_some() {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` received duplicate data edge input `{key}`",
                node_plan.node_id
            )));
        }
        if let Some(source_views) = output_data_views.get(&edge.source.node_id) {
            for surface in OutputView::ALL {
                if let Some(view) = source_views.get(&surface.key(&edge.source.port_name)) {
                    let target = surface.key(&key);
                    if data_views.insert(target.clone(), view.clone()).is_some() {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "node `{}` received duplicate data edge view `{target}`",
                            node_plan.node_id
                        )));
                    }
                }
            }
        }
    }
    for edge in training_oof_edges {
        let key = format!("{}.{}", edge.source.node_id, edge.source.port_name);
        let Some(input) = collect_oof_prediction_input(plan, edge, ctx, scope, resources)? else {
            return Ok(CollectedInputs {
                handles: BTreeMap::new(),
                data_views: BTreeMap::new(),
                data_view_receipts: BTreeMap::new(),
                prediction_inputs: BTreeMap::new(),
                skip_node: true,
            });
        };
        if inputs.insert(key.clone(), input.handle).is_some() {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` received duplicate OOF prediction input `{key}`",
                node_plan.node_id
            )));
        }
        if prediction_inputs.insert(key.clone(), input.spec).is_some() {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` received duplicate OOF prediction spec `{key}`",
                node_plan.node_id
            )));
        }
    }
    // An explicitly marked FIT_CV consumer may also evaluate its already-fitted
    // learner on the current fold's external Test cohort. The `:test` inputs
    // remain separate from the unsuffixed Validation OOF fit inputs.
    let node_metadata = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == node_plan.node_id)
        .map(|node| &node.metadata);
    let opaque_named_inputs = node_metadata.is_some_and(crate::dsl::has_opaque_named_inputs);
    let cv_test_capture = scope.phase == Phase::FitCv
        && node_metadata.is_some_and(|metadata| {
            metadata.get("stacking_fold_test_capture") == Some(&serde_json::Value::Bool(true))
        });
    if cv_test_capture {
        for edge in incoming_oof_edges(plan, node_plan)? {
            let Some(input) =
                collect_available_off_fold_prediction_input(plan, edge, ctx, scope, resources)?
            else {
                continue;
            };
            let key = format!("{}.{}:test", edge.source.node_id, edge.source.port_name);
            if inputs.insert(key.clone(), input.handle).is_some()
                || prediction_inputs.insert(key.clone(), input.spec).is_some()
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received duplicate CV fold Test input `{key}`",
                    node_plan.node_id
                )));
            }
        }
    }
    // REFIT / PREDICT: deliver each base producer's off-fold (test / predict)
    // predictions to the stacking meta-node as a SEPARATE prediction input (suffixed
    // `:test` / `:predict`) so the host meta-model predicts from them. The FIT_CV
    // Validation-OOF input above is the meta-features the meta-model trains on; this
    // off-fold input is used ONLY for REFIT/PREDICT scoring/prediction, never FIT_CV
    // training — keeping the leakage invariant intact.
    if matches!(scope.phase, Phase::Refit | Phase::Predict) {
        let off_fold_suffix = scope.phase.as_str().to_ascii_lowercase();
        for edge in incoming_oof_edges(plan, node_plan)? {
            let Some(input) =
                collect_available_off_fold_prediction_input(plan, edge, ctx, scope, resources)?
            else {
                continue;
            };
            let key = format!(
                "{}.{}:{off_fold_suffix}",
                edge.source.node_id, edge.source.port_name
            );
            if inputs.insert(key.clone(), input.handle).is_some() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received duplicate off-fold prediction input `{key}`",
                    node_plan.node_id
                )));
            }
            if prediction_inputs.insert(key.clone(), input.spec).is_some() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received duplicate off-fold prediction spec `{key}`",
                    node_plan.node_id
                )));
            }
        }
    }
    if !node_plan.data_bindings.is_empty() && resources.data_provider.is_none() {
        return Err(DagMlError::RuntimeValidation(format!(
            "node `{}` requires {} data binding(s) but no runtime data provider is registered",
            node_plan.node_id,
            node_plan.data_bindings.len()
        )));
    }
    if let Some(data_provider) = resources.data_provider {
        let generated_views_enabled = data_provider.generated_views_enabled();
        let fitting_opaque =
            opaque_named_inputs && matches!(scope.phase, Phase::FitCv | Phase::Refit);
        if fitting_opaque && !generated_views_enabled {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` opaque named fitting requires a scoped view provider",
                node_plan.node_id
            )));
        }
        // Samples excluded from training (sample-local) are relevant only to
        // fitting scopes. A top-level PREDICT must not even resolve the CV
        // relation authority: its separately attested cohort below owns the
        // complete identity universe for that read.
        let procedure_role_ports = procedure_role_ports_for_node(plan, node_plan)?;
        let coordinator_relations = if scope.phase == Phase::Predict {
            None
        } else {
            coordinator_relations_for_node_excluding(node_plan, resources, &procedure_role_ports)?
        };
        let excluded_samples = coordinator_relations
            .as_ref()
            .map(|relations| relations.excluded_sample_ids())
            .unwrap_or_default();
        let scope_fold_set = resources.fold_set_override.or(plan.fold_set.as_ref());
        // The plan FoldSet is admitted once at the FIT_CV campaign entry;
        // nested and per-scope inner FoldSets are derived here.
        if let (Some(relations), Some(folds)) = (&coordinator_relations, scope_fold_set) {
            let policies = plan.campaign.leakage_policies();
            if resources.fold_set_override.is_some() {
                admit_scoped_fold_set(relations, folds, &policies)?;
            }
            if !resources.suppress_inner_cv {
                if let Some(inner) =
                    inner_fold_set_for_scope(&plan.campaign, scope_fold_set, node_plan, scope)?
                {
                    admit_scoped_fold_set(relations, &inner, &policies)?;
                }
            }
        }
        if fitting_opaque {
            let mut target_identity = None;
            for binding in &node_plan.data_bindings {
                let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
                let identity = data_provider.training_data_identity(binding)?.ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "opaque named fitting requires a complete target-bound data identity for `{key}`"
                    ))
                })?;
                identity.validate()?;
                if identity.requirement_key != key
                    || identity.schema_fingerprint != binding.schema_fingerprint
                    || identity.plan_fingerprint != binding.plan_fingerprint
                    || Some(&identity.relation_fingerprint) != binding.relation_fingerprint.as_ref()
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "opaque named fitting data identity for `{key}` does not match its binding"
                    )));
                }
                if target_identity
                    .as_ref()
                    .is_some_and(|previous| previous != &identity.target_content_fingerprint)
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "opaque named fitting input `{key}` disagrees with the cohort target content fingerprint"
                    )));
                }
                target_identity = Some(identity.target_content_fingerprint);
            }
        }
        for binding in &node_plan.data_bindings {
            if procedure_role_ports.contains(&binding.input_name) {
                // A chart procedure role port reads its own explicitly bound
                // reference rows, the same in REFIT and PREDICT: it is never a
                // predict cohort, a fold view or a training read of the plan.
                if !matches!(scope.phase, Phase::Refit | Phase::Predict) || scope_fold_set.is_some()
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` procedure role input `{}` is served only in a no-fold REFIT or PREDICT",
                        node_plan.node_id, binding.input_name
                    )));
                }
                let reference_ids = data_provider.refit_sample_ids(binding)?.ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "node `{}` procedure role input `{}` has no explicitly ordered reference rows",
                        node_plan.node_id, binding.input_name
                    ))
                })?;
                let materialized = data_provider.materialize(&DataMaterializationRequest {
                    run_id: ctx.run_id.clone(),
                    node_id: node_plan.node_id.clone(),
                    input_name: binding.input_name.clone(),
                    phase: scope.phase,
                    variant_id: scope.variant_id.clone(),
                    fold_id: scope.fold_id.clone(),
                    binding: binding.clone(),
                    predict_cohort: None,
                })?;
                let mut view = data_view_for_partition(
                    binding,
                    None,
                    scope,
                    DataRequestPartition::FullTrain,
                    None,
                    DataViewRole::NonFit,
                    &BTreeSet::new(),
                )?;
                view.sample_ids = Some(reference_ids);
                view.validate()?;
                let key = data_view_key(&binding.input_name);
                let attested = make_data_view_handle(
                    data_provider,
                    ctx,
                    node_plan,
                    scope,
                    binding,
                    DataViewHandleInput {
                        data_handle: &materialized,
                        view: &view,
                        predict_cohort: None,
                    },
                )?;
                if data_views.insert(key.clone(), view).is_some()
                    || inputs.insert(key.clone(), attested.handle).is_some()
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received duplicate data input `{key}`",
                        node_plan.node_id
                    )));
                }
                if let Some(receipt) = attested.receipt {
                    data_view_receipts.insert(key, receipt);
                }
                continue;
            }
            let refit_test_view =
                scope.phase == Phase::Refit && binding.view_policy.include_refit_test_view;
            // Resolve the no-fold REFIT universe once. Reusing these exact IDs
            // for both disjointness and the fit view prevents a mutable provider
            // from changing the training set between validation and execution.
            let refit_train_ids = if scope.phase == Phase::Refit && scope_fold_set.is_none() {
                data_provider.refit_sample_ids(binding)?
            } else {
                None
            };
            let predict_cohort = if scope.phase == Phase::Predict {
                data_provider.predict_cohort(binding, scope.phase)?
            } else if scope.phase == Phase::FitCv
                || (scope.phase == Phase::Refit && generated_views_enabled)
                || refit_test_view
            {
                data_provider.cv_test_cohort(binding)?
            } else {
                None
            };
            // Every supplied external-test cohort is scored: it may never carry a declared
            // target-missing sample, whichever view path materializes it.
            if let (Some(cohort), Some(fold_set)) =
                (predict_cohort.as_ref(), plan.fold_set.as_ref())
            {
                cohort.refuse_target_missing(fold_set)?;
            }
            if (generated_views_enabled && matches!(scope.phase, Phase::FitCv | Phase::Refit))
                || refit_test_view
            {
                if let Some(cohort) = predict_cohort.as_ref() {
                    if cohort.role != crate::data::PredictCohortRole::ExternalTest {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "node `{}` received a non-external-test cohort in {:?}",
                            node_plan.node_id, scope.phase
                        )));
                    }
                    if let Some(fold_set) = scope_fold_set {
                        cohort.validate_against_cv_fold_set(fold_set)?;
                    } else if scope.phase == Phase::Refit {
                        // A REFIT-only package has no CV fold set. Its explicit
                        // training IDs are the corresponding disjointness authority.
                        let train_ids = refit_train_ids.as_ref().ok_or_else(|| {
                            DagMlError::RuntimeValidation(format!(
                                "node `{}` cannot materialize an external-test view in REFIT without attested training IDs",
                                node_plan.node_id
                            ))
                        })?;
                        if train_ids.is_empty() {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "node `{}` cannot materialize an external-test view in REFIT with empty training IDs",
                                node_plan.node_id
                            )));
                        }
                        let training = train_ids.iter().collect::<BTreeSet<_>>();
                        if cohort
                            .physical_sample_ids
                            .iter()
                            .chain(&cohort.origin_sample_ids)
                            .any(|id| training.contains(id))
                        {
                            return Err(DagMlError::RuntimeValidation(format!(
                                "node `{}` external-test cohort overlaps REFIT training IDs",
                                node_plan.node_id
                            )));
                        }
                    } else {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "node `{}` cannot materialize an external-test view in {:?} without an effective CV fold set",
                            node_plan.node_id, scope.phase
                        )));
                    }
                    let relations = coordinator_relations.as_ref().ok_or_else(|| {
                        DagMlError::RuntimeValidation(format!(
                            "node `{}` cannot materialize an external-test view in {:?} without CV coordinator relations",
                            node_plan.node_id, scope.phase
                        ))
                    })?;
                    cohort.validate_against_cv_relations(relations)?;
                }
            }
            // FIT_CV and REFIT keep their ordinary training materialization. The separately
            // attested external test cohort is materialized only for a companion non-fit view.
            let primary_cohort = (scope.phase == Phase::Predict)
                .then(|| predict_cohort.clone())
                .flatten();
            let materialized = data_provider.materialize(&DataMaterializationRequest {
                run_id: ctx.run_id.clone(),
                node_id: node_plan.node_id.clone(),
                input_name: binding.input_name.clone(),
                phase: scope.phase,
                variant_id: scope.variant_id.clone(),
                fold_id: scope.fold_id.clone(),
                binding: binding.clone(),
                predict_cohort: primary_cohort.clone(),
            })?;
            let branch_view_for_node = branch_view_from_node_metadata(plan, &node_plan.node_id)?;
            let mut view = data_view_for_scope(
                binding,
                scope_fold_set,
                scope,
                branch_view_for_node.as_ref(),
                &excluded_samples,
            )?;
            // The other REFIT scopes narrow the training universe, a holdout to
            // the training rows of its fold, in that fold's order (as FIT_CV
            // and the REFIT OOF readers see them).
            if view.partition == DataRequestPartition::FullTrain
                && resources.fold_set_override.is_none()
                && plan
                    .campaign
                    .split_invocation
                    .as_ref()
                    .is_some_and(|split| split.refit_scope != crate::plan::RefitScope::FullTrain)
            {
                if let (Some(refit), Some(ids)) =
                    (plan.refit_sample_ids(), view.sample_ids.as_mut())
                {
                    let kept = ids.drain(..).collect::<BTreeSet<_>>();
                    ids.extend(refit.iter().filter(|id| kept.contains(*id)).cloned());
                }
            }
            if scope.phase == Phase::FitCv
                && binding.view_policy.include_augmented_cv_train_predictions
            {
                let relations = coordinator_relations.as_ref().ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "node `{}` requires coordinator relations for augmented CV train predictions",
                        node_plan.node_id
                    ))
                })?;
                validate_cv_augmented_train_prediction_view(&view, relations)?;
            }
            if scope.phase == Phase::Refit
                && scope_fold_set.is_none()
                && view.partition == DataRequestPartition::FullTrain
                && view.sample_ids.is_none()
            {
                view.sample_ids = refit_train_ids;
                if !view.include_excluded {
                    if let Some(sample_ids) = view.sample_ids.as_mut() {
                        sample_ids.retain(|sample_id| !excluded_samples.contains(sample_id));
                    }
                }
                view.validate()?;
            }
            if let Some(cohort) = primary_cohort.as_ref() {
                bind_predict_cohort_to_view(&mut view, cohort)?;
            }
            let key = data_view_key(&binding.input_name);
            let attested = make_data_view_handle(
                data_provider,
                ctx,
                node_plan,
                scope,
                binding,
                DataViewHandleInput {
                    data_handle: &materialized,
                    view: &view,
                    predict_cohort: primary_cohort.as_ref(),
                },
            )?;
            if data_views.insert(key.clone(), view).is_some() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received duplicate data view `{key}`",
                    node_plan.node_id
                )));
            }
            if inputs.insert(key.clone(), attested.handle).is_some() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received duplicate data input `{key}`",
                    node_plan.node_id
                )));
            }
            let generated_view = attested.receipt.is_some();
            if matches!(scope.phase, Phase::FitCv | Phase::Refit)
                && generated_view != generated_views_enabled
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` generated-view capability and receipt disagree",
                    node_plan.node_id
                )));
            }
            if let Some(receipt) = attested.receipt {
                data_view_receipts.insert(key.clone(), receipt);
            }

            // FIT_CV already exposes the test companion to existing hosts.
            // REFIT supplies one separately attested external-test view for
            // generated buffers or an explicit static-host opt-in. The primary
            // fit materialization and receipt requirements remain unchanged.
            if scope.phase == Phase::FitCv
                || (scope.phase == Phase::Refit && generated_view)
                || refit_test_view
            {
                if let Some(cohort) = predict_cohort.as_ref() {
                    let test_materialized =
                        data_provider.materialize(&DataMaterializationRequest {
                            run_id: ctx.run_id.clone(),
                            node_id: node_plan.node_id.clone(),
                            input_name: binding.input_name.clone(),
                            phase: scope.phase,
                            variant_id: scope.variant_id.clone(),
                            fold_id: scope.fold_id.clone(),
                            binding: binding.clone(),
                            predict_cohort: Some(cohort.clone()),
                        })?;
                    let mut test_view = data_view_for_partition(
                        binding,
                        scope_fold_set,
                        scope,
                        DataRequestPartition::Predict,
                        branch_view_for_node.as_ref(),
                        DataViewRole::NonFit,
                        &excluded_samples,
                    )?;
                    test_view.include_augmented = false;
                    bind_predict_cohort_to_view(&mut test_view, cohort)?;
                    let test_key = format!("{key}:test");
                    let attested = make_data_view_handle(
                        data_provider,
                        ctx,
                        node_plan,
                        scope,
                        binding,
                        DataViewHandleInput {
                            data_handle: &test_materialized,
                            view: &test_view,
                            predict_cohort: Some(cohort),
                        },
                    )?;
                    data_views.insert(test_key.clone(), test_view);
                    inputs.insert(test_key.clone(), attested.handle);
                    if let Some(receipt) = attested.receipt {
                        data_view_receipts.insert(test_key, receipt);
                    }
                }
            }

            if let Some(validation_view) = validation_data_view_for_scope(
                binding,
                scope_fold_set,
                scope,
                branch_view_for_node.as_ref(),
                &excluded_samples,
            )? {
                let validation_key = format!("{key}:validation");
                let attested = make_data_view_handle(
                    data_provider,
                    ctx,
                    node_plan,
                    scope,
                    binding,
                    DataViewHandleInput {
                        data_handle: &materialized,
                        view: &validation_view,
                        predict_cohort: None,
                    },
                )?;
                if data_views
                    .insert(validation_key.clone(), validation_view)
                    .is_some()
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received duplicate validation data view `{validation_key}`",
                        node_plan.node_id
                    )));
                }
                if inputs
                    .insert(validation_key.clone(), attested.handle)
                    .is_some()
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received duplicate validation data input `{validation_key}`",
                        node_plan.node_id
                    )));
                }
                if let Some(receipt) = attested.receipt {
                    data_view_receipts.insert(validation_key, receipt);
                }
            }
        }
        if opaque_named_inputs {
            if let Err(error) =
                validate_opaque_named_views(node_plan, &data_views, &data_view_receipts)
            {
                for key in node_plan.data_bindings.iter().flat_map(|binding| {
                    let key = data_view_key(&binding.input_name);
                    [format!("{key}:validation"), format!("{key}:test"), key]
                }) {
                    if let Some(handle) = inputs.get(&key) {
                        let _ = data_provider.discard_view(handle);
                    }
                }
                return Err(error);
            }
        }
        // Whatever provider served them, reference rows are never procedure
        // rows, and row-paired role rows are exactly the procedure rows.
        if let Err(error) = procedure_paired_ports_for_node(plan, node_plan).and_then(|paired| {
            validate_procedure_reference_views(
                node_plan,
                &procedure_role_ports,
                &paired,
                &data_views,
            )
        }) {
            for handle in inputs.values() {
                let _ = data_provider.discard_view(handle);
            }
            return Err(error);
        }
    }
    Ok(CollectedInputs {
        handles: inputs,
        data_views,
        data_view_receipts,
        prediction_inputs,
        skip_node: false,
    })
}
fn validate_opaque_named_views(
    node_plan: &NodePlan,
    views: &BTreeMap<String, DataProviderViewSpec>,
    receipts: &BTreeMap<String, DataViewReceipt>,
) -> Result<()> {
    for suffix in ["", ":validation", ":test"] {
        let mut reference = None;
        let mut present = 0;
        for binding in &node_plan.data_bindings {
            let key = format!("{}{suffix}", data_view_key(&binding.input_name));
            let view = views.get(&key);
            if let Some(view) = view {
                present += 1;
                if receipts
                    .get(&key)
                    .map(|receipt| receipt.schema_fingerprint.as_str())
                    != Some(binding.schema_fingerprint.as_str())
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` opaque named view `{key}` requires a receipt with its bound schema fingerprint",
                        node_plan.node_id
                    )));
                }
                // Compare scheduler-selected scope identity, independent of source layout.
                let identity = (view.partition, &view.sample_ids);
                if *reference.get_or_insert(identity) != identity {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` opaque named view `{key}` has a different ordered sample scope",
                        node_plan.node_id
                    )));
                }
            }
        }
        if (suffix.is_empty() || present > 0) && present != node_plan.data_bindings.len() {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` opaque named inputs must supply the same view roles",
                node_plan.node_id
            )));
        }
    }
    Ok(())
}

pub(crate) fn preload_replay_prediction_cache_store(
    bundle: &ExecutionBundle,
    prediction_cache_store: Option<&dyn RuntimePredictionCacheStore>,
    ctx: &mut RunContext,
) -> Result<()> {
    if bundle.prediction_requirements.is_empty() {
        return Ok(());
    }
    let store = prediction_cache_store.ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "bundle `{}` cannot preload OOF prediction caches without a prediction cache store",
            bundle.bundle_id
        ))
    })?;
    if !ctx.prediction_store.blocks().is_empty() {
        return Err(DagMlError::RuntimeValidation(format!(
            "bundle `{}` cannot preload OOF prediction caches into a non-empty prediction store",
            bundle.bundle_id
        )));
    }
    let contracts = replay_prediction_cache_contracts(bundle)?;
    for contract in contracts.values() {
        if contract.requirement.prediction_level == PredictionLevel::Sample {
            let blocks = store.load_blocks(&contract.cache.requirement_key)?;
            if blocks.iter().any(|block| {
                block.producer_node != contract.requirement.producer_node
                    || block.partition != contract.requirement.partition
            }) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "prediction cache store returned blocks outside requirement `{}`",
                    contract.cache.requirement_key
                )));
            }
            let mut payload = build_prediction_cache_payload(&contract.requirement, &blocks)?;
            payload.cache_namespace_fingerprints =
                contract.cache.cache_namespace_fingerprints.clone();
            validate_prediction_cache_payload_matches_record(&payload, &contract.cache)?;
            for block in &payload.blocks {
                ctx.prediction_store.append(block.clone())?;
            }
        } else {
            let blocks = store.load_aggregated_blocks(&contract.cache.requirement_key)?;
            if blocks.iter().any(|block| {
                block.producer_node != contract.requirement.producer_node
                    || block.partition != contract.requirement.partition
                    || block.level != contract.requirement.prediction_level
            }) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "prediction cache store returned aggregated blocks outside requirement `{}`",
                    contract.cache.requirement_key
                )));
            }
            let mut payload =
                build_aggregated_prediction_cache_payload(&contract.requirement, &blocks)?;
            payload.cache_namespace_fingerprints =
                contract.cache.cache_namespace_fingerprints.clone();
            validate_prediction_cache_payload_matches_record(&payload, &contract.cache)?;
        }
    }
    Ok(())
}

pub(crate) fn replay_prediction_cache_contracts(
    bundle: &ExecutionBundle,
) -> Result<BTreeMap<String, ReplayPredictionCacheContract>> {
    bundle.validate()?;
    let requirements = bundle
        .prediction_requirements
        .iter()
        .map(|requirement| (requirement.key(), requirement))
        .collect::<BTreeMap<_, _>>();
    let mut contracts = BTreeMap::new();
    for cache in &bundle.prediction_caches {
        let requirement = requirements.get(&cache.requirement_key).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "prediction cache `{}` references unknown prediction requirement `{}`",
                cache.cache_id, cache.requirement_key
            ))
        })?;
        contracts.insert(
            cache.requirement_key.clone(),
            ReplayPredictionCacheContract {
                requirement: (*requirement).clone(),
                cache: cache.clone(),
            },
        );
    }
    Ok(contracts)
}

pub(crate) fn materialize_replay_artifact_handles(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
    phase: Phase,
    artifact_store: &dyn RuntimeArtifactStore,
    run_id: &RunId,
) -> Result<MaterializedReplayArtifacts> {
    let mut materialized = MaterializedReplayArtifacts::default();
    for artifact in &bundle.refit_artifacts {
        artifact.validate()?;
        let node_plan = plan.node_plans.get(&artifact.node_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "bundle `{}` artifact references unknown node `{}`",
                bundle.bundle_id, artifact.node_id
            ))
        })?;
        if !node_plan.supported_phases.contains(&phase) {
            return Err(DagMlError::RuntimeValidation(format!(
                "bundle `{}` artifact node `{}` does not support replay phase {:?}",
                bundle.bundle_id, artifact.node_id, phase
            )));
        }
        let handle = artifact_store.materialize(&ArtifactMaterializationRequest {
            run_id: run_id.clone(),
            bundle_id: bundle.bundle_id.clone(),
            node_id: artifact.node_id.clone(),
            phase,
            variant_id: bundle.selected_variant_id.clone(),
            controller_id: artifact.controller_id.clone(),
            artifact: artifact.artifact.clone(),
            params_fingerprint: artifact.params_fingerprint.clone(),
            training_loss_fingerprint: artifact.training_loss_fingerprint.clone(),
        })?;
        if !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact) {
            return Err(DagMlError::RuntimeValidation(format!(
                "artifact `{}` materialized as unsupported handle kind {:?}",
                artifact.artifact.id, handle.kind
            )));
        }
        if handle.owner_controller != artifact.controller_id {
            return Err(DagMlError::RuntimeValidation(format!(
                "artifact `{}` handle owner `{}` does not match controller `{}`",
                artifact.artifact.id, handle.owner_controller, artifact.controller_id
            )));
        }
        let key = refit_artifact_input_key(&artifact.artifact.id);
        let NodeArtifacts { handles, inputs } = match &artifact.fold_id {
            None => &mut materialized.refitted,
            Some(fold) => materialized.folds.entry(fold.clone()).or_default(),
        };
        if handles
            .entry(artifact.node_id.clone())
            .or_default()
            .insert(key.clone(), handle)
            .is_some()
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "duplicate replay artifact input `{key}` for node `{}`",
                artifact.node_id
            )));
        }
        if inputs
            .entry(artifact.node_id.clone())
            .or_default()
            .insert(key.clone(), ArtifactInputSpec::from_refit_record(artifact)?)
            .is_some()
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "duplicate replay artifact metadata `{key}` for node `{}`",
                artifact.node_id
            )));
        }
    }
    Ok(materialized)
}

pub(crate) fn derive_task_seed(
    root_seed: Option<u64>,
    variant_id: Option<&VariantId>,
    fold_id: Option<&FoldId>,
    node_plan: &NodePlan,
    phase: Phase,
) -> Option<u64> {
    root_seed.map(|root| {
        let mut context = SeedContext::root(root);
        if let Some(variant_id) = variant_id {
            context = context.child(format!("variant:{variant_id}"));
        }
        if let Some(fold_id) = fold_id {
            context = context.child(format!("fold:{fold_id}"));
        }
        context
            .child(format!("node:{}", node_plan.node_id))
            .child(format!("phase:{phase:?}"))
            .derive_u64("task")
    })
}

/// Refuses a procedure role view that shares a sample with any other data
/// view of the node: a reference population is never pooled with the rows it
/// scores.
fn validate_procedure_reference_views(
    node_plan: &NodePlan,
    role_ports: &BTreeSet<String>,
    paired_ports: &BTreeSet<String>,
    data_views: &BTreeMap<String, DataProviderViewSpec>,
) -> Result<()> {
    if role_ports.is_empty() {
        return Ok(());
    }
    let role_keys = role_ports
        .iter()
        .map(|port| data_view_key(port))
        .collect::<BTreeSet<_>>();
    let procedure_rows = data_views
        .iter()
        .filter(|(key, _)| !role_keys.contains(*key))
        .flat_map(|(_, view)| view.sample_ids.iter().flatten())
        .collect::<BTreeSet<_>>();
    let paired_keys = paired_ports
        .iter()
        .map(|port| data_view_key(port))
        .collect::<BTreeSet<_>>();
    for key in &role_keys {
        let rows = data_views
            .get(key)
            .and_then(|view| view.sample_ids.as_ref());
        if paired_keys.contains(key) {
            // Row-paired values of exactly the procedure rows, in order.
            let paired = data_views
                .iter()
                .filter(|(other, _)| !role_keys.contains(*other))
                .all(|(_, view)| view.sample_ids.is_some() && view.sample_ids.as_ref() == rows);
            if rows.is_none() || !paired {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` row-paired procedure role input `{key}` must hold exactly the procedure rows, in order",
                    node_plan.node_id
                )));
            }
            continue;
        }
        if rows.is_some_and(|rows| rows.iter().any(|sample| procedure_rows.contains(sample))) {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` procedure role input `{key}` shares a sample with the procedure rows; \
                 a reference is never pooled with them",
                node_plan.node_id
            )));
        }
    }
    Ok(())
}

/// Data input ports of a chart node that hold a row-paired procedure role.
/// Every other node has none.
fn procedure_paired_ports_for_node(
    plan: &ExecutionPlan,
    node_plan: &NodePlan,
) -> Result<BTreeSet<String>> {
    match plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == node_plan.node_id)
    {
        Some(node) if node.kind == crate::graph::NodeKind::Chart => {
            crate::terminal_procedure::chart_procedure_paired_ports(node)
        }
        _ => Ok(BTreeSet::new()),
    }
}

/// Data input ports of a chart node that hold a procedure role. Every other
/// node has none.
pub(crate) fn procedure_role_ports_for_node(
    plan: &ExecutionPlan,
    node_plan: &NodePlan,
) -> Result<BTreeSet<String>> {
    match plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == node_plan.node_id)
    {
        Some(node) if node.kind == crate::graph::NodeKind::Chart => {
            crate::terminal_procedure::chart_procedure_role_ports(node)
        }
        _ => Ok(BTreeSet::new()),
    }
}
