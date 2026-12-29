/// One candidate that a browser may evaluate in an isolated Web Worker.
/// The worker receives a complete candidate plan, never an unbound parameter
/// map; the coordinator retains the checkpoint and orders terminalization.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoWorkerTask {
    pub trial_index: u32,
    pub phase_index: Option<u32>,
    pub params: BTreeMap<String, serde_json::Value>,
    pub candidate_plan: ExecutionPlan,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoWorkerWindow {
    pub window_id: String,
    pub checkpoint: HostHpoCheckpoint,
    pub tasks: Vec<HostHpoWorkerTask>,
    pub exhausted: bool,
}

fn host_hpo_worker_candidate_plan(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    checkpoint: &HostHpoCheckpoint,
    trial_index: u32,
    params: &BTreeMap<String, serde_json::Value>,
) -> Result<ExecutionPlan> {
    host_hpo_candidate_plan(
        plan,
        request,
        trial_index,
        params,
        &checkpoint.binding.objective_fingerprint,
        None,
    )
}

pub(super) fn host_hpo_candidate_plan(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    trial_index: u32,
    params: &BTreeMap<String, serde_json::Value>,
    objective_fingerprint: &str,
    previous: Option<ExecutionPlan>,
) -> Result<ExecutionPlan> {
    let param_overrides = request.parameter_overrides(params)?;
    // Only the host_hpo choice changes between trials on the same graph.
    let new_graph = previous.is_none() || request.structural_catalogue.is_some();
    let (mut candidate_plan, base, value) = match &request.structural_catalogue {
        Some(catalogue) => {
            let recipe = catalogue.recipe(params)?;
            let value = serde_json::json!({"trial_index": trial_index,
                "recipe_id": recipe.recipe_id,
                "catalogue_fingerprint": catalogue.catalogue_fingerprint,
                "objective_fingerprint": objective_fingerprint});
            (catalogue.candidate_plan(plan, params)?, &recipe.variant, value)
        }
        None => {
            let value = serde_json::json!({"trial_index": trial_index,
                "objective_fingerprint": objective_fingerprint});
            (previous.unwrap_or_else(|| plan.clone()), &plan.variants[0], value)
        }
    };
    let variant = &mut candidate_plan.variants[0];
    variant.variant_id = VariantId::new(format!("host_hpo:trial:{trial_index:010}"))?;
    variant.choices.insert(
        "host_hpo".into(),
        GenerationChoice {
            label: format!("trial:{trial_index}"),
            value,
            param_overrides,
            active_subsequence: None,
        },
    );
    candidate_plan.sign_trial(base)?;
    if new_graph {
        crate::class_vocabulary::validate_class_vocabulary_plan(&candidate_plan)?;
    }
    Ok(candidate_plan)
}

fn validate_structural_worker_task(
    task: &HostHpoWorkerTask,
    request: &HostHpoSearchRequest,
) -> Result<()> {
    let Some(catalogue) = &request.structural_catalogue else {
        return Ok(());
    };
    let mut registry = crate::ControllerRegistry::new();
    for manifest in task.candidate_plan.controller_manifests.values() {
        registry.register(manifest.clone())?;
    }
    let compiled = crate::compile_pipeline_dsl_with_generation_and_controller_registry(
        &catalogue.source_dsl,
        &registry,
    )?;
    let union = crate::build_execution_plan(
        task.candidate_plan.id.clone(),
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )?;
    request.validate_parameter_bindings(&union)?;
    let expected = host_hpo_candidate_plan(
        &union,
        request,
        task.trial_index,
        &task.params,
        &host_hpo_objective_fingerprint(request)?,
        None,
    )?;
    if stable_json_fingerprint(&expected)? != stable_json_fingerprint(&task.candidate_plan)? {
        return Err(DagMlError::RuntimeValidation(
            "structural HPO worker candidate declaration/plan mismatch".into(),
        ));
    }
    Ok(())
}

/// Prepare one phase-bounded browser worker window. This is intentionally a
/// pure coordinator step: no operator callback or worker result is accepted
/// here, and existing sequential HPO remains unchanged. The window is tied
/// to the validated native checkpoint, data fingerprint, and candidate plans.
pub fn prepare_host_hpo_worker_window(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    options: &HostHpoResumeOptions,
    proposals: &mut dyn HostHpoProposalSource,
    max_workers: usize,
) -> Result<HostHpoWorkerWindow> {
    request.validate_browser_execution()?;
    plan.validate()?;
    if max_workers < 2 || request.trial_budget == 0 || request.optimizer_descriptor.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO worker windows require at least two workers, a positive budget and an optimizer descriptor".into(),
        ));
    }
    if !request.phase_trial_budgets.is_empty()
        && (request.phase_trial_budgets.contains(&0)
            || request
                .phase_trial_budgets
                .iter()
                .try_fold(0u32, |sum, count| sum.checked_add(*count))
                != Some(request.trial_budget))
    {
        return Err(DagMlError::RuntimeValidation(
            "host HPO phase budgets must be positive and sum to trial_budget".into(),
        ));
    }
    if plan.fold_set.is_none()
        || plan.variants.len() != 1
        || !plan.variants[0].choices.is_empty()
        || plan
            .node_plans
            .get(&request.target_node)
            .is_none_or(|node| node.kind != NodeKind::Model)
    {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO requires explicit folds, one concrete base variant and a model target"
                .into(),
        ));
    }
    request.validate_parameter_bindings(plan)?;
    let checkpoint = prepare_host_hpo_checkpoint(plan, request, options)?;
    let first = checkpoint.trials.len() as u32;
    let phase_index = request.phase_index(first);
    let mut tasks = Vec::new();
    let mut exhausted = false;
    for trial_index in first..request.trial_budget {
        if tasks.len() == max_workers || request.phase_index(trial_index) != phase_index {
            break;
        }
        let Some(params) = proposals.ask_in_phase(trial_index, phase_index)? else {
            exhausted = true;
            break;
        };
        let candidate_plan =
            host_hpo_worker_candidate_plan(plan, request, &checkpoint, trial_index, &params)
                .and_then(|candidate_plan| {
                    proposals.candidate_planned(trial_index, &candidate_plan)?;
                    Ok(candidate_plan)
                })
                .map_err(|error| {
                    proposals.stage_failure(
                        trial_index,
                        realization::FailureStage::CandidatePlanning,
                        error,
                    )
                })?;
        tasks.push(HostHpoWorkerTask {
            trial_index,
            phase_index,
            params,
            candidate_plan,
        });
    }
    let window_id = stable_json_fingerprint(&(
        &checkpoint.fingerprint,
        &options.data_fingerprint,
        &tasks,
        exhausted,
    ))?;
    Ok(HostHpoWorkerWindow {
        window_id,
        checkpoint,
        tasks,
        exhausted,
    })
}

/// Execute exactly one candidate within a worker-owned controller/provider
/// namespace. Core, not the optimizer or main-thread JavaScript, constructs
/// the fold reports and objective score.
pub fn evaluate_host_hpo_worker_task(
    task: &HostHpoWorkerTask,
    request: &HostHpoSearchRequest,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
) -> Result<HostHpoTrialEvidence> {
    request.validate_browser_execution()?;
    validate_structural_worker_task(task, request)?;
    task.candidate_plan.validate()?;
    let [variant] = task.candidate_plan.variants.as_slice() else {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO worker task requires exactly one candidate variant".into(),
        ));
    };
    if variant.variant_id.as_str() != format!("host_hpo:trial:{:010}", task.trial_index)
        || task.phase_index != request.phase_index(task.trial_index)
    {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO worker task trial/phase identity mismatch".into(),
        ));
    }
    let mut context = RunContext::new(
        RunId::new(format!("run:host_hpo:{}", task.trial_index))?,
        variant.seed.or(task.candidate_plan.campaign.root_seed),
    );
    context.variant_id = Some(variant.variant_id.clone());
    context.training_score_kinds = TrainingScoreKinds::searching(request.metric);
    SequentialScheduler.execute_validated_campaign_phase(
        &task.candidate_plan,
        controllers,
        provider,
        &mut context,
        Phase::FitCv,
    )?;
    context.collect_cross_fold_validation_scores_for_target(
        plan_oof_partition_mode(&task.candidate_plan),
        request.metric,
        Some(&request.target_node),
    )?;
    let scores = context
        .build_score_set(task.candidate_plan.id.clone(), None)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("browser HPO worker lost native scores".into())
        })?;
    let (score, objective_fold_scores, _) =
        host_hpo_score(&task.candidate_plan, request, &variant.variant_id, &scores)?;
    Ok(HostHpoTrialEvidence {
        trial_index: task.trial_index,
        params: task.params.clone(),
        score,
        variant_id: variant.variant_id.clone(),
        scores,
        objective_fold_scores,
        generated_view_manifest: host_hpo_provider_manifest(provider)?,
    })
}

/// One native FIT_CV fold evaluated by a candidate-local browser worker.
/// This is an intermediate score, not a terminal or aggregate OOF score.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoWorkerFoldResult {
    pub trial_index: u32,
    pub fold_index: u32,
    pub fold_id: FoldId,
    pub score: f64,
    pub scores: ScoreSet,
    pub data_fingerprint: String,
}

/// Execute one fold and return native report evidence before the next fold can
/// be scheduled. A worker never makes the pruning decision itself.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_host_hpo_worker_fold(
    task: &HostHpoWorkerTask,
    request: &HostHpoSearchRequest,
    fold_index: u32,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    data_fingerprint: &str,
) -> Result<HostHpoWorkerFoldResult> {
    request.validate_browser_execution()?;
    validate_structural_worker_task(task, request)?;
    task.candidate_plan.validate()?;
    let [variant] = task.candidate_plan.variants.as_slice() else {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO worker fold requires one candidate variant".into(),
        ));
    };
    if variant.variant_id.as_str() != format!("host_hpo:trial:{:010}", task.trial_index)
        || task.phase_index != request.phase_index(task.trial_index)
    {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO worker fold trial/phase identity mismatch".into(),
        ));
    }
    let (scores, score) = SequentialScheduler.execute_host_hpo_worker_fold(
        &task.candidate_plan,
        controllers,
        provider,
        request,
        fold_index as usize,
    )?;
    let fold_id = task
        .candidate_plan
        .fold_set
        .as_ref()
        .expect("validated FoldSet")
        .folds[fold_index as usize]
        .fold_id
        .clone();
    Ok(HostHpoWorkerFoldResult {
        trial_index: task.trial_index,
        fold_index,
        fold_id,
        score,
        scores,
        data_fingerprint: data_fingerprint.to_owned(),
    })
}

/// Reject an altered worker fold before any optimizer feedback. The evidence
/// must contain exactly the declared native target report for this fold.
pub fn validate_host_hpo_worker_fold_result(
    task: &HostHpoWorkerTask,
    request: &HostHpoSearchRequest,
    data_fingerprint: &str,
    result: &HostHpoWorkerFoldResult,
) -> Result<()> {
    let target_node = request.target_for_plan(&task.candidate_plan)?;
    let fold = task
        .candidate_plan
        .fold_set
        .as_ref()
        .and_then(|set| set.folds.get(result.fold_index as usize))
        .ok_or_else(|| DagMlError::RuntimeValidation("worker fold index is out of range".into()))?;
    if result.trial_index != task.trial_index
        || result.fold_id != fold.fold_id
        || result.data_fingerprint != data_fingerprint
        || result.scores.plan_id != task.candidate_plan.id
        || !result.score.is_finite()
        || result.scores.reports.iter().any(|report| {
            report
                .fold_id
                .as_ref()
                .is_some_and(|id| id != &fold.fold_id)
                || report
                    .variant_id
                    .as_ref()
                    .is_some_and(|id| id != &task.candidate_plan.variants[0].variant_id)
        })
    {
        return Err(DagMlError::RuntimeValidation(
            "worker fold identity, data or score provenance mismatch".into(),
        ));
    }
    result.scores.validate()?;
    let reports = result
        .scores
        .reports
        .iter()
        .filter(|report| {
            report.producer_node == *target_node
                && report_matches_statistical_policy(report, &task.candidate_plan)
                && report.partition == PredictionPartition::Validation
                && report.fold_id.as_ref() == Some(&fold.fold_id)
        })
        .collect::<Vec<_>>();
    let [report] = reports.as_slice() else {
        return Err(DagMlError::RuntimeValidation(
            "worker fold lacks exactly one native target score".into(),
        ));
    };
    if host_hpo_metric(report, request.objective_name())? != result.score {
        return Err(DagMlError::RuntimeValidation(
            "worker fold score differs from native target report".into(),
        ));
    }
    Ok(())
}

/// Validate a contiguous prefix of fold feedback and calculate the exact
/// scalar passed to the optimizer's pruning callback.
pub fn host_hpo_worker_intermediate_score(
    task: &HostHpoWorkerTask,
    request: &HostHpoSearchRequest,
    data_fingerprint: &str,
    folds: &[HostHpoWorkerFoldResult],
) -> Result<f64> {
    if folds.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "worker pruning feedback requires at least one fold".into(),
        ));
    }
    let mut scores = BTreeMap::new();
    for (index, result) in folds.iter().enumerate() {
        if result.fold_index as usize != index {
            return Err(DagMlError::RuntimeValidation(
                "worker pruning feedback has a noncontiguous fold prefix".into(),
            ));
        }
        validate_host_hpo_worker_fold_result(task, request, data_fingerprint, result)?;
        scores.insert(result.fold_id.as_str().to_owned(), result.score);
    }
    reduce_host_hpo_fold_scores(
        &scores,
        request
            .fold_score_reduction
            .unwrap_or(HostHpoFoldReduction::Best),
        request.direction,
    )
}

pub fn host_hpo_worker_pruned_evidence(
    task: &HostHpoWorkerTask,
    request: &HostHpoSearchRequest,
    data_fingerprint: &str,
    folds: &[HostHpoWorkerFoldResult],
) -> Result<HostHpoPrunedTrialEvidence> {
    host_hpo_worker_intermediate_score(task, request, data_fingerprint, folds)?;
    let mut scores = folds[0].scores.clone();
    for fold in &folds[1..] {
        scores.reports.extend(fold.scores.reports.iter().cloned());
    }
    scores.validate()?;
    Ok(HostHpoPrunedTrialEvidence {
        trial_index: task.trial_index,
        params: task.params.clone(),
        variant_id: task.candidate_plan.variants[0].variant_id.clone(),
        scores,
        intermediate_scores: folds.iter().map(|fold| fold.score).collect(),
        generated_view_manifest: None,
    })
}

/// A worker may finish in any order; the coordinator processes these keyed
/// results only after every launched candidate has terminalized.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostHpoWorkerResult {
    Complete {
        evidence: HostHpoTrialEvidence,
        data_fingerprint: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        fold_evidence: Vec<HostHpoWorkerFoldResult>,
    },
    Pruned {
        evidence: HostHpoPrunedTrialEvidence,
        data_fingerprint: String,
        fold_evidence: Vec<HostHpoWorkerFoldResult>,
    },
    Failed {
        trial_index: u32,
        error: String,
    },
}

impl HostHpoWorkerResult {
    fn trial_index(&self) -> u32 {
        match self {
            Self::Complete { evidence, .. } => evidence.trial_index,
            Self::Pruned { evidence, .. } => evidence.trial_index,
            Self::Failed { trial_index, .. } => *trial_index,
        }
    }
}

/// Validate all worker evidence, then publish terminal transitions in trial
/// order. A worker's scalar score is recomputed from its native ScoreSet; an
/// unmatched or altered candidate plan, trial ID, sample fold, or checkpoint
/// is rejected before any optimizer `tell`.
#[allow(clippy::too_many_arguments)]
pub fn complete_host_hpo_worker_window(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    options: &HostHpoResumeOptions,
    window: HostHpoWorkerWindow,
    results: Vec<HostHpoWorkerResult>,
    proposals: &mut dyn HostHpoProposalSource,
    progress: &mut dyn HostHpoProgress,
) -> Result<HostHpoSearchOutcome> {
    request.validate_browser_execution()?;
    plan.validate()?;
    let expected_checkpoint = prepare_host_hpo_checkpoint(plan, request, options)?;
    if stable_json_fingerprint(&expected_checkpoint)?
        != stable_json_fingerprint(&window.checkpoint)?
        || window.window_id
            != stable_json_fingerprint(&(
                &window.checkpoint.fingerprint,
                &options.data_fingerprint,
                &window.tasks,
                window.exhausted,
            ))?
        || results.len() != window.tasks.len()
    {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO window checkpoint, identity or result count mismatch".into(),
        ));
    }
    let first = window.checkpoint.trials.len() as u32;
    let phase = request.phase_index(first);
    for (offset, task) in window.tasks.iter().enumerate() {
        let expected = host_hpo_worker_candidate_plan(
            plan,
            request,
            &window.checkpoint,
            task.trial_index,
            &task.params,
        )?;
        if task.trial_index != first + offset as u32
            || task.phase_index != phase
            || task.phase_index != request.phase_index(task.trial_index)
            || stable_json_fingerprint(&task.candidate_plan)? != stable_json_fingerprint(&expected)?
        {
            return Err(DagMlError::RuntimeValidation(
                "browser HPO window candidate plan or phase mismatch".into(),
            ));
        }
    }
    let mut keyed = BTreeMap::new();
    for result in results {
        if keyed.insert(result.trial_index(), result).is_some() {
            return Err(DagMlError::RuntimeValidation(
                "browser HPO window has duplicate worker trial result".into(),
            ));
        }
    }
    if keyed.len() != window.tasks.len()
        || window
            .tasks
            .iter()
            .any(|task| !keyed.contains_key(&task.trial_index))
    {
        return Err(DagMlError::RuntimeValidation(
            "browser HPO window is missing a worker trial result".into(),
        ));
    }
    // Validate every worker response before mutating optimizer state.
    for task in &window.tasks {
        let target_node = request.target_for_plan(&task.candidate_plan)?;
        match keyed
            .get(&task.trial_index)
            .expect("checked result coverage")
        {
            HostHpoWorkerResult::Complete {
                evidence,
                data_fingerprint,
                fold_evidence,
            } => {
                if evidence.params != task.params
                    || evidence.variant_id != task.candidate_plan.variants[0].variant_id
                    || data_fingerprint != &options.data_fingerprint
                {
                    return Err(DagMlError::RuntimeValidation(
                        "browser HPO worker evidence proposal/variant mismatch".into(),
                    ));
                }
                host_hpo_candidate(plan, request, evidence, &window.checkpoint.binding.objective_fingerprint)?;
                if request.progressive_pruning {
                    if fold_evidence.len()
                        != plan
                            .fold_set
                            .as_ref()
                            .expect("validated FoldSet")
                            .folds
                            .len()
                    {
                        return Err(DagMlError::RuntimeValidation(
                            "completed prunable worker lacks all fold feedback".into(),
                        ));
                    }
                    host_hpo_worker_intermediate_score(
                        task,
                        request,
                        &options.data_fingerprint,
                        fold_evidence,
                    )?;
                    for fold in fold_evidence {
                        let reports = evidence
                            .scores
                            .reports
                            .iter()
                            .filter(|report| {
                                report.producer_node == *target_node
                                    && report_matches_statistical_policy(report, plan)
                                    && report.partition == PredictionPartition::Validation
                                    && report.fold_id.as_ref() == Some(&fold.fold_id)
                            })
                            .collect::<Vec<_>>();
                        let [report] = reports.as_slice() else {
                            return Err(DagMlError::RuntimeValidation(
                                "completed worker lacks a feedback fold report".into(),
                            ));
                        };
                        if host_hpo_metric(report, request.objective_name())? != fold.score {
                            return Err(DagMlError::RuntimeValidation(
                                "completed worker changed a reported fold score".into(),
                            ));
                        }
                    }
                } else if !fold_evidence.is_empty() {
                    return Err(DagMlError::RuntimeValidation(
                        "nonprunable worker unexpectedly supplied fold feedback".into(),
                    ));
                }
            }
            HostHpoWorkerResult::Pruned {
                evidence,
                data_fingerprint,
                fold_evidence,
            } => {
                if !request.progressive_pruning
                    || data_fingerprint != &options.data_fingerprint
                    || evidence.params != task.params
                    || evidence.variant_id != task.candidate_plan.variants[0].variant_id
                {
                    return Err(DagMlError::RuntimeValidation(
                        "pruned worker proposal or data identity mismatch".into(),
                    ));
                }
                let observed = host_hpo_worker_pruned_evidence(
                    task,
                    request,
                    &options.data_fingerprint,
                    fold_evidence,
                )?;
                if stable_json_fingerprint(&observed)? != stable_json_fingerprint(evidence)? {
                    return Err(DagMlError::RuntimeValidation(
                        "pruned worker terminal differs from observed fold feedback".into(),
                    ));
                }
                if evidence.intermediate_scores.is_empty()
                    || evidence.intermediate_scores.len()
                        > plan
                            .fold_set
                            .as_ref()
                            .expect("validated FoldSet")
                            .folds
                            .len()
                {
                    return Err(DagMlError::RuntimeValidation(
                        "pruned worker has an invalid fold prefix".into(),
                    ));
                }
                evidence.scores.validate()?;
                for (index, score) in evidence.intermediate_scores.iter().enumerate() {
                    let fold = &plan.fold_set.as_ref().expect("validated FoldSet").folds[index];
                    let reports = evidence
                        .scores
                        .reports
                        .iter()
                        .filter(|report| {
                            report.producer_node == *target_node
                                && report_matches_statistical_policy(report, plan)
                                && report.partition == PredictionPartition::Validation
                                && report.fold_id.as_ref() == Some(&fold.fold_id)
                        })
                        .collect::<Vec<_>>();
                    let [report] = reports.as_slice() else {
                        return Err(DagMlError::RuntimeValidation(
                            "pruned worker lacks a native fold report".into(),
                        ));
                    };
                    if host_hpo_metric(report, request.objective_name())? != *score {
                        return Err(DagMlError::RuntimeValidation(
                            "pruned worker fold feedback differs from native score".into(),
                        ));
                    }
                }
            }
            HostHpoWorkerResult::Failed { error, .. } if error.trim().is_empty() => {
                return Err(DagMlError::RuntimeValidation(
                    "browser HPO worker failure requires an error".into(),
                ));
            }
            HostHpoWorkerResult::Failed { .. } => {}
        }
    }
    let mut checkpoint = window.checkpoint;
    let mut cancel_requested = false;
    let mut failed = false;
    for task in &window.tasks {
        let result = keyed
            .remove(&task.trial_index)
            .expect("checked result coverage");
        let terminal = match &result {
            HostHpoWorkerResult::Complete { evidence, .. } => HostHpoTerminalTrial::Complete {
                evidence: evidence.clone(),
            },
            HostHpoWorkerResult::Pruned { evidence, .. } => HostHpoTerminalTrial::Pruned {
                evidence: evidence.clone(),
            },
            HostHpoWorkerResult::Failed { error, .. } => {
                failed = true;
                HostHpoTerminalTrial::Failed {
                    trial_index: task.trial_index,
                    params: task.params.clone(),
                    variant_id: task.candidate_plan.variants[0].variant_id.clone(),
                    error: error.clone(),
                    generated_view_manifest: None,
                }
            }
        };
        let status = if failed {
            HostHpoSearchStatus::Failed
        } else if task.trial_index + 1 == request.trial_budget {
            HostHpoSearchStatus::Completed
        } else {
            HostHpoSearchStatus::Running
        };
        let mut prepared = checkpoint.clone();
        prepared.trials.push(terminal);
        prepared.seal()?;
        prepare_host_hpo_checkpoint(
            plan,
            request,
            &HostHpoResumeOptions {
                data_fingerprint: options.data_fingerprint.clone(),
                checkpoint: Some(prepared.clone()),
            },
        )?;
        progress.prepare_terminal(&prepared, status)?;
        match result {
            HostHpoWorkerResult::Complete { evidence, .. } => {
                proposals.tell(task.trial_index, evidence.score)?;
            }
            HostHpoWorkerResult::Pruned { .. } => {
                proposals.pruned(task.trial_index)?;
            }
            HostHpoWorkerResult::Failed { error, .. } => {
                proposals.fail(task.trial_index, &error)?;
            }
        }
        checkpoint = prepared;
        if !progress.checkpoint(&checkpoint, status)? && status == HostHpoSearchStatus::Running {
            cancel_requested = true;
        }
    }
    let status = if failed {
        HostHpoSearchStatus::Failed
    } else if cancel_requested {
        HostHpoSearchStatus::Cancelled
    } else if window.exhausted {
        HostHpoSearchStatus::Exhausted
    } else if checkpoint.trials.len() == request.trial_budget as usize {
        HostHpoSearchStatus::Completed
    } else {
        HostHpoSearchStatus::Running
    };
    if matches!(
        status,
        HostHpoSearchStatus::Cancelled | HostHpoSearchStatus::Exhausted
    ) {
        progress.checkpoint(&checkpoint, status)?;
    }
    let trials = checkpoint
        .trials
        .iter()
        .filter_map(|trial| match trial {
            HostHpoTerminalTrial::Complete { evidence } => Some(evidence.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let pruned_trials = checkpoint
        .trials
        .iter()
        .filter_map(|trial| match trial {
            HostHpoTerminalTrial::Pruned { evidence } => Some(evidence.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let result = if trials.is_empty() {
        None
    } else {
        let candidates = trials
            .iter()
            .map(|trial| host_hpo_candidate(plan, request, trial, &checkpoint.binding.objective_fingerprint))
            .collect::<Result<Vec<_>>>()?;
        let policy = SelectionPolicy {
            requested_rank: None,
            id: "select:host_hpo".into(),
            metric: SelectionMetric {
                name: request.objective_name().into(),
                objective: request.direction,
            },
            required_metric_level: None,
            require_finite: true,
            evaluation_scope: None,
            refit_slot_plan: None,
            stacking_fit_contract: None,
            reduction_id: None,
        };
        let selected = select_candidate(&policy, &candidates)?;
        let winner = trials
            .iter()
            .find(|trial| trial.variant_id.as_str() == selected.selected_candidate_id)
            .expect("selected observed candidate");
        Some(HostHpoSearchResult {
            profile: "host_optimizer_search_v1".into(),
            portable: false,
            request_fingerprint: stable_json_fingerprint(request)?,
            graph_fingerprint: plan.graph_fingerprint.clone(),
            controller_fingerprint: plan.controller_fingerprint.clone(),
            campaign_fingerprint: stable_json_fingerprint(&plan.campaign)?,
            fold_set_fingerprint: stable_json_fingerprint(
                plan.fold_set.as_ref().expect("validated host HPO folds"),
            )?,
            selected_trial_index: winner.trial_index,
            selected_params: winner.params.clone(),
            trials,
            pruned_trials,
        })
    };
    Ok(HostHpoSearchOutcome {
        result,
        status,
        checkpoint: Some(checkpoint),
    })
}
