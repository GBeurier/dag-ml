//! In-process CV, variant selection, refit and prediction frames for host bindings.
use crate::{
    build_execution_plan, compile_operator_variant_models,
    compile_pipeline_dsl_with_generation_and_controller_registry, enumerate_operator_variants,
    fan_out_data_aware_branches, parse_pipeline_dsl_json, plan_oof_partition_mode,
    pruned_plan_for_operator_models, select_best_operator_variant_outcome_from_models,
    select_best_variant_outcome_by_cv, ControllerRegistry, DagMlError, ExecutionPlan,
    ExternalDataPlanEnvelope, InMemoryArtifactStore, OperatorVariantModel, Phase,
    RegressionMetricKind, RegressionMetricReport, RunContext, RunId, RuntimeControllerRegistry,
    RuntimeDataProvider, SequentialScheduler, TrainingResourceLimits, VariantId,
    VariantValidationPredictions,
};
use std::collections::BTreeMap;

/// The resolved REFIT target plus the non-selected variants' VALIDATION (OOF) reports, so the host
/// bundle can surface ALL variants' CV scores — not just the winner's. The winner's validation
/// reports come fresh from the real FIT_CV run, so only the LOSER variants' reports are carried here
/// (avoiding a duplicate `(node, variant, partition, fold, level)` key in the final `ScoreSet`).
#[derive(Debug)]
pub struct ResolvedRefitVariant {
    pub variant_id: VariantId,
    pub ranked_variant_ids: Vec<VariantId>,
    pub loser_validation_reports: Vec<RegressionMetricReport>,
    /// The non-selected variants' VALIDATION (OOF) PREDICTIONS, each re-tagged with its own variant
    /// id + content fingerprint, so the host can fill a LOSER variant's per-sample prediction rows
    /// (not just its scalar CV score). The WINNER's predictions come fresh from the real FIT_CV pass,
    /// so only the LOSERS' are carried here. Empty for param-variant / pinned / single-variant runs.
    pub loser_validation_predictions: Vec<VariantValidationPredictions>,
    /// `Some` only for operator-SELECT: the union plan PRUNED to the winning operator choice
    /// (merge, meta-model and inactive choices elided), on which the winner FIT_CV + REFIT must run
    /// instead of the stacking union. `None` for param-variant / pinned / single-variant runs (the
    /// union plan is the refit plan) — mirrors the CLI `ResolvedRefitVariant::pruned_plan`.
    pub pruned_plan: Option<ExecutionPlan>,
    /// The WINNER's operator-variant content fingerprint (Phase 5 `variant_label`): `Some(<sha256>)`
    /// for an operator-SELECT winner, `None` otherwise. Stamped onto the winner's fresh FIT_CV/REFIT
    /// reports so the WINNER report carries `variant_label`, not just the losers.
    pub winner_variant_label: Option<String>,
}

/// Run native OPERATOR-SELECT off the lowered operator-variant models, mirroring the CLI's
/// `resolve_operator_select`: score each choice on its PRUNED plan, return the winner together with
/// its pruned plan, the losers' OOF reports, and the winner's content fingerprint. Returns
/// `Ok(None)` when scoring is off (no host targets) so the caller falls back to the default. Keeps
/// The caller may subsequently refit several ranked candidates on their own pruned plans.
#[allow(clippy::too_many_arguments)]
fn resolve_operator_select(
    plan: &ExecutionPlan,
    operator_variant_models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: u64,
    selection_metric: RegressionMetricKind,
    runtime_controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    resource_limits: Option<&TrainingResourceLimits>,
) -> Result<Option<ResolvedRefitVariant>, DagMlError> {
    let selected = select_best_operator_variant_outcome_from_models(
        plan,
        operator_variant_models,
        run_id,
        Some(root_seed),
        selection_metric,
        |pruned_plan, ctx| {
            ctx.resource_limits = resource_limits.cloned();
            SequentialScheduler
                .execute_campaign_phase_with_data_provider(
                    pruned_plan,
                    runtime_controllers,
                    data_provider,
                    ctx,
                    Phase::FitCv,
                )
                .map(|_results| ())
        },
    )?;
    let Some(outcome) = selected else {
        return Ok(None);
    };
    let ranked_variant_ids = outcome
        .decision
        .ranked_candidates
        .iter()
        .map(|candidate| VariantId::new(candidate.candidate_id.clone()))
        .collect::<crate::Result<Vec<_>>>()?;
    let selection = outcome.selection;
    let variant_id = selection.selected_variant_id.clone();
    // The winner's content fingerprint (Phase 5) — recovered from its OWN report in the selection
    // loop (already stamped there) so the fresh winner FIT_CV/REFIT reports get the SAME label.
    let winner_variant_label = selection
        .validation_reports
        .iter()
        .find(|report| report.variant_id.as_ref() == Some(&variant_id))
        .and_then(|report| report.variant_label.clone());
    let loser_validation_reports = selection
        .validation_reports
        .into_iter()
        .filter(|report| report.variant_id.as_ref() != Some(&variant_id))
        .collect();
    // Keep only the LOSER variants' captured VALIDATION (OOF) predictions — the winner's come fresh
    // from the real FIT_CV pass below, so re-surfacing the transient ones would duplicate them.
    let loser_validation_predictions = selection
        .variant_validation_predictions
        .into_iter()
        .filter(|captured| captured.variant_id != variant_id)
        .collect();
    // Recompute the complete winning combination so FIT_CV + REFIT use all selected branches.
    let pruned_plan =
        pruned_plan_for_operator_variant(plan, operator_variant_models, &variant_id, root_seed)?;
    Ok(Some(ResolvedRefitVariant {
        ranked_variant_ids,
        variant_id,
        loser_validation_reports,
        loser_validation_predictions,
        pruned_plan: Some(pruned_plan),
        winner_variant_label,
    }))
}

/// Rebuild the PRUNED plan for a chosen operator combination by re-enumerating
/// the product deterministically, then pruning all inactive choices.
pub fn pruned_plan_for_operator_variant(
    union_plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    variant_id: &VariantId,
    root_seed: u64,
) -> Result<ExecutionPlan, DagMlError> {
    let variants = enumerate_operator_variants(models, Some(root_seed))?;
    let variant = variants
        .iter()
        .find(|variant| &variant.variant_id == variant_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "operator-SELECT winner `{variant_id}` not found in enumerated variants"
            ))
        })?;
    pruned_plan_for_operator_models(union_plan, models, variant)
}

/// Resolve the variant REFIT targets, mirroring the CLI's `resolve_refit_variant`:
///
/// * when the spec carries operator-variant models (a DSL operator generator), run native
///   OPERATOR-SELECT — each choice scored on its PRUNED plan; the winner FIT_CV + REFITs on its
///   pruned plan (winner-ONLY refit), or
/// * otherwise, a multi-variant plan runs one single-variant FIT_CV per variant and refits the best
///   by `selection_metric` (Mechanism A), or
/// * a single-variant plan refits that variant (or the default when native scoring is off).
#[allow(clippy::too_many_arguments)]
pub fn resolve_refit_variant(
    plan: &ExecutionPlan,
    operator_variant_models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: u64,
    selection_metric: RegressionMetricKind,
    runtime_controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    resource_limits: Option<&TrainingResourceLimits>,
) -> Result<ResolvedRefitVariant, DagMlError> {
    if !operator_variant_models.is_empty() {
        if let Some(resolved) = resolve_operator_select(
            plan,
            operator_variant_models,
            run_id,
            root_seed,
            selection_metric,
            runtime_controllers,
            data_provider,
            resource_limits,
        )? {
            return Ok(resolved);
        }
        // Operator scoring was off (no host targets): fall back to the union plan's default variant,
        // exactly today's behavior for unscored runs.
    }
    if plan.variants.len() > 1 {
        let selected = select_best_variant_outcome_by_cv(
            plan,
            run_id,
            Some(root_seed),
            selection_metric,
            |variant_plan, ctx| {
                ctx.resource_limits = resource_limits.cloned();
                SequentialScheduler
                    .execute_campaign_phase_with_data_provider(
                        variant_plan,
                        runtime_controllers,
                        data_provider,
                        ctx,
                        Phase::FitCv,
                    )
                    .map(|_results| ())
            },
        )?;
        if let Some(outcome) = selected {
            let selection = outcome.selection;
            let variant_id = selection.selected_variant_id.clone();
            let ranked_variant_ids = outcome
                .decision
                .ranked_candidates
                .iter()
                .map(|candidate| VariantId::new(candidate.candidate_id.clone()))
                .collect::<crate::Result<Vec<_>>>()?;
            // Keep only the LOSER variants' reports — the winner's come from the real FIT_CV run.
            let loser_validation_reports = selection
                .validation_reports
                .into_iter()
                .filter(|report| report.variant_id.as_ref() != Some(&variant_id))
                .collect();
            let loser_validation_predictions = selection
                .variant_validation_predictions
                .into_iter()
                .filter(|captured| captured.variant_id != variant_id)
                .collect();
            return Ok(ResolvedRefitVariant {
                ranked_variant_ids,
                variant_id,
                loser_validation_reports,
                loser_validation_predictions,
                pruned_plan: None,
                winner_variant_label: None,
            });
        }
    }
    let variant_id = plan
        .variants
        .first()
        .map(|variant| variant.variant_id.clone())
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("execution plan has no variants to refit".to_string())
        })?;
    Ok(ResolvedRefitVariant {
        ranked_variant_ids: Vec::new(),
        variant_id,
        loser_validation_reports: Vec::new(),
        loser_validation_predictions: Vec::new(),
        pruned_plan: None,
        winner_variant_label: None,
    })
}

/// Build the additive synthetic frames that surface one LOSER variant's captured VALIDATION (OOF)
/// predictions, each TAGGED with the loser's `variant_id` + `variant_label` so the host routes them
/// to ITS OWN variant (no cross-variant mixing). One frame per per-fold prediction block (paired
/// POSITION-FOR-POSITION with its id-matched y_true), plus one frame for the cross-fold OOF AVERAGE
/// block — exactly the shape the host's `_index_sample_blocks` reads for the winner (per-fold
/// `predictions` + `regression_targets`; the avg as a sample-level `aggregated_predictions` block).
/// The blocks are the loser's OWN validation predictions, surfaced for host display only — they never
/// feed a training/feature path.
pub fn surface_loser_validation_frames(
    captured: &VariantValidationPredictions,
) -> Vec<serde_json::Value> {
    let mut frames = Vec::new();
    let variant_id = captured.variant_id.as_str();
    for (block, target) in captured
        .predictions
        .iter()
        .zip(captured.regression_targets.iter())
    {
        frames.push(serde_json::json!({
            "node_id": block.producer_node,
            "variant_id": variant_id,
            "variant_label": captured.variant_label,
            "predictions": [block],
            "regression_targets": [target],
        }));
    }
    for oof in &captured.oof_averages {
        frames.push(serde_json::json!({
            "node_id": oof.predictions.producer_node,
            "variant_id": variant_id,
            "variant_label": captured.variant_label,
            "aggregated_predictions": [oof.predictions],
            "regression_targets": [oof.y_true],
        }));
    }
    frames
}

/// One compiled CV + REFIT campaign: its plan, operator-variant models and
/// the envelope whose relations the plan's folds were validated against.
pub struct CvRefitCampaign {
    dsl_id: String,
    pub plan: ExecutionPlan,
    operator_variant_models: Vec<OperatorVariantModel>,
    pub envelope: ExternalDataPlanEnvelope,
}

/// Compile a CV + REFIT campaign exactly as the CLI's
/// `build_plan_from_dsl_path_with_envelope`: read the envelope first (data-aware
/// branch fan-out discovers partition values from its coordinator relations),
/// compile with the controller registry, lower the operator-level generators
/// into operator-variant models (the SAME additive derivation the CLI runs; it
/// does not touch the compiled graph, OOF lanes or fingerprints), build the
/// plan and validate the envelope relations against the campaign folds.
pub fn compile_cv_refit_campaign(
    dsl_json: &str,
    envelope: ExternalDataPlanEnvelope,
    controller_registry: &ControllerRegistry,
) -> Result<CvRefitCampaign, DagMlError> {
    let dsl_spec = parse_pipeline_dsl_json(dsl_json.as_bytes())?;
    let dsl_spec = fan_out_data_aware_branches(&dsl_spec, &envelope)?;
    let compiled = compile_pipeline_dsl_with_generation_and_controller_registry(
        &dsl_spec,
        controller_registry,
    )?;
    let operator_variant_models = compile_operator_variant_models(&dsl_spec)?;
    let plan = build_execution_plan(
        format!("plan:{}", dsl_spec.id),
        compiled.graph,
        compiled.campaign_template,
        controller_registry,
    )?;
    plan.campaign.validate_data_envelope_relations(&envelope)?;
    Ok(CvRefitCampaign {
        dsl_id: dsl_spec.id,
        plan,
        operator_variant_models,
        envelope,
    })
}

/// Outcome of [`execute_cv_refit`]: the host payload and every REFIT
/// artifact record the run captured (the selected variant first).
pub struct CvRefitRun {
    pub payload: serde_json::Value,
    pub refit_artifacts: Vec<crate::RefitArtifactRecord>,
}

/// Run one compiled campaign through the runtime, mirroring the CLI's
/// `build_bundle_from_cv_then_captured_refit`: native operator-SELECT (when
/// the spec carries an operator generator) or param-variant SELECT (when
/// multi-variant), then the winner FIT_CV + REFIT in ONE RunContext, then
/// score. For operator-SELECT the winner runs on its PRUNED plan (merge +
/// meta-model + inactive choices elided), not the stacking union.
#[allow(clippy::too_many_arguments)]
pub fn execute_cv_refit(
    campaign: &CvRefitCampaign,
    runtime_controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    metric: RegressionMetricKind,
    resource_limits: Option<TrainingResourceLimits>,
    refit: bool,
    refit_top_k: usize,
    root_seed: u64,
) -> Result<CvRefitRun, DagMlError> {
    let plan = &campaign.plan;
    if let Some(policy) =
        crate::target_domain::TargetDomainPolicy::from_metadata(&plan.graph_plan.graph.metadata)?
    {
        if !refit
            || refit_top_k != 1
            || !matches!(
                metric,
                RegressionMetricKind::Accuracy
                    | RegressionMetricKind::BalancedAccuracy
                    | RegressionMetricKind::F1
            )
        {
            return Err(DagMlError::RuntimeValidation(
                "fold-local target domains require one final refit and a classification metric"
                    .into(),
            ));
        }
        if !plan
            .graph_plan
            .graph
            .nodes
            .iter()
            .any(|node| node.id == policy.node_id)
        {
            return Err(DagMlError::RuntimeValidation(
                "fold-local domain producer is absent".into(),
            ));
        }
    }

    let operator_variant_models = &campaign.operator_variant_models;
    let run_id = RunId::new(format!("run:{}:in-process", campaign.dsl_id))?;

    let resolved = resolve_refit_variant(
        plan,
        operator_variant_models,
        &run_id,
        root_seed,
        metric,
        runtime_controllers,
        data_provider,
        resource_limits.as_ref(),
    )?;
    let selected_variant_id = resolved.variant_id;
    let additional_variant_ids = resolved
        .ranked_variant_ids
        .into_iter()
        .filter(|variant_id| *variant_id != selected_variant_id)
        .take(refit_top_k.saturating_sub(1))
        .collect::<Vec<_>>();
    let loser_validation_reports = resolved.loser_validation_reports;
    let additional_variant_labels = loser_validation_reports
        .iter()
        .filter_map(|report| Some((report.variant_id.clone()?, report.variant_label.clone()?)))
        .collect::<BTreeMap<_, _>>();
    let loser_validation_predictions = resolved.loser_validation_predictions;
    let winner_variant_label = resolved.winner_variant_label;
    // For operator-SELECT the winner FIT_CV + REFIT run on the WINNER's PRUNED plan; for all other
    // paths the union plan IS the refit plan.
    let refit_plan = resolved.pruned_plan.as_ref().unwrap_or(plan);

    let mut ctx = RunContext::new(run_id.clone(), Some(root_seed));
    ctx.variant_id = Some(selected_variant_id.clone());
    ctx.resource_limits = resource_limits.clone();

    let fit_cv_results = SequentialScheduler.execute_campaign_phase_with_data_provider(
        refit_plan,
        runtime_controllers,
        data_provider,
        &mut ctx,
        Phase::FitCv,
    )?;

    let mut refit_artifacts = Vec::new();
    let refit_results = if refit {
        let mut artifact_store = InMemoryArtifactStore::new();
        let results = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                refit_plan,
                runtime_controllers,
                data_provider,
                &mut artifact_store,
                &mut ctx,
                Phase::Refit,
            )?;
        refit_artifacts.extend(artifact_store.refit_artifacts());
        results
    } else {
        Vec::new()
    };

    // Score: collect the cross-fold OOF average (cv_best_score) + the REFIT
    // final/test reports. The loser variants' VALIDATION (OOF) reports captured
    // during native SELECT are merged in FIRST (each tagged its own variant_id,
    // REPORT-ONLY — they carry no predictions/handles), so the bundle surfaces
    // every variant's CV score, not just the winner's. Then build the native
    // ScoreSet the host maps to a RunResult — identical to the CLI's
    // `bundle.scores`.
    ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(refit_plan))?;
    ctx.collect_cross_fold_train_scores(metric)?;
    ctx.collect_cross_fold_test_scores(metric)?;
    let mut scores = ctx.build_score_set(refit_plan.id.clone(), None);
    // Phase 5: the winner reports come from the REAL winner FIT_CV/REFIT pass above (not the
    // transient selection loop), so stamp the winner's operator-variant content fingerprint on them
    // BEFORE merging the (already-labeled) loser reports — so the WINNER report carries
    // `variant_label`, not just the losers.
    crate::finalize_variant_scores(
        &mut scores,
        &refit_plan.id,
        winner_variant_label.as_deref(),
        loser_validation_reports,
    );

    let mut node_results = fit_cv_results;
    node_results.extend(refit_results);
    for variant_id in &additional_variant_ids {
        let extra_pruned_plan = if !operator_variant_models.is_empty() {
            Some(pruned_plan_for_operator_variant(
                plan,
                operator_variant_models,
                variant_id,
                root_seed,
            )?)
        } else {
            None
        };
        let extra_plan = extra_pruned_plan.as_ref().unwrap_or(refit_plan);
        let mut extra_ctx = RunContext::new(run_id.clone(), Some(root_seed));
        extra_ctx.variant_id = Some(variant_id.clone());
        extra_ctx.resource_limits = resource_limits.clone();
        SequentialScheduler.execute_campaign_phase_with_data_provider(
            extra_plan,
            runtime_controllers,
            data_provider,
            &mut extra_ctx,
            Phase::FitCv,
        )?;
        let mut extra_store = InMemoryArtifactStore::new();
        let extra_results = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                extra_plan,
                runtime_controllers,
                data_provider,
                &mut extra_store,
                &mut extra_ctx,
                Phase::Refit,
            )?;
        if extra_store.is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "additional refit for `{variant_id}` captured no artifacts"
            )));
        }
        refit_artifacts.extend(extra_store.refit_artifacts());
        node_results.extend(extra_results);
        if let Some(mut extra_scores) = extra_ctx.build_score_set(refit_plan.id.clone(), None) {
            for report in &mut extra_scores.reports {
                report.variant_label = additional_variant_labels.get(variant_id).cloned();
            }
            extra_scores
                .reports
                .retain(|report| report.partition != crate::PredictionPartition::Validation);
            if let Some(primary_scores) = scores.as_mut() {
                primary_scores.reports.extend(extra_scores.reports);
            } else if !extra_scores.reports.is_empty() {
                scores = Some(extra_scores);
            }
        }
    }

    // ADDITIVELY surface the per-sample cross-fold OOF AVERAGE so the host fills the
    // `(validation, avg)` row's y_pred (it had only the scalar OOF report before). Each
    // `OofAverageBlock` becomes a synthetic NodeResult frame carrying the SAMPLE-level
    // `aggregated_predictions` block (producer / validation / `avg`) + its id-matched sample-level
    // `regression_targets` y_true — the exact shape `result._index_sample_blocks` reads. The block
    // holds the SAME averaged values the scalar was computed from (purely additive; no score,
    // `num_predictions` or existing block changes), and never feeds a training/feature path.
    let node_results = serde_json::to_value(&node_results)
        .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))?;
    let mut node_results = match node_results {
        serde_json::Value::Array(frames) => frames,
        other => vec![other],
    };
    for oof in ctx
        .oof_average_blocks
        .iter()
        .chain(&ctx.test_ensemble_blocks)
        .chain(&ctx.train_ensemble_blocks)
    {
        node_results.push(serde_json::json!({
            "node_id": oof.predictions.producer_node,
            "aggregated_predictions": [oof.predictions],
            "regression_targets": [oof.y_true],
        }));
    }

    // ADDITIVELY surface each LOSER variant's per-fold VALIDATION (OOF) predictions so the host can
    // fill that variant's per-sample prediction rows (it had only the loser's scalar OOF report
    // before). Each loser's captured per-fold `PredictionBlock` (paired POSITION-FOR-POSITION with
    // its id-matched y_true) + cross-fold OOF AVERAGE block becomes a synthetic frame TAGGED with
    // the loser's `variant_id` + `variant_label`, so the host routes a loser's frames to ITS OWN
    // variant (NO cross-variant mixing). These are the loser's OWN validation (OOF) predictions —
    // for host persistence/display only, never fed as a training feature / across a `requires_oof`
    // edge (strictly additive, analogous to the OOF-average block above).
    for captured in &loser_validation_predictions {
        node_results.extend(surface_loser_validation_frames(captured));
    }

    let mut payload = serde_json::json!({
            "node_results": node_results,
            "scores": scores,
            "residual_gates": ctx.residual_gate_records(),
            "refit_enabled": refit,
            "selected_refit_variant_ids": std::iter::once(&selected_variant_id).chain(additional_variant_ids.iter()).collect::<Vec<_>>(),
            "variant_catalog": plan.variants,
    });
    if !ctx.mixed_columns().is_empty() {
        payload["mixed_columns"] = serde_json::to_value(ctx.mixed_columns())?;
    }
    Ok(CvRefitRun {
        payload,
        refit_artifacts,
    })
}
