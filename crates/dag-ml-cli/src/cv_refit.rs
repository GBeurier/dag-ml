//! CLI capture of native cross-validation, selection, refit and prediction evidence.

use super::*;

pub(super) struct CapturedRefitBundleInput<'a> {
    pub(super) plan: &'a dag_ml_core::ExecutionPlan,
    pub(super) data_provider: &'a InMemoryDataProvider,
    pub(super) runtime_controllers: &'a RuntimeControllerRegistry,
    pub(super) bundle_id: String,
    pub(super) variant_id: Option<String>,
    pub(super) selections: BTreeMap<String, SelectionDecision>,
    pub(super) run_id: String,
    pub(super) root_seed: u64,
    pub(super) scheduler: SchedulerConfig,
    /// Metric native variant SELECT optimizes when `variant_id` is None and the plan is multi-variant
    /// (cv-refit path only). Defaults to `Rmse`; the non-CV refit path leaves it unused.
    pub(super) selection_metric: RegressionMetricKind,
    /// Operator-level variant models lowered from the pipeline DSL's (flat, single) operator
    /// generator, when the run originated from a DSL spec. Empty for graph/campaign-driven runs (no
    /// DSL is available). When present and no `variant_id` is pinned, the cv-refit path runs native
    /// OPERATOR-SELECT: each choice is scored on its PRUNED plan and the winner FIT_CV+REFITs on its
    /// pruned plan — NOT the Mechanism-B stacking union. More than one operator generator is rejected.
    pub(super) operator_variant_models: Vec<OperatorVariantModel>,
    pub(super) resource_limits: Option<TrainingResourceLimits>,
}

pub(super) struct CapturedRefitBundle {
    pub(super) bundle: ExecutionBundle,
    pub(super) artifact_store: InMemoryArtifactStore,
    pub(super) lineage_records: Vec<LineageRecord>,
    pub(super) prediction_cache_payloads: Vec<BundlePredictionCachePayload>,
    pub(super) oof_average_results: Vec<serde_json::Value>,
    pub(super) node_results: Vec<NodeResult>,
    pub(super) fit_cv_result_count: usize,
    pub(super) fit_cv_oof_prediction_block_count: usize,
    pub(super) refit_result_count: usize,
    pub(super) observed_process_worker_count: usize,
    /// The WINNER's PRUNED plan when operator-SELECT was applied (FIT_CV/REFIT/bundle-build ran on
    /// it), else `None` (the union `input.plan` was used). A replay MUST validate + execute the
    /// captured bundle against THIS plan, not the union — the captured bundle carries the pruned
    /// graph fingerprint + the selected operator variant id, which the union plan does not have.
    /// Only `build_bundle_from_cv_then_captured_refit` ever sets it; the non-CV capture leaves it
    /// `None`.
    pub(super) effective_plan: Option<dag_ml_core::ExecutionPlan>,
}

fn capture_raw_refit_payloads(
    bundle: &mut ExecutionBundle,
    controllers: &RuntimeControllerRegistry,
) -> Result<()> {
    // The host still owns fitted model objects. Its portable bridge detaches
    // only RAW bytes, once, after REFIT and before bundle validation/replay.
    for record in &bundle.refit_artifacts {
        if record.artifact.backend != Some(dag_ml_core::ArtifactBackend::Raw) {
            continue;
        }
        let controller = controllers.get(&record.controller_id).with_context(|| {
            format!(
                "raw REFIT artifact `{}` has no registered controller `{}`",
                record.artifact.id, record.controller_id
            )
        })?;
        let payload = controller
            .export_artifact_payload(&record.artifact.id)?
            .with_context(|| {
                format!(
                    "controller `{}` did not export raw REFIT artifact `{}`",
                    record.controller_id, record.artifact.id
                )
            })?;
        if bundle
            .raw_artifact_payloads
            .insert(record.artifact.id.clone(), payload)
            .is_some()
        {
            bail!("duplicate raw REFIT artifact `{}`", record.artifact.id);
        }
    }
    Ok(())
}

fn selected_refit_variant(
    plan: &dag_ml_core::ExecutionPlan,
    variant_id: Option<String>,
) -> Result<VariantId> {
    let selected_variant_id = match variant_id {
        Some(variant_id) => VariantId::new(variant_id)?,
        None => plan
            .variants
            .first()
            .map(|variant| variant.variant_id.clone())
            .with_context(|| "execution plan has no variants to refit")?,
    };
    if !plan
        .variants
        .iter()
        .any(|variant| variant.variant_id == selected_variant_id)
    {
        bail!(
            "unknown variant `{selected_variant_id}` for plan `{}`",
            plan.id
        );
    }
    Ok(selected_variant_id)
}

pub(super) fn build_bundle_from_captured_refit(
    input: CapturedRefitBundleInput<'_>,
) -> Result<CapturedRefitBundle> {
    let selected_variant_id = selected_refit_variant(input.plan, input.variant_id)?;

    let mut artifact_store = InMemoryArtifactStore::new();
    let mut ctx = RunContext::new(RunId::new(input.run_id.clone())?, Some(input.root_seed));
    ctx.variant_id = Some(selected_variant_id.clone());
    ctx.resource_limits = input.resource_limits.clone();

    let results = execute_campaign_phase_with_artifact_store_and_scheduler(
        input.scheduler,
        input.plan,
        input.runtime_controllers,
        input.data_provider,
        &mut artifact_store,
        &mut ctx,
        Phase::Refit,
    )
    .with_context(|| "refit execution failed")?;
    if artifact_store.is_empty() {
        bail!("refit did not capture any refit artifacts");
    }

    let mut bundle = build_execution_bundle(
        BundleId::new(input.bundle_id)?,
        input.plan,
        Some(selected_variant_id.clone()),
        input.selections,
        artifact_store.refit_artifacts(),
    )
    .with_context(|| "failed to build execution bundle from refit artifacts")?;
    capture_raw_refit_payloads(&mut bundle, input.runtime_controllers)?;
    bundle.metadata.insert(
        "refit_result_count".to_string(),
        serde_json::json!(results.len()),
    );
    bundle.metadata.insert(
        "refit_lineage_count".to_string(),
        serde_json::json!(ctx.lineage.len()),
    );
    bundle.validate_against_plan(input.plan)?;
    let refit_result_count = results.len();
    Ok(CapturedRefitBundle {
        bundle,
        artifact_store,
        lineage_records: ctx.lineage.records().cloned().collect(),
        prediction_cache_payloads: Vec::new(),
        oof_average_results: Vec::new(),
        node_results: results,
        fit_cv_result_count: 0,
        fit_cv_oof_prediction_block_count: 0,
        refit_result_count,
        observed_process_worker_count: observed_process_worker_count(&ctx),
        // The non-CV refit path never prunes (no operator-SELECT) — the bundle matches input.plan.
        effective_plan: None,
    })
}

/// The resolved REFIT target plus the non-selected variants' VALIDATION (OOF) reports, so the
/// bundle can surface ALL variants' CV scores — not just the winner's. The winner's validation
/// reports come fresh from the real FIT_CV run, so only the LOSER variants' reports are carried here
/// (avoiding a duplicate `(node, variant, partition, fold, level)` key in the final `ScoreSet`).
///
/// `pruned_plan` is `Some` only for operator-SELECT: it is the union plan PRUNED to the winning
/// operator choice (merge + meta-model + inactive choices elided), on which the downstream
/// FIT_CV + REFIT + bundle capture must run instead of the stacking union. For param-variant SELECT
/// (Mechanism A) and pinned/single-variant runs it is `None` (the union plan is the refit plan).
struct ResolvedRefitVariant {
    variant_id: VariantId,
    ranked_variant_ids: Vec<VariantId>,
    loser_validation_reports: Vec<RegressionMetricReport>,
    pruned_plan: Option<dag_ml_core::ExecutionPlan>,
    /// The WINNER's operator-variant content fingerprint (Phase 5): `Some(<sha256>)` for an
    /// operator-SELECT winner, `None` for param-variant / pinned / single-variant refit. The winner
    /// reports come fresh from the real FIT_CV/REFIT pass (NOT the transient selection loop), so this
    /// is stamped onto them after scoring so the winner report carries `variant_label`, not just the
    /// losers.
    winner_variant_label: Option<String>,
}

/// Run native OPERATOR-SELECT off the input's operator-variant models: score each choice on its
/// PRUNED plan, return the winner together with its pruned plan and the losers' OOF reports. Returns
/// `Ok(None)` when scoring is off (no host targets) so the caller falls back to the default. The
/// closure scores each choice's pruned plan with a fresh, variant-pinned context.
fn resolve_operator_select(
    input: &CapturedRefitBundleInput<'_>,
) -> Result<Option<ResolvedRefitVariant>> {
    let selected = select_best_operator_variant_outcome_from_models(
        input.plan,
        &input.operator_variant_models,
        &RunId::new(input.run_id.clone())?,
        Some(input.root_seed),
        input.selection_metric,
        |pruned_plan, ctx| {
            ctx.resource_limits = input.resource_limits.clone();
            execute_campaign_phase_with_scheduler(
                input.scheduler,
                pruned_plan,
                input.runtime_controllers,
                input.data_provider,
                ctx,
                Phase::FitCv,
            )
            .map(|_results| ())
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "per-variant FIT_CV for native operator selection failed: {error:#}"
                ))
            })
        },
    )
    .with_context(|| "native operator-variant selection failed")?;
    let Some(outcome) = selected else {
        return Ok(None);
    };
    let ranked_variant_ids = outcome
        .decision
        .ranked_candidates
        .iter()
        .map(|candidate| VariantId::new(candidate.candidate_id.clone()))
        .collect::<dag_ml_core::Result<Vec<_>>>()?;
    let selection = outcome.selection;
    let variant_id = selection.selected_variant_id.clone();
    // The winner's operator-variant content fingerprint (Phase 5) — recovered from its OWN report in
    // the selection loop (already stamped there), so the fresh winner FIT_CV/REFIT reports get the
    // SAME label stamped downstream.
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
    // Recompute the winning combination so FIT_CV + REFIT use every selected branch.
    let pruned_plan = pruned_plan_for_operator_variant(
        input.plan,
        &input.operator_variant_models,
        &variant_id,
        input.root_seed,
    )?;
    Ok(Some(ResolvedRefitVariant {
        ranked_variant_ids,
        variant_id,
        loser_validation_reports,
        pruned_plan: Some(pruned_plan),
        winner_variant_label,
    }))
}

/// Rebuild the PRUNED plan for the chosen Cartesian combination of independent
/// operator generators, retaining every selected branch for refit.
fn pruned_plan_for_operator_variant(
    union_plan: &dag_ml_core::ExecutionPlan,
    models: &[OperatorVariantModel],
    variant_id: &VariantId,
    root_seed: u64,
) -> Result<dag_ml_core::ExecutionPlan> {
    let variants = enumerate_operator_variants(models, Some(root_seed))
        .with_context(|| "failed to enumerate operator variants for winner prune")?;
    let variant = variants
        .iter()
        .find(|variant| &variant.variant_id == variant_id)
        .with_context(|| {
            format!("operator-SELECT winner `{variant_id}` not found in enumerated variants")
        })?;
    pruned_plan_for_operator_models(union_plan, models, variant)
        .with_context(|| "failed to prune union plan to operator-SELECT winner")
}

/// Decide which variant REFIT targets. An explicitly pinned `variant_id` (or a single-variant plan)
/// behaves exactly as before via [`selected_refit_variant`]. When the caller did NOT pin a variant:
///
/// * if the input carries operator-variant models (a DSL operator generator), dag-ml runs native
///   OPERATOR-SELECT (each choice scored on its PRUNED plan; the winner FIT_CV+REFITs on its pruned
///   plan), or
/// * otherwise, if the union plan has multiple param variants (Mechanism A), it picks the best by
///   cross-fold OOF for `input.selection_metric` (one single-variant FIT_CV per variant).
fn resolve_refit_variant(input: &CapturedRefitBundleInput<'_>) -> Result<ResolvedRefitVariant> {
    if input.variant_id.is_none() && !input.operator_variant_models.is_empty() {
        if let Some(resolved) = resolve_operator_select(input)? {
            return Ok(resolved);
        }
        // Operator scoring was off (no host targets): fall back to the union plan's default variant,
        // exactly today's behavior for unscored runs.
    }
    if input.variant_id.is_none() && input.plan.variants.len() > 1 {
        let selected = select_best_variant_outcome_by_cv(
            input.plan,
            &RunId::new(input.run_id.clone())?,
            Some(input.root_seed),
            input.selection_metric,
            |variant_plan, ctx| {
                ctx.resource_limits = input.resource_limits.clone();
                execute_campaign_phase_with_scheduler(
                    input.scheduler,
                    variant_plan,
                    input.runtime_controllers,
                    input.data_provider,
                    ctx,
                    Phase::FitCv,
                )
                .map(|_results| ())
                .map_err(|error| {
                    DagMlError::RuntimeValidation(format!(
                        "per-variant FIT_CV for native variant selection failed: {error:#}"
                    ))
                })
            },
        )
        .with_context(|| "native variant selection failed")?;
        // `None` means scoring was off (no host targets) — fall back to the default variant, which is
        // exactly today's behavior for unscored multi-variant runs.
        if let Some(outcome) = selected {
            let selection = outcome.selection;
            let variant_id = selection.selected_variant_id.clone();
            let ranked_variant_ids = outcome
                .decision
                .ranked_candidates
                .iter()
                .map(|candidate| VariantId::new(candidate.candidate_id.clone()))
                .collect::<dag_ml_core::Result<Vec<_>>>()?;
            // Keep only the LOSER variants' reports — the winner's come from the real FIT_CV run.
            let loser_validation_reports = selection
                .validation_reports
                .into_iter()
                .filter(|report| report.variant_id.as_ref() != Some(&variant_id))
                .collect();
            return Ok(ResolvedRefitVariant {
                ranked_variant_ids,
                variant_id,
                loser_validation_reports,
                pruned_plan: None,
                winner_variant_label: None,
            });
        }
    }
    Ok(ResolvedRefitVariant {
        variant_id: selected_refit_variant(input.plan, input.variant_id.clone())?,
        ranked_variant_ids: Vec::new(),
        loser_validation_reports: Vec::new(),
        pruned_plan: None,
        winner_variant_label: None,
    })
}

pub(super) fn build_bundle_from_cv_then_captured_refit(
    input: CapturedRefitBundleInput<'_>,
) -> Result<CapturedRefitBundle> {
    build_bundle_from_cv_with_optional_refit(input, true)
}

pub(super) fn build_bundle_from_cv_with_optional_refit(
    input: CapturedRefitBundleInput<'_>,
    refit: bool,
) -> Result<CapturedRefitBundle> {
    build_bundle_from_cv_with_refit_count(input, refit, 1)
}

pub(super) fn build_bundle_from_cv_with_refit_count(
    input: CapturedRefitBundleInput<'_>,
    refit: bool,
    top_k: usize,
) -> Result<CapturedRefitBundle> {
    if top_k == 0 || (!refit && top_k != 1) {
        bail!("refit_top_k must be positive and requires refit enabled");
    }
    let resolved = resolve_refit_variant(&input)?;
    let selected_variant_id = resolved.variant_id;
    let additional_variant_ids = resolved
        .ranked_variant_ids
        .into_iter()
        .filter(|variant_id| *variant_id != selected_variant_id)
        .take(top_k.saturating_sub(1))
        .collect::<Vec<_>>();
    let loser_validation_reports = resolved.loser_validation_reports;
    let additional_variant_labels = loser_validation_reports
        .iter()
        .filter_map(|report| Some((report.variant_id.clone()?, report.variant_label.clone()?)))
        .collect::<BTreeMap<_, _>>();
    let winner_variant_label = resolved.winner_variant_label;
    // For operator-SELECT the winner FIT_CV + REFIT + bundle capture run on the WINNER's PRUNED plan
    // (merge + meta-model + inactive choices elided), NOT the Mechanism-B stacking union. For all
    // other paths the union plan IS the refit plan. The pruned plan is moved into an owned local so
    // the SAME instance threads out as `CapturedRefitBundle::effective_plan` for the replay path —
    // no fresh reconstruction.
    let pruned_plan = resolved.pruned_plan;
    let plan: &dag_ml_core::ExecutionPlan = pruned_plan.as_ref().unwrap_or(input.plan);

    let mut artifact_store = InMemoryArtifactStore::new();
    let mut ctx = RunContext::new(RunId::new(input.run_id.clone())?, Some(input.root_seed));
    ctx.variant_id = Some(selected_variant_id.clone());
    ctx.resource_limits = input.resource_limits.clone();

    let fit_cv_results = execute_campaign_phase_with_scheduler(
        input.scheduler,
        plan,
        input.runtime_controllers,
        input.data_provider,
        &mut ctx,
        Phase::FitCv,
    )
    .with_context(|| "FIT_CV execution before refit failed")?;
    let fit_cv_lineage_count = ctx.lineage.len();
    let fit_cv_oof_prediction_block_count = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.partition == PredictionPartition::Validation)
        .count()
        + ctx
            .aggregated_prediction_store
            .blocks()
            .iter()
            .filter(|block| block.partition == PredictionPartition::Validation)
            .count();
    if fit_cv_oof_prediction_block_count == 0 {
        bail!("FIT_CV did not produce any validation OOF prediction blocks before refit");
    }
    let prediction_requirements = oof_prediction_requirements(
        plan,
        ctx.prediction_store.blocks(),
        ctx.aggregated_prediction_store.blocks(),
    )?;
    let prediction_caches = oof_prediction_caches(
        &prediction_requirements,
        ctx.prediction_store.blocks(),
        ctx.aggregated_prediction_store.blocks(),
    )?;
    let prediction_cache_payloads = oof_prediction_cache_payloads(
        &prediction_requirements,
        ctx.prediction_store.blocks(),
        ctx.aggregated_prediction_store.blocks(),
    )?;
    let oof_prediction_summary = oof_prediction_summary(
        ctx.prediction_store.blocks(),
        ctx.aggregated_prediction_store.blocks(),
    )?;

    let refit_results = if refit {
        execute_campaign_phase_with_artifact_store_and_scheduler(
            input.scheduler,
            plan,
            input.runtime_controllers,
            input.data_provider,
            &mut artifact_store,
            &mut ctx,
            Phase::Refit,
        )
        .with_context(|| "refit execution after FIT_CV failed")?
    } else {
        Vec::new()
    };
    if refit && artifact_store.is_empty() {
        bail!("refit did not capture any refit artifacts");
    }
    let refit_lineage_count = ctx.lineage.len().saturating_sub(fit_cv_lineage_count);
    let refit_prediction_block_count = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.partition == PredictionPartition::Final)
        .count();

    let mut bundle = build_execution_bundle_with_prediction_contracts(
        BundleId::new(input.bundle_id)?,
        plan,
        Some(selected_variant_id.clone()),
        input.selections,
        artifact_store.refit_artifacts(),
        prediction_requirements,
        prediction_caches,
    )
    .with_context(|| "failed to build execution bundle from CV+refit artifacts")?;
    // The regular CV+REFIT path must detach bytes just like initial full
    // REFIT, or its RAW refs would have no portable payload at replay time.
    capture_raw_refit_payloads(&mut bundle, input.runtime_controllers)?;
    // Native scores collected during FIT_CV + REFIT (present only when the controller emitted
    // regression_targets) — plus the cross-fold OOF average (cv_best_score) — persisted in the
    // bundle for cross-language read-back. The non-selected variants' VALIDATION (OOF) reports
    // captured during native SELECT are merged in (each tagged its own variant_id, REPORT-ONLY —
    // no predictions/handles ride along), so the bundle surfaces every variant's CV score, not
    // just the winner's.
    ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(plan))?;
    ctx.collect_cross_fold_train_scores(input.selection_metric)?;
    ctx.collect_cross_fold_test_scores(input.selection_metric)?;
    let mut scores = ctx.build_score_set(plan.id.clone(), None);
    // Phase 5: the winner reports come from the REAL winner FIT_CV/REFIT pass above (not the
    // transient selection loop), so stamp the winner's operator-variant content fingerprint on them
    // BEFORE merging the (already-labeled) loser reports — so the WINNER report carries
    // `variant_label`, not just the losers.
    dag_ml_core::finalize_variant_scores(
        &mut scores,
        &plan.id,
        winner_variant_label.as_deref(),
        loser_validation_reports,
    );
    bundle.scores = scores;
    if !ctx.mixed_columns().is_empty() {
        bundle.metadata.insert(
            "mixed_columns".into(),
            serde_json::json!(ctx.mixed_columns()),
        );
    }
    if !ctx.residual_gate_records().is_empty() {
        bundle.metadata.insert(
            "residual_gates".to_string(),
            serde_json::to_value(ctx.residual_gate_records())?,
        );
    }
    let mut additional_artifacts = Vec::<RefitArtifactRecord>::new();
    let mut additional_refit_result_count = 0usize;
    let mut additional_node_results = Vec::<NodeResult>::new();
    let mut additional_refit_lineage_count = 0usize;
    let mut additional_refit_prediction_block_count = 0usize;
    let mut additional_lineage_records = Vec::<LineageRecord>::new();
    for variant_id in &additional_variant_ids {
        let extra_pruned_plan = if !input.operator_variant_models.is_empty() {
            Some(pruned_plan_for_operator_variant(
                input.plan,
                &input.operator_variant_models,
                variant_id,
                input.root_seed,
            )?)
        } else {
            None
        };
        let extra_plan = extra_pruned_plan.as_ref().unwrap_or(plan);
        let mut extra_ctx =
            RunContext::new(RunId::new(input.run_id.clone())?, Some(input.root_seed));
        extra_ctx.variant_id = Some(variant_id.clone());
        extra_ctx.resource_limits = input.resource_limits.clone();
        execute_campaign_phase_with_scheduler(
            input.scheduler,
            extra_plan,
            input.runtime_controllers,
            input.data_provider,
            &mut extra_ctx,
            Phase::FitCv,
        )
        .with_context(|| format!("FIT_CV before additional refit for `{variant_id}` failed"))?;
        let extra_fit_lineage_count = extra_ctx.lineage.len();
        let mut extra_store = InMemoryArtifactStore::new();
        let extra_results = execute_campaign_phase_with_artifact_store_and_scheduler(
            input.scheduler,
            extra_plan,
            input.runtime_controllers,
            input.data_provider,
            &mut extra_store,
            &mut extra_ctx,
            Phase::Refit,
        )
        .with_context(|| format!("additional refit for `{variant_id}` failed"))?;
        if extra_store.is_empty() {
            bail!("additional refit for `{variant_id}` captured no artifacts");
        }
        additional_refit_result_count += extra_results.len();
        additional_node_results.extend(extra_results);
        additional_refit_lineage_count += extra_ctx.lineage.len() - extra_fit_lineage_count;
        additional_lineage_records.extend(extra_ctx.lineage.records().cloned());
        additional_refit_prediction_block_count += extra_ctx
            .prediction_store
            .blocks()
            .iter()
            .filter(|block| block.partition == PredictionPartition::Final)
            .count();
        additional_artifacts.extend(extra_store.refit_artifacts());
        if let Some(mut extra_scores) = extra_ctx.build_score_set(plan.id.clone(), None) {
            for report in &mut extra_scores.reports {
                report.variant_label = additional_variant_labels.get(variant_id).cloned();
            }
            if let Some(primary_scores) = bundle.scores.as_mut() {
                primary_scores.reports.extend(
                    extra_scores
                        .reports
                        .into_iter()
                        .filter(|report| report.partition != PredictionPartition::Validation),
                );
            }
        }
    }
    if top_k > 1 {
        bundle.metadata.insert(
            "selected_refit_variant_ids".to_string(),
            serde_json::to_value(
                std::iter::once(&selected_variant_id)
                    .chain(additional_variant_ids.iter())
                    .collect::<Vec<_>>(),
            )?,
        );
        bundle.metadata.insert(
            "additional_refit_artifacts".to_string(),
            serde_json::to_value(&additional_artifacts)?,
        );
    }
    bundle.metadata.insert(
        "variant_catalog".to_string(),
        serde_json::to_value(&plan.variants)?,
    );
    let oof_average_results = ctx
        .oof_average_blocks
        .iter()
        .chain(&ctx.test_ensemble_blocks)
        .chain(&ctx.train_ensemble_blocks)
        .map(|oof| {
            serde_json::json!({
                "node_id": oof.predictions.producer_node,
                "aggregated_predictions": [oof.predictions],
                "regression_targets": [oof.y_true],
            })
        })
        .collect();
    if !refit {
        bundle
            .metadata
            .insert("refit_enabled".to_string(), serde_json::json!(false));
    }
    bundle.metadata.insert(
        "fit_cv_result_count".to_string(),
        serde_json::json!(fit_cv_results.len()),
    );
    bundle.metadata.insert(
        "fit_cv_lineage_count".to_string(),
        serde_json::json!(fit_cv_lineage_count),
    );
    bundle.metadata.insert(
        "fit_cv_oof_prediction_block_count".to_string(),
        serde_json::json!(fit_cv_oof_prediction_block_count),
    );
    bundle.metadata.insert(
        "oof_prediction_summary".to_string(),
        serde_json::json!(oof_prediction_summary),
    );
    bundle.metadata.insert(
        "refit_result_count".to_string(),
        serde_json::json!(refit_results.len() + additional_refit_result_count),
    );
    bundle.metadata.insert(
        "refit_lineage_count".to_string(),
        serde_json::json!(refit_lineage_count + additional_refit_lineage_count),
    );
    bundle.metadata.insert(
        "refit_prediction_block_count".to_string(),
        serde_json::json!(refit_prediction_block_count + additional_refit_prediction_block_count),
    );
    bundle.metadata.insert(
        "total_lineage_count".to_string(),
        serde_json::json!(ctx.lineage.len() + additional_lineage_records.len()),
    );
    bundle.validate_against_plan(plan)?;
    let fit_cv_result_count = fit_cv_results.len();
    let refit_result_count = refit_results.len() + additional_refit_result_count;
    let node_results = fit_cv_results
        .into_iter()
        .chain(refit_results)
        .chain(additional_node_results)
        .collect();
    Ok(CapturedRefitBundle {
        bundle,
        artifact_store,
        lineage_records: ctx
            .lineage
            .records()
            .cloned()
            .chain(additional_lineage_records)
            .collect(),
        prediction_cache_payloads,
        oof_average_results,
        node_results,
        fit_cv_result_count,
        fit_cv_oof_prediction_block_count,
        refit_result_count,
        observed_process_worker_count: observed_process_worker_count(&ctx),
        // Thread the SAME pruned winner plan out (operator-SELECT) — or `None` (union/param/no-variant)
        // — so the replay validates + executes the captured bundle against exactly what capture used.
        effective_plan: pruned_plan,
    })
}

pub(super) fn replay_envelope_map_for_bundle(
    bundle: &ExecutionBundle,
    envelope: &ExternalDataPlanEnvelope,
) -> BTreeMap<String, ExternalDataPlanEnvelope> {
    bundle
        .data_requirements
        .iter()
        .map(|requirement| {
            (
                format!("{}.{}", requirement.node_id, requirement.input_name),
                envelope.clone(),
            )
        })
        .collect()
}

pub(super) fn oof_prediction_requirements(
    plan: &dag_ml_core::ExecutionPlan,
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> Result<Vec<BundlePredictionRequirement>> {
    Ok(dag_ml_core::build_oof_prediction_requirements(
        plan,
        blocks,
        aggregated_blocks,
    )?)
}

pub(super) fn oof_prediction_caches(
    requirements: &[BundlePredictionRequirement],
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> dag_ml_core::Result<Vec<BundlePredictionCacheRecord>> {
    dag_ml_core::build_oof_prediction_cache_records(requirements, blocks, aggregated_blocks)
}

pub(super) fn oof_prediction_cache_payloads(
    requirements: &[BundlePredictionRequirement],
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> dag_ml_core::Result<Vec<BundlePredictionCachePayload>> {
    dag_ml_core::build_oof_prediction_cache_payloads(requirements, blocks, aggregated_blocks)
}

#[derive(Default)]
struct OofPredictionSummary {
    block_count: usize,
    fold_ids: BTreeSet<String>,
    sample_ids: BTreeSet<String>,
    prediction_width: Option<usize>,
    target_names: Option<Vec<String>>,
}

#[derive(Default)]
struct AggregatedOofPredictionSummary {
    block_count: usize,
    prediction_level: Option<PredictionLevel>,
    fold_ids: BTreeSet<String>,
    unit_ids: BTreeSet<PredictionUnitId>,
    prediction_width: Option<usize>,
    target_names: Option<Vec<String>>,
}

pub(super) fn oof_prediction_summary(
    blocks: &[PredictionBlock],
    aggregated_blocks: &[AggregatedPredictionBlock],
) -> Result<Vec<serde_json::Value>> {
    let mut summaries = BTreeMap::<(NodeId, Option<String>), OofPredictionSummary>::new();
    for block in blocks
        .iter()
        .filter(|block| block.partition == PredictionPartition::Validation)
    {
        let width = block.validate_shape()?;
        let entry = summaries
            .entry((block.producer_node.clone(), block.producer_port.clone()))
            .or_default();
        entry.block_count += 1;
        if let Some(fold_id) = &block.fold_id {
            entry.fold_ids.insert(fold_id.to_string());
        }
        entry
            .sample_ids
            .extend(block.sample_ids.iter().map(ToString::to_string));
        if entry
            .prediction_width
            .is_some_and(|expected| expected != width)
        {
            bail!(
                "OOF prediction summary for `{}` has inconsistent prediction width",
                block.producer_node
            );
        }
        entry.prediction_width = Some(width);
        if entry
            .target_names
            .as_ref()
            .is_some_and(|expected| expected != &block.target_names)
        {
            bail!(
                "OOF prediction summary for `{}` has inconsistent target names",
                block.producer_node
            );
        }
        entry.target_names = Some(block.target_names.clone());
    }
    let sample_ports =
        summaries
            .keys()
            .fold(BTreeMap::<NodeId, usize>::new(), |mut counts, (node, _)| {
                *counts.entry(node.clone()).or_default() += 1;
                counts
            });
    let mut output = summaries
        .into_iter()
        .map(|((producer_node, producer_port), summary)| {
            let mut record = serde_json::json!({
                "producer_node": producer_node,
                "prediction_level": PredictionLevel::Sample,
                "block_count": summary.block_count,
                "fold_ids": summary.fold_ids.into_iter().collect::<Vec<_>>(),
                "sample_ids": summary.sample_ids.into_iter().collect::<Vec<_>>(),
                "prediction_width": summary.prediction_width.unwrap_or_default(),
                "target_names": summary.target_names.unwrap_or_default(),
            });
            if sample_ports
                .get(&producer_node)
                .is_some_and(|count| *count > 1)
            {
                record["producer_port"] = serde_json::json!(producer_port);
            }
            record
        })
        .collect::<Vec<_>>();

    let mut aggregated_summaries =
        BTreeMap::<(NodeId, Option<String>, PredictionLevel), AggregatedOofPredictionSummary>::new(
        );
    for block in aggregated_blocks
        .iter()
        .filter(|block| block.partition == PredictionPartition::Validation)
    {
        let width = block.validate_shape()?;
        let key = (
            block.producer_node.clone(),
            block.producer_port.clone(),
            block.level,
        );
        let entry = aggregated_summaries.entry(key).or_default();
        entry.block_count += 1;
        entry.prediction_level = Some(block.level);
        if let Some(fold_id) = &block.fold_id {
            entry.fold_ids.insert(fold_id.to_string());
        }
        entry.unit_ids.extend(block.unit_ids.iter().cloned());
        if entry
            .prediction_width
            .is_some_and(|expected| expected != width)
        {
            bail!(
                "OOF aggregated prediction summary for `{}` has inconsistent prediction width",
                block.producer_node
            );
        }
        entry.prediction_width = Some(width);
        let target_names = if block.target_names.is_empty() {
            (0..width).map(|index| format!("p{index}")).collect()
        } else {
            block.target_names.clone()
        };
        if entry
            .target_names
            .as_ref()
            .is_some_and(|expected| expected != &target_names)
        {
            bail!(
                "OOF aggregated prediction summary for `{}` has inconsistent target names",
                block.producer_node
            );
        }
        entry.target_names = Some(target_names);
    }
    let aggregated_ports = aggregated_summaries.keys().fold(
        BTreeMap::<(NodeId, PredictionLevel), usize>::new(),
        |mut counts, (node, _, level)| {
            *counts.entry((node.clone(), *level)).or_default() += 1;
            counts
        },
    );
    output.extend(aggregated_summaries.into_iter().map(
        |((producer_node, producer_port, prediction_level), summary)| {
            let mut record = serde_json::json!({
                "producer_node": producer_node,
                "prediction_level": prediction_level,
                "block_count": summary.block_count,
                "fold_ids": summary.fold_ids.into_iter().collect::<Vec<_>>(),
                "unit_ids": summary.unit_ids.into_iter().collect::<Vec<_>>(),
                "prediction_width": summary.prediction_width.unwrap_or_default(),
                "target_names": summary.target_names.unwrap_or_default(),
            });
            if aggregated_ports
                .get(&(producer_node, prediction_level))
                .is_some_and(|count| *count > 1)
            {
                record["producer_port"] = serde_json::json!(producer_port);
            }
            record
        },
    ));
    Ok(output)
}
