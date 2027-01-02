//! In-process CV, variant selection, refit and prediction frames for host bindings.
use crate::selection::{MetricObjective, SelectionMetric};
use crate::{
    build_execution_plan, compile_operator_variant_models,
    compile_pipeline_dsl_with_generation_and_controller_registry, enumerate_operator_variants,
    fan_out_data_aware_branches, parse_pipeline_dsl_json, pruned_plan_for_operator_models,
    CandidateScore, ControllerRegistry, DagMlError, ExecutionPlan, ExternalDataPlanEnvelope,
    InMemoryArtifactStore, NodeResult, OperatorVariantModel, Phase, RegressionMetricKind,
    RegressionMetricReport, RunContext, RunId, RuntimeControllerRegistry, RuntimeDataProvider,
    SequentialScheduler, TrainingResourceLimits, VariantId, VariantSelectionOutcome,
    VariantValidationPredictions,
};
use std::collections::BTreeMap;

/// The key of the diagnostics of an outcome with the error of its refit, which has no final model.
pub const REFIT_FAILURE: &str = "refit_failure";

/// The resolved REFIT target plus the non-selected variants' VALIDATION (OOF) reports, so the host
/// bundle can surface each variant's CV scores exactly once. The winning reports
/// stay with the selected FIT_CV context.
#[derive(Debug)]
pub struct ResolvedRefitVariant {
    pub variant_id: VariantId,
    pub ranked_variant_ids: Vec<VariantId>,
    pub loser_validation_reports: Vec<RegressionMetricReport>,
    /// The non-selected variants' VALIDATION (OOF) PREDICTIONS, each re-tagged with its own variant
    /// id + content fingerprint, so the host can fill a LOSER variant's per-sample prediction rows
    /// as well as its scalar CV score. Empty for pinned, single-variant and unscored runs.
    pub loser_validation_predictions: Vec<VariantValidationPredictions>,
    /// `Some` only for operator-SELECT: the union plan PRUNED to the winning operator choice
    /// (merge, meta-model and inactive choices elided), on which the winner FIT_CV + REFIT must run
    /// instead of the stacking union. `None` for param-variant / pinned / single-variant runs (the
    /// union plan is the refit plan).
    pub pruned_plan: Option<ExecutionPlan>,
    /// The WINNER's operator-variant content fingerprint (Phase 5 `variant_label`): `Some(<sha256>)`
    /// for an operator-SELECT winner, `None` otherwise. Stamped onto the winner's original FIT_CV and final REFIT
    /// reports so the WINNER report carries `variant_label`, not just the losers.
    pub winner_variant_label: Option<String>,
    /// The variants that are not ranked because an operator failed.
    pub failed: crate::FailedVariants,
    /// Every variant of the comparison.
    pub variant_records: Vec<crate::VariantRecord>,
}

/// Split one native selection outcome into the refit target and the losers' evidence. Shared by the
/// operator and param paths; the operator path adds the winner's pruned plan.
fn resolved_from_selection(
    outcome: VariantSelectionOutcome,
) -> Result<ResolvedRefitVariant, DagMlError> {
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
    // Param variants carry no fingerprint, so this stays `None` for them.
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
    // from the caller's real FIT_CV pass, so re-surfacing the transient ones would duplicate them.
    let loser_validation_predictions = selection
        .variant_validation_predictions
        .into_iter()
        .filter(|captured| captured.variant_id != variant_id)
        .collect();
    Ok(ResolvedRefitVariant {
        ranked_variant_ids,
        variant_id,
        loser_validation_reports,
        loser_validation_predictions,
        pruned_plan: None,
        winner_variant_label,
        failed: selection.failed,
        variant_records: selection.variant_records,
    })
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

/// Resolve just the REFIT target and reporting frames in process. Call
/// [`prepare_refit_with_scheduler`] to continue a selected training run.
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
    resolve_candidates(
        plan,
        operator_variant_models,
        run_id,
        root_seed,
        selection_metric,
        None,
        &mut |variant_plan, ctx| {
            ctx.resource_limits = resource_limits.cloned();
            SequentialScheduler.execute_campaign_phase_with_data_provider(
                variant_plan,
                runtime_controllers,
                data_provider,
                ctx,
                Phase::FitCv,
            )
        },
    )
}

/// A live validation run, owned by exactly one variant.
struct FitCv {
    context: RunContext,
    results: Vec<NodeResult>,
    group: CandidateGroup,
    /// Its score in each criterion, or nothing when this one is undefined.
    scores: Vec<Option<f64>>,
}

/// How a refit ranks the variants of a cross-validation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RefitRanking {
    /// The score over the validation rows of all the folds together.
    #[default]
    Pooled,
    /// The mean of the scores of the folds.
    FoldMean,
}

/// Refit the `top_k` best variants of one ranking.
#[derive(Clone, Debug, PartialEq)]
pub struct RefitCriterion {
    pub top_k: usize,
    pub ranking: RefitRanking,
    /// Absent: the metric that selects.
    pub metric: Option<SelectionMetric>,
}

impl RefitCriterion {
    /// The `top_k` best variants in the order of the selection.
    pub fn best(top_k: usize) -> Self {
        Self {
            top_k,
            ranking: RefitRanking::Pooled,
            metric: None,
        }
    }

    /// Whether it ranks as the selection by `metric` does.
    pub(crate) fn follows(&self, metric: &SelectionMetric) -> bool {
        self.ranking == RefitRanking::Pooled && self.metric.as_ref().is_none_or(|own| own == metric)
    }

    /// Its metric, when `metric` selects.
    pub(crate) fn ranks_by<'a>(&'a self, metric: &'a SelectionMetric) -> &'a SelectionMetric {
        self.metric.as_ref().unwrap_or(metric)
    }

    /// The score that it compares, as in `cv.rmse`.
    pub(crate) fn score_name(&self, metric: &SelectionMetric) -> String {
        let basis = match self.ranking {
            RefitRanking::Pooled => "cv",
            RefitRanking::FoldMean => "cv_mean",
        };
        format!("{basis}.{}", self.ranks_by(metric).name)
    }
}

/// Order the candidates of a criterion: one without a score comes after the others.
fn compare_defined(
    objective: MetricObjective,
    left: Option<f64>,
    right: Option<f64>,
) -> std::cmp::Ordering {
    match (left, right) {
        (Some(left), Some(right)) => crate::selection::compare_score_values(objective, left, right),
        _ => left.is_none().cmp(&right.is_none()),
    }
}

/// A candidate to refit, and the score that chose it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChosenRefit {
    pub(crate) candidate_id: String,
    pub(crate) selected_by: String,
}

/// Why [`ChosenRefit`] keeps a candidate that no criterion has among its best ones.
const EACH_MODEL: &str = "each model";

/// What the scores of a candidate can be compared with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CandidateGroup {
    /// The place of its final model among those that the recipe writes.
    pub(crate) written_model: Option<u64>,
    /// Zero for a compared candidate. The others predict too few rows for the comparison, and
    /// those with the same rows have the same number.
    pub(crate) left_out: usize,
}

/// Keep only the best K live contexts as candidates arrive, and with
/// `each_written_model` the best one of each final model of the recipe. The shared
/// comparison includes the same deterministic tie break as select_candidate.
/// The first criterion orders the contexts. Each other one keeps its own best ones.
#[derive(Default)]
pub(crate) struct RetainedCv {
    limit: usize,
    criteria: Vec<RefitCriterion>,
    retain_ranked_results: bool,
    each_written_model: bool,
    /// The group of the candidates that come next.
    group: CandidateGroup,
    /// Equal scores keep the order in which candidates arrive.
    declaration_order: bool,
    fits: Vec<(String, Box<FitCv>)>,
    unscored_default: Option<Box<FitCv>>,
    /// Controller calls of every candidate, in execution order.
    node_timings: Vec<crate::NodeTiming>,
}

impl RetainedCv {
    /// Before ranking finishes, every current rank up to the requested one
    /// may still become that member. Keep its complete execution.
    pub(crate) fn for_rank(rank: usize) -> Self {
        Self {
            limit: rank,
            retain_ranked_results: true,
            ..Self::default()
        }
    }

    /// Keep what `criteria` refit. Without one, the first `limit` contexts of the selection stay.
    pub(crate) fn by(mut self, criteria: &[RefitCriterion]) -> Self {
        self.limit = criteria
            .iter()
            .take(1)
            .map(|first| first.top_k)
            .fold(self.limit, usize::max);
        self.criteria = criteria.to_vec();
        self
    }

    /// The candidates to refit, the best one of the first criterion first, each with the first
    /// criterion that chose it. `ranked` tells whether the selection compared a candidate. A
    /// criterion that is undefined for all of them is an error.
    pub(crate) fn chosen(
        &self,
        metric: &SelectionMetric,
        ranked: impl Fn(&str) -> bool,
    ) -> crate::Result<Vec<ChosenRefit>> {
        let places = (0..self.fits.len()).filter(|place| ranked(&self.fits[*place].0));
        let places = places.collect::<Vec<_>>();
        let first = RefitCriterion::best(1);
        let first = self.criteria.first().unwrap_or(&first);
        let mut chosen: Vec<(usize, String)> = Vec::new();
        for (rank, place) in places.iter().enumerate() {
            let defined = self.fits[*place].1.scores[0].is_some();
            if defined && rank < self.limit {
                chosen.push((*place, first.score_name(metric)));
            } else if self.leads_its_model(*place) {
                chosen.push((*place, EACH_MODEL.into()));
            }
        }
        for (at, criterion) in self.criteria.iter().enumerate() {
            let best = self.best_of(at, metric, &places);
            if best.is_empty() && !places.is_empty() {
                let name = &criterion.ranks_by(metric).name;
                let place = " for any pipeline that `refit` can keep";
                return Err(DagMlError::RuntimeValidation(crate::metrics::no_choice(
                    name, place, None,
                )));
            }
            for place in best.into_iter().filter(|_| at > 0) {
                if !chosen.iter().any(|(known, _)| *known == place) {
                    chosen.push((place, criterion.score_name(metric)));
                }
            }
        }
        let chosen = chosen.into_iter().map(|(place, selected_by)| ChosenRefit {
            candidate_id: self.fits[place].0.clone(),
            selected_by,
        });
        Ok(chosen.collect())
    }

    /// The places of the best contexts of the criterion `at`, among those that have its score.
    fn best_of(&self, at: usize, metric: &SelectionMetric, places: &[usize]) -> Vec<usize> {
        let criterion = &self.criteria[at];
        let objective = criterion.ranks_by(metric).objective;
        let fit = |place: usize| &self.fits[place].1;
        let places = places.iter().copied();
        let mut places = places
            .filter(|place| fit(*place).scores[at].is_some())
            .collect::<Vec<_>>();
        places.sort_by(|left, right| {
            let (left, right) = (fit(*left), fit(*right));
            let groups = left.group.left_out.cmp(&right.group.left_out);
            groups.then_with(|| compare_defined(objective, left.scores[at], right.scores[at]))
        });
        places.truncate(criterion.top_k);
        places
    }

    /// Also keep the best candidate of each final model that the recipe writes.
    pub(crate) fn keep_each_written_model(&mut self) {
        self.each_written_model = true;
    }

    pub(crate) fn next_group(&mut self, group: CandidateGroup) {
        self.group = group;
    }

    /// Whether the candidate at `index` is the best one of its final model so far.
    fn leads_its_model(&self, index: usize) -> bool {
        let model = self.fits[index].1.group.written_model;
        let mut better = self.fits[..index].iter();
        self.each_written_model
            && model.is_some()
            && better.all(|(_, fit)| fit.group.written_model != model)
    }

    pub(crate) fn ties_in_declaration_order(&mut self) {
        self.declaration_order = true;
    }

    /// Leave out the executions that no outcome of the run takes.
    pub(crate) fn keep_only(&mut self, taken: &std::collections::BTreeSet<&str>) {
        self.fits.retain(|(id, _)| taken.contains(id.as_str()));
    }

    /// The execution of a retained variant, with its own calls. Each is taken once.
    pub(crate) fn take(
        &mut self,
        selected: &VariantId,
    ) -> crate::Result<(RunContext, Vec<NodeResult>)> {
        let mut fits = self.fits.iter();
        let index = fits
            .position(|(_, fit)| fit.context.variant_id.as_ref() == Some(selected))
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "no validation context was retained for the requested rank".into(),
                )
            })?;
        let (_, fit) = self.fits.remove(index);
        self.node_timings
            .retain(|call| call.variant_id.as_ref() != Some(selected));
        Ok((fit.context, fit.results))
    }

    /// The calls of the candidates that nobody took.
    pub(crate) fn other_calls(&mut self) -> Vec<crate::NodeTiming> {
        std::mem::take(&mut self.node_timings)
    }

    /// The calls of a candidate, ranked or not.
    pub(crate) fn record_calls(&mut self, calls: &[crate::NodeTiming]) {
        self.node_timings.extend_from_slice(calls);
    }

    /// Keep a candidate when it can still be one of the chosen ones. Nothing ranks a run without
    /// scores: its first context stays.
    pub(crate) fn consider(
        &mut self,
        candidate: Option<&CandidateScore>,
        metric: &SelectionMetric,
        target: Option<crate::runtime::ScoreTarget<'_>>,
        context: RunContext,
        mut results: Vec<NodeResult>,
    ) {
        let Some(candidate) = candidate else {
            if self.unscored_default.is_none() && self.fits.is_empty() {
                self.unscored_default = Some(Box::new(FitCv {
                    context,
                    results,
                    group: self.group,
                    scores: Vec::new(),
                }));
            }
            return;
        };
        let score = |criterion: &RefitCriterion| {
            let name = &criterion.ranks_by(metric).name;
            match criterion.ranking {
                RefitRanking::Pooled => candidate.metrics.get(name).copied(),
                RefitRanking::FoldMean => {
                    target.and_then(|target| context.mean_of_folds(name, target))
                }
            }
            .filter(|score| score.is_finite())
        };
        let best = [RefitCriterion::best(1)];
        let criteria = match self.criteria.as_slice() {
            [] => &best[..],
            criteria => criteria,
        };
        let objective = criteria[0].ranks_by(metric).objective;
        let scores = criteria.iter().map(score).collect::<Vec<_>>();
        let id = candidate.candidate_id.clone();
        let index = self.fits.partition_point(|(other, fit)| {
            let groups = fit.group.left_out.cmp(&self.group.left_out);
            let order = groups.then_with(|| compare_defined(objective, fit.scores[0], scores[0]));
            match self.declaration_order {
                true => order.is_le(),
                false => {
                    let order = order.then_with(|| crate::selection::compare_ids(other, &id));
                    order.is_lt()
                }
            }
        });
        let model = self.group.written_model;
        let mut better = self.fits[..index].iter();
        let leads = self.each_written_model
            && model.is_some()
            && better.all(|(_, fit)| fit.group.written_model != model);
        if index < self.limit || leads || self.criteria.len() > 1 {
            if !self.retain_ranked_results {
                // In a top-k run only the winner contributes full node results.
                // Other refits use their context and separately captured OOF rows.
                if index != 0 {
                    results = Vec::new();
                } else if let Some((_, previous)) = self.fits.first_mut() {
                    previous.results = Vec::new();
                }
            }
            let fit = FitCv {
                context,
                results,
                group: self.group,
                scores,
            };
            self.fits.insert(index, (id, Box::new(fit)));
            let places = (0..self.fits.len()).collect::<Vec<_>>();
            let others = (1..self.criteria.len()).flat_map(|at| self.best_of(at, metric, &places));
            let others = others.collect::<std::collections::BTreeSet<_>>();
            for index in (self.limit..self.fits.len()).rev() {
                if !self.leads_its_model(index) && !others.contains(&index) {
                    self.fits.remove(index);
                }
            }
        }
    }
}

fn resolve_candidates<F>(
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: u64,
    selection_metric: RegressionMetricKind,
    mut retained: Option<&mut RetainedCv>,
    run_fit_cv: &mut F,
) -> crate::Result<ResolvedRefitVariant>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> crate::Result<Vec<NodeResult>>,
{
    if !models.is_empty() || plan.variants.len() > 1 {
        let selected = crate::runtime::rank_cv_plans(
            plan,
            models,
            run_id,
            Some(root_seed),
            &selection_metric.into(),
            None,
            retained.as_deref_mut(),
            run_fit_cv,
        )?;
        if let Some(selected) = selected {
            let mut resolved = resolved_from_selection(selected)?;
            if !models.is_empty() {
                resolved.pruned_plan = Some(pruned_plan_for_operator_variant(
                    plan,
                    models,
                    &resolved.variant_id,
                    root_seed,
                )?);
            }
            return Ok(resolved);
        }
        // Without scores there is no choice between the operators. The plan
        // that holds all of them runs, as in the published releases.
        if !models.is_empty() {
            if let Some(retained) = retained.as_deref_mut() {
                retained.unscored_default = None;
            }
            return resolve_candidates(
                plan,
                &[],
                run_id,
                root_seed,
                selection_metric,
                retained,
                run_fit_cv,
            );
        }
    }
    let variant_id = plan
        .variants
        .first()
        .map(|variant| variant.variant_id.clone())
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("execution plan has no variants to refit".to_string())
        })?;
    Ok(unranked_variant(variant_id))
}

fn unranked_variant(variant_id: VariantId) -> ResolvedRefitVariant {
    ResolvedRefitVariant {
        ranked_variant_ids: Vec::new(),
        variant_id,
        loser_validation_reports: Vec::new(),
        loser_validation_predictions: Vec::new(),
        pruned_plan: None,
        winner_variant_label: None,
        failed: Default::default(),
        variant_records: Vec::new(),
    }
}

/// The winning validation context and node results, plus the contexts
/// required by additional REFITs. No fitted state crosses variant boundaries.
pub struct PreparedRefit {
    pub resolved: ResolvedRefitVariant,
    /// Its [`RunContext::node_timings`] also list the FIT_CV calls of the
    /// other variants, each under its own variant ID.
    pub context: RunContext,
    pub results: Vec<NodeResult>,
    pub additional: Vec<(VariantId, RunContext)>,
}

/// Prepare REFIT without fitting a selected model's folds a second time.
/// The caller runs only REFIT and then calls RunContext::collect_refit_scores.
/// Unranked plans still execute one FIT_CV for their chosen variant.
#[allow(clippy::too_many_arguments)]
pub fn prepare_refit_with_scheduler<F>(
    plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: u64,
    metric: RegressionMetricKind,
    pinned: Option<VariantId>,
    top_k: usize,
    mut run_fit_cv: F,
) -> crate::Result<PreparedRefit>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> crate::Result<Vec<NodeResult>>,
{
    let mut retained = RetainedCv {
        limit: top_k.max(1),
        ..Default::default()
    };
    let resolved = if let Some(id) = pinned {
        if !plan.variants.iter().any(|variant| variant.variant_id == id) {
            return Err(DagMlError::RuntimeValidation(format!(
                "unknown variant `{id}` for plan `{}`",
                plan.id
            )));
        }
        unranked_variant(id)
    } else {
        resolve_candidates(
            plan,
            models,
            run_id,
            root_seed,
            metric,
            Some(&mut retained),
            &mut run_fit_cv,
        )?
    };
    if let Some(first) = retained.unscored_default {
        // Parameter selection without any host targets keeps the plan's
        // documented default variant. Its original fold run is still valid.
        let mut context = first.context;
        context.node_timings = retained.node_timings;
        return Ok(PreparedRefit {
            resolved,
            context,
            results: first.results,
            additional: Vec::new(),
        });
    }
    if resolved.ranked_variant_ids.is_empty() {
        let mut context = RunContext::new(run_id.clone(), Some(root_seed));
        context.variant_id = Some(resolved.variant_id.clone());
        let results = run_fit_cv(plan, &mut context)?;
        context.collect_cross_fold_validation_scores_for_target(plan, &metric.into(), None)?;
        return Ok(PreparedRefit {
            resolved,
            context,
            results,
            additional: Vec::new(),
        });
    }

    // Only the final decision authorizes using a context for REFIT.
    let ranked = resolved.ranked_variant_ids.iter().take(retained.limit);
    if !retained
        .fits
        .iter()
        .map(|(_, fit)| fit.context.variant_id.as_ref())
        .eq(ranked.map(Some))
    {
        return Err(DagMlError::RuntimeValidation(
            "retained validation contexts disagree with the selection ranking".into(),
        ));
    }
    let mut fits = retained.fits.into_iter();
    let (_, winner) = fits.next().ok_or_else(|| {
        DagMlError::RuntimeValidation("missing selected validation context".into())
    })?;
    let additional = resolved
        .ranked_variant_ids
        .iter()
        .skip(1)
        .cloned()
        .zip(fits.map(|(_, fit)| fit.context))
        .collect();
    let mut context = winner.context;
    context.node_timings = retained.node_timings;
    Ok(PreparedRefit {
        resolved,
        context,
        results: winner.results,
        additional,
    })
}

impl crate::OofAverageBlock {
    /// Present one aggregate and its evidence through the shared host result protocol.
    pub fn result_frame(&self) -> serde_json::Value {
        let mut frame = serde_json::json!({
            "node_id": self.predictions.producer_node,
            "aggregated_predictions": [self.predictions],
            "regression_targets": [self.y_true],
        });
        if let Some(probabilities) = &self.classification_probabilities {
            frame["classification_probabilities"] = serde_json::json!([probabilities]);
        }
        frame
    }
}

/// Project a non-selected variant's validation evidence for display.
///
/// Each fold and each OOF average (including the weighted average when
/// present) keeps its paired targets, variant ID and content label. These
/// frames never feed a training or feature path.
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
        let mut frame = serde_json::json!({
            "node_id": block.producer_node,
            "variant_id": variant_id,
            "variant_label": captured.variant_label,
            "predictions": [block],
            "regression_targets": [target],
        });
        if let Some(probabilities) = captured.classification_probabilities.iter().find(|p| {
            p.producer_node == block.producer_node
                && p.producer_port == block.producer_port
                && p.fold_id == block.fold_id
        }) {
            frame["classification_probabilities"] = serde_json::json!([probabilities]);
        }
        frames.push(frame);
    }
    for oof in &captured.oof_averages {
        let mut frame = oof.result_frame();
        frame["variant_id"] = serde_json::json!(variant_id);
        frame["variant_label"] = serde_json::json!(captured.variant_label);
        frames.push(frame);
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

    let PreparedRefit {
        resolved,
        context: mut ctx,
        results: fit_cv_results,
        additional,
    } = prepare_refit_with_scheduler(
        plan,
        operator_variant_models,
        &run_id,
        root_seed,
        metric,
        None,
        refit_top_k,
        |candidate, ctx| {
            ctx.resource_limits = resource_limits.clone();
            SequentialScheduler.execute_campaign_phase_with_data_provider(
                candidate,
                runtime_controllers,
                data_provider,
                ctx,
                Phase::FitCv,
            )
        },
    )?;
    let selected_variant_id = resolved.variant_id;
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

    ctx.collect_refit_scores(metric)?;
    let mut scores = ctx.build_score_set(refit_plan.id.clone(), None);
    crate::finalize_variant_scores(
        &mut scores,
        &refit_plan.id,
        winner_variant_label.as_deref(),
        loser_validation_reports,
        resolved.failed.variants,
    );

    let mut node_results = fit_cv_results;
    node_results.extend(refit_results);
    for (variant_id, mut extra_ctx) in additional {
        let extra_pruned_plan = if !operator_variant_models.is_empty() {
            Some(pruned_plan_for_operator_variant(
                plan,
                operator_variant_models,
                &variant_id,
                root_seed,
            )?)
        } else {
            None
        };
        let extra_plan = extra_pruned_plan.as_ref().unwrap_or(refit_plan);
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
        // Its FIT_CV calls are already in the list.
        let refits = |call: &&crate::NodeTiming| call.phase == Phase::Refit;
        let refit_calls = extra_ctx.node_timings.iter().filter(refits);
        ctx.node_timings.extend(refit_calls.cloned());
        if let Some(mut extra_scores) = extra_ctx.build_score_set(refit_plan.id.clone(), None) {
            for report in &mut extra_scores.reports {
                report.variant_label = additional_variant_labels.get(&variant_id).cloned();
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
        node_results.push(oof.result_frame());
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
            "selected_refit_variant_ids": std::iter::once(&selected_variant_id).chain(resolved.ranked_variant_ids.iter().skip(1).take(refit_top_k.saturating_sub(1))).collect::<Vec<_>>(),
            "variant_catalog": plan.variants,
            "node_timings": ctx.node_timings(),
    });
    if let Some(warning) = resolved.failed.warning {
        payload["warnings"] = serde_json::json!([warning]);
    }
    if !resolved.variant_records.is_empty() {
        payload["variant_records"] = serde_json::to_value(resolved.variant_records)?;
    }
    if !ctx.mixed_columns().is_empty() {
        payload["mixed_columns"] = serde_json::to_value(ctx.mixed_columns())?;
    }
    Ok(CvRefitRun {
        payload,
        refit_artifacts,
    })
}
