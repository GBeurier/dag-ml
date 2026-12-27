pub(crate) fn parse_selection_metric(request: &TrainingRequest) -> Result<RegressionMetricKind> {
    let metric = regression_metric_by_name(&request.options.selection.metric.name)?;
    if request.options.selection.metric.objective != metric.objective() {
        return Err(DagMlError::RuntimeValidation(format!(
            "selection metric `{}` has objective {:?}, expected {:?}",
            metric.name(),
            request.options.selection.metric.objective,
            metric.objective()
        )));
    }
    Ok(metric)
}

fn regression_metric_by_name(name: &str) -> Result<RegressionMetricKind> {
    RegressionMetricKind::from_name(name).ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "native training does not support selection metric `{name}`"
        ))
    })
}

fn validate_selection_prediction_kind(
    metric: RegressionMetricKind,
    prediction_kind: PredictionKind,
) -> Result<()> {
    RegressionMetricKind::resolve_for_prediction_kind(
        metric.name(),
        metric.objective(),
        prediction_kind,
    )
    .map(|_| ())
}

fn effective_selection_metric_level(request: &TrainingRequest) -> Result<PredictionLevel> {
    let campaign_level = request.campaign.aggregation_policy.selection_metric_level;
    if request
        .options
        .selection
        .required_metric_level
        .is_some_and(|level| level != campaign_level)
    {
        return Err(DagMlError::RuntimeValidation(
            "selection required_metric_level differs from campaign selection_metric_level"
                .to_string(),
        ));
    }
    if request.options.selection.evaluation_scope != Some(EvaluationScope::Oof) {
        return Err(DagMlError::RuntimeValidation(
            "native training V1 requires selection.evaluation_scope=oof".to_string(),
        ));
    }
    if request.options.selection.reduction_id.is_some() {
        return Err(DagMlError::RuntimeValidation(
            "native training V1 does not execute selection reduction_id".to_string(),
        ));
    }
    if request.options.selection.stacking_fit_contract.is_some() {
        return Err(DagMlError::RuntimeValidation(
            "native training V1 does not execute selection stacking_fit_contract".to_string(),
        ));
    }
    if !request.options.selection.require_finite {
        return Err(DagMlError::RuntimeValidation(
            "native training V1 requires selection.require_finite=true".to_string(),
        ));
    }
    if request.options.refit_strategy == Some(RefitStrategy::RefitEnsemble) {
        return Err(DagMlError::RuntimeValidation(
            "native training V1 does not implement refit_ensemble".to_string(),
        ));
    }
    match (
        request.options.refit,
        request.options.selection.refit_slot_plan.as_ref(),
    ) {
        (false, Some(_)) => Err(DagMlError::RuntimeValidation(
            "no-refit native training forbids selection.refit_slot_plan".to_string(),
        )),
        (true, Some(slot))
            if slot.strategy != RefitStrategy::RefitOne
                || slot.member_count != 1
                || slot.selection_level != campaign_level
                || slot.selection_metric != request.options.selection.metric
                || slot.reduction_id.is_some() =>
        {
            Err(DagMlError::RuntimeValidation(
                "selection.refit_slot_plan is not the exact native refit_one slot".to_string(),
            ))
        }
        _ => Ok(campaign_level),
    }
}

fn validate_selected_rerun_reports(
    retained: &[crate::metrics::RegressionMetricReport],
    rerun: &[crate::metrics::RegressionMetricReport],
    selected_variant_id: &VariantId,
    kinds: &crate::runtime::TrainingScoreKinds,
) -> Result<()> {
    let mut retained = retained
        .iter()
        .filter(|report| report.variant_id.as_ref() == Some(selected_variant_id))
        .cloned()
        .collect::<Vec<_>>();
    let mut rerun = rerun
        .iter()
        .filter(|report| report.partition == PredictionPartition::Validation)
        .cloned()
        .map(|mut report| {
            report.variant_id = Some(selected_variant_id.clone());
            report.variant_label = None;
            report
        })
        .collect::<Vec<_>>();
    // A durable native HPO resume state records the one sample-level OOF
    // average that terminalized each native trial, rather than inventing a
    // free per-fold score transcript.  In that explicit contract, compare the
    // selected rerun against precisely those terminal report identities.  The
    // ordinary path retains every validation report and therefore continues to
    // require exact full-report coverage below.
    let terminal_oof_only = retained.iter().all(|report| {
        report.partition == PredictionPartition::Validation
            && report
                .fold_id
                .as_ref()
                .is_some_and(|fold| fold.as_str() == "avg")
            && report.level == PredictionLevel::Sample
    });
    if terminal_oof_only {
        rerun.retain(|actual| {
            retained.iter().any(|expected| {
                expected.producer_node == actual.producer_node
                    && expected.producer_port == actual.producer_port
                    && expected.fold_id == actual.fold_id
                    && expected.prediction_id == actual.prediction_id
                    && expected.level == actual.level
            })
        });
    }
    let sort = |reports: &mut Vec<crate::metrics::RegressionMetricReport>| {
        reports.sort_by(|left, right| {
            (
                &left.producer_node,
                &left.producer_port,
                &left.fold_id,
                &left.prediction_id,
                &left.level,
            )
                .cmp(&(
                    &right.producer_node,
                    &right.producer_port,
                    &right.fold_id,
                    &right.prediction_id,
                    &right.level,
                ))
        });
    };
    sort(&mut retained);
    sort(&mut rerun);
    if retained.is_empty()
        || retained.len() != rerun.len()
        || retained
            .iter()
            .zip(&rerun)
            .any(|(left, right)| !reports_match_rerun_tolerance(left, right, kinds))
    {
        return Err(DagMlError::RuntimeValidation(
            "selected variant FIT_CV rerun diverged from the reports that justified SELECT"
                .to_string(),
        ));
    }
    Ok(())
}

/// Native numerical libraries may differ by one rounding unit across a fresh
/// process/context.  Preserve report identity exactly, while comparing the
/// numeric evidence with the same tight tolerance used for portable replay.
fn reports_match_rerun_tolerance(
    left: &crate::metrics::RegressionMetricReport,
    right: &crate::metrics::RegressionMetricReport,
    kinds: &crate::runtime::TrainingScoreKinds,
) -> bool {
    left.prediction_id == right.prediction_id
        && left.producer_node == right.producer_node
        && left.producer_port == right.producer_port
        && left.variant_id == right.variant_id
        && left.variant_label == right.variant_label
        && left.partition == right.partition
        && left.fold_id == right.fold_id
        && left.level == right.level
        && left.row_count == right.row_count
        && left.target_width == right.target_width
        && left.grouping_key == right.grouping_key
        && left.target_names == right.target_names
        && training_metric_maps_match(right, left, kinds)
}

fn metric_maps_match(left: &BTreeMap<String, f64>, right: &BTreeMap<String, f64>) -> bool {
    left.len() == right.len()
        && left.iter().all(|(name, value)| {
            right.get(name).is_some_and(|other| {
                value.is_finite()
                    && other.is_finite()
                    && (value - other).abs() <= 1.0e-12 + 1.0e-12 * value.abs().max(other.abs())
            })
        })
}

// The primitive rescore defines the available supported metric keys. A bound native
// scalar output additionally requires its whole available family. Neither rule depends
// on a report's age, version, metric count or a compatibility profile.
fn training_metric_maps_match(
    rescored: &RegressionMetricReport,
    report: &RegressionMetricReport,
    kinds: &crate::runtime::TrainingScoreKinds,
) -> bool {
    if rescored.metric_profile != report.metric_profile {
        return false;
    }
    let kind = kinds.of(report);
    if report.target_domain.is_some()
        || !matches!(
            kind,
            Some(PredictionKind::RegressionPoint | PredictionKind::ClassLabel)
        )
    {
        return metric_maps_match(&rescored.metrics, &report.metrics);
    }
    let supplied = rescored
        .metrics
        .iter()
        .filter(|(name, _)| report.metrics.contains_key(*name))
        .map(|(name, value)| (name.clone(), *value))
        .collect::<BTreeMap<_, _>>();
    // The blocks of an outcome hold no distribution to compute these scores from again.
    let rescorable = |name: &String| {
        let mut further = kinds.further.iter();
        supplied.contains_key(name)
            || !further.any(|metric| metric.needs_probabilities() && metric.name() == name)
    };
    let reported = report.metrics.iter().filter(|(name, _)| rescorable(name));
    let reported = reported.map(|(name, value)| (name.clone(), *value));
    if !metric_maps_match(&supplied, &reported.collect()) {
        return false;
    }
    let mut required = [rescored.clone()];
    crate::runtime::retain_metric_families(kinds, &mut required);
    let observed_required = report
        .metrics
        .iter()
        .filter(|(name, _)| required[0].metrics.contains_key(*name))
        .map(|(name, value)| (name.clone(), *value))
        .collect::<BTreeMap<_, _>>();
    metric_maps_match(&required[0].metrics, &observed_required)
}

fn validate_selection_report_levels(
    reports: &[crate::metrics::RegressionMetricReport],
    producer: &NodeId,
    producer_port: &Option<String>,
    expected: PredictionLevel,
) -> Result<()> {
    let target_reports = reports
        .iter()
        .filter(|report| {
            &report.producer_node == producer
                && &report.producer_port == producer_port
                && report.level == expected
        })
        .collect::<Vec<_>>();
    if target_reports.is_empty() {
        return Err(DagMlError::RuntimeValidation(format!(
            "native SELECT target `{producer}` port {producer_port:?} has no reports at required metric level {expected:?}"
        )));
    }
    Ok(())
}

fn bind_selection_decision(
    decision: &mut SelectionDecision,
    request: &TrainingRequest,
    metric_level: PredictionLevel,
) -> Result<()> {
    decision.policy_id = request.options.selection.id.clone();
    decision.metric_level = Some(metric_level);
    decision.evaluation_scope = Some(EvaluationScope::Oof);
    decision.refit_slot_plan = request.options.selection.refit_slot_plan.clone();
    decision.reduction_id = None;
    decision.validate()
}

fn source_output_node(plan: &ExecutionPlan, source_index: u64) -> Result<&crate::graph::NodeSpec> {
    let nodes = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .filter(|node| {
            crate::training::is_terminal_kind(node)
                && node
                    .metadata
                    .get("source_index")
                    .and_then(serde_json::Value::as_u64)
                    == Some(source_index)
        })
        .collect::<Vec<_>>();
    match nodes.as_slice() {
        [node] => Ok(node),
        _ => Err(DagMlError::RuntimeValidation(format!(
            "selected source {source_index} must have exactly one terminal model"
        ))),
    }
}

fn source_index_of(union: &ExecutionPlan, producer: &NodeId) -> Result<u64> {
    let mut nodes = union.graph_plan.graph.nodes.iter();
    let node = nodes.find(|node| &node.id == producer);
    let index = node.and_then(|node| node.metadata.get("source_index"));
    index.and_then(serde_json::Value::as_u64).ok_or_else(|| {
        DagMlError::RuntimeValidation("operator selection producer has no source index".into())
    })
}

/// The rows on which the variants of a run are compared, by the rule of
/// [`common_rows`](crate::common_rows::common_rows).
#[derive(Clone, Debug, Default)]
pub(super) struct ComparedVariants {
    /// The training rows that a compared variant does not predict.
    uncompared: BTreeSet<SampleId>,
    /// The place of the variants that leave the comparison, the fullest first, and their number
    /// of rows without a score.
    left_out: BTreeMap<VariantId, (usize, usize)>,
}

impl ComparedVariants {
    pub(super) fn of(
        plan: &ExecutionPlan,
        producer: &NodeId,
        unpredicted: &crate::dsl::UnpredictedRows,
    ) -> Result<Self> {
        if unpredicted.scored(producer).is_none() {
            return Ok(Self::default());
        }
        let Some((union, models)) = crate::training::training_operator_union_plan(plan)? else {
            return Ok(Self::default());
        };
        let source_index = source_index_of(&union, producer)?;
        let scored = union.variants.iter().map(|variant| {
            let candidate =
                crate::runtime::pruned_plan_for_operator_models(&union, &models, variant)?;
            let target = source_output_node(&candidate, source_index)?;
            Ok(unpredicted.scored(&target.id).unwrap_or_default())
        });
        let scored = scored.collect::<Result<Vec<_>>>()?;
        let Some(common) = crate::common_rows::common_rows(&scored) else {
            return Ok(Self::default());
        };
        let all = unpredicted.validated();
        let mut others = Vec::new();
        for rows in common.left_out.iter().map(|place| &scored[*place]) {
            if !others.contains(&rows) {
                others.push(rows);
            }
        }
        others.sort_by_key(|rows| all.len() - rows.len());
        let left_out = common.left_out.iter().map(|place| {
            let rows = &scored[*place];
            let order = others.iter().take_while(|other| **other != rows).count();
            let id = union.variants[*place].variant_id.clone();
            (id, (order + 1, all.len() - rows.len()))
        });
        let kept = scored.iter().enumerate();
        let kept = kept.filter(|(place, _)| !common.left_out.contains(place));
        let compared = kept.flat_map(|(_, rows)| rows).cloned();
        let compared = compared.collect::<BTreeSet<_>>();
        Ok(Self {
            uncompared: compared.difference(&common.rows).cloned().collect(),
            left_out: left_out.collect(),
        })
    }

    fn place(&self, variant: &VariantId) -> (usize, usize) {
        self.left_out.get(variant).copied().unwrap_or_default()
    }

    /// The rows that the choice of `selected` did not read.
    pub(super) fn uncompared(&self, selected: &VariantId) -> &BTreeSet<SampleId> {
        static EVERY_ROW: BTreeSet<SampleId> = BTreeSet::new();
        match self.place(selected) {
            (0, _) => &self.uncompared,
            _ => &EVERY_ROW,
        }
    }
}

/// Reuse the native OOF scorer for each compiler-pruned candidate. Selection
/// remains a full native ranking of the one explicitly signed output source.
// Keep the explicit native selection coordinates together at this boundary.
#[allow(clippy::too_many_arguments)]
fn select_training_variants<F>(
    plan: &ExecutionPlan,
    run_id: &RunId,
    seed: u64,
    metric: RegressionMetricKind,
    producer: &NodeId,
    port: &str,
    level: PredictionLevel,
    retained: &mut crate::cv_refit::RetainedCv,
    compared: &ComparedVariants,
    mut fit: F,
) -> Result<Option<VariantSelectionOutcome>>
where
    F: FnMut(&ExecutionPlan, &mut RunContext) -> Result<Vec<NodeResult>>,
{
    let Some((union, models)) = crate::training::training_operator_union_plan(plan)? else {
        return crate::runtime::rank_cv_plans(
            plan,
            &[],
            run_id,
            Some(seed),
            metric,
            Some(crate::runtime::ScoreTarget {
                node: producer,
                port: Some(port),
                level,
                uncompared: &compared.uncompared,
            }),
            Some(retained),
            &mut fit,
        );
    };
    let source_index = source_index_of(&union, producer)?;
    let declaration_order =
        crate::selection::ties_follow_declaration(&union.graph_plan.graph.metadata);
    if declaration_order {
        retained.ties_in_declaration_order();
    }
    let every_row = BTreeSet::new();
    let mut scored = Vec::new();
    let mut reports = Vec::new();
    let mut predictions = Vec::new();
    let mut measured = Vec::new();
    let mut comparison = crate::runtime::Comparison::new(union.variants.len());
    for variant in &union.variants {
        let candidate = crate::runtime::pruned_plan_for_operator_models(&union, &models, variant)?;
        let target = source_output_node(&candidate, source_index)?;
        let written = target.metadata.get(crate::dsl::WRITTEN_MODEL_METADATA_KEY);
        let (place, missing) = compared.place(&variant.variant_id);
        retained.next_group(crate::cv_refit::CandidateGroup {
            written_model: written.and_then(serde_json::Value::as_u64),
            left_out: place,
        });
        let clock = crate::runtime::CallClock::start();
        let result = crate::runtime::rank_cv_plans(
            &candidate,
            &[],
            run_id,
            Some(seed),
            metric,
            Some(crate::runtime::ScoreTarget {
                node: &target.id,
                port: Some(crate::training::terminal_port(target, port)),
                level,
                uncompared: match place {
                    0 => &compared.uncompared,
                    _ => &every_row,
                },
            }),
            Some(retained),
            &mut fit,
        );
        let result = result.and_then(|result| {
            result.ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "operator source candidate has no complete native OOF score".into(),
                )
            })
        });
        let Some(result) = comparison.record(result, clock, variant, &candidate, &models)? else {
            continue;
        };
        let candidate = crate::selection::CandidateScore {
            candidate_id: variant.variant_id.to_string(),
            metrics: BTreeMap::from([(metric.name().to_string(), result.decision.selected_score)]),
            metadata: BTreeMap::new(),
        };
        scored.push((place, missing, variant, candidate));
        reports.extend(result.selection.validation_reports);
        predictions.extend(result.selection.variant_validation_predictions);
        measured.extend(result.selection.measured);
    }
    // When every compared candidate failed, the fullest of the other ones are ranked.
    let first = scored.iter().map(|(place, ..)| *place).min();
    let mut candidates = Vec::with_capacity(scored.len());
    for (place, missing, variant, candidate) in scored {
        if Some(place) == first {
            candidates.push(candidate);
        } else {
            let reason = crate::common_rows::not_compared(missing, "variants");
            comparison.leave_out(variant, reason);
        }
    }
    let (failed, variant_records) = comparison.close(candidates.len())?;
    let decision = crate::selection::rank_candidates(
        &SelectionPolicy {
            id: "selection:operator_source".into(),
            metric: SelectionMetric {
                name: metric.name().into(),
                objective: metric.objective(),
            },
            required_metric_level: None,
            require_finite: true,
            evaluation_scope: None,
            refit_slot_plan: None,
            requested_rank: None,
            stacking_fit_contract: None,
            reduction_id: None,
        },
        &candidates,
        declaration_order,
    )?;
    Ok(Some(VariantSelectionOutcome {
        selection: VariantSelection {
            selected_variant_id: VariantId::new(decision.selected_candidate_id.clone())?,
            validation_reports: reports,
            variant_validation_predictions: predictions,
            measured,
            failed,
            variant_records,
        },
        decision,
    }))
}

pub(crate) fn materialize_selected_variant(
    mut plan: ExecutionPlan,
    selected_variant_id: &VariantId,
) -> Result<ExecutionPlan> {
    let selected = plan
        .variants
        .iter()
        .find(|variant| &variant.variant_id == selected_variant_id)
        .cloned()
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "selected variant `{selected_variant_id}` is absent from plan"
            ))
        })?;
    let variant = VariantExecutionSpec::from_plan(&selected);
    variant.validate()?;
    for (node_id, node_plan) in &mut plan.node_plans {
        node_plan.params = variant.effective_params_for_node(node_id, &node_plan.params)?;
        node_plan.params_fingerprint = stable_json_fingerprint(&node_plan.params)?;
    }
    plan.validate()?;
    Ok(plan)
}
