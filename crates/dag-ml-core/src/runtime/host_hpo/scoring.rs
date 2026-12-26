fn host_hpo_score(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    variant: &VariantId,
    scores: &ScoreSet,
) -> Result<(f64, BTreeMap<String, f64>, crate::selection::CandidateScore)> {
    let target_node = request.target_for_plan(plan)?;
    let folds = plan.fold_set.as_ref().expect("validated host HPO FoldSet");
    let reports = scores
        .reports
        .iter()
        .filter(|report| {
            report.producer_node == *target_node
                && report_matches_statistical_policy(report, plan)
                && report.partition == PredictionPartition::Validation
                && report.fold_id.as_ref().is_some_and(|fold| {
                    if request.fold_score_reduction.is_some() {
                        folds.folds.iter().any(|item| &item.fold_id == fold)
                    } else {
                        fold.as_str() == "avg"
                            || (folds.folds.len() == 1 && fold == &folds.folds[0].fold_id)
                    }
                })
        })
        .collect::<Vec<_>>();
    let mut fold_scores = BTreeMap::new();
    if let Some(reduction) = request.fold_score_reduction {
        for report in &reports {
            let fold = report.fold_id.as_ref().expect("filtered fold");
            if fold_scores
                .insert(
                    fold.as_str().to_owned(),
                    host_hpo_metric(report, request.metric)?,
                )
                .is_some()
            {
                return Err(DagMlError::RuntimeValidation(
                    "host HPO has ambiguous fold score producers".into(),
                ));
            }
        }
        if fold_scores.len() != folds.folds.len() {
            return Err(DagMlError::RuntimeValidation(
                "host HPO requires every declared fold's native score".into(),
            ));
        }
        let score = reduce_host_hpo_fold_scores(&fold_scores, reduction, request.direction)?;
        let candidate = crate::selection::CandidateScore {
            candidate_id: variant.as_str().to_owned(),
            metrics: BTreeMap::from([(request.metric.name().to_owned(), score)]),
            metadata: BTreeMap::from([
                (
                    "host_hpo_fold_score_reduction".into(),
                    serde_json::to_value(reduction)?,
                ),
                (
                    "objective_fold_scores".into(),
                    serde_json::to_value(&fold_scores)?,
                ),
            ]),
        };
        Ok((score, fold_scores, candidate))
    } else {
        let [report] = reports.as_slice() else {
            return Err(DagMlError::RuntimeValidation(
                "host HPO requires exactly one native target OOF report".into(),
            ));
        };
        Ok((
            host_hpo_metric(report, request.metric)?,
            fold_scores,
            (*report).clone().into_candidate_score(variant.as_str())?,
        ))
    }
}

fn host_hpo_metric(
    report: &crate::metrics::RegressionMetricReport,
    metric: RegressionMetricKind,
) -> Result<f64> {
    report.refuse_undefined_fold_r2(metric.name())?;
    report
        .metrics
        .get(metric.name())
        .copied()
        .filter(|score| score.is_finite())
        .ok_or_else(|| {
            DagMlError::RuntimeValidation("host HPO has no finite requested metric".into())
        })
}

pub(super) fn reduce_host_hpo_fold_scores(
    scores: &BTreeMap<String, f64>,
    reduction: HostHpoFoldReduction,
    direction: crate::selection::MetricObjective,
) -> Result<f64> {
    if scores.is_empty() || scores.values().any(|score| !score.is_finite()) {
        return Err(DagMlError::RuntimeValidation(
            "host HPO fold reduction requires finite observed scores".into(),
        ));
    }
    let values = scores.values().copied();
    let score = match reduction {
        HostHpoFoldReduction::Mean => values.map(|value| value / scores.len() as f64).sum(),
        HostHpoFoldReduction::Best | HostHpoFoldReduction::RobustBest => match direction {
            crate::selection::MetricObjective::Minimize => values.fold(f64::INFINITY, f64::min),
            crate::selection::MetricObjective::Maximize => values.fold(f64::NEG_INFINITY, f64::max),
        },
    };
    if !score.is_finite() {
        return Err(DagMlError::RuntimeValidation(
            "host HPO fold reduction overflowed".into(),
        ));
    }
    Ok(score)
}

fn report_matches_statistical_policy(
    report: &crate::metrics::RegressionMetricReport,
    plan: &ExecutionPlan,
) -> bool {
    let policy = &plan.campaign.aggregation_policy;
    policy.grouping_key.is_none()
        || (report.level == policy.selection_metric_level
            && report.grouping_key == policy.grouping_key)
}
