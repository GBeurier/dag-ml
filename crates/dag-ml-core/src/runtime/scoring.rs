// Auto-split from the former monolithic `runtime.rs` (pure refactor).
use super::*;

/// Close variant-scoring evidence after a winner's refit. Only its reports
/// receive the winner label. Non-selected validation reports retain their
/// original identities, and can supply the entire score set if the winner
/// has no reports.
pub fn finalize_variant_scores(
    scores: &mut Option<ScoreSet>,
    plan_id: &str,
    winner_label: Option<&str>,
    non_selected_validation_reports: Vec<RegressionMetricReport>,
    failed_variants: Vec<crate::metrics::FailedVariant>,
) {
    if let Some(score_set) = scores {
        if let Some(label) = winner_label {
            for report in &mut score_set.reports {
                report.variant_label = Some(label.to_owned());
            }
        }
        score_set.reports.extend(non_selected_validation_reports);
        score_set.failed_variants = failed_variants;
    } else if !non_selected_validation_reports.is_empty() {
        *scores = Some(ScoreSet {
            schema_version: SCORE_SET_SCHEMA_VERSION,
            plan_id: plan_id.to_owned(),
            selection_metric: None,
            reports: non_selected_validation_reports,
            failed_variants,
        });
    }
}

pub(crate) const SCORE_METRICS: &[RegressionMetricKind] = &[
    RegressionMetricKind::Mse,
    RegressionMetricKind::Rmse,
    RegressionMetricKind::Mae,
    RegressionMetricKind::R2,
    RegressionMetricKind::Accuracy,
    RegressionMetricKind::BalancedAccuracy,
    RegressionMetricKind::F1,
];

const CLASS_METRICS: &[RegressionMetricKind] = &[
    RegressionMetricKind::Accuracy,
    RegressionMetricKind::BalancedAccuracy,
    RegressionMetricKind::F1,
];

fn unit_scoring(spec: &GlobalOofAggregationSpec) -> Scoring {
    let stored = match spec.class_labels {
        Some(_) => CLASS_METRICS,
        None => SCORE_METRICS,
    };
    spec.further.after(stored)
}

type OutputKinds = BTreeMap<(NodeId, Option<String>), crate::training::PredictionKind>;

/// Operation-local output kinds. None is admitted only for a sole declared prediction port.
#[derive(Clone, Debug, Default)]
pub(crate) struct TrainingScoreKinds {
    pub(crate) outputs: std::sync::Arc<OutputKinds>,
    pub(crate) binary_targets: Option<NodeId>,
    /// Metrics by which a stack ranks a producer. Its reports keep them for a later replay.
    pub(crate) ranking: BTreeSet<(NodeId, String)>,
    /// The graph declares a regression: an output without its own kind is a quantity.
    pub(crate) regression: bool,
    /// What ranks the models of this run or of a search, when every run does not store its score,
    /// with what it needs from the training rows.
    pub(crate) further: Scoring,
}

/// The measured values of these rows, from the first input that has them.
fn training_targets(
    plan: &ExecutionPlan,
    provider: &dyn RuntimeDataProvider,
    samples: &[SampleId],
) -> Result<Option<TrainingTargets>> {
    let nodes = plan.node_plans.values();
    for binding in nodes.flat_map(|node| &node.data_bindings) {
        if let Some(targets) = provider.training_targets(binding, samples)? {
            return Ok(Some(targets));
        }
    }
    Ok(None)
}

/// The measured values of the units of these rows, as the scores by unit read them.
fn targets_by_unit(
    targets: TrainingTargets,
    producer: &NodeId,
    spec: &GlobalOofAggregationSpec,
) -> Result<TrainingTargets> {
    let TrainingTargets {
        sample_ids,
        values,
        mask,
        names,
    } = targets;
    let values = Matrix::new(values, sample_ids.len()).ok_or_else(|| {
        DagMlError::RuntimeValidation("the training rows do not have the same targets".into())
    })?;
    let masks = mask.map(|mask| mask.chunks(names.len()).map(<[bool]>::to_vec).collect());
    let units = sample_ids.iter().cloned().map(PredictionUnitId::Sample);
    let truth = RegressionTargetBlock {
        level: PredictionLevel::Sample,
        unit_ids: units.collect(),
        values: values.clone(),
        validity_masks: masks,
        target_names: names.clone(),
    };
    // The values stand for the predictions: the units of a score come from a prediction.
    let block = PredictionBlock {
        prediction_id: None,
        producer_node: producer.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: None,
        sample_ids,
        values,
        target_names: names.clone(),
    };
    let truth =
        aggregate_scored_sample_block(&block, &truth, &spec.relations, &spec.policy)?.y_true;
    Ok(TrainingTargets {
        sample_ids: Vec::new(),
        values: truth.values.into_vec(),
        mask: truth.validity_masks.map(|masks| masks.concat()),
        names,
    })
}

impl RunContext {
    /// The mean over the folds of the validation scores of `target`.
    pub(crate) fn mean_of_folds(
        &self,
        metric: &str,
        target: super::ScoreTarget<'_>,
    ) -> Option<f64> {
        let reports = self.score_collector.iter().filter(|report| {
            report.partition == PredictionPartition::Validation
                && &report.producer_node == target.node
                && target
                    .port
                    .is_none_or(|port| report.producer_port.as_deref() == Some(port))
                && report.level == target.level
                && report.fold_id.as_ref().is_some_and(|fold| {
                    !matches!(fold.as_str(), "avg" | "w_avg" | "macro" | CV_SCORE)
                })
        });
        let scores = reports.map(|report| report.metrics.get(metric).copied());
        let scores = scores.collect::<Option<Vec<_>>>()?;
        (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64)
    }
}

impl TrainingScoreKinds {
    /// Score each report by this criterion too.
    pub(crate) fn selecting(mut self, criterion: &Criterion) -> Self {
        let stored = criterion.native();
        if !stored.is_some_and(RegressionMetricKind::is_always_scored) {
            self.further.add(criterion);
        }
        self
    }

    /// Read what a criterion needs from the measured values of the training rows of `plan`, once
    /// for every candidate. No fit sees it.
    ///
    /// - `rmse_scaled`: the spread of each target over the units that the selection counts. With
    ///   one fold, these are its training rows.
    /// - `specificity`: the classes of each target.
    pub(crate) fn measure_targets(
        &mut self,
        plan: &ExecutionPlan,
        provider: &dyn RuntimeDataProvider,
        producer: &NodeId,
    ) -> Result<()> {
        let metric = RegressionMetricKind::RmseScaled;
        let scaled = self.further.metrics.contains(&metric);
        let classes = self
            .further
            .metrics
            .contains(&RegressionMetricKind::Specificity);
        let all = plan
            .fold_set
            .as_ref()
            .map_or(&[][..], |set| &set.sample_ids);
        if classes {
            if let Some(targets) = training_targets(plan, provider, all)? {
                let (width, mask) = (targets.names.len(), targets.mask.as_deref());
                let classes = crate::metrics::target_classes(&targets.values, mask, width);
                self.further.classes = Some(classes.into());
            }
        }
        if !scaled {
            return Ok(());
        }
        let refuse = |place: &str, reason| {
            Err(DagMlError::RuntimeValidation(crate::metrics::no_choice(
                metric.name(),
                place,
                Some(reason),
            )))
        };
        let samples = match plan.fold_set.as_ref().map(|set| &set.folds[..]) {
            Some([fold]) => &fold.train_sample_ids,
            _ => all,
        };
        let Some(targets) = training_targets(plan, provider, samples)? else {
            let reason = "the data provider gives no measured value of the training rows";
            return refuse("", reason);
        };
        let names = targets.names.clone();
        let units = global_oof_aggregation_specs(plan, provider)?;
        let targets = match units.get(producer) {
            Some(spec) => targets_by_unit(targets, producer, spec)?,
            None => targets,
        };
        let scales =
            crate::metrics::target_scales(&targets.values, targets.mask.as_deref(), names.len());
        if let Some(constant) = scales.iter().position(|scale| *scale == 0.0) {
            let place = format!(" for the target `{}`", names[constant]);
            return refuse(&place, crate::metrics::reason::NO_SCALE);
        }
        self.further.scales = Some(scales.into());
        Ok(())
    }

    /// What the output of a report predicts, when the graph says it.
    pub(crate) fn of(
        &self,
        report: &RegressionMetricReport,
    ) -> Option<crate::training::PredictionKind> {
        let port = (report.producer_node.clone(), report.producer_port.clone());
        let quantity = crate::training::PredictionKind::RegressionPoint;
        let own = self.outputs.get(&port).copied();
        own.or(self.regression.then_some(quantity))
    }

    /// Binary targets are an explicit statement about the meaning of the
    /// cells. A matrix width alone cannot distinguish it from regression.
    pub(crate) fn bind_classification_report(
        &mut self,
        graph: &crate::graph::GraphSpec,
    ) -> Result<()> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Declaration {
            node_id: NodeId,
            profile: String,
        }
        if let Some(task) = graph.metadata.get("prediction_task") {
            if task != "regression" || graph.metadata.contains_key("classification_report") {
                return Err(DagMlError::RuntimeValidation(format!(
                    "prediction_task accepts `regression`, without a classification report; found {task}"
                )));
            }
            self.regression = true;
        }
        let Some(value) = graph.metadata.get("classification_report") else {
            return Ok(());
        };
        let declaration: Declaration = serde_json::from_value(value.clone())?;
        let node = graph
            .nodes
            .iter()
            .find(|node| node.id == declaration.node_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation("unknown classification report producer".into())
            })?;
        if declaration.profile != crate::metrics::BINARY_TARGETS_PROFILE
            || node.kind != NodeKind::Model
            || node
                .ports
                .outputs
                .iter()
                .filter(|p| p.kind == PortKind::Prediction)
                .count()
                != 1
            || graph.metadata.contains_key("target_domain_policy")
            || self.outputs.iter().any(|((id, _), kind)| {
                id == &node.id && *kind != crate::training::PredictionKind::ClassLabel
            })
        {
            return Err(DagMlError::RuntimeValidation(
                "binary target classification requires one hard decision output with fixed labels"
                    .into(),
            ));
        }
        let native = self.further.metrics.iter().map(|metric| metric.name());
        let host = self.further.host.iter().map(|metric| metric.name());
        if let Some(metric) = native.chain(host).next() {
            return Err(DagMlError::RuntimeValidation(format!(
                "a classification with several targets is ranked by `balanced_accuracy`, \
                 `accuracy` or `f1`, and not by `{metric}`"
            )));
        }
        self.binary_targets = Some(node.id.clone());
        Ok(())
    }
}

/// Bind only the decision port, including intermediate classifiers in a stacked graph.
pub(crate) fn bind_class_score_kind(
    kinds: &mut TrainingScoreKinds,
    node: &NodeId,
    port: &Option<String>,
) -> Result<()> {
    use crate::training::PredictionKind;

    let kind = std::sync::Arc::make_mut(&mut kinds.outputs)
        .entry((node.clone(), port.clone()))
        .or_insert(PredictionKind::ClassLabel);
    if *kind != PredictionKind::ClassLabel {
        return Err(DagMlError::RuntimeValidation(format!(
            "class decisions contradict the declared output kind of node `{node}`",
        )));
    }
    Ok(())
}

/// Generic metric requests are explicit. A scheduler may instead bind the
/// family independently for each declared or attested prediction output.
#[derive(Clone, Copy)]
pub(crate) enum ScoreMetrics<'a> {
    Requested(&'a [RegressionMetricKind]),
    Typed(&'a TrainingScoreKinds),
}

impl<'a> ScoreMetrics<'a> {
    pub(crate) fn binary_targets(self, node: &NodeId) -> bool {
        matches!(self, Self::Typed(kinds) if kinds.binary_targets.as_ref() == Some(node))
    }

    pub(crate) fn for_output(
        self,
        node: &NodeId,
        port: &Option<String>,
    ) -> (Scoring, Option<crate::training::PredictionKind>) {
        use crate::training::PredictionKind;
        match self {
            Self::Requested(metrics) => (metrics.into(), None),
            Self::Typed(kinds) => {
                let kind = if self.binary_targets(node) {
                    Some(PredictionKind::ClassLabel)
                } else {
                    kinds.outputs.get(&(node.clone(), port.clone())).copied()
                };
                let stored = match kind {
                    Some(PredictionKind::ClassLabel) => CLASS_METRICS,
                    // Numerical calculation reports stay generic until retention.
                    // Class IDs are nominal and cannot be scored as magnitudes.
                    _ => SCORE_METRICS,
                };
                (kinds.further.after(stored), kind)
            }
        }
    }
}

pub(crate) fn training_score_kinds(
    graph: &crate::graph::GraphSpec,
    outputs: &[crate::training::ResolvedTrainingOutput],
) -> TrainingScoreKinds {
    let mut kinds = BTreeMap::new();
    let operator_sources = graph.metadata.contains_key("training_operator_source_dsl");
    for output in outputs {
        if !matches!(
            output.prediction_kind,
            crate::training::PredictionKind::RegressionPoint
                | crate::training::PredictionKind::ClassLabel
        ) {
            continue;
        }
        let source_index = if operator_sources {
            graph
                .nodes
                .iter()
                .find(|node| node.id == output.node_id)
                .and_then(|node| node.metadata.get("source_index"))
        } else {
            None
        };
        for node in graph.nodes.iter().filter(|node| {
            node.id == output.node_id
                || (crate::training::is_terminal_kind(node)
                    && source_index
                        .is_some_and(|index| node.metadata.get("source_index") == Some(index)))
        }) {
            let port_name = crate::training::terminal_port(node, &output.port_name);
            if !node
                .ports
                .outputs
                .iter()
                .any(|port| port.kind == PortKind::Prediction && port.name == port_name)
            {
                continue;
            }
            kinds.insert(
                (node.id.clone(), Some(port_name.to_string())),
                output.prediction_kind,
            );
            let mut ports = node
                .ports
                .outputs
                .iter()
                .filter(|port| port.kind == PortKind::Prediction);
            if ports.next().is_some_and(|port| port.name == port_name) && ports.next().is_none() {
                kinds.insert((node.id.clone(), None), output.prediction_kind);
            }
        }
    }
    TrainingScoreKinds {
        outputs: kinds.into(),
        regression: graph
            .metadata
            .get("prediction_task")
            .is_some_and(|task| task == "regression"),
        ..Default::default()
    }
}

/// Filter report emission, retaining values and identities exactly. Unbound generic
/// intermediates have no prediction-kind contract here and remain unchanged.
pub(crate) fn retain_metric_families(
    kinds: &TrainingScoreKinds,
    reports: &mut [RegressionMetricReport],
) {
    for report in reports {
        if report.target_domain.is_some() {
            continue;
        }
        let Some(kind) = kinds.of(report) else {
            continue;
        };
        if !matches!(
            kind,
            crate::training::PredictionKind::RegressionPoint
                | crate::training::PredictionKind::ClassLabel
        ) {
            continue;
        }
        let node = report.producer_node.clone();
        let classes = kind == crate::training::PredictionKind::ClassLabel;
        report.retain_metrics(|name| {
            kinds.ranking.contains(&(node.clone(), name.to_string()))
                || RegressionMetricKind::from_name(name)
                    .is_none_or(|metric| metric.is_regression() != classes)
        });
    }
}

#[cfg(test)]
pub(crate) fn retain_training_metric_families(
    graph: &crate::graph::GraphSpec,
    outputs: &[crate::training::ResolvedTrainingOutput],
    reports: &mut [RegressionMetricReport],
) {
    retain_metric_families(&training_score_kinds(graph, outputs), reports);
}

/// Resolve the aggregation contracts that must run after all CV folds have emitted their OOF
/// rows.  A `Target` or `Group` unit is allowed to span folds; aggregating it inside an individual
/// fold would make the score depend on the splitter rather than on the declared semantic unit.
///
/// This is generic runtime machinery.  Hosts only attest relations and choose an existing
/// aggregation policy; no host-side reducer or domain-specific grouping is involved.
pub(crate) fn global_oof_aggregation_specs(
    plan: &ExecutionPlan,
    data_provider: &dyn RuntimeDataProvider,
) -> Result<BTreeMap<NodeId, GlobalOofAggregationSpec>> {
    let mut specs = BTreeMap::new();
    let resources = PhaseScopeResources {
        data_provider: Some(data_provider),
        ..Default::default()
    };
    for (node_id, node_plan) in &plan.node_plans {
        let policy = if plan.campaign.aggregation_policy.grouping_key.is_some() {
            if !node_plan
                .controller_capabilities
                .contains(&ControllerCapability::EmitsPredictions)
            {
                continue;
            }
            &plan.campaign.aggregation_policy
        } else {
            let Some(shape_plan) = &node_plan.shape_plan else {
                continue;
            };
            &shape_plan.aggregation_policy
        };
        if matches!(
            policy.aggregation_level,
            PredictionLevel::Observation | PredictionLevel::Sample
        ) || policy.selection_metric_level != policy.aggregation_level
        {
            continue;
        }
        policy.validate()?;
        let mut relations = coordinator_relations_for_node(node_plan, &resources)?;
        let before = match policy.grouping_key {
            Some(_) => nodes_before(plan, node_id),
            None => Vec::new(),
        };
        for source in &before {
            if relations.is_some() {
                break;
            }
            relations = coordinator_relations_for_node(source, &resources)?;
        }
        let mut relations = relations.ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "node `{node_id}` declares global {:?} aggregation but has no relation-attested data binding",
                policy.aggregation_level
            ))
        })?;
        if let Some(units) = experimental_units(plan)? {
            units.validate_relations(&relations)?;
        }
        let actual_fingerprint = crate::relation::relation_set_fingerprint(&relations)?;
        for binding in &node_plan.data_bindings {
            if (binding.require_relations || binding.relation_fingerprint.is_some())
                && binding.relation_fingerprint.as_deref() != Some(actual_fingerprint.as_str())
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{node_id}` global OOF aggregation relation fingerprint does not match binding `{}`",
                    binding.input_name
                )));
            }
        }
        if let Some(units) = experimental_units(plan)? {
            for source in std::iter::once(node_plan).chain(before) {
                for binding in &source.data_bindings {
                    if let Some(cohort) = data_provider.cv_test_cohort(binding)? {
                        units.validate_test_cohort(&cohort)?;
                        let ids = cohort.physical_sample_ids.iter().collect::<BTreeSet<_>>();
                        relations
                            .records
                            .retain(|record| !ids.contains(&record.sample_id));
                        relations
                            .records
                            .extend_from_slice(&cohort.relations.records);
                    }
                }
            }
            relations.validate()?;
        }
        specs.insert(
            node_id.clone(),
            GlobalOofAggregationSpec {
                class_labels: experimental_units(plan)?.and_then(|units| units.class_labels()),
                further: Scoring::default(),
                policy: policy.clone(),
                relations,
            },
        );
    }
    Ok(specs)
}

/// The nodes that a node reads, near ones first: a step that reads the data can come several
/// steps before the model.
fn nodes_before<'a>(plan: &'a ExecutionPlan, node_id: &NodeId) -> Vec<&'a NodePlan> {
    let mut before = Vec::<&NodePlan>::new();
    let mut read = vec![node_id];
    let edges = &plan.graph_plan.graph.edges;
    let mut next = 0;
    while let Some(node) = read.get(next).copied() {
        for edge in edges.iter().filter(|edge| edge.target.node_id == *node) {
            let source = &edge.source.node_id;
            if !read.contains(&source) {
                read.push(source);
                before.extend(plan.node_plans.get(source));
            }
        }
        next += 1;
    }
    before
}

/// Add target/group OOF reports after the normal sample-level OOF average has been reassembled.
/// The input average is already identity-checked across folds.  Ground truth is then collapsed only
/// when every member of an aggregate unit has the exact same target vector; averaging or voting
/// labels would be a data transformation, not an attested scoring operation, so it is refused.
pub(crate) fn apply_global_oof_aggregation(
    mut outcome: crate::metrics::CrossFoldValidation,
    specs: &BTreeMap<NodeId, GlobalOofAggregationSpec>,
) -> Result<crate::metrics::CrossFoldValidation> {
    if specs.is_empty() {
        return Ok(outcome);
    }
    let sample_averages = outcome.oof_averages.clone();
    for average in sample_averages {
        if average.predictions.level != PredictionLevel::Sample {
            continue;
        }
        let Some(spec) = specs.get(&average.predictions.producer_node) else {
            continue;
        };
        if spec.policy.grouping_key.is_some()
            && matches!(
                average.predictions.producer_port.as_deref(),
                Some("proba" | "probabilities")
            )
        {
            continue;
        }
        validate_independent_class_predictions(spec, &average.predictions.values)?;
        let sample_ids = average
            .predictions
            .unit_ids
            .iter()
            .map(|unit| match unit {
                PredictionUnitId::Sample(sample_id) => Ok(sample_id.clone()),
                _ => Err(DagMlError::OofValidation(format!(
                    "global OOF average for `{}` is not sample keyed",
                    average.predictions.producer_node
                ))),
            })
            .collect::<Result<Vec<_>>>()?;
        let sample_block = PredictionBlock {
            prediction_id: average.predictions.prediction_id.clone(),
            producer_node: average.predictions.producer_node.clone(),
            producer_port: average.predictions.producer_port.clone(),
            partition: average.predictions.partition.clone(),
            fold_id: average.predictions.fold_id.clone(),
            sample_ids,
            values: average.predictions.values.clone(),
            target_names: average.predictions.target_names.clone(),
        };
        let scored = aggregate_scored_sample_block(
            &sample_block,
            &average.y_true,
            &spec.relations,
            &spec.policy,
        )?;
        let report = score_units(spec, &scored)?;
        outcome.reports.push(report);
        if spec.policy.grouping_key.is_none() {
            outcome.oof_averages.push(scored);
        }
    }
    Ok(outcome)
}

/// The score of independent units, or of the groups or targets of a policy.
pub(crate) fn score_units(
    spec: &GlobalOofAggregationSpec,
    units: &OofAverageBlock,
) -> Result<RegressionMetricReport> {
    let (predicted, truth) = (&units.predictions, &units.y_true);
    match &spec.policy.grouping_key {
        Some(key) => {
            crate::metrics::score_independent_unit_block(predicted, truth, &unit_scoring(spec), key)
        }
        None => {
            let scoring = spec.further.after(SCORE_METRICS);
            crate::metrics::score_aggregate_block(predicted, truth, &scoring, false, None)
        }
    }
}

/// The score of the rows of `average` that are not in `left`, by independent unit when `units`
/// are given. These have their own `scoring`.
pub(crate) fn score_without_rows(
    average: &OofAverageBlock,
    left: &BTreeSet<SampleId>,
    scoring: &Scoring,
    binary: bool,
    units: Option<&BTreeMap<NodeId, GlobalOofAggregationSpec>>,
) -> Result<RegressionMetricReport> {
    let mut average = average.clone();
    let kept = average.predictions.unit_ids.iter().map(|unit| match unit {
        PredictionUnitId::Sample(id) => !left.contains(id),
        _ => true,
    });
    let kept = kept.collect::<Vec<_>>();
    fn keep<T>(rows: &mut Vec<T>, kept: &[bool]) {
        let mut kept = kept.iter();
        rows.retain(|_| kept.next().copied().unwrap_or(true));
    }
    let keep_rows = |rows: &mut Matrix| {
        let chosen = (0..rows.len()).filter(|row| kept.get(*row).copied().unwrap_or(true));
        *rows = rows.at(chosen);
    };
    keep(&mut average.predictions.unit_ids, &kept);
    keep_rows(&mut average.predictions.values);
    keep(&mut average.y_true.unit_ids, &kept);
    keep_rows(&mut average.y_true.values);
    if let Some(masks) = &mut average.y_true.validity_masks {
        keep(masks, &kept);
    }
    if let Some(units) = units {
        let mut outcome = crate::metrics::CrossFoldValidation::default();
        let node = average.predictions.producer_node.clone();
        outcome.oof_averages.push(average);
        let scored = apply_global_oof_aggregation(outcome, units)?;
        return scored.reports.into_iter().next().ok_or_else(|| {
            DagMlError::OofValidation(format!("the independent units of `{node}` have no score"))
        });
    }
    crate::metrics::score_average_block(&average, scoring, binary)
}

/// Reduce one sample-keyed prediction block and its sample-keyed ground truth
/// to the policy's statistical unit (target, relation group or relation
/// metadata unit). This is the single owner of that reduction for global OOF,
/// independent-unit scope reports and result writers.
///
/// Units keep the block's first-seen order. Ground truth is joined by sample
/// identity, never by row position: it must cover exactly the predicted
/// samples with compatible target names, and members of one unit must agree
/// on every observed column (masked cells never contribute). Relations only
/// attest unit membership; split groups and fold assignments are unchanged.
pub fn aggregate_scored_sample_block(
    block: &PredictionBlock,
    truth: &RegressionTargetBlock,
    relations: &Relations,
    policy: &AggregationPolicy,
) -> Result<OofAverageBlock> {
    policy.validate()?;
    if !sample_targets_match_block(block, truth) {
        return Err(DagMlError::OofValidation(format!(
            "ground truth for `{}` does not cover exactly its predicted samples",
            block.producer_node
        )));
    }
    if !block.target_names.is_empty()
        && !truth.target_names.is_empty()
        && block.target_names != truth.target_names
    {
        return Err(DagMlError::OofValidation(
            "prediction target names do not match target block names".to_string(),
        ));
    }
    let level = policy.aggregation_level;
    let grouping_key = policy.grouping_key.as_ref();
    let order =
        requested_unit_order_for_sample_block_with_key(level, grouping_key, relations, block)?;
    let predictions = aggregate_sample_predictions_by_unit(block, relations, policy, &order)?;
    let y_true = aggregate_oof_targets_by_unit(
        truth,
        &block.sample_ids,
        relations,
        level,
        grouping_key,
        &order,
    )?;
    Ok(OofAverageBlock {
        classification_probabilities: None,
        predictions,
        y_true,
    })
}

fn aggregate_oof_targets_by_unit(
    sample_targets: &RegressionTargetBlock,
    sample_ids: &[SampleId],
    relations: &Relations,
    level: PredictionLevel,
    grouping_key: Option<&crate::policy::AggregationGroupingKey>,
    requested_unit_order: &[PredictionUnitId],
) -> Result<RegressionTargetBlock> {
    sample_targets.validate_shape()?;
    if grouping_key.is_none() {
        sample_targets.require_complete_targets("global group/target OOF aggregation")?;
    }
    if sample_targets.level != PredictionLevel::Sample {
        return Err(DagMlError::OofValidation(
            "global OOF aggregation requires sample-level ground truth".to_string(),
        ));
    }
    let mut target_by_sample = BTreeMap::<SampleId, Vec<f64>>::new();
    for (unit, values) in sample_targets.unit_ids.iter().zip(&sample_targets.values) {
        let PredictionUnitId::Sample(sample_id) = unit else {
            return Err(DagMlError::OofValidation(
                "sample-level OOF ground truth contains a non-sample unit".to_string(),
            ));
        };
        if target_by_sample
            .insert(sample_id.clone(), values.to_vec())
            .is_some()
        {
            return Err(DagMlError::OofValidation(format!(
                "sample-level OOF ground truth duplicates sample `{sample_id}`"
            )));
        }
    }

    let width = sample_targets.values[0].len();
    let rows = sample_targets
        .unit_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect::<BTreeMap<_, _>>();
    let mut target_by_unit = BTreeMap::<PredictionUnitId, Vec<Option<f64>>>::new();
    let grouping_index = grouping_key
        .filter(|_| level == PredictionLevel::Group && !sample_ids.is_empty())
        .map(|key| key.index(relations))
        .transpose()?;
    let index = relations.index();
    for sample_id in sample_ids {
        let values = target_by_sample.get(sample_id).ok_or_else(|| {
            DagMlError::OofValidation(format!("missing ground truth for sample `{sample_id}`"))
        })?;
        let row = rows[&PredictionUnitId::Sample(sample_id.clone())];
        let unit = aggregation_unit_for_sample(level, &index, sample_id, grouping_index.as_ref())?;
        let observed = target_by_unit
            .entry(unit)
            .or_insert_with(|| vec![None; width]);
        for column in 0..width {
            if sample_targets
                .validity_masks
                .as_ref()
                .is_none_or(|masks| masks[row][column])
            {
                if observed[column].is_some_and(|previous| previous != values[column]) {
                    return Err(DagMlError::OofValidation(
                        "global OOF aggregate unit has conflicting ground truth".into(),
                    ));
                }
                observed[column] = Some(values[column]);
            }
        }
    }
    let selected = requested_unit_order
        .iter()
        .map(|unit| {
            target_by_unit.get(unit).ok_or_else(|| {
                DagMlError::OofValidation("aggregate unit has no member ground truth".into())
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let partial = selected.iter().any(|row| row.iter().any(Option::is_none));
    Ok(RegressionTargetBlock {
        validity_masks: partial.then(|| {
            selected
                .iter()
                .map(|row| row.iter().map(Option::is_some).collect())
                .collect()
        }),
        level,
        unit_ids: requested_unit_order.to_vec(),
        values: selected
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| value.unwrap_or(0.0))
                    .collect::<Vec<_>>()
            })
            .collect(),
        target_names: sample_targets.target_names.clone(),
    })
}

fn aggregation_unit_for_sample(
    level: PredictionLevel,
    index: &crate::relation::RelationIndex<'_>,
    sample_id: &SampleId,
    grouping_index: Option<&crate::policy::AggregationGroupIndex<'_>>,
) -> Result<PredictionUnitId> {
    match level {
        PredictionLevel::Sample => Ok(PredictionUnitId::Sample(sample_id.clone())),
        PredictionLevel::Target => index
            .target_for_sample(sample_id)
            .cloned()
            .map(PredictionUnitId::Target)
            .ok_or_else(|| {
                DagMlError::OofValidation(format!(
                    "sample `{sample_id}` is missing target id for global OOF aggregation"
                ))
            }),
        PredictionLevel::Group if grouping_index.is_some() => grouping_index
            .expect("checked index")
            .group_for_sample(sample_id)
            .map(PredictionUnitId::Group),
        PredictionLevel::Group => index
            .group_for_sample(sample_id)
            .cloned()
            .map(PredictionUnitId::Group)
            .ok_or_else(|| {
                DagMlError::OofValidation(format!(
                    "sample `{sample_id}` is missing group id for global OOF aggregation"
                ))
            }),
        PredictionLevel::Observation => Err(DagMlError::OofValidation(
            "global OOF aggregation cannot target observation level".to_string(),
        )),
    }
}

/// True when a Sample-level target block covers EXACTLY the prediction block's samples — the pairing
/// dag-ml's scoring requires (target units == prediction units). Lets one result carry several
/// sample-level blocks (e.g. refit's final-train + final-test), each with its own y_true.
pub(crate) fn sample_targets_match_block(
    block: &PredictionBlock,
    targets: &RegressionTargetBlock,
) -> bool {
    if targets.level != PredictionLevel::Sample || targets.unit_ids.len() != block.sample_ids.len()
    {
        return false;
    }
    let pairs = || targets.unit_ids.iter().zip(&block.sample_ids);
    if pairs().all(|(unit, row)| matches!(unit, PredictionUnitId::Sample(id) if id == row)) {
        return true;
    }
    let predicted = block.sample_ids.iter().collect::<NameFlags<_>>();
    targets.unit_ids.iter().all(|unit| match unit {
        PredictionUnitId::Sample(sample_id) => predicted.contains(sample_id),
        _ => false,
    })
}

/// Whether a test prediction has a row that a node could not compute.
pub(crate) fn has_failed_test_row(
    block: &PredictionBlock,
    failed: &BTreeMap<SampleId, String>,
) -> bool {
    let mut rows = block.sample_ids.iter();
    block.partition == PredictionPartition::Test && rows.any(|row| failed.contains_key(row))
}

/// Take rows out of a block. Whether others stay.
pub(crate) fn keep_rows(
    rows: &mut Vec<SampleId>,
    values: &mut Matrix,
    gone: impl Fn(&SampleId) -> bool,
) -> bool {
    let kept = rows.iter().enumerate();
    let kept = kept.filter(|(_, row)| !gone(row));
    *values = values.at(kept.map(|(row, _)| row));
    rows.retain(|row| !gone(row));
    !rows.is_empty()
}

/// Take these rows out of the test predictions.
pub(crate) fn leave_rows_out(
    predictions: &mut Vec<PredictionBlock>,
    probabilities: &mut Vec<ClassificationProbabilityBlock>,
    failed: &BTreeMap<SampleId, String>,
) {
    let gone = |row: &SampleId| failed.contains_key(row);
    let test = PredictionPartition::Test;
    predictions.retain_mut(|one| {
        one.partition != test || keep_rows(&mut one.sample_ids, &mut one.values, gone)
    });
    probabilities.retain_mut(|one| {
        one.partition != test || keep_rows(&mut one.sample_ids, &mut one.values, gone)
    });
}

/// Score a result's prediction blocks against the host-supplied `regression_targets` and push the
/// reports into the collector. Native scoring is gated purely on the host emitting targets: a run
/// that emits no `regression_targets` (every existing run) collects nothing, so behavior is
/// unchanged and the campaign fingerprint is untouched. Each Sample prediction block is paired with
/// the target block covering exactly its samples; unmatched blocks are unscored.
pub(crate) fn apply_result_scoring(
    result: &NodeResult,
    auxiliary_ports: &BTreeSet<String>,
    scoring: ScoreMetrics<'_>,
    collector: &mut Vec<RegressionMetricReport>,
    target_records: &mut Vec<RegressionTargetRecord>,
) -> Result<()> {
    if result.regression_targets.is_empty() {
        return Ok(());
    }
    for block in &result.predictions {
        // Auxiliary Prediction outputs can be consumed by downstream edges,
        // but cannot contribute an independent score or selection candidate.
        if block
            .producer_port
            .as_ref()
            .is_some_and(|port| auxiliary_ports.contains(port))
        {
            continue;
        }
        if let Some(targets) = result
            .regression_targets
            .iter()
            .find(|targets| sample_targets_match_block(block, targets))
        {
            let probability_blocks = result
                .classification_probabilities
                .iter()
                .filter(|candidate| {
                    candidate.producer_node == block.producer_node
                        && candidate.producer_port == block.producer_port
                        && candidate.partition == block.partition
                        && candidate.fold_id == block.fold_id
                        && same_names(&candidate.sample_ids, &block.sample_ids)
                })
                .collect::<Vec<_>>();
            if probability_blocks.len() > 1 {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` emitted ambiguous classification probability scores",
                    block.producer_node
                )));
            }
            let (asked, _) = scoring.for_output(&block.producer_node, &block.producer_port);
            let mut report = if scoring.binary_targets(&block.producer_node) {
                if !probability_blocks.is_empty() || result.lineage.target_domain.is_some() {
                    return Err(DagMlError::RuntimeValidation("binary indicators require hard decisions without a probability or learned label axis".into()));
                }
                crate::metrics::score_sample_block(block, targets, &asked, true, None)?
            } else if let Some(probabilities) = probability_blocks.first() {
                crate::metrics::score_with_class_probabilities(
                    block,
                    probabilities,
                    targets,
                    &asked,
                )?
            } else {
                crate::metrics::score_sample_block(block, targets, &asked, false, None)?
            };
            report.variant_id = result.lineage.variant_id.clone();
            report.target_domain = result.lineage.target_domain.clone();
            if report.target_domain.is_some() {
                let decision = |name: &str| matches!(name, "accuracy" | "balanced_accuracy" | "f1");
                report.metrics.retain(|name, _| decision(name));
                report.undefined_metrics.retain(|name, _| decision(name));
            }
            collector.push(report);
            // Retain y_true (tagged with its variant/fold/partition) so the OOF average can be
            // scored later, per-variant.
            target_records.push(RegressionTargetRecord {
                producer_node: block.producer_node.clone(),
                producer_port: block.producer_port.clone(),
                variant_id: result.lineage.variant_id.clone(),
                partition: block.partition.clone(),
                fold_id: block.fold_id.clone(),
                block: targets.canonicalized()?.into_owned(),
            });
        }
    }
    for block in &result.aggregated_predictions {
        if block
            .producer_port
            .as_ref()
            .is_some_and(|port| auxiliary_ports.contains(port))
        {
            continue;
        }
        let matching_targets = result
            .regression_targets
            .iter()
            .filter(|targets| {
                targets.level == block.level
                    && (block.target_names.is_empty()
                        || targets.target_names.is_empty()
                        || block.target_names == targets.target_names)
                    && same_names(&targets.unit_ids, &block.unit_ids)
            })
            .collect::<Vec<_>>();
        if let Some(targets) = matching_targets.first() {
            let canonical = targets.canonicalized()?;
            for candidate in matching_targets.iter().skip(1) {
                if candidate.canonicalized()? != canonical {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` emitted ambiguous targets for aggregated predictions",
                        block.producer_node
                    )));
                }
            }
            let (asked, _) = scoring.for_output(&block.producer_node, &block.producer_port);
            if scoring.binary_targets(&block.producer_node) {
                return Err(DagMlError::RuntimeValidation(
                    "binary indicator scoring requires sample-level observations".into(),
                ));
            }
            let mut report =
                crate::metrics::score_aggregate_block(block, targets, &asked, false, None)?;
            report.variant_id = result.lineage.variant_id.clone();
            report.target_domain = result.lineage.target_domain.clone();
            if report.target_domain.is_some() {
                let decision = |name: &str| matches!(name, "accuracy" | "balanced_accuracy" | "f1");
                report.metrics.retain(|name, _| decision(name));
                report.undefined_metrics.retain(|name, _| decision(name));
            }
            collector.push(report);
        }
    }
    Ok(())
}

/// The metrics by which the consumers of `producer` rank or weight its predictions. A selection
/// without a metric uses `rmse`.
pub(crate) fn ranking_metrics(plan: &ExecutionPlan, producer: &NodeId) -> BTreeSet<&'static str> {
    let graph = &plan.graph_plan.graph;
    let consumers = graph
        .edges
        .iter()
        .filter(|edge| edge.source.node_id == *producer)
        .map(|edge| &edge.target.node_id)
        .collect::<BTreeSet<_>>();
    graph
        .nodes
        .iter()
        .filter(|node| consumers.contains(&node.id))
        .flat_map(|node| {
            let selectors = node
                .metadata
                .get("selectors")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|selector| {
                    let field = |name| selector.get(name).filter(|value| !value.is_null());
                    let ranks = field("select").is_some_and(|select| select != "all")
                        || field("aggregate").is_some_and(|mode| mode == "weighted_mean");
                    let metric = field("metric").and_then(serde_json::Value::as_str);
                    metric.or(ranks.then_some("rmse"))
                });
            let fold = node
                .metadata
                .get(TEST_AGGREGATION)
                .filter(|rule| **rule != "mean")
                .map(|_| "rmse");
            let test = node
                .metadata
                .get(TEST_METRIC)
                .and_then(serde_json::Value::as_str)
                .or(fold);
            selectors.chain(test).collect::<Vec<_>>()
        })
        .filter_map(crate::metrics::describe_score_metric)
        .map(|metric| metric.canonical_name)
        .collect()
}

/// Add the scores that a stack ranks by to the validation reports of one model. The report of a
/// classifier holds class metrics only: numeric errors are then those of its class numbers, and
/// probability metrics need its distributions.
pub(crate) fn add_ranking_scores(
    plan: &ExecutionPlan,
    result: &NodeResult,
    kinds: &mut TrainingScoreKinds,
    reports: &mut [RegressionMetricReport],
) -> Result<()> {
    let metrics = ranking_metrics(plan, &result.node_id);
    if metrics.is_empty() {
        return Ok(());
    }
    kinds.ranking.extend(
        metrics
            .iter()
            .map(|metric| (result.node_id.clone(), (*metric).to_string())),
    );
    for report in reports.iter_mut().filter(|report| {
        report.partition == PredictionPartition::Validation
            && report.level == PredictionLevel::Sample
    }) {
        let numeric = metrics
            .iter()
            .filter(|metric| !report.metrics.contains_key(**metric))
            .filter(|metric| !report.undefined_metrics.contains_key(**metric))
            .filter_map(|metric| RegressionMetricKind::from_name(metric))
            .filter(|metric| !metric.needs_probabilities())
            .collect::<Vec<_>>();
        let scored = result.predictions.iter().find(|block| {
            block.producer_node == report.producer_node
                && block.producer_port == report.producer_port
                && block.partition == report.partition
                && block.fold_id == report.fold_id
        });
        if let (false, Some(block)) = (numeric.is_empty(), scored) {
            if let Some(targets) = result
                .regression_targets
                .iter()
                .find(|targets| sample_targets_match_block(block, targets))
            {
                let scored = score_regression_prediction_block(block, targets, &numeric)?;
                report.metrics.extend(scored.metrics);
                report.undefined_metrics.extend(scored.undefined_metrics);
            }
        }
        let attested = result
            .classification_probabilities
            .iter()
            .find(|block| {
                block.producer_node == report.producer_node
                    && block.producer_port == report.producer_port
                    && block.partition == report.partition
                    && block.fold_id == report.fold_id
            })
            .map(|block| (block.class_labels.clone(), &block.sample_ids, &block.values));
        // A signed classifier emits its distributions on a port of their own. Its labels are the
        // positions of the class columns.
        let signed = || {
            result
                .predictions
                .iter()
                .find(|block| {
                    block.producer_node == report.producer_node
                        && block.producer_port.as_deref() == Some("probabilities")
                        && block.partition == report.partition
                        && block.fold_id == report.fold_id
                })
                .map(|block| {
                    let classes = (0..block.values.width()).map(|id| id as f64);
                    (classes.collect(), &block.sample_ids, &block.values)
                })
        };
        let Some((class_labels, sample_ids, values)) = attested.or_else(signed) else {
            continue;
        };
        // The label of each row, `None` where the target has no value.
        let mut observed = BTreeMap::new();
        for targets in &result.regression_targets {
            if targets.level != PredictionLevel::Sample {
                continue;
            }
            let masks = targets.validity_masks.as_ref();
            for (index, (unit, row)) in targets.unit_ids.iter().zip(&targets.values).enumerate() {
                if let (PredictionUnitId::Sample(sample), [label]) = (unit, row) {
                    let known = masks.is_none_or(|masks| masks[index][0]);
                    observed.insert(sample, known.then_some(*label));
                }
            }
        }
        // A row without a target block leaves the distributions without a score.
        let labels = sample_ids
            .iter()
            .map(|sample| observed.get(sample).copied());
        let Some(labels) = labels.collect::<Option<Vec<Option<f64>>>>() else {
            continue;
        };
        let rows = ScoredRows {
            truth: &labels
                .iter()
                .map(|label| label.unwrap_or(0.0))
                .collect::<Vec<_>>(),
            mask: Some(&labels.iter().map(Option::is_some).collect::<Vec<_>>()),
            predicted: &[],
            width: 1,
            classes: None,
            class_labels: Some(&class_labels),
            probabilities: values.values(),
            scales: None,
        };
        let asked = metrics
            .iter()
            .copied()
            .filter_map(RegressionMetricKind::from_name);
        for metric in asked.filter(|metric| metric.needs_probabilities()) {
            let name = metric.name().to_string();
            match rows.score(metric, None) {
                Ok(score) => {
                    report.undefined_metrics.remove(&name);
                    report.metrics.insert(name, score);
                }
                Err(Undefined(reason)) => {
                    report.metrics.remove(&name);
                    report.undefined_metrics.insert(name, reason);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn apply_result_prediction_aggregation(
    plan: &ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    task: &NodeTask,
    result: &mut NodeResult,
    resources: &PhaseScopeResources<'_>,
) -> Result<()> {
    let has_observation_predictions = !result.observation_predictions.is_empty();
    let has_sample_predictions = !result.predictions.is_empty();
    if !has_observation_predictions && !has_sample_predictions {
        return Ok(());
    }
    let Some(shape_plan) = &task.node_plan.shape_plan else {
        if !has_observation_predictions {
            return Ok(());
        }
        return Err(DagMlError::RuntimeValidation(format!(
            "node `{}` emitted observation predictions but has no data/model shape plan for aggregation",
            task.node_plan.node_id
        )));
    };
    let policy = &shape_plan.aggregation_policy;
    if !policy.store_aggregated_predictions {
        return Ok(());
    }
    if policy.aggregation_level == PredictionLevel::Observation {
        return Ok(());
    }
    if !has_observation_predictions && policy.aggregation_level == PredictionLevel::Sample {
        return Ok(());
    }
    for targets in &result.regression_targets {
        targets.require_complete_targets("prediction aggregation")?;
    }

    let mut derived_sample_blocks = Vec::new();
    if !result.observation_predictions.is_empty() {
        let relations = coordinator_relations_for_task(task, resources)?;
        let sample_policy = observation_to_sample_policy(policy);
        for block in result.observation_predictions.clone() {
            let requested_sample_order =
                requested_sample_order_for_observation_block(plan, task, &block, &relations)?;
            let sample_block =
                if sample_policy.method == crate::policy::AggregationMethod::CustomController {
                    dispatch_custom_observation_aggregation(
                        plan,
                        controllers,
                        aggregation_task_id(
                            task,
                            &block.producer_node,
                            block.fold_id.as_ref(),
                            "obs_to_sample",
                        ),
                        block,
                        relations.clone(),
                        sample_policy.clone(),
                        requested_sample_order,
                    )?
                } else {
                    aggregate_observation_predictions(
                        &block,
                        &relations,
                        &sample_policy,
                        &requested_sample_order,
                    )?
                };
            derived_sample_blocks.push(sample_block);
        }
    }

    if policy.aggregation_level == PredictionLevel::Sample {
        result.predictions.extend(derived_sample_blocks);
        result.validate_for_task(task)?;
        return Ok(());
    }

    if !result.aggregated_predictions.is_empty() {
        // The controller emitted aggregated blocks itself, bypassing native
        // aggregation. They must still MATCH the node's aggregation policy
        // level — otherwise a block aggregated at the wrong unit level would be
        // accepted and scored against a mismatched policy.
        for block in &result.aggregated_predictions {
            if block.level != policy.aggregation_level {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` emitted aggregated predictions at level {:?} but its aggregation policy is {:?}",
                    task.node_plan.node_id, block.level, policy.aggregation_level
                )));
            }
        }
        result.validate_for_task(task)?;
        return Ok(());
    }

    let relations = coordinator_relations_for_task(task, resources)?;
    let sample_blocks = result
        .predictions
        .iter()
        .cloned()
        .chain(derived_sample_blocks)
        .collect::<Vec<_>>();
    for block in sample_blocks {
        let requested_unit_order =
            requested_unit_order_for_sample_block(policy.aggregation_level, &relations, &block)?;
        let aggregated = if policy.method == crate::policy::AggregationMethod::CustomController {
            dispatch_custom_sample_aggregation(
                plan,
                controllers,
                aggregation_task_id(
                    task,
                    &block.producer_node,
                    block.fold_id.as_ref(),
                    "sample_to_unit",
                ),
                block,
                relations.clone(),
                policy.clone(),
                requested_unit_order,
            )?
        } else {
            aggregate_sample_predictions_by_unit(&block, &relations, policy, &requested_unit_order)?
        };
        result.aggregated_predictions.push(aggregated);
    }
    result.validate_for_task(task)
}

pub(crate) fn observation_to_sample_policy(policy: &AggregationPolicy) -> AggregationPolicy {
    let mut sample_policy = policy.clone();
    sample_policy.aggregation_level = PredictionLevel::Sample;
    sample_policy
}

pub(crate) fn coordinator_relations_for_task(
    task: &NodeTask,
    resources: &PhaseScopeResources<'_>,
) -> Result<Relations> {
    coordinator_relations_for_node(&task.node_plan, resources)?.ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "node `{}` needs coordinator relations for prediction aggregation but no matching data provider/envelope carries relations",
            task.node_plan.node_id
        ))
    })
}

pub(crate) fn coordinator_relations_for_edge(
    plan: &ExecutionPlan,
    edge: &EdgeSpec,
    resources: &PhaseScopeResources<'_>,
) -> Result<Relations> {
    let target_plan = plan.node_plans.get(&edge.target.node_id).ok_or_else(|| {
        DagMlError::Planning(format!(
            "OOF edge target node `{}` has no node plan",
            edge.target.node_id
        ))
    })?;
    if let Some(relations) = coordinator_relations_for_node(target_plan, resources)? {
        return Ok(relations);
    }

    let source_plan = plan.node_plans.get(&edge.source.node_id).ok_or_else(|| {
        DagMlError::Planning(format!(
            "OOF edge source node `{}` has no node plan",
            edge.source.node_id
        ))
    })?;
    if let Some(relations) = coordinator_relations_for_node(source_plan, resources)? {
        return Ok(relations);
    }

    Err(DagMlError::RuntimeValidation(format!(
        "edge `{}.{}` -> `{}.{}` needs coordinator relations for aggregated OOF validation but neither endpoint has a relation-carrying data binding",
        edge.source.node_id,
        edge.source.port_name,
        edge.target.node_id,
        edge.target.port_name
    )))
}

pub(crate) fn coordinator_relations_for_node(
    node_plan: &NodePlan,
    resources: &PhaseScopeResources<'_>,
) -> Result<Option<Relations>> {
    coordinator_relations_for_node_excluding(node_plan, resources, &BTreeSet::new())
}

/// [`coordinator_relations_for_node`] without the bindings of `excluded`
/// inputs: a chart procedure role port holds a separate reference
/// population, whose relations are not the node's sample universe.
pub(crate) fn coordinator_relations_for_node_excluding(
    node_plan: &NodePlan,
    resources: &PhaseScopeResources<'_>,
    excluded: &BTreeSet<String>,
) -> Result<Option<Relations>> {
    let mut selected: Option<Relations> = None;
    for binding in &node_plan.data_bindings {
        if excluded.contains(&binding.input_name)
            || (!binding.require_relations && binding.relation_fingerprint.is_none())
        {
            continue;
        }
        let relations = if let Some(envelopes) = resources.data_envelopes {
            let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
            match envelopes.get(&key) {
                Some(envelope) => {
                    binding.validate_envelope(envelope)?;
                    envelope.coordinator_relations.clone()
                }
                None => None,
            }
        } else if let Some(data_provider) = resources.data_provider {
            data_provider.coordinator_relations(binding)?
        } else {
            None
        };
        let Some(relations) = relations else {
            // A binding that REQUIRES relations must resolve them. Silently
            // defaulting to empty exclusions (no excluded samples) would let a
            // leakage / branch / exclusion / aggregation policy run without the
            // relation set it depends on, so refuse instead of degrading.
            if binding.require_relations {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` binding `{}` requires coordinator relations but none were resolved",
                    node_plan.node_id, binding.input_name
                )));
            }
            continue;
        };
        if let Some(previous) = &selected {
            if previous != &relations {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` has multiple non-identical coordinator relation sets",
                    node_plan.node_id
                )));
            }
        } else {
            selected = Some(relations);
        }
    }
    Ok(selected)
}

pub(crate) fn requested_sample_order_for_observation_block(
    plan: &ExecutionPlan,
    task: &NodeTask,
    block: &ObservationPredictionBlock,
    relations: &Relations,
) -> Result<Vec<SampleId>> {
    if block.partition == PredictionPartition::Validation {
        if let Some(sample_ids) = validation_view_sample_ids(task) {
            return Ok(sample_ids.into_iter().collect());
        }
        if let (Some(fold_set), Some(fold_id)) = (plan.fold_set.as_ref(), block.fold_id.as_ref()) {
            if let Some(fold) = fold_set.folds.iter().find(|fold| &fold.fold_id == fold_id) {
                return Ok(fold.validation_sample_ids.clone());
            }
        }
    }
    first_seen_samples_for_observations(block, relations)
}

pub(crate) fn first_seen_samples_for_observations(
    block: &ObservationPredictionBlock,
    relations: &Relations,
) -> Result<Vec<SampleId>> {
    let mut seen = BTreeSet::new();
    let mut sample_order = Vec::new();
    let index = relations.index();
    for observation_id in &block.observation_ids {
        let sample_id = index
            .sample_for_observation(observation_id)
            .ok_or_else(|| {
                DagMlError::OofValidation(format!(
                    "observation prediction `{observation_id}` has no sample relation"
                ))
            })?;
        if seen.insert(sample_id.clone()) {
            sample_order.push(sample_id.clone());
        }
    }
    Ok(sample_order)
}

pub(crate) fn requested_unit_order_for_sample_block(
    level: PredictionLevel,
    relations: &Relations,
    block: &PredictionBlock,
) -> Result<Vec<PredictionUnitId>> {
    requested_unit_order_for_sample_block_with_key(level, None, relations, block)
}

pub(crate) fn requested_unit_order_for_sample_block_with_key(
    level: PredictionLevel,
    grouping_key: Option<&crate::policy::AggregationGroupingKey>,
    relations: &Relations,
    block: &PredictionBlock,
) -> Result<Vec<PredictionUnitId>> {
    let mut seen = BTreeSet::new();
    let mut unit_order = Vec::new();
    let grouping_index = grouping_key
        .filter(|_| level == PredictionLevel::Group && !block.sample_ids.is_empty())
        .map(|key| key.index(relations))
        .transpose()?;
    let index = relations.index();
    for sample_id in &block.sample_ids {
        let unit_id =
            aggregation_unit_for_sample(level, &index, sample_id, grouping_index.as_ref())?;
        if seen.insert(unit_id.clone()) {
            unit_order.push(unit_id);
        }
    }
    Ok(unit_order)
}

pub(crate) fn aggregation_task_id(
    task: &NodeTask,
    producer_node: &NodeId,
    fold_id: Option<&FoldId>,
    stage: &str,
) -> String {
    let fold = fold_id
        .map(ToString::to_string)
        .unwrap_or_else(|| "nofold".to_string());
    format!(
        "aggregation:{}:{}:{}:{}:{}",
        task.run_id, task.node_plan.node_id, producer_node, fold, stage
    )
}

#[cfg(test)]
mod global_oof_tests {
    use super::*;
    use crate::aggregation::AggregatedPredictionBlock;
    use crate::ids::{ObservationId, TargetId};
    use crate::metrics::CrossFoldValidation;
    use crate::policy::AggregationMethod;
    use crate::relation::SampleRelation;
    use crate::relation::SampleRelationSet;

    fn sid(value: &str) -> SampleId {
        SampleId::new(value).unwrap()
    }

    fn target(value: &str) -> TargetId {
        TargetId::new(value).unwrap()
    }

    fn average(samples: &[(&str, f64, f64)]) -> OofAverageBlock {
        let sample_ids = samples
            .iter()
            .map(|(sample, _, _)| PredictionUnitId::Sample(sid(sample)))
            .collect::<Vec<_>>();
        OofAverageBlock {
            classification_probabilities: None,
            predictions: AggregatedPredictionBlock {
                prediction_id: Some("pred:model:avg".to_string()),
                producer_node: NodeId::new("model:classifier").unwrap(),
                producer_port: Some("prediction".to_string()),
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("avg").unwrap()),
                level: PredictionLevel::Sample,
                unit_ids: sample_ids.clone(),
                values: samples
                    .iter()
                    .map(|(_, prediction, _)| vec![*prediction])
                    .collect(),
                target_names: vec!["class".to_string()],
            },
            y_true: RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: sample_ids,
                values: samples.iter().map(|(_, _, truth)| vec![*truth]).collect(),
                target_names: vec!["class".to_string()],
            },
        }
    }

    fn target_relations() -> Relations {
        let mut first =
            SampleRelation::new(ObservationId::new("obs:fold0:s1").unwrap(), sid("sample:1"));
        first.target_id = Some(target("target:positive"));
        let mut second =
            SampleRelation::new(ObservationId::new("obs:fold1:s2").unwrap(), sid("sample:2"));
        second.target_id = Some(target("target:positive"));
        Relations::from(SampleRelationSet {
            records: vec![first, second],
        })
    }

    #[test]
    fn global_oof_vote_reduces_a_target_after_cross_fold_reassembly() {
        // `sample:1` and `sample:2` intentionally represent validation rows from different
        // folds.  The global step receives their already reassembled OOF rows and emits exactly
        // one target-level score, rather than trying to vote inside either fold.
        let specs = BTreeMap::from([(
            NodeId::new("model:classifier").unwrap(),
            GlobalOofAggregationSpec {
                class_labels: None,
                further: Scoring::default(),
                policy: AggregationPolicy {
                    aggregation_level: PredictionLevel::Target,
                    method: AggregationMethod::Vote,
                    selection_metric_level: PredictionLevel::Target,
                    ..AggregationPolicy::default()
                },
                relations: target_relations(),
            },
        )]);
        let outcome = apply_global_oof_aggregation(
            CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: vec![average(&[("sample:1", 1.0, 1.0), ("sample:2", 1.0, 1.0)])],
                fold_weights: Vec::new(),
            },
            &specs,
        )
        .unwrap();
        assert_eq!(outcome.reports.len(), 1);
        assert_eq!(outcome.reports[0].level, PredictionLevel::Target);
        assert_eq!(outcome.reports[0].row_count, 1);
        assert_eq!(outcome.oof_averages.len(), 2);
        assert_eq!(
            outcome.oof_averages[1].predictions.level,
            PredictionLevel::Target
        );
        assert_eq!(outcome.oof_averages[1].predictions.values, vec![vec![1.0]]);
    }

    #[test]
    fn global_oof_aggregation_refuses_conflicting_truth_inside_one_target() {
        let specs = BTreeMap::from([(
            NodeId::new("model:classifier").unwrap(),
            GlobalOofAggregationSpec {
                class_labels: None,
                further: Scoring::default(),
                policy: AggregationPolicy {
                    aggregation_level: PredictionLevel::Target,
                    method: AggregationMethod::Vote,
                    ..AggregationPolicy::default()
                },
                relations: target_relations(),
            },
        )]);
        let error = apply_global_oof_aggregation(
            CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: vec![average(&[("sample:1", 1.0, 1.0), ("sample:2", 1.0, 2.0)])],
                fold_weights: Vec::new(),
            },
            &specs,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("conflicting ground truth"), "{error}");
    }
}

/// Score real per-fold/Test/REFIT blocks at the explicit statistical grain.
/// These reports do not replace the sample-keyed feature/OOF buffers.
pub(crate) fn apply_independent_unit_scope_reports(
    mut outcome: crate::metrics::CrossFoldValidation,
    specs: &BTreeMap<NodeId, GlobalOofAggregationSpec>,
    blocks: &[PredictionBlock],
    targets: &[RegressionTargetRecord],
) -> Result<crate::metrics::CrossFoldValidation> {
    for block in blocks {
        let Some(spec) = specs.get(&block.producer_node) else {
            continue;
        };
        if spec.policy.grouping_key.is_none() {
            continue;
        }
        // `grouping_key` validates only with Group aggregation, so the shared
        // helper reduces at exactly the Group level used here before.
        let Some((units, record)) = units_of_block(spec, block, targets)? else {
            continue;
        };
        let mut report = score_units(spec, &units)?;
        report.variant_id = record.variant_id.clone();
        outcome.reports.push(report);
    }
    Ok(outcome)
}

/// One prediction and one measured value for each unit of a block, with the record of its
/// targets. None for a block that is not scored by unit or has no target.
pub(crate) fn units_of_block<'a>(
    spec: &GlobalOofAggregationSpec,
    block: &PredictionBlock,
    targets: &'a [RegressionTargetRecord],
) -> Result<Option<(OofAverageBlock, &'a RegressionTargetRecord)>> {
    if spec.policy.grouping_key.is_some()
        && matches!(
            block.producer_port.as_deref(),
            Some("proba" | "probabilities")
        )
    {
        return Ok(None);
    }
    validate_independent_class_predictions(spec, &block.values)?;
    let records = targets
        .iter()
        .filter(|record| {
            record.producer_node == block.producer_node
                && record.partition == block.partition
                && record.fold_id == block.fold_id
                && (record.producer_port.is_none() || record.producer_port == block.producer_port)
        })
        .collect::<Vec<_>>();
    let Some(record) = records.first() else {
        return Ok(None);
    }; // target-free PREDICT is never scored
    if records.iter().any(|other| other.block != record.block) {
        return Err(DagMlError::OofValidation(
            "ambiguous independent-unit target provenance".into(),
        ));
    }
    let units = aggregate_scored_sample_block(block, &record.block, &spec.relations, &spec.policy)?;
    Ok(Some((units, record)))
}

#[cfg(test)]
mod independent_unit_score_tests {
    use super::*;
    use crate::aggregation::AggregatedPredictionBlock;
    use crate::ids::{GroupId, ObservationId};
    use crate::policy::{AggregationGroupingKey, AggregationMethod};
    use crate::relation::SampleRelation;
    use crate::relation::SampleRelationSet;

    fn fixture(
        classification: bool,
    ) -> (BTreeMap<NodeId, GlobalOofAggregationSpec>, OofAverageBlock) {
        let node = NodeId::new("model:independent.units").unwrap();
        let samples = (1..=4)
            .map(|index| SampleId::new(format!("s{index}")).unwrap())
            .collect::<Vec<_>>();
        let relations = Relations::from(SampleRelationSet {
            records: samples
                .iter()
                .enumerate()
                .map(|(index, id)| {
                    let mut relation = SampleRelation::new(
                        ObservationId::new(format!("obs{index}")).unwrap(),
                        id.clone(),
                    );
                    relation.group_id = Some(GroupId::new("split_same").unwrap());
                    relation.metadata.insert(
                        "independent_unit_id".into(),
                        serde_json::json!(if index < 3 { "unit_a" } else { "unit_b" }),
                    );
                    relation
                })
                .collect(),
        });
        let policy = AggregationPolicy {
            aggregation_level: PredictionLevel::Group,
            selection_metric_level: PredictionLevel::Group,
            method: if classification {
                AggregationMethod::Vote
            } else {
                AggregationMethod::Mean
            },
            grouping_key: Some(AggregationGroupingKey::RelationMetadata {
                key: "independent_unit_id".into(),
            }),
            ..Default::default()
        };
        let ids = samples
            .into_iter()
            .map(PredictionUnitId::Sample)
            .collect::<Vec<_>>();
        let average = OofAverageBlock {
            classification_probabilities: None,
            predictions: AggregatedPredictionBlock {
                prediction_id: Some("prediction:units".into()),
                producer_node: node.clone(),
                producer_port: Some(if classification { "y_hat" } else { "predict" }.into()),
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("avg").unwrap()),
                level: PredictionLevel::Sample,
                unit_ids: ids.clone(),
                values: if classification {
                    vec![vec![0.0], vec![1.0], vec![0.0], vec![1.0]].into()
                } else {
                    vec![vec![1.0], vec![3.0], vec![5.0], vec![9.0]].into()
                },
                target_names: vec!["y".into()],
            },
            y_true: RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: ids,
                values: if classification {
                    vec![vec![0.0], vec![0.0], vec![0.0], vec![1.0]].into()
                } else {
                    vec![vec![1.0], vec![1.0], vec![1.0], vec![9.0]].into()
                },
                validity_masks: None,
                target_names: vec!["y".into()],
            },
        };
        (
            BTreeMap::from([(
                node,
                GlobalOofAggregationSpec {
                    class_labels: classification.then_some(vec![0.0, 1.0]),
                    further: Scoring::default(),
                    policy,
                    relations,
                },
            )]),
            average,
        )
    }

    #[test]
    fn repeated_observations_score_equal_independent_units_and_keep_sample_features() {
        let (specs, average) = fixture(false);
        let raw = average.clone();
        let outcome = apply_global_oof_aggregation(
            crate::metrics::CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: vec![average],
                fold_weights: Vec::new(),
            },
            &specs,
        )
        .unwrap();
        let report = &outcome.reports[0];
        assert_eq!(report.level, PredictionLevel::Group);
        assert_eq!(report.producer_node, raw.predictions.producer_node);
        assert_eq!(report.producer_port.as_deref(), Some("predict"));
        assert_eq!(report.fold_id.as_ref().unwrap().as_str(), "avg");
        assert_eq!(outcome.oof_averages, vec![raw]);
        assert_eq!(report.row_count, 2);
        assert_eq!(report.metrics["mse"], 2.0); // mean of (mean(1,3,5)-1)^2 and (9-9)^2, not row-wise 5
        assert_eq!(
            report.grouping_key,
            specs.values().next().unwrap().policy.grouping_key
        );
        assert!(specs
            .values()
            .next()
            .unwrap()
            .relations
            .records
            .iter()
            .all(|record| record.group_id.as_ref().unwrap().as_str() == "split_same"));
        assert_eq!(
            report
                .clone()
                .into_candidate_score("candidate")
                .unwrap()
                .metadata["grouping_key"]["key"],
            "independent_unit_id"
        );
    }

    #[test]
    fn classification_votes_real_labels_without_reducing_probability_feature_columns() {
        let (specs, average) = fixture(true);
        let mut probabilities = average.clone();
        probabilities.predictions.producer_port = Some("probabilities".into());
        probabilities.predictions.values = vec![
            vec![0.8, 0.2],
            vec![0.3, 0.7],
            vec![0.9, 0.1],
            vec![0.1, 0.9],
        ]
        .into();
        probabilities.predictions.target_names = vec!["class:0".into(), "class:1".into()];
        let originals = vec![average, probabilities];
        let outcome = apply_global_oof_aggregation(
            crate::metrics::CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: originals.clone(),
                fold_weights: Vec::new(),
            },
            &specs,
        )
        .unwrap();
        assert_eq!(outcome.oof_averages, originals);
        assert_eq!(outcome.reports.len(), 1);
        assert_eq!(outcome.reports[0].producer_port.as_deref(), Some("y_hat"));
        assert_ne!(
            outcome.reports[0].producer_port.as_deref(),
            Some("probabilities")
        );
        assert_eq!(
            outcome.reports[0].grouping_key,
            specs.values().next().unwrap().policy.grouping_key
        );
        assert!(outcome.reports[0].metrics.keys().all(|metric| {
            matches!(
                metric.split(':').next(),
                Some("accuracy" | "balanced_accuracy" | "f1")
            )
        }));
        for metric in ["accuracy", "balanced_accuracy", "f1"] {
            assert_eq!(outcome.reports[0].metrics[metric], 1.0);
        }
        let mut fractional_label = originals[0].clone();
        fractional_label.predictions.values[0][0] = 1.0 / 3.0;
        assert!(apply_global_oof_aggregation(
            crate::metrics::CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: vec![fractional_label],
                fold_weights: Vec::new(),
            },
            &specs,
        )
        .unwrap_err()
        .to_string()
        .contains("genuine labels"));
    }

    #[test]
    fn group_scoring_preserves_partial_truth_without_averaging_or_fabricating_labels() {
        let (specs, mut average) = fixture(false);
        average.predictions.target_names = vec!["y".into(), "z".into()];
        average.predictions.values = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
            vec![9.0, 8.0],
        ]
        .into();
        average.y_true.target_names = vec!["y".into(), "z".into()];
        average.y_true.values = vec![
            vec![1.0, 0.0],
            vec![1.0, 2.0],
            vec![1.0, 2.0],
            vec![9.0, 0.0],
        ]
        .into();
        average.y_true.validity_masks = Some(vec![
            vec![true, false],
            vec![true, true],
            vec![true, true],
            vec![true, false],
        ]);
        let outcome = apply_global_oof_aggregation(
            crate::metrics::CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: vec![average.clone()],
                fold_weights: Vec::new(),
            },
            &specs,
        )
        .unwrap();
        assert_eq!(outcome.reports[0].metrics["mse:y"], 2.0);
        assert_eq!(outcome.reports[0].metrics["mse:z"], 4.0);
        assert_eq!(outcome.reports[0].metrics["mse"], 3.0);
        average.y_true.values[2][1] = 3.0;
        assert!(apply_global_oof_aggregation(
            crate::metrics::CrossFoldValidation {
                reports: Vec::new(),
                oof_averages: vec![average],
                fold_weights: Vec::new(),
            },
            &specs
        )
        .unwrap_err()
        .to_string()
        .contains("conflicting ground truth"));
    }

    #[test]
    fn refit_scope_report_uses_real_scope_ids_and_does_not_invent_predictions() {
        let (specs, average) = fixture(false);
        let block = PredictionBlock {
            prediction_id: average.predictions.prediction_id,
            producer_node: average.predictions.producer_node.clone(),
            producer_port: average.predictions.producer_port.clone(),
            partition: PredictionPartition::Final,
            fold_id: None,
            sample_ids: average
                .predictions
                .unit_ids
                .iter()
                .map(|unit| match unit {
                    PredictionUnitId::Sample(id) => id.clone(),
                    _ => unreachable!(),
                })
                .collect(),
            values: average.predictions.values,
            target_names: average.predictions.target_names,
        };
        let truth = RegressionTargetRecord {
            producer_node: block.producer_node.clone(),
            producer_port: block.producer_port.clone(),
            variant_id: None,
            partition: PredictionPartition::Final,
            fold_id: None,
            block: average.y_true,
        };
        let outcome = apply_independent_unit_scope_reports(
            Default::default(),
            &specs,
            std::slice::from_ref(&block),
            std::slice::from_ref(&truth),
        )
        .unwrap();
        assert_eq!(outcome.reports.len(), 1);
        assert_eq!(outcome.reports[0].partition, PredictionPartition::Final);
        assert_eq!(outcome.reports[0].fold_id, None);
        assert_eq!(outcome.reports[0].row_count, 2);
        assert!(outcome.oof_averages.is_empty());
        assert!(apply_independent_unit_scope_reports(
            Default::default(),
            &specs,
            std::slice::from_ref(&block),
            &[]
        )
        .unwrap()
        .reports
        .is_empty());
    }

    #[test]
    fn indexed_statistical_scoring_preserves_reports_with_unselected_relations() {
        let (mut specs, average) = fixture(false);
        let input = crate::metrics::CrossFoldValidation {
            reports: Vec::new(),
            oof_averages: vec![average],
            fold_weights: Vec::new(),
        };
        let expected = apply_global_oof_aggregation(input.clone(), &specs).unwrap();
        specs
            .values_mut()
            .next()
            .unwrap()
            .relations
            .records
            .push(SampleRelation::new(
                ObservationId::new("unselected_observation").unwrap(),
                SampleId::new("unselected_sample").unwrap(),
            ));
        let actual = apply_global_oof_aggregation(input, &specs).unwrap();
        assert_eq!(actual.reports, expected.reports);
        assert_eq!(actual.oof_averages, expected.oof_averages);
    }

    #[test]
    fn indexed_statistical_scoring_keeps_missing_and_conflicting_unit_refusals() {
        for case in ["absent", "missing_metadata", "conflicting_metadata"] {
            let (mut specs, average) = fixture(false);
            let relations = &mut specs.values_mut().next().unwrap().relations;
            let expected = match case {
                "absent" => {
                    relations.records.remove(1);
                    "sample `s2` has no attested relation"
                }
                "missing_metadata" => {
                    relations.records[1].metadata.clear();
                    "sample `s2` has no independent unit metadata"
                }
                "conflicting_metadata" => {
                    let mut duplicate = relations.records[0].clone();
                    duplicate.observation_id =
                        ObservationId::new("conflicting_observation").unwrap();
                    duplicate.metadata.insert(
                        "independent_unit_id".into(),
                        serde_json::json!("different_unit"),
                    );
                    relations.records.push(duplicate);
                    "sample `s1` has conflicting independent units"
                }
                _ => unreachable!(),
            };
            let error = apply_global_oof_aggregation(
                crate::metrics::CrossFoldValidation {
                    reports: Vec::new(),
                    oof_averages: vec![average],
                    fold_weights: Vec::new(),
                },
                &specs,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{case}: {error}");
        }
    }

    #[test]
    fn shared_unit_reduction_joins_truth_by_identity_in_first_seen_unit_order() {
        let (specs, average) = fixture(false);
        let spec = specs.values().next().unwrap();
        let sid = |value: &str| SampleId::new(value).unwrap();
        // Non-lexicographic first-seen order: `unit_b` (s4) precedes `unit_a`.
        let block = PredictionBlock {
            prediction_id: None,
            producer_node: average.predictions.producer_node.clone(),
            producer_port: average.predictions.producer_port.clone(),
            partition: PredictionPartition::Final,
            fold_id: None,
            sample_ids: ["s4", "s2", "s1", "s3"].map(sid).to_vec(),
            values: vec![vec![9.0], vec![3.0], vec![1.0], vec![5.0]].into(),
            target_names: vec!["y".into()],
        };
        // Truth keeps s1..s4 row order. The masked s1 value would conflict if mixed in.
        let mut truth = average.y_true;
        truth.values[0][0] = 7.0;
        truth.validity_masks = Some(vec![vec![false], vec![true], vec![true], vec![false]]);
        let scored =
            aggregate_scored_sample_block(&block, &truth, &spec.relations, &spec.policy).unwrap();
        let units = ["unit_b", "unit_a"]
            .map(|id| PredictionUnitId::Group(GroupId::new(id).unwrap()))
            .to_vec();
        assert_eq!(scored.predictions.level, PredictionLevel::Group);
        assert_eq!(scored.predictions.unit_ids, units);
        assert_eq!(scored.predictions.values, vec![vec![9.0], vec![3.0]]);
        assert_eq!(scored.y_true.unit_ids, units);
        assert_eq!(scored.y_true.values, vec![vec![0.0], vec![1.0]]);
        assert_eq!(
            scored.y_true.validity_masks,
            Some(vec![vec![false], vec![true]])
        );
        assert!(spec.relations.records.iter().all(|record| record
            .group_id
            .as_ref()
            .unwrap()
            .as_str()
            == "split_same"));

        let mut misaligned = truth.clone();
        misaligned.unit_ids[3] = PredictionUnitId::Sample(sid("s5"));
        assert!(
            aggregate_scored_sample_block(&block, &misaligned, &spec.relations, &spec.policy)
                .unwrap_err()
                .to_string()
                .contains("does not cover exactly its predicted samples")
        );
        let mut renamed = truth;
        renamed.target_names = vec!["z".into()];
        assert!(
            aggregate_scored_sample_block(&block, &renamed, &spec.relations, &spec.policy)
                .unwrap_err()
                .to_string()
                .contains("target names do not match")
        );
    }
}

fn validate_independent_class_predictions(
    spec: &GlobalOofAggregationSpec,
    values: &Matrix,
) -> Result<()> {
    if let Some(classes) = &spec.class_labels {
        if values
            .iter()
            .any(|row| row.len() != 1 || !classes.contains(&row[0]))
        {
            return Err(DagMlError::OofValidation("independent-unit classification requires genuine labels in the signed class vocabulary, not probability features or averaged IDs".into()));
        }
    }
    Ok(())
}

/// Profile evidence of one holdout candidate: the scalar v1 report, or one v1
/// report per declared target under the explicit per-target profile.
pub(super) enum HoldoutProfileReports {
    Scalar(Box<crate::metrics::PopulationRmseRatiosReport>),
    PerTarget(Vec<crate::metrics::PopulationRmseRatiosReport>),
    /// Classification banks carry no regression profile report.
    None,
}

/// Explicit holdout report dispatch. Require complete, unambiguous native fold
/// evidence and exact RMSE identity before exposing a candidate to SELECT.
pub(super) fn single_holdout_validation_evidence(
    ctx: &RunContext,
    target: &NodeId,
    fold: &FoldAssignment,
    profile: crate::metrics::RegressionReportProfile,
) -> Result<(
    PredictionBlock,
    RegressionTargetBlock,
    HoldoutProfileReports,
    RegressionMetricReport,
)> {
    let fail = || {
        DagMlError::RuntimeValidation("single holdout requires complete unambiguous validation predictions, targets and native RMSE on its actual fold".into())
    };
    let predictions = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| {
            &block.producer_node == target
                && block.partition == PredictionPartition::Validation
                && block.fold_id.as_ref() == Some(&fold.fold_id)
        })
        .collect::<Vec<_>>();
    let [block] = predictions.as_slice() else {
        return Err(fail());
    };
    if block.sample_ids.iter().collect::<BTreeSet<_>>()
        != fold.validation_sample_ids.iter().collect()
    {
        return Err(fail());
    }
    let records = ctx
        .regression_target_records
        .iter()
        .filter(|record| {
            &record.producer_node == target
                && record.producer_port == block.producer_port
                && record.partition == PredictionPartition::Validation
                && record.fold_id == block.fold_id
                && record.variant_id == ctx.variant_id
        })
        .collect::<Vec<_>>();
    let [record] = records.as_slice() else {
        return Err(fail());
    };
    let reports = ctx
        .score_collector
        .iter()
        .filter(|report| {
            &report.producer_node == target
                && report.producer_port == block.producer_port
                && report.partition == PredictionPartition::Validation
                && report.fold_id == block.fold_id
                && report.level == PredictionLevel::Sample
                && report.variant_id == ctx.variant_id
        })
        .collect::<Vec<_>>();
    let [native] = reports.as_slice() else {
        return Err(fail());
    };
    let rmse = native
        .metrics
        .get("rmse")
        .filter(|value| value.is_finite())
        .ok_or_else(fail)?;
    let reports = match profile {
        crate::metrics::RegressionReportProfile::PopulationRmseRatiosV1 => {
            let mut report = crate::metrics::score_regression_prediction_block_with_profile(
                block,
                &record.block,
                profile,
            )?;
            if rmse.to_bits() != report.metrics["rmse"].to_bits() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "single holdout RMSE identity differs: native bits {:016x}, report bits {:016x}; no tolerance permitted",
                    rmse.to_bits(), report.metrics["rmse"].to_bits(),
                )));
            }
            report.variant_id = ctx.variant_id.clone();
            HoldoutProfileReports::Scalar(Box::new(report))
        }
        crate::metrics::RegressionReportProfile::PopulationRmseRatiosPerTargetV1 => {
            let mut per_target =
                crate::metrics::score_regression_prediction_block_per_target(block, &record.block)?;
            if native.target_width != per_target.len() || native.target_names != block.target_names
            {
                return Err(fail());
            }
            // Each target RMSE equals the native per-output component, and the
            // selection RMSE is the native `dagml.metric.rmse@1` reduction (the
            // unweighted mean of those components in target order), bit for bit.
            for report in &mut per_target {
                let name = &report.target_names[0];
                let component = native
                    .metrics
                    .get(&format!("rmse:{name}"))
                    .filter(|value| value.is_finite())
                    .ok_or_else(fail)?;
                if component.to_bits() != report.metrics["rmse"].to_bits() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "single holdout RMSE identity differs for target `{name}`: native bits {:016x}, report bits {:016x}; no tolerance permitted",
                        component.to_bits(), report.metrics["rmse"].to_bits(),
                    )));
                }
                report.variant_id = ctx.variant_id.clone();
            }
            let mean = per_target
                .iter()
                .map(|report| report.metrics["rmse"])
                .sum::<f64>()
                / per_target.len() as f64;
            if rmse.to_bits() != mean.to_bits() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "single holdout per-output mean RMSE differs: native bits {:016x}, report mean bits {:016x}; no tolerance permitted",
                    rmse.to_bits(), mean.to_bits(),
                )));
            }
            HoldoutProfileReports::PerTarget(per_target)
        }
    };
    let mut selection_report = (*native).clone();
    selection_report.metrics.retain(|name, _| name == "rmse");
    Ok((
        (*block).clone(),
        target_block_aligned_to_samples(&block.sample_ids, &record.block),
        reports,
        selection_report,
    ))
}

/// Classification holdout dispatch (bank v2). Requires the actual fold's
/// complete validation labels and the native accuracy, recomputed
/// bit-identically. `fitted_classes` is the classifier's learned domain
/// (`RolePipeline::classes()`); validation rows outside it stay scored
/// (always as errors) and are reported.
pub(super) fn single_holdout_classification_evidence(
    ctx: &RunContext,
    target: &NodeId,
    fold: &FoldAssignment,
    fitted_classes: &[i64],
) -> Result<(
    PredictionBlock,
    RegressionTargetBlock,
    RegressionMetricReport,
    Vec<UnseenValidationClass>,
)> {
    let fail = || {
        DagMlError::RuntimeValidation("classification holdout requires complete unambiguous validation labels and native accuracy on its actual fold".into())
    };
    let predictions = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| {
            &block.producer_node == target
                && block.partition == PredictionPartition::Validation
                && block.fold_id.as_ref() == Some(&fold.fold_id)
        })
        .collect::<Vec<_>>();
    let [block] = predictions.as_slice() else {
        return Err(fail());
    };
    if block.sample_ids.iter().collect::<BTreeSet<_>>()
        != fold.validation_sample_ids.iter().collect()
    {
        return Err(fail());
    }
    let records = ctx
        .regression_target_records
        .iter()
        .filter(|record| {
            &record.producer_node == target
                && record.producer_port == block.producer_port
                && record.partition == PredictionPartition::Validation
                && record.fold_id == block.fold_id
                && record.variant_id == ctx.variant_id
        })
        .collect::<Vec<_>>();
    let [validation] = records.as_slice() else {
        return Err(fail());
    };
    let reports = ctx
        .score_collector
        .iter()
        .filter(|report| {
            &report.producer_node == target
                && report.producer_port == block.producer_port
                && report.partition == PredictionPartition::Validation
                && report.fold_id == block.fold_id
                && report.level == PredictionLevel::Sample
                && report.variant_id == ctx.variant_id
        })
        .collect::<Vec<_>>();
    let [native] = reports.as_slice() else {
        return Err(fail());
    };
    let accuracy = native
        .metrics
        .get("accuracy")
        .filter(|value| value.is_finite())
        .ok_or_else(fail)?;
    let recomputed = crate::metrics::score_regression_prediction_block(
        block,
        &validation.block,
        &[RegressionMetricKind::Accuracy],
    )?;
    if accuracy.to_bits() != recomputed.metrics["accuracy"].to_bits() {
        return Err(DagMlError::RuntimeValidation(format!(
            "classification holdout accuracy identity differs: native bits {:016x}, report bits {:016x}; no tolerance permitted",
            accuracy.to_bits(),
            recomputed.metrics["accuracy"].to_bits(),
        )));
    }
    let truth = target_block_aligned_to_samples(&fold.validation_sample_ids, &validation.block);
    let unseen = unseen_classes(&truth, fitted_classes)?;
    let mut selection_report = (*native).clone();
    selection_report
        .metrics
        .retain(|name, _| name == "accuracy");
    Ok((
        (*block).clone(),
        target_block_aligned_to_samples(&block.sample_ids, &validation.block),
        selection_report,
        unseen,
    ))
}

/// Evaluated rows (in `truth` order) whose class id is outside the fitted
/// classifier domain, grouped by ascending class id.
pub(super) fn unseen_classes(
    truth: &RegressionTargetBlock,
    fitted_classes: &[i64],
) -> Result<Vec<UnseenValidationClass>> {
    let mut unseen = BTreeMap::<i64, Vec<SampleId>>::new();
    for (unit, row) in truth.unit_ids.iter().zip(&truth.values) {
        let (PredictionUnitId::Sample(sample), [value]) = (unit, row) else {
            return Err(DagMlError::RuntimeValidation(
                "classification evidence requires one sample-level class id per row".into(),
            ));
        };
        if value.fract() != 0.0 || value.abs() > 2f64.powi(53) {
            return Err(DagMlError::RuntimeValidation(
                "classification evidence requires integral class ids".into(),
            ));
        }
        let class = *value as i64;
        if !fitted_classes.contains(&class) {
            unseen.entry(class).or_default().push(sample.clone());
        }
    }
    Ok(unseen
        .into_iter()
        .map(|(class_id, sample_ids)| UnseenValidationClass {
            class_id,
            count: sample_ids.len(),
            sample_ids,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalize_variant_scores_preserves_loser_labels_and_missing_winner_behavior() {
        let fixture: ScoreSet =
            serde_json::from_str(include_str!("../../tests/fixtures/package/score_set.json"))
                .unwrap();
        let mut loser = fixture.reports[0].clone();
        loser.variant_id = Some(VariantId::new("variant:loser").unwrap());
        loser.variant_label = Some("loser-fingerprint".into());

        let mut scores = None;
        finalize_variant_scores(
            &mut scores,
            "plan:test",
            Some("winner"),
            Vec::new(),
            Vec::new(),
        );
        assert!(scores.is_none());
        finalize_variant_scores(
            &mut scores,
            "plan:test",
            Some("winner"),
            vec![loser.clone()],
            Vec::new(),
        );
        let scores = scores.unwrap();
        assert_eq!(scores.plan_id, "plan:test");
        assert_eq!(scores.schema_version, SCORE_SET_SCHEMA_VERSION);
        assert!(scores.selection_metric.is_none());
        assert_eq!(scores.reports, vec![loser.clone()]);

        let mut scores = Some(fixture.clone());
        finalize_variant_scores(
            &mut scores,
            "plan:test",
            Some("winner"),
            vec![loser.clone()],
            Vec::new(),
        );
        let scores = scores.unwrap();
        assert_eq!(scores.plan_id, fixture.plan_id);
        assert_eq!(scores.selection_metric, fixture.selection_metric);
        assert_eq!(scores.reports.last(), Some(&loser));
        for (report, mut expected) in scores.reports.iter().zip(fixture.reports) {
            expected.variant_label = Some("winner".into());
            assert_eq!(report, &expected);
        }
    }
}
