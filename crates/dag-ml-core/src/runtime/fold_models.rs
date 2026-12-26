//! The models of the folds in a stack. With `test_aggregation` in its merge, a stack reads for
//! new rows the predictions of the fold models of its base models, and not those of the final
//! base models. The cross-validation then keeps these models, and the bundle has them.
use super::*;
use std::borrow::Cow;

/// The key of the rule in the metadata of the model that reads the predictions.
pub(crate) const TEST_AGGREGATION: &str = "stacking_test_aggregation";
pub(crate) const TEST_METRIC: &str = "stacking_test_metric";

/// What a stack reads for a row that trained no model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TestAggregation {
    /// The mean of the fold models.
    Mean,
    /// Their mean, weighted by their validation scores.
    WeightedMean,
    /// The fold model with the best validation score.
    BestFold,
}

impl TestAggregation {
    /// Read the rule that a recipe or a graph has at `place`.
    pub(crate) fn read(rule: &serde_json::Value, place: &str) -> Result<Self> {
        serde_json::from_value(rule.clone()).map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "{place}: `test_aggregation` is `mean`, `weighted_mean` or `best_fold`, not {rule}; \
                 leave it out to predict new rows with the final models"
            ))
        })
    }
}

/// What the models of the folds do in one context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FoldModels {
    /// They only give the scores.
    #[default]
    Dropped,
    /// The training keeps those that a stack reads.
    Kept,
    /// The context predicts with the models of one fold.
    Applied,
}

/// The rule of a model that reads predictions, with the metric of its scores.
pub(crate) fn test_aggregation(node: &NodeSpec) -> Result<Option<(TestAggregation, String)>> {
    let Some(rule) = node.metadata.get(TEST_AGGREGATION) else {
        return Ok(None);
    };
    let rule = TestAggregation::read(rule, node.id.as_str())?;
    let metric = node.metadata.get(TEST_METRIC);
    let metric = metric.and_then(serde_json::Value::as_str).unwrap_or("rmse");
    Ok(Some((rule, metric.to_owned())))
}

/// The models whose fold models a stack reads, with its rule.
fn read_by_fold(plan: &ExecutionPlan) -> Result<Vec<(NodeId, TestAggregation, String)>> {
    let graph = &plan.graph_plan.graph;
    let mut read = Vec::new();
    for node in &graph.nodes {
        if let Some((rule, metric)) = test_aggregation(node)? {
            let edges = graph.edges.iter();
            let edges = edges.filter(|edge| edge.target.node_id == node.id);
            let edges = edges.filter(|edge| edge.contract.requires_oof);
            read.extend(edges.map(|edge| (edge.source.node_id.clone(), rule, metric.clone())));
        }
    }
    Ok(read)
}

/// A node with every node before it.
fn with_ancestors(plan: &ExecutionPlan, node: &NodeId) -> BTreeSet<NodeId> {
    let mut found = BTreeSet::from([node.clone()]);
    let mut open = vec![node.clone()];
    while let Some(node) = open.pop() {
        for edge in &plan.graph_plan.graph.edges {
            if edge.target.node_id == node && found.insert(edge.source.node_id.clone()) {
                open.push(edge.source.node_id.clone());
            }
        }
    }
    found
}

/// The nodes whose fold models a stack needs.
pub(crate) fn nodes_kept_by_fold(plan: &ExecutionPlan) -> Result<BTreeSet<NodeId>> {
    let read = read_by_fold(plan)?;
    let nodes = read
        .iter()
        .flat_map(|(node, ..)| with_ancestors(plan, node));
    Ok(nodes.collect())
}

/// Refuse a fit without a cross-validation, which gives no fold model.
pub(crate) fn refuse_fold_models(plan: &ExecutionPlan) -> Result<()> {
    match read_by_fold(plan)?.first() {
        Some((node, ..)) => Err(DagMlError::RuntimeValidation(format!(
            "`test_aggregation` reads the models of `{node}` in the folds, and this fit has no \
             folds: leave `test_aggregation` out, or fit with a splitter"
        ))),
        None => Ok(()),
    }
}

/// The validation scores that rank the fold models of `producer`.
pub(crate) fn fold_scores_of(
    plan: &ExecutionPlan,
    producer: &NodeId,
    metric: &str,
    reports: &[RegressionMetricReport],
    variant: Option<&VariantId>,
) -> Result<StackingFoldSelectionRequest> {
    let folds = plan.fold_set.as_ref().ok_or_else(|| {
        DagMlError::RuntimeValidation(
            "`test_aggregation` reads the models of the folds: write a splitter in the recipe"
                .to_string(),
        )
    })?;
    let of_variant = |report: &&RegressionMetricReport| {
        report.variant_id.is_none() || variant.is_none() || report.variant_id.as_ref() == variant
    };
    Ok(StackingFoldSelectionRequest {
        producer_node: producer.clone(),
        fold_ids: folds
            .folds
            .iter()
            .map(|fold| fold.fold_id.clone())
            .collect(),
        metric: metric.to_string(),
        reports: reports.iter().filter(of_variant).cloned().collect(),
    })
}

/// The folds whose models predict new rows, each with the nodes to run.
pub(crate) fn folds_to_apply(
    plan: &ExecutionPlan,
    reports: &[RegressionMetricReport],
    variant: Option<&VariantId>,
) -> Result<BTreeMap<FoldId, BTreeSet<NodeId>>> {
    let mut found = BTreeMap::<FoldId, BTreeSet<NodeId>>::new();
    for (node, rule, metric) in read_by_fold(plan)? {
        let scores = fold_scores_of(plan, &node, &metric, reports, variant)?;
        let folds = match rule {
            TestAggregation::BestFold => vec![scores.selected_fold_id()?],
            _ => scores.fold_ids,
        };
        for fold in folds {
            let nodes = with_ancestors(plan, &node);
            found.entry(fold).or_default().extend(nodes);
        }
    }
    Ok(found)
}

/// The key, in the metadata of a bundle, of the parameters of the fold models that differ from
/// those of the final models: each search, and `refit_params`, give a fold its own.
pub(crate) const FOLD_PARAMS: &str = "fold_model_params";
pub(crate) type FoldParams =
    BTreeMap<FoldId, BTreeMap<NodeId, BTreeMap<String, serde_json::Value>>>;

pub(crate) fn fold_model_params(
    plan: &ExecutionPlan,
    reports: &[RegressionMetricReport],
    variant: &VariantId,
    searches: &[FoldSearch],
) -> Result<FoldParams> {
    let mut found = FoldParams::new();
    for (fold, nodes) in folds_to_apply(plan, reports, Some(variant))? {
        for id in nodes {
            let node = &plan.node_plans[&id];
            let params = crate::dsl::fold_params(plan, variant, node, Some(&fold), searches)?;
            if params != node.params {
                found.entry(fold.clone()).or_default().insert(id, params);
            }
        }
    }
    Ok(found)
}

/// Predict with the models of the folds before the final models run. `run` predicts with the given
/// plan, nodes and models in its own context.
pub(crate) fn predict_folds(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
    models: &BTreeMap<FoldId, NodeArtifacts>,
    ctx: &mut RunContext,
    run: impl Fn(
        &mut RunContext,
        &ExecutionPlan,
        &BTreeSet<NodeId>,
        &NodeArtifacts,
    ) -> Result<Vec<NodeResult>>,
) -> Result<()> {
    if models.is_empty() {
        return Ok(());
    }
    let variant = bundle.selected_variant_id.as_ref();
    let folds = folds_to_apply(plan, &ctx.stacking_weight_scores, variant)?;
    let params = bundle.metadata.get(FOLD_PARAMS).cloned();
    let params: FoldParams = params
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    for (fold, nodes) in &folds {
        if let Some(models) = models.get(fold) {
            let mut plan = Cow::Borrowed(plan);
            for (id, params) in params.get(fold).into_iter().flatten() {
                if let Some(node) = plan.to_mut().node_plans.get_mut(id) {
                    node.params = params.clone();
                    node.params_fingerprint = stable_json_fingerprint(params)?;
                }
            }
            let mut own = ctx.of_fold();
            run(&mut own, &plan, nodes, models)?;
            ctx.take_fold(fold, own)?;
        }
    }
    Ok(())
}

/// The records of the fold models that `folds_to_apply` names, from the results of the
/// cross-validation. Each one is the record of the final model with the state of the fold.
pub(crate) fn fold_artifact_records(
    plan: &ExecutionPlan,
    reports: &[RegressionMetricReport],
    variant: &VariantId,
    results: &[NodeResult],
    refitted: &[RefitArtifactRecord],
) -> Result<Vec<RefitArtifactRecord>> {
    let mut records = Vec::new();
    for (fold, nodes) in folds_to_apply(plan, reports, Some(variant))? {
        for node in nodes {
            let own = refitted.iter().filter(|record| record.node_id == node);
            let own = own.collect::<Vec<_>>();
            let results = results.iter().filter(|result| {
                let lineage = &result.lineage;
                result.node_id == node
                    && lineage.fold_id.as_ref() == Some(&fold)
                    && lineage.variant_id.as_ref().is_none_or(|own| own == variant)
            });
            let mut states = results.map(|result| &result.artifacts);
            let states = states.find(|states| !states.is_empty());
            let states = states.map_or(&[][..], Vec::as_slice);
            if states.len() != own.len() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "`test_aggregation` needs the model of `{node}` in fold `{fold}`, and its \
                     controller kept {} of {} states: leave `test_aggregation` out",
                    states.len(),
                    own.len()
                )));
            }
            records.extend(
                states
                    .iter()
                    .zip(own)
                    .map(|(state, own)| RefitArtifactRecord {
                        artifact: state.clone(),
                        fold_id: Some(fold.clone()),
                        ..own.clone()
                    }),
            );
        }
    }
    Ok(records)
}

impl RunContext {
    /// Whether this task must return its fitted state, although it belongs to a fold.
    pub(crate) fn keeps_fold_model(
        &self,
        plan: &ExecutionPlan,
        node: &NodeId,
        scope: &PhaseScope,
    ) -> Result<bool> {
        if self.fold_models != FoldModels::Kept || scope.phase != Phase::FitCv {
            return Ok(false);
        }
        let Some(fold) = &scope.fold_id else {
            return Ok(false);
        };
        // The folds inside a stack have other names than those of the cross-validation.
        let outer = match (&self.validation_scoring_fold_ids, &plan.fold_set) {
            (Some(folds), _) => folds.contains(fold),
            (None, Some(set)) => set.folds.iter().any(|own| own.fold_id == *fold),
            (None, None) => false,
        };
        Ok(outer && nodes_kept_by_fold(plan)?.contains(node))
    }

    /// A context that predicts with the models of one fold.
    fn of_fold(&self) -> Self {
        Self {
            fold_models: FoldModels::Applied,
            prediction_store: InMemoryPredictionStore::new(),
            aggregated_prediction_store: InMemoryAggregatedPredictionStore::new(),
            lineage: InMemoryLineageRecorder::new(),
            ..self.clone()
        }
    }

    /// Take the predictions and the lineage of the models of `fold`.
    fn take_fold(&mut self, fold: &FoldId, own: Self) -> Result<()> {
        for block in own.prediction_store.blocks() {
            self.prediction_store.append(PredictionBlock {
                fold_id: Some(fold.clone()),
                ..block.clone()
            })?;
        }
        let named = |id: &LineageId| LineageId::new(format!("{id}:fold:{fold}"));
        for record in own.lineage.records() {
            let inputs = record.input_lineage.iter().map(named);
            self.lineage.record(LineageRecord {
                record_id: named(&record.record_id)?,
                fold_id: Some(fold.clone()),
                input_lineage: inputs.collect::<Result<_>>()?,
                ..record.clone()
            })?;
        }
        Ok(())
    }
}
