//! The fitted models of the folds in a bundle. With `test_aggregation` in its merge, a stack reads
//! for new rows the predictions of the fold models of its base models, and not those of the final
//! base models. The cross-validation then keeps these models. With
//! [`CvArtifactRetention::Retain`](crate::training::CvArtifactRetention::Retain) it keeps those of
//! every step, and the predictor can answer with one fold.
use super::*;
use crate::metrics::FoldWeights;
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
    /// The training keeps those of every step.
    All,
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

/// The folds whose models the bundle of a training has, each with its nodes.
pub(crate) type KeptFolds = BTreeMap<FoldId, BTreeSet<NodeId>>;

/// The fold models that a training keeps in its bundle: those that a stack reads, or all of them.
pub(crate) fn folds_to_keep(
    plan: &ExecutionPlan,
    models: FoldModels,
    reports: &[RegressionMetricReport],
    variant: &VariantId,
) -> Result<KeptFolds> {
    match models {
        FoldModels::Kept => folds_to_apply(plan, reports, Some(variant)),
        FoldModels::All => {
            let nodes = plan.node_plans.keys().cloned().collect::<BTreeSet<_>>();
            let folds = plan.fold_set.iter().flat_map(|set| &set.folds);
            Ok(folds
                .map(|fold| (fold.fold_id.clone(), nodes.clone()))
                .collect())
        }
        FoldModels::Dropped | FoldModels::Applied => Ok(KeptFolds::new()),
    }
}

/// The key, in the metadata of a bundle that has the models of every step in every fold, of the
/// weights of these folds: those of the weighted mean of the test rows.
pub const ALL_FOLD_MODELS: &str = "all_fold_models";

impl ExecutionBundle {
    /// The weights of the folds for each model, when the bundle has the models of every step in
    /// every fold. A model whose folds do not all have a score has none.
    pub fn all_fold_models(&self) -> Result<Option<Vec<FoldWeights>>> {
        let weights = self.metadata.get(ALL_FOLD_MODELS);
        Ok(weights.map(Deserialize::deserialize).transpose()?)
    }

    pub(crate) fn name_all_fold_models(&mut self, weights: &[FoldWeights]) -> Result<()> {
        let of = |partition| {
            let own = weights.iter().filter(move |own| own.partition == partition);
            own.collect::<Vec<_>>()
        };
        // They come from the validation scores: a run without test rows has the same.
        let mut own = of(PredictionPartition::Test);
        if own.is_empty() {
            own = of(PredictionPartition::TrainPool);
        }
        let own = serde_json::to_value(own)?;
        self.metadata.insert(ALL_FOLD_MODELS.into(), own);
        Ok(())
    }

    /// Whether the bundle has a final model.
    pub fn has_final_model(&self) -> bool {
        let mut states = self.refit_artifacts.iter();
        states.any(|state| state.fold_id.is_none())
    }

    /// Leave out the models of the folds that no stack of `plan` reads.
    pub(crate) fn leave_out_fold_models(&mut self, plan: &ExecutionPlan) -> Result<()> {
        self.metadata.remove(ALL_FOLD_MODELS);
        let reports = self.scores.as_ref().map_or(&[][..], |own| &own.reports);
        let read = folds_to_apply(plan, reports, self.selected_variant_id.as_ref())?;
        let reads = |fold: &FoldId, node: &NodeId| {
            let nodes = read.get(fold);
            nodes.is_some_and(|nodes| nodes.contains(node))
        };
        self.refit_artifacts.retain(|state| {
            let fold = state.fold_id.as_ref();
            fold.is_none_or(|fold| reads(fold, &state.node_id))
        });
        let kept = self.refit_artifacts.iter().map(|state| &state.artifact.id);
        let kept = kept.collect::<BTreeSet<_>>();
        self.raw_artifact_payloads.retain(|id, _| kept.contains(id));
        if let Some(params) = self.metadata.remove(FOLD_PARAMS) {
            let mut params = FoldParams::deserialize(params)?;
            for (fold, nodes) in &mut params {
                nodes.retain(|node, _| reads(fold, node));
            }
            params.retain(|_, nodes| !nodes.is_empty());
            self.write_unless_empty(FOLD_PARAMS, &params, params.is_empty())?;
        }
        if let Some(choices) = self.metadata.remove(STACK_CHOICES) {
            let mut choices = Vec::<StackChoice>::deserialize(choices)?;
            choices.retain(|choice| {
                let fold = choice.fold_id.as_ref();
                fold.is_none_or(|fold| reads(fold, &choice.node_id))
            });
            self.write_unless_empty(STACK_CHOICES, &choices, choices.is_empty())?;
        }
        Ok(())
    }

    fn write_unless_empty(&mut self, key: &str, value: &impl Serialize, empty: bool) -> Result<()> {
        if !empty {
            self.metadata
                .insert(key.into(), serde_json::to_value(value)?);
        }
        Ok(())
    }
}

/// The nodes whose fold models `bundle` can have.
pub(crate) fn nodes_with_fold_models(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
) -> Result<BTreeSet<NodeId>> {
    match bundle.metadata.contains_key(ALL_FOLD_MODELS) {
        true => Ok(plan.node_plans.keys().cloned().collect()),
        false => nodes_kept_by_fold(plan),
    }
}

/// Whether an answer needs the names of the folds: it reads their models, or a stack ranks or weighs
/// its models by the scores of these folds alone.
pub(crate) fn names_folds(plan: &ExecutionPlan, bundle: Option<&ExecutionBundle>) -> Result<bool> {
    let kept = match bundle {
        Some(bundle) => nodes_with_fold_models(plan, bundle)?,
        None => nodes_kept_by_fold(plan)?,
    };
    if !kept.is_empty() {
        return Ok(true);
    }
    for node in &plan.graph_plan.graph.nodes {
        let selectors = node.metadata.get("selectors");
        let selectors = selectors.map(Vec::<crate::dsl::PipelineDslMergeSelector>::deserialize);
        let selectors = selectors.transpose()?.unwrap_or_default();
        if selectors.iter().any(|selector| selector.reads_scores()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The key, in the metadata of a bundle, of the parameters of the fold models that differ from
/// those of the final models: each search, and `refit_params`, give a fold its own.
pub(crate) const FOLD_PARAMS: &str = "fold_model_params";
pub(crate) type FoldParams =
    BTreeMap<FoldId, BTreeMap<NodeId, BTreeMap<String, serde_json::Value>>>;

pub(crate) fn fold_model_params(
    plan: &ExecutionPlan,
    kept: &KeptFolds,
    variant: &VariantId,
    searches: &[FoldSearch],
) -> Result<FoldParams> {
    let mut found = FoldParams::new();
    for (fold, nodes) in kept {
        for id in nodes {
            let node = &plan.node_plans[id];
            let params = crate::dsl::fold_params(plan, variant, node, Some(fold), searches)?;
            if params != node.params {
                let own = found.entry(fold.clone()).or_default();
                own.insert(id.clone(), params);
            }
        }
    }
    Ok(found)
}

/// The key, in the metadata of a bundle, of the scores by which its stacks choose their models.
pub(crate) const STACK_CHOICES: &str = "stack_choices";
/// One fit of a stack: its variant, its node, and its fold or the final fit.
pub(crate) type StackFit = (Option<VariantId>, NodeId, Option<FoldId>);

/// The scores that chose or weighed the models of a stack in one fit. The prediction with this fit
/// makes the same choice.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct StackChoice {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fold_id: Option<FoldId>,
    node_id: NodeId,
    scores: Vec<RegressionMetricReport>,
}

/// The choices of the `kept` fold models, and those of the final models on other folds than the
/// outer ones, whose scores the bundle has.
pub(crate) fn stack_choices(
    plan: &ExecutionPlan,
    ctx: &RunContext,
    kept: &KeptFolds,
    variant: &VariantId,
) -> Vec<StackChoice> {
    let outer = plan.fold_set.as_deref().map(FoldSet::fold_ids);
    let fits = ctx.ranking_folds.iter().filter(|((own, node, fold), on)| {
        let needed = match fold {
            Some(fold) => kept.get(fold).is_some_and(|nodes| nodes.contains(node)),
            None => outer.as_ref() != Some(on),
        };
        needed && own.as_ref().is_none_or(|own| own == variant)
    });
    let choices = fits.map(|((_, node, fold), on)| {
        let edges = plan.graph_plan.graph.edges.iter();
        let edges = edges.filter(|edge| edge.target.node_id == *node);
        let read = edges.map(|edge| &edge.source.node_id);
        let read = read.collect::<BTreeSet<_>>();
        let scores = ctx.score_collector.iter().filter(|report| {
            report.partition == PredictionPartition::Validation
                && read.contains(&report.producer_node)
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| on.contains(fold))
                && report.variant_id.as_ref().is_none_or(|own| own == variant)
        });
        let scores = scores.cloned().map(|mut report| {
            let metrics = ranking_metrics(plan, &report.producer_node);
            report
                .metrics
                .retain(|name, _| metrics.contains(name.as_str()));
            report
        });
        StackChoice {
            fold_id: fold.clone(),
            node_id: node.clone(),
            scores: scores.collect(),
        }
    });
    choices.collect()
}

/// Choose and weigh the models that a stack reads: in a fit by the scores of the run, and in a
/// prediction by those of this fit.
pub(crate) fn choose_stacked_models(
    plan: &ExecutionPlan,
    node: &NodePlan,
    inputs: &mut BTreeMap<String, PredictionInputSpec>,
    ctx: &mut RunContext,
    scope: &PhaseScope,
    resources: &PhaseScopeResources<'_>,
) -> Result<StackingSelection> {
    let nested = resources.nested_stacking.as_ref();
    let folds = nested.map(|nested| &nested.inner.inner_fold_set);
    let folds = folds.or(plan.fold_set.as_deref()).map(FoldSet::fold_ids);
    let variant = scope.variant_id.as_ref();
    if scope.phase == Phase::Predict || ctx.score_collector.is_empty() {
        if let Some(scores) = ctx.stack_choices.get(&node.node_id) {
            let folds = scores.iter().filter_map(|report| report.fold_id.clone());
            let folds = folds.collect::<BTreeSet<_>>();
            return apply_stacking_prediction_aggregations(
                plan,
                node,
                inputs,
                scores,
                Some(&folds),
                variant,
            );
        }
    }
    let scores = match ctx.score_collector.is_empty() {
        true => &ctx.stacking_weight_scores,
        false => &ctx.score_collector,
    };
    let selection = apply_stacking_prediction_aggregations(
        plan,
        node,
        inputs,
        scores,
        folds.as_ref(),
        variant,
    )?;
    // The report has the scores of the inner folds too, which are of other fits.
    if scope.phase == Phase::Predict && selection.reads_scores && folds.is_none() {
        return Err(DagMlError::RuntimeValidation(format!(
            "`{}` chose its models by the scores of the folds, and the predictor does not name them",
            node.node_id
        )));
    }
    if let (true, true, Some(folds)) = (scope.phase.is_training(), selection.reads_scores, folds) {
        let fit = (
            scope.variant_id.clone(),
            node.node_id.clone(),
            scope.fold_id.clone(),
        );
        ctx.ranking_folds.insert(fit, folds);
    }
    Ok(selection)
}

/// The states that an answer of these `folds` needs, or without one an answer of the final model.
pub(crate) fn models_to_load<'a>(
    plan: &ExecutionPlan,
    bundle: &'a ExecutionBundle,
    folds: &'a [FoldId],
) -> Result<impl Iterator<Item = &'a RefitArtifactRecord>> {
    let read = match folds {
        [] => {
            let reports = bundle.scores.as_ref().map_or(&[][..], |own| &own.reports);
            folds_to_apply(plan, reports, bundle.selected_variant_id.as_ref())?
        }
        _ => KeptFolds::new(),
    };
    Ok(bundle.refit_artifacts.iter().filter(move |state| {
        let Some(fold) = &state.fold_id else {
            return folds.is_empty();
        };
        let reads = |nodes: &BTreeSet<NodeId>| nodes.contains(&state.node_id);
        folds.contains(fold) || read.get(fold).is_some_and(reads)
    }))
}

/// Predicts with a plan, some of its nodes and their models, in a context.
type RunNodes<'a> = &'a dyn Fn(
    &mut RunContext,
    &ExecutionPlan,
    Option<&BTreeSet<NodeId>>,
    &NodeArtifacts,
) -> Result<Vec<NodeResult>>;

/// The fold models of a bundle, which predict each in a context of their own.
pub(crate) struct FoldReplay<'a> {
    pub(crate) plan: &'a ExecutionPlan,
    pub(crate) bundle: &'a ExecutionBundle,
    pub(crate) models: &'a BTreeMap<FoldId, NodeArtifacts>,
}

impl FoldReplay<'_> {
    /// Predict with the models that a stack reads, before the final models run.
    pub(crate) fn predict_read(&self, ctx: &mut RunContext, run: RunNodes<'_>) -> Result<()> {
        if self.models.is_empty() {
            return Ok(());
        }
        let variant = self.bundle.selected_variant_id.as_ref();
        for (fold, nodes) in folds_to_apply(self.plan, &ctx.stacking_weight_scores, variant)? {
            if let Some(models) = self.models.get(&fold) {
                let mut own = ctx.of_fold(&fold);
                self.predict(&fold, Some(&nodes), models, &mut own, run)?;
                ctx.take_fold(&fold, own)?;
            }
        }
        Ok(())
    }

    /// The answer of the models of one fold, in place of the final models.
    pub(crate) fn answer(
        &self,
        fold: &FoldId,
        nodes: Option<&BTreeSet<NodeId>>,
        ctx: &mut RunContext,
        run: RunNodes<'_>,
    ) -> Result<Vec<NodeResult>> {
        let models = self.models.get(fold).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!("the predictor has no models of fold `{fold}`"))
        })?;
        *ctx = ctx.of_fold(fold);
        self.predict(fold, nodes, models, ctx, run)
    }

    fn predict(
        &self,
        fold: &FoldId,
        nodes: Option<&BTreeSet<NodeId>>,
        models: &NodeArtifacts,
        ctx: &mut RunContext,
        run: RunNodes<'_>,
    ) -> Result<Vec<NodeResult>> {
        let params = self.bundle.metadata.get(FOLD_PARAMS);
        let params = params.map(FoldParams::deserialize).transpose()?;
        let mut params = params.unwrap_or_default();
        let mut plan = Cow::Borrowed(self.plan);
        for (id, params) in params.remove(fold).into_iter().flatten() {
            if let Some(node) = plan.to_mut().node_plans.get_mut(&id) {
                node.params_fingerprint = stable_json_fingerprint(&params)?;
                node.params = params;
            }
        }
        ctx.import_choices(self.bundle, Some(fold))?;
        run(ctx, &plan, nodes, models)
    }
}

/// The records of the `kept` fold models, from the results of the cross-validation. Each one is
/// the record of the final model with the state of the fold. Without a final model, `requirements`
/// has the predictions that the steps read.
pub(crate) fn fold_artifact_records(
    plan: &ExecutionPlan,
    kept: &KeptFolds,
    variant: &VariantId,
    results: &[NodeResult],
    refitted: &[RefitArtifactRecord],
    requirements: &[crate::bundle::BundlePredictionRequirement],
) -> Result<Vec<RefitArtifactRecord>> {
    let mut records = Vec::new();
    for (fold, nodes) in kept {
        for node in nodes {
            let own = refitted.iter().filter(|record| record.node_id == *node);
            let own = own.collect::<Vec<_>>();
            let results = results.iter().filter(|result| {
                let lineage = &result.lineage;
                result.node_id == *node
                    && lineage.fold_id.as_ref() == Some(fold)
                    && lineage.variant_id.as_ref().is_none_or(|own| own == variant)
            });
            let mut states = results.map(|result| &result.artifacts);
            let states = states.find(|states| !states.is_empty());
            let states = states.map_or(&[][..], Vec::as_slice);
            let node_plan = &plan.node_plans[node];
            let missing = match refitted.is_empty() {
                true => {
                    let emits = crate::controller::ControllerCapability::EmitsArtifacts;
                    states.is_empty() && node_plan.controller_capabilities.contains(&emits)
                }
                false => states.len() != own.len(),
            };
            if missing {
                return Err(DagMlError::RuntimeValidation(format!(
                    "the model of `{node}` in fold `{fold}` is to be kept, and its controller gave \
                     {} states for {} of the final model: leave `test_aggregation` out, and keep \
                     the models of the refits only",
                    states.len(),
                    own.len()
                )));
            }
            for (place, state) in states.iter().enumerate() {
                let mut record = match own.get(place) {
                    Some(own) => RefitArtifactRecord::clone(own),
                    None => {
                        let read = requirements.iter();
                        let read = read.filter(|read| read.consumer_node == *node);
                        let read = read.map(|read| read.key()).collect();
                        RefitArtifactRecord::of_node(node_plan, state, read)?
                    }
                };
                record.artifact = state.clone();
                record.fold_id = Some(fold.clone());
                records.push(record);
            }
        }
    }
    Ok(records)
}

impl RunContext {
    /// The scores of a bundle, for the choices and the weights of its final stacks.
    pub(crate) fn import_scores(&mut self, bundle: &ExecutionBundle) -> Result<()> {
        let scores = bundle.scores.as_ref();
        self.stacking_weight_scores = scores.map_or_else(Vec::new, |scores| scores.reports.clone());
        self.import_choices(bundle, None)
    }

    /// The choices that the stacks made in one fold, or in the final fit.
    fn import_choices(&mut self, bundle: &ExecutionBundle, fold: Option<&FoldId>) -> Result<()> {
        let saved = bundle.metadata.get(STACK_CHOICES).cloned();
        let saved = saved.map(serde_json::from_value::<Vec<StackChoice>>);
        let saved = saved.transpose()?.unwrap_or_default().into_iter();
        let own = saved.filter(|choice| choice.fold_id.as_ref() == fold);
        self.stack_choices = own.map(|choice| (choice.node_id, choice.scores)).collect();
        Ok(())
    }

    /// Whether this task must return its fitted state, although it belongs to a fold.
    pub(crate) fn keeps_fold_model(
        &self,
        plan: &ExecutionPlan,
        node: &NodeId,
        scope: &PhaseScope,
    ) -> Result<bool> {
        let keeps = matches!(self.fold_models, FoldModels::Kept | FoldModels::All);
        if !keeps || scope.phase != Phase::FitCv {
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
        let all = self.fold_models == FoldModels::All;
        Ok(outer && (all || nodes_kept_by_fold(plan)?.contains(node)))
    }

    /// A context that predicts with the models of one fold.
    fn of_fold(&self, fold: &FoldId) -> Self {
        // The gate of a residual model is that of its fold.
        let mut residual_gates = self.residual_gates.clone();
        for ((variant, own), gate) in &self.residual_gates {
            if own.as_ref() == Some(fold) {
                residual_gates.insert((variant.clone(), None), *gate);
            }
        }
        Self {
            residual_gates,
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
