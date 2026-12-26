//! The search of `finetune_params`: one for the training rows of each outer fold
//! and one for the final model. The host supplies one optimiser for each search.

use super::grid_search::GridProposals;
use super::structure_search::{run_trials, search_request, StepChoices};
use super::*;
use crate::dsl::searched_name;
use crate::dsl::{refusal_detail, refuse_finetune, DslFinetuneOptions, DslTuningOptions};
use crate::generation::variant_from_choices;
use crate::plan::RefitScope;
use crate::split::scope_folds;
use crate::{SampleRelationSet, TrainingRequest};

/// A new optimiser for one search over the model `NodeId` of the plan, whose folds
/// are the inner folds.
pub type ScopeOptimizer<'a> = dyn FnMut(&DslTuningOptions, &ExecutionPlan, &NodeId) -> Result<Box<dyn HostHpoProposalSource>>
    + 'a;

/// What the search of one scope chose, for display. The parameters are also in the
/// signed lineage, as a fingerprint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoldSearch {
    /// The outer fold. Absent: the final model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_id: Option<FoldId>,
    pub node_id: NodeId,
    pub params: BTreeMap<String, serde_json::Value>,
    /// Mean, or best, of the scores of the inner folds.
    pub score: f64,
    /// Engine, sampler, pruner and seed of the search.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub optimizer: BTreeMap<String, serde_json::Value>,
    /// Empty for a final model that takes the parameters of its one holdout fold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trials: Vec<VariantRecord>,
}

impl FoldSearch {
    /// `params` of the model with those that this search chose.
    pub(crate) fn apply(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
    ) -> BTreeMap<String, serde_json::Value> {
        let mut params = params.clone();
        params.extend(self.params.clone());
        params
    }
}

/// The searches of one training.
pub(crate) struct FoldSearches<'a, 'o> {
    optimizer: &'a mut ScopeOptimizer<'o>,
    controllers: &'a RuntimeControllerRegistry,
    provider: &'a dyn RuntimeDataProvider,
    /// The inner folds of each outer fold.
    inner: Vec<(FoldId, FoldSet)>,
    /// The one fold of the search of the final model. Absent: the outer folds.
    last: Option<FoldSet>,
    done: BTreeMap<VariantId, Vec<FoldSearch>>,
    pub(crate) warnings: Vec<String>,
}

impl<'a, 'o> FoldSearches<'a, 'o> {
    /// Make every inner fold before any fit. None without `finetune_params`.
    pub(crate) fn new(
        request: &TrainingRequest,
        relations: &SampleRelationSet,
        controllers: &'a RuntimeControllerRegistry,
        provider: &'a dyn RuntimeDataProvider,
        optimizer: Option<&'a mut ScopeOptimizer<'o>>,
    ) -> Result<Option<Self>> {
        let Some((node, options)) = DslFinetuneOptions::of_graph(&request.graph)? else {
            return Ok(None);
        };
        let refuse = |detail: String| refuse_finetune(node.as_str(), detail);
        let optimizer =
            optimizer.ok_or_else(|| refuse("the search needs a host with an optimiser".into()))?;
        let split = request.campaign.split_invocation.as_ref();
        let folds = split.and_then(|split| split.fold_set.as_ref());
        let outer = folds.map_or(&[][..], |folds| &folds.folds);
        let holdout = options.holdout();
        let folds_of = |outer: &crate::FoldAssignment| {
            scope_folds(request, relations, outer, holdout, provider, controllers)
                .map_err(|error| refuse(refusal_detail(error)))
        };
        let inner = outer
            .iter()
            .map(|outer| Ok((outer.fold_id.clone(), folds_of(outer)?)));
        let inner = inner.collect::<Result<_>>()?;
        let last = folds.filter(|_| holdout.is_some()).map(|folds| {
            folds_of(&crate::FoldAssignment {
                fold_id: FoldId::new("refit")?,
                train_sample_ids: folds.sample_ids.clone(),
                validation_sample_ids: Vec::new(),
                metadata: BTreeMap::new(),
            })
        });
        Ok(Some(Self {
            optimizer,
            controllers,
            provider,
            inner,
            last: last.transpose()?,
            done: BTreeMap::new(),
            warnings: Vec::new(),
        }))
    }

    /// Whether the model of `plan` has a search: a choice can hold a model without one.
    pub(crate) fn applies(plan: &ExecutionPlan) -> Result<bool> {
        Ok(DslFinetuneOptions::of_graph(&plan.graph_plan.graph)?.is_some())
    }

    /// FIT_CV of the one variant of `plan`: each fold with the winner of its search.
    pub(crate) fn fit_cv(
        &mut self,
        plan: &ExecutionPlan,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        let [variant] = plan.variants.as_slice() else {
            return Err(DagMlError::RuntimeValidation(
                "a search inside each fold runs one variant at a time".into(),
            ));
        };
        let mut searches = Vec::with_capacity(self.inner.len());
        for (fold, inner) in self.inner.clone() {
            searches.push(self.search(plan, variant, inner, Some(fold))?);
        }
        let results = SequentialScheduler.execute_searched_fit_cv(
            plan,
            variant,
            &searches,
            self.controllers,
            self.provider,
            ctx,
        )?;
        self.done.insert(variant.variant_id.clone(), searches);
        Ok(results)
    }

    /// The searches of the selected variant. For a refit, search on all the training
    /// rows with the outer folds, and write the winner in `plan`.
    pub(crate) fn select(
        &mut self,
        plan: &mut ExecutionPlan,
        selected: &VariantPlan,
        refit: bool,
    ) -> Result<Vec<FoldSearch>> {
        let mut searches = self.done.remove(&selected.variant_id).unwrap_or_default();
        if !refit || searches.is_empty() {
            return Ok(searches);
        }
        let split = plan.campaign.split_invocation.as_ref();
        let last = if split.is_some_and(|split| split.refit_scope == RefitScope::HoldoutTrain) {
            // The final model learns from the training rows of this one fold.
            FoldSearch {
                fold_id: None,
                trials: Vec::new(),
                ..searches[0].clone()
            }
        } else {
            // Each pipeline that `refit` keeps searches on the same folds.
            let folds = match self.last.clone() {
                Some(folds) => folds,
                None => {
                    let mut folds = plan.fold_set.clone().ok_or_else(|| {
                        let detail = "a search needs the folds of the recipe";
                        DagMlError::RuntimeValidation(detail.into())
                    })?;
                    folds.name_inner_folds("refit")?;
                    folds
                }
            };
            self.search(plan, selected, folds, None)
                .map_err(DagMlError::outside_cross_validation)?
        };
        let node = plan.node_plans.get_mut(&last.node_id).expect("searched");
        node.params = last.apply(&node.params);
        node.params_fingerprint = stable_json_fingerprint(&node.params)?;
        plan.validate()?;
        searches.push(last);
        Ok(searches)
    }

    fn search(
        &mut self,
        plan: &ExecutionPlan,
        variant: &VariantPlan,
        folds: FoldSet,
        fold_id: Option<FoldId>,
    ) -> Result<FoldSearch> {
        let place = match &fold_id {
            Some(fold) => format!("the search of fold `{fold}`"),
            None => "the search of the final model".into(),
        };
        let (node, options) = DslFinetuneOptions::of_graph(&plan.graph_plan.graph)?
            .ok_or_else(|| DagMlError::RuntimeValidation("the model has no search".into()))?;
        let study = scope_plan(plan, variant, folds, node, &options.trial_params)?;
        let metric = options.search.metric.as_deref();
        let metric = metric.and_then(RegressionMetricKind::from_name);
        let metric = metric
            .ok_or_else(|| DagMlError::RuntimeValidation("the search names no metric".into()))?;
        let paths = options.search.space.keys().collect();
        let grid = options.search.is_grid();
        let grid = grid.then(|| GridProposals::new(&options.search, [(None, paths)]));
        let grid = grid.transpose()?;
        let mut search = search_request(&options.search, metric, node.clone(), grid.as_ref())?;
        search.fold_score_reduction = Some(options.eval_mode);
        let paths = options.search.space.keys();
        search.parameter_bindings = paths
            .map(|path| {
                let binding = HostHpoParameterBinding {
                    node_id: node.clone(),
                    param_path: searched_name(path).into(),
                };
                (path.clone(), binding)
            })
            .collect();
        let mut source: Box<dyn HostHpoProposalSource> = match grid {
            Some(grid) => Box::new(grid),
            None => (self.optimizer)(&options.search, &study, node)?,
        };
        let (controllers, provider) = (self.controllers, self.provider);
        let source = source.as_mut();
        let named = StepChoices::new();
        let mut done = run_trials(&study, controllers, provider, &search, source, &named, None)
            .map_err(|error| error_in(error, format_args!("{place}")))?;
        let warning = done.warning.map(|warning| format!("In {place}, {warning}"));
        self.warnings.extend(warning);
        let score = done.records[done.result.selected_trial_index as usize].score;
        // The search is that of one step: its parameters need no `model.`.
        let names = |params: BTreeMap<String, serde_json::Value>| {
            let params = params.into_iter();
            let params = params.map(|(path, value)| (searched_name(&path).to_string(), value));
            params.collect::<BTreeMap<_, _>>()
        };
        for trial in &mut done.records {
            trial.params = names(std::mem::take(&mut trial.params));
        }
        Ok(FoldSearch {
            fold_id,
            node_id: node.clone(),
            params: names(done.result.selected_params),
            score: score.expect("the winner has a score"),
            optimizer: search.optimizer_descriptor,
            trials: done.records,
        })
    }
}

/// `plan` with one variant that has no choice left, on the inner folds of a scope.
/// The trials fit `searched` with `trial_params`.
fn scope_plan(
    plan: &ExecutionPlan,
    variant: &VariantPlan,
    folds: FoldSet,
    searched: &NodeId,
    trial_params: &BTreeMap<String, serde_json::Value>,
) -> Result<ExecutionPlan> {
    let mut study = plan.clone();
    for (id, node) in &mut study.node_plans {
        node.params = variant.effective_params_for_node(id, &node.params)?;
        if id == searched {
            node.params.extend(trial_params.clone());
        }
        node.params_fingerprint = stable_json_fingerprint(&node.params)?;
    }
    let root_seed = study.campaign.root_seed;
    study.variants = vec![variant_from_choices(BTreeMap::new(), root_seed)?];
    if let Some(split) = &mut study.campaign.split_invocation {
        split.fold_set = Some(folds.clone());
        split.split_record = None;
        split.refit_scope = RefitScope::FullTrain;
    }
    study.fold_set = Some(folds);
    study.campaign_fingerprint = stable_json_fingerprint(&study.campaign)?;
    Ok(study)
}
