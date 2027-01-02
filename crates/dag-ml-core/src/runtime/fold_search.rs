//! The search of `finetune_params`: one for each set of training rows that fits the model,
//! and one for the final model. A model below a stack is also fitted inside the training rows
//! of each outer fold, and has a search for each of these fits. The host supplies one
//! optimiser for each search.

use std::sync::Arc;

use super::grid_search::GridProposals;
use super::structure_search::{run_trials, search_request, StepChoices, WRITTEN_OPTIONS};
use super::*;
use crate::dsl::finetune::FINETUNE_METADATA_KEY;
use crate::dsl::searched_name;
use crate::dsl::{
    refusal_detail, refuse_finetune, DslFinetuneOptions, DslTuningOptions,
    DSL_TRAINING_RECIPE_METADATA_KEY,
};
use crate::generation::variant_from_choices;
use crate::plan::{prune_plan_to_active, RefitScope};
use crate::split::scope_folds;
use crate::{FoldAssignment, Relations, Shared, TrainingRequest};

/// What a host gives to the searches of a training. Each worker of a run calls it for the folds
/// that it computes.
pub trait ScopeHost: Sync {
    /// A new optimiser for one search over the model `NodeId` of the plan, whose folds are the
    /// inner folds.
    fn optimizer(
        &self,
        options: &DslTuningOptions,
        plan: &ExecutionPlan,
        node: &NodeId,
    ) -> Result<Box<dyn HostHpoProposalSource>>;

    /// The keeper of the finished trials of one search. `scope` names the search: its variant,
    /// its model and its fold.
    fn trials(&self, _scope: &str) -> Result<Option<KeptTrials>> {
        Ok(None)
    }
}

impl<F> ScopeHost for F
where
    F: Fn(&DslTuningOptions, &ExecutionPlan, &NodeId) -> Result<Box<dyn HostHpoProposalSource>>
        + Sync,
{
    fn optimizer(
        &self,
        options: &DslTuningOptions,
        plan: &ExecutionPlan,
        node: &NodeId,
    ) -> Result<Box<dyn HostHpoProposalSource>> {
        self(options, plan, node)
    }
}

/// A host without a keeper is a function that makes the optimisers.
pub type ScopeOptimizer<'a> = dyn ScopeHost + 'a;

/// The finished trials of one search that another run continues, and their keeper.
pub struct KeptTrials {
    /// The trials of the run before. The search does not fit them again.
    pub finished: Option<HostHpoCheckpoint>,
    /// Receives all the finished trials after each new one.
    pub progress: Box<dyn HostHpoProgress>,
}

/// What the search of one scope chose, for display. The parameters are also in the
/// signed lineage, as a fingerprint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoldSearch {
    /// The outer fold, or the inner fold of a stack. Absent: the final model.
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

/// Makes the search of one scope. The workers of a run share it.
pub(crate) struct FoldSearcher<'a> {
    optimizer: &'a ScopeOptimizer<'a>,
    controllers: &'a RuntimeControllerRegistry,
    request: &'a TrainingRequest,
    relations: &'a Relations,
    /// The inner folds of each outer fold, for each searched model.
    inner: BTreeMap<(NodeId, FoldId), Shared<FoldSet>>,
}

/// The searches of one training.
pub(crate) struct FoldSearches<'a> {
    pub(crate) searcher: Arc<FoldSearcher<'a>>,
    provider: &'a dyn RuntimeDataProvider,
    /// The one fold of the search of a final model. Absent: the outer folds.
    last: BTreeMap<NodeId, Shared<FoldSet>>,
    done: BTreeMap<VariantId, Vec<FoldSearch>>,
    pub(crate) warnings: Vec<String>,
}

impl<'a> FoldSearches<'a> {
    /// Make the inner folds of the outer ones before any fit. None without `finetune_params`.
    pub(crate) fn new(
        request: &'a TrainingRequest,
        relations: &'a Relations,
        controllers: &'a RuntimeControllerRegistry,
        provider: &'a dyn RuntimeDataProvider,
        optimizer: Option<&'a ScopeOptimizer<'a>>,
    ) -> Result<Option<Self>> {
        let searched = DslFinetuneOptions::of_graph(&request.graph)?;
        let Some((first, _)) = searched.first() else {
            return Ok(None);
        };
        let optimizer = optimizer.ok_or_else(|| {
            refuse_finetune(first.as_str(), "the search needs a host with an optimiser")
        })?;
        let mut searcher = FoldSearcher {
            optimizer,
            controllers,
            request,
            relations,
            inner: BTreeMap::new(),
        };
        let mut last = BTreeMap::new();
        let split = request.campaign.split_invocation.as_ref();
        let folds = split.and_then(|split| split.fold_set.as_ref());
        for (node, options) in searched {
            let Some(folds) = folds else { continue };
            for outer in &folds.folds {
                let inner = searcher.folds_of(node, &options, (folds, outer), provider)?;
                let key = (node.clone(), outer.fold_id.clone());
                searcher.inner.insert(key, inner.into());
            }
            let rows = split.filter(|_| options.holdout().is_some());
            if let Some(rows) = rows.and_then(|split| split.refit_sample_ids()) {
                let scope = FoldAssignment {
                    fold_id: FoldId::new("refit")?,
                    train_sample_ids: rows,
                    validation_sample_ids: Vec::new(),
                    metadata: BTreeMap::new(),
                };
                let one = searcher.folds_of(node, &options, (folds, &scope), provider)?;
                last.insert(node.clone(), one.into());
            }
        }
        Ok(Some(Self {
            searcher: Arc::new(searcher),
            provider,
            last,
            done: BTreeMap::new(),
            warnings: Vec::new(),
        }))
    }

    /// Whether a model of `plan` has a search: a choice can hold a model without one.
    pub(crate) fn applies(plan: &ExecutionPlan) -> Result<bool> {
        Ok(!DslFinetuneOptions::of_graph(&plan.graph_plan.graph)?.is_empty())
    }

    /// FIT_CV of the one variant of `plan`: each fold with the winner of its search.
    pub(crate) fn fit_cv(
        &mut self,
        plan: &ExecutionPlan,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        let variant = only_variant(plan)?;
        let searches = self
            .searcher
            .search_folds(plan, variant, None, self.provider)?;
        self.fit_searched(plan, searches, ctx)
    }

    /// FIT_CV of the one variant of `plan` with the winners of these searches.
    pub(crate) fn fit_searched(
        &mut self,
        plan: &ExecutionPlan,
        searches: Vec<(FoldSearch, Option<String>)>,
        ctx: &mut RunContext,
    ) -> Result<Vec<NodeResult>> {
        let variant = only_variant(plan)?;
        let (searches, warnings): (Vec<_>, Vec<_>) = searches.into_iter().unzip();
        self.warnings.extend(warnings.into_iter().flatten());
        ctx.use_searches(&searches);
        let results = SequentialScheduler.execute_campaign_phase_with_data_provider(
            plan,
            self.searcher.controllers,
            self.provider,
            ctx,
            Phase::FitCv,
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
        let holdout = split.is_some_and(|split| split.refit_scope == RefitScope::HoldoutTrain);
        let mut finals = Vec::new();
        for (node, options) in DslFinetuneOptions::of_graph(&plan.graph_plan.graph)? {
            if holdout {
                // The final model learns from the training rows of this one fold.
                let own = searches.iter().find(|search| search.node_id == *node);
                finals.push(FoldSearch {
                    fold_id: None,
                    trials: Vec::new(),
                    ..own.expect("each model has its searches").clone()
                });
                continue;
            }
            // Each pipeline that `refit` keeps searches on the same folds.
            let folds = match self.last.get(node).cloned() {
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
            let place = (node, &options, None);
            let search = self
                .searcher
                .search(plan, selected, folds, place, self.provider);
            let (search, warning) = search.map_err(DagMlError::outside_cross_validation)?;
            self.warnings.extend(warning);
            finals.push(search);
        }
        for last in &finals {
            let node = plan.node_plans.get_mut(&last.node_id).expect("searched");
            node.params = last.apply(&node.params);
            node.params_fingerprint = stable_json_fingerprint(&node.params)?;
        }
        plan.validate()?;
        searches.extend(finals);
        Ok(searches)
    }
}

/// The variant of a plan of one candidate.
pub(crate) fn only_variant(plan: &ExecutionPlan) -> Result<&VariantPlan> {
    let [variant] = plan.variants.as_slice() else {
        let message = "the folds of a candidate have the plan of one variant";
        return Err(DagMlError::RuntimeValidation(message.into()));
    };
    Ok(variant)
}

impl FoldSearcher<'_> {
    /// The inner folds of the training rows of a fold.
    fn folds_of(
        &self,
        node: &NodeId,
        options: &DslFinetuneOptions,
        fold: (&FoldSet, &FoldAssignment),
        provider: &dyn RuntimeDataProvider,
    ) -> Result<FoldSet> {
        let (request, relations) = (self.request, self.relations);
        let holdout = options.holdout();
        scope_folds(
            request,
            relations,
            fold,
            holdout,
            provider,
            self.controllers,
        )
        .map_err(|error| refuse_finetune(node.as_str(), refusal_detail(error)))
    }

    /// The searches of the models of `plan` for each fold that fits them, or for `only` one
    /// outer fold, each with its warning.
    pub(crate) fn search_folds(
        &self,
        plan: &ExecutionPlan,
        variant: &VariantPlan,
        only: Option<&FoldId>,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<Vec<(FoldSearch, Option<String>)>> {
        let searched = DslFinetuneOptions::of_graph(&plan.graph_plan.graph)?;
        // Make every inner fold before any fit.
        let mut places = Vec::new();
        for (node, options) in &searched {
            for (folds, fold) in self.fits_of(plan, node)? {
                if only.is_some_and(|only| *only != fold.fold_id) {
                    continue;
                }
                let known = self.inner.get(&((*node).clone(), fold.fold_id.clone()));
                let inner = match known {
                    Some(inner) => inner.clone(),
                    None => self
                        .folds_of(node, options, (&folds, &fold), provider)?
                        .into(),
                };
                places.push((inner, (*node, options, Some(fold.fold_id))));
            }
        }
        let places = places.into_iter();
        places
            .map(|(inner, place)| self.search(plan, variant, inner, place, provider))
            .collect()
    }

    /// The folds that fit `node`, each with its set: the outer ones, and those that give the
    /// training predictions of the stacks that read the node.
    fn fits_of(
        &self,
        plan: &ExecutionPlan,
        node: &NodeId,
    ) -> Result<Vec<(Shared<FoldSet>, FoldAssignment)>> {
        let mut sets = Vec::from_iter(plan.fold_set.clone());
        for reader in plan.node_plans.keys() {
            let refit = self.request.options.refit;
            for campaign in nested_campaigns(plan, reader, refit)? {
                if campaign.base_node_ids.contains(node) {
                    sets.extend(
                        campaign
                            .inner_fold_sets()
                            .map(|(_, set)| set.clone().into()),
                    );
                }
            }
        }
        let mut seen = BTreeSet::new();
        let mut fits = Vec::new();
        for set in sets {
            for fold in &set.folds {
                if seen.insert(fold.fold_id.clone()) {
                    fits.push((set.clone(), fold.clone()));
                }
            }
        }
        Ok(fits)
    }

    fn search(
        &self,
        plan: &ExecutionPlan,
        variant: &VariantPlan,
        folds: Shared<FoldSet>,
        (node, options, fold_id): (&NodeId, &DslFinetuneOptions, Option<FoldId>),
        provider: &dyn RuntimeDataProvider,
    ) -> Result<(FoldSearch, Option<String>)> {
        let place = match &fold_id {
            Some(fold) => format!("the search of fold `{fold}`"),
            None => "the search of the final model".into(),
        };
        let study = scope_plan(plan, variant, folds, node, &options.trial_params)?;
        let (Some(name), Some(objective)) = (&options.search.metric, options.search.direction)
        else {
            return Err(DagMlError::RuntimeValidation(
                "the search names no metric".into(),
            ));
        };
        let name = name.clone();
        let metric = SelectionMetric {
            name: name.name().into(),
            objective,
        };
        let paths = options.search.space.keys().collect();
        let grid = options.search.is_grid();
        let grid = grid.then(|| GridProposals::new(&options.search, [(None, paths)]));
        let grid = grid.transpose()?;
        let mut written = serde_json::to_value(options)?;
        if let serde_json::Value::Object(common) = written["search"].take() {
            written.as_object_mut().expect("options").extend(common);
        }
        let common = &options.search;
        let mut search = search_request(common, written, &metric, node.clone(), grid.as_ref())?;
        search.fold_score_reduction = Some(options.eval_mode);
        let paths = options.search.space.keys();
        search.parameter_bindings = paths
            .map(|path| {
                let binding = HostHpoParameterBinding {
                    node_id: node.clone(),
                    param_path: searched_name(path).into(),
                    copies: Vec::new(),
                };
                (path.clone(), binding)
            })
            .collect();
        let mut source: Box<dyn HostHpoProposalSource> = match grid {
            Some(grid) => Box::new(grid),
            None => self.optimizer.optimizer(&options.search, &study, node)?,
        };
        let fold = fold_id.as_ref().map_or("final", |fold| fold.as_str());
        let scope = format!("{fold} {node} {}", variant.variant_id);
        let mut kept = self.optimizer.trials(&scope)?;
        let checkpoint = if let Some(kept) = &mut kept {
            let options = HostHpoResumeOptions {
                data_fingerprint: stable_json_fingerprint(&self.request.data_identities)?,
                checkpoint: kept.finished.take(),
            };
            let progress: &mut dyn HostHpoProgress = kept.progress.as_mut();
            Some((options, progress))
        } else {
            None
        };
        let controllers = self.controllers;
        let source = source.as_mut();
        let named = StepChoices::new();
        let mut done = run_trials(
            &study,
            controllers,
            provider,
            &search,
            source,
            &named,
            checkpoint,
        )
        .map_err(|error| error_in(error, format_args!("{place}")))?;
        let warning = done.warning.map(|warning| format!("In {place}, {warning}"));
        let score = done.records[done.result.selected_trial_index as usize].score;
        // The search is that of one step: its parameters need no `model.`.
        let names = |params: BTreeMap<String, serde_json::Value>| {
            let params = params.into_iter();
            let params = params.map(|(path, value)| (searched_name(&path).to_string(), value));
            params.collect::<BTreeMap<_, _>>()
        };
        for trial in &mut done.records {
            let tried = names(std::mem::take(&mut trial.params));
            trial.params = options.trial_params.clone();
            trial.params.extend(tried);
        }
        search.optimizer_descriptor.remove(WRITTEN_OPTIONS);
        let mut params = names(done.result.selected_params);
        params.retain(|name, _| !options.step_params.contains(name));
        let search = FoldSearch {
            fold_id,
            node_id: node.clone(),
            params,
            score: score.expect("the winner has a score"),
            optimizer: search.optimizer_descriptor,
            trials: done.records,
        };
        Ok((search, warning))
    }
}

/// The part of `plan` that gives `searched`, with one variant that has no choice left, on the
/// inner folds of a scope. The trials fit `searched` with `trial_params`.
fn scope_plan(
    plan: &ExecutionPlan,
    variant: &VariantPlan,
    folds: Shared<FoldSet>,
    searched: &NodeId,
    trial_params: &BTreeMap<String, serde_json::Value>,
) -> Result<ExecutionPlan> {
    let mut study = plan.clone();
    study.id = "plan:search".into();
    // The recipe, its ids and the options of the search hold `n_trials`, which the kept trials
    // of the same search can have lower. No trial reads them.
    let graph = &mut study.graph_plan.graph;
    graph.id = "graph:search".into();
    for node in &mut graph.nodes {
        node.metadata.remove(FINETUNE_METADATA_KEY);
    }
    if let Some(source) = graph.metadata.get_mut("training_operator_source_dsl") {
        *source = serde_json::Value::Null;
    }
    study.campaign.id = "campaign:search".into();
    let metadata = &mut study.campaign.metadata;
    metadata.remove(DSL_TRAINING_RECIPE_METADATA_KEY);
    study.graph_fingerprint = stable_json_fingerprint(&study.graph_plan.graph)?;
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
    let node = BTreeSet::from([searched.clone()]);
    prune_plan_to_active(&study, &node, &BTreeSet::new(), &study.variants[0])
}
