//! The search of a training recipe over its structures and the parameters of
//! their models. The host supplies the optimiser; the trials run through the
//! host HPO, on the folds of the request.

use super::grid_search::GridProposals;
use super::*;
use crate::dsl::{
    searched_name, DslTrainingRecipe, DslTuningOptions, PipelineDslSpec,
    DSL_TRAINING_RECIPE_METADATA_KEY,
};
use crate::{ControllerRegistry, TrainingOutcome, TrainingRequest};

/// The key of the options that the recipe writes, in the description that a checkpoint signs.
pub(super) const WRITTEN_OPTIONS: &str = "written";

/// The parameter of a proposal that names its structure by its `recipe_id`.
pub const STRUCTURE_PARAMETER: &str = "structure";

/// A search that is ready to run.
pub struct StructureSearch<'a> {
    request: &'a TrainingRequest,
    tuning: DslTuningOptions,
    /// The request on the campaign that the catalogue of structures compiles.
    template: TrainingRequest,
    plan: ExecutionPlan,
    search: HostHpoSearchRequest,
    structures: Vec<HostHpoStructuralRecipe>,
    named: StepChoices,
    /// The points of `sampler: grid`, which needs no optimiser.
    grid: Option<GridProposals>,
}

/// The finished trials of a search that another run continues, and their keeper.
pub struct SearchCheckpoint<'a> {
    /// The trials of the run before. The search does not fit them again.
    pub finished: Option<HostHpoCheckpoint>,
    /// Receives all the finished trials after each new one.
    pub progress: &'a mut dyn HostHpoProgress,
}

/// The winner of a search and what the search did.
pub struct StructureSearchOutcome {
    /// The winner, for the ordinary training.
    pub request: TrainingRequest,
    trials: Vec<VariantRecord>,
    warning: Option<String>,
    summary: serde_json::Value,
}

/// The names that the recipe of a search gives to the parameters of its trials.
pub struct TrialNames {
    named: StepChoices,
    tuning: DslTuningOptions,
}

impl TrialNames {
    /// The parameters of a trial, under the names of the recipe.
    pub fn written(
        &self,
        mut params: BTreeMap<String, serde_json::Value>,
    ) -> BTreeMap<String, serde_json::Value> {
        name_steps(&mut params, &self.named);
        self.tuning.in_written_names(params)
    }
}

impl<'a> StructureSearch<'a> {
    /// `request` is compiled from `recipe`, which holds `tuning`, and has its folds.
    pub fn new(request: &'a TrainingRequest, recipe: &DslTrainingRecipe) -> Result<Self> {
        let steps = recipe.clone().with_tuning_paths()?.tuning.ok_or_else(|| {
            DagMlError::RuntimeValidation("the recipe has no `tuning` search".into())
        })?;
        let mut registry = ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone())?;
        }
        let source = request.graph.metadata.get("training_operator_source_dsl");
        let mut source: PipelineDslSpec =
            serde_json::from_value(source.cloned().unwrap_or_default())?;
        // The catalogue compiles this source again: it needs the whole campaign.
        // The recipe and the ids made from it hold `n_trials`, which a checkpoint of the
        // same search can have lower: the winner gets them back.
        let mut campaign = request.campaign.clone().into_value();
        let intervals = steps.intervals();
        if let (Some(own), Some(split)) = (&intervals, &mut campaign.split_invocation) {
            // Each trial predicts the calibration rows. The winner keeps the folds of the
            // request, where they are in no part when other rows score the trials.
            let folds = split.fold_set.iter_mut().flat_map(|set| &mut set.folds);
            for fold in folds {
                let known = &mut fold.validation_sample_ids;
                known.retain(|id| !own.calibration_sample_ids.contains(id));
                known.extend(own.calibration_sample_ids.iter().cloned());
            }
        }
        campaign.metadata.remove(DSL_TRAINING_RECIPE_METADATA_KEY);
        source.campaign_id = Some("campaign:search".into());
        source.root_seed = campaign.root_seed;
        source.leakage_policy = Some(campaign.leakage_policy);
        source.aggregation_policy = Some(campaign.aggregation_policy);
        source.split_invocation = campaign.split_invocation;
        source.inner_cv = campaign.inner_cv;
        source.campaign_metadata = campaign.metadata;
        source.data_bindings = campaign.data_bindings.into_values().flatten().collect();
        let tuning = steps.of_parameters();
        let paths = tuning.space.keys();
        let paths = paths.map(|path| (path.clone(), searched_name(path).to_string()));
        let catalogue = prepare_host_hpo_structural_catalogue(
            &source,
            &registry,
            paths.collect(),
            STRUCTURE_PARAMETER.into(),
        )?;
        let compiled = crate::compile_pipeline_dsl_with_generation_and_controller_registry(
            &catalogue.source_dsl,
            &registry,
        )?;
        let mut template = request.clone();
        template.graph = compiled.graph;
        template.campaign = compiled.campaign_template.into();
        let plan = crate::build_execution_plan(
            "plan:search",
            template.graph.clone(),
            template.campaign.clone(),
            &registry,
        )?;
        let metric = &request.options.selection.metric;
        let target = catalogue.entries[0].target_node.clone();
        let named = catalogue.entries.iter().map(|one| {
            let id = one.recipe_id.to_string();
            (id, steps.step_choices(&one.graph))
        });
        let named = named.collect();
        let structures = catalogue.entries.iter().map(|one| {
            let paths = one.parameter_bindings.keys().collect();
            (Some(one.recipe_id.as_str()), paths)
        });
        let grid = tuning.is_grid();
        let grid = grid.then(|| GridProposals::new(&tuning, structures));
        let grid = grid.transpose()?;
        let written = serde_json::to_value(&tuning)?;
        let search = search_request(&tuning, written, metric, target, grid.as_ref())?;
        Ok(Self {
            request,
            tuning,
            template,
            plan,
            structures: catalogue.entries.clone(),
            named,
            search: HostHpoSearchRequest {
                structural_catalogue: Some(catalogue),
                direction: intervals
                    .as_ref()
                    .map_or(search.direction, |own| own.metric.objective()),
                intervals,
                ..search
            },
            grid,
        })
    }

    /// Whether the best trial has the lowest score or the highest one.
    pub fn direction(&self) -> crate::selection::MetricObjective {
        self.search.direction
    }

    /// The options, with the searched parameters of the steps only.
    pub fn tuning(&self) -> &DslTuningOptions {
        &self.tuning
    }

    /// Each structure, with the parameters that a proposal gives for it.
    pub fn structures(&self) -> &[HostHpoStructuralRecipe] {
        &self.structures
    }

    /// How the recipe names the parameters of a trial.
    pub fn trial_names(&self) -> TrialNames {
        TrialNames {
            named: self.named.clone(),
            tuning: self.tuning.clone(),
        }
    }

    /// The plan of all the structures, for the controllers of the host.
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// Try the proposals of the optimiser that the host makes, or the points of the
    /// grid. A failed or pruned trial is never ranked, and a tie goes to the first
    /// trial. Without a scored trial, the first error is the result. With a checkpoint,
    /// the search has the winner that it has without a stop.
    pub fn run(
        mut self,
        optimizer: &mut dyn FnMut(&Self) -> Result<Box<dyn HostHpoProposalSource>>,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        checkpoint: Option<SearchCheckpoint<'_>>,
    ) -> Result<StructureSearchOutcome> {
        let mut source = match self.grid.take() {
            Some(grid) => Box::new(grid),
            None => optimizer(&self)?,
        };
        let data = stable_json_fingerprint(&self.request.data_identities)?;
        let checkpoint = checkpoint.map(|SearchCheckpoint { finished, progress }| {
            let options = HostHpoResumeOptions {
                data_fingerprint: data,
                checkpoint: finished,
            };
            (options, progress)
        });
        let TrialRun {
            result,
            mut records,
            warning,
        } = run_trials(
            &self.plan,
            controllers,
            provider,
            &self.search,
            source.as_mut(),
            &self.named,
            checkpoint,
        )?;
        let mut winner = resolve_host_hpo_structural_winner(&self.search, &result, &self.template)?;
        let campaign = &self.request.campaign;
        winner.campaign.id = campaign.id.clone();
        winner.campaign.split_invocation = campaign.split_invocation.clone();
        let recipe = campaign
            .metadata
            .get_key_value(DSL_TRAINING_RECIPE_METADATA_KEY);
        let recipe = recipe.map(|(key, recipe)| (key.clone(), recipe.clone()));
        winner.campaign.metadata.extend(recipe);
        // The compiled source has no shape plan of the request.
        let mut shapes = campaign.shape_plans.clone();
        shapes.retain(|id, _| winner.graph.nodes.iter().any(|node| &node.id == id));
        winner.campaign.shape_plans = shapes;
        winner.request_fingerprint = winner.compute_fingerprint()?;
        winner.validate()?;

        let names = self.trial_names();
        let best_params = names.written(result.selected_params);
        for trial in &mut records {
            trial.params = names.written(std::mem::take(&mut trial.params));
        }
        let count = |status| {
            records
                .iter()
                .filter(|trial| trial.status == status)
                .count()
        };
        let mut summary = serde_json::json!({
            "n_scored": count(VariantStatus::Scored),
            "n_pruned": count(VariantStatus::Pruned),
            "n_failed": count(VariantStatus::Failed),
            "best_trial": result.selected_trial_index,
            "best_params": best_params,
            "best_value": records[result.selected_trial_index as usize].score,
            "fold_score_reduction": self.search.fold_score_reduction,
            "n_trials": self.search.trial_budget,
            "note": "The search chose this model with its validation score, so that score is optimistic. Use test rows for an independent one.",
        });
        self.search.optimizer_descriptor.remove(WRITTEN_OPTIONS);
        for (key, value) in self.search.optimizer_descriptor {
            summary[key] = value;
        }
        Ok(StructureSearchOutcome {
            request: winner,
            warning,
            trials: records,
            summary,
        })
    }
}

impl StructureSearchOutcome {
    /// Write the trials and the summary into the outcome of the winner.
    pub fn describe(self, mut outcome: TrainingOutcome) -> Result<TrainingOutcome> {
        outcome.variant_records = self.trials;
        outcome.warnings.extend(self.warning);
        outcome.warnings.sort();
        outcome.diagnostics.insert("tuning".into(), self.summary);
        let fold_predictions = std::mem::take(&mut outcome.fold_predictions);
        let selection = outcome.selection.take();
        outcome = outcome.signed()?;
        outcome.fold_predictions = fold_predictions;
        outcome.selection = selection;
        Ok(outcome)
    }
}

/// The search of `tuning` options over the model `target`. A grid has no more
/// trials than points. `written` has all the options of the recipe: the trials of a checkpoint
/// belong to these options, with any number of trials.
pub(super) fn search_request(
    tuning: &DslTuningOptions,
    mut written: serde_json::Value,
    metric: &SelectionMetric,
    target: NodeId,
    grid: Option<&GridProposals>,
) -> Result<HostHpoSearchRequest> {
    let pruner = tuning.pruner();
    let intervals = tuning.intervals();
    let measured = intervals.as_ref().map(|own| own.metric);
    let mut optimizer = serde_json::json!({
        "engine": tuning.engine, "sampler": tuning.sampler(), "pruner": pruner, "seed": tuning.seed(),
        "metric": measured.map_or(metric.name.as_str(), |own| own.name()),
        "direction": measured.map_or(metric.objective, IntervalMetric::objective),
    });
    if let Some(own) = &intervals {
        optimizer["coverage"] = own.coverage.into();
    }
    if !tuning.phases.is_empty() {
        optimizer["phases"] = serde_json::to_value(&tuning.phases)?;
    }
    let mut trials = tuning.trials();
    if let Some(grid) = grid {
        optimizer["grid_points"] = grid.size().into();
        trials = tuning
            .n_trials
            .map_or(grid.size(), |_| trials.min(grid.size()));
    }
    if let Some(written) = written.as_object_mut() {
        // The description has these with their defaults.
        written.retain(|key, _| key != "n_trials" && optimizer.get(key).is_none());
    }
    optimizer[WRITTEN_OPTIONS] = crate::dsl::whole_numbers(written);
    let phases = tuning.phases.iter().map(|phase| phase.n_trials.get());
    Ok(HostHpoSearchRequest {
        target_node: target,
        trial_budget: trials,
        metric: metric.name.clone(),
        direction: metric.objective,
        optimizer_descriptor: serde_json::from_value(optimizer)?,
        phase_trial_budgets: phases.collect(),
        progressive_pruning: pruner != "none",
        fold_score_reduction: Some(HostHpoFoldReduction::Mean),
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
    })
}

/// By structure, the choices of the steps that the search names.
pub(super) type StepChoices = BTreeMap<String, BTreeMap<String, serde_json::Value>>;

/// Write the choice of each named step in place of the structure of a proposal.
fn name_steps(params: &mut BTreeMap<String, serde_json::Value>, named: &StepChoices) {
    let structure = params.remove(STRUCTURE_PARAMETER);
    let structure = structure.as_ref().and_then(serde_json::Value::as_str);
    let steps = structure.and_then(|id| named.get(id));
    params.extend(steps.cloned().unwrap_or_default());
}

/// The trials of one search. A failed trial is in the warning.
pub(super) struct TrialRun {
    pub(super) result: HostHpoSearchResult,
    pub(super) records: Vec<VariantRecord>,
    pub(super) warning: Option<String>,
}

pub(super) fn run_trials(
    plan: &ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    search: &HostHpoSearchRequest,
    source: &mut dyn HostHpoProposalSource,
    named: &StepChoices,
    checkpoint: Option<(HostHpoResumeOptions, &mut dyn HostHpoProgress)>,
) -> Result<TrialRun> {
    let mut trials = Trials {
        source,
        named,
        proposal: BTreeMap::new(),
        clock: CallClock::start(),
        records: Vec::new(),
        failures: Vec::new(),
    };
    let result = match checkpoint {
        None => SequentialScheduler.execute_host_hpo_search(
            plan,
            controllers,
            provider,
            search,
            &mut trials,
        )?,
        Some((options, progress)) => {
            trials.replay(
                plan,
                search,
                &prepare_host_hpo_checkpoint(plan, search, &options)?,
            )?;
            let outcome = SequentialScheduler.execute_resumable_host_hpo_search(
                plan,
                controllers,
                provider,
                search,
                &mut trials,
                &options,
                progress,
            )?;
            outcome.result.ok_or_else(|| {
                let message = "no trial of the search has a score";
                DagMlError::RuntimeValidation(message.into())
            })?
        }
    };
    let records = trials.records;
    let scored = records
        .iter()
        .filter(|trial| trial.status == VariantStatus::Scored);
    let failed = failure_warning("trial", &trials.failures, records.len(), scored.count());
    let grid = search.optimizer_descriptor.get("grid_points");
    let left = grid.and_then(serde_json::Value::as_u64);
    let left = left.filter(|points| *points > u64::from(search.trial_budget));
    let left = left.map(|points| {
        format!(
            "the grid has {points} points and `n_trials` is {}: the other points were not tried",
            search.trial_budget
        )
    });
    let warnings = failed.into_iter().chain(left).collect::<Vec<_>>();
    Ok(TrialRun {
        warning: (!warnings.is_empty()).then(|| warnings.join("; ")),
        result,
        records,
    })
}

/// Records each trial between the optimiser and the scheduler.
struct Trials<'a> {
    source: &'a mut dyn HostHpoProposalSource,
    named: &'a StepChoices,
    /// The parameters of the trial that starts.
    proposal: BTreeMap<String, serde_json::Value>,
    clock: CallClock,
    records: Vec<VariantRecord>,
    failures: Vec<String>,
}

impl Trials<'_> {
    fn close(&mut self, status: VariantStatus, score: Option<f64>) {
        let trial = self.records.last_mut().expect("a planned trial");
        (trial.status, trial.score) = (status, score);
        trial.elapsed_ns = self.clock.elapsed().map(duration_ns);
    }

    /// Give the finished trials to the optimiser again, without a fit. With the same
    /// seed it makes the same proposals, so the checkpoint holds no state of it.
    fn replay(
        &mut self,
        plan: &ExecutionPlan,
        search: &HostHpoSearchRequest,
        finished: &HostHpoCheckpoint,
    ) -> Result<()> {
        let mut previous = None;
        for trial in &finished.trials {
            let index = trial.trial_index();
            let folds = plan.fold_set.iter().flat_map(|set| &set.folds);
            let (params, scores) = match trial {
                HostHpoTerminalTrial::Complete { evidence } => {
                    let scores = &evidence.objective_fold_scores;
                    let scores = folds.clone().map(|fold| scores[fold.fold_id.as_str()]);
                    (&evidence.params, scores.collect())
                }
                HostHpoTerminalTrial::Pruned { evidence } => {
                    (&evidence.params, evidence.intermediate_scores.clone())
                }
                HostHpoTerminalTrial::Failed { params, .. } => (params, Vec::new()),
            };
            let proposal = self.ask_in_phase(index, search.phase_index(index))?;
            if proposal.as_ref() != Some(params) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "the optimiser proposes other parameters for trial {index} than the \
                     checkpoint has: another version of the optimiser made it, or a sampler \
                     that depends on `n_trials`. Search again without the checkpoint"
                )));
            }
            let candidate = host_hpo_candidate_plan(
                plan,
                search,
                index,
                params,
                &finished.binding.objective_fingerprint,
                previous.take(),
            )?;
            self.candidate_planned(index, &candidate)?;
            previous = Some(candidate);
            if search.progressive_pruning {
                let mut seen = BTreeMap::new();
                for (step, (fold, score)) in folds.zip(scores).enumerate() {
                    seen.insert(fold.fold_id.to_string(), score);
                    let reduction = search.fold_score_reduction;
                    let reduction = reduction.unwrap_or(HostHpoFoldReduction::Best);
                    let score = reduce_host_hpo_fold_scores(&seen, reduction, search.direction)?;
                    self.report_intermediate(index, step as u32, score)?;
                }
            }
            match trial {
                HostHpoTerminalTrial::Complete { evidence } => self.tell(index, evidence.score)?,
                HostHpoTerminalTrial::Pruned { .. } => self.pruned(index)?,
                HostHpoTerminalTrial::Failed { error, .. } => {
                    self.records.last_mut().expect("a planned trial").error = Some(error.clone());
                    self.failures.push(error.clone());
                    self.fail(index, error)?;
                }
            }
            self.records.last_mut().expect("a planned trial").elapsed_ns = None;
        }
        Ok(())
    }
}

impl HostHpoProposalSource for Trials<'_> {
    fn ask(&mut self, index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        self.ask_in_phase(index, None)
    }

    fn ask_in_phase(
        &mut self,
        index: u32,
        phase: Option<u32>,
    ) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        let proposal = self.source.ask_in_phase(index, phase)?;
        self.proposal = proposal.clone().unwrap_or_default();
        Ok(proposal)
    }

    fn candidate_planned(&mut self, _: u32, plan: &ExecutionPlan) -> Result<()> {
        let trial = &plan.variants[0];
        let mut choices = Vec::new();
        for node in &plan.graph_plan.graph.nodes {
            choices.extend(step_choice(
                node,
                trial.effective_params_for_node(&node.id, &node.params)?,
            ));
        }
        self.records.push(VariantRecord {
            variant_id: trial.variant_id.clone(),
            choices,
            status: VariantStatus::Failed,
            params: {
                name_steps(&mut self.proposal, self.named);
                std::mem::take(&mut self.proposal)
            },
            node_params: trial.param_overrides_by_node()?,
            error: None,
            failed_fold: None,
            score: None,
            elapsed_ns: None,
        });
        self.clock = CallClock::start();
        Ok(())
    }

    fn evaluation_failed(&mut self, index: u32, error: DagMlError) -> DagMlError {
        let trial = self.records.last_mut().expect("a planned trial");
        let choices = describe(&trial.choices);
        if let DagMlError::OperatorFailure { summary, fold, .. } = &error {
            trial.error = Some(summary.clone());
            trial.failed_fold = fold.as_deref().cloned();
            self.failures.push(format!("{choices} ({summary})"));
        }
        error_in(error, format_args!("trial {index} ({choices})"))
    }

    fn report_intermediate(&mut self, index: u32, step: u32, score: f64) -> Result<bool> {
        self.source.report_intermediate(index, step, score)
    }

    fn tell(&mut self, index: u32, score: f64) -> Result<()> {
        self.close(VariantStatus::Scored, Some(score));
        self.source.tell(index, score)
    }

    fn pruned(&mut self, index: u32) -> Result<()> {
        self.close(VariantStatus::Pruned, None);
        self.source.pruned(index)
    }

    fn fail(&mut self, index: u32, error: &str) -> Result<()> {
        self.close(VariantStatus::Failed, None);
        self.source.fail(index, error)
    }
}

#[test]
fn search_signs_whole_numbers_without_changing_the_choices_or_ranges() {
    use serde_json::json;
    let signed = |choice: serde_json::Value, range: serde_json::Value| {
        let options: DslTuningOptions = serde_json::from_value(json!({
            "space": {"x": [choice], "y": range}, "force_params": {"x": choice}
        }))
        .unwrap();
        let written = serde_json::to_value(&options).unwrap();
        let request = search_request(
            &options,
            written,
            &SelectionMetric {
                name: "rmse".into(),
                objective: crate::selection::MetricObjective::Minimize,
            },
            NodeId::new("model").unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(options.space["x"].choices().unwrap(), &[choice]);
        request.optimizer_descriptor
    };
    let integers = signed(json!(8), json!({"tuple":[1,3]}));
    assert_eq!(
        integers,
        signed(json!(8.0), json!({"type":"int","low":1.0,"high":3.0}))
    );
    assert_ne!(integers, signed(json!(8.5), json!({"tuple":[1,3]})));
    assert_ne!(integers, signed(json!(8), json!({"tuple":[1.0,3.0]})));
}
