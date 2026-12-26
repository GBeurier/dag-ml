//! The search of a training recipe over its structures and the parameters of
//! their models. The host supplies the optimiser; the trials run through the
//! host HPO, on the folds of the request.

use super::*;
use crate::dsl::{DslTuningOptions, PipelineDslSpec, MODEL_PATH_PREFIX};
use crate::realization_evidence::FailureStage;
use crate::{ControllerRegistry, TrainingOutcome, TrainingRequest};

/// The parameter of a proposal that names its structure by its `recipe_id`.
pub const STRUCTURE_PARAMETER: &str = "structure";

/// A search that is ready to run.
pub struct StructureSearch<'a> {
    request: &'a TrainingRequest,
    /// The request on the campaign that the catalogue of structures compiles.
    template: TrainingRequest,
    plan: ExecutionPlan,
    search: HostHpoSearchRequest,
    structures: Vec<HostHpoStructuralRecipe>,
}

/// The winner of a search and what the search did.
pub struct StructureSearchOutcome {
    /// The winner, for the ordinary training.
    pub request: TrainingRequest,
    trials: Vec<VariantRecord>,
    warning: Option<String>,
    summary: serde_json::Value,
}

impl<'a> StructureSearch<'a> {
    /// `request` is compiled from the recipe that holds `tuning`, and has its folds.
    pub fn new(request: &'a TrainingRequest, tuning: &DslTuningOptions) -> Result<Self> {
        let mut registry = ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone())?;
        }
        let source = request.graph.metadata.get("training_operator_source_dsl");
        let mut source: PipelineDslSpec =
            serde_json::from_value(source.cloned().unwrap_or_default())?;
        // The catalogue compiles this source again: it needs the whole campaign.
        let campaign = request.campaign.clone();
        source.campaign_id = Some(campaign.id);
        source.root_seed = campaign.root_seed;
        source.leakage_policy = Some(campaign.leakage_policy);
        source.aggregation_policy = Some(campaign.aggregation_policy);
        source.split_invocation = campaign.split_invocation;
        source.inner_cv = campaign.inner_cv;
        source.campaign_metadata = campaign.metadata;
        source.data_bindings = campaign.data_bindings.into_values().flatten().collect();
        let paths = tuning.space.keys();
        let paths = paths.map(|path| (path.clone(), path[MODEL_PATH_PREFIX.len()..].to_string()));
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
        template.campaign = compiled.campaign_template;
        let plan = crate::build_execution_plan(
            format!("{}:search", request.plan_id),
            template.graph.clone(),
            template.campaign.clone(),
            &registry,
        )?;
        let metric = crate::training_runtime::parse_selection_metric(request)?;
        let target = catalogue.entries[0].target_node.clone();
        Ok(Self {
            request,
            template,
            plan,
            structures: catalogue.entries.clone(),
            search: HostHpoSearchRequest {
                structural_catalogue: Some(catalogue),
                ..search_request(tuning, metric, target)?
            },
        })
    }

    /// Each structure, with the parameters that a proposal gives for it.
    pub fn structures(&self) -> &[HostHpoStructuralRecipe] {
        &self.structures
    }

    /// The plan of all the structures, for the controllers of the host.
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// Try the proposals. A failed or pruned trial is never ranked, and a tie goes
    /// to the first trial. Without a scored trial, the first error is the result.
    pub fn run(
        self,
        source: &mut dyn HostHpoProposalSource,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<StructureSearchOutcome> {
        let TrialRun {
            result,
            records,
            warning,
        } = run_trials(&self.plan, controllers, provider, &self.search, source)?;
        let mut winner = resolve_host_hpo_structural_winner(&self.search, &result, &self.template)?;
        // The compiled source has no shape plan of the request.
        let mut shapes = self.request.campaign.shape_plans.clone();
        shapes.retain(|id, _| winner.graph.nodes.iter().any(|node| &node.id == id));
        winner.campaign.shape_plans = shapes;
        winner.request_fingerprint = winner.compute_fingerprint()?;
        winner.validate()?;

        let mut best_params = result.selected_params;
        best_params.remove(STRUCTURE_PARAMETER);
        let count = |status| {
            records
                .iter()
                .filter(|trial| trial.status == status)
                .count()
        };
        let mut summary = serde_json::json!({
            "metric": self.search.metric.name(),
            "direction": self.search.direction,
            "n_scored": count(VariantStatus::Scored),
            "n_pruned": count(VariantStatus::Pruned),
            "n_failed": count(VariantStatus::Failed),
            "best_trial": result.selected_trial_index,
            "best_params": best_params,
            "best_value": records[result.selected_trial_index as usize].score,
            "fold_score_reduction": self.search.fold_score_reduction,
            "note": "The search chose this model with its validation score, so that score is optimistic. Use test rows for an independent one.",
        });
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
        outcome = crate::training_runtime::stabilize_training_outcome_for_tcv1(outcome)?;
        outcome.fold_predictions = fold_predictions;
        Ok(outcome)
    }
}

/// The search of `tuning` options over the model `target`.
pub(super) fn search_request(
    tuning: &DslTuningOptions,
    metric: RegressionMetricKind,
    target: NodeId,
) -> Result<HostHpoSearchRequest> {
    let (sampler, pruner) = tuning.optimizer()?;
    let optimizer = serde_json::json!({
        "engine": tuning.engine, "sampler": sampler, "pruner": pruner,
        "seed": tuning.seed.unwrap_or(0),
    });
    Ok(HostHpoSearchRequest {
        target_node: target,
        trial_budget: tuning.n_trials.get(),
        metric,
        direction: metric.objective(),
        optimizer_descriptor: serde_json::from_value(optimizer)?,
        phase_trial_budgets: Vec::new(),
        progressive_pruning: pruner != crate::hpo::HpoPruner::None,
        fold_score_reduction: Some(HostHpoFoldReduction::Mean),
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
    })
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
) -> Result<TrialRun> {
    let mut trials = Trials {
        source,
        clock: CallClock::start(),
        records: Vec::new(),
        failures: Vec::new(),
    };
    let result = SequentialScheduler.execute_host_hpo_search(
        plan,
        controllers,
        provider,
        search,
        &mut trials,
    )?;
    let records = trials.records;
    let scored = records
        .iter()
        .filter(|trial| trial.status == VariantStatus::Scored);
    Ok(TrialRun {
        warning: failure_warning("trial", &trials.failures, records.len(), scored.count()),
        result,
        records,
    })
}

/// Records each trial between the optimiser and the scheduler.
struct Trials<'a> {
    source: &'a mut dyn HostHpoProposalSource,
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
}

impl HostHpoProposalSource for Trials<'_> {
    fn ask(&mut self, index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        self.source.ask(index)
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
            score: None,
            elapsed_ns: None,
        });
        self.clock = CallClock::start();
        Ok(())
    }

    fn stage_failure(&mut self, index: u32, stage: FailureStage, error: DagMlError) -> DagMlError {
        if stage != FailureStage::Evaluation {
            return error;
        }
        let choices = describe(&self.records.last().expect("a planned trial").choices);
        if let DagMlError::OperatorFailure { summary, .. } = &error {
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
