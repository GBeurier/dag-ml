//! The stack of a training recipe: earlier models, a merge of their predictions and one final
//! model, which learns from predictions of rows that no earlier model was fitted on.
//! The final model of classifiers learns from class probabilities, never from class numbers.
//! With `merge: all` or `include_original` it reads features beside the predictions.
//! Also the average, which ends in `merge: mean` and fits nothing after the branches.

use super::training_finals::is_mean;
use super::training_request::{known_metric, refuse, two_inner_folds, unknown_metric, unsupported};
use super::*;

use crate::fold::FoldAssignment;
use crate::ids::SampleId;
use crate::metrics::RegressionMetricKind;
use crate::plan::ExecutionPlan;
use crate::runtime::{
    nested_campaigns, NESTED_STACKING_EXECUTION_METADATA_KEY as EXECUTION,
    NESTED_STACKING_EXECUTION_V1, STACKING_ORIGINAL_FEATURES_METADATA_KEY as FEATURES,
    STACKING_REFIT_OOF_METADATA_KEY as REFIT_RULE, STACKING_REFIT_OUTER_OR_INNER_V1,
    STACKING_REFIT_PARTITIONED_INNER_V1, TEST_AGGREGATION, TEST_METRIC,
};
use crate::training::GROUP_MODELS_METADATA_KEY;
use crate::ValidationOperand;

/// The campaign metadata with the class of each training sample.
pub(super) use crate::fold_rules::SAMPLE_CLASSES;
/// The port where a branch classifier returns one probability for each class.
const PROBABILITIES: &str = "proba";

const ROW_BRANCH: &str = "a stack after a branch by filter, tag or metadata does not run; write the branch models in one recipe each, or put a residual model after the branch";
const AUGMENTATION: &str = "a stack with an augmentation of the training rows does not run yet";
const EXCLUDE: &str =
    "a row that is left out trains no model of a stack; put this step before the branch";
const CLASSES: &str =
    "a stack of classifiers learns one target, with the class of each training row in the facts of the data";
const LABELS: &str = "a stack of classifiers reads class probabilities, because class numbers have no order; leave `proba: false` out";
const NO_CLASSES: &str =
    "a regression has no class probabilities; leave `proba` out, and write `mean` for `proba_mean`";
const WEIGHTED_CLASSES: &str = "the weighted mean counts the models equally, because class \
    probabilities have no validation score; write `mean` for the same result";
const RESIDUAL: &str = "a stack cannot read a residual model";
const MEAN_ENDS: &str = "the mean of the branches ends a recipe; for a model on the predictions, write `merge: predictions` before it";
const MEAN_READS: &str = "a mean reads one or more models in each branch of a plain `branch` just before it, no stack and no other data";
const NO_MODEL: &str = "no model comes before this merge";
const OPEN_MERGE: &str = "write one model after this merge, or `merge: mean`";

/// The choice `{"previous": {...}}`: every model that the merge can reach, with the stacks and
/// the models that they read already. After a branch, these are the models of the branch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviousModels {
    #[serde(default)]
    exclude_classes: Vec<String>,
    /// Whether the stacks are read too.
    #[serde(default = "default_true")]
    stacks: bool,
}

type Metadata = BTreeMap<String, serde_json::Value>;
/// The models that each model reads.
pub(super) type Reads = BTreeMap<NodeId, Vec<NodeId>>;

/// A model that a later merge can read.
struct StackModel<'a> {
    id: NodeId,
    name: String,
    class: String,
    /// The innermost branch of the model.
    branch: Option<String>,
    /// The further prediction ports of its step.
    ports: &'a mut Vec<String>,
    /// A later model reads it.
    read: bool,
}

/// Completes each final model with its inner folds, its refit rule and its models.
pub(super) struct StackLowering<'a> {
    data: &'a TrainingDataFacts,
    /// The metric of each choice or weight without its own. None when the run ranks by a metric
    /// of the host.
    metric: Option<RegressionMetricKind>,
    /// The recipe declares the inner folds of every model.
    has_inner_cv: bool,
    /// The models before the current step, in written order.
    models: Vec<StackModel<'a>>,
    /// The first step that no stack can follow or be in.
    refused: Option<DagMlError>,
    /// The mean of the branches, or the joins of the models of groups: each one ends a pipeline.
    joins: Vec<NodeId>,
    /// The merges whose predictions are the features of the next steps.
    tables: Vec<NodeId>,
    /// The one of them that the current step reads.
    table: Option<NodeId>,
    /// The models of each stack, by its final model.
    sources: Reads,
    /// The models of a branch that its merge does not choose, with what the user must know
    /// about each one. They train nothing.
    left_out: BTreeMap<NodeId, String>,
    /// What the user must know about the choices of the merges.
    told: Vec<String>,
}

impl<'a> StackLowering<'a> {
    pub(super) fn new(
        data: &'a TrainingDataFacts,
        metric: Option<RegressionMetricKind>,
        has_inner_cv: bool,
    ) -> Self {
        Self {
            data,
            metric,
            has_inner_cv,
            models: Vec::new(),
            refused: None,
            joins: Vec::new(),
            tables: Vec::new(),
            table: None,
            sources: BTreeMap::new(),
            left_out: BTreeMap::new(),
            told: Vec::new(),
        }
    }

    pub(super) fn lower(
        &mut self,
        steps: &'a mut Vec<PipelineDslStep>,
        path: &str,
        in_branch: bool,
    ) -> Result<()> {
        read_features_beside(steps, path)?;
        separate_tables(steps)?;
        let last = steps.len().saturating_sub(1);
        let last_model = steps.iter().rposition(holds_model).unwrap_or_default();
        // A residual model at the end uses partitioned folds, also for the table that it reads.
        let residual = steps.iter().any(is_residual);
        // Whether the step before is a branch with a model in each list, and no stack.
        let mut models_in_each = false;
        // The step before is a branch, or the merge of its features beside its predictions.
        let mut closes_branch = false;
        // The number of models before the last branch.
        let mut before_branch = 0;
        // A branch of the step before that ends without a model.
        let mut modelless = None;
        // The last stack of these steps, with the other models that read the same merge.
        let mut ended = 0..0;
        // The merge of a branch: every model that follows it reads the same table.
        let mut shared: Option<(PipelineDslMergeModelStep, Metadata)> = None;
        let before_mean = |pair: &[PipelineDslStep]| matches!(&pair[1], PipelineDslStep::Merge(merge) if is_mean(merge));
        let before_mean = steps.windows(2).map(before_mean).collect::<Vec<_>>();
        for (index, step) in steps.iter_mut().enumerate() {
            let path = format!("{path}.steps[{index}]");
            let averages = std::mem::take(&mut models_in_each);
            let after_branch = std::mem::take(&mut closes_branch);
            let modelless_before = std::mem::take(&mut modelless);
            let mut sibling = false;
            if let (Some((merge, rules)), PipelineDslStep::Model(model)) = (&shared, &*step) {
                sibling = true;
                let mut model = merge_model_of(model.clone());
                model.metadata.extend(rules.clone());
                model.inner_cv = self.inner_folds(model.inner_cv)?;
                self.sources.insert(model.id.clone(), merge.sources.clone());
                *step = PipelineDslStep::MergeModel(PipelineDslMergeModelStep {
                    merge_mode: merge.merge_mode.clone(),
                    include_original_data: merge.include_original_data,
                    sources: merge.sources.clone(),
                    source_ports: merge.source_ports.clone(),
                    selectors: merge.selectors.clone(),
                    ..model
                });
            }
            if self.table.is_some() {
                let refused = match step {
                    PipelineDslStep::Augmentation(_)
                    | PipelineDslStep::SampleAugmentation(_)
                    | PipelineDslStep::DataGeneration(_) => Some(("augmentation", AUGMENTATION)),
                    PipelineDslStep::Exclude(_) => Some(("exclude", EXCLUDE)),
                    _ => None,
                };
                if let Some((key, detail)) = refused {
                    return Err(unsupported(&path, key, detail));
                }
            }
            let unstackable = match step {
                PipelineDslStep::Branch(step) => {
                    closes_branch = true;
                    before_branch = self.models.len();
                    models_in_each = step.mode == PipelineDslBranchMode::Duplication;
                    if !models_in_each {
                        let refused = || unsupported(&path, "branch", ROW_BRANCH);
                        self.refused.get_or_insert_with(refused);
                    }
                    for branch in &mut step.branches {
                        // A branch that is a stack runs in the folds of a stack only.
                        let is_stack = |step| matches!(step, &PipelineDslStep::MergeModel(_));
                        models_in_each &= !branch.steps.iter().any(is_stack);
                        let before = std::mem::take(&mut self.models);
                        let (table, tables) = (self.table.clone(), self.tables.len());
                        let joins = self.joins.len();
                        self.lower(&mut branch.steps, &path, true)?;
                        self.table = table;
                        models_in_each &= self.tables.len() == tables;
                        let count = self.unread().count();
                        models_in_each &= count > 0;
                        if count > 1 && before_mean.get(index) == Some(&true) {
                            let key = "retain_model_predictions".to_string();
                            branch.metadata.insert(key, true.into());
                        }
                        if count == 0 && self.joins.len() == joins {
                            modelless.get_or_insert_with(|| branch.id.clone());
                        }
                        for model in &mut self.models {
                            model.branch.get_or_insert_with(|| branch.id.clone());
                        }
                        self.models.splice(0..0, before);
                    }
                    None
                }
                PipelineDslStep::Augmentation(_)
                | PipelineDslStep::SampleAugmentation(_)
                | PipelineDslStep::DataGeneration(_) => Some(("augmentation", AUGMENTATION)),
                PipelineDslStep::Exclude(_) => in_branch.then_some(("exclude", EXCLUDE)),
                PipelineDslStep::Sequential(step) => {
                    self.lower(&mut step.steps, &path, in_branch)?;
                    None
                }
                PipelineDslStep::Model(step) => {
                    if let Some(table) = &self.table {
                        self.sources.insert(step.id.clone(), vec![table.clone()]);
                    }
                    let name = model_name(&step.id, &step.operator, &step.metadata);
                    self.models.push(StackModel {
                        id: step.id.clone(),
                        name,
                        class: class_name(&step.operator).unwrap_or_default().to_string(),
                        branch: None,
                        ports: &mut step.prediction_output_ports,
                        read: false,
                    });
                    None
                }
                PipelineDslStep::Merge(step)
                    if ["fusion", "fusion_proba_mean"].contains(&step.merge_mode.as_str()) =>
                {
                    let classifies = self.data.task == TrainingTask::Classification;
                    let refused = if !classifies && step.merge_mode != "fusion" {
                        NO_CLASSES
                    } else if in_branch || index != last {
                        MEAN_ENDS
                    } else if !averages || step.include_original_data {
                        MEAN_READS
                    } else {
                        let partition = serde_json::json!("final_and_test");
                        let metadata = &mut step.metadata;
                        metadata.insert("refit_prediction_partition".into(), partition);
                        // The mean of class numbers can name a class that no branch chose:
                        // classifiers give the mean of their class probabilities.
                        let read = &mut self.models[before_branch..];
                        let mut sources = Vec::new();
                        for model in read.iter_mut().filter(|model| !model.read) {
                            model.read = true;
                            sources.push(model.id.clone());
                        }
                        if classifies {
                            step.merge_mode = FUSION_PROBA_MEAN_LABEL.into();
                            step.output_as = PipelineDslMergeOutput::Predictions;
                            for model in read.iter_mut().filter(|model| sources.contains(&model.id))
                            {
                                model.ports.push(PROBABILITIES.into());
                                let port = PROBABILITIES.to_string();
                                step.source_ports.insert(model.id.clone(), port);
                            }
                        }
                        self.sources.insert(step.id.clone(), sources);
                        self.joins.push(step.id.clone());
                        return Ok(());
                    };
                    return Err(unsupported(&path, "merge", refused));
                }
                PipelineDslStep::Merge(step)
                    if step.metadata.contains_key(GROUP_MODELS_METADATA_KEY) =>
                {
                    let own = self.models[before_branch..].iter_mut();
                    let own = own.filter_map(|model| {
                        let read = std::mem::replace(&mut model.read, true);
                        (!read).then(|| model.id.clone())
                    });
                    self.sources.insert(step.id.clone(), own.collect());
                    self.joins.push(step.id.clone());
                    None
                }
                PipelineDslStep::Merge(step) if !step.metadata.contains_key(EXECUTION) => {
                    let mode = step.merge_mode.as_str();
                    if !["predictions", "predictions_plus_original"].contains(&mode) {
                        closes_branch = after_branch;
                        continue;
                    }
                    if index >= last_model {
                        return Err(unsupported(&path, "merge", OPEN_MERGE));
                    }
                    let mut table = table_step(step);
                    self.refuse_modelless(modelless_before, &table, &path)?;
                    let (first, of_branch) = self.first_read(after_branch, before_branch, &ended);
                    self.complete(&mut table, &path, first, of_branch)?;
                    if residual {
                        let rule = STACKING_REFIT_PARTITIONED_INNER_V1.into();
                        table.metadata.insert(REFIT_RULE.into(), rule);
                    }
                    if let Some(outer) = &self.table {
                        let read = self.sources.entry(table.id.clone()).or_default();
                        read.push(outer.clone());
                    }
                    self.tables.push(table.id.clone());
                    self.table = Some(table.id.clone());
                    ended = self.models.len()..self.models.len();
                    write_table(step, table);
                    None
                }
                PipelineDslStep::MergeModel(step) => {
                    let residual = step.metadata.contains_key("residual_target_execution");
                    if residual {
                        // It declares its own folds. Its base is the model before it.
                        if let Some(base) = self.models.last_mut() {
                            base.read = true;
                            let read = vec![base.id.clone()];
                            self.sources.insert(step.id.clone(), read);
                        }
                    } else if !sibling {
                        self.refuse_modelless(modelless_before, step, &path)?;
                        let (first, of_branch) =
                            self.first_read(after_branch, before_branch, &ended);
                        let rules = self.complete(step, &path, first, of_branch)?;
                        if let Some(table) = &self.table {
                            let read = self.sources.entry(step.id.clone()).or_default();
                            read.push(table.clone());
                        }
                        shared = after_branch.then(|| (step.clone(), rules));
                        ended.start = self.models.len();
                    }
                    let name = model_name(&step.id, &step.operator, &step.metadata);
                    self.models.push(StackModel {
                        id: step.id.clone(),
                        name,
                        class: class_name(&step.operator).unwrap_or_default().to_string(),
                        branch: None,
                        ports: &mut step.prediction_output_ports,
                        read: false,
                    });
                    ended.end = self.models.len();
                    residual.then_some(("residual", RESIDUAL))
                }
                _ => None,
            };
            if let Some((key, detail)) = unstackable {
                self.refused.get_or_insert(unsupported(&path, key, detail));
            }
        }
        Ok(())
    }

    /// The models that train and the mean of the branches, each with the models that it reads,
    /// and those that no other model reads.
    pub(super) fn finals(&self) -> Option<(Reads, Vec<NodeId>)> {
        if self.models.is_empty() {
            return None;
        }
        let models = self.models.iter().map(|model| &model.id);
        let models = models.chain(&self.tables).chain(&self.joins);
        let left_out = self.all_left_out();
        let trained = models.filter(|id| !left_out.contains_key(id));
        let read = |id: &NodeId| self.sources.get(id).cloned().unwrap_or_default();
        let trained = trained.map(|id| (id.clone(), read(id))).collect();
        Some((
            trained,
            (self.unread().map(|model| &model.id).chain(&self.joins))
                .cloned()
                .collect(),
        ))
    }

    /// What the user must know about an unusual but valid choice.
    pub(super) fn notices(&self) -> impl Iterator<Item = String> + '_ {
        let left_out = self.all_left_out().into_values();
        left_out.chain(self.told.iter().cloned())
    }

    /// The models that no merge chooses, and those that only such a stack reads.
    fn all_left_out(&self) -> BTreeMap<&NodeId, String> {
        let own = self.left_out.iter();
        let mut left_out = own.map(|(id, told)| (id, told.clone())).collect();
        if self.left_out.is_empty() {
            return left_out;
        }
        for model in self.models.iter().rev() {
            let readers = self.sources.iter();
            let mut readers = readers.filter(|(_, read)| read.contains(&model.id));
            let Some((first, _)) = readers.next() else {
                continue;
            };
            let rest = readers.all(|(id, _)| left_out.contains_key(id));
            if rest && left_out.contains_key(first) {
                let told = format!("only `{first}` reads `{}`, and this stack is not trained, so this model is not trained", model.name);
                left_out.entry(&model.id).or_insert(told);
            }
        }
        left_out
    }

    fn unread(&self) -> impl Iterator<Item = &StackModel<'a>> {
        self.models.iter().filter(|model| !model.read)
    }

    fn refuse_modelless(
        &self,
        branch: Option<String>,
        step: &PipelineDslMergeModelStep,
        path: &str,
    ) -> Result<()> {
        let Some(branch) = branch.filter(|_| step.selectors.is_empty()) else {
            return Ok(());
        };
        let detail = format!(
            "the branch `{branch}` has no model; list the branches to read in `predictions`"
        );
        Err(refuse(path, "merge", detail))
    }

    /// The first model that a merge can read, and whether the models are those of the branch
    /// before it. After a stack: the models that follow it, or else the stack itself.
    fn first_read(
        &self,
        after_branch: bool,
        before_branch: usize,
        ended: &std::ops::Range<usize>,
    ) -> (usize, bool) {
        let count = self.models.len();
        let of_branch = after_branch && before_branch < count;
        let first = match (of_branch, ended.end < count) {
            (true, _) => before_branch,
            (false, true) => ended.end,
            (false, false) => ended.start,
        };
        (first, of_branch)
    }

    /// The inner folds of a stack: those that the recipe declares, or two.
    fn inner_folds(&self, declared: Option<NestedCvSpec>) -> Result<Option<NestedCvSpec>> {
        if self.has_inner_cv || declared.is_some() {
            return Ok(declared);
        }
        two_inner_folds(self.data).map(Some)
    }

    /// Complete a stack that can read the models from `first` on, which are those `of_branch`
    /// or those before the merge. Returns its rules, which the other models on the same merge
    /// follow too.
    fn complete(
        &mut self,
        step: &mut PipelineDslMergeModelStep,
        path: &str,
        first: usize,
        of_branch: bool,
    ) -> Result<Metadata> {
        let classifies = self.data.task == TrainingTask::Classification;
        let classes = self.data.sample_classes.values().collect::<BTreeSet<_>>();
        if let Some(refused) = self.refused.take() {
            return Err(refused);
        }
        let rows = &self.data.relations.records;
        if classifies && classes.is_empty() && !rows.is_empty() {
            return Err(refuse(path, "merge", CLASSES));
        }
        if self.models.is_empty() {
            return Err(refuse(path, "merge", NO_MODEL));
        }
        step.inner_cv = self.inner_folds(step.inner_cv.take())?;
        let offered = (first..self.models.len()).filter(|index| !self.models[*index].read);
        let offered = offered.collect::<Vec<_>>();
        let mut chosen = BTreeSet::new();
        for selector in &mut step.selectors {
            if classifies && selector.aggregate.as_deref() == Some("weighted_mean") {
                selector.aggregate = Some("mean".into());
                self.told.push(format!("{path}: {WEIGHTED_CLASSES}"));
            }
            complete_selector(selector, classifies, self.metric, path)?;
            let previous = selector.select.as_ref();
            if let Some(previous) = previous.and_then(|select| select.get("previous")) {
                let reach = if of_branch { first } else { 0 };
                selector.select = Some(self.previous_models(previous, reach, path)?);
            }
            let mut models = self.selected(selector, &offered);
            // A named branch can feed several models: another one may have read it before.
            if models.is_empty() && selector.branch.is_some() {
                let every = (0..self.models.len()).collect::<Vec<_>>();
                models = self.selected(selector, &every);
            }
            if models.is_empty() {
                let detail =
                    "a selector reads no model before the merge; name a branch that has one";
                return Err(refuse(path, "selectors", detail));
            }
            for index in models {
                if !chosen.insert(index) {
                    let detail = format!("two selectors read `{}`", self.models[index].name);
                    return Err(refuse(path, "selectors", detail));
                }
            }
        }
        if step.selectors.is_empty() {
            chosen.extend(&offered);
        }
        if chosen.is_empty() {
            return Err(refuse(path, "merge", NO_MODEL));
        }
        // A stack that this one could read, but does not, stays a final model with its own scores.
        for index in offered {
            let model = &mut self.models[index];
            if !chosen.contains(&index) && (of_branch || !self.sources.contains_key(&model.id)) {
                model.read = true;
                let effect = "so this model is not trained";
                let notice = format!("{path}: the merge does not read `{}`, {effect}", model.name);
                self.left_out.insert(model.id.clone(), notice);
            }
        }
        step.sources.clear();
        for index in chosen {
            let model = &mut self.models[index];
            model.read = true;
            self.left_out.remove(&model.id);
            step.sources.push(model.id.clone());
            if classifies {
                if model.ports.is_empty() {
                    model.ports.push(PROBABILITIES.into());
                }
                step.source_ports
                    .insert(model.id.clone(), PROBABILITIES.into());
            }
        }
        self.sources.insert(step.id.clone(), step.sources.clone());
        let mut rules = Metadata::from([
            (EXECUTION.into(), NESTED_STACKING_EXECUTION_V1.into()),
            (REFIT_RULE.into(), STACKING_REFIT_OUTER_OR_INNER_V1.into()),
            ("stacking_features".into(), "ordered_v1".into()),
        ]);
        // The probabilities of two classes sum to one: the second class is enough.
        if classifies && classes.len() == 2 {
            let projection = "binary_second_multiclass_first";
            rules.insert("stacking_column_projection".into(), projection.into());
        }
        // Without this rule, the final model reads the final models for new rows.
        if let Some(rule) = step.metadata.get(TEST_AGGREGATION) {
            rules.insert(TEST_AGGREGATION.into(), rule.clone());
            if rule != "mean" {
                let metric = self.metric.ok_or_else(|| no_metric_of_the_host(path))?;
                rules.insert(TEST_METRIC.into(), metric.name().into());
            }
        }
        // Each fold predicts the test rows too, with its own branch models.
        if self.data.envelope.predict_cohort.is_some() {
            rules.insert("stacking_fold_test_capture".into(), true.into());
        }
        if step.include_original_data {
            rules.insert(FEATURES.into(), true.into());
        }
        // The rows and targets of the dataset, as for a residual learner.
        step.include_original_data = true;
        for (key, value) in &rules {
            let _ = (step.metadata.entry(key.clone())).or_insert_with(|| value.clone());
        }
        Ok(rules)
    }

    /// The models from `reach` on that a choice `previous` keeps, as `{"models": [node ids]}`.
    fn previous_models(
        &self,
        previous: &serde_json::Value,
        reach: usize,
        path: &str,
    ) -> Result<serde_json::Value> {
        let previous = PreviousModels::deserialize(previous)
            .map_err(|error| refuse(path, "previous", error.to_string()))?;
        // A class of Methods has one name in the hosts and one in the recipes: `PLSRegression`
        // and `pls_regression`.
        let plain = |class: &str| class.replace('_', "").to_lowercase();
        let excluded = previous.exclude_classes.iter().map(|class| plain(class));
        let excluded = excluded.collect::<BTreeSet<_>>();
        let kept = self.models[reach..].iter().filter(|model| {
            (previous.stacks || !self.sources.contains_key(&model.id))
                && !excluded.contains(&plain(&model.class))
        });
        let kept = kept.map(|model| &model.id).collect::<Vec<_>>();
        Ok(serde_json::json!({ "models": kept }))
    }

    /// The models that a selector chooses from: the listed ones, or those of its branch
    /// among the `offered` ones.
    fn selected(&self, selector: &PipelineDslMergeSelector, offered: &[usize]) -> Vec<usize> {
        let select = selector.select.as_ref();
        let listed = select.and_then(|select| select.get("models")?.as_array());
        if let Some(listed) = listed {
            let position = |id: &serde_json::Value| {
                self.models.iter().position(|model| id == model.id.as_str())
            };
            return listed.iter().filter_map(position).collect();
        }
        let reads = |index: &&usize| {
            let model = &self.models[**index];
            (selector.branch.is_none() || selector.branch == model.branch)
                && selector.model.as_ref().is_none_or(|id| *id == model.id)
        };
        offered.iter().filter(reads).copied().collect()
    }
}

pub(super) fn holds_model(step: &PipelineDslStep) -> bool {
    match step {
        PipelineDslStep::Model(_) | PipelineDslStep::MergeModel(_) => true,
        PipelineDslStep::Sequential(step) => step.steps.iter().any(holds_model),
        PipelineDslStep::Branch(step) => {
            let mut steps = step.branches.iter().flat_map(|branch| &branch.steps);
            steps.any(holds_model)
        }
        _ => false,
    }
}

fn is_residual(step: &PipelineDslStep) -> bool {
    matches!(step, PipelineDslStep::MergeModel(step)
        if step.metadata.contains_key("residual_target_execution"))
}

/// Whether the predictions that a merge reads are the features of the next steps.
pub(super) fn is_table(step: &PipelineDslMergeStep) -> bool {
    step.metadata.contains_key("stacking_features")
}

/// The merge as a stack without a model of its own.
pub(super) fn table_step(merge: &PipelineDslMergeStep) -> PipelineDslMergeModelStep {
    let mut metadata = merge.metadata.clone();
    let inner_cv = metadata.remove("inner_cv");
    let inner_cv = inner_cv.and_then(|folds| serde_json::from_value(folds).ok());
    PipelineDslMergeModelStep {
        id: merge.id.clone(),
        operator: serde_json::Value::Null,
        sources: merge.sources.clone(),
        source_ports: merge.source_ports.clone(),
        prediction_output_ports: Vec::new(),
        params: BTreeMap::new(),
        metadata,
        selectors: merge.selectors.clone(),
        seed_label: merge.seed_label.clone(),
        include_original_data: merge.include_original_data,
        merge_mode: merge.merge_mode.clone(),
        train_params: BTreeMap::new(),
        tuning: None,
        variants: Vec::new(),
        param_generators: Vec::new(),
        shape: merge.shape.clone(),
        inner_cv,
    }
}

/// The inverse of [`table_step`].
fn write_table(merge: &mut PipelineDslMergeStep, table: PipelineDslMergeModelStep) {
    merge.metadata = table.metadata;
    merge.sources = table.sources;
    let inner_cv = serde_json::json!(table.inner_cv);
    merge.metadata.insert("inner_cv".into(), inner_cv);
    merge.source_ports = table.source_ports;
    merge.selectors = table.selectors;
    merge.include_original_data = table.include_original_data;
}

/// A step after a stack that is not one more model reads the predictions too, as the residual
/// part of a model does. The merge then gives them as features, and the model reads those.
/// Without a branch before the merge, the later steps go on with the features.
fn separate_tables(steps: &mut Vec<PipelineDslStep>) -> Result<()> {
    let mut index = 0;
    while index < steps.len() {
        let after = &steps[index + 1..];
        let next = after
            .iter()
            .position(|step| !matches!(step, PipelineDslStep::Model(_)));
        let reads = next.is_some_and(|next| match &after[next] {
            PipelineDslStep::MergeModel(_) => is_residual(&after[next]),
            PipelineDslStep::Merge(_) => false,
            _ => after[next..].iter().any(holds_model),
        });
        let mut before = steps[..index].iter().rev();
        let before = before.find(|step| !matches!(step, PipelineDslStep::MergeModel(_)));
        let joins = matches!(before, Some(PipelineDslStep::Branch(_)));
        if reads && joins && !is_residual(&steps[index]) {
            if let PipelineDslStep::MergeModel(stack) = &steps[index] {
                let stack = stack.clone();
                let merge = PipelineDslStep::Merge(PipelineDslMergeStep {
                    id: NodeId::new(format!("{}.predictions", stack.id))?,
                    merge_mode: stack.merge_mode,
                    output_as: PipelineDslMergeOutput::Features,
                    include_original_data: stack.include_original_data,
                    on_missing: None,
                    selectors: stack.selectors,
                    sources: Vec::new(),
                    source_ports: stack.source_ports,
                    metadata: stack
                        .inner_cv
                        .map(|folds| ("inner_cv".to_string(), serde_json::json!(folds)))
                        .into_iter()
                        .collect(),
                    seed_label: None,
                    representation: None,
                    variants: Vec::new(),
                    param_generators: Vec::new(),
                    shape: None,
                });
                steps[index] = PipelineDslStep::Model(PipelineDslOperatorStep {
                    id: stack.id,
                    operator: stack.operator,
                    model_input: None,
                    prediction_output_ports: stack.prediction_output_ports,
                    data_output_ports: Vec::new(),
                    terminal_procedures: Vec::new(),
                    params: stack.params,
                    metadata: stack.metadata,
                    seed_label: stack.seed_label,
                    representation: None,
                    train_params: stack.train_params,
                    tuning: stack.tuning,
                    variants: stack.variants,
                    param_generators: stack.param_generators,
                    shape: stack.shape,
                    inner_cv: None,
                });
                steps.insert(index, merge);
                index += 1;
            }
        }
        index += 1;
    }
    Ok(())
}

fn no_metric_of_the_host(path: &str) -> DagMlError {
    let detail = "a merge does not read a metric of the host: write one of this library in `metric` of the merge";
    refuse(path, "metric", detail)
}

/// Write what a selector leaves open: the metric of its choice or of its weights, and the
/// probabilities that a mean of classifiers reads.
fn complete_selector(
    selector: &mut PipelineDslMergeSelector,
    classifies: bool,
    default: Option<RegressionMetricKind>,
    path: &str,
) -> Result<()> {
    let refused = |key: &str, detail: &str| Err(refuse(path, key, detail));
    let output = selector.metadata.remove("prediction_output");
    let output = output.as_ref().and_then(|output| output.as_str());
    match (classifies, output, selector.aggregate.as_deref()) {
        (true, Some("label"), _) => return refused("proba", LABELS),
        (true, _, Some("mean")) => selector.aggregate = Some("proba_mean".into()),
        (false, Some("proba"), _) | (false, _, Some("proba_mean")) => {
            return refused("proba", NO_CLASSES);
        }
        _ => {}
    }
    if selector.reads_scores() || selector.metric.is_some() {
        let named = selector.metric.as_deref();
        let named = named.and_then(crate::metrics::describe_score_metric);
        let of_probabilities = named.filter(|metric| {
            classifies && metric.diagnostic_operand == Some(ValidationOperand::Probabilities)
        });
        let metric = match (&selector.metric, of_probabilities) {
            (_, Some(metric)) => metric.canonical_name,
            (None, _) => default.ok_or_else(|| no_metric_of_the_host(path))?.name(),
            (Some(name), _) => match known_metric(path, name)? {
                Some(RegressionMetricKind::RmseScaled) => {
                    let detail = "a merge has no standard deviation of the targets for `rmse_scaled`: write another metric, such as `r2`";
                    return refused("metric", detail);
                }
                Some(known) => known.name(),
                None => return Err(unknown_metric(path, name, "")),
            },
        };
        selector.metric = Some(metric.into());
    }
    Ok(())
}

/// `merge: all` becomes a merge of the features, then a model that reads them beside the
/// predictions. When another step follows, or a residual model, a table has both for every later
/// step.
fn read_features_beside(steps: &mut Vec<PipelineDslStep>, path: &str) -> Result<()> {
    let mut index = 0;
    while index < steps.len() {
        let (before, after) = steps.split_at_mut(index + 1);
        index += 1;
        let PipelineDslStep::Merge(merge) = &mut before[index - 1] else {
            continue;
        };
        if !matches!(merge.merge_mode.as_str(), "all" | "mixed")
            || merge.metadata.contains_key(EXECUTION)
        {
            continue;
        }
        let path = format!("{path}.steps[{}]", index - 1);
        if !after.iter().any(holds_model) {
            return Err(refuse(&path, "merge", OPEN_MERGE));
        }
        if merge
            .on_missing
            .take()
            .is_some_and(|policy| policy != "error")
        {
            let detail = "a missing prediction is always an error";
            return Err(refuse(&path, "on_missing", detail));
        }
        let rule = merge.metadata.remove_entry(TEST_AGGREGATION);
        let selectors = std::mem::take(&mut merge.selectors);
        match after.first_mut() {
            Some(PipelineDslStep::Model(model)) if model.model_input.is_none() => {
                merge.merge_mode = "features".into();
                let mut model = merge_model_of(model.clone());
                model.metadata.extend(rule);
                after[0] = PipelineDslStep::MergeModel(PipelineDslMergeModelStep {
                    selectors,
                    include_original_data: true,
                    ..model
                });
            }
            _ => {
                let mut table = merge.clone();
                merge.merge_mode = "features".into();
                table.id = NodeId::new(format!("{}.predictions", merge.id))?;
                table.merge_mode = "predictions".into();
                table.output_as = PipelineDslMergeOutput::Features;
                table.include_original_data = true;
                table.selectors = selectors;
                table.metadata = rule.into_iter().collect();
                steps.insert(index, PipelineDslStep::Merge(table));
                index += 1;
            }
        }
    }
    Ok(())
}

/// Before any fit: a fold whose training rows cannot make two inner folds, with rows of
/// each class in the training part of both, at each level. The models of a mean of classifiers
/// give one probability for each class, so each fold trains them with all the classes.
pub(crate) fn refuse_unstackable_folds(plan: &ExecutionPlan) -> Result<()> {
    let Some(folds) = &plan.fold_set else {
        return Ok(());
    };
    let groups = &folds.sample_groups;
    let unit = ["training row", "group"][usize::from(!groups.is_empty())];
    let classes = plan.campaign.metadata.get(SAMPLE_CLASSES).cloned();
    let classes = classes.map(serde_json::from_value).transpose()?;
    let classes: BTreeMap<SampleId, String> = classes.unwrap_or_default();
    // A regression has one class without a name.
    let names = classes.values().map(Some);
    let names = names.chain(classes.is_empty().then_some(None));
    let names = names.collect::<BTreeSet<_>>();
    let count = |rows: &[SampleId], name: Option<&String>| {
        let rows = rows.iter().filter(|id| classes.get(*id) == name);
        let units = rows.map(|id| groups.get(id).map_or(id.as_str(), |g| g.as_str()));
        units.collect::<BTreeSet<_>>().len()
    };
    let check = |stack: &NodeId, fold: &str, rows: &[SampleId], inner: &[FoldAssignment]| {
        let lost = |part: &FoldAssignment, name| count(&part.train_sample_ids, name) == 0;
        let few = |name| count(rows, name) < 2 || inner.iter().any(|part| lost(part, name));
        let Some(name) = names.iter().copied().find(|name| few(*name)) else {
            return Ok(());
        };
        let count = ["no", "only one", "in one of them every"][count(rows, name).min(2)];
        let class = name.map_or(String::new(), |name| format!(" of class `{name}`"));
        let detail =
            format!("a stack makes two inner folds, and fold `{fold}` has {count} {unit}{class}");
        Err(refuse(stack.as_str(), "merge", detail))
    };
    let nodes = plan.graph_plan.graph.nodes.iter();
    let averages = |node: &&NodeSpec| {
        let mode = node.metadata.get("merge_mode");
        mode.is_some_and(|mode| mode == FUSION_PROBA_MEAN_LABEL)
    };
    for mean in nodes.clone().filter(averages) {
        for fold in &folds.folds {
            let missing = |name: &&String| count(&fold.train_sample_ids, Some(*name)) == 0;
            if let Some(name) = names.iter().copied().flatten().find(missing) {
                let detail = format!(
                    "a mean of classifiers needs rows of each class in the training part of every fold, and fold `{}` has no {unit} of class `{name}`: use folds that keep the classes, or fewer folds",
                    fold.fold_id
                );
                return Err(refuse(mean.id.as_str(), "merge", detail));
            }
        }
    }
    for stack in nodes.filter(|node| node.metadata.contains_key("stacking_features")) {
        for fold in &folds.folds {
            let id = fold.fold_id.as_str();
            check(&stack.id, id, &fold.train_sample_ids, &[])?;
        }
        let campaigns = nested_campaigns(plan, &stack.id, true).map_err(|error| {
            let detail = format!("a stack makes two inner folds at each level: {error}");
            refuse(stack.id.as_str(), "merge", detail)
        })?;
        for campaign in &campaigns {
            for (fold, set) in campaign.inner_fold_sets() {
                let stack = &campaign.meta_node_id;
                check(stack, fold, &set.sample_ids, &set.folds)?;
            }
        }
    }
    Ok(())
}
