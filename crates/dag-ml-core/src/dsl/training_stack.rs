//! The stack of a training recipe: earlier models, a merge of their predictions and one final
//! model, which learns from predictions of rows that no earlier model was fitted on.
//! The final model of classifiers learns from class probabilities, never from class numbers.
//! With `merge: all` or `include_original` it reads features beside the predictions.
//! Also the average, which ends in `merge: mean` and fits nothing after the branches.

use super::training_finals::is_mean;
use super::training_request::{default_metric, read_metric, refuse, two_inner_folds, unsupported};
use super::*;

use crate::fold::FoldAssignment;
use crate::ids::SampleId;
use crate::plan::ExecutionPlan;
use crate::runtime::{
    nested_campaigns, NESTED_STACKING_EXECUTION_METADATA_KEY as EXECUTION,
    NESTED_STACKING_EXECUTION_V1, STACKING_ORIGINAL_FEATURES_METADATA_KEY as FEATURES,
    STACKING_REFIT_OOF_METADATA_KEY as REFIT_RULE, STACKING_REFIT_OUTER_OR_INNER_V1,
};
use crate::ValidationOperand;

/// The campaign metadata with the class of each training sample.
pub(super) const SAMPLE_CLASSES: &str = "sample_classes";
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
const OPEN_MERGE: &str = "write one model after this merge, or `merge: mean`";
const RESIDUAL_READS: &str = "a residual model cannot read the features and the predictions of the branches together; write `merge: features`";
const DIRECT: &str = "the final model reads the predictions directly; put this step in the branches, and write a model as `{\"model\": ...}`";

type Metadata = BTreeMap<String, serde_json::Value>;
/// The models that each model reads.
pub(super) type Reads = BTreeMap<NodeId, Vec<NodeId>>;

/// A model that a later merge can read.
struct StackModel<'a> {
    id: NodeId,
    name: String,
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
    /// The recipe declares the inner folds of every model.
    has_inner_cv: bool,
    /// The models before the current step, in written order.
    models: Vec<StackModel<'a>>,
    /// The first step that no stack can follow or be in.
    refused: Option<DagMlError>,
    /// The mean of the branches, which ends the recipe.
    mean: Option<NodeId>,
    /// The models of each stack, by its final model.
    sources: Reads,
    /// The models of a branch that its merge does not choose, with what the user must know
    /// about each one. They train nothing.
    left_out: BTreeMap<NodeId, String>,
    /// What the user must know about the choices of the merges.
    told: Vec<String>,
}

impl<'a> StackLowering<'a> {
    pub(super) fn new(data: &'a TrainingDataFacts, has_inner_cv: bool) -> Self {
        Self {
            data,
            has_inner_cv,
            models: Vec::new(),
            refused: None,
            mean: None,
            sources: BTreeMap::new(),
            left_out: BTreeMap::new(),
            told: Vec::new(),
        }
    }

    pub(super) fn lower(
        &mut self,
        steps: &'a mut [PipelineDslStep],
        path: &str,
        in_branch: bool,
    ) -> Result<()> {
        read_features_beside(steps, path)?;
        let last = steps.len().saturating_sub(1);
        let is_model = |step: &PipelineDslStep| {
            matches!(
                step,
                PipelineDslStep::Model(_) | PipelineDslStep::MergeModel(_)
            )
        };
        let last_model = steps.iter().rposition(is_model).unwrap_or_default();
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
            } else if shared.is_some() && index < last_model && !is_model(step) {
                return Err(refuse(&path, "merge", DIRECT));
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
                        self.lower(&mut branch.steps, &path, true)?;
                        let count = self.unread().count();
                        models_in_each &= count > 0;
                        if count > 1 && before_mean.get(index) == Some(&true) {
                            let key = "retain_model_predictions".to_string();
                            branch.metadata.insert(key, true.into());
                        }
                        if count == 0 {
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
                    let name = model_name(&step.id, &step.operator, &step.metadata);
                    self.models.push(StackModel {
                        id: step.id.clone(),
                        name,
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
                        self.mean = Some(step.id.clone());
                        return Ok(());
                    };
                    return Err(unsupported(&path, "merge", refused));
                }
                PipelineDslStep::Merge(step) if !step.metadata.contains_key(EXECUTION) => {
                    closes_branch = after_branch;
                    let detail = match (step.merge_mode.as_str(), index == last) {
                        ("predictions" | "predictions_plus_original", true) => OPEN_MERGE,
                        ("predictions" | "predictions_plus_original", false) => DIRECT,
                        _ => continue,
                    };
                    return Err(unsupported(&path, "merge", detail));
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
                        let chosen = !step.selectors.is_empty();
                        if let Some(branch) = modelless_before.filter(|_| !chosen) {
                            let detail = format!("the branch `{branch}` has no model; list the branches to read in `predictions`");
                            return Err(refuse(&path, "merge", detail));
                        }
                        // The models of the branch. After a stack: the models that follow it, or
                        // else the stack itself.
                        let count = self.models.len();
                        let of_branch = after_branch && before_branch < count;
                        let first = match (of_branch, ended.end < count) {
                            (true, _) => before_branch,
                            (false, true) => ended.end,
                            (false, false) => ended.start,
                        };
                        let rules = self.complete(step, &path, first, of_branch)?;
                        shared = after_branch.then(|| (step.clone(), rules));
                        ended.start = self.models.len();
                    }
                    let name = model_name(&step.id, &step.operator, &step.metadata);
                    self.models.push(StackModel {
                        id: step.id.clone(),
                        name,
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
        let models = models.chain(&self.mean);
        let trained = models.filter(|id| !self.left_out.contains_key(id));
        let read = |id: &NodeId| self.sources.get(id).cloned().unwrap_or_default();
        let trained = trained.map(|id| (id.clone(), read(id))).collect();
        Some((
            trained,
            (self.unread().map(|model| &model.id).chain(&self.mean))
                .cloned()
                .collect(),
        ))
    }

    /// What the user must know about an unusual but valid choice.
    pub(super) fn notices(&self) -> impl Iterator<Item = String> + '_ {
        self.left_out.values().chain(&self.told).cloned()
    }

    fn unread(&self) -> impl Iterator<Item = &StackModel<'a>> {
        self.models.iter().filter(|model| !model.read)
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
        if classifies && classes.is_empty() {
            return Err(refuse(path, "merge", CLASSES));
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
            complete_selector(selector, classifies, path)?;
            let models = self.selected(selector, &offered);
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
            return Err(refuse(path, "merge", "no model comes before this merge"));
        }
        // A model outside of the branch stays a final model, with its own scores.
        for index in offered.into_iter().filter(|_| of_branch) {
            if !chosen.contains(&index) {
                let model = &mut self.models[index];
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

/// Write what a selector leaves open: the metric of its choice or of its weights, and the
/// probabilities that a mean of classifiers reads.
fn complete_selector(
    selector: &mut PipelineDslMergeSelector,
    classifies: bool,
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
    let select = selector.select.as_ref();
    let ranks = select.is_some_and(|select| select != "all" && select.get("models").is_none());
    if ranks || selector.aggregate.as_deref() == Some("weighted_mean") || selector.metric.is_some()
    {
        let task = if classifies {
            TrainingTask::Classification
        } else {
            TrainingTask::Regression
        };
        let named = selector.metric.as_deref();
        let named = named.and_then(crate::metrics::describe_score_metric);
        let of_probabilities = named.filter(|metric| {
            classifies && metric.diagnostic_operand == Some(ValidationOperand::Probabilities)
        });
        let metric = selector.metric.as_ref();
        selector.metric = Some(match of_probabilities {
            Some(metric) => metric.canonical_name.into(),
            None => read_metric(path, "metric", metric, None, default_metric(task))?
                .name()
                .into(),
        });
    }
    Ok(())
}

/// `merge: all` before a model becomes a merge of the features, and a model that reads them
/// beside the predictions.
fn read_features_beside(steps: &mut [PipelineDslStep], path: &str) -> Result<()> {
    for index in 0..steps.len() {
        let (before, after) = steps.split_at_mut(index + 1);
        let PipelineDslStep::Merge(merge) = &mut before[index] else {
            continue;
        };
        if !matches!(merge.merge_mode.as_str(), "all" | "mixed")
            || merge.metadata.contains_key(EXECUTION)
        {
            continue;
        }
        let refused =
            |key: &str, detail: &str| Err(refuse(&format!("{path}.steps[{index}]"), key, detail));
        let model = match after.first_mut() {
            None => return refused("merge", OPEN_MERGE),
            Some(PipelineDslStep::Model(model)) if model.model_input.is_none() => model.clone(),
            Some(_) => {
                let residual = matches!(after.get(1), Some(PipelineDslStep::MergeModel(step))
                    if step.metadata.contains_key("residual_target_execution"));
                return refused("merge", if residual { RESIDUAL_READS } else { DIRECT });
            }
        };
        if merge
            .on_missing
            .take()
            .is_some_and(|policy| policy != "error")
        {
            return refused("on_missing", "a missing prediction is always an error");
        }
        merge.merge_mode = "features".into();
        after[0] = PipelineDslStep::MergeModel(PipelineDslMergeModelStep {
            selectors: std::mem::take(&mut merge.selectors),
            include_original_data: true,
            ..merge_model_of(model)
        });
    }
    Ok(())
}

/// Before any fit: a fold whose training rows cannot make two inner folds, with rows of
/// each class in the training part of both, at each level.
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
    let rule = |node: &NodeSpec| node.metadata.get(REFIT_RULE).cloned();
    let stack = Some(STACKING_REFIT_OUTER_OR_INNER_V1.into());
    let nodes = plan.graph_plan.graph.nodes.iter();
    for stack in nodes.filter(|node| rule(node) == stack) {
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
