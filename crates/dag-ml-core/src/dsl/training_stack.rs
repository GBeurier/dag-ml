//! The stack of a training recipe: branches with models, `merge: predictions` and one
//! final model, which learns from predictions of rows that no branch model was fitted on.
//! The final model of classifiers learns from class probabilities, never from class numbers.
//! Also the average, which ends in `merge: mean` and fits nothing after the branches.

use super::training_request::{refuse, two_inner_folds, unsupported};
use super::*;

use crate::fold::FoldAssignment;
use crate::ids::SampleId;
use crate::plan::ExecutionPlan;
use crate::runtime::{
    nested_campaigns, NESTED_STACKING_EXECUTION_METADATA_KEY as EXECUTION,
    NESTED_STACKING_EXECUTION_V1, STACKING_REFIT_OOF_METADATA_KEY as REFIT_RULE,
    STACKING_REFIT_OUTER_OR_INNER_V1,
};

/// The campaign metadata with the class of each training sample.
pub(super) const SAMPLE_CLASSES: &str = "sample_classes";
/// The port where a branch classifier returns one probability for each class.
const PROBABILITIES: &str = "proba";

const ROW_BRANCH: &str = "a stack after a branch by filter, tag or metadata does not run; write the branch models in one recipe each, or put a residual model after the branch";
const AUGMENTATION: &str = "a stack with an augmentation of the training rows does not run yet";
const EXCLUDE: &str =
    "a row that is left out trains no model of a stack; put this step before the branch";
const ALL: &str = "`merge: all` does not run yet; write `merge: predictions` for a model on the predictions, or `merge: features` for a model on the features";
const SELECTORS: &str = "a choice among the models of a branch does not run yet; the final model reads every model of the branches";
const CLASSES: &str =
    "a stack of classifiers needs the class of each training row in the facts of the data";
const MEAN_OF_CLASSES: &str = "the mean of class numbers can name a class that no branch chose; write `merge: predictions` and a classifier after it";
const MEAN_ENDS: &str = "the mean of the branches ends a recipe; for a model on the predictions, write `merge: predictions` before it";
const MEAN_READS: &str = "a mean reads one model in each branch of a plain `branch`, without another model before it, and no other data; put `exclude` before the branch";

/// Completes each final model with its inner folds, its refit rule and its models.
pub(super) struct StackLowering<'a> {
    pub data: &'a TrainingDataFacts,
    /// The recipe declares the inner folds of every model.
    pub has_inner_cv: bool,
    /// The models before the current step, in written order, with their further ports.
    pub models: Vec<(NodeId, &'a mut Vec<String>)>,
    /// The first step that no stack can follow or be in.
    pub refused: Option<DagMlError>,
}

impl<'a> StackLowering<'a> {
    pub(super) fn lower(
        &mut self,
        steps: &'a mut [PipelineDslStep],
        path: &str,
        in_branch: bool,
    ) -> Result<()> {
        let last = steps.len().saturating_sub(1);
        // Whether the step before is a branch with the only models, one in each list.
        let mut one_model_each = false;
        // The models up to the last stack that ended in these steps.
        let mut ended = 0;
        for (index, step) in steps.iter_mut().enumerate() {
            let path = format!("{path}.steps[{index}]");
            let averages = std::mem::take(&mut one_model_each);
            let unstackable = match step {
                PipelineDslStep::Branch(step) => {
                    one_model_each = step.mode == PipelineDslBranchMode::Duplication;
                    if !one_model_each {
                        let refused = || unsupported(&path, "branch", ROW_BRANCH);
                        self.refused.get_or_insert_with(refused);
                    }
                    one_model_each &= self.models.is_empty();
                    for branch in &mut step.branches {
                        // A branch that is a stack runs in the folds of a stack only.
                        one_model_each &= !(branch.steps.iter()).any(|step| {
                            use PipelineDslStep::{Exclude, MergeModel};
                            matches!(step, Exclude(_) | MergeModel(_))
                        });
                        let before = std::mem::take(&mut self.models);
                        self.lower(&mut branch.steps, &path, true)?;
                        one_model_each &= self.models.len() == 1;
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
                    let ports = &mut step.prediction_output_ports;
                    self.models.push((step.id.clone(), ports));
                    None
                }
                PipelineDslStep::Merge(step) if step.merge_mode == "fusion" => {
                    let refused = if self.data.task == TrainingTask::Classification {
                        return Err(refuse(&path, "merge", MEAN_OF_CLASSES));
                    } else if in_branch || index != last {
                        MEAN_ENDS
                    } else if !averages || step.include_original_data {
                        MEAN_READS
                    } else {
                        let partition = serde_json::json!("final_and_test");
                        let metadata = &mut step.metadata;
                        metadata.insert("refit_prediction_partition".into(), partition);
                        return Ok(());
                    };
                    return Err(unsupported(&path, "merge", refused));
                }
                PipelineDslStep::Merge(step) if !step.metadata.contains_key(EXECUTION) => {
                    let detail = match (step.merge_mode.as_str(), index == last) {
                        ("predictions" | "predictions_plus_original" | "all" | "mixed", true) => {
                            "write one model after this merge, or `merge: mean`"
                        }
                        ("predictions" | "predictions_plus_original", false) => {
                            "the final model reads the predictions directly; put this step in the branches"
                        }
                        ("all" | "mixed", false) => ALL,
                        _ => continue,
                    };
                    return Err(unsupported(&path, "merge", detail));
                }
                // A residual model declares its own folds.
                PipelineDslStep::MergeModel(step)
                    if !step.metadata.contains_key("residual_target_execution") =>
                {
                    // After a stack: the models that follow it, or else the stack itself.
                    let first = ended.min(self.models.len().saturating_sub(1));
                    let sources = self.models.split_off(first);
                    self.complete(step, &path, sources)?;
                    let ports = &mut step.prediction_output_ports;
                    self.models.push((step.id.clone(), ports));
                    ended = self.models.len();
                    None
                }
                _ => None,
            };
            if let Some((key, detail)) = unstackable {
                self.refused.get_or_insert(unsupported(&path, key, detail));
            }
        }
        Ok(())
    }

    fn complete(
        &mut self,
        step: &mut PipelineDslMergeModelStep,
        path: &str,
        models: Vec<(NodeId, &mut Vec<String>)>,
    ) -> Result<()> {
        let mode = step.merge_mode.as_str();
        let classifies = self.data.task == TrainingTask::Classification;
        let classes = self.data.sample_classes.values().collect::<BTreeSet<_>>();
        let (key, detail) = if let Some(refused) = self.refused.take() {
            return Err(refused);
        } else if classifies && classes.is_empty() {
            ("merge", CLASSES)
        } else if matches!(mode, "all" | "mixed") {
            ("merge", ALL)
        } else if step.include_original_data || mode == "predictions_plus_original" {
            let detail = "write `merge: all`; it adds the features of the branches";
            ("include_original", detail)
        } else if !step.selectors.is_empty() {
            ("selectors", SELECTORS)
        } else {
            if !self.has_inner_cv && step.inner_cv.is_none() {
                step.inner_cv = Some(two_inner_folds(self.data)?);
            }
            if step.sources.is_empty() {
                step.sources = models.iter().map(|(id, _)| id.clone()).collect();
            }
            for (id, ports) in models {
                if classifies && step.sources.contains(&id) {
                    ports.push(PROBABILITIES.into());
                    step.source_ports.insert(id, PROBABILITIES.into());
                }
            }
            // The probabilities of two classes sum to one: the second class is enough.
            let projection = "binary_second_multiclass_first";
            let second = ("stacking_column_projection", projection);
            let second = (classifies && classes.len() == 2).then_some(second);
            // The rows and targets of the dataset, as for a residual learner.
            step.include_original_data = true;
            let rules = [
                (EXECUTION, NESTED_STACKING_EXECUTION_V1),
                (REFIT_RULE, STACKING_REFIT_OUTER_OR_INNER_V1),
                ("stacking_features", "ordered_v1"),
            ];
            for (key, value) in rules.into_iter().chain(second) {
                let _ = (step.metadata.entry(key.into())).or_insert_with(|| value.into());
            }
            // Each fold predicts the test rows too, with its own branch models.
            if self.data.envelope.predict_cohort.is_some() {
                let capture = "stacking_fold_test_capture";
                step.metadata.insert(capture.into(), true.into());
            }
            return Ok(());
        };
        Err(unsupported(path, key, detail))
    }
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
