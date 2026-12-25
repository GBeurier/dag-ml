//! The stack of a training recipe: branches with models, `merge: predictions` and one
//! final model, which learns from predictions of rows that no branch model was fitted on.
//! Also the average, which ends in `merge: mean` and fits nothing after the branches.

use super::training_request::{refuse, two_inner_folds};
use super::*;

use crate::runtime::{
    NESTED_STACKING_EXECUTION_METADATA_KEY as EXECUTION, NESTED_STACKING_EXECUTION_V1,
    STACKING_REFIT_OOF_METADATA_KEY as REFIT_RULE, STACKING_REFIT_OUTER_OR_INNER_V1,
};
use crate::training::TrainingRequest;

const ROW_BRANCH: &str = "a stack after a branch by filter, tag or metadata does not run; write the branch models in one recipe each, or put a residual model after the branch";
const AUGMENTATION: &str = "a stack with an augmentation of the training rows does not run yet";
const EXCLUDE: &str =
    "a row that is left out trains no model of a stack; put this step before the branch";
const ALL: &str = "`merge: all` does not run yet; write `merge: predictions` for a model on the predictions, or `merge: features` for a model on the features";
const SELECTORS: &str = "a choice among the models of a branch does not run yet; the final model reads every model of the branches";
const CLASSES: &str = "a stack of classifiers does not run yet; its final model needs the class probabilities of the branch models";
const MEAN_OF_CLASSES: &str = "the mean of class numbers can name a class that no branch chose; write `merge: predictions` and a classifier after it";
const MEAN_ENDS: &str = "the mean of the branches ends a recipe; for a model on the predictions, write `merge: predictions` before it";
const MEAN_READS: &str = "a mean reads one model in each branch of a plain `branch`, without another model before it, and no other data; put `exclude` before the branch";

/// Completes each final model with its inner folds, its refit rule and its models.
pub(super) struct StackLowering<'a> {
    pub data: &'a TrainingDataFacts,
    /// The recipe declares the inner folds of every model.
    pub has_inner_cv: bool,
    /// The models before the current step, in written order.
    pub models: Vec<NodeId>,
    /// The first step that no stack can follow.
    pub refused: Option<DagMlError>,
}

impl StackLowering<'_> {
    pub(super) fn lower(
        &mut self,
        steps: &mut [PipelineDslStep],
        path: &str,
        in_branch: bool,
    ) -> Result<()> {
        let last = steps.len().saturating_sub(1);
        // Whether the step before is a branch with the only models, one in each list.
        let mut one_model_each = false;
        for (index, step) in steps.iter_mut().enumerate() {
            let path = format!("{path}.steps[{index}]");
            let averages = std::mem::take(&mut one_model_each);
            let unstackable = match step {
                PipelineDslStep::Branch(step) => {
                    one_model_each = step.mode == PipelineDslBranchMode::Duplication;
                    for (count, branch) in step.branches.iter_mut().enumerate() {
                        let mut steps = branch.steps.iter();
                        one_model_each &= self.models.len() == count
                            && !steps.any(|step| matches!(step, PipelineDslStep::Exclude(_)));
                        self.lower(&mut branch.steps, &path, true)?;
                    }
                    one_model_each &= self.models.len() == step.branches.len();
                    (step.mode != PipelineDslBranchMode::Duplication)
                        .then_some(("branch", ROW_BRANCH))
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
                    self.models.push(step.id.clone());
                    None
                }
                PipelineDslStep::Merge(step) if step.merge_mode == "fusion" => {
                    let refused = if self.data.task == TrainingTask::Classification {
                        MEAN_OF_CLASSES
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
                    return Err(refuse(&path, "merge", refused));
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
                    return Err(refuse(&path, "merge", detail));
                }
                // A residual model declares its own folds.
                PipelineDslStep::MergeModel(step)
                    if !step.metadata.contains_key("residual_target_execution") =>
                {
                    self.complete(step, &path, in_branch)?;
                    None
                }
                _ => None,
            };
            if let Some((key, detail)) = unstackable {
                self.refused.get_or_insert(refuse(&path, key, detail));
            }
        }
        Ok(())
    }

    fn complete(
        &mut self,
        step: &mut PipelineDslMergeModelStep,
        path: &str,
        in_branch: bool,
    ) -> Result<()> {
        let mode = step.merge_mode.as_str();
        let (key, detail) = if in_branch {
            ("merge", "a stack in a branch does not run yet")
        } else if let Some(refused) = self.refused.take() {
            return Err(refused);
        } else if self.data.task == TrainingTask::Classification {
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
                step.sources = std::mem::take(&mut self.models);
            }
            // The rows and targets of the dataset, as for a residual learner.
            step.include_original_data = true;
            for (key, value) in [
                (EXECUTION, NESTED_STACKING_EXECUTION_V1),
                (REFIT_RULE, STACKING_REFIT_OUTER_OR_INNER_V1),
                ("stacking_features", "ordered_v1"),
            ] {
                let _ = (step.metadata.entry(key.into())).or_insert_with(|| value.into());
            }
            return Ok(());
        };
        Err(refuse(path, key, detail))
    }
}

/// Before any fit: a fold whose training rows cannot make two inner folds.
pub(crate) fn refuse_unstackable_folds(request: &TrainingRequest) -> Result<()> {
    let split = request.campaign.split_invocation.as_ref();
    let folds = split.and_then(|split| split.fold_set.as_ref());
    let rule = Some(STACKING_REFIT_OUTER_OR_INNER_V1.into());
    let mut nodes = request.graph.nodes.iter();
    let stack = nodes.find(|node| node.metadata.get(REFIT_RULE) == rule.as_ref());
    let (Some(folds), Some(stack)) = (folds, stack) else {
        return Ok(());
    };
    for fold in &folds.folds {
        let units = fold.train_sample_ids.iter();
        let units = units.map(|id| match folds.sample_groups.get(id) {
            Some(group) => ("group", group.as_str()),
            None => ("training row", id.as_str()),
        });
        let units = units.collect::<BTreeSet<_>>();
        if let (1, Some((unit, _))) = (units.len(), units.first()) {
            let fold = &fold.fold_id;
            let detail =
                format!("a stack makes two inner folds, and fold `{fold}` has only one {unit}");
            return Err(refuse(stack.id.as_str(), "merge", detail));
        }
    }
    Ok(())
}
