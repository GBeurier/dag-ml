//! The final models of a recipe: the models that no later step reads. Each one becomes a
//! pipeline of its own, with the steps that lead to it, so each has its own scores and rank.

use super::training_request::refuse;
use super::training_stack::{is_table, Reads};
use super::*;
use crate::training::GROUP_MODELS_METADATA_KEY;

/// The pipeline of each final model, in written order. `trained` holds every model with the
/// models that it reads, and `finals` the ones that no other model reads. A step after them
/// changes nothing: the user is told, and one that would change what a model learns is refused.
/// A branch that leads to no model is refused: a misspelled option of `branch` reads as one.
pub(super) fn split_finals(
    mut spec: PipelineDslSpec,
    trained: &Reads,
    finals: &[NodeId],
    path: &str,
    notices: &mut Vec<String>,
) -> Result<Vec<PipelineDslSpec>> {
    let mut dropped = Vec::new();
    let every = trained.keys().cloned().collect();
    keep_models(&mut spec.steps, &every, false, path, &mut dropped);
    for (path, step) in dropped {
        let (key, detail) = match step {
            None => (
                "branch",
                "this branch leads to no model and no merge reads it; if its name is meant as an option of `branch`, check its spelling, otherwise end the branch with a model or merge the branches",
            ),
            Some(PipelineDslStep::YTransform(_)) => (
                "y_processing",
                "no model follows this step; write a step on the target before the model that learns it",
            ),
            Some(PipelineDslStep::Exclude(_)) => (
                "exclude",
                "no model follows this step; write it before the model that must not learn from the rows",
            ),
            Some(_) => {
                let effect = "no model follows this step, so it changes no prediction and does not run";
                notices.push(format!("{path}: {effect}"));
                continue;
            }
        };
        return Err(refuse(&path, key, detail));
    }
    if finals.len() < 2 {
        return Ok(vec![spec]);
    }
    let one = |target: &NodeId| {
        let mut kept = BTreeSet::new();
        let mut open = vec![target];
        while let Some(model) = open.pop() {
            if kept.insert(model.clone()) {
                open.extend(trained.get(model).into_iter().flatten());
            }
        }
        let mut spec = spec.clone();
        keep_models(&mut spec.steps, &kept, false, path, &mut Vec::new());
        spec
    };
    Ok(finals.iter().map(one).collect())
}

/// Remove the models outside of `kept`, the branches that hold none of them, and the steps
/// after the last one, unless a merge reads the features of these steps. `dropped` receives
/// the path of each removed step with the step, and the path alone of each removed branch that
/// has no model at all.
pub(super) fn keep_models(
    steps: &mut Vec<PipelineDslStep>,
    kept: &BTreeSet<NodeId>,
    features_are_read: bool,
    path: &str,
    dropped: &mut Vec<(String, Option<PipelineDslStep>)>,
) {
    if !features_are_read {
        let last = steps.iter().rposition(|step| holds_model(step, kept));
        let end = last.map_or(0, |last| last + 1);
        let after = steps.drain(end..).zip(end..);
        dropped.extend(after.map(|(step, index)| (format!("{path}.steps[{index}]"), Some(step))));
    }
    // The branches whose features the next step reads.
    let joined = |steps: &[PipelineDslStep], index: usize| match steps.get(index + 1) {
        Some(PipelineDslStep::Merge(merge)) if !joins_models(merge) && !is_table(merge) => {
            let named = merge.metadata.get("feature_branches");
            Some(named.and_then(|named| named.as_array()).cloned())
        }
        _ => None,
    };
    let joined = (0..steps.len())
        .map(|index| joined(steps, index))
        .collect::<Vec<_>>();
    let mut index = 0;
    steps.retain_mut(|step| {
        let (at, joined) = (index, &joined[index]);
        index += 1;
        let path = format!("{path}.steps[{at}]");
        match step {
            PipelineDslStep::Model(step) => kept.contains(&step.id),
            PipelineDslStep::MergeModel(step) => kept.contains(&step.id),
            PipelineDslStep::Merge(step) if joins_models(step) || is_table(step) => {
                kept.contains(&step.id)
            }
            PipelineDslStep::Sequential(step) => {
                keep_models(&mut step.steps, kept, true, &path, dropped);
                !step.steps.is_empty()
            }
            PipelineDslStep::Branch(step) => {
                step.branches.retain_mut(|branch| {
                    let path = format!("{path}.{}", branch.id);
                    if joined.is_none() && !branch.steps.iter().any(|step| holds_model(step, kept))
                    {
                        // Another merge can choose between the models of the branches.
                        if !branch.steps.iter().any(training_stack::holds_model) {
                            dropped.push((path, None));
                        }
                        return false;
                    }
                    let named = |names: &Vec<_>| names.contains(&branch.id.clone().into());
                    let joined = joined.as_ref();
                    let read = joined.is_some_and(|names| names.as_ref().is_none_or(named));
                    keep_models(&mut branch.steps, kept, read, &path, dropped);
                    read || !branch.steps.is_empty()
                });
                !step.branches.is_empty()
            }
            _ => true,
        }
    });
}

/// A mean of models ends a recipe, as a model does.
pub(super) fn is_mean(step: &PipelineDslMergeStep) -> bool {
    let modes = ["fusion", "fusion_proba_mean", FUSION_PROBA_MEAN_LABEL];
    modes.contains(&step.merge_mode.as_str())
}

/// Whether a merge joins the predictions of models and ends a pipeline: a mean, or the models of
/// the groups of a branch.
fn joins_models(step: &PipelineDslMergeStep) -> bool {
    is_mean(step) || step.metadata.contains_key(GROUP_MODELS_METADATA_KEY)
}

fn holds_model(step: &PipelineDslStep, kept: &BTreeSet<NodeId>) -> bool {
    let any = |steps: &[PipelineDslStep]| steps.iter().any(|step| holds_model(step, kept));
    match step {
        PipelineDslStep::Model(step) => kept.contains(&step.id),
        PipelineDslStep::MergeModel(step) => kept.contains(&step.id),
        PipelineDslStep::Merge(step) => {
            (joins_models(step) || is_table(step)) && kept.contains(&step.id)
        }
        PipelineDslStep::Sequential(step) => any(&step.steps),
        PipelineDslStep::Branch(step) => step.branches.iter().any(|branch| any(&branch.steps)),
        _ => false,
    }
}
