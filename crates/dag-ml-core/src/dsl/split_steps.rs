//! The steps that a splitter reads through. A splitter that measures distances, such as
//! Kennard-Stone after SNV, chooses the folds on the transformed spectra. Its steps learn
//! from the features of all the training rows for the distances alone: each model learns its
//! own steps again on its training rows.

use super::source_chains::own_source;
use super::training_request::{bind_operator, for_each_operator, AdmitOperator};
use super::*;

/// Parameter of a split that follows other steps. Its value is the list of the transforms
/// before it, in order, each as an [`OtherOperator`].
pub const SPLIT_STEPS_PARAM: &str = "split_steps_v1";

/// The transforms before a split. `None` when the steps there make no single chain.
pub(super) fn steps_before(raw: &serde_json::Value) -> Option<Vec<PipelineDslStep>> {
    let steps = raw
        .get("pipeline")
        .or_else(|| raw.get("steps"))
        .unwrap_or(raw)
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let prefix = (1..=steps.len())
        .filter_map(|length| {
            lower_nirs4all_compat_pipeline_dsl(&serde_json::json!(steps[..length])).ok()
        })
        .find(|prefix| prefix.split_invocation.is_some());
    // A split declared at the root is not attached to a step.
    let mut chain = prefix.map_or_else(Vec::new, |prefix| prefix.steps);
    // These steps leave the spectra of the training rows as they are.
    chain.retain(|step| {
        !matches!(
            step,
            PipelineDslStep::YTransform(_)
                | PipelineDslStep::Tag(_)
                | PipelineDslStep::Exclude(_)
                | PipelineDslStep::Augmentation(_)
                | PipelineDslStep::SampleAugmentation(_)
                | PipelineDslStep::Chart(_)
        )
    });
    let single = chain
        .iter()
        .all(|step| matches!(step, PipelineDslStep::Transform(_)));
    single.then_some(chain)
}

/// Admit the transforms before the split and write them in its parameters.
pub(super) fn write_split_steps(
    mut chain: Vec<PipelineDslStep>,
    split: &mut BTreeMap<String, serde_json::Value>,
    path: &str,
    sources: &[String],
    registry: &ControllerRegistry,
    admit: &mut AdmitOperator<'_>,
) -> Result<()> {
    let mut steps = Vec::with_capacity(chain.len());
    for_each_operator(&mut chain, path, &mut |path, kind, step| {
        bind_operator(step.operator, step.params, step.inferred, registry, path)?;
        admit(DslOperatorBinding {
            path,
            kind,
            operator: step.operator,
            params: step.params,
            augmentation_policy: None,
            searched: Vec::new(),
            split_after_steps: false,
            warm_start: false,
            source: own_source(sources, None),
        })?;
        steps.push(OtherOperator {
            operator: step.operator.clone(),
            params: step.params.clone(),
        });
        Ok(())
    })?;
    if !steps.is_empty() {
        split.insert(SPLIT_STEPS_PARAM.into(), serde_json::json!(steps));
    }
    Ok(())
}
