//! The `refit_params` of a model step: parameters that only the final model has. The
//! cross-validation, and a search, keep the parameters of the step.

use super::*;

use crate::plan::{ExecutionPlan, NodePlan};
use crate::VariantId;

/// Node metadata key of these parameters. The graph signs it.
const REFIT_PARAMS_METADATA_KEY: &str = "dsl_refit_params";

/// The `refit_params` in the metadata of a step.
pub(crate) fn refit_params(
    metadata: &BTreeMap<String, serde_json::Value>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    metadata.get(REFIT_PARAMS_METADATA_KEY)?.as_object()
}

pub(super) fn refit_params_mut(
    metadata: &mut BTreeMap<String, serde_json::Value>,
) -> Option<&mut serde_json::Map<String, serde_json::Value>> {
    metadata.get_mut(REFIT_PARAMS_METADATA_KEY)?.as_object_mut()
}

/// Move the `refit_params` of a written step into the metadata of its node.
pub(crate) fn read_refit_params(
    object: &serde_json::Map<String, serde_json::Value>,
    metadata: &mut BTreeMap<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    let mut params = match object.get("refit_params") {
        None | Some(serde_json::Value::Null) => return Ok(()),
        Some(serde_json::Value::Object(params)) => params.clone(),
        Some(_) => {
            return Err(compat_refusal(
                path,
                "refit_params",
                CompatDslRefusalReason::UnconsumedKey,
                "write an object of parameters".into(),
            ))
        }
    };
    // Neither changes the final model, which always learns from every training row.
    params.retain(|name, _| !matches!(name.as_str(), "verbose" | "use_all_partitions"));
    if !params.is_empty() {
        metadata.insert(REFIT_PARAMS_METADATA_KEY.into(), params.into());
    }
    Ok(())
}

/// Give the final models in `plan` their own parameters.
pub(crate) fn apply_refit_params(plan: &mut ExecutionPlan) -> Result<()> {
    for node in &plan.graph_plan.graph.nodes {
        let Some(own) = refit_params(&node.metadata) else {
            continue;
        };
        if let Some(node) = plan.node_plans.get_mut(&node.id) {
            let own = own
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()));
            node.params.extend(own);
            node.params_fingerprint = crate::stable_json_fingerprint(&node.params)?;
        }
    }
    Ok(())
}

/// The parameters of `node` in the cross-validation of `variant`.
pub(crate) fn cross_validation_params(
    plan: &ExecutionPlan,
    variant: &VariantId,
    node: &NodePlan,
) -> Result<BTreeMap<String, serde_json::Value>> {
    let mut nodes = plan.graph_plan.graph.nodes.iter();
    let written = nodes.find(|written| written.id == node.node_id);
    let written = written.filter(|written| refit_params(&written.metadata).is_some());
    let mut variants = plan.variants.iter();
    let variant = variants.find(|one| one.variant_id == *variant);
    match (written, variant) {
        (Some(written), Some(variant)) => {
            variant.effective_params_for_node(&node.node_id, &written.params)
        }
        _ => Ok(node.params.clone()),
    }
}
