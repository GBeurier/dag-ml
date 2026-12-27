//! The `refit_params` of a model step: parameters that only the final model has. The
//! cross-validation, and a search, keep the parameters of the step.

use super::training_params::{without_effect, VERBOSE};
use super::*;

use crate::plan::{ExecutionPlan, NodePlan};
use crate::{FoldId, VariantId};

/// Node metadata key of these parameters. The graph signs it.
const REFIT_PARAMS_METADATA_KEY: &str = "dsl_refit_params";

/// Node metadata key of the fold that gives its fitted model to the start of the final fit.
const WARM_START_METADATA_KEY: &str = "dsl_warm_start_fold";

/// The `refit_params` in the metadata of a step: what its final model has in place of its parameters.
pub fn refit_params(
    metadata: &BTreeMap<String, serde_json::Value>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    metadata.get(REFIT_PARAMS_METADATA_KEY)?.as_object()
}

pub(super) fn refit_params_mut(
    metadata: &mut BTreeMap<String, serde_json::Value>,
) -> Option<&mut serde_json::Map<String, serde_json::Value>> {
    metadata.get_mut(REFIT_PARAMS_METADATA_KEY)?.as_object_mut()
}

/// Leave out the `verbose` of a final model that has no such option.
pub(super) fn drop_refit_verbose(metadata: &mut BTreeMap<String, serde_json::Value>) {
    let left = refit_params_mut(metadata).map(|params| {
        params.shift_remove(VERBOSE);
        params.len()
    });
    if left == Some(0) {
        metadata.remove(REFIT_PARAMS_METADATA_KEY);
    }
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
    let all = params.get("use_all_partitions");
    if all.is_some_and(|all| *all != serde_json::Value::Bool(true)) {
        let detail = "`use_all_partitions` is true or absent: the final model learns from every training row";
        return Err(refuse(path, "refit_params", detail));
    }
    params.retain(|name, value| !without_effect(name, value));
    if let Some(fold) = read_warm_start(&mut params, path)? {
        metadata.insert(WARM_START_METADATA_KEY.into(), fold.into());
    }
    if !params.is_empty() {
        metadata.insert(REFIT_PARAMS_METADATA_KEY.into(), params.into());
    }
    Ok(())
}

/// The fold named by `warm_start: true`, taken out of the parameters.
fn read_warm_start(
    params: &mut serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<Option<String>> {
    use serde_json::Value;
    let start = params.shift_remove("warm_start");
    let fold = params.shift_remove("warm_start_fold");
    let detail = match (start, fold) {
        (None, None) | (Some(Value::Bool(false)), _) => return Ok(None),
        (Some(Value::Bool(true)), Some(Value::String(fold))) => return Ok(Some(fold)),
        (Some(Value::Bool(true)), _) => {
            "`warm_start` starts the final model from the weights of one fold: name it, as in \
             `\"warm_start_fold\": \"fold0\"`"
        }
        (None, Some(_)) => "`warm_start_fold` needs `\"warm_start\": true`",
        (Some(_), _) => "`warm_start` is true or false",
    };
    Err(refuse(path, "refit_params", detail))
}

/// Whether the final model of a step starts from the weights of a fold.
pub(super) fn has_warm_start(metadata: &BTreeMap<String, serde_json::Value>) -> bool {
    metadata.contains_key(WARM_START_METADATA_KEY)
}

/// The fold that gives its fitted model to the final fit of each such node.
pub(crate) fn warm_start_folds(plan: &ExecutionPlan) -> Result<BTreeMap<NodeId, FoldId>> {
    let graph = &plan.graph_plan.graph;
    let mut found = BTreeMap::new();
    for node in &graph.nodes {
        let Some(name) = node.metadata.get(WARM_START_METADATA_KEY) else {
            continue;
        };
        let name = name.as_str().unwrap_or_default();
        let refused = |detail: String| Err(refuse(node.id.as_str(), "warm_start_fold", detail));
        let mut read = graph.edges.iter();
        if read.any(|edge| edge.source.node_id == node.id && edge.contract.requires_oof) {
            return refused(
                "another model learns from the predictions of this model, and the weights of a \
                 fold have seen rows that it must predict: remove `warm_start`"
                    .into(),
            );
        }
        let folds = plan.fold_set.iter().flat_map(|set| &set.folds);
        let folds = folds.map(|fold| &fold.fold_id).collect::<Vec<_>>();
        let names = (0..folds.len()).map(|index| format!("fold{index}"));
        let names = names.collect::<Vec<_>>();
        let place = folds.iter().position(|fold| fold.as_str() == name);
        let Some(place) = place.or_else(|| names.iter().position(|known| known == name)) else {
            return refused(match names.is_empty() {
                true => format!("the recipe has no folds, so there is no `{name}`"),
                false => format!(
                    "there is no fold `{name}`; the folds are {}",
                    names.join(", ")
                ),
            });
        };
        found.insert(node.id.clone(), folds[place].clone());
    }
    Ok(found)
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

/// The parameters of `node` in `fold` of the cross-validation, with those that its search chose.
pub(crate) fn fold_params(
    plan: &ExecutionPlan,
    variant: &VariantId,
    node: &NodePlan,
    fold: Option<&FoldId>,
    searches: &[crate::FoldSearch],
) -> Result<BTreeMap<String, serde_json::Value>> {
    let mut searches = searches.iter();
    let search = searches.find(|one| fold == one.fold_id.as_ref() && node.node_id == one.node_id);
    let written = cross_validation_params(plan, variant, node, search.is_some())?;
    Ok(match search {
        Some(search) => search.apply(&written),
        None => written,
    })
}

/// The parameters of `node` in the cross-validation of `variant`. The plan of a `searched` node
/// has those that the search of the final model chose: a condition can leave some out in a fold.
fn cross_validation_params(
    plan: &ExecutionPlan,
    variant: &VariantId,
    node: &NodePlan,
    searched: bool,
) -> Result<BTreeMap<String, serde_json::Value>> {
    let mut nodes = plan.graph_plan.graph.nodes.iter();
    let written = nodes.find(|written| written.id == node.node_id);
    let written = written.filter(|written| searched || refit_params(&written.metadata).is_some());
    let mut variants = plan.variants.iter();
    let variant = variants.find(|one| one.variant_id == *variant);
    match (written, variant) {
        (Some(written), Some(variant)) => {
            variant.effective_params_for_node(&node.node_id, &written.params)
        }
        _ => Ok(node.params.clone()),
    }
}
