//! The parameters that a step gives to the fits, beside those of its operator.
use super::*;

/// A setting that changes no fit: a model always learns from all the rows that it receives.
pub(super) fn without_effect(name: &str, value: &serde_json::Value) -> bool {
    // `false` cannot be followed: the final model learns from every training row.
    name == "use_all_partitions" && *value == true
}

/// The text that a fit writes on the screen. The owner of an operator says whether its fits
/// have such an option; the others leave it out.
pub(super) const VERBOSE: &str = "verbose";

/// Metadata key of the `verbose` of `train_params`, until the owner of the operator reads it.
const VERBOSE_METADATA_KEY: &str = "dsl_train_verbose";

/// Give `train_params` to every fit of the model. They win over the same parameter of
/// the operator.
pub(super) fn apply_train_params(
    train: &mut BTreeMap<String, serde_json::Value>,
    operator: &mut serde_json::Value,
    params: &mut BTreeMap<String, serde_json::Value>,
    metadata: Option<&mut BTreeMap<String, serde_json::Value>>,
) {
    if let (Some(verbose), Some(metadata)) = (train.remove(VERBOSE), metadata) {
        metadata.insert(VERBOSE_METADATA_KEY.into(), verbose);
    }
    for (name, value) in std::mem::take(train) {
        if without_effect(&name, &value) {
            continue;
        }
        let own = operator.get_mut("params");
        if let Some(own) = own.and_then(serde_json::Value::as_object_mut) {
            own.shift_remove(&name);
        }
        params.insert(name, value);
    }
}

/// The `verbose` of `train_params`, taken out of the metadata.
pub(super) fn take_verbose(
    metadata: Option<&mut BTreeMap<String, serde_json::Value>>,
) -> Option<serde_json::Value> {
    metadata?.remove(VERBOSE_METADATA_KEY)
}

/// Read the keys beside an operator that say what its fits receive.
pub(super) fn read_fit_options(
    keyword: &str,
    object: &serde_json::Map<String, serde_json::Value>,
    params: &mut BTreeMap<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    let refuse = |key: &str, detail: String| {
        let reason = CompatDslRefusalReason::UnconsumedKey;
        Err(compat_refusal(path, key, reason, detail))
    };
    let given = |key: &str| object.get(key).filter(|value| !value.is_null());
    if let Some(layout) = given("force_layout") {
        // The host of a network reads the option, and refuses a name that it does not know.
        if keyword == "model" {
            params.insert("force_layout".into(), layout.clone());
        } else if layout != "2d" {
            let detail = format!(
                "a transform receives one row for each sample and one column for each variable, \
                 which is `2d`, not {layout}: write the option beside the network"
            );
            return refuse("force_layout", detail);
        }
    }
    if let Some(inputs) = given("fit_inputs") {
        params.insert("fit_inputs".into(), inputs.clone());
    }
    read_missing_values(keyword, object, params, path)?;
    if keyword != "model" && given("refit_params").is_some() {
        return refuse("refit_params", "only a model step reads it".into());
    }
    Ok(())
}
