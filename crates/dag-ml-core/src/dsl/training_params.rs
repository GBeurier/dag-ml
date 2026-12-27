//! The parameters that a step gives to the fits, beside those of its operator.
use super::*;

/// Settings that change no fit: a model always learns from all the rows that it receives.
pub(super) fn without_effect(name: &str, value: &serde_json::Value) -> bool {
    // `false` cannot be followed: the final model learns from every training row.
    name == "verbose" || (name == "use_all_partitions" && *value == true)
}

/// Give `train_params` to every fit of the model. They win over the same parameter of
/// the operator.
pub(super) fn apply_train_params(
    train: &mut BTreeMap<String, serde_json::Value>,
    operator: &mut serde_json::Value,
    params: &mut BTreeMap<String, serde_json::Value>,
) {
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
    if let Some(layout) = given("force_layout").filter(|layout| *layout != "2d") {
        let detail = format!(
            "an operator receives one row for each sample and one column for each variable, \
             which is `2d`, not {layout}"
        );
        return refuse("force_layout", detail);
    }
    // A network that would get its rows in another shape reads the option.
    if let Some(layout) = given("force_layout").filter(|_| keyword == "model") {
        params.insert("force_layout".into(), layout.clone());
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
