//! The option of a step that replaces the missing values of its input.
use super::*;
use crate::emit_compat_dsl_warning;

/// Node parameter of a step with `na_policy: replace`. Its value is the number that takes the
/// place of each missing value, in every row that the step reads: those of its fit, and those
/// that it transforms or predicts.
pub const FILL_MISSING_PARAM: &str = "fill_missing_v1";

/// The two spellings beside a `preprocessing` or a `model`.
pub(super) const MISSING_VALUE_KEYS: [&str; 2] = ["na_policy", "fill_value"];

/// The number that a node reads in the place of a missing value, if it has one.
pub fn missing_value_fill(params: &BTreeMap<String, serde_json::Value>) -> Option<f64> {
    params.get(FILL_MISSING_PARAM)?.as_f64()
}

/// Write the option of a step in the parameters of its node.
pub(super) fn read_missing_values(
    keyword: &str,
    object: &serde_json::Map<String, serde_json::Value>,
    params: &mut BTreeMap<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    let [policy, fill] = MISSING_VALUE_KEYS;
    let given = |key: &str| object.get(key).filter(|value| !value.is_null());
    let refuse = |key: &str, detail: String| {
        let reason = CompatDslRefusalReason::UnconsumedKey;
        Err(compat_refusal(path, key, reason, detail))
    };
    if given(policy).is_some() && !["preprocessing", "model"].contains(&keyword) {
        let detail = "only a `preprocessing` or a `model` step replaces its missing values";
        return refuse(policy, detail.into());
    }
    // `ignore` says what an operator does without the option.
    let Some(value) = given(policy).filter(|value| *value != "ignore") else {
        if given(fill).is_some() {
            let effect = "it has no effect without `na_policy: replace`";
            emit_compat_dsl_warning(path, fill, effect);
        }
        return Ok(());
    };
    if value != "replace" {
        let detail = format!(
            "write `replace`, which puts `fill_value` in the place of each missing value, not \
             {value}; with `ignore`, or without the option, an operator that reads missing values \
             receives them, and the others refuse them"
        );
        return refuse(policy, detail);
    }
    let fill = match given(fill) {
        None => 0.0,
        Some(value) => match value.as_f64() {
            Some(number) => number,
            None => return refuse(fill, format!("write a number, not {value}")),
        },
    };
    params.insert(FILL_MISSING_PARAM.into(), fill.into());
    Ok(())
}
