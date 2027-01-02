//! The metadata columns whose groups a split keeps together.
use super::*;
use crate::observability::emit_compat_dsl_warning;

/// The two spellings of the option beside `split`.
pub(super) const GROUP_KEYS: [&str; 2] = ["group_by", "group"];

/// The options beside `group_by` that say what one row for each group is.
pub(super) const GROUP_VALUE_KEYS: [&str; 2] = ["group_features", "group_target"];

/// Parameter of a split with one of these options. Its value is a [`GroupValues`].
pub const GROUP_VALUES_PARAM: &str = "group_values_v1";

/// One value for the rows of a group.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupValue {
    Mean,
    Median,
    /// The most frequent value.
    Mode,
    /// The value of the first row.
    First,
}

/// The row that a splitter which reads no groups receives for each group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupValues {
    /// The mean by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<GroupValue>,
    /// The mean by default, and the most frequent value for classes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<GroupValue>,
}

impl GroupValues {
    /// The rule of a split.
    pub fn of(params: &BTreeMap<String, serde_json::Value>) -> Result<Self> {
        Ok(compat_exclude::read_node_param(params, GROUP_VALUES_PARAM)?.unwrap_or_default())
    }

    /// Take the two options of a split. None when it has none of them.
    pub(super) fn take(
        params: &mut BTreeMap<String, serde_json::Value>,
        path: &str,
    ) -> Result<Option<Self>> {
        use GroupValue::{First, Mean, Median, Mode};
        let mut read = |key: &str, allowed: [GroupValue; 3]| {
            let written = params.remove(key).filter(|value| !value.is_null());
            let value = written.map(|value| {
                let value = serde_json::from_value(value).ok();
                value
                    .filter(|value| allowed.contains(value))
                    .ok_or_else(|| {
                        let names = allowed.map(|value| serde_json::json!(value).to_string());
                        refuse(path, key, format!("write {}", names.join(", ")))
                    })
            });
            value.transpose()
        };
        let [features, target] = GROUP_VALUE_KEYS;
        let features = read(features, [Mean, Median, First])?;
        let target = read(target, [Mean, Mode, First])?;
        let written = features.is_some() || target.is_some();
        Ok(written.then_some(Self { features, target }))
    }
}

/// An option beside `split` that asks for folds which separate the rows of one sample.
pub(super) const IGNORE_REPETITION: &str = "ignore_repetition";

/// Take the options of a `split` step that are no parameters of its splitter.
pub(super) fn take_split_options(
    params: &mut BTreeMap<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    match params.remove("split_params") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Object(written)) => {
            for (name, value) in written {
                if params.insert(name.clone(), value).is_some() {
                    let detail = format!("`{name}` is also beside it: write it once");
                    return Err(refuse(path, "split_params", detail));
                }
            }
        }
        Some(_) => return Err(refuse(path, "split_params", "the option takes an object")),
    }
    // The words of nirs4all 1.10 for the values of a group.
    let words = ["aggregation", "y_aggregation"].into_iter();
    for (word, option) in words.zip(GROUP_VALUE_KEYS) {
        let value = params.get(word).cloned();
        if value.is_some_and(|value| serde_json::from_value::<GroupValue>(value).is_ok()) {
            return Err(refuse(path, word, format!("write `{option}`")));
        }
    }
    match params.remove(IGNORE_REPETITION) {
        None | Some(serde_json::Value::Null | serde_json::Value::Bool(false)) => Ok(()),
        Some(serde_json::Value::Bool(true)) => {
            let effect = "the option has no effect: the rows of one sample stay in one part of each fold, because a model must not be validated on a sample that it learned";
            emit_compat_dsl_warning(path, IGNORE_REPETITION, effect);
            Ok(())
        }
        Some(_) => Err(refuse(path, IGNORE_REPETITION, "write `true` or `false`")),
    }
}

impl DslTrainingRecipe {
    /// The metadata columns that `group_by` names beside the split. The host declares their
    /// groups in the relations of the training data, so no fold separates one of them.
    pub fn split_groups(&self) -> Result<Vec<String>> {
        let mut found = Vec::new();
        collect(&serde_json::to_value(&self.dsl)?, "dsl", &mut found)?;
        let first = found.pop().unwrap_or_default();
        if found.iter().any(|columns| *columns != first) {
            let detail = "every split of a recipe must name the same columns";
            return Err(refuse("dsl", GROUP_KEYS[0], detail));
        }
        Ok(first)
    }
}

fn collect(value: &serde_json::Value, path: &str, found: &mut Vec<Vec<String>>) -> Result<()> {
    match value {
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                collect(item, &format!("{path}[{index}]"), found)?;
            }
        }
        serde_json::Value::Object(fields) => {
            if fields.contains_key("split") {
                found.push(columns(fields, path)?);
            }
            for (key, item) in fields {
                collect(item, &format!("{path}.{key}"), found)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn columns(fields: &serde_json::Map<String, serde_json::Value>, path: &str) -> Result<Vec<String>> {
    let given = |key: &&str| fields.get(*key).is_some_and(|value| !value.is_null());
    let mut keys = GROUP_KEYS.iter().filter(|key| given(key));
    let Some(key) = keys.next() else {
        return Ok(Vec::new());
    };
    if keys.next().is_some() {
        let detail = "write `group_by` or `group`, not both";
        return Err(refuse(path, key, detail));
    }
    let columns = match &fields[*key] {
        serde_json::Value::String(column) => vec![column.clone()],
        value => serde_json::from_value(value.clone()).unwrap_or_default(),
    };
    if columns.is_empty() {
        let detail = "write the name of a metadata column, or a list of names";
        return Err(refuse(path, key, detail));
    }
    Ok(columns)
}
