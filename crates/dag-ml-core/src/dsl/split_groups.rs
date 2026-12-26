//! The metadata columns whose groups a split keeps together.
use super::*;
use crate::observability::emit_compat_dsl_warning;

/// The two spellings of the option beside `split`.
pub(super) const GROUP_KEYS: [&str; 2] = ["group_by", "group"];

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
