//! The metadata columns whose groups a split keeps together.
use super::*;

/// The two spellings of the option beside `split`.
pub(super) const GROUP_KEYS: [&str; 2] = ["group_by", "group"];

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
