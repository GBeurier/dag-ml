//! The places of a written recipe that name an operator. A host writes another reference there,
//! and leaves the same text as it is where it is the value of a parameter or the name of a column.
use serde_json::Value;

/// The words that hold an operator, a list of operators or steps. A text below another word is no
/// operator.
const HOLDERS: [&str; 44] = [
    // The list of steps, in a recipe, a branch or a candidate.
    "pipeline",
    "steps",
    "branch",
    "branches",
    "step",
    // The steps.
    "preprocessing",
    "processing",
    "transform",
    "y_processing",
    "y_transform",
    "split",
    "tag",
    "exclude",
    "filter",
    "sample_filter",
    "sample_augmentation",
    "feature_augmentation",
    "augmentation",
    "data_generation",
    "generation",
    "concat_transform",
    "auto_transfer_preproc",
    "model",
    "residual",
    "tuner",
    "finetune",
    "chart",
    // Inside a step.
    "class",
    "function",
    "ref",
    "type",
    "operator",
    "filters",
    "transformers",
    "transformer",
    "operations",
    "augmenters",
    "by_filter",
    "base",
    "learner",
    "preprocessing_spec",
    // The choices of a search for a step.
    "choices",
    "values",
    "options",
];
/// The words of a generator that hold its choices.
const GENERATORS: [&str; 9] = [
    "_or_",
    "_grid_",
    "_zip_",
    "_chain_",
    "_cartesian_",
    "_sample_",
    "_mutex_",
    "_requires_",
    "_exclude_",
];
/// Free data, names, operator parameters, and what is no operator: a metric, and a renderer that
/// runs only when drawing.
const CLOSED: [&str; 5] = ["params", "metadata", "name", "metric", "renderer"];
/// The step whose object has one operator for each name, beside a branch.
const NAMED: [&str; 3] = ["branch", "tag", "concat_transform"];

/// Give to `visit` each text that names an operator, and each object: that of an operator has its
/// name in `class`. `recipe` is a step, a list of steps or a recipe.
pub fn for_each_named_operator<E>(
    recipe: &mut Value,
    visit: &mut dyn FnMut(&mut Value) -> Result<(), E>,
) -> Result<(), E> {
    walk(recipe, true, visit)
}

fn walk<E>(
    value: &mut Value,
    named: bool,
    visit: &mut dyn FnMut(&mut Value) -> Result<(), E>,
) -> Result<(), E> {
    if value.is_object() || named && value.is_string() {
        visit(value)?;
    }
    match value {
        Value::Array(items) => items
            .iter_mut()
            .try_for_each(|item| walk(item, named, visit)),
        Value::Object(fields) => {
            let is_group = |key: &String| key == "by" || key.starts_with("by_");
            let groups = fields.keys().any(is_group);
            // The generator beside an operator gives the values of this parameter.
            let of_parameter = fields.contains_key("param");
            for (key, value) in fields {
                match value {
                    // The keys of this object are names of the user, `metadata` too.
                    Value::Object(chains)
                        if groups && key == "steps"
                            || NAMED.contains(&key.as_str())
                                && !chains.keys().any(is_group)
                                && !chains.contains_key("class")
                                && !chains.contains_key("operations") =>
                    {
                        for chain in chains.values_mut() {
                            walk(chain, named, visit)?;
                        }
                    }
                    // `visit` had it with its object.
                    Value::String(_) if key == "class" => {}
                    // The name of a preset.
                    Value::String(_) if key == "auto_transfer_preproc" => {}
                    _ if CLOSED.contains(&key.as_str()) => {}
                    _ => {
                        let key = key.as_str();
                        let holds =
                            HOLDERS.contains(&key) || GENERATORS.contains(&key) && !of_parameter;
                        let of_column = groups && key == "values";
                        walk(value, named && holds && !of_column, visit)?;
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `OP` stands where an operator is named, and `TEXT` where the same text is a value.
    #[test]
    fn an_operator_is_named_in_a_step_and_not_in_a_value() {
        let recipe = json!({
            "name": "TEXT", "metadata": {"model": "TEXT"}, "_comment": "TEXT",
            "pipeline": [
                "OP",
                {"class": "OP", "params": {"kind": "TEXT", "model": "TEXT"}},
                {"split": "OP", "group_by": ["TEXT"], "split_params": {"by": "TEXT"}},
                {"y_processing": ["OP", {"class": "OP"}]},
                {"chart_2d": {"renderer": {"class": "TEXT", "params": {}}}},
                {"model": "OP", "finetune_params": {"metric": {"class": "TEXT"}}},
                {"tag": {"TEXT": "OP"}},
                {"exclude": {"filters": ["OP"], "mode": "TEXT"}},
                {"sample_augmentation": {"transformers": ["OP"], "balance": "TEXT"}},
                {"feature_augmentation": {"_or_": ["OP", ["OP", null]], "pick": 2, "_mutex_": [["OP", "OP"]]}},
                {"concat_transform": {"metadata": ["OP"]}},
                {"concat_transform": {"operations": ["OP", {"concat_transform": ["OP"]}], "name": "TEXT"}},
                {"sample_augmentation": {"transformers": [{"transformer": "OP", "variation_scope": "TEXT"}]}},
                {"auto_transfer_preproc": "TEXT"},
                {"rep_to_sources": "TEXT"},
                {"auto_transfer_preproc": {"preprocessing_spec": ["OP"]}},
                {"branch": {"by_metadata": "TEXT", "values": {"a": ["TEXT"]},
                    "steps": {"a": ["OP"], "metadata": [{"model": "OP"}]}}},
                {"branch": {"by_filter": "OP", "steps": [["OP"]]}},
                {"branch": {"metadata": ["OP"], "b": {"steps": ["OP"], "name": "TEXT"}}},
                {"merge": {"sources": ["TEXT"]}},
                {"_grid_": {"model": ["OP"], "lab": ["TEXT"]}},
                {"model": {"class": "OP"}, "param": "lab", "_or_": ["TEXT", "TEXT"]},
                {"residual": {"base": "OP", "learner": {"model": "OP"}}, "train_params": {"loss": "TEXT"}},
                {"model": {"_or_": ["OP", {"class": "OP"}]},
                    "refit_params": {"loss": "TEXT"},
                    "finetune_params": {"model_params": {
                        "lab": ["TEXT"], "model": {"_or_": ["TEXT"]},
                        "type": {"type": "TEXT", "choices": ["TEXT"]},
                        // An object with a class is an operator in any place.
                        "estimator": [{"class": "OP"}]
                    }, "force_params": {"lab": "TEXT"}}}
            ]
        });
        let mut found = recipe.clone();
        for_each_named_operator(&mut found, &mut |value| {
            let name = match value {
                Value::Object(fields) => fields.get_mut("class"),
                text => Some(text),
            };
            if let Some(name) = name {
                assert_eq!(name, "OP");
                *name = json!("seen");
            }
            Ok::<_, ()>(())
        })
        .unwrap();
        let expected = recipe.to_string().replace("\"OP\"", "\"seen\"");
        assert_eq!(found.to_string(), expected);
    }
}
