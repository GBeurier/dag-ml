//! The structures that `tuning.space` names: a key that is the `name` of a step
//! lists what this step can be. Each choice is one of `_or_` in the recipe.

use super::training_request::{refuse, DslTrainingRecipe};
use super::*;

use crate::template::TemplateValue;

/// Node metadata key: the place of this operator in the choices of its step.
pub(super) const CHOICE_METADATA_KEY: &str = "dsl_searched_choice";

/// No step. The Python SDK writes it as text or as an object.
fn is_passthrough(choice: &serde_json::Value) -> bool {
    let text = match choice {
        serde_json::Value::Object(fields) if fields.len() == 1 => fields.get("kind"),
        choice => Some(choice),
    };
    choice.is_null() || text.and_then(serde_json::Value::as_str) == Some("passthrough")
}

/// The pipeline of a recipe, in its list of steps or in its object.
pub(super) fn steps_mut(dsl: &mut TemplateValue) -> Option<&mut Vec<TemplateValue>> {
    match dsl {
        TemplateValue::Array(steps) => Some(steps),
        TemplateValue::Object(fields) => {
            let mut keys = ["pipeline", "steps"].into_iter();
            let key = keys.find(|key| fields.contains_key(*key))?;
            match fields.get_mut(key)? {
                TemplateValue::Array(steps) => Some(steps),
                _ => None,
            }
        }
        _ => None,
    }
}

impl DslTuningOptions {
    /// Without the keys that name a step: its choices are structures of the recipe.
    pub(crate) fn of_parameters(&self) -> Self {
        let mut tuning = self.clone();
        tuning.space.retain(|path, _| path.contains('.'));
        tuning
    }

    /// The choice of each step that the search names, in the structure of `graph`.
    pub(crate) fn step_choices(&self, graph: &GraphSpec) -> BTreeMap<String, serde_json::Value> {
        let steps = self.space.iter().filter(|(name, _)| !name.contains('.'));
        let chosen = steps.filter_map(|(name, values)| {
            let choices = values.choices()?;
            let mut nodes = graph.nodes.iter().map(|node| &node.metadata);
            let node = nodes.find(|node| {
                let own = node.get("dsl_name").and_then(serde_json::Value::as_str);
                own == Some(name) && node.contains_key(CHOICE_METADATA_KEY)
            });
            let choice = match node {
                Some(node) => choices.get(node[CHOICE_METADATA_KEY].as_u64()? as usize)?,
                None => choices.iter().find(|choice| is_passthrough(choice))?,
            };
            Some((name.clone(), choice.clone()))
        });
        chosen.collect()
    }
}

impl DslTrainingRecipe {
    /// The recipe with one path for each searched parameter, and with the structures of
    /// `tuning.space` in its pipeline.
    pub(super) fn with_searched_steps(self) -> Result<Self> {
        let mut recipe = self;
        if recipe.tuning.is_some() {
            if let Some(steps) = steps_mut(&mut recipe.dsl) {
                steps.retain(|step| {
                    let TemplateValue::Object(fields) = step else {
                        return true;
                    };
                    !["step", "transform"]
                        .iter()
                        .filter_map(|key| fields.get(*key))
                        .any(|value| {
                            is_passthrough(&serde_json::to_value(value).unwrap_or_default())
                        })
                });
            }
        }
        let mut recipe = recipe.with_tuning_paths()?;
        let space = recipe.tuning.iter().flat_map(|tuning| tuning.space.keys());
        let names = space.filter(|path| !path.contains('.'));
        let names = names.cloned().collect::<Vec<_>>();
        if names.is_empty() {
            return Ok(recipe);
        }
        let tuning = recipe.tuning.as_mut().expect("it has a space");
        for name in names {
            let shown = tuning.written_name(&name).to_string();
            let refuse = |detail: &str| refuse("tuning.space", &shown, detail);
            let values = tuning.space.remove(&name).expect("a key of the space");
            let choices = values.choices().filter(|_| values.when.is_none());
            let choices = choices.ok_or_else(|| refuse("list the steps to choose from"))?;
            let steps = steps_mut(&mut recipe.dsl).map(Vec::as_mut_slice);
            let mut named = steps.unwrap_or_default().iter_mut().filter(|step| {
                let TemplateValue::Object(fields) = step else {
                    return false;
                };
                fields.get("name") == Some(&TemplateValue::String(name.clone()))
                    || name == "model" && fields.contains_key("model")
            });
            let step = match (named.next(), named.next()) {
                (Some(step), None) => step,
                (None, _) => return Err(refuse("this step is inside a branch or a generator, and a search changes a step of the list of the pipeline only")),
                _ => return Err(refuse("two steps have this name")),
            };
            let TemplateValue::Object(fields) = &*step else {
                unreachable!("found by its name")
            };
            let model = fields.contains_key("model");
            let written = choices.iter().enumerate().map(|(index, choice)| {
                if is_passthrough(choice) {
                    return match model {
                        true => Err(refuse("the recipe needs its model")),
                        false => Ok(TemplateValue::Null),
                    };
                }
                // The choice takes the place of the operator, under the same name.
                let key = if model { "model" } else { "class" };
                let choice = match choice {
                    serde_json::Value::Object(fields) if !model => fields.clone().into(),
                    choice => serde_json::json!({ key: choice }),
                };
                let mut choice = serde_json::from_value::<TemplateValue>(choice)?;
                if let TemplateValue::Object(fields) = &mut choice {
                    fields.insert("name".into(), TemplateValue::String(name.clone()));
                    let metadata = fields.entry("metadata".into());
                    let metadata = metadata.or_insert(TemplateValue::Object(Default::default()));
                    if let TemplateValue::Object(metadata) = metadata {
                        let place = serde_json::from_value(index.into())?;
                        metadata.insert(CHOICE_METADATA_KEY.into(), place);
                    }
                }
                Ok(choice)
            });
            let written = written.collect::<Result<Vec<_>>>()?;
            *step =
                TemplateValue::Object([("_or_".to_string(), TemplateValue::Array(written))].into());
        }
        if tuning.space.is_empty() {
            let detail = "a search needs one parameter at least; `_or_` in the recipe compares structures alone";
            return Err(refuse("tuning", "space", detail));
        }
        Ok(recipe)
    }
}

#[test]
fn a_search_skips_a_fixed_passthrough() {
    let recipe = DslTrainingRecipe::from_json(
        r#"{
        "schema":"dag-ml.pipeline-dsl.v1",
        "dsl":[{"name":"one","step":"passthrough"},{"name":"two","transform":null},
               {"name":"three","step":{"kind":"passthrough"}},{"model":{"class":"lib.Ridge"}}],
        "tuning":{"space":{"model.alpha":[1.0]}}
    }"#,
    )
    .unwrap();
    let mut recipe = recipe.with_searched_steps().unwrap();
    assert_eq!(steps_mut(&mut recipe.dsl).unwrap().len(), 1);
}
