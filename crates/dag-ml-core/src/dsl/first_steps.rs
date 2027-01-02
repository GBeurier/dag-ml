//! The first step on a source. A series of variable length has no matrix before that step, so a
//! host that has such a source applies the step to it before the training and before a prediction.
use super::chart_steps::chart_word;
use super::compat_helpers::{is_no_step, recipe_steps, repetition_options};
use super::training_request::refuse;
use super::*;
use serde_json::Value;

/// Whether a step of the recipe itself reads no feature.
fn reads_no_feature(step: &Value) -> bool {
    let of_rows = ["split", "y_processing"].iter();
    is_no_step(step)
        || of_rows.into_iter().any(|key| step.get(key).is_some())
        || repetition_options(step).is_some()
        || chart_word(step).is_some()
}

/// Whether nothing is left in the steps of a source.
fn is_empty(lane: &Value) -> bool {
    match lane {
        Value::Array(steps) => steps.iter().all(Value::is_null),
        lane => lane.is_null(),
    }
}

/// Take the first step out of these. An empty step keeps the place of the others.
fn take_first(steps: &mut [Value]) -> Option<Value> {
    let mut steps = steps.iter_mut();
    let first = steps.find(|step| !reads_no_feature(step))?;
    Some(std::mem::take(first))
}

/// The first step that reads each source of `named` alone, by the name of the source, and the
/// recipe without these steps. The dataset has the sources `sources`. A step before the merge
/// of the sources reads each of them, so it is one of these steps when `named` has them all;
/// otherwise the step is in the list of its source in a branch `by_source`.
pub fn take_first_steps(
    recipe: &Value,
    sources: &[&str],
    named: &[&str],
) -> Result<(BTreeMap<String, Value>, Value)> {
    let mut left = recipe.clone();
    let path = |name: &str| format!("sources.{name}");
    let refused = |name: &str, detail: &str| Err(refuse(&path(name), "first_step", detail));
    let Some(place) = recipe_steps(recipe)
        .iter()
        .position(|step| !reads_no_feature(step))
    else {
        let name = named.first().copied().unwrap_or_default();
        return refused(name, "the recipe has no step that reads it");
    };
    let key = ["pipeline", "steps"].into_iter();
    let key = key.into_iter().find(|key| left.get(key).is_some());
    let steps = match key {
        Some(key) => &mut left[key],
        None => &mut left,
    };
    let after = steps.as_array().into_iter().flatten().skip(place + 1);
    let merged = after.filter(|step| !reads_no_feature(step)).take(1);
    let merged = merged.into_iter().any(|step| step.get("merge").is_some());
    let step = &mut steps[place];
    let every = sources.iter().all(|source| named.contains(source));
    let shared = |step: Value| {
        named
            .iter()
            .map(move |name| (name.to_string(), step.clone()))
    };
    let lanes = step.pointer("/branch/by_source").is_some();
    let lanes = lanes.then(|| step.pointer_mut("/branch/steps")).flatten();
    let mut found = BTreeMap::new();
    match lanes {
        Some(Value::Object(lanes)) => {
            for name in named {
                let first = match lanes.get_mut(*name) {
                    Some(Value::Array(steps)) => take_first(steps),
                    Some(step) if !step.is_null() => {
                        Some(std::mem::replace(step, Value::Array(Vec::new())))
                    }
                    _ => None,
                };
                let Some(first) = first else {
                    return refused(name, "its list in `by_source` has no step");
                };
                found.insert(name.to_string(), first);
            }
            // Without a merge, the next step reads the sources apart, as it does without a branch.
            let mut lanes = lanes.values();
            if !merged && lanes.all(is_empty) {
                *step = Value::Null;
            }
        }
        Some(Value::Array(steps)) if every => {
            found.extend(take_first(steps).into_iter().flat_map(shared))
        }
        None if every => found.extend(shared(std::mem::take(step))),
        _ => {
            let detail = format!("the first step reads the other sources too: write `{{\"branch\": {{\"by_source\": true, \"steps\": {{\"{}\": [...]}}}}}}` with one list of steps for each source", named[0]);
            return refused(named[0], &detail);
        }
    }
    Ok((found, left))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_first_step_on_the_only_source_leaves_its_place_empty() {
        let split = json!({"split": "lib.KFold"});
        let recipe = json!({"pipeline": ["chart_2d", split, {"y_processing": "lib.Scaler"}, "lib.Summary", {"model": "lib.Ridge"}]});
        let (found, left) = take_first_steps(&recipe, &["a"], &["a"]).unwrap();
        assert_eq!(found, BTreeMap::from([("a".into(), json!("lib.Summary"))]));
        let steps = json!(["chart_2d", split, {"y_processing": "lib.Scaler"}, null, {"model": "lib.Ridge"}]);
        assert_eq!(left, json!({"pipeline": steps}));
        // Two sources of the same kind each go through a step before their merge.
        let (found, _) = take_first_steps(&recipe, &["a", "b"], &["a", "b"]).unwrap();
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn a_source_beside_others_has_its_step_in_its_own_list() {
        let recipe = |lanes: Value| json!([{"split": "lib.KFold"}, {"branch": {"by_source": true, "steps": lanes}}, {"merge": "concat"}]);
        let written = recipe(json!({"a": ["lib.Summary", "lib.Scaler"], "b": ["lib.SNV"]}));
        let (found, left) = take_first_steps(&written, &["a", "b"], &["a"]).unwrap();
        assert_eq!(found, BTreeMap::from([("a".into(), json!("lib.Summary"))]));
        assert_eq!(
            left,
            recipe(json!({"a": [null, "lib.Scaler"], "b": ["lib.SNV"]}))
        );
        // The next step reads the sources apart, so the branch goes when nothing is left in it.
        let apart = |step: Value| json!([step, {"model": "lib.Joint"}]);
        let lanes = json!({"branch": {"by_source": true, "steps": {"a": ["lib.Summary"]}}});
        let (_, left) = take_first_steps(&apart(lanes), &["a", "b"], &["a"]).unwrap();
        assert_eq!(left, apart(Value::Null));
        let shared = json!([{"split": "lib.KFold"}, "lib.Summary", {"model": "lib.Ridge"}]);
        let error = take_first_steps(&shared, &["a", "b"], &["a"]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("one list of steps for each source"),
            "{error}"
        );
        let error = take_first_steps(&recipe(json!({"a": [], "b": []})), &["a", "b"], &["a"]);
        assert!(error.unwrap_err().to_string().contains("has no step"));
        let error = take_first_steps(&json!([{"split": "lib.KFold"}]), &["a"], &["a"]);
        assert!(error
            .unwrap_err()
            .to_string()
            .contains("no step that reads it"));
    }
}
