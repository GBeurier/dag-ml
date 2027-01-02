//! A choice inside a branch by metadata or by source. Each group chooses for itself, so the
//! choices of the groups are combined, as those of two steps are. The generators expand before
//! the groups are known: the shared list of steps is written once for each group first.

use super::training_request::unsupported;
use super::*;
use crate::generation::template::TemplateValue;

/// More variants than this come with a notice.
const MANY_VARIANTS: usize = 100;

/// Write the shared list of each branch whose groups choose once for each group.
/// Tells whether a list was written so.
pub(super) fn choose_in_each_group(
    value: &mut TemplateValue,
    data: &TrainingDataFacts,
    path: &str,
) -> Result<bool> {
    let mut found = false;
    match value {
        TemplateValue::Array(items) => {
            for index in 0..items.len() {
                let last = match &items[index + 1..] {
                    [] => true,
                    [merge] => ends_in_candidates(merge),
                    _ => false,
                };
                let path = format!("{path}[{index}]");
                if let TemplateValue::Object(fields) = &mut items[index] {
                    if let Some(branch) = fields.get_mut("branch") {
                        let at = format!("{path}.branch");
                        found |= write_for_each_group(branch, data, &at, last)?;
                    }
                }
                found |= choose_in_each_group(&mut items[index], data, &path)?;
            }
        }
        TemplateValue::Object(fields) => {
            let mode = TemplateValue::String("by_metadata".into());
            if fields.get("mode") == Some(&mode) {
                if let Some(key) = fields.values().find_map(choice) {
                    let detail = "write the branch as {\"branch\": {\"by_metadata\": column, \"steps\": [...]}} to choose in each group";
                    return Err(unsupported(path, key, detail));
                }
            }
            for (key, item) in fields.iter_mut() {
                found |= choose_in_each_group(item, data, &format!("{path}.{key}"))?;
            }
        }
        _ => {}
    }
    Ok(found)
}

/// What the user has to know about many combinations.
pub(super) fn many_variants(count: usize) -> Option<String> {
    (count > MANY_VARIANTS).then(|| {
        format!("dsl: each group of a branch chooses for itself, which gives {count} variants; every one is fitted in each fold")
    })
}

/// A merge that leaves the models of the sources apart, when it is the last step.
fn ends_in_candidates(step: &TemplateValue) -> bool {
    let TemplateValue::Object(fields) = step else {
        return false;
    };
    match fields.get("merge") {
        Some(TemplateValue::Bool(joins)) => *joins,
        Some(TemplateValue::String(name)) => {
            ["auto", "concat", "features", "sources"].contains(&name.as_str())
        }
        Some(TemplateValue::Object(fields)) => {
            let auto = TemplateValue::String("auto".into());
            let branch = fields.get("branch").filter(|_| fields.len() == 1);
            branch.is_some_and(|merge| *merge == TemplateValue::Bool(true) || *merge == auto)
        }
        _ => false,
    }
}

fn write_for_each_group(
    branch: &mut TemplateValue,
    data: &TrainingDataFacts,
    path: &str,
    last: bool,
) -> Result<bool> {
    let TemplateValue::Object(fields) = branch else {
        return Ok(false);
    };
    let shared = fields.get("steps");
    let Some((shared, key)) = shared.and_then(|steps| Some((steps, choice(steps)?))) else {
        return Ok(false);
    };
    let by = |key: &str| fields.get(key).filter(|_| !fields.contains_key("kind"));
    // Lists by the name of the group are apart already.
    if is_named(shared) {
        return Ok(false);
    }
    let names = match (by("by_metadata"), by("by_source")) {
        (Some(TemplateValue::String(column)), _) => {
            let groups = metadata_groups(column, &data.relations)?;
            let names = groups.iter().filter_map(CellText::cell_text);
            names
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
        }
        (Some(_), _) => {
            return Err(unsupported(path, key, "the column of the branch is a choice too, so its groups are not known; choose between complete branches"));
        }
        // Without a join, a choice of one source gives models of this source only.
        (None, Some(_)) if !last => data.joined_sources.clone(),
        _ => return Ok(false),
    };
    if names.len() < 2 {
        return Ok(false);
    }
    let lists = names.into_iter().map(|name| (name, shared.clone()));
    let lists = TemplateValue::Object(lists.collect());
    fields.insert("steps".into(), lists);
    Ok(true)
}

/// Prepare the generated branches of a recipe for the generators. A merge has no branches: it
/// names some.
pub(super) fn keep_branch_steps_together(value: &mut TemplateValue) -> Result<()> {
    let has = |step: &TemplateValue, key: &str| matches!(step, TemplateValue::Object(fields) if fields.contains_key(key));
    match value {
        TemplateValue::Array(items) => {
            for index in 0..items.len() {
                let merges = items.get(index + 1).is_some_and(|next| has(next, "merge"));
                if let TemplateValue::Object(fields) = &mut items[index] {
                    let chosen = fields.get_mut("branch").is_some_and(keep_steps_together);
                    if chosen && merges {
                        let detail = "`_or_` chooses one branch for each variant, so the `merge` after it joins nothing. To join the branches, write their list: \
                             `{\"branch\": [[a], [b]]}`. To compare them, remove the `merge`";
                        return Err(refuse("dsl.pipeline", "branch", detail));
                    }
                }
                keep_branch_steps_together(&mut items[index])?;
            }
            Ok(())
        }
        TemplateValue::Object(fields) => {
            if let Some(branch) = fields.get_mut("branch") {
                keep_steps_together(branch);
            }
            let mut inner = fields.iter_mut().filter(|(key, _)| *key != "merge");
            inner.try_for_each(|(_, item)| keep_branch_steps_together(item))
        }
        _ => Ok(()),
    }
}

/// `{"branch": {"_or_": [[a, b], c]}}` chooses the steps of one branch. The list of the steps
/// would else become the list of the branches, and the fields of a single step their names.
/// Tells whether each choice is one branch.
fn keep_steps_together(branch: &mut TemplateValue) -> bool {
    let TemplateValue::Object(fields) = branch else {
        return false;
    };
    let several = |key: &str| COMPAT_SELECTION_KEYS.contains(&key) && key != "count";
    if fields.keys().any(|key| several(key)) {
        return false;
    }
    let Some(TemplateValue::Array(choices)) = fields.get_mut("_or_") else {
        return false;
    };
    let is_list = |value: &TemplateValue| matches!(value, TemplateValue::Array(_));
    let is_step = |key: &String| key == "class" || COMPAT_STEP_KEYWORDS.contains(&key.as_str());
    let mut single = true;
    for steps in choices {
        let one = match &*steps {
            TemplateValue::Array(items) if items.iter().any(is_list) => {
                // Its branches, which are one or several.
                single &= items.len() == 1;
                continue;
            }
            TemplateValue::Array(_) => steps.clone(),
            TemplateValue::Object(fields) if !fields.keys().any(is_step) => {
                single &= fields.len() == 1 && !fields.keys().any(|key| key.starts_with("by_"));
                continue;
            }
            step => TemplateValue::Array(vec![step.clone()]),
        };
        *steps = TemplateValue::Array(vec![one]);
    }
    single
}

/// Whether the lists have names, and are not a choice themselves.
fn is_named(steps: &TemplateValue) -> bool {
    matches!(steps, TemplateValue::Object(fields)
        if !COMPAT_GENERATOR_KEYWORDS.iter().any(|key| fields.contains_key(*key)))
}

/// The keyword of the first choice in a value.
fn choice(value: &TemplateValue) -> Option<&'static str> {
    match value {
        TemplateValue::Array(items) => items.iter().find_map(choice),
        TemplateValue::Object(fields) => {
            let mut keywords = COMPAT_GENERATOR_KEYWORDS.into_iter();
            let own = keywords.find(|key| fields.contains_key(*key));
            own.or_else(|| fields.values().find_map(choice))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// nirs4all 1.6 joined all the choices. A variant has one of them, so the merge would join
    /// nothing, and another model would answer without a word.
    #[test]
    fn a_merge_after_a_choice_of_one_branch_is_refused() {
        let kept = |branch: serde_json::Value, after: serde_json::Value| {
            let steps = json!([{"branch": branch}, after]);
            let mut steps: TemplateValue = serde_json::from_value(steps).unwrap();
            keep_branch_steps_together(&mut steps)
        };
        let merge = json!({"merge": "features"});
        for one in [json!(["SNV", "MSC"]), json!([["SNV", "D1"], ["MSC"]])] {
            let error = kept(json!({"_or_": one}), merge.clone()).unwrap_err();
            assert!(error.to_string().contains("joins nothing"), "{error}");
            kept(json!({"_or_": one}), json!({"model": "Ridge"})).unwrap();
        }
        // Each choice has two branches to join.
        let several = json!({"_or_": [[["SNV"], ["MSC"]], {"a": ["SNV"], "b": ["D1"]}]});
        kept(several, merge).unwrap();
    }
}
