//! Parts of a template that are valid and change nothing.

use super::{equivalent, Object, Value, KEYWORDS};

/// One text for each generator with a member of `_mutex_`, `_requires_` or `_exclude_` that
/// matches none of its choices: that constraint removes nothing. A generator with a computed
/// choice, such as a nested `_range_`, is not examined.
pub fn unmatched_constraint_members(template: &Value) -> Vec<String> {
    let mut warnings = Vec::new();
    visit(template, &mut warnings);
    warnings
}

fn visit(value: &Value, warnings: &mut Vec<String>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| visit(item, warnings)),
        Value::Object(node) => {
            node.values().for_each(|item| visit(item, warnings));
            warnings.extend(unmatched(node));
        }
        _ => {}
    }
}

fn unmatched(node: &Object) -> Option<String> {
    let options = node.get("_or_").or_else(|| node.get("_cartesian_"))?;
    let mut choices = Vec::new();
    if !list_choices(options, &mut choices) {
        return None;
    }
    let mut members = Vec::new();
    for keyword in ["_mutex_", "_requires_", "_exclude_"] {
        let groups = node.get(keyword).and_then(Value::as_array);
        for (i, group) in groups.into_iter().flatten().enumerate() {
            for (j, member) in group.as_array().into_iter().flatten().enumerate() {
                if !contains(&choices, member) {
                    let member = shown(member);
                    members.push(format!("{keyword}[{i}][{j}]: '{member}' not in choices"));
                }
            }
        }
    }
    if members.is_empty() {
        return None;
    }
    let mut possible: Vec<&Value> = Vec::new();
    for choice in choices {
        if !contains(&possible, choice) {
            possible.push(choice);
        }
    }
    let possible = possible.into_iter().map(shown).collect::<Vec<_>>();
    Some(format!(
        "Constraint members without effect, because they match no choice of the generator: {}. Possible members: {}.",
        members.join("; "),
        possible.join(", ")
    ))
}

/// Add every value that a constraint can name. False if a choice is itself computed.
fn list_choices<'a>(options: &'a Value, choices: &mut Vec<&'a Value>) -> bool {
    options.as_array().is_some_and(|options| {
        options.iter().all(|option| {
            if let Some(nested) = option.as_object().and_then(|node| node.get("_or_")) {
                return list_choices(nested, choices);
            }
            choices.push(option);
            choices.extend(option.as_array().into_iter().flatten());
            !has_generator(option)
        })
    })
}

fn has_generator(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(has_generator),
        Value::Object(node) => node
            .iter()
            .any(|(key, item)| KEYWORDS.contains(&key.as_str()) || has_generator(item)),
        _ => false,
    }
}

fn contains(choices: &[&Value], member: &Value) -> bool {
    choices
        .iter()
        .any(|choice| equivalent(choice, member, None))
}

fn shown(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        _ => serde_json::to_string(value).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warnings(template: &str) -> Vec<String> {
        unmatched_constraint_members(&serde_json::from_str(template).unwrap())
    }

    #[test]
    fn a_member_that_matches_no_choice_is_named_with_the_possible_ones() {
        let found = warnings(
            r#"[{"_or_":["SNV",{"class":"SG","w":5},"SNV"],"pick":2,
                 "_mutex_":[["SNV","SVN"]],"_requires_":[[{"w":5.0,"class":"SG"},"MSC"]]}]"#,
        );
        assert_eq!(
            found,
            [
                "Constraint members without effect, because they match no choice of the generator: \
              _mutex_[0][1]: 'SVN' not in choices; _requires_[0][1]: 'MSC' not in choices. \
              Possible members: SNV, {\"class\":\"SG\",\"w\":5}."
            ]
        );
    }

    #[test]
    fn a_member_of_a_nested_choice_or_a_computed_choice_gives_no_warning() {
        for template in [
            r#"{"_or_":[{"_or_":["A","B"]},["C","D"]],"pick":2,"_exclude_":[["A","D"]]}"#,
            r#"{"_cartesian_":[{"_or_":["A","B"]},{"_or_":["C"]}],"_mutex_":[["B","C"]]}"#,
            r#"{"_or_":[{"n":{"_range_":[1,3]}},"A"],"pick":2,"_mutex_":[["A",{"n":2}]]}"#,
            r#"{"_or_":["A","B"],"pick":2}"#,
        ] {
            assert!(warnings(template).is_empty(), "{template}");
        }
    }
}
