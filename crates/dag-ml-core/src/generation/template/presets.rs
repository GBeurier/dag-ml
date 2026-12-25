//! `_preset_`: a named part of a template, replaced before the expansion.

use super::{Object, Result, Value};

const PRESET: &str = "_preset_";

/// Replace every `{"_preset_": name}` of `template` by the definition of that name. The keys
/// beside `_preset_` win over those of the definition. A definition may use other presets.
pub fn resolve_presets(template: &Value, presets: &Value) -> Result<Value> {
    let presets = presets
        .as_object()
        .ok_or_else(|| format!("presets must be a mapping, got {}", presets.kind()))?;
    resolve(template, presets, &mut Vec::new())
}

fn resolve<'a>(value: &'a Value, presets: &'a Object, open: &mut Vec<&'a str>) -> Result<Value> {
    let fields = match value {
        Value::Array(items) => {
            let items = items.iter().map(|item| resolve(item, presets, open));
            return Ok(Value::Array(items.collect::<Result<_>>()?));
        }
        Value::Object(fields) => fields,
        _ => return Ok(value.clone()),
    };
    let siblings = fields
        .iter()
        .filter(|(key, _)| *key != PRESET)
        .map(|(key, item)| Ok((key.clone(), resolve(item, presets, open)?)))
        .collect::<Result<Object>>()?;
    let Some(name) = fields.get(PRESET) else {
        return Ok(Value::Object(siblings));
    };
    let name = name
        .as_str()
        .ok_or_else(|| format!("{PRESET} must be a string, got {}", name.kind()))?;
    if open.contains(&name) {
        return Err(format!("Circular preset reference detected: {name}"));
    }
    let definition = presets.get(name).ok_or_else(|| {
        let known = presets.keys().map(String::as_str).collect::<Vec<_>>();
        format!("Preset '{name}' not found. Available: {}", known.join(", "))
    })?;
    open.push(name);
    let resolved = resolve(definition, presets, open)?;
    open.pop();
    match resolved {
        Value::Object(mut fields) => {
            fields.extend(siblings);
            Ok(Value::Object(fields))
        }
        other if siblings.is_empty() => Ok(other),
        _ => Err("Preset siblings require a mapping preset".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRESETS: &str = r#"{
        "components": {"_range_": [2, 4]},
        "pls": {"class": "PLS", "params": {"n": {"_preset_": "components"}, "scale": true}},
        "wide": {"_preset_": "pls", "tol": 1},
        "sizes": [1, 2],
        "loop": [{"_preset_": "pool"}], "pool": {"x": {"_preset_": "loop"}}
    }"#;

    fn resolved(template: &str) -> Result<String> {
        let read = |text: &str| serde_json::from_str::<Value>(text).unwrap();
        let value = resolve_presets(&read(template), &read(PRESETS))?;
        Ok(serde_json::to_string(&value).unwrap())
    }

    #[test]
    fn a_name_becomes_its_definition_at_every_depth() {
        assert_eq!(
            resolved(r#"[{"_preset_":"components"}]"#).unwrap(),
            r#"[{"_range_":[2,4]}]"#
        );
        assert_eq!(
            resolved(r#"{"model":{"_preset_":"pls"}}"#).unwrap(),
            r#"{"model":{"class":"PLS","params":{"n":{"_range_":[2,4]},"scale":true}}}"#
        );
    }

    #[test]
    fn the_keys_beside_a_preset_win() {
        assert_eq!(
            resolved(r#"{"_preset_":"wide","params":{"n":{"_preset_":"components"}},"z":0}"#)
                .unwrap(),
            r#"{"class":"PLS","params":{"n":{"_range_":[2,4]}},"tol":1,"z":0}"#
        );
    }

    #[test]
    fn a_reference_that_has_no_value_is_refused() {
        for (template, message) in [
            (
                r#"{"_preset_":"pl"}"#,
                "Preset 'pl' not found. Available: components, pls",
            ),
            (r#"{"_preset_":3}"#, "_preset_ must be a string, got int"),
            (
                r#"{"_preset_":"loop"}"#,
                "Circular preset reference detected: loop",
            ),
            (
                r#"{"_preset_":"loop","z":0}"#,
                "Circular preset reference detected: loop",
            ),
        ] {
            let error = resolved(template).unwrap_err();
            assert!(error.starts_with(message), "{error}");
        }
        assert_eq!(
            resolved(r#"{"_preset_":"sizes","z":0}"#).unwrap_err(),
            "Preset siblings require a mapping preset"
        );
    }
}
