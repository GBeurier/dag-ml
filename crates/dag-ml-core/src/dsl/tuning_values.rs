//! The values of one searched parameter, in each form that a recipe can write.

use super::training_request::whole_numbers;
use super::tuning::{DslTuningRange, DslTuningRangeKind};
use super::*;

use crate::hpo::{HpoCategory, HpoParameter};

type Fields = serde_json::Map<String, serde_json::Value>;

/// The values that a search tries for one parameter. They are always written back
/// as a list, or as an object with `type`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "serde_json::Value", into = "serde_json::Value")]
pub struct DslTuningValues {
    pub domain: DslTuningDomain,
    /// Absent: each trial has the parameter.
    pub when: Option<DslTuningCondition>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DslTuningDomain {
    Choices {
        /// Absent: a condition names a choice by its value.
        names: Option<Vec<String>>,
        values: Vec<serde_json::Value>,
    },
    Range(DslTuningRange),
    /// Several values of the range, from the lowest to the highest.
    SortedTuple {
        /// The fewest and the most values.
        length: (u32, u32),
        range: DslTuningRange,
    },
}

/// A parameter that only some choices of another parameter use.
#[derive(Clone, Debug, PartialEq)]
pub struct DslTuningCondition {
    /// The other parameter, as `space` names it.
    pub parameter: String,
    pub choices: Vec<serde_json::Value>,
    /// False for `when_not`.
    pub active: bool,
}

fn one_of(words: &[&str]) -> String {
    let words = words.iter().map(|word| format!("`{word}`"));
    words.collect::<Vec<_>>().join(" or ")
}

/// Take the one field of `fields` that has one of these names.
fn take(
    fields: &mut Fields,
    names: &[&str],
) -> std::result::Result<Option<serde_json::Value>, String> {
    let mut found = names.iter().filter_map(|name| fields.remove(*name));
    match (found.next(), found.next()) {
        (_, Some(_)) => Err(format!("write one of {}", one_of(names))),
        (value, None) => Ok(value),
    }
}

fn take_number(fields: &mut Fields, names: &[&str]) -> std::result::Result<Option<f64>, String> {
    let value = take(fields, names)?;
    let number = value.map(|value| {
        let number = value.as_f64();
        number.ok_or_else(|| format!("{} takes a number, not {value}", one_of(names)))
    });
    number.transpose()
}

/// The type and the scale that a word such as `float_log` names.
fn range_word(word: &str) -> Option<(DslTuningRangeKind, bool)> {
    Some(match word {
        "int" => (DslTuningRangeKind::Int, false),
        "float" => (DslTuningRangeKind::Float, false),
        "int_log" | "log_int" => (DslTuningRangeKind::Int, true),
        "float_log" | "log_float" => (DslTuningRangeKind::Float, true),
        _ => return None,
    })
}

fn read_range(
    fields: &mut Fields,
    kind: DslTuningRangeKind,
    log: bool,
) -> std::result::Result<DslTuningRange, String> {
    let log = match fields.remove("log") {
        None => log,
        Some(log) => log
            .as_bool()
            .ok_or_else(|| "`log` takes true or false".to_string())?,
    };
    let low = take_number(fields, &["low", "min"])?;
    let high = take_number(fields, &["high", "max"])?;
    let (Some(low), Some(high)) = (low, high) else {
        return Err("a range needs `low` and `high`".into());
    };
    Ok(DslTuningRange {
        kind,
        low,
        high,
        step: take_number(fields, &["step"])?,
        log,
    })
}

fn read_length(value: Option<serde_json::Value>) -> std::result::Result<(u32, u32), String> {
    let refused = || "`length` takes a whole number, or `[\"int\", low, high]`".to_string();
    let value = value.ok_or_else(refused)?;
    let whole = |value: f64| match value.fract() == 0.0 && (1.0..=1e6).contains(&value) {
        true => Ok(value as u32),
        false => Err(refused()),
    };
    if let Some(length) = value.as_f64() {
        return whole(length).map(|length| (length, length));
    }
    match DslTuningValues::try_from(value)?.domain {
        DslTuningDomain::Range(range) if range.low <= range.high => {
            Ok((whole(range.low)?, whole(range.high)?))
        }
        _ => Err(refused()),
    }
}

/// A tuple is a sequence of choices except at the position of a range.
fn sequence(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(fields) = value.as_object_mut().filter(|fields| fields.len() == 1) {
        if let Some(items) = fields.get_mut("tuple").filter(|items| items.is_array()) {
            return items.take();
        }
    }
    value
}

fn read_condition(fields: &mut Fields) -> std::result::Result<Option<DslTuningCondition>, String> {
    let (when, when_not) = (fields.remove("when"), fields.remove("when_not"));
    let (word, active, condition) = match (when, when_not) {
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => return Err("write one of `when` or `when_not`".into()),
        (Some(condition), None) => ("when", true, condition),
        (None, Some(condition)) => ("when_not", false, condition),
    };
    let one = match condition {
        serde_json::Value::Object(fields) if fields.len() == 1 => fields.into_iter().next(),
        _ => None,
    };
    let (parameter, choices) =
        one.ok_or_else(|| format!("`{word}` takes one parameter and its choices"))?;
    let choices = match sequence(choices) {
        serde_json::Value::Array(choices) => choices,
        choice => vec![choice],
    };
    if choices.is_empty() {
        return Err(format!("`{word}` names no choice of `{parameter}`"));
    }
    Ok(Some(DslTuningCondition {
        parameter,
        choices,
        active,
    }))
}

impl From<Vec<serde_json::Value>> for DslTuningValues {
    fn from(values: Vec<serde_json::Value>) -> Self {
        let domain = DslTuningDomain::Choices {
            names: None,
            values,
        };
        Self { domain, when: None }
    }
}

impl TryFrom<serde_json::Value> for DslTuningValues {
    type Error = String;

    fn try_from(value: serde_json::Value) -> std::result::Result<Self, String> {
        // A host can distinguish a tuple from a list of choices. Only a numeric
        // pair in a search position (including a tuple length) denotes a range.
        let tuple = value.get("tuple").is_some();
        let value = sequence(value);
        let mut fields = match value {
            serde_json::Value::Array(mut items) => {
                if tuple && items.len() == 2 && items.iter().all(serde_json::Value::is_number) {
                    let whole = items.iter().all(|v| !v.is_f64());
                    items.insert(0, if whole { "int" } else { "float" }.into());
                }
                let word = items.first().and_then(serde_json::Value::as_str);
                let numbers = items.iter().skip(1).all(serde_json::Value::is_number);
                if matches!(items.len(), 3 | 4)
                    && numbers
                    && word.and_then(range_word).is_some()
                {
                    let names = ["type", "low", "high", "step"].map(String::from);
                    names.into_iter().zip(items).collect::<Fields>()
                } else if word.and_then(range_word).is_some()
                    && items.iter().any(serde_json::Value::is_number)
                {
                    let items = serde_json::Value::Array(items);
                    return Err(format!(
                        "a range has two numbers, and three for `int` with a step, not {items}: write {{type, low, high}}, \
                         with the type `int_log` or `float_log` for a logarithmic one"
                    ));
                } else {
                    if matches!(word, Some("categorical" | "bool")) && items.len() == 2 {
                        items[1] = sequence(items[1].take());
                        if let serde_json::Value::Array(choices) = &mut items[1] {
                            return Ok(std::mem::take(choices).into());
                        }
                    }
                    return Ok(items.into());
                }
            }
            serde_json::Value::Object(fields) => fields,
            value => return Err(format!(
                "a search takes a list of values, `[\"float\", low, high]`, `[\"int\", low, high, step]` or {{type, low, high}}, not {value}"
            )),
        };
        let kind = fields.remove("type");
        let kind = kind
            .as_ref()
            .map_or(Some("categorical"), |kind| kind.as_str());
        let when = read_condition(&mut fields)?;
        let domain = match kind.and_then(range_word) {
            Some((kind, log)) => DslTuningDomain::Range(read_range(&mut fields, kind, log)?),
            None if kind == Some("categorical") => {
                match take(&mut fields, &["choices", "values", "options"])?.map(sequence) {
                    Some(serde_json::Value::Array(values)) => DslTuningDomain::Choices {
                        names: None,
                        values,
                    },
                    // The order of a JSON object has no meaning, and the order of the choices has one.
                    Some(serde_json::Value::Object(options)) => {
                        let options = options.into_iter().collect::<BTreeMap<_, _>>();
                        let (names, values) = options.into_iter().unzip();
                        DslTuningDomain::Choices {
                            names: Some(names),
                            values,
                        }
                    }
                    _ => return Err(
                        "`categorical` needs a list of `choices`, or `options` with their names"
                            .into(),
                    ),
                }
            }
            None if kind == Some("sorted_tuple") => {
                let element = fields.remove("element_type").unwrap_or("float".into());
                let Some((kind, false)) = element.as_str().and_then(range_word) else {
                    return Err("`element_type` is `int` or `float`".into());
                };
                DslTuningDomain::SortedTuple {
                    length: read_length(fields.remove("length"))?,
                    range: read_range(&mut fields, kind, false)?,
                }
            }
            None => return Err(
                "`type` is `int`, `int_log`, `float`, `float_log`, `categorical` or `sorted_tuple`"
                    .into(),
            ),
        };
        match fields.keys().next() {
            None => Ok(Self { domain, when }),
            Some(key) => Err(format!("`{key}` has no use here")),
        }
    }
}

impl From<DslTuningValues> for serde_json::Value {
    fn from(values: DslTuningValues) -> Self {
        let write = |range: &DslTuningRange| match serde_json::to_value(range) {
            Ok(serde_json::Value::Object(fields)) => fields,
            _ => unreachable!("a range is an object"),
        };
        let mut fields = match values.domain {
            DslTuningDomain::Choices {
                names: None,
                values: choices,
            } if values.when.is_none() => return choices.into(),
            DslTuningDomain::Choices { names, values } => {
                let choices = match names {
                    None => ("choices", values.into()),
                    Some(names) => ("options", names.into_iter().zip(values).collect()),
                };
                let kind = ("type", "categorical".into());
                [kind, choices]
                    .map(|(key, value)| (key.to_string(), value))
                    .into_iter()
                    .collect()
            }
            DslTuningDomain::Range(range) => write(&range),
            DslTuningDomain::SortedTuple { length, range } => {
                let mut fields = write(&range);
                let element = fields.insert("type".into(), "sorted_tuple".into());
                fields.insert(
                    "element_type".into(),
                    element.expect("the type of the range"),
                );
                let length = match length {
                    (low, high) if low == high => low.into(),
                    (low, high) => serde_json::json!(["int", low, high]),
                };
                fields.insert("length".into(), length);
                fields
            }
        };
        if let Some(when) = values.when {
            let word = if when.active { "when" } else { "when_not" };
            let condition = Fields::from_iter([(when.parameter, when.choices.into())]);
            fields.insert(word.into(), condition.into());
        }
        fields.into()
    }
}

/// The text that names a value to an optimiser and in a condition.
fn label(value: &serde_json::Value) -> String {
    match whole_numbers(value.clone()) {
        serde_json::Value::String(text) => text,
        value => value.to_string(),
    }
}

impl DslTuningValues {
    /// The choices, or None for a range.
    pub fn choices(&self) -> Option<&[serde_json::Value]> {
        match &self.domain {
            DslTuningDomain::Choices { values, .. } => Some(values),
            _ => None,
        }
    }

    /// The place of `value` in the choices. `8` is `8.0` when there is no other `8`.
    pub fn position(&self, value: &serde_json::Value) -> Option<usize> {
        let mut choices = self.choices()?.iter();
        let same = choices.clone().position(|choice| choice == value);
        same.or_else(|| choices.position(|choice| label(choice) == label(value)))
    }

    /// The names of the choices, in their order. Empty for a range. `1` and `1.0` differ
    /// for some operators: a list with both has both names.
    pub fn labels(&self) -> Vec<String> {
        match &self.domain {
            DslTuningDomain::Choices {
                names: Some(names), ..
            } => names.clone(),
            DslTuningDomain::Choices { values, .. } => {
                let labels = values.iter().map(label).collect::<Vec<_>>();
                match labels.iter().collect::<BTreeSet<_>>().len() == labels.len() {
                    true => labels,
                    false => {
                        let written = |value: &serde_json::Value| match value.as_str() {
                            Some(text) => text.to_string(),
                            None => value.to_string(),
                        };
                        values.iter().map(written).collect()
                    }
                }
            }
            _ => Vec::new(),
        }
    }

    /// The labels of `parent` that make this parameter active.
    pub fn active_labels(&self, parent: &Self) -> std::result::Result<Vec<String>, String> {
        let Some(when) = &self.when else {
            return Ok(parent.labels());
        };
        let labels = parent.labels();
        let mut named = BTreeSet::new();
        for choice in &when.choices {
            let place = match &parent.domain {
                DslTuningDomain::Choices {
                    names: Some(names), ..
                } => names.iter().position(|name| *name == label(choice)),
                _ => parent.position(choice),
            };
            let missing = || format!("`{}` has no choice {choice}", when.parameter);
            named.insert(place.ok_or_else(missing)?);
        }
        let labels = labels.into_iter().enumerate();
        let active = labels.filter(|(place, _)| named.contains(place) == when.active);
        Ok(active.map(|(_, name)| name).collect())
    }

    /// The parameter of the Methods optimiser. `named`: a condition names the choices.
    pub(super) fn parameter(
        &self,
        name: String,
        named: bool,
    ) -> std::result::Result<HpoParameter, String> {
        let whole = |value: f64| match value.fract() == 0.0 {
            true => Ok(value as i64),
            false => Err("a range of type `int` takes whole numbers".to_string()),
        };
        Ok(match &self.domain {
            DslTuningDomain::Choices { names, values } => {
                let numbers = values.iter().map(serde_json::Value::as_f64);
                let numbers = numbers.collect::<Option<Vec<_>>>();
                let distinct = |numbers: &Vec<f64>| {
                    let bits = numbers.iter().map(|number| number.to_bits());
                    bits.collect::<BTreeSet<_>>().len() == numbers.len()
                };
                let numbers =
                    numbers.filter(|numbers| !named && names.is_none() && distinct(numbers));
                let values = match numbers {
                    Some(numbers) => numbers.into_iter().map(HpoCategory::Float).collect(),
                    None => self.labels().into_iter().map(HpoCategory::String).collect(),
                };
                HpoParameter::Categorical { name, values }
            }
            DslTuningDomain::Range(range) => match range.kind {
                DslTuningRangeKind::Float => HpoParameter::Float {
                    name,
                    low: range.low,
                    high: range.high,
                    step: range.step.unwrap_or(0.0),
                    log: range.log,
                },
                DslTuningRangeKind::Int => HpoParameter::Int {
                    name,
                    low: whole(range.low)?,
                    high: whole(range.high)?,
                    step: whole(range.step.unwrap_or(1.0))?,
                    log: range.log,
                },
            },
            DslTuningDomain::SortedTuple { length, range } => {
                if length.0 != length.1 {
                    return Err("`n4m` takes a tuple of one length; write a number in `length`, or use `engine: optuna`".into());
                }
                if range.step.is_some() || range.log {
                    return Err("`n4m` draws a tuple without `step` and without `log`; remove them, or use `engine: optuna`".into());
                }
                let integer = range.kind == DslTuningRangeKind::Int;
                if integer {
                    whole(range.low).and(whole(range.high))?;
                }
                HpoParameter::SortedTuple {
                    name,
                    length: length.0 as i32,
                    low: range.low,
                    high: range.high,
                    integer,
                }
            }
        })
    }

    /// Each value of a grid, in order. A range needs steps, as a grid cannot try
    /// every value between two numbers.
    pub fn grid(&self) -> std::result::Result<Vec<serde_json::Value>, String> {
        let range = match &self.domain {
            DslTuningDomain::Choices { values, .. } => return Ok(values.clone()),
            DslTuningDomain::Range(range) if !range.log => range,
            _ => return Err("a grid takes a list of values or a range with steps".into()),
        };
        let integer = range.kind == DslTuningRangeKind::Int;
        let step = range.step.or(integer.then_some(1.0));
        let step =
            step.ok_or("a grid needs the `step` of a range of type `float`, or a list of values")?;
        // The last value can miss `high` by the rounding of the step.
        let count = ((range.high - range.low) / step + 1e-9).floor() + 1.0;
        if count > MAX_GRID as f64 {
            return Err(format!("a grid takes at most {MAX_GRID} values"));
        }
        let values = (0..count as u32).map(|index| range.low + f64::from(index) * step);
        Ok(values
            .map(|value| match integer {
                true => serde_json::json!(value as i64),
                false => serde_json::json!(value),
            })
            .collect())
    }
}

/// The most points of a grid.
pub const MAX_GRID: usize = 100_000;

#[test]
fn a_pair_of_numbers_is_a_range_only_in_a_tuple() {
    use serde_json::json;
    let read = |value| DslTuningValues::try_from(value).unwrap();
    assert_eq!(read(json!({"tuple":[1,6]})), read(json!(["int", 1, 6])));
    assert_eq!(
        read(json!({"tuple":[0.5,2]})),
        read(json!(["float", 0.5, 2]))
    );
    assert_eq!(
        read(json!({"tuple":[true,false]})),
        read(json!([true, false]))
    );
    assert_eq!(
        read(json!({"tuple":["int",1,6]})),
        read(json!(["int", 1, 6]))
    );
    assert_eq!(
        read(json!({"type":"categorical","choices":{"tuple":[1,6]}})),
        read(json!([1, 6]))
    );
    assert_eq!(
        read(json!({"tuple":["categorical",{"tuple":[1.0,6.0]}]})),
        read(json!([1.0, 6.0]))
    );
    assert_eq!(read(json!([1, 6])).grid().unwrap(), [json!(1), json!(6)]);
    let sorted = |length: serde_json::Value| {
        read(json!({"type":"sorted_tuple","length":length,"low":0.0,"high":1.0}))
    };
    assert_eq!(sorted(json!({"tuple":[2,4]})), sorted(json!(["int", 2, 4])));
}
