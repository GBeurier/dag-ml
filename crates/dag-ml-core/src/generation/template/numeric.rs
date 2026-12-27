//! Numeric generator keywords of the `ordered-python-v1` profile: `_range_`, `_log_range_` and
//! `_sample_`.
//!
//! Values, numeric types and draw order follow the Python SDK. Integer ranges stay integers; every
//! other computed value is a float rounded to 12 significant digits. That rounding also absorbs the
//! last-bit differences of the target's `ln`, `exp`, `pow`, `sin` and `cos`, except when a result
//! falls next to a rounding boundary.
//!
//! Sequences are addressed by index, so a capped selection never builds the full sequence. The only
//! length limit is that of a Python list, `isize::MAX`. Results that are not finite are refused
//! because JSON cannot carry them.

use serde_json::Number;

use super::{Object, TemplateValue as Value};
use crate::generation::python_random::PythonRandom;

/// Keep ranges addressable even when the full vector would not fit in memory.
/// Sample draws are sequential, in contrast to index sampling over a range.
pub(super) fn build(
    keyword: &str,
    spec: &Value,
    seed: u64,
    count: Option<usize>,
) -> Result<super::Plan, String> {
    let plan = Plan::parse(keyword, spec)?;
    let emitted = plan.emitted(count);
    match plan.source {
        Source::Sequence(sequence) => {
            let range =
                super::Plan::new(plan.len, move |index| Ok((sequence.at(index)?, Vec::new())));
            if emitted < plan.len {
                Ok(range.select(PythonRandom::new(seed).sample_indices(plan.len, emitted)))
            } else {
                Ok(range)
            }
        }
        Source::Random(distribution) => {
            let mut values = Vec::new();
            values
                .try_reserve_exact(emitted)
                .map_err(|_| format!("Cannot allocate {emitted} values for {keyword}"))?;
            let mut rng = PythonRandom::new(seed);
            for _ in 0..emitted {
                values.push(distribution.draw(&mut rng)?);
            }
            Ok(super::Plan::values(values))
        }
    }
}

pub(super) fn size(keyword: &str, spec: &Value, count: Option<usize>) -> Result<usize, String> {
    Ok(Plan::parse(keyword, spec)?.emitted(count))
}

/// Validated specification with its length before the `count` cap.
struct Plan<'a> {
    source: Source<'a>,
    len: usize,
}

enum Source<'a> {
    Sequence(Sequence),
    Random(Distribution<'a>),
}

impl<'a> Plan<'a> {
    fn parse(keyword: &str, spec: &'a Value) -> Result<Self, String> {
        match keyword {
            "_range_" => parse_range(spec),
            "_log_range_" => parse_log_range(spec),
            "_sample_" => parse_sample(spec),
            _ => Err(format!("Unsupported numeric generator keyword: {keyword}")),
        }
    }

    fn sequence(sequence: Sequence, len: usize) -> Self {
        Self {
            source: Source::Sequence(sequence),
            len,
        }
    }

    fn emitted(&self, count: Option<usize>) -> usize {
        match count {
            Some(limit) if limit > 0 => self.len.min(limit),
            _ => self.len,
        }
    }
}

/// Python number. Integers are wider than JSON's so that their arithmetic stays exact.
#[derive(Clone, Copy)]
enum Num {
    Int(i128),
    Float(f64),
}

impl Num {
    /// Python booleans are integers.
    fn parse(value: &Value) -> Option<Self> {
        match value {
            Value::Bool(flag) => Some(Self::Int(i128::from(*flag))),
            Value::Number(number) => number
                .as_i64()
                .map(i128::from)
                .or_else(|| number.as_u64().map(i128::from))
                .map(Self::Int)
                .or_else(|| number.as_f64().map(Self::Float)),
            _ => None,
        }
    }

    fn to_f64(self) -> f64 {
        match self {
            Self::Int(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    fn minus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Int(left), Self::Int(right)) => Self::Int(left - right),
            _ => Self::Float(self.to_f64() - other.to_f64()),
        }
    }

    /// `self + index * step`. Integers cannot overflow: `index` is below 2^63 and JSON integers
    /// are within 2^64.
    fn advanced(self, index: usize, step: Self) -> Self {
        let offset = match step {
            Self::Int(step) => Self::Int(index as i128 * step),
            Self::Float(step) => Self::Float(index as f64 * step),
        };
        match (self, offset) {
            (Self::Int(start), Self::Int(offset)) => Self::Int(start + offset),
            _ => Self::Float(self.to_f64() + offset.to_f64()),
        }
    }
}

/// Values addressable by index.
enum Sequence {
    IntRange {
        start: i128,
        step: i128,
    },
    FloatRange {
        start: Num,
        step: Num,
    },
    /// A log range of one value keeps its unrounded start.
    Single(f64),
    LogRange {
        log_start: f64,
        step: f64,
        base: f64,
    },
}

impl Sequence {
    fn at(&self, index: usize) -> Result<Value, String> {
        match *self {
            Self::IntRange { start, step } => integer(start + index as i128 * step),
            Self::FloatRange { start, step } => rounded(start.advanced(index, step).to_f64()),
            Self::Single(value) => float(value),
            Self::LogRange {
                log_start,
                step,
                base,
            } => rounded(base.powf(log_start + index as f64 * step)),
        }
    }
}

/// Values drawn one at a time from the seeded stream.
enum Distribution<'a> {
    Uniform {
        low: f64,
        width: f64,
    },
    LogUniform {
        log_low: f64,
        log_high: f64,
    },
    Normal {
        mean: f64,
        std: f64,
    },
    /// Never empty when a value is drawn: an empty choice has length zero.
    Choice(&'a [Value]),
}

impl Distribution<'_> {
    fn draw(&self, rng: &mut PythonRandom) -> Result<Value, String> {
        match *self {
            Self::Uniform { low, width } => rounded(low + width * rng.random()),
            Self::LogUniform { log_low, log_high } => rounded(rng.uniform(log_low, log_high).exp()),
            Self::Normal { mean, std } => rounded(rng.gauss(mean, std)),
            Self::Choice(values) => Ok(values[rng.below(values.len())].clone()),
        }
    }
}

fn parse_range(spec: &Value) -> Result<Plan<'_>, String> {
    const LABEL: &str = "Range";
    let element =
        |value| Num::parse(value).ok_or_else(|| "Range array elements must be numeric".to_string());
    let (start, end, step) = if let Some(items) = spec.as_array() {
        match items {
            [start, end] => (element(start)?, element(end)?, Num::Int(1)),
            [start, end, step] => (element(start)?, element(end)?, element(step)?),
            _ => return Err("Range array must be [from, to] or [from, to, step]".to_string()),
        }
    } else if let Some(fields) = spec.as_object() {
        let numbers = (
            required_number(fields, "from", LABEL)?,
            required_number(fields, "to", LABEL)?,
            number_or(fields, "step", Num::Int(1), LABEL)?,
        );
        refuse_other_keys(fields, &["from", "to", "step"], LABEL)?;
        numbers
    } else {
        return Err("Range specification must be array [from, to, step] or \
                    dict {'from': start, 'to': end, 'step': step}"
            .to_string());
    };
    if step.to_f64() == 0.0 {
        return Err("Range step must not be zero".to_string());
    }

    // The end is inclusive in both cases.
    if let (Num::Int(start), Num::Int(end), Num::Int(step)) = (start, end, step) {
        let span = if step > 0 { end - start } else { start - end };
        let len = if span < 0 { 0 } else { span / step.abs() + 1 };
        return Ok(Plan::sequence(
            Sequence::IntRange { start, step },
            addressable(len, LABEL)?,
        ));
    }
    let last = (end.minus(start).to_f64() / step.to_f64() + 1e-9).floor();
    if !last.is_finite() {
        return Err("Range length is not finite".to_string());
    }
    // The cast saturates far above the addressable limit.
    let len = if last < 0.0 {
        0
    } else {
        (last as i128).saturating_add(1)
    };
    Ok(Plan::sequence(
        Sequence::FloatRange { start, step },
        addressable(len, LABEL)?,
    ))
}

fn parse_log_range(spec: &Value) -> Result<Plan<'_>, String> {
    const LABEL: &str = "Log range";
    let (start, end, num, base) = if let Some(items) = spec.as_array() {
        let [start, end, num] = items else {
            return Err("Log range array must be [from, to, num]".to_string());
        };
        let element = |value| {
            Num::parse(value).ok_or_else(|| "Log range array elements must be numeric".to_string())
        };
        (element(start)?, element(end)?, element(num)?, Num::Int(10))
    } else if let Some(fields) = spec.as_object() {
        let numbers = (
            required_number(fields, "from", LABEL)?,
            required_number(fields, "to", LABEL)?,
            number_or(fields, "num", Num::Int(10), LABEL)?,
            number_or(fields, "base", Num::Int(10), LABEL)?,
        );
        refuse_other_keys(fields, &["from", "to", "num", "base"], LABEL)?;
        numbers
    } else {
        return Err("Log range specification must be array [from, to, num] or \
                    dict {'from': start, 'to': end, 'num': n}"
            .to_string());
    };
    let (start, end, base) = (start.to_f64(), end.to_f64(), base.to_f64());
    if start <= 0.0 || end <= 0.0 {
        return Err("Log range start and end must be positive".to_string());
    }
    if base <= 0.0 || base == 1.0 {
        return Err("Log range 'base' must be a positive number != 1".to_string());
    }
    let Num::Int(num) = num else {
        return Err("Log range 'num' must be a positive integer".to_string());
    };

    // Python expands a non-positive `num` to an empty list.
    let len = addressable(num.max(0), LABEL)?;
    if len <= 1 {
        return Ok(Plan::sequence(Sequence::Single(start), len));
    }
    let log_start = start.ln() / base.ln();
    let log_end = end.ln() / base.ln();
    Ok(Plan::sequence(
        Sequence::LogRange {
            log_start,
            step: (log_end - log_start) / (len - 1) as f64,
            base,
        },
        len,
    ))
}

fn parse_sample(spec: &Value) -> Result<Plan<'_>, String> {
    let fields = spec
        .as_object()
        .ok_or_else(|| format!("_sample_ must be a dict, got {}", spec.kind()))?;
    let distribution = match fields.get("distribution") {
        None => "uniform",
        Some(value) => value.as_str().ok_or_else(|| {
            format!(
                "_sample_ distribution must be a string, got {}",
                value.kind()
            )
        })?,
    };
    let num = match fields.get("num").map(Num::parse) {
        None => 10,
        Some(Some(Num::Int(num))) if num >= 0 => num,
        Some(_) => return Err("num must be a non-negative integer".to_string()),
    };
    let mut len = addressable(num, "Sample")?;

    let read: &[&str] = match distribution {
        "normal" | "gaussian" => &["distribution", "num", "mean", "std"],
        "choice" => &["distribution", "num", "values"],
        _ => &["distribution", "num", "from", "to"],
    };
    let label = distribution;
    let distribution = match distribution {
        "uniform" => {
            let low = number_or(fields, "from", Num::Int(0), distribution)?;
            let high = number_or(fields, "to", Num::Int(1), distribution)?;
            Distribution::Uniform {
                low: low.to_f64(),
                width: high.minus(low).to_f64(),
            }
        }
        "log_uniform" => {
            let low = number_or(fields, "from", Num::Float(0.001), distribution)?.to_f64();
            let high = number_or(fields, "to", Num::Int(1), distribution)?.to_f64();
            if low <= 0.0 || high <= 0.0 {
                return Err("Log-uniform requires positive from and to values".to_string());
            }
            Distribution::LogUniform {
                log_low: low.ln(),
                log_high: high.ln(),
            }
        }
        "normal" | "gaussian" => {
            let mean = number_or(fields, "mean", Num::Int(0), "normal")?.to_f64();
            let std = number_or(fields, "std", Num::Int(1), "normal")?.to_f64();
            if std < 0.0 {
                return Err("normal 'std' must be non-negative".to_string());
            }
            Distribution::Normal { mean, std }
        }
        "choice" => {
            let values: &[Value] = match fields.get("values") {
                None | Some(Value::Null) => &[],
                Some(values) => values
                    .as_array()
                    .ok_or_else(|| "choice 'values' must be a list".to_string())?,
            };
            if values.is_empty() {
                len = 0;
            }
            Distribution::Choice(values)
        }
        unknown => {
            return Err(format!(
                "Unknown distribution: {unknown}. Supported: \
                 {{'choice', 'gaussian', 'log_uniform', 'normal', 'uniform'}}"
            ))
        }
    };
    refuse_other_keys(fields, read, label)?;
    Ok(Plan {
        source: Source::Random(distribution),
        len,
    })
}

/// An unread key is a setting that the user believes in: `num` written `nun`.
fn refuse_other_keys(fields: &Object, read: &[&str], label: &str) -> Result<(), String> {
    match fields.keys().find(|key| !read.contains(&key.as_str())) {
        None => Ok(()),
        Some(key) => {
            let read = read.join("`, `");
            Err(format!("{label} does not read `{key}`; it takes `{read}`"))
        }
    }
}

fn required_number(fields: &Object, key: &str, label: &str) -> Result<Num, String> {
    let value = fields
        .get(key)
        .ok_or_else(|| format!("{label} dict missing required keys: {{'{key}'}}"))?;
    Num::parse(value).ok_or_else(|| format!("{label} '{key}' must be numeric"))
}

fn number_or(fields: &Object, key: &str, default: Num, label: &str) -> Result<Num, String> {
    match fields.get(key) {
        None => Ok(default),
        Some(value) => Num::parse(value).ok_or_else(|| format!("{label} '{key}' must be numeric")),
    }
}

/// Convert a non-negative length within the size limit of a Python list.
fn addressable(len: i128, label: &str) -> Result<usize, String> {
    usize::try_from(len)
        .ok()
        .filter(|len| *len <= isize::MAX as usize)
        .ok_or_else(|| format!("{label} has too many values: {len}"))
}

fn integer(value: i128) -> Result<Value, String> {
    i64::try_from(value)
        .map(|n| Value::Number(n.into()))
        .or_else(|_| u64::try_from(value).map(|n| Value::Number(n.into())))
        .map_err(|_| format!("Generated integer is out of range: {value}"))
}

/// Python's `float(f"{value:.12g}")`: one leading digit and eleven more.
fn rounded(value: f64) -> Result<Value, String> {
    format!("{value:.11e}")
        .parse::<f64>()
        .map_err(|_| format!("Generated value cannot be rounded: {value}"))
        .and_then(float)
}

fn float(value: f64) -> Result<Value, String> {
    Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| format!("Generated value is not finite: {value}"))
}

#[cfg(test)]
mod tests {
    //! Expected values were produced by CPython 3.11.14 with the SDK expressions.

    use serde_json::{json, Value as Json};

    use super::*;

    fn template(value: Json) -> Value {
        match value {
            Json::Null => Value::Null,
            Json::Bool(value) => Value::Bool(value),
            Json::Number(value) => Value::Number(value),
            Json::String(value) => Value::String(value),
            Json::Array(values) => Value::Array(values.into_iter().map(template).collect()),
            Json::Object(fields) => Value::Object(
                fields
                    .into_iter()
                    .map(|(key, value)| (key, template(value)))
                    .collect(),
            ),
        }
    }

    fn plain(value: Value) -> Json {
        match value {
            Value::Null => Json::Null,
            Value::Bool(value) => Json::Bool(value),
            Value::Number(value) => Json::Number(value),
            Value::String(value) => Json::String(value),
            Value::Array(values) => Json::Array(values.into_iter().map(plain).collect()),
            Value::Object(fields) => Json::Object(
                fields
                    .into_iter()
                    .map(|(key, value)| (key, plain(value)))
                    .collect(),
            ),
        }
    }

    /// Expand to plain JSON, which distinguishes integers from floats, and check the size.
    fn run(keyword: &str, spec: Json, seed: u64, count: Option<usize>) -> Result<Json, String> {
        let spec = template(spec);
        let plan = build(keyword, &spec, seed, count)?;
        let values = (0..plan.len)
            .map(|i| Ok(plan.at(i)?.0))
            .collect::<Result<Vec<_>, String>>()?;
        assert_eq!(size(keyword, &spec, count), Ok(values.len()));
        Ok(Json::Array(values.into_iter().map(plain).collect()))
    }

    fn assert_expands(keyword: &str, cases: Vec<(Json, Json)>) {
        for (spec, expected) in cases {
            let label = spec.to_string();
            assert_eq!(run(keyword, spec, 42, None), Ok(expected), "{label}");
        }
    }

    fn assert_refuses(keyword: &str, cases: Vec<(Json, &str)>) {
        for (spec, message) in cases {
            let label = spec.to_string();
            let error = run(keyword, spec.clone(), 42, None).unwrap_err();
            assert!(error.contains(message), "{label}: {error}");
            assert_eq!(size(keyword, &template(spec), None), Err(error), "{label}");
        }
    }

    #[test]
    fn range_matches_python_values_and_types() {
        assert_expands(
            "_range_",
            vec![
                (json!([1, 5]), json!([1, 2, 3, 4, 5])),
                (json!([0, 9, 2]), json!([0, 2, 4, 6, 8])),
                (json!([3, 0, -2]), json!([3, 1])),
                (json!([5, 1]), json!([])),
                (json!([1, 5, -1]), json!([])),
                (json!({"from": 2, "to": 4}), json!([2, 3, 4])),
                (json!([0, 1, 0.25]), json!([0.0, 0.25, 0.5, 0.75, 1.0])),
                (json!([0.1, 0.5, 0.1]), json!([0.1, 0.2, 0.3, 0.4, 0.5])),
                (json!([1, 0, -0.5]), json!([1.0, 0.5, 0.0])),
                (json!([0, 1.0]), json!([0.0, 1.0])),
                (json!([1, 0, 0.5]), json!([])),
                (
                    json!([u64::MAX - 1, u64::MAX]),
                    json!([u64::MAX - 1, u64::MAX]),
                ),
            ],
        );
    }

    #[test]
    fn float_rounding_resolves_ties_to_even() {
        assert_expands(
            "_range_",
            vec![(
                json!([1_000_000_000_005_u64, 1_000_000_000_025_u64, 10.0]),
                json!([
                    1_000_000_000_000.0,
                    1_000_000_000_020.0,
                    1_000_000_000_020.0
                ]),
            )],
        );
    }

    #[test]
    fn capped_sequences_match_python_samples() {
        let cases = [
            ("_range_", json!([1, 100]), 42, json!([82, 15, 4, 95, 36])),
            ("_range_", json!([10, -10, -5]), 7, json!([0, 5, -5])),
            (
                "_range_",
                json!([-5, 1_000_000_000_000_000_i64, 3]),
                42,
                json!([
                    188_024_727_301_330_i64,
                    413_583_124_526_848_i64,
                    235_654_846_678_165_i64
                ]),
            ),
            (
                "_range_",
                json!([0, 1_000_000_000, 0.001]),
                42,
                json!([123005401.501, 811856239.313, 267469214.295]),
            ),
            (
                "_log_range_",
                json!([0.001, 1, 20]),
                3,
                json!([0.012742749857, 0.695192796178, 0.483293023857]),
            ),
        ];
        for (keyword, spec, seed, expected) in cases {
            let count = expected.as_array().map(Vec::len);
            let label = spec.to_string();
            assert_eq!(run(keyword, spec, seed, count), Ok(expected), "{label}");
        }
    }

    #[test]
    fn caps_that_do_not_bind_keep_sequence_order() {
        for count in [None, Some(0), Some(3), Some(4)] {
            assert_eq!(
                run("_range_", json!([1, 3]), 42, count),
                Ok(json!([1, 2, 3]))
            );
        }
    }

    #[test]
    fn range_refuses_invalid_specs() {
        assert_refuses(
            "_range_",
            vec![
                (json!([1]), "Range array must be [from, to]"),
                (json!([1, "2"]), "Range array elements must be numeric"),
                (json!({"from": 1}), "missing required keys: {'to'}"),
                (
                    json!({"from": 1, "to": 5, "steps": 2}),
                    "Range does not read `steps`; it takes `from`, `to`, `step`",
                ),
                (
                    json!({"from": 1, "to": 2, "step": null}),
                    "Range 'step' must be numeric",
                ),
                (json!("1-5"), "Range specification must be array"),
                (json!([1, 5, 0]), "Range step must not be zero"),
                (json!([1, 5, 0.0]), "Range step must not be zero"),
                (json!([-1e308, 1e308]), "Range length is not finite"),
                (json!([0, 1e300]), "Range has too many values"),
                (json!([0, u64::MAX]), "Range has too many values"),
            ],
        );
    }

    #[test]
    fn log_range_matches_python() {
        assert_expands(
            "_log_range_",
            vec![
                (json!([0.001, 1, 4]), json!([0.001, 0.01, 0.1, 1.0])),
                (
                    json!([1, 100, 4]),
                    json!([1.0, 4.64158883361, 21.5443469003, 100.0]),
                ),
                (json!([100, 1, 3]), json!([100.0, 10.0, 1.0])),
                (
                    json!({"from": 1, "to": 256, "num": 5, "base": 2}),
                    json!([1.0, 4.0, 16.0, 64.0, 256.0]),
                ),
                (
                    json!({"from": 1, "to": 8, "num": 3, "base": 0.5}),
                    json!([1.0, 2.82842712475, 8.0]),
                ),
                (json!([0.12345678901234, 1, 1]), json!([0.12345678901234])),
                (json!([1, 10, 0]), json!([])),
            ],
        );
        let default_num = template(json!({"from": 1, "to": 10}));
        assert_eq!(size("_log_range_", &default_num, None), Ok(10));
    }

    #[test]
    fn log_range_refuses_invalid_specs() {
        assert_refuses(
            "_log_range_",
            vec![
                (json!([1, 10]), "Log range array must be [from, to, num]"),
                (json!([0, 10, 3]), "start and end must be positive"),
                (json!([1, 10, 3.0]), "'num' must be a positive integer"),
                (json!({"to": 10}), "missing required keys: {'from'}"),
                (
                    json!({"from": 1, "to": 10, "nun": 3}),
                    "Log range does not read `nun`",
                ),
                (
                    json!({"from": 1, "to": 10, "base": 1}),
                    "'base' must be a positive number != 1",
                ),
                (json!(null), "Log range specification must be array"),
            ],
        );
    }

    #[test]
    fn samples_match_python_draws() {
        assert_expands(
            "_sample_",
            vec![
                (
                    json!({"num": 3}),
                    json!([0.639426798458, 0.0250107552227, 0.275029318369]),
                ),
                (
                    json!({"distribution": "log_uniform", "num": 3}),
                    json!([0.0828476884093, 0.00118859052983, 0.00668479287039]),
                ),
                (
                    json!({"distribution": "normal", "num": 3}),
                    json!([-0.144090329578, -0.172903600332, -0.111315861568]),
                ),
                (
                    json!({"distribution": "gaussian", "mean": 10, "std": 2.5, "num": 3}),
                    json!([9.63977417606, 9.56774099917, 9.72171034608]),
                ),
                (
                    json!({"distribution": "choice", "values": ["a", 1, null, [2.0]], "num": 6}),
                    json!(["a", "a", null, 1, 1, 1]),
                ),
                (json!({"distribution": "choice", "values": []}), json!([])),
                (json!({"distribution": "choice"}), json!([])),
                (json!({"num": 0}), json!([])),
            ],
        );
        assert_eq!(
            run(
                "_sample_",
                json!({"from": 5, "to": -1.5, "num": 3}),
                5,
                None
            ),
            Ok(json!([0.951138983217, 0.178384569805, -0.168758176177]))
        );
        assert_eq!(size("_sample_", &template(json!({})), None), Ok(10));
    }

    #[test]
    fn sample_cap_keeps_the_first_draws() {
        let spec = json!({"num": isize::MAX});
        assert_eq!(
            run("_sample_", spec, 42, Some(2)),
            Ok(json!([0.639426798458, 0.0250107552227]))
        );
        assert_eq!(
            run("_sample_", json!({"num": 1}), 42, Some(5)),
            Ok(json!([0.639426798458]))
        );
    }

    #[test]
    fn sample_refuses_invalid_specs() {
        assert_refuses(
            "_sample_",
            vec![
                (json!([1]), "_sample_ must be a dict, got list"),
                (
                    json!({"distribution": "beta"}),
                    "Unknown distribution: beta. Supported: {'choice'",
                ),
                (json!({"distribution": 1}), "distribution must be a string"),
                (json!({"num": -1}), "num must be a non-negative integer"),
                (json!({"high": 3}), "uniform does not read `high`"),
                (
                    json!({"distribution": "normal", "from": 3}),
                    "normal does not read `from`; it takes `distribution`, `num`, `mean`, `std`",
                ),
                (json!({"num": 2.0}), "num must be a non-negative integer"),
                (json!({"from": "0"}), "uniform 'from' must be numeric"),
                (
                    json!({"distribution": "log_uniform", "from": 0}),
                    "Log-uniform requires positive from and to values",
                ),
                (
                    json!({"distribution": "gaussian", "std": -1}),
                    "normal 'std' must be non-negative",
                ),
                (
                    json!({"distribution": "choice", "values": "ab"}),
                    "choice 'values' must be a list",
                ),
            ],
        );
    }

    #[test]
    fn unrepresentable_requests_are_refused() {
        let overflow = json!({"from": -1e308, "to": 1e308});
        assert!(run("_sample_", overflow, 42, None)
            .unwrap_err()
            .contains("not finite"));
        // A huge range is valid for indexing. Materializing *all* variants
        // through a single page must fail before the first allocation.
        let spec = super::super::TemplateSpec {
            template: template(json!({"_range_":[1, isize::MAX]})),
            constraint_key: None,
            profile: super::super::ORDERED_PYTHON_V1.into(),
            seed: Some(42),
            entropy: 0,
        };
        let huge = super::super::OrderedTemplate::compile(spec).unwrap();
        assert_eq!(huge.len(), isize::MAX as usize);
        assert!(huge.page(0, None).unwrap_err().contains("Cannot allocate"));
        let last = huge.page(huge.len() - 1, None).unwrap();
        assert_eq!(
            plain(last.variants.into_iter().next().unwrap().value),
            json!(isize::MAX)
        );
        assert!(run("_grid_", json!([1, 2]), 42, None)
            .unwrap_err()
            .contains("_grid_"));
    }
}
