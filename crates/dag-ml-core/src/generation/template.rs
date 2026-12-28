//! Ordered templates for parameter search.
//!
//! The explicit profile fixes encounter order, the seed stream and choice
//! semantics independently of native grid lowering. The plan addresses a
//! variant by occurrence, so equal configurations stay distinguishable.
//! Object order is local to this format and never changes other JSON contracts.

mod numeric;
mod presets;
mod selection;
mod warnings;

use super::python_random::PythonRandom;
use indexmap::IndexMap;
pub use presets::resolve_presets;
use selection::Selection;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
pub use warnings::unmatched_constraint_members;

pub const ORDERED_PYTHON_V1: &str = "ordered-python-v1";
type Object = IndexMap<String, TemplateValue>;
type Value = TemplateValue;
type Result<T> = std::result::Result<T, String>;

/// Ordered JSON, including integer and floating parameter types.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TemplateValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Self>),
    Object(Object),
}

impl TemplateValue {
    fn as_object(&self) -> Option<&Object> {
        if let Self::Object(object) = self {
            Some(object)
        } else {
            None
        }
    }

    fn as_array(&self) -> Option<&[Self]> {
        if let Self::Array(array) = self {
            Some(array)
        } else {
            None
        }
    }

    fn as_str(&self) -> Option<&str> {
        if let Self::String(value) = self {
            Some(value)
        } else {
            None
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Null => "NoneType",
            Self::Bool(_) => "bool",
            Self::Number(number) if number.is_f64() => "float",
            Self::Number(_) => "int",
            Self::String(_) => "str",
            Self::Array(_) => "list",
            Self::Object(_) => "dict",
        }
    }

    fn integer(&self, field: &str) -> Result<u64> {
        if let Self::Number(number) = self {
            if let Some(value) = number.as_u64() {
                return Ok(value);
            }
        }
        Err(format!("{field} must be a non-negative integer"))
    }
}

/// A missing global seed restarts no shared stream. The caller supplies one
/// entropy value for replaying the independent unseeded nodes. An explicit
/// null node seed also requests an independent stream.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateSpec {
    pub profile: String,
    pub template: TemplateValue,
    /// Optional comparison value carried by a host object. This key is
    /// reserved by the caller in its own projection, never in ordinary JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint_key: Option<String>,
    pub seed: Option<u64>,
    pub entropy: u64,
}

#[derive(Debug, Serialize)]
pub struct TemplateVariant {
    pub index: usize,
    pub value: TemplateValue,
    pub choices: Vec<TemplateValue>,
}

#[derive(Debug, Serialize)]
pub struct TemplatePage {
    pub profile: &'static str,
    pub seed: Option<u64>,
    pub entropy: u64,
    pub fingerprint: String,
    pub total_count: usize,
    pub variants: Vec<TemplateVariant>,
}

/// Compiled immutable search space. Pagination never discards occurrences
/// outside the requested window when calculating the exact surviving count.
pub struct OrderedTemplate {
    root: Plan,
    fingerprint: String,
    seed: Option<u64>,
    entropy: u64,
    draws_unseeded: bool,
    reservoir_seed: u64,
}

impl OrderedTemplate {
    /// Validate the strict JSON boundary, then decode directly into ordered
    /// maps. Deserializing through serde_json::Value would sort the keys.
    pub fn from_ordered_json(json: &str) -> Result<Self> {
        crate::canonical::parse_typed_json(json).map_err(|error| error.to_string())?;
        let spec = serde_json::from_str(json).map_err(|error| error.to_string())?;
        Self::compile(spec)
    }

    /// Historical planning estimate. Counts potential combinations before
    /// constraint pruning. Execution and paging always use the exact count.
    pub fn estimate(template_json: &str, profile: &str) -> Result<usize> {
        Self::estimate_with(template_json, profile, false)
    }

    /// [`Self::estimate`] for the expansion of [`Self::compile_recipe`].
    pub fn estimate_recipe(template_json: &str, profile: &str) -> Result<usize> {
        Self::estimate_with(template_json, profile, true)
    }

    fn estimate_with(template_json: &str, profile: &str, recipe: bool) -> Result<usize> {
        if profile != ORDERED_PYTHON_V1 {
            return Err(format!("Unsupported generator profile: {profile}"));
        }
        crate::canonical::parse_typed_json(template_json).map_err(|error| error.to_string())?;
        let template = serde_json::from_str(template_json).map_err(|error| error.to_string())?;
        let mut compiler = Compiler {
            seed: Some(0),
            stream: PythonRandom::new(0),
            used_entropy: false,
            estimate: true,
            constraint_key: None,
            recipe,
        };
        Ok(compiler.compile(&template)?.len)
    }

    pub fn compile(spec: TemplateSpec) -> Result<Self> {
        Self::compile_with(spec, false)
    }

    /// Expand the recipe of a run. It differs from [`Self::compile`] twice. A sibling `_grid_`
    /// or `_zip_` also sweeps an operator with fixed `params`, where the plain expansion returns
    /// the node unchanged. A `_chain_` with `count` keeps its first choices unless it has its
    /// own `_seed_`: `spec.seed` is the seed of the run, not a request for a random chain.
    pub fn compile_recipe(spec: TemplateSpec) -> Result<Self> {
        Self::compile_with(spec, true)
    }

    fn compile_with(spec: TemplateSpec, recipe: bool) -> Result<Self> {
        if spec.profile != ORDERED_PYTHON_V1 {
            return Err(format!("Unsupported generator profile: {}", spec.profile));
        }
        let mut compiler = Compiler {
            seed: spec.seed,
            stream: PythonRandom::new(spec.entropy),
            used_entropy: false,
            estimate: false,
            constraint_key: spec.constraint_key.clone(),
            recipe,
        };
        let root = compiler.compile(&spec.template)?;
        // Ignore irrelevant host entropy in a fully seeded or deterministic search.
        let entropy = if compiler.used_entropy {
            spec.entropy
        } else {
            0
        };
        let reservoir_seed = spec.seed.unwrap_or(spec.entropy);
        let fingerprint = format!(
            "{:x}",
            Sha256::digest(
                serde_json::to_vec(&TemplateSpec { entropy, ..spec }).map_err(|e| e.to_string())?
            )
        );
        Ok(Self {
            root,
            fingerprint,
            seed: compiler.seed,
            entropy,
            draws_unseeded: compiler.used_entropy,
            reservoir_seed,
        })
    }

    pub fn len(&self) -> usize {
        self.root.len
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn page(&self, start: usize, stop: Option<usize>) -> Result<TemplatePage> {
        if stop.is_some_and(|stop| stop < start) {
            return Err("Expected start <= stop".into());
        }
        let end = stop.unwrap_or(self.len()).min(self.len());
        let mut variants = Vec::new();
        variants
            .try_reserve_exact(end.saturating_sub(start))
            .map_err(|_| "Cannot allocate template page")?;
        for index in start..end {
            let (value, choices) = self.root.at(index)?;
            variants.push(TemplateVariant {
                index,
                value,
                choices,
            });
        }
        Ok(TemplatePage {
            profile: ORDERED_PYTHON_V1,
            seed: self.seed,
            entropy: self.entropy,
            fingerprint: self.fingerprint.clone(),
            total_count: self.len(),
            variants,
        })
    }

    /// Whether a random generator has no seed, so its draw depends on `entropy`.
    pub fn draws_unseeded(&self) -> bool {
        self.draws_unseeded
    }

    /// Seed of the optional reservoir draw. It is independent of page
    /// fingerprints for deterministic templates, which do not draw entropy.
    pub fn reservoir_seed(&self) -> u64 {
        self.reservoir_seed
    }

    /// The SDK's streaming sample uses reservoir order, distinct from a
    /// generator's count modifier. Sample ordinals before decoding values.
    pub fn reservoir(&self, count: usize) -> Vec<usize> {
        let mut positions = (0..count.min(self.len())).collect::<Vec<_>>();
        if count > 0 && count < self.len() {
            let mut rng = PythonRandom::new(self.reservoir_seed);
            for i in count..self.len() {
                let j = rng.below(i + 1);
                if j < count {
                    positions[j] = i;
                }
            }
        }
        positions
    }
}

type Row = (Value, Vec<Value>);
struct Plan {
    len: usize,
    mappings_only: bool,
    row: Box<dyn Fn(usize) -> Result<Row> + Send + Sync>,
}

impl Plan {
    fn new(len: usize, row: impl Fn(usize) -> Result<Row> + Send + Sync + 'static) -> Self {
        Self {
            len,
            mappings_only: false,
            row: Box::new(row),
        }
    }
    fn mappings(mut self, mappings_only: bool) -> Self {
        self.mappings_only = mappings_only;
        self
    }
    fn at(&self, i: usize) -> Result<Row> {
        (self.row)(i)
    }
    fn constant(value: Value) -> Self {
        Self::new(1, move |_| Ok((value.clone(), Vec::new())))
    }
    fn values(values: Vec<Value>) -> Self {
        Self::new(values.len(), move |i| Ok((values[i].clone(), Vec::new())))
    }
    fn select(self, indices: Vec<usize>) -> Self {
        let mappings = self.mappings_only;
        Self::new(indices.len(), move |i| self.at(indices[i])).mappings(mappings)
    }
    fn choice(self, name: &'static str) -> Self {
        let mappings = self.mappings_only;
        Self::new(self.len, move |i| {
            let (value, _) = self.at(i)?;
            let record = Value::Object(Object::from([(name.to_owned(), value.clone())]));
            Ok((value, vec![record]))
        })
        .mappings(mappings)
    }
    fn concat(children: Vec<Plan>) -> Result<Self> {
        let mut len = 0usize;
        let mut offsets = Vec::with_capacity(children.len());
        for child in &children {
            offsets.push(len);
            len = len
                .checked_add(child.len)
                .ok_or("Template count overflow")?;
        }
        let mappings = children.iter().all(|child| child.mappings_only);
        Ok(Self::new(len, move |i| {
            let k = offsets.partition_point(|&offset| offset <= i) - 1;
            children[k].at(i - offsets[k])
        })
        .mappings(mappings))
    }

    fn product(children: Vec<Plan>, keys: Option<Vec<String>>, zip: bool) -> Result<Self> {
        let len = if zip {
            children.iter().map(|plan| plan.len).min().unwrap_or(1)
        } else if children.iter().any(|plan| plan.len == 0) {
            0
        } else {
            children
                .iter()
                .try_fold(1usize, |n, child| n.checked_mul(child.len))
                .ok_or("Template count overflow")?
        };
        let mappings = keys.is_some();
        let widths = children.iter().map(|plan| plan.len).collect::<Vec<_>>();
        Ok(Self::new(len, move |i| {
            let positions = if zip {
                vec![i; children.len()]
            } else {
                product_positions(&widths, i)
            };
            let mut values = Vec::with_capacity(children.len());
            let mut choices = Vec::new();
            for (plan, position) in children.iter().zip(positions) {
                let (value, trace) = plan.at(position)?;
                values.push(value);
                choices.extend(trace);
            }
            let value = match &keys {
                Some(keys) => Value::Object(keys.iter().cloned().zip(values).collect()),
                None => Value::Array(values),
            };
            Ok((value, choices))
        })
        .mappings(mappings))
    }
}

/// Position on each axis of row `index` of a Cartesian product. The last axis varies fastest.
fn product_positions(widths: &[usize], mut index: usize) -> Vec<usize> {
    let mut positions = vec![0; widths.len()];
    for (position, width) in positions.iter_mut().zip(widths).rev() {
        *position = index % width;
        index /= width;
    }
    positions
}

/// Largest number of rows that the structural lowering materializes for one generator.
pub(crate) const MAX_STRUCTURAL_ROWS: usize = 10_000;

/// Build the first `limit` rows of a space of `len` rows.
fn rows<T>(len: usize, limit: Option<usize>, row: impl Fn(usize) -> Result<T>) -> Result<Vec<T>> {
    let len = limit.map_or(len, |limit| limit.min(len));
    if len > MAX_STRUCTURAL_ROWS {
        return Err(format!(
            "generator has {len} rows, more than {MAX_STRUCTURAL_ROWS}"
        ));
    }
    (0..len).map(row).collect()
}

// The structural lowering reads the deterministic generators through the functions below, so
// both routes share one definition of products, selections and constraints.

/// Parameter rows of a `_grid_` or a `_zip_`, with its nested generators expanded. The caller
/// refuses the sampling keys, which need a seed.
pub(crate) fn mapping_rows(
    keyword: &str,
    spec: &serde_json::Value,
) -> Result<Vec<serde_json::Map<String, serde_json::Value>>> {
    choices(&serde_json::json!({ keyword: spec }))?
        .into_iter()
        .map(|choice| match choice {
            serde_json::Value::Object(row) => Ok(row),
            other => Err(format!("{keyword} row is not a mapping: {other}")),
        })
        .collect()
}

/// Every value of an unseeded template, in order. The caller refuses the sampling keys.
pub(crate) fn choices(template: &serde_json::Value) -> Result<Vec<serde_json::Value>> {
    let template = OrderedTemplate::compile(TemplateSpec {
        profile: ORDERED_PYTHON_V1.to_owned(),
        template: serde_json::from_value(template.clone()).map_err(|error| error.to_string())?,
        constraint_key: None,
        seed: None,
        entropy: 0,
    })?;
    rows(template.len(), None, |index| {
        serde_json::to_value(template.root.at(index)?.0).map_err(|error| error.to_string())
    })
}

/// Rows of a Cartesian product, as one position per axis.
pub(crate) fn product_rows(widths: &[usize], limit: Option<usize>) -> Result<Vec<Vec<usize>>> {
    let len = widths
        .iter()
        .try_fold(1usize, |len, width| len.checked_mul(*width))
        .ok_or("Template count overflow")?;
    rows(len, limit, |index| Ok(product_positions(widths, index)))
}

/// Selections of `min` to `max` options out of `n`: combinations for pick, permutations for
/// arrange. An upper bound above `n` selects up to `n` options.
pub(crate) fn selection_rows(
    n: usize,
    (min, max): (usize, usize),
    ordered: bool,
    limit: Option<usize>,
) -> Result<Vec<Vec<usize>>> {
    let selection = Selection::simple(n, min, max, ordered)?;
    rows(selection.len(), limit, |index| {
        Ok(selection
            .at(index)?
            .into_iter()
            .map(|(position, _)| position)
            .collect())
    })
}

/// True when two JSON values name the same option in a constraint group.
pub(crate) fn same_option(left: &serde_json::Value, right: &serde_json::Value) -> Result<bool> {
    let read = |value: &serde_json::Value| {
        serde_json::from_value::<Value>(value.clone()).map_err(|error| error.to_string())
    };
    Ok(equivalent(&read(left)?, &read(right)?, None))
}

/// Selection constraints of one generator. The groups of `_mutex_` may not be selected together,
/// the first member of a `_requires_` group needs all the others, and an `_exclude_` group
/// removes exactly that set of options.
pub(crate) struct SelectionConstraints<'a, T> {
    pub(crate) mutex: Vec<&'a [T]>,
    pub(crate) requires: Vec<&'a [T]>,
    pub(crate) exclude: Vec<&'a [T]>,
}

impl<T> SelectionConstraints<'_, T> {
    pub(crate) fn allow(&self, items: &[T], same: impl Fn(&T, &T) -> bool) -> bool {
        let contains = |group: &[T], value: &T| group.iter().any(|entry| same(entry, value));
        let includes = |group: &[T]| group.iter().all(|member| contains(items, member));
        !(self.mutex.iter().any(|group| includes(group))
            || self.requires.iter().any(|group| {
                matches!(group, [first, rest @ ..] if contains(items, first) && !includes(rest))
            })
            || self
                .exclude
                .iter()
                .any(|group| includes(group) && items.iter().all(|item| contains(group, item))))
    }
}

struct Compiler {
    seed: Option<u64>,
    stream: PythonRandom,
    used_entropy: bool,
    estimate: bool,
    constraint_key: Option<String>,
    /// The rules of [`OrderedTemplate::compile_recipe`].
    recipe: bool,
}

// These names and the sibling/transfer vocabulary below are fixed by
// ordered-python-v1. Future SDK keywords require a new explicit profile.
const OPERATOR_KEYS: [&str; 2] = ["model", "y_processing"];
const TRANSFER_SEARCH: &str = "auto_transfer_preproc";
pub(crate) const DEFERRED_PREPROCESSING: &str = "preprocessing_spec";
/// Holds a sweep beside the fixed parameters it extends. The NUL keeps it apart from names.
const SWEEP_OVER_PARAMS: &str = "\0sweep";
const KEYWORDS: [&str; 8] = [
    "_or_",
    "_range_",
    "_log_range_",
    "_grid_",
    "_zip_",
    "_chain_",
    "_sample_",
    "_cartesian_",
];

/// The arguments of ordered-python-v1 for hosts with tuples and opaque objects.
/// A tuple can stand for a sequence or a single choice. Only a constrained
/// selection requires comparable objects. A plain choice can carry them unchanged.
pub fn template_arguments(
    fields: &std::collections::BTreeMap<String, (bool, bool, bool)>,
) -> Result<std::collections::BTreeMap<&str, (&'static str, Option<bool>)>> {
    // Each field reports a nonempty value, a sequence of lists and a tuple.
    let constraint = |name: &str| matches!(name, "_mutex_" | "_requires_" | "_exclude_");
    let constrained = (fields.contains_key("_or_") || fields.contains_key("_cartesian_"))
        && fields
            .iter()
            .any(|(key, (present, _, _))| constraint(key) && *present);
    let selects = fields.contains_key("_cartesian_")
        || fields.contains_key("pick")
        || fields.contains_key("arrange")
        || fields.get("_or_").is_some_and(|(_, lists, _)| *lists);
    let mut args = std::collections::BTreeMap::new();
    for (field, (_, _, tuple)) in fields {
        let key = field.as_str();
        let kind = match key {
            "_or_" | "pick" | "arrange" | "then_pick" | "then_arrange" | "_weights_" => "list",
            name if constraint(name) => "groups",
            "_range_" | "_log_range_" => {
                if *tuple {
                    let label = if key == "_range_" {
                        "Range"
                    } else {
                        "Log range"
                    };
                    return Err(format!(
                        "{label} specification must be an array or a mapping"
                    ));
                }
                "numbers"
            }
            "_sample_" => "values",
            "_cartesian_" => "array",
            _ => continue,
        };
        let compared = constrained && (constraint(key) || matches!(key, "_or_" | "_cartesian_"));
        args.insert(key, (kind, compared.then_some(selects)));
    }
    Ok(args)
}

pub(crate) fn modifier(keyword: &str, name: &str) -> bool {
    name == keyword
        || matches!(name, "count" | "_seed_" | "_tags_" | "_metadata_")
        || (matches!(keyword, "_or_" | "_cartesian_")
            && matches!(
                name,
                "pick" | "arrange" | "_mutex_" | "_requires_" | "_exclude_"
            ))
        || (keyword == "_or_" && matches!(name, "_weights_" | "then_pick" | "then_arrange"))
}

/// A sibling sweep belongs inside a class operator's parameter mapping.
/// Beside fixed parameters, a grid applies only with `sweep_over_params`.
fn normalize(node: &Object, keyword: &str, sweep_over_params: bool) -> Result<Option<Object>> {
    let parameter = node.get("param").and_then(Value::as_str);
    if parameter.is_none()
        && !(matches!(keyword, "_grid_" | "_zip_") && node[keyword].as_object().is_some())
    {
        return Ok(None);
    }
    let mut base = node.clone();
    let mut spec = Object::new();
    for key in [keyword, "count", "_seed_"] {
        if let Some(value) = base.shift_remove(key) {
            spec.insert(key.to_owned(), value);
        }
    }
    if parameter.is_some() {
        base.shift_remove("param");
    }
    let operator = if base.contains_key("class") {
        &mut base
    } else {
        let Some(key) = OPERATOR_KEYS.into_iter().find(|&key| {
            base.get(key).is_some_and(|v| {
                v.as_str().is_some() || v.as_object().is_some_and(|m| m.contains_key("class"))
            })
        }) else {
            return Ok(None);
        };
        let value = &mut base[key];
        if matches!(value, Value::String(_)) {
            *value = Value::Object(Object::from([("class".to_owned(), value.clone())]));
        }
        let Value::Object(operator) = value else {
            unreachable!()
        };
        operator
    };
    let params = operator.entry("params".to_owned()).or_insert(Value::Null);
    let mut fields = match params {
        Value::Object(fields) => std::mem::take(fields),
        Value::Null => Object::new(),
        _ => return Err("Operator params must be a mapping".to_owned()),
    };
    if let Some(name) = parameter {
        fields.insert(name.to_owned(), Value::Object(spec));
    } else if fields.is_empty() {
        fields = spec;
    } else if sweep_over_params {
        // The swept value replaces a fixed one, as for a sweep named by `param`.
        for name in node[keyword].as_object().into_iter().flat_map(Object::keys) {
            if let Some(fixed) = fields.get_mut(name) {
                *fixed = Value::Null;
            }
        }
        fields.insert(SWEEP_OVER_PARAMS.to_owned(), Value::Object(spec));
    } else {
        return Ok(None);
    }
    *params = Value::Object(fields);
    Ok(Some(base))
}

/// Merge the mappings of `choices` over those of `base`, choices varying fastest.
fn overlay(base: Plan, choices: Plan) -> Result<Plan> {
    let len = base
        .len
        .checked_mul(choices.len)
        .ok_or("Template count overflow")?;
    Ok(Plan::new(len, move |index| {
        let (Value::Object(mut fields), mut trace) = base.at(index / choices.len)? else {
            return Err("Mixed _or_ base must expand to a dict".into());
        };
        let (value, extra) = choices.at(index % choices.len)?;
        let Value::Object(choice) = value else {
            return Err("Mixed choices must expand to dicts".into());
        };
        fields.extend(choice);
        trace.extend(extra);
        Ok((Value::Object(fields), trace))
    })
    .mappings(true))
}

impl Compiler {
    fn compile(&mut self, value: &Value) -> Result<Plan> {
        match value {
            Value::Object(node)
                if self
                    .constraint_key
                    .as_ref()
                    .is_some_and(|key| node.contains_key(key)) =>
            {
                Ok(Plan::constant(value.clone()))
            }
            Value::Object(node) => self.object(node),
            Value::Array(values) => {
                let mut children = self.children(values)?;
                if !self.estimate
                    && values.len() == 1
                    && !matches!(values[0], Value::Array(_))
                    && children[0].len != 0
                    && matches!(children[0].at(0)?.0, Value::Array(_))
                {
                    return Ok(children.remove(0));
                }
                Plan::product(children, None, false)
            }
            _ => Ok(Plan::constant(value.clone())),
        }
    }

    fn children(&mut self, values: &[Value]) -> Result<Vec<Plan>> {
        values.iter().map(|value| self.compile(value)).collect()
    }

    fn object(&mut self, node: &Object) -> Result<Plan> {
        if self.recipe && node.contains_key(SWEEP_OVER_PARAMS) {
            let mut fixed = node.clone();
            let sweep = fixed.shift_remove(SWEEP_OVER_PARAMS).unwrap();
            return overlay(self.object(&fixed)?, self.compile(&sweep)?);
        }
        let mut keywords = KEYWORDS.into_iter().filter(|&key| node.contains_key(key));
        if let Some(keyword) = keywords.next() {
            if keywords.next().is_none() {
                if let Some(normalized) = normalize(node, keyword, self.recipe)? {
                    return self.object(&normalized);
                }
                if node.keys().all(|key| modifier(keyword, key)) {
                    return self.generator(node, keyword);
                }
            }
            if keyword == "_or_" {
                let (choices, base): (Object, Object) = node
                    .clone()
                    .into_iter()
                    .partition(|(key, _)| modifier(keyword, key));
                let base = self.object(&base)?;
                let choices = self.generator(&choices, keyword)?;
                // A scalar in a mixed mapping must fail even when paging or
                // sampling would skip it. Known mapping products need no scan.
                if !self.estimate && !choices.mappings_only {
                    for i in 0..choices.len {
                        let (value, _) = choices.at(i)?;
                        if self.constraint_key.as_ref().is_some_and(|key| {
                            value.as_object().is_some_and(|node| node.contains_key(key))
                        }) {
                            return Err("Top-level '_or_' choices in a mixed dict must be dicts, not opaque objects".into());
                        }
                        if !matches!(value, Value::Object(_)) {
                            let shown = match &value {
                                Value::String(s) => s.clone(),
                                _ => serde_json::to_string(&value).map_err(|e| e.to_string())?,
                            };
                            return Err(format!("Top-level '_or_' choices in a mixed dict must be dicts, not {}. Got: {shown}", value.kind()));
                        }
                    }
                }
                return overlay(base, choices);
            }
        }
        let mut children = Vec::with_capacity(node.len());
        for (key, value) in node {
            if key == TRANSFER_SEARCH {
                if let Some(search) = value
                    .as_object()
                    .filter(|m| m.contains_key(DEFERRED_PREPROCESSING))
                {
                    // This search belongs to the transfer operator, never to the outer sweep.
                    let mut search = search.clone();
                    let deferred = search.shift_remove(DEFERRED_PREPROCESSING).unwrap();
                    let base = self.object(&search)?;
                    children.push(Plan::new(base.len, move |i| {
                        let (Value::Object(mut fields), trace) = base.at(i)? else {
                            return Err("Transfer search must expand to a dict".into());
                        };
                        fields.insert(DEFERRED_PREPROCESSING.to_owned(), deferred.clone());
                        Ok((Value::Object(fields), trace))
                    }));
                    continue;
                }
            }
            children.push(self.compile(value)?);
        }
        Plan::product(children, Some(node.keys().cloned().collect()), false)
    }

    fn local_seed(&self, node: &Object) -> Result<Option<u64>> {
        Ok(match node.get("_seed_") {
            Some(Value::Null) => None,
            Some(Value::Number(n)) if n.as_i64().is_some() => n.as_i64().map(i64::unsigned_abs),
            Some(value) => Some(value.integer("_seed_")?),
            None => self.seed,
        })
    }

    fn draw_seed(&mut self, explicit: Option<u64>) -> u64 {
        explicit.unwrap_or_else(|| {
            self.used_entropy = true;
            self.stream.bits(64)
        })
    }

    fn generator(&mut self, node: &Object, name: &'static str) -> Result<Plan> {
        let spec = &node[name];
        let count = match node.get("count") {
            Some(Value::Number(n)) if n.as_i64().is_some_and(|v| v <= 0) => None,
            Some(Value::Null) | None => None,
            Some(value) => {
                Some(usize::try_from(value.integer("count")?).map_err(|_| "count overflow")?)
            }
        };
        let explicit = self.local_seed(node)?;
        let mut plan = match name {
            "_range_" | "_log_range_" | "_sample_" => {
                if self.estimate {
                    return Ok(Plan::new(numeric::size(name, spec, count)?, |_| {
                        Err("An estimate has no rows".into())
                    }));
                }
                let seed = match count {
                    _ if name == "_sample_" => self.draw_seed(explicit),
                    Some(n) if n < numeric::size(name, spec, None)? => self.draw_seed(explicit),
                    _ => 0,
                };
                return Ok(numeric::build(name, spec, seed, count)?.choice(name));
            }
            "_grid_" | "_zip_" => self.grid(spec, name == "_zip_")?,
            "_chain_" => Plan::concat(self.children(require_array(spec, name)?)?)?,
            "_or_" => {
                let choices = require_array(spec, name)?;
                let selecting = ["pick", "arrange", "then_pick", "then_arrange"]
                    .into_iter()
                    .filter(|&k| present(node, k).is_some())
                    .collect::<Vec<_>>();
                if present(node, "_weights_").is_some() && !selecting.is_empty() {
                    return Err(format!("_weights_ is only supported for simple _or_ count sampling; it cannot be combined with {}", selecting.join(", ")));
                }
                let children = self.children(choices)?;
                if let Some((min, max, ordered)) = selection(node, ["arrange", "pick"])? {
                    let indices = Selection::new(
                        children.iter().map(|p| p.len).collect(),
                        min,
                        max,
                        ordered,
                    )?;
                    let mut primary = Plan::new(indices.len(), move |i| {
                        let values = indices
                            .at(i)?
                            .into_iter()
                            .map(|(pos, ordinal)| Ok(children[pos].at(ordinal)?.0))
                            .collect::<Result<Vec<_>>>()?;
                        Ok((Value::Array(values), Vec::new()))
                    });
                    if let Some(size) = selection(node, ["then_pick", "then_arrange"])? {
                        primary = select_groups(primary, size, true)?;
                    }
                    primary
                } else {
                    Plan::concat(children)?
                }
            }
            "_cartesian_" => {
                let stages = require_array(spec, name)?;
                let pipelines = Plan::product(self.children(stages)?, None, false)?;
                if stages.is_empty() {
                    return Ok(pipelines.choice(name));
                }
                if let Some(size) = selection(node, ["pick", "arrange"])? {
                    select_groups(pipelines, size, false)?
                } else {
                    pipelines
                }
            }
            _ => unreachable!(),
        };
        if self.estimate {
            plan.len = count.unwrap_or(plan.len).min(plan.len);
            return Ok(plan);
        }
        if matches!(name, "_or_" | "_cartesian_") {
            plan = filter_constraints(plan, node, self.constraint_key.as_deref())?;
        }
        if let Some(k) = count.filter(|&k| k < plan.len) {
            let ordered = explicit.is_none() || (self.recipe && !node.contains_key("_seed_"));
            let indices = if name == "_chain_" && ordered {
                (0..k).collect()
            } else {
                let mut rng = PythonRandom::new(self.draw_seed(explicit));
                match present(node, "_weights_") {
                    Some(weights) => {
                        weighted(&mut rng, plan.len, k, require_array(weights, "_weights_")?)?
                    }
                    None => rng.sample_indices(plan.len, k),
                }
            };
            plan = plan.select(indices);
        }
        Ok(plan.choice(name))
    }

    fn grid(&mut self, spec: &Value, zip: bool) -> Result<Plan> {
        let name = if zip { "_zip_" } else { "_grid_" };
        let fields = spec.as_object().ok_or_else(|| {
            format!(
                "{name} must be a dict of param: values, got {}",
                spec.kind()
            )
        })?;
        let mut axes = Vec::with_capacity(fields.len());
        for item in fields.values() {
            let axis = match item {
                Value::Array(items) if !zip && items.iter().any(|v| v.as_object().is_some()) => {
                    let mut plans = Vec::with_capacity(items.len());
                    for item in items {
                        plans.push(if item.as_object().is_some() {
                            self.compile(item)?
                        } else {
                            Plan::constant(item.clone())
                        });
                    }
                    Plan::concat(plans)?
                }
                Value::Array(items) => Plan::values(items.clone()),
                _ => self.compile(item)?,
            };
            axes.push(axis);
        }
        Plan::product(axes, Some(fields.keys().cloned().collect()), zip)
    }
}

fn require_array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value]> {
    value
        .as_array()
        .ok_or_else(|| format!("{key} must be a list, got {}", value.kind()))
}

fn present<'a>(node: &'a Object, key: &str) -> Option<&'a Value> {
    node.get(key).filter(|v| !matches!(v, Value::Null))
}

fn selection(node: &Object, precedence: [&str; 2]) -> Result<Option<(usize, usize, bool)>> {
    for name in precedence {
        if let Some(size) = present(node, name) {
            let read = |v: &Value| {
                usize::try_from(v.integer(name)?).map_err(|_| format!("{name} overflow"))
            };
            let (min, max) = match size.as_array() {
                Some([first, last]) => (read(first)?, read(last)?),
                Some(_) => {
                    return Err(format!(
                        "Invalid size spec for {name}. Must be int or (from, to)."
                    ))
                }
                None => (read(size)?, read(size)?),
            };
            return Ok(Some((min, max, name.ends_with("arrange"))));
        }
    }
    Ok(None)
}

fn select_groups(
    items: Plan,
    (min, max, ordered): (usize, usize, bool),
    unwrap_single: bool,
) -> Result<Plan> {
    let positions = Selection::simple(items.len, min, max, ordered)?;
    Ok(Plan::new(positions.len(), move |i| {
        let mut values = Vec::new();
        for (pos, _) in positions.at(i)? {
            let (item, _) = items.at(pos)?;
            values.push(match item {
                Value::Array(mut v) if unwrap_single && v.len() == 1 => v.remove(0),
                other => other,
            });
        }
        Ok((Value::Array(values), Vec::new()))
    }))
}

/// Python set membership compares integral floats and booleans by their exact
/// integer values. Casting integer operands to f64 would merge adjacent ids
/// above 2^53. The original typed values and order remain in the output.
fn integer_key(value: &Value) -> Option<i128> {
    match value {
        Value::Bool(v) => Some(i128::from(*v)),
        Value::Number(v) => v
            .as_i64()
            .map(i128::from)
            .or_else(|| v.as_u64().map(i128::from))
            .or_else(|| v.as_f64().filter(|n| n.fract() == 0.0).map(|n| n as i128)),
        _ => None,
    }
}

fn comparison_value<'a>(item: &'a Value, key: Option<&str>) -> &'a Value {
    key.and_then(|key| item.as_object()?.get(key))
        .unwrap_or(item)
}

fn equivalent(left: &Value, right: &Value, key: Option<&str>) -> bool {
    let a = comparison_value(left, key);
    let b = comparison_value(right, key);
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|w| equivalent(v, w, key)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(v, w)| equivalent(v, w, key))
        }
        (Value::Number(x), Value::Number(y)) if x.is_f64() && y.is_f64() => x == y,
        (Value::Bool(_) | Value::Number(_), Value::Bool(_) | Value::Number(_)) => {
            integer_key(a).is_some_and(|value| Some(value) == integer_key(b))
        }
        _ => a == b,
    }
}

fn filter_constraints(plan: Plan, node: &Object, key: Option<&str>) -> Result<Plan> {
    let groups = |key| -> Result<Vec<&[Value]>> {
        let Some(value) = present(node, key) else {
            return Ok(Vec::new());
        };
        require_array(value, key)?
            .iter()
            .map(|group| require_array(group, key))
            .collect()
    };
    let constraints = SelectionConstraints {
        mutex: groups("_mutex_")?,
        requires: groups("_requires_")?,
        exclude: groups("_exclude_")?,
    };
    if (constraints.mutex.is_empty()
        && constraints.requires.is_empty()
        && constraints.exclude.is_empty())
        || plan.len == 0
        || !matches!(plan.at(0)?.0, Value::Array(_))
    {
        return Ok(plan);
    }
    let mut survivors = Vec::new();
    for index in 0..plan.len {
        let (Value::Array(items), _) = plan.at(index)? else {
            return Err("Selection constraints require lists of members".into());
        };
        if constraints.allow(&items, |left, right| equivalent(left, right, key)) {
            survivors.push(index);
        }
    }
    Ok(plan.select(survivors))
}

fn weighted(rng: &mut PythonRandom, n: usize, k: usize, weights: &[Value]) -> Result<Vec<usize>> {
    if n != weights.len() {
        return Err(format!(
            "Weights length ({}) must match population length ({n})",
            weights.len()
        ));
    }
    let mut available = weights
        .iter()
        .enumerate()
        .map(|(index, weight)| match weight {
            Value::Number(number) => number
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|w| (index, w))
                .ok_or_else(|| "_weights_ requires finite non-negative weights".to_owned()),
            _ => Err("_weights_ requires numeric weights".to_owned()),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut selected = Vec::with_capacity(k);
    for _ in 0..k {
        let total: f64 = available.iter().map(|item| item.1).sum();
        if !total.is_finite() {
            return Err("_weights_ total is not finite".into());
        }
        let position = if total == 0.0 {
            // Historical exhaustion rule: the remaining positions are equiprobable.
            rng.below(available.len())
        } else {
            let draw = rng.random() * total;
            let mut cumulative = 0.0;
            available
                .iter()
                .position(|&(_, w)| {
                    cumulative += w;
                    cumulative >= draw
                })
                .ok_or("Weighted selection failed")?
        };
        selected.push(available.remove(position).0);
    }
    Ok(selected)
}

#[cfg(test)]
mod host_tests {
    use super::*;
    #[test]
    fn opaque_choices_are_checked_before_sampling() {
        let spec=serde_json::from_str(r#"{"profile":"ordered-python-v1","template":{"base":1,"_or_":[{"x":1},{"slot":0,"compare":1}]},"constraint_key":"compare","entropy":0}"#).unwrap();
        assert!(OrderedTemplate::compile(spec)
            .err()
            .unwrap()
            .contains("mixed dict"));
    }
}
