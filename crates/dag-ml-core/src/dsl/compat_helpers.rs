//! Free helpers backing the nirs4all-compat lowering: field extraction,
//! operator recognition, merge-mode inference, augmentation shape, generator
//! cartesian/range/log-range/grid/zip/sample expansion.

use super::*;
use crate::generation::template::{self, DEFERRED_PREPROCESSING};
use crate::observability::emit_compat_dsl_warning;

pub(crate) fn optional_root_field<T>(
    root: Option<&serde_json::Map<String, serde_json::Value>>,
    key: &str,
) -> Result<Option<T>>
where
    T: DeserializeOwned,
{
    match root.and_then(|object| object.get(key)) {
        Some(value) => Ok(Some(deserialize_value(value.clone(), key)?)),
        None => Ok(None),
    }
}
pub(crate) fn optional_object_field<T>(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<T>>
where
    T: DeserializeOwned,
{
    match object.get(key) {
        Some(value) => Ok(Some(deserialize_value(value.clone(), key)?)),
        None => Ok(None),
    }
}
pub(crate) fn optional_object_field_from_option<T>(
    object: Option<&serde_json::Map<String, serde_json::Value>>,
    key: &str,
) -> Result<Option<T>>
where
    T: DeserializeOwned,
{
    match object.and_then(|object| object.get(key)) {
        Some(value) => Ok(Some(deserialize_value(value.clone(), key)?)),
        None => Ok(None),
    }
}
/// Read a merge option under one of its `names`, beside `merge` or inside its mapping.
fn compat_merge_field<T>(
    object: &serde_json::Map<String, serde_json::Value>,
    inner: &serde_json::Map<String, serde_json::Value>,
    names: &[&str],
    path: &str,
) -> Result<Option<T>>
where
    T: DeserializeOwned,
{
    let mut declared = [object, inner]
        .into_iter()
        .flat_map(|scope| names.iter().map(move |name| (*name, scope.get(*name))))
        .filter_map(|(name, value)| value.map(|value| (name, value)));
    let Some((name, value)) = declared.next() else {
        return Ok(None);
    };
    if let Some((other, _)) = declared.find(|(_, other)| *other != value) {
        return Err(compat_refusal(
            path,
            other,
            CompatDslRefusalReason::UnconsumedKey,
            format!("merge option `{other}` is declared twice with different values"),
        ));
    }
    Ok(Some(deserialize_value(value.clone(), name)?))
}
pub(crate) fn deserialize_value<T>(value: serde_json::Value, label: &str) -> Result<T>
where
    T: DeserializeOwned,
{
    serde_json::from_value(value)
        .map_err(|error| DagMlError::GraphValidation(format!("failed to parse {label}: {error}")))
}
pub(crate) fn explicit_or_generated_node_id<F>(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    generated: F,
) -> Result<NodeId>
where
    F: FnOnce() -> Result<NodeId>,
{
    match object.get(key).and_then(serde_json::Value::as_str) {
        Some(id) => NodeId::new(id),
        None => generated(),
    }
}
/// nirs4all generator keywords. Only the ordered template (`ordered-python-v1`) expands them
/// with the SDK's semantics; the structural lowering reads a strict subset of their modifiers.
pub(crate) const COMPAT_GENERATOR_KEYWORDS: [&str; 8] = [
    "_or_",
    "_range_",
    "_log_range_",
    "_grid_",
    "_zip_",
    "_chain_",
    "_sample_",
    "_cartesian_",
];
/// Generator keys that choose which pipelines run.
pub(crate) const COMPAT_SELECTION_KEYS: [&str; 7] = [
    "pick",
    "arrange",
    "then_pick",
    "then_arrange",
    "_mutex_",
    "_requires_",
    "_exclude_",
];
/// Keys whose ordered-template meaning is seeded sampling. The structural lowering would turn
/// them into a deterministic grid or a truncation.
const COMPAT_STOCHASTIC_KEYS: [&str; 4] = ["_sample_", "count", "_seed_", "_weights_"];
pub(crate) const COMPAT_COMMENT_KEYS: [&str; 3] = ["_comment", "comment", "description"];
/// Wrapper keys read by every operator step besides its keyword and parameter aliases.
pub(crate) const COMPAT_OPERATOR_STEP_KEYS: [&str; 20] = [
    "id",
    "params",
    "shape",
    "model_input",
    "inner_cv",
    "metadata",
    "seed_label",
    "representation",
    "train_params",
    "tuning",
    "finetune_params",
    "variants",
    "generators",
    "policy",
    "name",
    "fit_inputs",
    "refit_params",
    "force_layout",
    MISSING_VALUE_KEYS[0],
    MISSING_VALUE_KEYS[1],
];
/// Keywords that each declare a step of their own.
pub(crate) const COMPAT_STEP_KEYWORDS: [&str; 30] = [
    "kind",
    "preprocessing",
    "processing",
    "transform",
    "y_processing",
    "y_transform",
    "tag",
    "exclude",
    "filter",
    "sample_filter",
    "sample_augmentation",
    "feature_augmentation",
    "augmentation",
    "data_generation",
    "generation",
    "model",
    "residual",
    "tuner",
    "finetune",
    "chart",
    "branch",
    "concat_transform",
    "merge",
    "merge_sources",
    "merge_predictions",
    "step",
    "split",
    "sources",
    REPETITION_STEPS[0],
    REPETITION_STEPS[1],
];
/// The steps that put the repetitions of a sample side by side.
const REPETITION_STEPS: [&str; 2] = ["rep_to_sources", "rep_to_pp"];
/// The repetition step of the recipe, in the metadata of the graph.
pub(crate) const REPETITION_METADATA_KEY: &str = "dsl_repetition_step";
/// The name of a branch as the user wrote it, when its id cannot hold this text.
pub(crate) const BRANCH_NAME: &str = "dsl_branch_name";
/// The names of the branches around a step, from the outer one, when there are several.
pub(crate) const BRANCH_PATH: &str = "dsl_branch_path";
/// The setting for the samples that a source lacks, in the options of a merge of sources or
/// beside `by_source`.
pub(crate) const MISSING_SOURCES: &str = "missing_source_policy";
/// Its value that fills their cells with 0 and adds one column for each source, which is 1 for
/// the samples that it has.
pub(crate) const ZERO_WITH_INDICATOR: &str = "zero_with_indicator";
/// Beside `by_source`: a model learns from the samples that have a value in each target.
pub(crate) const TARGET_POLICY: &str = "target_policy";
/// The step of a recipe that puts the repetitions of a sample side by side, with its options.
/// The host applies it to its data before it gives the facts of the training, which name it in
/// `repetition_step`. The compiler checks its place.
pub fn repetition_step(recipe: &serde_json::Value) -> Option<(&'static str, &serde_json::Value)> {
    recipe_steps(recipe).iter().find_map(repetition_options)
}
/// The steps of a recipe that is a list, or has the list in `pipeline` or `steps`.
pub(super) fn recipe_steps(recipe: &serde_json::Value) -> &[serde_json::Value] {
    let steps = recipe.get("pipeline").or_else(|| recipe.get("steps"));
    let steps = steps.unwrap_or(recipe).as_array();
    steps.map_or(&[], Vec::as_slice)
}
pub(crate) fn repetition_options(
    step: &serde_json::Value,
) -> Option<(&'static str, &serde_json::Value)> {
    let mut keys = REPETITION_STEPS.iter();
    keys.find_map(|key| Some((*key, step.get(key)?)))
}
/// The steps that a choice of a generator can leave without an operator.
const COMPAT_OPTIONAL_STEPS: [&str; 9] = [
    "preprocessing",
    "processing",
    "transform",
    "y_processing",
    "y_transform",
    "exclude",
    "sample_augmentation",
    "feature_augmentation",
    "concat_transform",
];
/// Whether a step is `null`, or a keyword with `null`: there is nothing to do.
pub(crate) fn is_no_step(step: &serde_json::Value) -> bool {
    let Some(step) = step.as_object() else {
        return step.is_null();
    };
    let words = step.iter();
    let mut words = words
        .filter(|(key, _)| COMPAT_STEP_KEYWORDS.contains(&key.as_str()))
        .peekable();
    words.peek().is_some()
        && words
            .all(|(key, value)| value.is_null() && COMPAT_OPTIONAL_STEPS.contains(&key.as_str()))
}
/// Names that nirs4all reads as options of a `branch` mapping.
pub(crate) fn is_reserved_branch_name(name: &str) -> bool {
    name.starts_with('_')
        || matches!(
            name,
            "by" | "by_tag"
                | "by_metadata"
                | "by_filter"
                | "by_source"
                | MISSING_SOURCES
                | TARGET_POLICY
                | "parallel"
                | "n_jobs"
        )
}
pub(crate) const COMPAT_PLAIN_OPERATOR_KEYS: [&str; 4] = ["class", "function", "ref", "type"];

pub(crate) fn compat_refusal(
    path: &str,
    key: &str,
    reason: CompatDslRefusalReason,
    detail: String,
) -> DagMlError {
    DagMlError::CompatDslRefused(Box::new(CompatDslRefusal {
        path: path.to_string(),
        key: key.to_string(),
        reason,
        detail,
    }))
}
/// Refuse a generator key in a canonical step: the parser drops unknown keys, so the model would
/// run without its search.
pub(crate) fn refuse_lost_searches(value: &serde_json::Value, path: &str) -> Result<()> {
    match value {
        serde_json::Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                refuse_lost_searches(value, &format!("{path}[{index}]"))?;
            }
        }
        serde_json::Value::Object(object) => {
            if let Some(key) = object
                .keys()
                .find(|key| COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()))
            {
                return Err(compat_refusal(
                    path,
                    key,
                    CompatDslRefusalReason::UnconsumedKey,
                    format!("a canonical step does not run `{key}`; use `param_generators`"),
                ));
            }
            for key in ["steps", "branches", "stages"] {
                if let Some(nested) = object.get(key) {
                    refuse_lost_searches(nested, &format!("{path}.{key}"))?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}
/// The options of `tuning` and `finetune_params` that the lowering keeps.
const TUNING_KEYS: [&str; 8] = [
    "n_trials",
    "approach",
    "eval_mode",
    "sampler",
    "metric",
    "model_params",
    "train_params",
    "metadata",
];
/// The tuning of a step, written as `tuning` or `finetune_params`.
pub(crate) fn compat_tuning(
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<Option<PipelineDslTuningSpec>> {
    for name in ["tuning", "finetune_params"] {
        if let Some(options) = object.get(name).and_then(serde_json::Value::as_object) {
            for (key, _) in unread_keys(options, &TUNING_KEYS) {
                emit_compat_dsl_warning(&format!("{path}.{name}"), key, "the option is not used");
            }
        }
    }
    let finetune = optional_object_field(object, "finetune_params")?;
    Ok(optional_object_field(object, "tuning")?.or(finetune))
}
/// Refuse the stochastic generator `key` at `path`: the ordered template owns its sampling.
pub(crate) fn compat_stochastic_refusal(path: &str, key: &str) -> DagMlError {
    compat_refusal(
        path,
        key,
        CompatDslRefusalReason::StochasticGenerator,
        format!(
            "`{key}` selects variants by seeded sampling in the nirs4all profile, which the structural lowering would replace by a deterministic grid or truncation; expand the recipe with the ordered template (profile ordered-python-v1) first"
        ),
    )
}
/// Refuse the first key of `object` that `construct` does not read.
pub(crate) fn refuse_unread_keys(
    object: &serde_json::Map<String, serde_json::Value>,
    consumed: &[&str],
    path: &str,
    construct: &str,
) -> Result<()> {
    match unread_keys(object, consumed).next() {
        Some((key, _)) => Err(compat_refusal(
            path,
            key,
            CompatDslRefusalReason::UnconsumedKey,
            format!("{construct} does not read `{key}`"),
        )),
        None => Ok(()),
    }
}
/// Log every key of `object` that the structural lowering does not read. Such a key has no
/// effect. A search, a selection or a second operator is refused instead: without it, the scores
/// would belong to pipelines that the recipe does not ask for.
pub(crate) fn warn_unread_keys(
    object: &serde_json::Map<String, serde_json::Value>,
    consumed: &[&str],
    path: &str,
    construct: &str,
) -> Result<()> {
    let is_generator = object
        .keys()
        .any(|key| COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()));
    for (key, value) in unread_keys(object, consumed) {
        // One option at a time is what a generator without a selection runs too.
        let selects = is_generator
            && COMPAT_SELECTION_KEYS.contains(&key.as_str())
            && value.as_u64() != Some(1);
        let operates = !matches!(construct, "pipeline root" | "range")
            && key != "kind"
            && COMPAT_STEP_KEYWORDS.contains(&key.as_str());
        if operates {
            return Err(second_operator_refusal(path, key));
        }
        if selects || COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()) {
            return Err(compat_refusal(
                path,
                key,
                CompatDslRefusalReason::UnconsumedKey,
                format!(
                    "the structural {construct} lowering does not run `{key}` here; expand the recipe with the ordered template (profile ordered-python-v1) first"
                ),
            ));
        }
    }
    for (key, value) in unread_keys(object, consumed) {
        if let Some(effect) = effect_of_unread(object, key, value) {
            emit_compat_dsl_warning(path, key, effect);
        }
    }
    Ok(())
}
/// What the user must know about a key that no step reads. `None` for an option that asks for
/// what runs anyway: a step learns from training rows only, `exclude` removes rows from the
/// fits and not from the predictions, and the copies of rows come after it.
fn effect_of_unread(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    value: &serde_json::Value,
) -> Option<&'static str> {
    let excludes = object.contains_key("exclude");
    match (key, value.as_bool()) {
        ("fit_on_all", Some(false)) => None,
        ("fit_on_all", _) => Some("a step learns from the training rows only, because a fit on the rows to validate or to test makes the scores too good; remove the key"),
        ("keep_in_oof" | "cascade_to_augmented", Some(true)) if excludes => None,
        ("keep_in_oof", _) if excludes => Some("the scores count every validation row, the ones that the filter flags too; remove the key"),
        ("cascade_to_augmented", _) if excludes => Some("a row that is left out never trains by a copy; remove the key"),
        ("feature_widths", _) => Some("no column is added to fill a branch up to a width; add the zeros with a last step in the branch, or remove the key"),
        _ => Some("the key has no effect"),
    }
}
pub(crate) fn second_operator_refusal(path: &str, key: &str) -> DagMlError {
    compat_refusal(
        path,
        key,
        CompatDslRefusalReason::UnconsumedKey,
        format!(
            "a step runs one operator, so `{key}` would be lost here; write it as its own step"
        ),
    )
}

/// The keys beside `model` that nirs4all applies as parameters of the model, for example
/// `{"model": "PLSRegression", "n_components": 5}`. They win over `params`.
pub(crate) fn model_sibling_params(
    object: &serde_json::Map<String, serde_json::Value>,
    generated: bool,
) -> impl Iterator<Item = (&String, &serde_json::Value)> {
    let has_model = object.contains_key("model");
    object.iter().filter(move |(key, _)| {
        let key = key.as_str();
        let reserved = key.starts_with('_')
            || (generated && matches!(key, "param" | "count" | "inclusive"))
            || COMPAT_OPERATOR_STEP_KEYS.contains(&key)
            || COMPAT_COMMENT_KEYS.contains(&key)
            || COMPAT_STEP_KEYWORDS.contains(&key)
            || compat_param_aliases("model").contains(&key)
            // Options of a nirs4all model step.
            || matches!(
                key,
                "class" | "steps" | "fit_on_all"
            );
        has_model && !reserved
    })
}

/// Refuse a generator inside a model or its parameters: the search would not run.
pub(crate) fn refuse_nested_generators(value: &serde_json::Value, path: &str) -> Result<()> {
    match value {
        serde_json::Value::Object(object) => {
            if let Some(key) = object
                .keys()
                .find(|key| COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()))
            {
                return Err(compat_refusal(
                    path,
                    key,
                    CompatDslRefusalReason::UnconsumedKey,
                    format!(
                        "the model would receive generator `{key}` unexpanded; expand the recipe with the ordered template (profile ordered-python-v1) first"
                    ),
                ));
            }
            object
                .iter()
                .filter(|(key, _)| *key != DEFERRED_PREPROCESSING)
                .try_for_each(|(key, item)| {
                    refuse_nested_generators(item, &format!("{path}.{key}"))
                })
        }
        serde_json::Value::Array(items) => {
            items.iter().enumerate().try_for_each(|(index, item)| {
                refuse_nested_generators(item, &format!("{path}[{index}]"))
            })
        }
        _ => Ok(()),
    }
}

/// Keys of `object` outside `consumed`, comments excepted.
fn unread_keys<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    consumed: &'a [&'a str],
) -> impl Iterator<Item = (&'a String, &'a serde_json::Value)> {
    object.iter().filter(move |(key, _)| {
        !consumed.contains(&key.as_str()) && !COMPAT_COMMENT_KEYS.contains(&key.as_str())
    })
}
/// Log every generator keyword inside a value that the structural lowering passes on as it is
/// (operator, parameters, split parameters): the controller receives it unexpanded. The transfer
/// operator reads its own search.
pub(crate) fn warn_nested_generators(value: &serde_json::Value, path: &str) {
    match value {
        serde_json::Value::Object(object) => {
            for (key, item) in object {
                if COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()) {
                    emit_compat_dsl_warning(
                        path,
                        key,
                        "the controller receives this generator unexpanded",
                    );
                } else if key != DEFERRED_PREPROCESSING {
                    warn_nested_generators(item, &format!("{path}.{key}"));
                }
            }
        }
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                warn_nested_generators(item, &format!("{path}[{index}]"));
            }
        }
        _ => {}
    }
}
/// The object keys that may hold the operator of a `keyword` step. A plain operator object
/// (`class`/`function`/`ref`/`type`) is used when none is present.
pub(crate) fn compat_operator_keyword_aliases(keyword: &str) -> &'static [&'static str] {
    match keyword {
        "preprocessing" => &["preprocessing", "processing", "transform"],
        "y_processing" => &["y_processing", "y_transform"],
        "tuner" => &["tuner", "finetune"],
        "data_generation" => &["data_generation", "generation"],
        "model" => &["model"],
        "tag" => &["tag"],
        "exclude" => &["exclude"],
        "filter" => &["filter"],
        "sample_filter" => &["sample_filter"],
        "sample_augmentation" => &["sample_augmentation"],
        "feature_augmentation" => &["feature_augmentation"],
        "augmentation" => &["augmentation"],
        "chart" => &["chart"],
        _ => &[],
    }
}
pub(crate) fn first_object_value<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
) -> Option<&'a serde_json::Value> {
    keys.iter().find_map(|key| object.get(*key))
}
pub(crate) fn value_can_receive_generation_attachment(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    object.contains_key("model")
        || object.contains_key("tuner")
        || object.contains_key("finetune")
        || first_object_value(object, &["preprocessing", "processing", "transform"]).is_some()
        || compat_plain_operator_ref(value).is_some()
}
pub(crate) fn object_value_as_map(
    value: Option<&serde_json::Value>,
) -> Option<BTreeMap<String, serde_json::Value>> {
    value.and_then(|value| {
        value.as_object().map(|object| {
            object
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        })
    })
}
pub(crate) fn is_minimal_compat_operator_alias(
    object: Option<&serde_json::Map<String, serde_json::Value>>,
    operator: &serde_json::Value,
) -> bool {
    match object {
        None => compat_plain_operator_ref(operator).is_some(),
        Some(object) => {
            ["class", "function", "ref", "type"]
                .iter()
                .any(|key| object.contains_key(*key))
                && compat_plain_operator_ref(operator).is_some()
        }
    }
}
pub(crate) fn annotate_named_steps(steps: &mut [PipelineDslStep], name: &str) {
    for step in steps {
        annotate_named_step(step, name);
    }
}
pub(crate) fn annotate_named_step(step: &mut PipelineDslStep, name: &str) {
    let value = serde_json::Value::String(name.to_string());
    match step {
        PipelineDslStep::Transform(step)
        | PipelineDslStep::YTransform(step)
        | PipelineDslStep::Tag(step)
        | PipelineDslStep::Exclude(step)
        | PipelineDslStep::Filter(step)
        | PipelineDslStep::SampleFilter(step)
        | PipelineDslStep::Augmentation(step)
        | PipelineDslStep::FeatureAugmentation(step)
        | PipelineDslStep::SampleAugmentation(step)
        | PipelineDslStep::DataGeneration(step)
        | PipelineDslStep::Model(step)
        | PipelineDslStep::Tuner(step)
        | PipelineDslStep::Chart(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
        PipelineDslStep::ConcatTransform(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
        PipelineDslStep::Branch(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
        PipelineDslStep::Generator(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
        PipelineDslStep::Sequential(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
        PipelineDslStep::Merge(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
        PipelineDslStep::MergeModel(step) => {
            step.metadata.insert("dsl_name".to_string(), value);
        }
    }
}
pub(crate) fn compat_plain_operator_ref(value: &serde_json::Value) -> Option<&str> {
    match value {
        serde_json::Value::String(reference) => Some(reference),
        serde_json::Value::Object(object) => ["class", "function", "ref", "type"]
            .into_iter()
            .find_map(|key| object.get(key).and_then(serde_json::Value::as_str)),
        _ => None,
    }
}
pub(crate) fn compat_plain_operator_value(value: &serde_json::Value) -> Result<serde_json::Value> {
    match value {
        serde_json::Value::String(_) => Ok(value.clone()),
        serde_json::Value::Object(object) => {
            let mut operator = serde_json::Map::new();
            for key in ["class", "function", "ref", "type"] {
                if let Some(value) = object.get(key) {
                    operator.insert(key.to_string(), value.clone());
                }
            }
            if operator.is_empty() {
                return Err(DagMlError::GraphValidation(
                    "nirs4all-compatible plain operator object must contain class, function, ref or type"
                        .to_string(),
                ));
            }
            Ok(serde_json::Value::Object(operator))
        }
        _ => Err(DagMlError::GraphValidation(
            "nirs4all-compatible plain operator must be a string or object".to_string(),
        )),
    }
}
pub(crate) fn compat_plain_operator_kind(value: &serde_json::Value) -> CompatPlainOperatorKind {
    let Some(reference) = compat_plain_operator_ref(value) else {
        return CompatPlainOperatorKind::Transform;
    };
    let lower = reference.to_ascii_lowercase();
    if compat_is_chart_alias(&lower) {
        CompatPlainOperatorKind::Chart
    } else if compat_is_tuner_alias(&lower) {
        CompatPlainOperatorKind::Tuner
    } else if compat_is_splitter_alias(&lower) {
        CompatPlainOperatorKind::Split
    } else if compat_is_model_alias(&lower) {
        CompatPlainOperatorKind::Model
    } else {
        CompatPlainOperatorKind::Transform
    }
}
pub(crate) fn compat_is_chart_alias(lower: &str) -> bool {
    lower.starts_with("chart_")
        || lower == "chart"
        || lower.contains(".charts.")
        || lower.contains(".visualization.")
}
pub(crate) fn compat_is_tuner_alias(lower: &str) -> bool {
    let short = lower.rsplit(['.', ':']).next().unwrap_or(lower);
    lower.contains(".tuners.")
        || lower.contains(".tuning.")
        || lower.contains("operators.tuners")
        || lower.contains("optuna")
        || lower.contains("ray.tune")
        || lower.contains("hyperopt")
        || short.ends_with("tuner")
        || short.ends_with("searchcv")
        || matches!(
            short,
            "gridsearchcv"
                | "randomizedsearchcv"
                | "halvinggridsearchcv"
                | "halvingrandomsearchcv"
                | "bayesiantuner"
                | "optunatuner"
        )
}
pub(crate) fn compat_is_splitter_alias(lower: &str) -> bool {
    let short = lower.rsplit(['.', ':']).next().unwrap_or(lower);
    lower.contains("model_selection")
        || lower.contains(".splitters.")
        || lower.contains("operators.splitters")
        || short.contains("splitter")
        || short.ends_with("kfold")
        || short.ends_with("gfold")
        || short.ends_with("fold")
        || short.ends_with("split")
        || matches!(
            short,
            "leaveoneout" | "leavepout" | "predefinedsplit" | "timeseriessplit"
        )
}
pub(crate) fn compat_is_model_alias(lower: &str) -> bool {
    let short = lower.rsplit(['.', ':']).next().unwrap_or(lower);
    lower.contains(".models.")
        || lower.contains("operators.models")
        || lower.contains("linear_model")
        || lower.contains("cross_decomposition")
        || lower.contains(".ensemble.")
        || lower.contains(".svm.")
        || lower.contains(".tree.")
        || lower.contains(".neighbors.")
        || lower.contains(".neural_network.")
        || lower.contains("xgboost")
        || lower.contains("lightgbm")
        || lower.contains("catboost")
        || short.ends_with("regressor")
        || short.ends_with("classifier")
        || short.ends_with("regression")
        || matches!(
            short,
            "ridge"
                | "lasso"
                | "elasticnet"
                | "svr"
                | "svc"
                | "linearsvr"
                | "linearsvc"
                | "pls"
                | "plsr"
                | "plsregression"
                | "metamodel"
        )
}
pub(crate) fn compat_node_prefix(keyword: &str) -> &'static str {
    match keyword {
        "model" => "model",
        "tuner" | "finetune" => "tuner",
        "y_processing" | "y_transform" => "target",
        "tag" => "tag",
        "exclude" | "filter" | "sample_filter" => "filter",
        "sample_augmentation" | "feature_augmentation" | "augmentation" => "augment",
        "data_generation" | "generation" => "generator",
        "chart" => "chart",
        _ => "transform",
    }
}
pub(crate) fn compat_param_aliases(keyword: &str) -> &'static [&'static str] {
    match keyword {
        "model" => &["model_params"],
        "tuner" | "finetune" => &["tuner_params", "finetune_params"],
        "preprocessing" | "processing" | "transform" => &[
            "preprocessing_params",
            "processing_params",
            "transform_params",
        ],
        "sample_augmentation" | "feature_augmentation" | "augmentation" => &["augmentation_params"],
        "data_generation" | "generation" => &["generation_params"],
        "y_processing" => &["y_processing_params"],
        _ => &[],
    }
}
pub(crate) fn compat_wrapper_param_keys(keyword: &str) -> &'static [&'static str] {
    match keyword {
        "tag" | "exclude" | "filter" | "sample_filter" => &["mode", "report", "tag_name"],
        "feature_augmentation" | "augmentation" => &[
            "size",
            "count",
            "selection",
            "random_state",
            "mode",
            "action",
            "report",
        ],
        "data_generation" | "generation" => &["size", "count", "random_state", "mode", "report"],
        "tuner" | "finetune" => &["n_trials", "metric", "direction", "timeout", "random_state"],
        _ => &[],
    }
}
pub(crate) fn split_invocation_chain_entry(split: &SplitInvocation) -> Result<serde_json::Value> {
    let mut object = serde_json::Map::new();
    object.insert(
        "id".to_string(),
        serde_json::Value::String(split.id.clone()),
    );
    if let Some(controller_id) = &split.controller_id {
        object.insert(
            "controller_id".to_string(),
            serde_json::to_value(controller_id).map_err(|error| {
                DagMlError::GraphValidation(format!(
                    "failed to serialize split controller_id for compat split chain: {error}"
                ))
            })?,
        );
    }
    if split.leakage_policy != LeakageUnitPolicy::default() {
        object.insert(
            "leakage_policy".to_string(),
            serde_json::to_value(&split.leakage_policy).map_err(|error| {
                DagMlError::GraphValidation(format!(
                    "failed to serialize split leakage_policy for compat split chain: {error}"
                ))
            })?,
        );
    }
    if !split.params.is_empty() {
        object.insert(
            "params".to_string(),
            serde_json::to_value(&split.params).map_err(|error| {
                DagMlError::GraphValidation(format!(
                    "failed to serialize split params for compat split chain: {error}"
                ))
            })?,
        );
    }
    if let Some(fold_set) = &split.fold_set {
        object.insert(
            "fold_set".to_string(),
            serde_json::to_value(fold_set).map_err(|error| {
                DagMlError::GraphValidation(format!(
                    "failed to serialize split fold_set for compat split chain: {error}"
                ))
            })?,
        );
    }
    Ok(serde_json::Value::Object(object))
}
pub(crate) fn compat_augmentation_shape(
    kind: &str,
    object: &serde_json::Map<String, serde_json::Value>,
) -> Result<PipelineDslShapePlan> {
    if let Some(shape) = object.get("shape") {
        return deserialize_value(shape.clone(), "augmentation shape");
    }
    let mut sample_scope = crate::policy::AugmentationScope::None;
    let mut feature_scope = crate::policy::AugmentationScope::None;
    match kind {
        "sample" => sample_scope = crate::policy::AugmentationScope::TrainOnly,
        "feature" => feature_scope = crate::policy::AugmentationScope::TrainOnly,
        _ => {
            sample_scope = crate::policy::AugmentationScope::TrainOnly;
            feature_scope = crate::policy::AugmentationScope::TrainOnly;
        }
    }
    if let Some(apply_to) = object
        .get("policy")
        .and_then(serde_json::Value::as_object)
        .and_then(|policy| policy.get("apply_to"))
        .and_then(serde_json::Value::as_str)
    {
        match apply_to {
            "train_only" => {}
            "all" | "all_partitions" => {
                if sample_scope != crate::policy::AugmentationScope::None {
                    sample_scope = crate::policy::AugmentationScope::AllPartitions;
                }
                if feature_scope != crate::policy::AugmentationScope::None {
                    feature_scope = crate::policy::AugmentationScope::AllPartitions;
                }
            }
            "none" => {
                sample_scope = crate::policy::AugmentationScope::None;
                feature_scope = crate::policy::AugmentationScope::None;
            }
            other => {
                return Err(DagMlError::GraphValidation(format!(
                    "unsupported nirs4all augmentation policy apply_to `{other}`"
                )));
            }
        }
    }
    Ok(PipelineDslShapePlan {
        input_granularity: None,
        target_granularity: None,
        fit_rows: Some(FitBoundary::FoldTrain),
        predict_rows: Some(FitBoundary::FoldValidation),
        feature_namespace: None,
        feature_schema_fingerprint: None,
        target_space: None,
        aggregation_policy: None,
        augmentation_policy: Some(AugmentationPolicy {
            sample_scope,
            feature_scope,
            require_origin_id: true,
            inherit_group: true,
            inherit_target: true,
            unsafe_flags: BTreeSet::new(),
        }),
        selection_policy: None,
    })
}
/// A `merge` step, read with the structure rules of nirs4all 1.10.0: `all` joins the features and
/// the predictions of the branches, and the original data only on request. A branch that changes no
/// column gives the columns that enter it. Without a branch before it, `all` reads the predictions
/// and the original data.
pub(crate) struct CompatMerge {
    pub(crate) mode: String,
    pub(crate) output_as: PipelineDslMergeOutput,
    pub(crate) include_original_data: bool,
    pub(crate) on_missing: Option<String>,
    pub(crate) selectors: Vec<PipelineDslMergeSelector>,
    /// Branches whose features are read; empty means every branch.
    pub(crate) feature_branches: Vec<String>,
    /// An `all` merge without a branch before it.
    pub(crate) reads_undivided_data: bool,
    /// What the next model reads for new rows: the models of the folds, or the final models.
    pub(crate) test_aggregation: Option<serde_json::Value>,
}
/// Read the merge declared by `object`. `before` are the steps before it in its list: it closes the
/// last one when that is a branch. `followed` tells whether another step reads its output.
/// `true`, `"auto"` or `{"branch": "auto"}`: what the branch gives chooses the merge.
pub(crate) fn is_auto_merge(merge: &serde_json::Value) -> bool {
    let auto = |merge: &serde_json::Value| *merge == true || merge == "auto";
    let object = merge.as_object().filter(|object| object.len() == 1);
    auto(merge)
        || object
            .and_then(|object| object.get("branch"))
            .is_some_and(auto)
}

pub(crate) fn compat_merge(
    object: &serde_json::Map<String, serde_json::Value>,
    before: &[PipelineDslStep],
    followed: bool,
    path: &str,
) -> Result<CompatMerge> {
    let branch = match before.last() {
        Some(PipelineDslStep::Branch(branch)) => Some(branch),
        _ => None,
    };
    let empty = serde_json::Map::new();
    let (declared, inner) = match object.get("merge") {
        Some(merge) if is_auto_merge(merge) => (Some(auto_merge_mode(branch, path)?), &empty),
        Some(serde_json::Value::String(mode)) => (Some(mode.clone()), &empty),
        Some(serde_json::Value::Object(inner)) => (
            compat_merge_field(&empty, inner, &["mode", "strategy"], path)?,
            inner,
        ),
        _ => {
            return Err(DagMlError::GraphValidation(format!(
                "{path}.merge must be a mode, true or a mapping"
            )))
        }
    };
    let inner_path = format!("{path}.merge");
    warn_unread_keys(
        inner,
        &[
            "mode",
            "strategy",
            "predictions",
            "prediction",
            "features",
            "feature",
            "sources",
            "source",
            "concat",
            "selectors",
            "on_missing",
            "include_original_data",
            "include_original",
            "output_as",
            "aggregate",
            "test_aggregation",
            "proba",
        ],
        &inner_path,
        "merge",
    )?;
    let payload = |names: &[&str]| -> Result<Option<serde_json::Value>> {
        compat_merge_field(&empty, inner, names, &inner_path)
    };
    let predictions = payload(&["predictions", "prediction"])?;
    let features = payload(&["features", "feature"])?;
    let sources = payload(&["sources", "source"])?;
    let concat = payload(&["concat"])?;
    let test_aggregation = payload(&["test_aggregation"])?;
    let proba = payload(&["proba"])?;
    if let Some(rule) = &test_aggregation {
        crate::runtime::TestAggregation::read(rule, &inner_path)?;
    }
    let mut selectors: Vec<PipelineDslMergeSelector> =
        compat_merge_field(object, inner, &["selectors"], path)?.unwrap_or_default();
    let mode = match declared {
        Some(mode) => match mode.as_str() {
            "prediction" => "predictions".to_string(),
            "feature" => "features".to_string(),
            "source" => "sources".to_string(),
            _ => mode,
        },
        None => match (&predictions, &features, &sources, &concat) {
            (Some(_), Some(_), None, None) => "all",
            (Some(_), None, None, None) => "predictions",
            (None, Some(_), None, None) => "features",
            (None, None, Some(_), None) => "sources",
            (None, None, None, Some(_)) => "concat",
            (None, None, None, None) if !selectors.is_empty() => "predictions",
            _ => {
                return Err(DagMlError::GraphValidation(format!(
                    "{inner_path} must read predictions, features, both, sources or concat"
                )))
            }
        }
        .to_string(),
    };
    // `separate` keeps one column for each model.
    let aggregate = compat_merge_field::<String>(&empty, inner, &["aggregate"], &inner_path)?;
    let aggregate = aggregate.filter(|aggregate| aggregate != "separate");
    let mode = match aggregate.as_deref() {
        Some(mean @ ("mean" | "average" | "weighted_mean" | "proba_mean"))
            if mode == "predictions" =>
        {
            mean.to_string()
        }
        _ => mode,
    };
    validate_compat_merge_mode(&mode)?;
    let is_mean = matches!(mode.as_str(), "mean" | "average" | "proba_mean");
    let reads_predictions = matches!(
        mode.as_str(),
        "predictions" | "predictions_plus_original" | "all" | "mixed"
    );
    let unread_predictions = |value: &serde_json::Value| match is_mean {
        true => value != "all" && value != true,
        false => !reads_predictions,
    };
    let reads_features = matches!(mode.as_str(), "features" | "all" | "mixed");
    for (key, unread) in [
        ("proba", proba.is_some() && !reads_predictions),
        (
            "predictions",
            predictions.as_ref().is_some_and(unread_predictions),
        ),
        ("aggregate", aggregate.is_some_and(|value| value != mode)),
        ("features", features.is_some() && !reads_features),
        ("sources", sources.is_some() && mode != "sources"),
        (
            "concat",
            concat.is_some_and(|value| value != true)
                || (inner.contains_key("concat") && mode != "concat"),
        ),
        ("selectors", !selectors.is_empty() && !reads_predictions),
        (
            "test_aggregation",
            test_aggregation.is_some() && !reads_predictions,
        ),
    ] {
        if unread {
            return Err(compat_refusal(
                &inner_path,
                key,
                CompatDslRefusalReason::UnconsumedKey,
                format!("merge mode `{mode}` does not read this `{key}` value"),
            ));
        }
    }
    let predictions = match proba {
        Some(proba) => Some(with_proba(predictions, proba, &inner_path)?),
        None => predictions,
    };
    let chosen = predictions
        .map(|value| compat_prediction_selectors(&value, before, branch, &inner_path))
        .transpose()?
        .unwrap_or_default();
    if !chosen.is_empty() {
        if !selectors.is_empty() {
            return Err(compat_refusal(
                &inner_path,
                "selectors",
                CompatDslRefusalReason::UnconsumedKey,
                "`predictions` and `selectors` both choose the predictions".to_string(),
            ));
        }
        selectors = chosen;
    }
    let mut feature_branches = features
        .map(|value| compat_merge_branches(&value, branch, &format!("{inner_path}.features")))
        .transpose()?
        .flatten()
        .unwrap_or_default();
    let reads_undivided_data = mode == "all" && branch.is_none();
    if feature_branches.is_empty() && reads_features && inner.contains_key("predictions") {
        if let (false, Some(branch)) = (selectors.is_empty(), branch) {
            // Name every branch, so that the selectors restrict the predictions only.
            feature_branches = branch.branches.iter().map(|body| body.id.clone()).collect();
        }
    }
    let output_as = compat_merge_field::<String>(object, inner, &["output_as"], path)?
        .map(|value| compat_merge_output_as(&value))
        .transpose()?
        .unwrap_or_else(|| match compat_merge_output_for_mode(&mode) {
            // The next step reads the merged predictions as its features.
            PipelineDslMergeOutput::Predictions if followed => PipelineDslMergeOutput::Features,
            output => output,
        });
    let on_missing: Option<String> = compat_merge_field(object, inner, &["on_missing"], path)?;
    let known = [None, Some("error"), Some("warn"), Some("skip")];
    if !known.contains(&on_missing.as_deref()) {
        return Err(DagMlError::GraphValidation(format!(
            "{path}: on_missing: write `error`, `warn` or `skip`"
        )));
    }
    Ok(CompatMerge {
        include_original_data: compat_merge_field(
            object,
            inner,
            &["include_original_data", "include_original"],
            path,
        )?
        .unwrap_or(mode == "predictions_plus_original" || reads_undivided_data),
        on_missing,
        mode: match mode.as_str() {
            "mean" | "average" => "fusion".into(),
            "proba_mean" => "fusion_proba_mean".into(),
            _ => mode,
        },
        output_as,
        selectors,
        feature_branches,
        reads_undivided_data,
        test_aggregation,
    })
}
/// `true` and `auto` take the merge that fits the branch step.
fn auto_merge_mode(branch: Option<&PipelineDslBranchStep>, path: &str) -> Result<String> {
    let branch = branch.ok_or_else(|| {
        DagMlError::GraphValidation(format!("{path}.merge needs a branch step just before it"))
    })?;
    Ok(match branch.mode {
        PipelineDslBranchMode::Duplication => "features",
        PipelineDslBranchMode::BySource => "sources",
        _ => "concat",
    }
    .to_string())
}
/// Branch ids named by a merge; `None` means every branch.
fn compat_merge_branches(
    value: &serde_json::Value,
    branch: Option<&PipelineDslBranchStep>,
    path: &str,
) -> Result<Option<Vec<String>>> {
    match value {
        serde_json::Value::Bool(true) => Ok(None),
        serde_json::Value::String(all) if all == "all" => Ok(None),
        serde_json::Value::Array(references) if !references.is_empty() => references
            .iter()
            .map(|reference| compat_merge_branch(reference, branch, path))
            .collect::<Result<_>>()
            .map(Some),
        serde_json::Value::Object(object) if object.contains_key("branches") => {
            warn_unread_keys(object, &["branches"], path, "merge")?;
            compat_merge_branches(&object["branches"], branch, path)
        }
        _ => Err(DagMlError::GraphValidation(format!(
            "{path} must be `all`, a non-empty list of branches or a mapping with `branches`"
        ))),
    }
}
/// The branches of a whole `branch` value written as an `_or_`: one branch per choice, in the order
/// of the ordered template. A search cannot replace them, because every choice is kept.
pub(crate) fn generated_branches(
    branch: &serde_json::Value,
    path: &str,
) -> Result<Option<serde_json::Value>> {
    let Some(generator) = branch.as_object() else {
        return Ok(None);
    };
    if !generator.contains_key("_or_")
        || keeps_or_as_branch(generator)
        || generator
            .keys()
            .any(|key| key != "_or_" && !COMPAT_SELECTION_KEYS.contains(&key.as_str()))
    {
        return Ok(None);
    }
    refuse_nested_sampling(branch, path)?;
    let choices = template::choices(branch)
        .map_err(|error| DagMlError::GraphValidation(format!("{path}: {error}")))?;
    let bodies = choices
        .into_iter()
        .map(|choice| serde_json::Value::Array(branch_body_steps(choice)))
        .collect();
    Ok(Some(serde_json::Value::Array(bodies)))
}
/// One choice, or models that all read the same data, are the same fits in one branch named
/// `_or_`. Published releases compile them so.
pub(crate) fn keeps_or_as_branch(branch: &serde_json::Map<String, serde_json::Value>) -> bool {
    branch.len() == 1
        && branch
            .get("_or_")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|choices| choices.len() == 1 || choices.iter().all(is_compat_model_value))
}
/// True for the shorthand forms of a model step.
pub(crate) fn is_compat_model_value(value: &serde_json::Value) -> bool {
    value.get("kind").is_none()
        && (value.get("model").is_some()
            || (compat_plain_operator_kind(value) == CompatPlainOperatorKind::Model
                && value.as_object().is_none_or(|object| {
                    !object
                        .keys()
                        .any(|key| COMPAT_STEP_KEYWORDS.contains(&key.as_str()))
                })))
}
fn branch_body_steps(body: serde_json::Value) -> Vec<serde_json::Value> {
    match body {
        serde_json::Value::Null => Vec::new(),
        serde_json::Value::Array(steps) => steps,
        step => vec![step],
    }
}
/// Nest consecutive branch steps: every branch of the first one continues with every branch of the
/// next one, the first varying slowest. Models inside the first step end its branches, so such a
/// step stays independent. The nested step takes the position of the last one.
///
/// Returns, for each value that holds the steps of other ones, the place of these first steps in
/// each of its lists.
pub(crate) fn nest_consecutive_branches(
    values: &mut [serde_json::Value],
) -> BTreeMap<usize, Vec<Vec<usize>>> {
    let mut previous: Option<usize> = None;
    let mut places = BTreeMap::<usize, Vec<Vec<usize>>>::new();
    for index in 0..values.len() {
        if values[index].is_null() {
            continue;
        }
        if let Some(first) = previous {
            if let Some((branches, prefixes)) = nested_branches(&values[first], &values[index]) {
                let known = places.remove(&first).unwrap_or_default();
                let lists = prefixes.into_iter().map(|(outer, count)| {
                    let mut list = known.get(outer).cloned().unwrap_or_default();
                    list.resize(count, first);
                    list
                });
                places.insert(index, lists.collect());
                values[first] = serde_json::Value::Null;
                values[index] = serde_json::json!({ "branch": branches });
            }
        }
        previous = Some(index);
    }
    places
}
/// The branches of both steps in one, with the outer branch of each and the number of its steps.
fn nested_branches(
    first: &serde_json::Value,
    second: &serde_json::Value,
) -> Option<(serde_json::Value, Vec<(usize, usize)>)> {
    let (first, second) = (plain_branches(first)?, plain_branches(second)?);
    if !first
        .iter()
        .all(|(_, steps)| steps.iter().all(is_plain_transform))
        // A copied search would choose separately in every copy.
        || (first.len() > 1
            && second
                .iter()
                .any(|(_, steps)| steps.iter().any(contains_generator)))
    {
        return None;
    }
    let mut named = serde_json::Map::new();
    let mut listed = Vec::new();
    let mut prefixes = Vec::new();
    for (at, (outer, prefix)) in first.iter().enumerate() {
        let count = prefix.iter().filter(|step| !step.is_null()).count();
        for (inner, steps) in &second {
            let steps: serde_json::Value = [prefix.as_slice(), steps.as_slice()].concat().into();
            if let (Some(outer), Some(inner)) = (outer, inner) {
                named.insert(format!("{outer}_{inner}"), steps.clone());
            }
            listed.push(steps);
            prefixes.push((at, count));
        }
    }
    let branches = if named.len() == listed.len() {
        named.into()
    } else {
        listed.into()
    };
    Some((branches, prefixes))
}
/// Name and steps of every branch of a step that holds a list or a mapping of branches only.
fn plain_branches(
    value: &serde_json::Value,
) -> Option<Vec<(Option<String>, Vec<serde_json::Value>)>> {
    let object = value.as_object()?;
    if object
        .keys()
        .any(|key| key != "branch" && !COMPAT_COMMENT_KEYS.contains(&key.as_str()))
    {
        return None;
    }
    let branches: Vec<_> = match object.get("branch")? {
        serde_json::Value::Array(bodies) if bodies.iter().all(|body| body.get("id").is_none()) => {
            bodies
                .iter()
                .map(|body| (None, branch_body_steps(body.clone())))
                .collect()
        }
        serde_json::Value::Object(bodies)
            if !bodies.iter().any(|(name, body)| {
                is_reserved_branch_name(name)
                    || name == "branches"
                    || !body.is_array() && matches!(name.as_str(), "mode" | "selector" | "metadata")
            }) =>
        {
            bodies
                .iter()
                .map(|(name, body)| (Some(name.clone()), branch_body_steps(body.clone())))
                .collect()
        }
        _ => return None,
    };
    (!branches.is_empty()).then_some(branches)
}
fn is_plain_transform(step: &serde_json::Value) -> bool {
    match step {
        serde_json::Value::Null => true,
        serde_json::Value::String(_) => {
            compat_plain_operator_kind(step) == CompatPlainOperatorKind::Transform
        }
        serde_json::Value::Object(object) => {
            compat_plain_operator_kind(step) == CompatPlainOperatorKind::Transform
                && !object.keys().any(|key| {
                    matches!(key.as_str(), "kind" | "id")
                        || COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str())
                        || (COMPAT_STEP_KEYWORDS.contains(&key.as_str())
                            && !compat_operator_keyword_aliases("preprocessing")
                                .contains(&key.as_str()))
                })
        }
        _ => false,
    }
}
fn contains_generator(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(object) => object.iter().any(|(key, item)| {
            COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()) || contains_generator(item)
        }),
        serde_json::Value::Array(items) => items.iter().any(contains_generator),
        _ => false,
    }
}
/// Sort the keys of every object. With `written_branch_order`, the names in a `branch` mapping keep
/// their order, which is the order of the joined columns.
pub(crate) fn sort_objects(value: &mut serde_json::Value, written_branch_order: bool) {
    match value {
        serde_json::Value::Array(values) => {
            for value in values {
                sort_objects(value, written_branch_order);
            }
        }
        serde_json::Value::Object(object) => {
            object.sort_keys();
            for (key, value) in object.iter_mut() {
                match value {
                    serde_json::Value::Object(branches)
                        if written_branch_order && key == "branch" =>
                    {
                        for body in branches.values_mut() {
                            sort_objects(body, written_branch_order);
                        }
                    }
                    value => sort_objects(value, written_branch_order),
                }
            }
        }
        _ => {}
    }
}
/// Replace the positions in a merge of named branches by the branch names. A position follows the
/// written order, which the lowering may not keep: see [`sort_objects`].
pub(crate) fn name_merged_branch_positions(values: &mut [serde_json::Value]) {
    let mut names: Option<Vec<String>> = None;
    for value in values {
        if let Some(branches) = value.get("branch") {
            let groups = |branches: &&serde_json::Map<String, serde_json::Value>| {
                branches.keys().any(|key| key.starts_with("by_"))
            };
            let named = branches.as_object();
            // The branches of groups or sources have their names below `steps`.
            names = named
                .filter(groups)
                .map_or(named, |branches| branches.get("steps")?.as_object())
                .filter(|branches| !branches.contains_key("branches"))
                .map(|branches| branches.keys().cloned().collect());
        }
        let merge = value
            .get_mut("merge")
            .and_then(|merge| merge.as_object_mut());
        if let (Some(names), Some(merge)) = (&names, merge) {
            for key in ["predictions", "features"] {
                let items = match merge.get_mut(key) {
                    Some(serde_json::Value::Array(items)) => items.as_mut_slice(),
                    Some(item) => std::slice::from_mut(item),
                    None => continue,
                };
                for item in items {
                    let reference = match item {
                        serde_json::Value::Object(selection) => match selection.get_mut("branch") {
                            Some(reference) => reference,
                            None => continue,
                        },
                        reference => reference,
                    };
                    let position = reference.as_u64().and_then(|n| usize::try_from(n).ok());
                    if let Some(name) = position.and_then(|position| names.get(position)) {
                        *reference = name.clone().into();
                    }
                }
            }
        }
        // Nested lists, while their objects still have the written order.
        name_nested_branch_positions(value);
    }
}
fn name_nested_branch_positions(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Array(values) => name_merged_branch_positions(values),
        serde_json::Value::Object(object) => {
            object.values_mut().for_each(name_nested_branch_positions)
        }
        _ => {}
    }
}
/// Resolve a branch position or name.
fn compat_merge_branch(
    reference: &serde_json::Value,
    branch: Option<&PipelineDslBranchStep>,
    path: &str,
) -> Result<String> {
    let bodies = branch.map_or(&[][..], |branch| &branch.branches);
    let position = match reference {
        serde_json::Value::Number(number) => number
            .as_u64()
            .and_then(|position| usize::try_from(position).ok()),
        serde_json::Value::String(name) => bodies
            .iter()
            .position(|body| written_branch_name(body) == name)
            .or_else(|| bodies.iter().position(|body| body.id == *name)),
        _ => None,
    };
    position
        .and_then(|position| bodies.get(position))
        .map(|body| body.id.clone())
        .ok_or_else(|| {
            DagMlError::GraphValidation(format!(
                "{path} names branch `{reference}`, which the branch step just before the merge does not have"
            ))
        })
}
/// Selectors of a `predictions` value; empty means every prediction.
pub(crate) fn compat_prediction_selectors(
    value: &serde_json::Value,
    before: &[PipelineDslStep],
    branch: Option<&PipelineDslBranchStep>,
    path: &str,
) -> Result<Vec<PipelineDslMergeSelector>> {
    let path = format!("{path}.predictions");
    if let Some(options) = value.as_object() {
        let entries = prediction_entries(options, branch.is_some(), &path)?.into_iter();
        let entry =
            |entry: serde_json::Value| compat_prediction_selector(&entry, before, branch, &path);
        return entries.map(entry).collect();
    }
    if let Some(items) = value
        .as_array()
        .filter(|items| items.iter().any(serde_json::Value::is_object))
    {
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                compat_prediction_selector(item, before, branch, &format!("{path}[{index}]"))
            })
            .collect();
    }
    let selector = |branch, select| PipelineDslMergeSelector {
        input_name: None,
        branch,
        model: None,
        select: Some(select),
        metric: None,
        aggregate: None,
        metadata: BTreeMap::new(),
    };
    // Without a branch to close, a list names the models before the merge.
    if let (None, Some(names)) = (branch, value.as_array()) {
        let models = compat_model_ids(names, true, before, &path)?;
        return Ok(vec![selector(None, models)]);
    }
    Ok(compat_merge_branches(value, branch, &path)?
        .unwrap_or_default()
        .into_iter()
        .map(|branch| selector(Some(branch), "all".into()))
        .collect())
}
/// The `predictions` of a merge with the `proba` that stands beside them.
fn with_proba(
    predictions: Option<serde_json::Value>,
    proba: serde_json::Value,
    path: &str,
) -> Result<serde_json::Value> {
    let mut options = match predictions {
        Some(serde_json::Value::Object(options)) => options,
        Some(serde_json::Value::Array(items)) if items.iter().any(serde_json::Value::is_object) => {
            let detail = "`predictions` has an entry for each branch: write `proba` in the entries";
            return Err(refuse(path, "proba", detail));
        }
        written => {
            let branches = written.unwrap_or_else(|| "all".into());
            serde_json::Map::from_iter([("branches".to_string(), branches)])
        }
    };
    if options.insert("proba".into(), proba).is_some() {
        return Err(refuse(
            path,
            "proba",
            "it is also in `predictions`: write it once",
        ));
    }
    Ok(options.into())
}
/// `{"branches", "models", "proba"}` as entries that say the same of each chosen branch. Without
/// a branch before the merge, `branches` has the names of the models.
fn prediction_entries(
    options: &serde_json::Map<String, serde_json::Value>,
    after_branch: bool,
    path: &str,
) -> Result<Vec<serde_json::Value>> {
    refuse_unread_keys(options, &["branches", "models", "proba"], path, "merge")?;
    let given = |key: &str| options.get(key).filter(|value| !value.is_null());
    let chosen = |key: &str| given(key).filter(|value| *value != "all" && *value != true);
    let (branches, models) = (chosen("branches"), chosen("models"));
    let mut entry = serde_json::Map::new();
    if let Some(proba) = given("proba") {
        entry.insert("proba".into(), proba.clone());
    }
    let one = |key: &str, value: &serde_json::Value| {
        let mut entry = entry.clone();
        entry.insert(key.into(), value.clone());
        serde_json::Value::Object(entry)
    };
    match (branches, models) {
        (None, None) if entry.is_empty() => Ok(Vec::new()),
        (None, None) => Ok(vec![entry.into()]),
        (None, Some(models)) => Ok(vec![one("select", models)]),
        (Some(names), None) if !after_branch => Ok(vec![one("select", names)]),
        (Some(serde_json::Value::Array(branches)), None) if !branches.is_empty() => Ok(branches
            .iter()
            .map(|branch| one("branch", branch))
            .collect()),
        (Some(_), Some(_)) => {
            let detail = "for some models of some branches, write a list with `{\"branch\": ..., \"select\": [...]}` for each branch";
            Err(refuse(path, "models", detail))
        }
        (Some(_), None) => Err(refuse(
            path,
            "branches",
            "write `all` or a list of branches",
        )),
    }
}
/// The models that `names` lists, in that order, as `{"models": [node ids]}`. Models that share a
/// name are all read. Without `strict`, a name that no model has is left out.
fn compat_model_ids(
    names: &[serde_json::Value],
    strict: bool,
    steps: &[PipelineDslStep],
    path: &str,
) -> Result<serde_json::Value> {
    let mut models = Vec::new();
    named_models(steps, &mut models);
    let mut ids = Vec::new();
    for name in names {
        let named = models.iter().filter(|(model, _)| name == model.as_str());
        let named = named.map(|(_, id)| *id).collect::<Vec<_>>();
        if named.is_empty() && !strict {
            continue;
        }
        if named.is_empty() || named.iter().any(|id| ids.contains(id)) {
            let detail = ["is listed twice", "is no model before this merge"];
            let known = models.iter().map(|(name, _)| name.as_str());
            return Err(DagMlError::GraphValidation(format!(
                "{path}: {name} {}; the models here: {}. A step is a model when it is written `{{\"model\": ...}}`",
                detail[usize::from(named.is_empty())],
                known.collect::<Vec<_>>().join(", ")
            )));
        }
        ids.extend(named);
    }
    Ok(serde_json::json!({ "models": ids }))
}
fn named_models<'a>(steps: &'a [PipelineDslStep], models: &mut Vec<(String, &'a NodeId)>) {
    for step in steps {
        let (id, operator, metadata) = match step {
            PipelineDslStep::Model(step) => (&step.id, &step.operator, &step.metadata),
            PipelineDslStep::MergeModel(step) => (&step.id, &step.operator, &step.metadata),
            PipelineDslStep::Sequential(step) => {
                named_models(&step.steps, models);
                continue;
            }
            PipelineDslStep::Branch(step) => {
                for branch in &step.branches {
                    named_models(&branch.steps, models);
                }
                continue;
            }
            _ => continue,
        };
        models.push((model_name(id, operator, metadata), id));
    }
}
/// The written `name` of a model, or else the last part of its class.
pub(crate) fn model_name(
    id: &NodeId,
    operator: &serde_json::Value,
    metadata: &BTreeMap<String, serde_json::Value>,
) -> String {
    let given = metadata.get("dsl_name").and_then(|name| name.as_str());
    let name = given.or_else(|| class_name(operator));
    name.unwrap_or(id.as_str()).to_string()
}
/// The last part of the class of an operator.
pub(crate) fn class_name(operator: &serde_json::Value) -> Option<&str> {
    let class = operator.get("class").unwrap_or(operator).as_str();
    class.and_then(|class| class.rsplit(['.', ':']).next())
}
/// One `{branch, select, metric, aggregate, weight_metric, proba}` entry. Without `branch` it reads
/// the models of every branch, or else those before the merge; names are those of any earlier model.
fn compat_prediction_selector(
    item: &serde_json::Value,
    before: &[PipelineDslStep],
    branch: Option<&PipelineDslBranchStep>,
    path: &str,
) -> Result<PipelineDslMergeSelector> {
    let refuse = |key: &str, detail: &str| {
        Err(compat_refusal(
            path,
            key,
            CompatDslRefusalReason::UnconsumedKey,
            detail.to_string(),
        ))
    };
    let object = item.as_object().ok_or_else(|| {
        DagMlError::GraphValidation(format!("{path} must be a mapping like the other entries"))
    })?;
    refuse_unread_keys(
        object,
        &[
            "branch",
            "select",
            "metric",
            "aggregate",
            "weight_metric",
            "proba",
        ],
        path,
        "a prediction selector",
    )?;
    // A model that reads the branches can stand between them and this merge.
    let last = before.iter().rev();
    let last = last.map_while(|step| match step {
        PipelineDslStep::MergeModel(_) => Some(None),
        PipelineDslStep::Branch(branch) => Some(Some(branch)),
        _ => None,
    });
    let named = branch.or_else(|| last.flatten().next());
    let branch_id = object
        .get("branch")
        .map(|reference| compat_merge_branch(reference, named, path))
        .transpose()?;
    let body = |id: &String| named?.branches.iter().find(|body| &body.id == id);
    let models = match branch_id.as_ref().and_then(body) {
        Some(body) => &body.steps,
        None if branch.is_some() => &before[before.len() - 1..],
        None => before,
    };
    let mut select = object
        .get("select")
        .cloned()
        .unwrap_or_else(|| "all".into());
    let at = format!("{path}.select");
    // `{"names": [...], "strict": false}` leaves out the names that no model has.
    let mut strict = true;
    if let Some(written) = select
        .as_object()
        .filter(|select| select.contains_key("names"))
    {
        refuse_unread_keys(written, &["names", "strict"], &at, "a choice by name")?;
        strict = optional_object_field(written, "strict")?.unwrap_or(true);
        let names: Vec<String> = optional_object_field(written, "names")?.unwrap_or_default();
        select = names.into();
    }
    if let Some(names) = select.as_array() {
        let named = if branch_id.is_some() { models } else { before };
        select = compat_model_ids(names, strict, named, &at)?;
    }
    let top_k = select.get("top_k").and_then(serde_json::Value::as_u64);
    let models = prediction_count(models);
    if models > 0 && top_k.is_some_and(|top_k| top_k > models as u64) {
        emit_compat_dsl_warning(path, "select", "the branch has fewer models: all are read");
        select = "all".into();
    }
    let mut metric: Option<String> = optional_object_field(object, "metric")?;
    if let Some(weight_metric) = optional_object_field::<String>(object, "weight_metric")? {
        // One native selector has one metric for its ranking and its weights.
        if select != "all" && metric.as_ref() != Some(&weight_metric) {
            return refuse(
                "weight_metric",
                "a selector cannot rank with one metric and weight with another",
            );
        }
        metric = Some(weight_metric);
    }
    let aggregate = match optional_object_field::<String>(object, "aggregate")?.as_deref() {
        None | Some("separate") => None,
        Some(operation @ ("mean" | "weighted_mean" | "proba_mean")) => Some(operation.to_string()),
        Some(_) => {
            return refuse(
                "aggregate",
                "write `separate`, `mean`, `weighted_mean` or `proba_mean`",
            )
        }
    };
    let mut metadata = BTreeMap::new();
    if let Some(proba) = optional_object_field::<bool>(object, "proba")? {
        if !proba && aggregate.as_deref() == Some("proba_mean") {
            return refuse("proba", "`aggregate: proba_mean` reads probabilities");
        }
        let output = ["label", "proba"][usize::from(proba)];
        metadata.insert("prediction_output".to_string(), output.into());
    }
    Ok(PipelineDslMergeSelector {
        input_name: None,
        branch: branch_id,
        model: None,
        select: Some(select),
        metric,
        aggregate,
        metadata,
    })
}
pub(crate) fn compat_merge_output_for_mode(mode: &str) -> PipelineDslMergeOutput {
    match mode {
        "predictions" | "prediction" | "mean" | "average" => PipelineDslMergeOutput::Predictions,
        "sources" | "source" => PipelineDslMergeOutput::Sources,
        _ => PipelineDslMergeOutput::Features,
    }
}
pub(crate) fn compat_merge_output_as(value: &str) -> Result<PipelineDslMergeOutput> {
    match value {
        "features" | "feature" => Ok(PipelineDslMergeOutput::Features),
        "predictions" | "prediction" => Ok(PipelineDslMergeOutput::Predictions),
        "sources" | "source" => Ok(PipelineDslMergeOutput::Sources),
        other => Err(DagMlError::GraphValidation(format!(
            "unsupported nirs4all merge output_as `{other}`"
        ))),
    }
}
pub(crate) fn validate_compat_merge_mode(mode: &str) -> Result<()> {
    match mode {
        "predictions"
        | "prediction"
        | "sources"
        | "source"
        | "features"
        | "feature"
        | "concat"
        | "all"
        | "mixed"
        | "mean"
        | "average"
        | "proba_mean"
        | "predictions_plus_original" => {}
        "weighted_mean" => {
            return Err(DagMlError::GraphValidation(format!(
                "nirs4all merge `{mode}` over all branches is not supported: write `mean`, or a model after `merge: predictions`"
            )));
        }
        other => {
            return Err(DagMlError::GraphValidation(format!(
                "unsupported nirs4all merge mode `{other}`"
            )));
        }
    }
    Ok(())
}
pub(crate) fn compat_generator_metadata(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<BTreeMap<String, serde_json::Value>> {
    let mut metadata: BTreeMap<String, serde_json::Value> =
        optional_object_field(object, "metadata")?.unwrap_or_default();
    metadata.insert(
        "dsl_compat_generator".to_string(),
        serde_json::Value::String(key.to_string()),
    );
    Ok(metadata)
}
/// Lower the constraint keywords of a generator. As in the ordered template, a group names an
/// option by its content; it may also use the explicit `id` of the option. `options` holds the
/// branch id and the content of every option. An unknown name is refused when the generator is
/// compiled.
pub(crate) fn compat_option_constraints(
    object: &serde_json::Map<String, serde_json::Value>,
    options: &[(String, serde_json::Value)],
    path: &str,
) -> Result<Option<PipelineDslGeneratorConstraints>> {
    let groups = |key: &str| -> Result<Vec<Vec<String>>> {
        let groups: Vec<Vec<serde_json::Value>> =
            optional_object_field(object, key)?.unwrap_or_default();
        groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|member| compat_option_id(member, options, &format!("{path}.{key}")))
                    .collect()
            })
            .collect()
    };
    let constraints = PipelineDslGeneratorConstraints {
        mutex: groups("_mutex_")?,
        requires: groups("_requires_")?,
        exclude: groups("_exclude_")?,
    };
    Ok((!constraints.is_empty()).then_some(constraints))
}
fn compat_option_id(
    member: &serde_json::Value,
    options: &[(String, serde_json::Value)],
    path: &str,
) -> Result<String> {
    for (id, option) in options {
        if same_compat_option(option, member, path)? {
            return Ok(id.clone());
        }
    }
    member.as_str().map(str::to_string).ok_or_else(|| {
        DagMlError::GraphValidation(format!("{path} names `{member}`, which is not an option"))
    })
}
fn same_compat_option(
    left: &serde_json::Value,
    right: &serde_json::Value,
    path: &str,
) -> Result<bool> {
    template::same_option(left, right)
        .map_err(|error| DagMlError::GraphValidation(format!("{path}: {error}")))
}
/// Branch id and content of every option of a generator. Options with the same content share one
/// id when the generator has constraints, because the constraints compare contents.
pub(crate) fn compat_generator_options(
    object: &serde_json::Map<String, serde_json::Value>,
    options: &[serde_json::Value],
    path: &str,
) -> Result<Vec<(String, serde_json::Value)>> {
    let constrained = has_compat_constraints(object);
    let mut named: Vec<(String, serde_json::Value)> = Vec::with_capacity(options.len());
    for (index, option) in options.iter().enumerate() {
        let mut id = compat_branch_id(option, "choice", index);
        for (known, content) in named.iter().filter(|_| constrained) {
            if same_compat_option(content, option, path)? {
                id.clone_from(known);
                break;
            }
        }
        named.push((id, option.clone()));
    }
    Ok(named)
}
pub(crate) fn has_compat_constraints(object: &serde_json::Map<String, serde_json::Value>) -> bool {
    ["_mutex_", "_requires_", "_exclude_"]
        .iter()
        .any(|key| object.get(*key).is_some_and(|value| !value.is_null()))
}
/// The `id` of a branch or of a choice, or its `kind` and its place: `branch_0`, `choice0`.
pub(crate) fn compat_branch_id(value: &serde_json::Value, kind: &str, index: usize) -> String {
    value
        .as_object()
        .and_then(|object| object.get("id"))
        .and_then(serde_json::Value::as_str)
        .map(|id| sanitize_branch_id(id, index))
        .unwrap_or_else(|| format!("{kind}{index}"))
}
/// A free id for the branch `name`, and the metadata that keep this name when the id is another text.
pub(crate) fn named_branch(
    name: &str,
    before: &[PipelineDslBranch],
) -> (String, BTreeMap<String, serde_json::Value>) {
    let mut id = sanitize_branch_id(name, before.len());
    let taken = |id: &str| before.iter().find(|branch| branch.id == id);
    if taken(&id).is_some_and(|branch| written_branch_name(branch) != name) {
        let mut free = (2..).map(|number| format!("{id}_{number}"));
        id = free.find(|id| taken(id).is_none()).unwrap_or(id.clone());
    }
    let written = (id != name).then(|| (BRANCH_NAME.to_string(), name.into()));
    (id, BTreeMap::from_iter(written))
}
/// The name of a branch as the user wrote it.
pub(crate) fn written_branch_name(branch: &PipelineDslBranch) -> &str {
    let name = branch.metadata.get(BRANCH_NAME);
    name.and_then(serde_json::Value::as_str)
        .unwrap_or(&branch.id)
}
pub(crate) fn sanitize_branch_id(input: &str, index: usize) -> String {
    if validate_branch_id(input).is_ok() {
        return input.to_string();
    }
    let sanitized = sanitize_generation_label(input);
    if sanitized == "value" {
        format!("branch{index}")
    } else {
        sanitized
    }
}
pub(crate) fn step_has_prediction(step: &PipelineDslStep) -> bool {
    match step {
        PipelineDslStep::Model(_) | PipelineDslStep::Tuner(_) | PipelineDslStep::MergeModel(_) => {
            true
        }
        PipelineDslStep::Merge(step) => step.output_as == PipelineDslMergeOutput::Predictions,
        PipelineDslStep::Branch(step) => step
            .branches
            .iter()
            .any(|branch| branch.steps.iter().any(step_has_prediction)),
        PipelineDslStep::Generator(step) => generator_step_has_prediction(step),
        PipelineDslStep::Sequential(step) => step.steps.iter().any(step_has_prediction),
        _ => false,
    }
}
/// Number of predictions that these steps hand to a following merge.
fn prediction_count(steps: &[PipelineDslStep]) -> usize {
    steps.iter().fold(0, |count, step| match step {
        PipelineDslStep::Model(_) | PipelineDslStep::Tuner(_) => count + 1,
        PipelineDslStep::MergeModel(_) => 1,
        PipelineDslStep::Merge(step) => {
            usize::from(step.output_as == PipelineDslMergeOutput::Predictions)
        }
        PipelineDslStep::Branch(step) => step
            .branches
            .iter()
            .fold(count, |sum, branch| sum + prediction_count(&branch.steps)),
        PipelineDslStep::Generator(step) => {
            // The compiler reports a generator that cannot expand.
            let choices = expand_generator_sequences(step).unwrap_or_default();
            let made = choices.iter().map(|choice| prediction_count(&choice.steps));
            count + made.sum::<usize>()
        }
        PipelineDslStep::Sequential(step) => count + prediction_count(&step.steps),
        _ => count,
    })
}
pub(crate) fn generator_step_has_prediction(generator: &PipelineDslGeneratorStep) -> bool {
    generator
        .branches
        .iter()
        .any(|branch| branch.steps.iter().any(step_has_prediction))
        || generator.stages.iter().any(|stage| {
            stage
                .branches
                .iter()
                .any(|branch| branch.steps.iter().any(step_has_prediction))
        })
        // A generator that carries a fixed model tail (ADR-17 item 5 slice B) already terminates each
        // survivor in a prediction, so it is NOT a data-only generator — it must never be fused with a
        // following model (the fusion drops constraints + rejects pick). Treat the tail like a branch.
        || generator.tail.iter().any(step_has_prediction)
}
/// Turn a data-only generator into stages of the fused cartesian generator. The fused generator
/// enumerates every stage combination, so a generator whose selection or constraints would be lost
/// is refused. A `count` caps the search only: every combination runs without it.
pub(crate) fn generator_to_cartesian_stages(
    generator: PipelineDslGeneratorStep,
    path: &str,
) -> Result<Vec<PipelineDslGeneratorStage>> {
    let selects = generator.pick.is_some() || generator.arrange.is_some();
    // Constraints compare the options of one selection; a single option always satisfies them.
    let single_option = generator.mode == PipelineDslGeneratorMode::Or && !selects;
    let constraints = generator.constraints.as_ref().filter(|_| !single_option);
    if single_option && generator.constraints.is_some() {
        emit_compat_dsl_warning(path, "constraints", "each pipeline holds a single option");
    }
    let dropped = [
        ("pick", generator.pick.is_some()),
        ("arrange", generator.arrange.is_some()),
        ("then_pick", generator.then_pick.is_some()),
        ("then_arrange", generator.then_arrange.is_some()),
        ("_mutex_", constraints.is_some_and(|c| !c.mutex.is_empty())),
        (
            "_requires_",
            constraints.is_some_and(|c| !c.requires.is_empty()),
        ),
        (
            "_exclude_",
            constraints.is_some_and(|c| !c.exclude.is_empty()),
        ),
    ];
    if let Some((key, _)) = dropped.iter().find(|(_, present)| *present) {
        return Err(compat_refusal(
            path,
            key,
            CompatDslRefusalReason::UnconsumedKey,
            format!(
                "data-only generator `{}` cannot be fused with the downstream model when `{key}` is present; put the model inside each choice or expand the recipe with the ordered template (profile ordered-python-v1)",
                generator.id
            ),
        ));
    }
    if generator.count.is_some() {
        emit_compat_dsl_warning(path, "count", "every option runs with the following model");
    }
    match generator.mode {
        PipelineDslGeneratorMode::Cartesian => Ok(generator.stages),
        PipelineDslGeneratorMode::Or => Ok(vec![PipelineDslGeneratorStage {
            id: sanitize_generation_label(generator.id.as_str()),
            selector: None,
            metadata: generator.metadata,
            branches: generator.branches,
        }]),
    }
}
pub(crate) fn single_stage(
    id: String,
    branch_id: &str,
    steps: Vec<PipelineDslStep>,
) -> PipelineDslGeneratorStage {
    PipelineDslGeneratorStage {
        id,
        selector: None,
        metadata: BTreeMap::new(),
        branches: vec![PipelineDslBranch {
            id: branch_id.to_string(),
            selector: None,
            metadata: BTreeMap::new(),
            steps,
        }],
    }
}
pub(crate) fn combined_cartesian_generator(
    id: NodeId,
    stages: Vec<PipelineDslGeneratorStage>,
) -> PipelineDslGeneratorStep {
    PipelineDslGeneratorStep {
        id,
        mode: PipelineDslGeneratorMode::Cartesian,
        branches: Vec::new(),
        stages,
        pick: None,
        arrange: None,
        then_pick: None,
        then_arrange: None,
        count: None,
        constraints: None,
        tail: Vec::new(),
        metadata: BTreeMap::from([(
            "dsl_compat_generator".to_string(),
            serde_json::Value::String("fused_data_to_prediction".to_string()),
        )]),
    }
}
/// Rows of a deterministic `_grid_` or `_zip_`, expanded by the ordered template. Nested
/// generators become values; nested sampling is refused because the structural lowering has no
/// generator seed.
pub(crate) fn compat_mapping_rows(
    keyword: &str,
    value: &serde_json::Value,
    path: &str,
) -> Result<Vec<serde_json::Map<String, serde_json::Value>>> {
    refuse_nested_sampling(value, &format!("{path}.{keyword}"))?;
    let rows = template::mapping_rows(keyword, value)
        .map_err(|error| DagMlError::GraphValidation(format!("{path}: {error}")))?;
    if rows.first().is_none_or(serde_json::Map::is_empty) {
        return Err(DagMlError::GraphValidation(format!(
            "{path}.{keyword} has no parameter values"
        )));
    }
    Ok(rows)
}
pub(crate) fn compat_grid_rows(
    value: &serde_json::Value,
    path: &str,
) -> Result<Vec<BTreeMap<String, serde_json::Value>>> {
    Ok(compat_mapping_rows("_grid_", value, path)?
        .into_iter()
        .map(|row| row.into_iter().collect())
        .collect())
}
fn refuse_nested_sampling(value: &serde_json::Value, path: &str) -> Result<()> {
    match value {
        serde_json::Value::Object(object) => {
            let is_generator = COMPAT_GENERATOR_KEYWORDS
                .iter()
                .any(|key| object.contains_key(*key));
            if let Some(key) = COMPAT_STOCHASTIC_KEYS
                .iter()
                .find(|key| is_generator && object.contains_key(**key))
            {
                return Err(compat_stochastic_refusal(path, key));
            }
            object
                .iter()
                .try_for_each(|(key, item)| refuse_nested_sampling(item, &format!("{path}.{key}")))
        }
        serde_json::Value::Array(items) => {
            items.iter().enumerate().try_for_each(|(index, item)| {
                refuse_nested_sampling(item, &format!("{path}[{index}]"))
            })
        }
        _ => Ok(()),
    }
}
/// The swept parameter of a sibling range, `default` when it is not named.
fn compat_swept_param(
    object: &serde_json::Map<String, serde_json::Value>,
    default: &str,
) -> Result<String> {
    Ok(optional_object_field(object, "param")?.unwrap_or_else(|| default.to_string()))
}
/// Read a number of a range mapping under one of its names. The last name wins, as in published
/// releases.
fn compat_range_number(
    spec: &serde_json::Map<String, serde_json::Value>,
    names: &[&str],
    path: &str,
) -> Result<Option<serde_json::Number>> {
    let mut present = names
        .iter()
        .rev()
        .copied()
        .filter(|name| spec.contains_key(*name));
    let Some(name) = present.next() else {
        return Ok(None);
    };
    for other in present {
        emit_compat_dsl_warning(path, other, "another name of the same number is used");
    }
    match &spec[name] {
        serde_json::Value::Number(number) => Ok(Some(number.clone())),
        _ => Err(DagMlError::GraphValidation(format!(
            "{path}.{name} must be numeric"
        ))),
    }
}
/// Bounds and third number of a `_range_` or `_log_range_` declaration, in its list or mapping
/// form. `third` names the step or the number of values.
fn compat_range_spec(
    value: &serde_json::Value,
    third: &[&str],
    optional: &[&str],
    path: &str,
) -> Result<(
    serde_json::Number,
    serde_json::Number,
    Option<serde_json::Number>,
)> {
    let mut numbers = match value {
        serde_json::Value::Array(items) if (2..=3).contains(&items.len()) => items
            .iter()
            .map(|item| match item {
                serde_json::Value::Number(number) => Ok(Some(number.clone())),
                _ => Err(DagMlError::GraphValidation(format!(
                    "{path} values must be numeric"
                ))),
            })
            .collect::<Result<Vec<_>>>()?,
        serde_json::Value::Object(spec) => {
            let names = [&["from", "start", "to", "stop"], third, optional].concat();
            warn_unread_keys(spec, &names, path, "range")?;
            vec![
                compat_range_number(spec, &["from", "start"], path)?,
                compat_range_number(spec, &["to", "stop"], path)?,
                compat_range_number(spec, third, path)?,
            ]
        }
        _ => {
            return Err(DagMlError::GraphValidation(format!(
                "{path} must be [from, to, {}] or a mapping",
                third[0]
            )))
        }
    }
    .into_iter();
    let mut bound = |name: &str| {
        numbers
            .next()
            .flatten()
            .ok_or_else(|| DagMlError::GraphValidation(format!("{path} lacks `{name}`")))
    };
    Ok((bound("from")?, bound("to")?, numbers.next().flatten()))
}
fn finite_number(number: serde_json::Number, path: &str) -> Result<f64> {
    number
        .as_f64()
        .ok_or_else(|| DagMlError::GraphValidation(format!("{path} bound is not finite")))
}
pub(crate) fn compat_range_generator(
    value: &serde_json::Value,
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<PipelineDslParamGenerator> {
    let path = format!("{path}._range_");
    let (start, stop, step) = compat_range_spec(value, &["step"], &[], &path)?;
    Ok(PipelineDslParamGenerator::Range {
        name: optional_object_field(object, "name")?,
        param: compat_swept_param(object, "n_components")?,
        start: finite_number(start, &path)?,
        stop: finite_number(stop, &path)?,
        step: step.map_or(Ok(1.0), |step| finite_number(step, &path))?,
        inclusive: optional_object_field(object, "inclusive")?.unwrap_or(true),
        count: optional_object_field(object, "count")?,
    })
}
pub(crate) fn compat_log_range_generator(
    value: &serde_json::Value,
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<PipelineDslParamGenerator> {
    let path = format!("{path}._log_range_");
    let (start, stop, count) = compat_range_spec(value, &["num", "count"], &["base"], &path)?;
    let count = match (count, value.is_array()) {
        (Some(count), _) => deserialize_value(serde_json::Value::Number(count), &path)?,
        // The ordered template gives a mapping ten values unless it declares `num`.
        (None, false) => 10,
        (None, true) => {
            return Err(DagMlError::GraphValidation(format!(
                "{path} must be [from, to, num]"
            )))
        }
    };
    Ok(PipelineDslParamGenerator::LogRange {
        name: optional_object_field(object, "name")?,
        param: compat_swept_param(object, "alpha")?,
        start: finite_number(start, &path)?,
        stop: finite_number(stop, &path)?,
        count,
        base: value
            .get("base")
            .map(|base| deserialize_value(base.clone(), &path))
            .transpose()?
            .unwrap_or(10.0),
    })
}
/// One axis per parameter, each with the values that the ordered template gives it. The canonical
/// grid enumerates its parameters in name order.
pub(crate) fn compat_grid_param_generator(
    value: &serde_json::Value,
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<PipelineDslParamGenerator> {
    let grid = value
        .as_object()
        .ok_or_else(|| DagMlError::GraphValidation(format!("{path}._grid_ must be an object")))?;
    let params = grid
        .iter()
        .map(|(key, values)| {
            let axis =
                serde_json::Value::Object([(key.clone(), values.clone())].into_iter().collect());
            let mut axis_values = Vec::new();
            for row in compat_mapping_rows("_grid_", &axis, path)? {
                for value in row.into_values() {
                    warn_nested_generators(&value, &format!("{path}._grid_.{key}"));
                    axis_values.push(PipelineDslGeneratorValue::Value(value));
                }
            }
            Ok((key.clone(), axis_values))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(PipelineDslParamGenerator::Grid {
        name: optional_object_field(object, "name")?,
        params,
        count: optional_object_field(object, "count")?,
    })
}
pub(crate) fn compat_zip_variants(
    value: &serde_json::Value,
    path: &str,
) -> Result<Vec<PipelineDslVariantChoice>> {
    // The ordered template stops at the shortest list, which would drop values without a word.
    let mut length = None;
    for (key, values) in value.as_object().into_iter().flatten() {
        let column = compat_mapping_rows("_zip_", &serde_json::json!({ key: values }), path)?.len();
        if *length.get_or_insert(column) != column {
            return Err(DagMlError::GraphValidation(format!(
                "{path}._zip_ arrays must have equal lengths"
            )));
        }
    }
    compat_mapping_rows("_zip_", value, path)?
        .into_iter()
        .enumerate()
        .map(|(index, row)| {
            for (key, value) in &row {
                warn_nested_generators(value, &format!("{path}._zip_.{key}"));
            }
            Ok(PipelineDslVariantChoice {
                label: format!("zip{index}"),
                params: row.into_iter().collect(),
                value: None,
            })
        })
        .collect()
}
/// Rows of a structural `_sample_`: an even grid that includes both ends, on a linear or a
/// logarithmic scale. The ordered template draws random values instead.
pub(crate) fn compat_sample_rows(
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<Vec<BTreeMap<String, serde_json::Value>>> {
    let param_names = if let Some(param) = object.get("param").and_then(serde_json::Value::as_str) {
        vec![param.to_string()]
    } else if let Some(tune) = object.get("tune").and_then(serde_json::Value::as_array) {
        let params = tune
            .iter()
            .map(|value| {
                value.as_str().map(str::to_string).ok_or_else(|| {
                    DagMlError::GraphValidation(format!(
                        "{path}._sample_.tune entries must be strings"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if params.is_empty() {
            return Err(DagMlError::GraphValidation(format!(
                "{path}._sample_.tune cannot be empty"
            )));
        }
        params
    } else {
        return Err(DagMlError::GraphValidation(format!(
            "{path}._sample_ requires `param` or `tune` for deterministic JSON lowering"
        )));
    };
    let from = json_f64(
        object
            .get("from")
            .ok_or_else(|| DagMlError::GraphValidation(format!("{path}._sample_ lacks from")))?,
        path,
        "from",
    )?;
    let to = json_f64(
        object
            .get("to")
            .ok_or_else(|| DagMlError::GraphValidation(format!("{path}._sample_ lacks to")))?,
        path,
        "to",
    )?;
    let count = object
        .get("num")
        .or_else(|| object.get("count"))
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| DagMlError::GraphValidation(format!("{path}._sample_ lacks num/count")))?
        .try_into()
        .map_err(|_| DagMlError::GraphValidation(format!("{path} count exceeds usize")))?;
    if count == 0 || count > 10_000 {
        return Err(DagMlError::GraphValidation(format!(
            "{path}._sample_ count cannot be zero"
        )));
    }
    let distribution = object
        .get("distribution")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("uniform");
    if distribution == "log_uniform" && (from <= 0.0 || to <= 0.0) {
        return Err(DagMlError::GraphValidation(format!(
            "{path}._sample_ log_uniform requires positive from/to"
        )));
    }
    (0..count)
        .map(|index| {
            let ratio = if count == 1 {
                0.0
            } else {
                index as f64 / (count - 1) as f64
            };
            let sampled = match distribution {
                "uniform" => from + (to - from) * ratio,
                "log_uniform" => {
                    let start = from.log10();
                    let stop = to.log10();
                    10f64.powf(start + (stop - start) * ratio)
                }
                other => {
                    return Err(DagMlError::GraphValidation(format!(
                        "{path}._sample_ unsupported deterministic distribution `{other}`"
                    )));
                }
            };
            let sampled = if index == 0 {
                from
            } else if index == count - 1 {
                to
            } else {
                sampled
            };
            let mut row = BTreeMap::new();
            let value = serde_json::Value::Number(
                serde_json::Number::from_f64(sampled).ok_or_else(|| {
                    DagMlError::GraphValidation(format!(
                        "{path}._sample_ produced non-finite value"
                    ))
                })?,
            );
            for param in &param_names {
                row.insert(param.clone(), value.clone());
            }
            Ok(row)
        })
        .collect()
}
pub(crate) fn compat_sample_variants(
    value: &serde_json::Value,
    path: &str,
) -> Result<Vec<PipelineDslVariantChoice>> {
    let object = value
        .as_object()
        .ok_or_else(|| DagMlError::GraphValidation(format!("{path}._sample_ must be an object")))?;
    compat_sample_rows(object, path)?
        .into_iter()
        .enumerate()
        .map(|(index, params)| {
            Ok(PipelineDslVariantChoice {
                label: format!("sample{index}"),
                params,
                value: None,
            })
        })
        .collect()
}
pub(crate) fn json_f64(value: &serde_json::Value, path: &str, field: &str) -> Result<f64> {
    value
        .as_f64()
        .ok_or_else(|| DagMlError::GraphValidation(format!("{path}.{field} must be numeric")))
}
