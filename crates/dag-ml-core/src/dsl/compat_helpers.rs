//! Free helpers backing the nirs4all-compat lowering: field extraction,
//! operator recognition, merge-mode inference, augmentation shape, generator
//! cartesian/range/log-range/grid/zip/sample expansion.

use super::*;
use crate::generation::template::{self, DEFERRED_PREPROCESSING};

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
/// Modifiers the ordered template reads beside a generator keyword.
const COMPAT_GENERATOR_MODIFIERS: [&str; 13] = [
    "param",
    "count",
    "_seed_",
    "_weights_",
    "_tags_",
    "_metadata_",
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
const COMPAT_COMMENT_KEYS: [&str; 3] = ["_comment", "comment", "description"];
/// Wrapper keys read by every operator step besides its keyword and parameter aliases.
pub(crate) const COMPAT_OPERATOR_STEP_KEYS: [&str; 15] = [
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
];
/// Keywords that each declare a step of their own.
pub(crate) const COMPAT_STEP_KEYWORDS: [&str; 27] = [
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
];
/// Names that nirs4all reads as options of a `branch` mapping.
pub(crate) fn is_reserved_branch_name(name: &str) -> bool {
    name.starts_with('_')
        || matches!(
            name,
            "by" | "by_tag" | "by_metadata" | "by_filter" | "by_source" | "parallel" | "n_jobs"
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
/// A JSON parse error. An unknown field is a typed refusal, like an unread key of a
/// compatibility step.
pub(crate) fn unknown_field_refusal(
    path: &str,
    construct: &str,
    error: &serde_json::Error,
) -> DagMlError {
    let detail = format!("failed to parse {construct} at {path}: {error}");
    let message = error.to_string();
    let unknown = message
        .strip_prefix("unknown field `")
        .and_then(|rest| rest.split_once('`'));
    match unknown {
        Some((key, _)) => compat_refusal(path, key, CompatDslRefusalReason::UnconsumedKey, detail),
        None => DagMlError::GraphValidation(detail),
    }
}
/// The tuning of a step, written as `tuning` or `finetune_params`.
pub(crate) fn compat_tuning(
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<Option<PipelineDslTuningSpec>> {
    let (key, tuning) = match (object.get("tuning"), object.get("finetune_params")) {
        (Some(_), Some(_)) => {
            return Err(compat_refusal(
                path,
                "finetune_params",
                CompatDslRefusalReason::UnconsumedKey,
                "`tuning` and `finetune_params` both declare the tuning of this step".to_string(),
            ))
        }
        (Some(tuning), None) => ("tuning", tuning),
        (None, Some(tuning)) => ("finetune_params", tuning),
        (None, None) => return Ok(None),
    };
    serde_json::from_value(tuning.clone())
        .map_err(|error| unknown_field_refusal(&format!("{path}.{key}"), key, &error))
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
/// Refuse the first key of `object` that the structural lowering does not read, so no
/// nirs4all key is silently dropped. Comment keys are always ignored.
pub(crate) fn refuse_unconsumed_keys(
    object: &serde_json::Map<String, serde_json::Value>,
    consumed: &[&str],
    path: &str,
    construct: &str,
) -> Result<()> {
    let Some(key) = object
        .keys()
        .map(String::as_str)
        .find(|key| !consumed.contains(key) && !COMPAT_COMMENT_KEYS.contains(key))
    else {
        return Ok(());
    };
    let is_generator = object
        .keys()
        .any(|key| COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str()));
    if is_generator && COMPAT_STOCHASTIC_KEYS.contains(&key) {
        return Err(compat_stochastic_refusal(path, key));
    }
    let detail = if COMPAT_GENERATOR_KEYWORDS.contains(&key)
        || COMPAT_GENERATOR_MODIFIERS.contains(&key)
    {
        format!(
            "generator key `{key}` beside a {construct} step is not read by the structural lowering; expand the recipe with the ordered template (profile ordered-python-v1) first"
        )
    } else {
        format!(
            "key `{key}` is not read by the structural {construct} lowering and would be dropped"
        )
    };
    Err(compat_refusal(
        path,
        key,
        CompatDslRefusalReason::UnconsumedKey,
        detail,
    ))
}
/// Refuse a generator keyword anywhere inside a value the structural lowering passes on opaquely
/// (operator, parameters, split parameters): it would reach the controller unexpanded. The one
/// exception is the transfer operator's own search, which the ordered template defers too.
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
                    CompatDslRefusalReason::NestedGenerator,
                    format!(
                        "generator `{key}` inside an opaque value would reach the controller unexpanded; expand the recipe with the ordered template (profile ordered-python-v1) first"
                    ),
                ));
            }
            for (key, item) in object {
                if key != DEFERRED_PREPROCESSING {
                    refuse_nested_generators(item, &format!("{path}.{key}"))?;
                }
            }
        }
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                refuse_nested_generators(item, &format!("{path}[{index}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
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
pub(crate) fn is_comment_only_object(object: &serde_json::Map<String, serde_json::Value>) -> bool {
    !object.is_empty()
        && object
            .keys()
            .all(|key| matches!(key.as_str(), "_comment" | "comment" | "description"))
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
        _ => &[],
    }
}
pub(crate) fn compat_wrapper_param_keys(keyword: &str) -> &'static [&'static str] {
    match keyword {
        "tag" | "exclude" | "filter" | "sample_filter" => &["mode", "report", "tag_name"],
        "sample_augmentation" => &[
            "count",
            "selection",
            "random_state",
            "mode",
            "action",
            "report",
        ],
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
/// the predictions of the branches, and the original data only on request.
pub(crate) struct CompatMerge {
    pub(crate) mode: String,
    pub(crate) output_as: PipelineDslMergeOutput,
    pub(crate) include_original_data: bool,
    pub(crate) on_missing: Option<String>,
    pub(crate) selectors: Vec<PipelineDslMergeSelector>,
    /// Branches whose features are read; empty means every branch.
    pub(crate) feature_branches: Vec<String>,
}
/// Read the merge declared by `object`. `branch` is the branch step that it closes and `followed`
/// tells whether another step reads its output.
pub(crate) fn compat_merge(
    object: &serde_json::Map<String, serde_json::Value>,
    branch: Option<&PipelineDslBranchStep>,
    followed: bool,
    path: &str,
) -> Result<CompatMerge> {
    let empty = serde_json::Map::new();
    let (declared, inner) = match object.get("merge") {
        Some(serde_json::Value::Bool(true)) => (Some(auto_merge_mode(branch, path)?), &empty),
        Some(serde_json::Value::String(mode)) if mode == "auto" => {
            (Some(auto_merge_mode(branch, path)?), &empty)
        }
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
    refuse_unconsumed_keys(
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
    validate_compat_merge_mode(&mode)?;
    let reads_predictions = matches!(
        mode.as_str(),
        "predictions" | "predictions_plus_original" | "all" | "mixed"
    );
    let reads_features = matches!(mode.as_str(), "features" | "all" | "mixed");
    for (key, unread) in [
        ("predictions", predictions.is_some() && !reads_predictions),
        ("features", features.is_some() && !reads_features),
        ("sources", sources.is_some() && mode != "sources"),
        (
            "concat",
            concat.is_some_and(|value| value != true)
                || (inner.contains_key("concat") && mode != "concat"),
        ),
        ("selectors", !selectors.is_empty() && !reads_predictions),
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
    let chosen = predictions
        .map(|value| compat_prediction_selectors(&value, branch, &inner_path))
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
    Ok(CompatMerge {
        include_original_data: compat_merge_field(
            object,
            inner,
            &["include_original_data", "include_original"],
            path,
        )?
        // Without a branch step there are no branch features: `all` then reads the predictions
        // and the original data.
        .unwrap_or(mode == "predictions_plus_original" || (mode == "all" && branch.is_none())),
        on_missing: compat_merge_field(object, inner, &["on_missing"], path)?,
        mode,
        output_as,
        selectors,
        feature_branches,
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
            refuse_unconsumed_keys(object, &["branches"], path, "merge")?;
            compat_merge_branches(&object["branches"], branch, path)
        }
        _ => Err(DagMlError::GraphValidation(format!(
            "{path} must be `all`, a non-empty list of branches or a mapping with `branches`"
        ))),
    }
}
/// Replace the positions in a merge of named branches by the branch names. A position follows the
/// written order, which the lowering does not keep: it sorts the keys of every object.
pub(crate) fn name_merged_branch_positions(values: &mut [serde_json::Value]) {
    let mut names: Option<Vec<String>> = None;
    for value in values {
        if let Some(branches) = value.get("branch") {
            names = branches
                .as_object()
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
            .enumerate()
            .position(|(index, body)| body.id == sanitize_branch_id(name, index)),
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
fn compat_prediction_selectors(
    value: &serde_json::Value,
    branch: Option<&PipelineDslBranchStep>,
    path: &str,
) -> Result<Vec<PipelineDslMergeSelector>> {
    let path = format!("{path}.predictions");
    if let Some(items) = value
        .as_array()
        .filter(|items| items.iter().any(serde_json::Value::is_object))
    {
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                compat_prediction_selector(item, branch, &format!("{path}[{index}]"))
            })
            .collect();
    }
    Ok(compat_merge_branches(value, branch, &path)?
        .unwrap_or_default()
        .into_iter()
        .map(|branch| PipelineDslMergeSelector {
            input_name: None,
            branch: Some(branch),
            model: None,
            select: Some("all".into()),
            metric: None,
            aggregate: None,
            metadata: BTreeMap::new(),
        })
        .collect())
}
/// One `{branch, select, metric, aggregate, weight_metric}` entry.
fn compat_prediction_selector(
    item: &serde_json::Value,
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
    refuse_unconsumed_keys(
        object,
        &["branch", "select", "metric", "aggregate", "weight_metric"],
        path,
        "prediction selector",
    )?;
    let reference = object
        .get("branch")
        .ok_or_else(|| DagMlError::GraphValidation(format!("{path} lacks `branch`")))?;
    let select = object
        .get("select")
        .cloned()
        .unwrap_or_else(|| "all".into());
    if select.is_array() {
        return refuse("select", "the structural lowering cannot resolve model names; use `selectors` with `{\"models\": [node ids]}`");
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
        Some(operation @ ("mean" | "weighted_mean")) => Some(operation.to_string()),
        Some(_) => {
            return refuse(
                "aggregate",
                "the structural lowering reads `separate`, `mean` and `weighted_mean`",
            )
        }
    };
    Ok(PipelineDslMergeSelector {
        input_name: None,
        branch: Some(compat_merge_branch(reference, branch, path)?),
        model: None,
        select: Some(select),
        metric,
        aggregate,
        metadata: BTreeMap::new(),
    })
}
pub(crate) fn compat_merge_output_for_mode(mode: &str) -> PipelineDslMergeOutput {
    match mode {
        "predictions" | "prediction" => PipelineDslMergeOutput::Predictions,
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
        | "predictions_plus_original" => {}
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
        let mut id = compat_branch_id(option, index);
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
pub(crate) fn compat_branch_id(value: &serde_json::Value, index: usize) -> String {
    value
        .as_object()
        .and_then(|object| object.get("id"))
        .and_then(serde_json::Value::as_str)
        .map(|id| sanitize_branch_id(id, index))
        .unwrap_or_else(|| format!("choice{index}"))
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
/// enumerates every stage combination, so a generator whose selection, cap or constraints would be
/// lost is refused.
pub(crate) fn generator_to_cartesian_stages(
    generator: PipelineDslGeneratorStep,
    path: &str,
) -> Result<Vec<PipelineDslGeneratorStage>> {
    let constraints = generator.constraints.as_ref();
    let dropped = [
        ("pick", generator.pick.is_some()),
        ("arrange", generator.arrange.is_some()),
        ("then_pick", generator.then_pick.is_some()),
        ("then_arrange", generator.then_arrange.is_some()),
        ("count", generator.count.is_some()),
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
/// Read a number of a range mapping under the ordered-template name or its structural alias.
fn compat_range_number(
    spec: &serde_json::Map<String, serde_json::Value>,
    names: &[&str],
    path: &str,
) -> Result<Option<serde_json::Number>> {
    let mut present = names.iter().filter(|name| spec.contains_key(**name));
    let Some(name) = present.next() else {
        return Ok(None);
    };
    if let Some(other) = present.next() {
        return Err(compat_refusal(
            path,
            other,
            CompatDslRefusalReason::UnconsumedKey,
            format!("`{name}` and `{other}` name the same number"),
        ));
    }
    match &spec[*name] {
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
            refuse_unconsumed_keys(spec, &names, path, "range")?;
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
pub(crate) fn compat_range_generator(
    value: &serde_json::Value,
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<PipelineDslParamGenerator> {
    let (start, stop, step) = compat_range_spec(value, &["step"], &[], &format!("{path}._range_"))?;
    Ok(PipelineDslParamGenerator::Range {
        name: optional_object_field(object, "name")?,
        param: compat_swept_param(object, "n_components")?,
        start,
        stop,
        step: step.unwrap_or_else(|| 1.into()),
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
    let float = |number: serde_json::Number| {
        number
            .as_f64()
            .ok_or_else(|| DagMlError::GraphValidation(format!("{path} bound is not finite")))
    };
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
        start: float(start)?,
        stop: float(stop)?,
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
                    refuse_nested_generators(&value, &format!("{path}._grid_.{key}"))?;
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
    compat_mapping_rows("_zip_", value, path)?
        .into_iter()
        .enumerate()
        .map(|(index, row)| {
            for (key, value) in &row {
                refuse_nested_generators(value, &format!("{path}._zip_.{key}"))?;
            }
            Ok(PipelineDslVariantChoice {
                label: format!("zip{index}"),
                params: row.into_iter().collect(),
                value: None,
            })
        })
        .collect()
}
