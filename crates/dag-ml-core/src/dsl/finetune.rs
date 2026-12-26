//! The `finetune_params` of a model step: one search for each outer fold, on
//! inner folds of its training rows, and one for the final model.

use super::training_request::{
    default_metric, for_each_operator, read_metric, refuse, unsupported, whole_numbers,
};
use super::*;

use crate::error::TrainingRecipeRefusal;
use crate::metrics::RegressionMetricKind;
use crate::runtime::HostHpoFoldReduction;
use crate::split::given_scope_folds;
use crate::training::PredictionKind;

/// Node metadata key of a model whose parameters are searched in each scope.
/// The graph signs it.
const FINETUNE_METADATA_KEY: &str = "dsl_finetune_params";
const KEY: &str = "finetune_params";

/// The options of a search in each scope: those of `tuning`, with the rule that
/// joins the scores of the inner folds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslFinetuneOptions {
    pub search: DslTuningOptions,
    pub eval_mode: HostHpoFoldReduction,
}

pub(crate) fn refuse_finetune(path: &str, detail: impl Into<String>) -> DagMlError {
    refuse(path, KEY, detail)
}

/// The text of an error, without the name of its kind.
pub(crate) fn refusal_detail(error: DagMlError) -> String {
    match error {
        DagMlError::CampaignValidation(detail)
        | DagMlError::OofValidation(detail)
        | DagMlError::RuntimeValidation(detail) => detail,
        error => error.to_string(),
    }
}

/// Give a refusal of `tuning` the place and the names of `finetune_params`.
fn at_step(path: &str) -> impl Fn(DagMlError) -> DagMlError + '_ {
    move |error| match error {
        DagMlError::TrainingRecipeRefused(refusal) => {
            let TrainingRecipeRefusal { key, detail, .. } = *refusal;
            let key = match key.as_str() {
                "space" => "model_params",
                key => key.strip_prefix(MODEL_PATH_PREFIX).unwrap_or(key),
            };
            let detail = detail.replace(&format!("`{MODEL_PATH_PREFIX}"), "`");
            refuse_finetune(path, format!("`{key}`: {detail}"))
        }
        error => error,
    }
}

impl DslFinetuneOptions {
    /// Take the search out of a raw pipeline, with the path of its step.
    pub(super) fn take(
        raw: &mut serde_json::Value,
        path: &str,
        task: TrainingTask,
    ) -> Result<Option<(String, Self)>> {
        let mut found = Vec::new();
        let root = match raw.is_array() {
            true => format!("{path}.pipeline"),
            false => path.to_string(),
        };
        take_options(raw, &root, &mut found)?;
        match found.len() {
            0 => Ok(None),
            1 => {
                let (path, value) = found.remove(0);
                let options = Self::read(value, &path, task)?;
                Ok(Some((path, options)))
            }
            _ => Err(refuse_position(&found[0].0)),
        }
    }

    fn read(value: serde_json::Value, path: &str, task: TrainingTask) -> Result<Self> {
        let refuse = |detail: String| Err(refuse_finetune(path, detail));
        let unsupported = |detail: &str| Err(unsupported(path, KEY, detail));
        let serde_json::Value::Object(mut fields) = value else {
            return refuse("write an object with `engine` and `model_params`".into());
        };
        fields.retain(|_, value| !value.is_null());
        let text = |key: &str| fields.get(key).and_then(serde_json::Value::as_str);
        if !fields.contains_key("engine") {
            return unsupported("write `engine: n4m`; without it the Python SDK uses Optuna, which runs in Python only");
        }
        if text("sampler") == Some("grid") {
            return unsupported(
                "Methods has no grid sampler; write `_grid_` to try every value on the outer folds",
            );
        }
        if fields.contains_key("train_params") {
            return unsupported("searched training parameters would not reach the final model; write them in `model_params`");
        }
        if fields.contains_key("approach") && text("approach") != Some("grouped") {
            return unsupported("the search uses the folds of the recipe; write `grouped`");
        }
        let eval_mode = match (fields.contains_key("eval_mode"), text("eval_mode")) {
            (false, _) | (_, Some("mean")) => HostHpoFoldReduction::Mean,
            (_, Some("best")) => HostHpoFoldReduction::Best,
            _ => return refuse("`eval_mode`: write `best` or `mean`".into()),
        };
        fields.remove("approach");
        fields.remove("eval_mode");
        let space = match fields.remove("model_params") {
            Some(serde_json::Value::Object(space)) if !space.is_empty() => space,
            _ => return refuse("write the searched parameters in `model_params`".into()),
        };
        let mut search = serde_json::Map::new();
        for (key, value) in fields {
            match key.as_str() {
                "engine" | "sampler" | "pruner" | "seed" | "metric" | "direction" | "n_trials" => {
                    search.insert(key, value);
                }
                key => return unsupported(&format!("`{key}` is not available here")),
            }
        }
        let space = space
            .into_iter()
            .map(|(name, values)| (format!("{MODEL_PATH_PREFIX}{name}"), values));
        search.insert("space".into(), space.collect());
        let search = serde_json::from_value::<DslTuningOptions>(search.into());
        let mut search = search.map_err(|error| {
            refuse_finetune(
                path,
                error.to_string().replace("tuning.space", "model_params"),
            )
        })?;
        search.admit().map_err(at_step(path))?;
        let default = default_metric(task);
        let (name, direction) = (search.metric.as_ref(), search.direction);
        let metric =
            read_metric(path, "direction", name, direction, default).map_err(at_step(path))?;
        let kind = match task {
            TrainingTask::Regression => PredictionKind::RegressionPoint,
            TrainingTask::Classification => PredictionKind::ClassLabel,
        };
        RegressionMetricKind::resolve_for_prediction_kind(metric.name(), metric.objective(), kind)
            .map_err(|error| refuse_finetune(path, refusal_detail(error)))?;
        search.metric = Some(metric.name().into());
        search.direction = Some(metric.objective());
        Ok(Self { search, eval_mode })
    }

    /// Write the search in the metadata of the one model, which ends the pipeline.
    pub(super) fn attach(&self, spec: &mut PipelineDslSpec, path: &str) -> Result<()> {
        let mut models = 0;
        for_each_operator(&mut spec.steps, path, &mut |_, kind, _| {
            models += usize::from(kind == NodeKind::Model);
            Ok(())
        })?;
        let inner_cv = spec.inner_cv.is_some();
        let model = last_model(&mut spec.steps).filter(|_| models == 1);
        let model = model.ok_or_else(|| refuse_position(path))?;
        if inner_cv || model.inner_cv.is_some() {
            let detail = "the search uses the folds of the recipe; remove `inner_cv`";
            return Err(refuse_finetune(path, detail));
        }
        let options = whole_numbers(serde_json::to_value(self)?);
        model.metadata.insert(FINETUNE_METADATA_KEY.into(), options);
        Ok(())
    }

    /// The model has each searched parameter, with the default of its owner.
    pub(super) fn admit_parameters(&self, spec: &mut PipelineDslSpec, path: &str) -> Result<()> {
        let structures = std::slice::from_mut(spec);
        let admitted = self.search.admit_structures(structures);
        admitted.map_err(at_step(path))
    }

    /// The first model of `graph` with a search, and its options.
    pub(crate) fn of_graph(graph: &GraphSpec) -> Result<Option<(&NodeId, Self)>> {
        let mut nodes = graph.nodes.iter();
        let found =
            nodes.find_map(|node| Some((&node.id, node.metadata.get(FINETUNE_METADATA_KEY)?)));
        found
            .map(|(node, options)| Ok((node, serde_json::from_value(options.clone())?)))
            .transpose()
    }
}

fn refuse_position(path: &str) -> DagMlError {
    unsupported(
        path,
        KEY,
        "a search inside each fold needs one model at the end of the recipe",
    )
}

/// Move each `finetune_params` of a model step into `found`.
fn take_options(
    value: &mut serde_json::Value,
    path: &str,
    found: &mut Vec<(String, serde_json::Value)>,
) -> Result<()> {
    match value {
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter_mut().enumerate() {
                take_options(item, &format!("{path}[{index}]"), found)?;
            }
        }
        serde_json::Value::Object(fields) => {
            if fields.get(KEY).is_some_and(serde_json::Value::is_null) {
                fields.remove(KEY);
            } else if fields.contains_key(KEY) {
                let kind = fields.get("kind").and_then(serde_json::Value::as_str);
                let model = fields.contains_key("model")
                    || fields.contains_key("residual")
                    || kind.is_some_and(|kind| kind.ends_with("model"));
                if !model {
                    return Err(refuse_finetune(path, "a search changes parameters of the model; write the settings of another step as choices of `_or_`"));
                }
                found.extend(
                    fields
                        .remove(KEY)
                        .map(|options| (path.to_string(), options)),
                );
            }
            for (key, value) in fields {
                // The parameters of an operator and free text belong to others.
                if !matches!(key.as_str(), "model" | "params" | "metadata") {
                    take_options(value, &format!("{path}.{key}"), found)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn last_model(steps: &mut [PipelineDslStep]) -> Option<&mut PipelineDslOperatorStep> {
    match steps.last_mut()? {
        PipelineDslStep::Model(step) => Some(step),
        PipelineDslStep::Sequential(step) => last_model(&mut step.steps),
        _ => None,
    }
}

/// Refuse given folds that leave no inner folds to a search, before any fit. The
/// folds of a splitter are checked when it has made them.
pub(super) fn refuse_unsearchable_folds(
    graph: &GraphSpec,
    split: Option<&SplitInvocation>,
) -> Result<()> {
    let folds = split.and_then(|split| split.fold_set.as_ref());
    let (Some((node, _)), Some(folds)) = (DslFinetuneOptions::of_graph(graph)?, folds) else {
        return Ok(());
    };
    folds.folds.iter().try_for_each(|outer| {
        given_scope_folds(folds, outer)
            .map(drop)
            .map_err(|error| refuse_finetune(node.as_str(), refusal_detail(error)))
    })
}
