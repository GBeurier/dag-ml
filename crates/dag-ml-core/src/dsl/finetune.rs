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
    #[serde(default)]
    pub approach: DslFinetuneApproach,
    /// Parameters that the model has in the trials only, such as fewer epochs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub trial_params: BTreeMap<String, serde_json::Value>,
    /// Parameters with one value. They are written in the step of the model.
    #[serde(skip)]
    fixed: BTreeMap<String, serde_json::Value>,
}

/// The rows that score the trials of a scope: an outer fold, or the final model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DslFinetuneApproach {
    /// The inner folds of the scope.
    #[default]
    Grouped,
    /// One fold, which holds out 20 % of the rows of the scope.
    Single,
}

/// The seed of the held out rows of a search without a seed.
const HOLDOUT_SEED: u32 = 42;
/// The keys of an object that describes values. Another object holds parameters.
const VALUE_KEYS: [&str; 6] = ["type", "min", "low", "choices", "values", "options"];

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

/// Sort `params` into the searched ones and those with one value. The parameters
/// inside another are written `<outer>__<inner>`.
fn sort_params(
    prefix: &str,
    params: serde_json::Map<String, serde_json::Value>,
    space: &mut serde_json::Map<String, serde_json::Value>,
    fixed: &mut BTreeMap<String, serde_json::Value>,
) {
    for (name, value) in params {
        let name = format!("{prefix}{name}");
        match value {
            // A dictionary whose keys are not names, such as weights by class number.
            value if value.get("dict").is_some_and(serde_json::Value::is_array) => {
                fixed.insert(name, value);
            }
            serde_json::Value::Object(inner)
                if !inner.is_empty() && !VALUE_KEYS.iter().any(|key| inner.contains_key(*key)) =>
            {
                sort_params(&format!("{name}__"), inner, space, fixed);
            }
            value if value.is_array() || value.is_object() => {
                space.insert(format!("{MODEL_PATH_PREFIX}{name}"), value);
            }
            value => {
                fixed.insert(name, value);
            }
        }
    }
}

impl DslFinetuneOptions {
    /// The seed of the held out rows, for one fold in place of the inner folds.
    pub(crate) fn holdout(&self) -> Option<u32> {
        // The stream of NumPy takes 32 bits.
        let seed = self.search.seed.map_or(HOLDOUT_SEED, |seed| seed as u32);
        (self.approach == DslFinetuneApproach::Single).then_some(seed)
    }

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
        let serde_json::Value::Object(mut fields) = value else {
            return refuse("write an object with `model_params`".into());
        };
        fields.retain(|_, value| !value.is_null());
        let text = |key: &str| fields.get(key).and_then(serde_json::Value::as_str);
        let eval_mode = match (fields.contains_key("eval_mode"), text("eval_mode")) {
            (false, _) | (_, Some("mean")) => HostHpoFoldReduction::Mean,
            (_, Some("best")) => HostHpoFoldReduction::Best,
            _ => return refuse("`eval_mode`: write `best` or `mean`".into()),
        };
        fields.remove("eval_mode");
        let approach = match fields.remove("approach").map(serde_json::from_value) {
            None => DslFinetuneApproach::default(),
            Some(Ok(approach)) => approach,
            Some(Err(_)) => {
                let detail = "`approach`: write `grouped` or `single`; each outer fold has its own search with both";
                return Err(unsupported(path, KEY, detail));
            }
        };
        let mut params = |key: &str| match fields.remove(key) {
            None => Ok(serde_json::Map::new()),
            Some(serde_json::Value::Object(params)) => Ok(params),
            Some(_) => Err(refuse_finetune(path, format!("`{key}` takes an object"))),
        };
        let (model_params, train_params) = (params("model_params")?, params("train_params")?);
        let (mut space, mut fixed) = (serde_json::Map::new(), BTreeMap::new());
        sort_params("", model_params, &mut space, &mut fixed);
        // The winner keeps the searched training parameters. The others serve the trials.
        let (mut searched, mut trial_params) = (serde_json::Map::new(), BTreeMap::new());
        let (whole, train_params) = train_params.into_iter().partition(|(_, value)| {
            let keys = value.as_object();
            keys.is_some_and(|keys| !VALUE_KEYS.iter().any(|key| keys.contains_key(*key)))
        });
        sort_params("", train_params, &mut searched, &mut trial_params);
        // The model gets a dictionary as the recipe writes it.
        trial_params.extend::<serde_json::Map<_, _>>(whole);
        for (name, values) in searched {
            if space.insert(name.clone(), values).is_some() {
                let name = &name[MODEL_PATH_PREFIX.len()..];
                return refuse(format!(
                    "`{name}` is in `model_params` and in `train_params`"
                ));
            }
        }
        if space.is_empty() {
            return refuse("write the searched parameters in `model_params`".into());
        }
        // Text on the screen changes no number.
        fields.remove("verbose");
        trial_params.remove("verbose");
        if let Some(serde_json::Value::Object(forced)) = fields.get_mut("force_params") {
            let forced_params = std::mem::take(forced).into_iter();
            *forced = forced_params
                .map(|(name, value)| (format!("{MODEL_PATH_PREFIX}{name}"), value))
                .collect();
        }
        let known = [
            "engine",
            "sampler",
            "pruner",
            "seed",
            "metric",
            "direction",
            "n_trials",
            "phases",
            "force_params",
        ];
        if let Some(key) = fields.keys().find(|key| !known.contains(&key.as_str())) {
            let detail = match key.as_str() {
                "sample" => "write `sampler`",
                "n_jobs" => "write `n_jobs` in the options of the run; its workers share the folds, and the trials of a search follow each other",
                "storage" | "study_name" => "remove it; the result and the workspace keep the trials of each search",
                _ => "is not available here",
            };
            return Err(unsupported(path, KEY, format!("`{key}`: {detail}")));
        }
        let mut search = fields;
        search.insert("space".into(), space.into());
        let search = serde_json::from_value::<DslTuningOptions>(search.into());
        let mut search = search.map_err(|error| refuse_finetune(path, error.to_string()))?;
        for values in search.space.values_mut() {
            if let Some(when) = &mut values.when {
                when.parameter.insert_str(0, MODEL_PATH_PREFIX);
            }
        }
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
        Ok(Self {
            search,
            eval_mode,
            approach,
            trial_params,
            fixed,
        })
    }

    /// Check the place of the search, and write the parameters with one value in the one
    /// model, which ends the pipeline.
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
        model.params.extend(self.fixed.clone());
        Ok(())
    }

    /// The options as the graph signs them. The owner of the operator has written the
    /// values of its parameters; the other numbers have one form in every language.
    fn signed_value(&self) -> Result<serde_json::Value> {
        let mut options = whole_numbers(serde_json::to_value(self)?);
        for (path, values) in &self.search.space {
            if values.choices().is_some() {
                options["search"]["space"][path] = serde_json::to_value(values)?;
            }
        }
        if !self.trial_params.is_empty() {
            options["trial_params"] = serde_json::to_value(&self.trial_params)?;
        }
        Ok(options)
    }

    /// The model has each searched parameter, with the default of its owner. Write the
    /// search in the metadata of the model.
    pub(super) fn admit_parameters(&self, spec: &mut PipelineDslSpec, path: &str) -> Result<()> {
        let model = last_model(&mut spec.steps).ok_or_else(|| refuse_position(path))?;
        let mut names = self.trial_params.keys();
        if let Some(name) = names.find(|name| !has_parameter(&model.params, name)) {
            let detail = format!("`{name}`: the model has no parameter with this name");
            return Err(refuse_finetune(path, detail));
        }
        let options = self.signed_value()?;
        model.metadata.insert(FINETUNE_METADATA_KEY.into(), options);
        let admitted = self.search.admit_structures([spec]);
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
    let (Some((node, options)), Some(folds)) = (DslFinetuneOptions::of_graph(graph)?, folds) else {
        return Ok(());
    };
    if options.holdout().is_some() {
        return Ok(());
    }
    folds.folds.iter().try_for_each(|outer| {
        given_scope_folds(folds, outer)
            .map(drop)
            .map_err(|error| refuse_finetune(node.as_str(), refusal_detail(error)))
    })
}
