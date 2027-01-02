//! The `finetune_params` of a model step: one search for each outer fold, on
//! inner folds of its training rows, and one for the final model.

use super::training_request::{
    default_metric, for_each_operator, read_metric, refuse, unsupported, whole_numbers,
    OperatorParts,
};
use super::*;

use crate::error::TrainingRecipeRefusal;
use crate::estimator_role::ESTIMATOR_METHOD_PARAM;
use crate::runtime::HostHpoFoldReduction;
use crate::split::given_scope_folds;
use crate::training::PredictionKind;

/// Node metadata key of a model whose parameters are searched in each scope.
/// The graph signs it. A pipeline that is lowered has the place of the search there.
pub(crate) const FINETUNE_METADATA_KEY: &str = "dsl_finetune_params";
const KEY: &str = "finetune_params";
const OWN_FOLDS: &str = "the search uses the folds of the recipe; remove `inner_cv`";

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
    /// Searched training parameters that the `train_params` of the step give too: the trials have
    /// the searched values, and the folds and the final model those of the step.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub(crate) step_params: BTreeSet<String>,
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

/// The options that this search has in common with `tuning`.
pub(super) const SEARCH_KEYS: [&str; 9] = [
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
/// The seed of the held out rows of a search without a seed.
const HOLDOUT_SEED: u32 = 42;
/// The keys of an object that describes values. Another object holds parameters.
const VALUE_KEYS: [&str; 7] = [
    "type", "min", "low", "choices", "values", "options", "tuple",
];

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
/// inside another are written `<outer>__<inner>`. The error is the name of one written twice.
fn sort_params(
    prefix: &str,
    params: serde_json::Map<String, serde_json::Value>,
    space: &mut serde_json::Map<String, serde_json::Value>,
    fixed: &mut BTreeMap<String, serde_json::Value>,
) -> std::result::Result<(), String> {
    for (name, value) in params {
        let name = format!("{prefix}{name}");
        let path = format!("{MODEL_PATH_PREFIX}{name}");
        // A dictionary whose keys are not names, such as weights by class number, and a number
        // that JSON does not have.
        let one = value.get("dict").is_some_and(serde_json::Value::is_array)
            || value.get("float").is_some_and(serde_json::Value::is_string);
        let nested = |inner: &serde_json::Map<_, _>| {
            !one && !VALUE_KEYS.iter().any(|key| inner.contains_key(*key))
        };
        match value {
            serde_json::Value::Object(inner) if nested(&inner) => {
                sort_params(&format!("{name}__"), inner, space, fixed)?;
            }
            _ if space.contains_key(&path) || fixed.contains_key(&name) => return Err(name),
            value if !one && (value.is_array() || value.is_object()) => {
                space.insert(path, value);
            }
            value => {
                fixed.insert(name, value);
            }
        }
    }
    Ok(())
}

/// The names of the parameters that the `finetune_params` of a step give to its model: the
/// searched ones and those with one value. A training parameter of the step keeps its value.
pub(super) fn chosen_params(
    search: &serde_json::Value,
    of_step: Option<&serde_json::Value>,
) -> Result<Vec<String>> {
    let (mut space, mut fixed) = (serde_json::Map::new(), BTreeMap::new());
    for key in ["model_params", "train_params"] {
        let params = search.get(key).and_then(serde_json::Value::as_object);
        let mut params = params.cloned().unwrap_or_default();
        if key == "train_params" {
            // The others serve the trials.
            params.retain(|_, value| value.is_array() || value.is_object());
            params.retain(|_, value| {
                let keys = value.as_object();
                keys.is_none_or(|keys| VALUE_KEYS.iter().any(|key| keys.contains_key(*key)))
            });
            params.retain(|name, _| of_step.is_none_or(|own| own.get(name).is_none()));
        }
        let twice = |name| refuse_finetune("dsl", format!("`{name}` is written twice"));
        sort_params("", params, &mut space, &mut fixed).map_err(twice)?;
    }
    let searched = space.keys().map(|path| searched_name(path).to_owned());
    Ok(searched.chain(fixed.into_keys()).collect())
}

impl DslFinetuneOptions {
    /// The seed of the held out rows, for one fold in place of the inner folds.
    pub(crate) fn holdout(&self) -> Option<u32> {
        // The stream of NumPy takes 32 bits.
        let seed = self.search.seed.map_or(HOLDOUT_SEED, |seed| seed as u32);
        (self.approach == DslFinetuneApproach::Single).then_some(seed)
    }

    /// Take the searches out of a raw pipeline, each with the path of its step. The step keeps
    /// the place of its search, so a copy of the step has the same search.
    pub(super) fn take(
        raw: &mut serde_json::Value,
        path: &str,
        data: &TrainingDataFacts,
    ) -> Result<Vec<(String, Self)>> {
        let mut found = Vec::<TakenSearch>::new();
        let root = match raw.is_array() {
            true => format!("{path}.pipeline"),
            false => path.to_string(),
        };
        take_options(raw, &root, &mut found)?;
        let read = |(path, value, of_step): TakenSearch| {
            let mut options = Self::read(value, &path, data)?;
            options.step_params.retain(|name| of_step.contains(name));
            Ok((path, options))
        };
        found.into_iter().map(read).collect()
    }

    fn read(value: serde_json::Value, path: &str, data: &TrainingDataFacts) -> Result<Self> {
        let refuse = |detail: String| Err(refuse_finetune(path, detail));
        let serde_json::Value::Object(mut fields) = value else {
            return refuse("write an object with `model_params`".into());
        };
        fields.retain(|_, value| !value.is_null());
        for key in ["approach", "eval_mode", "direction"] {
            if let Some(serde_json::Value::String(name)) = fields.get_mut(key) {
                *name = name.trim().to_lowercase();
            }
        }
        let text = |key: &str| fields.get(key).and_then(serde_json::Value::as_str);
        let eval_mode = match (fields.contains_key("eval_mode"), text("eval_mode")) {
            (false, _) | (_, Some("mean" | "avg")) => HostHpoFoldReduction::Mean,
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
        let twice = |name: String| {
            let detail = format!("`{name}` is written twice, inside its object and alone");
            refuse_finetune(path, detail)
        };
        sort_params("", model_params, &mut space, &mut fixed).map_err(twice)?;
        // The winner keeps the searched training parameters. The others serve the trials.
        let (mut searched, mut trial_params) = (serde_json::Map::new(), BTreeMap::new());
        let (whole, train_params) = train_params.into_iter().partition(|(_, value)| {
            let keys = value.as_object();
            keys.is_some_and(|keys| !VALUE_KEYS.iter().any(|key| keys.contains_key(*key)))
        });
        sort_params("", train_params, &mut searched, &mut trial_params).map_err(twice)?;
        // The model gets a dictionary as the recipe writes it.
        trial_params.extend::<serde_json::Map<_, _>>(whole);
        let names = searched.keys().map(|path| searched_name(path).to_string());
        let step_params = names.collect();
        for (name, values) in searched {
            if space.insert(name.clone(), values).is_some() {
                let name = &name[MODEL_PATH_PREFIX.len()..];
                return refuse(format!(
                    "`{name}` is in `model_params` and in `train_params`"
                ));
            }
        }
        if space.is_empty() {
            return refuse(
                r#"write the searched parameters in `model_params`, for example `{"alpha": [1, 2]}`. Write a choice (`_range_`, `_or_` or `_grid_`) in the parameters of the step, for example `"params": {"alpha": {"_or_": [1, 2]}}`, outside `finetune_params`"#.into(),
            );
        }
        // Text on the screen of the search. That of a fit is in `train_params`.
        fields.remove("verbose");
        if let Some(serde_json::Value::Object(forced)) = fields.get_mut("force_params") {
            let forced_params = std::mem::take(forced).into_iter();
            *forced = forced_params
                .map(|(name, value)| (format!("{MODEL_PATH_PREFIX}{name}"), value))
                .collect();
        }
        if let Some(key) = fields
            .keys()
            .find(|key| !SEARCH_KEYS.contains(&key.as_str()))
        {
            let detail = match key.as_str() {
                "sample" => "write `sampler`",
                "n_jobs" => "write `n_jobs` in the options of the run; its workers share the folds, and the trials of a search follow each other",
                "storage" | "study_name" | "resume" => "the host keeps the trials, and takes this option out of the recipe",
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
        let default = default_metric(data);
        let (name, direction) = (search.metric.as_ref(), search.direction);
        let metric =
            read_metric(path, "direction", name, direction, &default).map_err(at_step(path))?;
        let kind = match data.task {
            TrainingTask::Regression => PredictionKind::RegressionPoint,
            TrainingTask::Classification => PredictionKind::ClassLabel,
        };
        let admitted = metric.admit(kind);
        admitted.map_err(|error| refuse_finetune(path, refusal_detail(error)))?;
        search.metric = Some(metric.name.into());
        search.direction = Some(metric.objective);
        Ok(Self {
            search,
            eval_mode,
            approach,
            trial_params,
            step_params,
            fixed,
        })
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

    /// The model of `step` has each searched parameter, with the default of its owner. Write the
    /// search in the metadata of the model.
    fn admit_parameters(&self, step: OperatorParts<'_>, path: &str) -> Result<()> {
        let mut names = self.trial_params.keys();
        if let Some(name) = names.find(|name| !has_parameter(step.params, name)) {
            let detail = format!("`{name}`: the model has no parameter with this name");
            return Err(refuse_finetune(path, detail));
        }
        let mut searched = self.search.space.keys().map(|path| searched_name(path));
        let unread =
            |name: &&str| *name != ESTIMATOR_METHOD_PARAM && !has_parameter(step.params, name);
        if let Some(name) = searched.find(unread) {
            let detail = format!("`{name}`: no model of the recipe has this parameter");
            return Err(refuse_finetune(path, detail));
        }
        if let Some(metadata) = step.metadata {
            metadata.insert(FINETUNE_METADATA_KEY.into(), self.signed_value()?);
        }
        Ok(())
    }

    /// The models of `graph` with a search, and the options of each.
    pub(crate) fn of_graph(graph: &GraphSpec) -> Result<Vec<(&NodeId, Self)>> {
        let found = graph.nodes.iter().filter_map(|node| {
            let options = node.metadata.get(FINETUNE_METADATA_KEY)?;
            Some((&node.id, options))
        });
        found
            .map(|(node, options)| Ok((node, serde_json::from_value(options.clone())?)))
            .collect()
    }
}

/// The searches of one pipeline, each with the path of its step.
pub(super) type Finetunes = [(String, DslFinetuneOptions)];

/// The place in [`Finetunes`] of the search of a step.
pub(super) fn search_of(
    kind: &NodeKind,
    metadata: Option<&BTreeMap<String, serde_json::Value>>,
) -> Option<usize> {
    let place = metadata.filter(|_| *kind == NodeKind::Model)?;
    Some(place.get(FINETUNE_METADATA_KEY)?.as_u64()? as usize)
}

/// Check the place of each search, and write the parameters with one value in its models.
pub(super) fn attach(found: &Finetunes, spec: &mut PipelineDslSpec, path: &str) -> Result<()> {
    if found.is_empty() {
        return Ok(());
    }
    let inner_cv = spec.inner_cv.is_some();
    for_each_operator(&mut spec.steps, path, &mut |_, kind, step| {
        let Some(place) = search_of(&kind, step.metadata.as_deref()) else {
            return Ok(());
        };
        let (path, options) = &found[place];
        if inner_cv {
            return Err(refuse_finetune(path, OWN_FOLDS));
        }
        step.params.extend(options.fixed.clone());
        Ok(())
    })
}

/// Write each search in the metadata of its models, once the host has admitted their
/// parameters.
pub(super) fn admit_searches(
    found: &Finetunes,
    spec: &mut PipelineDslSpec,
    path: &str,
) -> Result<()> {
    for_each_operator(&mut spec.steps, path, &mut |_, kind, step| match search_of(
        &kind,
        step.metadata.as_deref(),
    ) {
        None => Ok(()),
        Some(place) => {
            let (path, options) = &found[place];
            options.admit_parameters(step, path)
        }
    })
}

/// A search with the path of its step, and the names in the `train_params` of this step.
type TakenSearch = (String, serde_json::Value, BTreeSet<String>);

/// Move each `finetune_params` of a model step into `found`.
fn take_options(
    value: &mut serde_json::Value,
    path: &str,
    found: &mut Vec<TakenSearch>,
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
                let residual = fields.get("metadata");
                let residual = residual.and_then(|marks| marks.get("residual_target_execution"));
                if fields.contains_key("residual") || residual.is_some() {
                    let detail = "a residual model has no search: write its parameters";
                    return Err(refuse_finetune(path, detail));
                }
                if !(fields.contains_key("model") || matches!(kind, Some("model" | "merge_model")))
                {
                    return Err(refuse_finetune(path, "a search changes parameters of the model; write the settings of another step as choices of `_or_`"));
                }
                if fields.get("inner_cv").is_some_and(|folds| !folds.is_null()) {
                    return Err(refuse_finetune(path, OWN_FOLDS));
                }
                let searched = &fields[KEY]["model_params"];
                let own = fields.get("train_params");
                let own = own.and_then(serde_json::Value::as_object);
                let mut own = own.into_iter().flatten();
                if let Some((name, _)) = own.find(|(name, _)| searched.get(name).is_some()) {
                    let detail = format!("`{name}` is in `train_params` of the step and in `model_params` of its search: keep one");
                    return Err(refuse_finetune(path, detail));
                }
                let metadata = fields
                    .entry("metadata")
                    .or_insert_with(|| serde_json::json!({}));
                if let serde_json::Value::Object(metadata) = metadata {
                    metadata.insert(FINETUNE_METADATA_KEY.into(), found.len().into());
                }
                let train = fields
                    .get("train_params")
                    .and_then(|train| train.as_object());
                let of_step = train.into_iter().flat_map(|train| train.keys().cloned());
                let of_step = of_step.collect();
                let options = fields.remove(KEY).unwrap_or_default();
                found.push((path.to_string(), options, of_step));
            }
            for (key, value) in fields {
                // The parameters of an operator and free text belong to others. A list is the
                // steps of a branch with this name.
                if value.is_array() || !matches!(key.as_str(), "model" | "params" | "metadata") {
                    take_options(value, &format!("{path}.{key}"), found)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Refuse given folds that leave no inner folds to a search, before any fit. The
/// folds of a splitter are checked when it has made them.
pub(super) fn refuse_unsearchable_folds(
    graph: &GraphSpec,
    split: Option<&SplitInvocation>,
) -> Result<()> {
    let Some(folds) = split.and_then(|split| split.fold_set.as_ref()) else {
        return Ok(());
    };
    for (node, options) in DslFinetuneOptions::of_graph(graph)? {
        if options.holdout().is_some() {
            continue;
        }
        folds.folds.iter().try_for_each(|outer| {
            given_scope_folds(folds, outer)
                .map(drop)
                .map_err(|error| refuse_finetune(node.as_str(), refusal_detail(error)))
        })?;
    }
    Ok(())
}
