//! What a recipe needs from its host. DAG-ML reads the recipe and names the steps; the
//! host brings a file of folds, or changes its data, and names back what it applied.
use super::chart_steps::chart_word;
use super::host_changes::HostSteps;
use super::training_request::refuse;
use super::tuning_steps::steps_mut;
use super::*;

use crate::observability::collect_compat_dsl_warnings;
use crate::template::TemplateValue;

/// The key of a step on the target.
const TARGET_STEP: &str = "y_processing";
/// The key of the step that the host replaces by the steps that it chooses.
pub(super) const TRANSFER_STEP: &str = "auto_transfer_preproc";

/// The parts of a recipe that a host reads before it describes its training data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DslHostNeeds {
    /// The step with a `split` that makes the folds. Its text can be a file of folds.
    pub split: Option<serde_json::Value>,
    /// The first of two splitters before the models. The rows that it holds out are the test
    /// rows, and the second one makes the folds of the others. The host applies it with
    /// [`without_fold_split`](DslTrainingRecipe::without_fold_split).
    pub test_split: Option<serde_json::Value>,
    /// The run compares the pipelines of a generator, or those of a search.
    pub compares: bool,
    /// A step makes the folds, also one inside a choice or a branch.
    pub splits: bool,
    /// The first step on the target, with its operator. A step that learns nothing, such as
    /// a cut at written points, can change the target before the run.
    pub target: Option<(serde_json::Value, serde_json::Value)>,
    /// The `exclude` steps before any model. A filter that reads neither the features nor
    /// the target can remove its rows from the run, before the folds.
    pub excludes: Vec<DslExcludeStep>,
    /// What the first step with a `target_source` writes: the position of the source that it
    /// fits against.
    pub target_source: Option<serde_json::Value>,
    /// The recipe, or a model of the host, writes `missing_source_policy: zero_with_indicator`.
    /// See `presence_columns` of [`TrainingDataFacts`].
    pub fills_missing_sources: bool,
    /// The step that the host replaces, with
    /// [`with_transfer_steps`](DslTrainingRecipe::with_transfer_steps), before the training.
    pub transfer: Option<DslTransferStep>,
    /// The run searches parameters.
    pub searches: bool,
    /// The recipe has its own `root_seed`.
    pub seeded: bool,
    /// A model learns from the predictions of the models before a merge.
    pub stacks: bool,
    /// A merge gives the mean of the models of the branches.
    pub averages: bool,
    /// A model learns the residuals of another one.
    pub residual: bool,
}

/// An `exclude` step, as its host can apply it.
#[derive(Clone, Debug, PartialEq)]
pub struct DslExcludeStep {
    /// The step as the recipe writes it, for `applied_steps`.
    pub step: serde_json::Value,
    pub mode: FilterMode,
    /// The reference and the parameters of each filter.
    pub filters: Vec<(String, BTreeMap<String, serde_json::Value>)>,
}

impl DslExcludeStep {
    /// None for a step that the compiler refuses, and for one whose rows stay in the run.
    fn read(step: &serde_json::Value) -> Option<Self> {
        let mut fields = step
            .as_object()
            .filter(|step| step.contains_key("exclude"))?
            .clone();
        match fields.get("keep_in_oof").map(serde_json::Value::as_bool) {
            Some(Some(true)) => return None,
            Some(Some(false)) => fields.shift_remove("keep_in_oof"),
            _ => None,
        };
        let (lowered, warnings) = collect_compat_dsl_warnings(|| {
            CompatDslLowerer::default().lower_exclude_step(&fields, "dsl")
        });
        let mut first = lowered.ok().filter(|_| warnings.is_empty())?;
        let others = CombinedFilters::of(&first.params).ok()?;
        first.params.remove(COMBINED_FILTERS_PARAM);
        let (mode, others) = others.map_or_else(Default::default, |all| (all.mode, all.filters));
        let first = OtherOperator {
            operator: first.operator,
            params: first.params,
        };
        let filters = std::iter::once(first).chain(others).map(|mut filter| {
            let class = filter.operator.get("class").unwrap_or(&filter.operator);
            let class = class.as_str()?.to_owned();
            let own = filter.operator.get("params");
            filter
                .params
                .extend(object_value_as_map(own).unwrap_or_default());
            Some((class, filter.params))
        });
        Some(Self {
            step: step.clone(),
            mode,
            filters: filters.collect::<Option<_>>()?,
        })
    }
}

/// The step `auto_transfer_preproc`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DslTransferStep {
    /// The options of the recipe. Null when it has none.
    pub options: serde_json::Value,
    /// The steps on the features before it, which the compared rows go through: a list for each
    /// view that `feature_augmentation` made, or only one. The next steps change each view alone.
    pub views: Vec<Vec<serde_json::Value>>,
}

/// The steps of each view after these steps, or the first step that is not a plain one.
fn views(
    steps: Vec<&serde_json::Value>,
) -> std::result::Result<Vec<Vec<serde_json::Value>>, &serde_json::Value> {
    let plain =
        |step: &serde_json::Value| step.is_string() || step.is_array() || step["class"].is_string();
    let none = |step: &&serde_json::Value| step.is_null() || **step == serde_json::json!([]);
    let mut views = vec![Vec::new()];
    for step in steps {
        let Some(operators) = step.get("feature_augmentation") else {
            if !plain(step) {
                return Err(step);
            }
            views.iter_mut().for_each(|view| view.push(step.clone()));
            continue;
        };
        let operators = operators
            .as_array()
            .map_or(vec![operators], |list| list.iter().collect());
        if operators.iter().any(|one| !none(one) && !plain(one)) {
            return Err(step);
        }
        let parents = if step["action"] == "extend" {
            1
        } else {
            views.len()
        };
        let mut made: Vec<Vec<_>> = Vec::new();
        for operator in operators.iter().filter(|one| !none(one)) {
            for view in &views[..parents] {
                let view = [view.as_slice(), &[(*operator).clone()]].concat();
                if step["action"] != "extend" || !views.contains(&view) && !made.contains(&view) {
                    made.push(view);
                }
            }
        }
        if step["action"] == "replace" && !operators.iter().any(none) {
            views.clear();
        }
        views.extend(made);
    }
    Ok(views)
}

/// Whether `key` is written somewhere in `value`.
pub(super) fn holds(value: &serde_json::Value, key: &str) -> bool {
    match value {
        serde_json::Value::Object(fields) => {
            fields.contains_key(key) || fields.values().any(|value| holds(value, key))
        }
        serde_json::Value::Array(items) => items.iter().any(|item| holds(item, key)),
        _ => false,
    }
}

/// The step `auto_transfer_preproc` of these steps, and its place.
fn transfer_step(steps: &[serde_json::Value]) -> Result<Option<(usize, DslTransferStep)>> {
    let refuse = |detail: String| refuse("dsl", TRANSFER_STEP, detail);
    let mut holders = steps.iter().enumerate();
    let mut holders = holders
        .by_ref()
        .filter(|(_, step)| holds(step, TRANSFER_STEP));
    let Some((place, step)) = holders.next() else {
        return Ok(None);
    };
    let (Some(options), None) = (step.get(TRANSFER_STEP), holders.next()) else {
        let detail = "it is one step of the pipeline itself, not of a branch or of a generator";
        return Err(refuse(detail.into()));
    };
    let on_features = steps[..place].iter().filter(|step| {
        let other = ["split", TARGET_STEP]
            .iter()
            .any(|key| step.get(key).is_some());
        !step.is_null() && !other && chart_word(step).is_none()
    });
    let views = views(on_features.collect()).map_err(|step| {
        let detail =
            format!("it compares its candidates after plain steps only; write it before {step}");
        refuse(detail)
    })?;
    // `true` takes every default, and a text is the name of a preset.
    let options = match options {
        serde_json::Value::Bool(true) => serde_json::json!({}),
        serde_json::Value::String(preset) => serde_json::json!({ "preset": preset }),
        options => options.clone(),
    };
    Ok(Some((place, DslTransferStep { options, views })))
}

/// The values of `key`, wherever a generator put them.
fn written<'a>(value: &'a serde_json::Value, key: &str) -> Vec<&'a serde_json::Value> {
    match value {
        serde_json::Value::Object(fields) => {
            let values = fields.iter().flat_map(|(name, value)| match name == key {
                true => vec![value],
                false => written(value, key),
            });
            values.filter(|value| !value.is_null()).collect()
        }
        serde_json::Value::Array(items) => {
            items.iter().flat_map(|item| written(item, key)).collect()
        }
        _ => Vec::new(),
    }
}

/// The places of the steps with a `split`.
fn splitters(steps: &[serde_json::Value]) -> Vec<usize> {
    let places = steps.iter().enumerate();
    let places = places.filter(|(_, step)| step.get("split").is_some());
    places.map(|(place, _)| place).collect()
}

/// Whether a model learns from the predictions that this merge gives.
pub fn reads_predictions(merge: &serde_json::Value) -> bool {
    let mode = merge
        .get("mode")
        .or_else(|| merge.get("strategy"))
        .unwrap_or(merge);
    matches!(mode.as_str(), Some("prediction" | "predictions"))
        || ["prediction", "predictions", "selectors"]
            .iter()
            .any(|key| merge.get(key).is_some())
}

/// The merge immediately before a stack written by a host. Keep a prediction
/// merge that already chooses its inputs. A feature or source merge stays before it.
pub fn stack_merge(
    previous: serde_json::Value,
    after_branch: bool,
    all_branches: bool,
    entry: serde_json::Value,
    aggregation: Option<&str>,
) -> Result<(bool, serde_json::Value)> {
    use serde_json::json;
    if after_branch && !all_branches {
        return Err(refuse("stack", "branch", "this stack reads only its own branch. Put it at the end of each branch or select all branches"));
    }
    let reuse = reads_predictions(&previous);
    let mut merge =
        if !reuse || previous == "predictions" || previous == json!({"predictions":"all"}) {
            json!({"predictions":[entry]})
        } else {
            if entry != json!({"select":{"previous":{}}}) {
                return Err(refuse(
                    "stack",
                    "merge",
                    "this merge already chooses the models. Give the selection only once",
                ));
            }
            previous
        };
    if let Some(rule) = aggregation {
        if merge.is_string() {
            merge = json!({"mode":merge});
        }
        merge["test_aggregation"] = rule.into();
    }
    Ok((reuse, merge))
}

#[test]
fn a_stack_reuses_only_a_prediction_merge() {
    use serde_json::json;
    let previous = json!({"select":{"previous":{}}});
    let source = json!({"sources":["prediction_bands"]});
    let chosen = json!({"predictions":[{"branch":0}]});
    assert_eq!(
        stack_merge(source, false, false, previous.clone(), None).unwrap(),
        (false, json!({"predictions":[previous]}))
    );
    assert_eq!(
        stack_merge(
            chosen.clone(),
            false,
            false,
            previous.clone(),
            Some("best_fold")
        )
        .unwrap(),
        (
            true,
            json!({"predictions":[{"branch":0}],"test_aggregation":"best_fold"})
        )
    );
    assert!(stack_merge(chosen, false, false, json!({"select":["Ridge"]}), None).is_err());
    assert!(stack_merge(json!(null), true, false, previous, None).is_err());
}

fn averages_models(merge: &&serde_json::Value) -> bool {
    let mode = merge.get("mode").unwrap_or(merge).as_str();
    mode.is_some_and(|mode| ["mean", "average", "proba_mean"].contains(&mode))
}

/// Whether a model reads the mean of branches.
fn models_a_mean(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Array(steps) => {
            let steps = steps.iter().filter(|step| !step.is_null());
            let steps = steps.collect::<Vec<_>>();
            let mean =
                |step: &serde_json::Value| step.get("merge").is_some_and(|m| averages_models(&m));
            let read =
                |pair: &[&serde_json::Value]| mean(pair[0]) && is_compat_model_value(pair[1]);
            steps.windows(2).any(read) || steps.into_iter().any(models_a_mean)
        }
        serde_json::Value::Object(fields) => fields.values().any(models_a_mean),
        _ => false,
    }
}

impl DslTrainingRecipe {
    /// What the host has to know or to apply. See `applied_steps` of [`TrainingDataFacts`].
    pub fn host_needs(&self) -> Result<DslHostNeeds> {
        let dsl = serde_json::to_value(&self.dsl)?;
        let first = |key: &str| {
            recipe_steps(&dsl)
                .iter()
                .find(|step| step.get(key).is_some())
        };
        let target = first(TARGET_STEP).map(|step| {
            let operator = &step[TARGET_STEP];
            let alone = operator.as_array().filter(|chain| chain.len() == 1);
            (
                step.clone(),
                alone.map_or(operator, |chain| &chain[0]).clone(),
            )
        });
        let modelless = |step: &serde_json::Value| {
            ["model", "residual"]
                .iter()
                .all(|key| written(step, key).is_empty())
        };
        let steps = recipe_steps(&dsl).iter();
        let before_models = steps.take_while(|step| modelless(step));
        let splitters = splitters(recipe_steps(&dsl));
        let test_split = match splitters[..] {
            [first, second] => {
                let steps = &recipe_steps(&dsl)[..second];
                steps
                    .iter()
                    .all(modelless)
                    .then(|| recipe_steps(&dsl)[first].clone())
            }
            _ => None,
        };
        let folds = splitters.get(usize::from(test_split.is_some()));
        Ok(DslHostNeeds {
            excludes: before_models.filter_map(DslExcludeStep::read).collect(),
            split: folds.map(|place| recipe_steps(&dsl)[*place].clone()),
            test_split,
            compares: self.tuning.is_some()
                || (COMPAT_GENERATOR_KEYWORDS.iter()).any(|key| !written(&dsl, key).is_empty()),
            splits: ["split", "split_invocation"]
                .iter()
                .any(|key| !written(&dsl, key).is_empty()),
            target,
            target_source: written(&dsl, "target_source").first().copied().cloned(),
            fills_missing_sources: written(&dsl, MISSING_SOURCES)
                .iter()
                .any(|policy| *policy == ZERO_WITH_INDICATOR),
            transfer: transfer_step(recipe_steps(&dsl))?.map(|(_, step)| step),
            searches: self.tuning.is_some() || !written(&dsl, "finetune_params").is_empty(),
            seeded: !written(&dsl, "root_seed").is_empty(),
            stacks: written(&dsl, "merge").into_iter().any(|merge| {
                matches!(
                    merge.get("mode").unwrap_or(merge).as_str(),
                    Some("all" | "mixed")
                ) || reads_predictions(merge)
            }) || models_a_mean(&dsl),
            averages: written(&dsl, "merge").iter().any(averages_models),
            residual: !written(&dsl, "residual").is_empty(),
        })
    }

    /// The recipe without the splitter of its folds. The first of two splitters stays: its folds give
    /// the test rows.
    pub fn without_fold_split(mut self) -> Result<Self> {
        let dsl = serde_json::to_value(&self.dsl)?;
        let steps = steps_mut(&mut self.dsl).map_or(&mut [][..], Vec::as_mut_slice);
        if let Some(place) = splitters(recipe_steps(&dsl)).last() {
            steps[*place] = TemplateValue::Null;
        }
        Ok(self)
    }

    /// The recipe without the steps that split the rows or change the target. An empty step keeps
    /// the place of the others. The steps that give other columns for other rows are refused.
    pub(super) fn without_row_steps(mut self) -> Result<Self> {
        for (at, step) in steps_mut(&mut self.dsl).into_iter().flatten().enumerate() {
            let written = serde_json::to_value(&*step)?;
            let needs_rows = repetition_options(&written).map(|(key, _)| key);
            let transfer = holds(&written, TRANSFER_STEP).then_some(TRANSFER_STEP);
            if let Some(key) = needs_rows.or(transfer) {
                let detail = "the rows of the dataset decide how many columns it gives: give the dataset in place of its numbers of columns";
                return Err(refuse(&format!("dsl[{at}]"), key, detail));
            }
            if ["split", TARGET_STEP]
                .iter()
                .any(|key| written.get(key).is_some())
            {
                *step = TemplateValue::Null;
            }
        }
        Ok(self)
    }

    /// The recipe with these steps in place of `auto_transfer_preproc`.
    pub fn with_transfer_steps(mut self, chosen: &[serde_json::Value]) -> Result<Self> {
        let dsl = serde_json::to_value(&self.dsl)?;
        let found = transfer_step(recipe_steps(&dsl))?;
        let (Some((place, _)), Some(steps)) = (found, steps_mut(&mut self.dsl)) else {
            let detail = "the recipe has no such step to replace";
            return Err(refuse("dsl", TRANSFER_STEP, detail));
        };
        self.transfer = Some(HostSteps::new(place, chosen.to_vec()));
        let chosen = chosen.iter().map(TemplateValue::deserialize);
        let chosen = chosen.collect::<std::result::Result<Vec<_>, _>>()?;
        let added = chosen.len();
        steps.splice(place..=place, chosen);
        for chart in self.charts.iter_mut().filter(|chart| chart.before > place) {
            chart.before = chart.before - 1 + added;
        }
        Ok(self)
    }

    /// The recipe without the steps that the host applied, and what the host changed in it. An
    /// empty step keeps the place of the others.
    pub(super) fn without_steps(
        mut self,
        applied: &[serde_json::Value],
    ) -> Result<(Self, Vec<HostSteps>)> {
        let mut changes = Vec::from_iter(self.transfer.clone());
        for step in applied {
            let written = |one: &TemplateValue| serde_json::to_value(one).ok();
            let steps = steps_mut(&mut self.dsl).map_or(&mut [][..], Vec::as_mut_slice);
            let at = steps
                .iter()
                .position(|one| written(one).as_ref() == Some(step));
            let Some(at) = at else {
                let detail = "the host applied a step that the recipe does not have";
                return Err(refuse("dsl", "applied_steps", detail));
            };
            if step.get(TARGET_STEP).is_some() {
                let has = |step: &TemplateValue, key: &str| {
                    written(step).is_some_and(|step| !self::written(&step, key).is_empty())
                };
                let path = format!("dsl[{at}]");
                if steps[..at].iter().any(|step| has(step, "model")) {
                    let detail = "this step gives another target to every model, and a model of the pipeline comes before it: write one pipeline for each of the two tasks";
                    return Err(refuse(&path, TARGET_STEP, detail));
                }
                if steps[at + 1..].iter().any(|step| has(step, TARGET_STEP)) {
                    let detail = "this step cuts the target into classes, which no later step on the target can transform: remove that step";
                    return Err(refuse(&path, TARGET_STEP, detail));
                }
            }
            steps[at] = TemplateValue::Null;
            let transfer = self.transfer.as_ref();
            let at = transfer.map_or(at, |transfer| transfer.place_before(at));
            changes.push(HostSteps::new(at, Vec::new()));
        }
        Ok((self, changes))
    }
}
