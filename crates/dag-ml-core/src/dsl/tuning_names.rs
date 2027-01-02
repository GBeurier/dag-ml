//! The names that a user writes in `tuning`, and the rows that score its trials.
//!
//! `ridge__alpha`, `ridge.alpha` and `alpha` can name one parameter. The search has one
//! path for it, `model.alpha`, and its results show the name of the recipe.

use super::training_request::{
    invalid, refuse, DslTrainingRecipe, TrainingDataFacts, TrainingTask,
};
use super::tuning::MODEL_PATH_PREFIX;
use super::*;

use crate::ids::{FoldId, SampleId};
use crate::runtime::IntervalObjective;
use crate::split::SplitFoldIndices;

/// The fold of the rows of `score_sample_ids`.
const SCORE_FOLD: &str = "score_data";
/// The fold of the rows of `calibration_sample_ids`, when they choose the trial alone.
const CALIBRATION_FOLD: &str = "calibration_data";
/// The head of the paths of the model.
const MODEL: &str = "model";

/// The objects that can be a step, wherever a branch or a generator put them.
fn for_each_step<'a>(
    value: &'a serde_json::Value,
    visit: &mut impl FnMut(&'a serde_json::Map<String, serde_json::Value>),
) {
    match value {
        serde_json::Value::Array(items) => {
            items.iter().for_each(|item| for_each_step(item, visit));
        }
        serde_json::Value::Object(fields) => {
            visit(fields);
            // A list is the steps of a branch with this name.
            let inner = fields.iter().filter(|(key, value)| {
                value.is_array()
                    || !["params", "metadata", "train_params", "finetune_params"]
                        .contains(&key.as_str())
            });
            inner.for_each(|(_, value)| for_each_step(value, visit));
        }
        _ => {}
    }
}

/// Whether a model, or one of those that `_or_` offers, has a parameter `model`.
fn wraps_a_model(model: &serde_json::Value) -> bool {
    match model.get("_or_").and_then(serde_json::Value::as_array) {
        Some(choices) => choices
            .iter()
            .any(|one| wraps_a_model(one.get(MODEL).unwrap_or(one))),
        None => model.pointer("/params/model").is_some(),
    }
}

/// The names of the steps of a recipe, which `tuning` can write before a parameter.
pub struct DslStepNames<'a> {
    names: BTreeSet<&'a str>,
    /// The name of the only model: its parameters have the path `model.<parameter>`.
    model: Option<&'a str>,
    /// The only model has a parameter `model`, as a fusion that ends with a model.
    wraps: bool,
}

impl<'a> DslStepNames<'a> {
    /// `dsl` is the pipeline of a recipe, as a list of steps or as an object.
    pub fn of(dsl: &'a serde_json::Value) -> Self {
        let steps = recipe_steps(dsl);
        let mut names = BTreeSet::from([MODEL]);
        for step in steps {
            for_each_step(step, &mut |fields| {
                names.extend(fields.get("name").and_then(serde_json::Value::as_str));
            });
        }
        let mut inside = 0;
        for step in steps {
            for_each_step(step, &mut |fields| {
                inside += usize::from(fields.contains_key(MODEL));
            });
        }
        // The models of a stack have their own names.
        let model = steps.iter().find(|step| step.get(MODEL).is_some());
        let model = model.filter(|_| inside == 1);
        let choices = steps.iter().filter(|step| step.get("_or_").is_some());
        let wraps = match model {
            Some(step) => wraps_a_model(&step[MODEL]),
            None => choices.into_iter().any(wraps_a_model),
        };
        // A bare operator in a branch can be a model too.
        let branches = steps.iter().any(|step| step.get("branch").is_some());
        let model = model.filter(|_| !branches);
        let model = model.and_then(|step| step.get("name")?.as_str());
        Self {
            names,
            model,
            wraps,
        }
    }

    /// The path of a written name: `<step>.<parameter>`, or the name of a step alone. `.`
    /// and `__` have one meaning, and a name without a step is a parameter of the model. When
    /// the model has a parameter `model`, `model__alpha` is in this one, and `model.alpha` is
    /// its own.
    pub fn path(&self, written: &str) -> String {
        let written = written.trim();
        if self.wraps && written.starts_with("model__") {
            return format!("{MODEL_PATH_PREFIX}{}", written.replace('.', "__"));
        }
        let name = written.replace("__", ".");
        let (step, parameter) = match name.split_once('.') {
            Some((step, parameter)) => (step, Some(parameter.replace('.', "__"))),
            None => (name.as_str(), None),
        };
        if !self.names.contains(step) {
            return format!("{MODEL_PATH_PREFIX}{}", written.replace('.', "__"));
        }
        let step = if self.model == Some(step) {
            MODEL
        } else {
            step
        };
        match parameter {
            Some(parameter) => format!("{step}.{parameter}"),
            None => step.to_string(),
        }
    }

    /// Whether a key of `tuning.space` is the name of a step: its values are operators.
    pub fn is_step(&self, written: &str) -> bool {
        !self.path(written).contains('.')
    }
}

impl DslTuningOptions {
    /// These options with one path for each parameter.
    fn with_paths(&self, steps: &DslStepNames<'_>) -> Result<Self> {
        let mut tuning = self.clone();
        tuning.space.clear();
        for (name, values) in &self.space {
            let (path, mut values) = (steps.path(name), values.clone());
            if let Some(when) = &mut values.when {
                when.parameter = steps.path(&when.parameter);
            }
            if tuning.space.insert(path.clone(), values).is_some() {
                let other = tuning.written_name(&path);
                let detail = format!("`{other}` names the same parameter; write one of them");
                return Err(refuse("tuning.space", name, detail));
            }
            if path != *name {
                tuning.written.insert(path, name.clone());
            }
        }
        tuning.force_params.clear();
        for (name, value) in &self.force_params {
            let path = steps.path(name);
            if path != *name && !tuning.space.contains_key(&path) {
                tuning.written.insert(path.clone(), name.clone());
            }
            tuning.force_params.insert(path, value.clone());
        }
        Ok(tuning)
    }

    /// The name that the recipe gives to the parameter `path`.
    pub fn written_name<'a>(&'a self, path: &'a str) -> &'a str {
        self.written.get(path).map_or(path, String::as_str)
    }

    /// What the user must know about a metric of the intervals that the search obeys.
    pub(super) fn interval_warnings(&self) -> Vec<String> {
        let Some(own) = self.intervals() else {
            return Vec::new();
        };
        let (name, scored) = (own.metric.name(), self.score_sample_ids.len());
        let mut told = Vec::new();
        if own.metric.ranks_the_draw() {
            told.push(format!("tuning: `{name}`: a calibration gives every trial the coverage {}, so this metric ranks the draw of the score rows, not the models; the usual choice is `conformal_interval_score` or `conformal_mean_width`", own.coverage));
        }
        if !own.metric.reads_score_rows() && scored > 0 {
            told.push(format!("tuning: `{name}` reads the calibration rows alone: the {scored} score rows do not take part in the choice, and no model learns from them"));
        }
        told
    }

    /// Which rows chose the parameters, when the search names them.
    pub fn rows_notice(&self) -> Option<String> {
        let (scored, calibration) = (
            self.score_sample_ids.len(),
            self.calibration_sample_ids.len(),
        );
        let Some(own) = self.intervals() else {
            return (scored > 0).then(|| format!("{scored} rows scored the trials of the search; the final model does not learn from them"));
        };
        let chose = match own.metric.reads_score_rows() {
            true => format!("{calibration} rows calibrated the intervals of each trial and {scored} rows scored them, and both chose the parameters"),
            false => format!("{calibration} rows calibrated the intervals of each trial and chose the parameters"),
        };
        Some(format!("{chose}. The final model does not learn from them, and they cannot calibrate its intervals: give other rows to its calibration"))
    }

    /// `params` under the names of the recipe.
    pub(crate) fn in_written_names(
        &self,
        params: BTreeMap<String, serde_json::Value>,
    ) -> BTreeMap<String, serde_json::Value> {
        let params = params.into_iter();
        let params = params.map(|(path, value)| (self.written_name(&path).to_string(), value));
        params.collect()
    }
}

impl DslTrainingRecipe {
    /// The recipe with one path for each searched parameter. Paths stay as they are.
    pub(crate) fn with_tuning_paths(mut self) -> Result<Self> {
        if let Some(tuning) = &self.tuning {
            let dsl = serde_json::to_value(&self.dsl)?;
            self.tuning = Some(tuning.with_paths(&DslStepNames::of(&dsl))?);
        }
        Ok(self)
    }

    /// The recipe for other rows than those that it names, with the count of the rows that
    /// scored its trials. Its search then needs the folds of the new rows.
    pub fn for_other_rows(mut self) -> (Self, usize) {
        let rows = self.tuning.as_mut().map(|tuning| {
            tuning.calibration_sample_ids.clear();
            &mut tuning.score_sample_ids
        });
        let count = rows.map_or(0, |rows| std::mem::take(rows).len());
        (self, count)
    }
}

/// `data` with the rows of `score_sample_ids` as the validation rows of its only fold, and with
/// those of `calibration_sample_ids` in neither part. Without the first ones, the second ones
/// validate. None when the recipe names no such row.
pub(super) fn with_score_rows(
    recipe: &DslTrainingRecipe,
    data: &TrainingDataFacts,
    sample_ids: &[SampleId],
) -> Result<Option<TrainingDataFacts>> {
    let scored = recipe.tuning.iter().flat_map(|one| &one.score_sample_ids);
    let mut scored = scored.collect::<BTreeSet<_>>();
    let intervals = recipe.tuning.as_ref().and_then(DslTuningOptions::intervals);
    let (key, fold) = match (scored.is_empty(), &intervals) {
        (false, _) => ("score_sample_ids", SCORE_FOLD),
        (true, Some(_)) => ("calibration_sample_ids", CALIBRATION_FOLD),
        (true, None) => return Ok(None),
    };
    let refuse = |detail: String| refuse("tuning", key, detail);
    if !data.declared_folds.is_empty() {
        let detail = "the folds of the data score the trials; remove one of the two";
        return Err(refuse(detail.into()));
    }
    let mut left_out = match &intervals {
        Some(own) => admit_calibration(own, &scored, data, sample_ids)?,
        None => BTreeSet::new(),
    };
    if scored.is_empty() {
        scored = std::mem::take(&mut left_out);
    }
    let rows = sample_ids.iter().enumerate();
    let rows = rows.filter(|(_, id)| !left_out.contains(id));
    let (validation, train): (Vec<_>, Vec<_>) = rows.partition(|(_, id)| scored.remove(id));
    if let Some(id) = scored.first() {
        let detail = format!("`{id}` is not a training row of the dataset");
        return Err(refuse(detail));
    }
    if train.is_empty() {
        let detail = "these are all the training rows, and the model needs others";
        return Err(refuse(detail.into()));
    }
    let places = |rows: Vec<(usize, &SampleId)>| rows.into_iter().map(|(place, _)| place).collect();
    let mut data = data.clone();
    data.declared_fold_ids = vec![FoldId::new(fold)?];
    data.declared_folds = vec![SplitFoldIndices {
        train: places(train),
        validation: places(validation),
        repetition: 0,
    }];
    Ok(Some(data))
}

/// The rows that calibrate the intervals of each trial. They are enough for the coverage, and
/// share no sample and no group with those that score or train.
fn admit_calibration<'a>(
    intervals: &'a IntervalObjective,
    scored: &BTreeSet<&SampleId>,
    data: &TrainingDataFacts,
    sample_ids: &[SampleId],
) -> Result<BTreeSet<&'a SampleId>> {
    let refuse = |detail: String| Err(refuse("tuning", "calibration_sample_ids", detail));
    let name = intervals.metric.name();
    if data.task != TrainingTask::Regression {
        return refuse(format!("`{name}` measures the intervals of a regression, and this dataset has classes: write a metric of classes, such as `balanced_accuracy`"));
    }
    let known = sample_ids.iter().collect::<BTreeSet<_>>();
    let rows = intervals
        .calibration_sample_ids
        .iter()
        .collect::<BTreeSet<_>>();
    if let Some(id) = rows.iter().find(|id| !known.contains(*id)) {
        return refuse(format!("`{id}` is not a training row of the dataset"));
    }
    let blocks = data.relations.split_blocks()?;
    let block = |id: &SampleId| blocks.get(id).map(|block| block.as_str().to_owned());
    let unit = |id: &SampleId| block(id).unwrap_or_else(|| id.to_string());
    let units = rows.iter().map(|id| unit(id)).collect::<BTreeSet<_>>();
    for id in sample_ids.iter().filter(|id| !rows.contains(id)) {
        if units.contains(&unit(id)) {
            let part = if scored.contains(id) {
                "scores the trials"
            } else {
                "trains"
            };
            return refuse(format!("`{id}` {part}, and its sample or group is also in the calibration rows: the intervals would look better than they are. Move all rows of a sample or group to one part"));
        }
    }
    if let Some(id) = rows.iter().find(|id| scored.contains(*id)) {
        return refuse(format!(
            "`{id}` also scores the trials: a row takes one part"
        ));
    }
    let least = crate::conformal::minimum_conformal_sample_count(intervals.coverage);
    let least = least.map_err(|error| invalid(error.to_string()))?;
    if (units.len() as u64) < least {
        return refuse(format!(
            "a coverage of {} needs {least} independent calibration samples or groups, and there are {}: give more rows, or a lower `coverage`",
            intervals.coverage, units.len()
        ));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `alpha` of a fusion that ends with a ridge is in its parameter `model`.
    #[test]
    fn a_name_reaches_the_model_inside_a_model() {
        let fusion = json!([{"name": "scaler", "transform": "scale"}, {"name": "fusion", "model":
            {"class": "fusion", "params": {"model": {"class": "ridge"}}}}]);
        let ridge = json!([{"model": {"class": "ridge", "params": {"alpha": 1}}}]);
        let (fusion, ridge) = (DslStepNames::of(&fusion), DslStepNames::of(&ridge));
        for (written, path) in [
            ("model__alpha", "model.model__alpha"),
            ("fusion__model__alpha", "model.model__alpha"),
            ("model.alpha", "model.alpha"),
            ("source_weights__image", "model.source_weights__image"),
            ("scaler__power", "scaler.power"),
        ] {
            assert_eq!(fusion.path(written), path, "{written}");
            assert_eq!(fusion.path(&format!(" {written} ")), path);
            assert_eq!(fusion.path(path), path);
        }
        assert_eq!(ridge.path("model__alpha"), "model.alpha");
        let branch = json!([{"branch": {"a": [{"class": "ridge"}]}}, {"name": "fusion", "model":
            {"class": "fusion", "params": {"model": {"class": "ridge"}}}}]);
        let branch = DslStepNames::of(&branch);
        assert_eq!(branch.path("model__alpha"), "model.model__alpha");
        assert_eq!(branch.path("fusion__model__alpha"), "fusion.model__alpha");

        // The choices of a step are models too, with or without a fusion among them.
        let inside = json!({"class": "fusion", "params": {"model": {"class": "ridge"}}});
        for (recipe, path) in [
            (
                json!([{"model": {"_or_": [inside, inside]}}]),
                "model.model__alpha",
            ),
            (
                json!([{"_or_": [{"model": {"class": "ridge"}}, {"model": inside}]}]),
                "model.model__alpha",
            ),
            (
                json!([{"model": {"_or_": [{"class": "ridge"}, {"class": "pls"}]}}]),
                "model.alpha",
            ),
            (
                json!([{"_or_": [{"class": "scale"}, null]}, {"model": {"class": "ridge"}}]),
                "model.alpha",
            ),
        ] {
            assert_eq!(
                DslStepNames::of(&recipe).path("model__alpha"),
                path,
                "{recipe}"
            );
        }
    }
}
