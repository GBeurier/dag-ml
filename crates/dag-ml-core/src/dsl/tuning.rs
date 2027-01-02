//! The `tuning` of a training recipe: one search over the generated structures
//! and the numeric parameters of their models.

use std::num::NonZeroU32;

use super::training_request::{for_each_operator, refuse};
use super::*;

use crate::estimator_role::ESTIMATOR_METHOD_PARAM;
use crate::hpo::{HpoPruner, HpoSampler, HpoSearchSpace};
use crate::ids::SampleId;
use crate::runtime::{IntervalMetric, IntervalObjective};
use crate::selection::MetricObjective;

pub use super::tuning_values::*;

/// A parameter of the model is written `model.<parameter>`.
pub(crate) const MODEL_PATH_PREFIX: &str = "model.";

/// The library that proposes the trials of a search.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DslTuningEngine {
    /// The optimiser of Methods, in every language.
    #[default]
    N4m,
    /// The optimiser of the Python host.
    Optuna,
}

impl DslTuningEngine {
    pub fn name(self) -> &'static str {
        match self {
            Self::N4m => "n4m",
            Self::Optuna => "optuna",
        }
    }
}

/// The names are those of `tuning` in the Python SDK.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslTuningOptions {
    /// Absent: `n4m`. The recipe that a result records always names it.
    #[serde(default, deserialize_with = "word")]
    pub engine: DslTuningEngine,
    /// Absent or `auto`: `tpe`. Optuna takes `grid` when each parameter is a list.
    #[serde(
        default,
        deserialize_with = "word",
        skip_serializing_if = "Option::is_none"
    )]
    pub sampler: Option<String>,
    #[serde(
        default,
        deserialize_with = "word",
        skip_serializing_if = "Option::is_none"
    )]
    pub pruner: Option<String>,
    /// Absent: 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Absent: the metric of `selection`, or the default metric of the task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<DslMetric>,
    #[serde(
        default,
        deserialize_with = "word",
        skip_serializing_if = "Option::is_none"
    )]
    pub direction: Option<MetricObjective>,
    /// Absent: every point of a `grid`, the sum of `phases`, or 50.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_trials: Option<NonZeroU32>,
    /// Consecutive parts of the search, each with its sampler.
    #[serde(
        default,
        deserialize_with = "phases",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub phases: Vec<DslTuningPhase>,
    /// The parameters of the first trial. The optimiser proposes the others.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub force_params: BTreeMap<String, serde_json::Value>,
    /// By name: `<step>.<parameter>`, `<step>__<parameter>`, a parameter of the model, or a
    /// step with its choices.
    pub space: BTreeMap<String, DslTuningValues>,
    /// The training rows that score the trials, and that no model learns from. Absent: the
    /// folds of the recipe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub score_sample_ids: Vec<SampleId>,
    /// The coverage of the intervals that a `conformal_...` metric measures. Absent: 0.9.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<f64>,
    /// The training rows that calibrate the intervals of each trial, for a `conformal_...` metric.
    /// No model learns from them. They choose the trial with a metric of the width, which needs no
    /// `score_sample_ids`, and are in no score of the results when other rows score the trials.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibration_sample_ids: Vec<SampleId>,
    /// The name of the recipe for each path that differs from it. The compiler fills it.
    #[serde(skip)]
    pub written: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslTuningPhase {
    pub n_trials: NonZeroU32,
    /// Absent: `tpe`. `auto` is that of a whole search.
    #[serde(
        default,
        deserialize_with = "word",
        skip_serializing_if = "Option::is_none"
    )]
    pub sampler: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslTuningRange {
    #[serde(rename = "type")]
    pub kind: DslTuningRangeKind,
    pub low: f64,
    pub high: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default)]
    pub log: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DslTuningRangeKind {
    Int,
    Float,
}

/// Coverage of the intervals of a search that names none.
const DEFAULT_COVERAGE: f64 = 0.9;
/// Trials of a search that names no number.
const DEFAULT_TRIALS: u32 = 50;
/// The names of engines, samplers, pruners and directions are read in any case, as `TPE`.
fn word<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(
    deserializer: D,
) -> std::result::Result<T, D::Error> {
    let mut word = serde_json::Value::deserialize(deserializer)?;
    if let serde_json::Value::String(word) = &mut word {
        *word = word.trim().to_lowercase();
    }
    T::deserialize(word).map_err(serde::de::Error::custom)
}

/// An empty list would run a search without phases, and a list is no phase.
fn phases<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<DslTuningPhase>, D::Error> {
    use serde::de::Error;
    let phases = Vec::<serde_json::Map<_, _>>::deserialize(deserializer)?;
    if phases.is_empty() {
        return Err(D::Error::custom(
            "`phases` is empty; write one, or remove `phases`",
        ));
    }
    let phases = phases.into_iter().map(serde_json::Value::Object);
    let phases = phases.map(serde_json::from_value);
    phases
        .collect::<serde_json::Result<_>>()
        .map_err(D::Error::custom)
}

const N4M_SAMPLERS: [&str; 11] = [
    "auto", "grid", "binary", "tpe", "random", "sobol", "lhs", "ga", "pso", "cmaes", "gp_ei",
];
const N4M_PRUNERS: [&str; 5] = [
    "none",
    "median",
    "successive_halving",
    "hyperband",
    "racing",
];
const OPTUNA_SAMPLERS: [&str; 5] = ["auto", "grid", "tpe", "random", "cmaes"];
const OPTUNA_PRUNERS: [&str; 4] = ["none", "median", "successive_halving", "hyperband"];

/// The step that ends a recipe, without its charts. A choice can write its steps as one list.
fn last_step(steps: &[PipelineDslStep]) -> Option<&PipelineDslStep> {
    let mut steps = steps.iter().rev();
    match steps.find(|step| !matches!(step, PipelineDslStep::Chart(_)))? {
        PipelineDslStep::Sequential(list) => last_step(&list.steps),
        step => Some(step),
    }
}

impl DslTuningOptions {
    /// The sampler of the whole search, or of its first phase.
    pub fn sampler(&self) -> &str {
        match self.phases.first() {
            Some(phase) => self.phase_sampler(phase),
            None => self.named_sampler(self.sampler.as_deref().unwrap_or(AUTO)),
        }
    }

    pub fn phase_sampler<'a>(&self, phase: &'a DslTuningPhase) -> &'a str {
        self.named_sampler(phase.sampler.as_deref().unwrap_or("tpe"))
    }

    fn named_sampler<'a>(&self, name: &'a str) -> &'a str {
        let lists = || self.space.values().all(|values| values.choices().is_some());
        match name {
            AUTO if self.engine == DslTuningEngine::Optuna && lists() => GRID,
            AUTO => "tpe",
            name => self.sampler_name(name),
        }
    }

    /// `binary` is the name of the documentation for the `ternary` search of Methods.
    fn sampler_name<'a>(&self, name: &'a str) -> &'a str {
        match name {
            "binary" if self.engine == DslTuningEngine::N4m => "ternary",
            name => name,
        }
    }

    pub fn pruner(&self) -> &str {
        match self.pruner.as_deref() {
            None => "none",
            Some("successive_halving") if self.engine == DslTuningEngine::N4m => "asha",
            Some(name) => name,
        }
    }

    /// DAG-ML itself tries each point of the space.
    pub fn is_grid(&self) -> bool {
        let whole = self.engine == DslTuningEngine::N4m && self.phases.is_empty();
        whole && self.sampler() == GRID
    }

    /// The sampler and the pruner of Methods.
    pub fn optimizer(&self) -> Result<(HpoSampler, HpoPruner)> {
        let sampler = read_name("sampler", self.sampler())?;
        Ok((sampler, read_name("pruner", self.pruner())?))
    }

    /// The number of trials, but for a grid that names none.
    pub fn trials(&self) -> u32 {
        let phases = self.phases.iter().map(|phase| phase.n_trials.get());
        match self.n_trials {
            Some(trials) => trials.get(),
            None if self.phases.is_empty() => DEFAULT_TRIALS,
            None => phases.sum(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed.unwrap_or(0)
    }

    /// The searched parameters, sorted by name: the order is part of the draw.
    pub fn search_space(&self) -> Result<HpoSearchSpace> {
        let parameters = self.space.iter().map(|(path, values)| {
            let mut whens = self
                .space
                .values()
                .filter_map(|values| values.when.as_ref());
            let named = whens.any(|when| when.parameter == *path);
            let parameter = values.parameter(path.clone(), named);
            parameter.map_err(|detail| refuse("tuning.space", self.written_name(path), detail))
        });
        let space = HpoSearchSpace {
            parameters: parameters.collect::<Result<_>>()?,
        };
        space
            .validate()
            .map_err(|error| refuse("tuning", "space", error.to_string()))?;
        Ok(space)
    }

    /// The other parameter that decides if `path` is active, with the names of its
    /// choices that do.
    pub fn condition(&self, path: &str) -> Result<Option<(&str, Vec<String>)>> {
        let Some(values) = self.space.get(path) else {
            return Ok(None);
        };
        let Some(when) = &values.when else {
            return Ok(None);
        };
        let refuse = |detail: String| refuse("tuning.space", self.written_name(path), detail);
        let parent = self.space.get(&when.parameter);
        let name = self.written_name(&when.parameter);
        let missing = || refuse(format!("`{name}` is not a searched parameter"));
        let parent = parent.ok_or_else(missing)?;
        let labels = values.active_labels(parent).map_err(refuse)?;
        Ok(Some((&when.parameter, labels)))
    }

    /// Ask for the parent choice first. An inactive child must not consume a draw.
    pub fn is_active(
        &self,
        path: &str,
        choice: impl FnOnce(&str) -> Result<Option<usize>>,
    ) -> Result<bool> {
        let Some((parent, labels)) = self.condition(path)? else {
            return Ok(true);
        };
        let chosen =
            choice(parent)?.and_then(|index| self.space[parent].labels().into_iter().nth(index));
        Ok(chosen.is_some_and(|label| labels.contains(&label)))
    }

    /// `params` without the parameters whose condition is not met.
    pub fn active(
        &self,
        mut params: BTreeMap<String, serde_json::Value>,
    ) -> Result<BTreeMap<String, serde_json::Value>> {
        loop {
            let mut inactive = None;
            for path in params.keys() {
                if !self.is_active(path, |parent| {
                    Ok(params
                        .get(parent)
                        .and_then(|value| self.space[parent].position(value)))
                })? {
                    inactive = Some(path.clone());
                }
            }
            match inactive {
                Some(path) => params.remove(&path),
                None => return Ok(params),
            };
        }
    }

    /// The intervals that score the trials. None for a metric of the predictions.
    pub fn intervals(&self) -> Option<IntervalObjective> {
        Some(IntervalObjective {
            metric: IntervalMetric::named(self.metric.as_ref()?.name())?,
            coverage: self.coverage.unwrap_or(DEFAULT_COVERAGE),
            calibration_sample_ids: self.calibration_sample_ids.iter().cloned().collect(),
        })
    }

    fn admit_intervals(&self) -> Result<()> {
        let refuse = |key: &str, detail: String| Err(refuse("tuning", key, detail));
        let Some(own) = self.intervals() else {
            for (key, given) in [
                ("coverage", self.coverage.is_some()),
                (
                    "calibration_sample_ids",
                    !self.calibration_sample_ids.is_empty(),
                ),
            ] {
                if given {
                    let detail = "only a metric of the intervals reads it, such as `conformal_mean_width`: write one, or remove this option";
                    return refuse(key, detail.into());
                }
            }
            return Ok(());
        };
        let name = own.metric.name();
        if self
            .direction
            .is_some_and(|direction| direction != own.metric.objective())
        {
            return refuse("direction", format!("`{name}` has the opposite objective"));
        }
        let reads_score_rows = own.metric.reads_score_rows();
        for (key, missing) in [
            (
                "score_sample_ids",
                reads_score_rows && self.score_sample_ids.is_empty(),
            ),
            (
                "calibration_sample_ids",
                self.calibration_sample_ids.is_empty(),
            ),
        ] {
            if missing {
                let needs = match reads_score_rows {
                    true => "needs rows that calibrate the intervals of each trial and other rows that score them: write both `calibration_sample_ids` and `score_sample_ids`",
                    false => "needs rows that calibrate the intervals of each trial: write `calibration_sample_ids`",
                };
                return refuse(key, format!("`{name}` {needs}"));
            }
        }
        if self.pruner() != "none" {
            return refuse("pruner", format!("`{name}` scores each trial on one fold, so nothing can stop earlier; remove `pruner`"));
        }
        crate::conformal::validate_conformal_coverages(&[own.coverage])
            .or_else(|error| refuse("coverage", error.to_string()))
    }

    /// The checks that need no structure.
    pub(super) fn admit(&self) -> Result<()> {
        self.admit_intervals()?;
        for path in self.space.keys() {
            let named = path.split_once('.');
            if named.is_none_or(|(step, name)| step.is_empty() || name.is_empty()) {
                return Err(refuse(
                    "tuning.space",
                    self.written_name(path),
                    "write a parameter as `model.<parameter>` or `<name of the step>.<parameter>`",
                ));
            }
        }
        let space = self.search_space();
        match self.engine {
            DslTuningEngine::N4m if self.is_grid() => self.admit_grid()?,
            DslTuningEngine::N4m => {
                for phase in &self.phases {
                    if phase.sampler.as_deref() == Some(GRID) {
                        return Err(refuse(
                            "tuning",
                            "phases",
                            "`grid` tries every value alone; use it without `phases`",
                        ));
                    }
                    read_name::<HpoSampler>("phases", self.phase_sampler(phase))?;
                }
                self.optimizer()?;
                space?;
            }
            DslTuningEngine::Optuna => {
                known(self.pruner(), "pruner", &OPTUNA_PRUNERS)?;
                let samplers = self.phases.iter().map(|phase| self.phase_sampler(phase));
                for sampler in samplers.chain([self.sampler()]) {
                    known(sampler, "sampler", &OPTUNA_SAMPLERS)?;
                    if sampler == GRID {
                        self.admit_points()?;
                    }
                }
            }
        }
        if !self.phases.is_empty() {
            let total = self
                .phases
                .iter()
                .map(|phase| u64::from(phase.n_trials.get()));
            let total = total.sum::<u64>();
            if self
                .n_trials
                .is_some_and(|trials| u64::from(trials.get()) != total)
            {
                return Err(refuse(
                    "tuning",
                    "n_trials",
                    format!(
                        "`n_trials` asks for {} trials and the `phases` have {total}: remove `n_trials`",
                        self.trials()
                    ),
                ));
            }
            if self.sampler.is_some() {
                return Err(refuse(
                    "tuning",
                    "sampler",
                    "each of the `phases` names its sampler; remove `sampler`",
                ));
            }
            if u32::try_from(total).is_err() {
                return Err(refuse("tuning", "phases", "too many trials"));
            }
        }
        for path in self.space.keys() {
            let mut parent = self.condition(path)?;
            let mut seen = BTreeSet::from([path.as_str()]);
            while let Some((name, _)) = parent {
                if !seen.insert(name) {
                    let detail = format!("`{}` depends on itself", self.written_name(name));
                    return Err(refuse("tuning.space", self.written_name(path), detail));
                }
                parent = self.condition(name)?;
            }
        }
        for (path, value) in &self.force_params {
            let name = self.written_name(path);
            let refuse = |detail: String| refuse("tuning.force_params", name, detail);
            let values = self.space.get(path);
            let values = values.ok_or_else(|| refuse("this parameter is not searched".into()))?;
            if values.choices().is_some() && values.position(value).is_none() {
                return Err(refuse(format!("{value} is not one of the choices")));
            }
        }
        Ok(())
    }

    fn admit_grid(&self) -> Result<()> {
        self.search_space()?;
        for (key, used) in [
            ("pruner", self.pruner() != "none"),
            ("force_params", !self.force_params.is_empty()),
        ] {
            if used {
                return Err(refuse(
                    "tuning",
                    key,
                    format!("a grid tries every value to its end; remove `{key}`"),
                ));
            }
        }
        self.admit_points()
    }

    /// A grid needs a finite number of values.
    fn admit_points(&self) -> Result<()> {
        for (path, values) in &self.space {
            values
                .grid()
                .map_err(|detail| refuse("tuning.space", self.written_name(path), detail))?;
        }
        Ok(())
    }

    /// Check each structure, then that a step has each searched parameter.
    pub(super) fn admit_structures<'a>(
        &self,
        structures: impl IntoIterator<Item = &'a mut PipelineDslSpec>,
    ) -> Result<()> {
        let mut unread = self.space.keys().collect::<BTreeSet<_>>();
        for structure in structures {
            let mut models = 0;
            for_each_operator(&mut structure.steps, "dsl", &mut |_, kind, step| {
                models += usize::from(kind == NodeKind::Model);
                unread.retain(|path| {
                    let name = searched_parameter(path, &kind, step.metadata.as_deref());
                    name.is_none_or(|name| {
                        name == ESTIMATOR_METHOD_PARAM || !has_parameter(step.params, name)
                    })
                });
                Ok(())
            })?;
            use PipelineDslStep::{MergeModel, Model};
            let last = last_step(&structure.steps);
            if models == 0 || models > 1 && !matches!(last, Some(Model(_) | MergeModel(_))) {
                return Err(refuse(
                    "dsl",
                    "tuning",
                    format!("a search needs one last model in each structure; this one has {models} models, and no single one reads the predictions of the others"),
                ));
            }
            let mut paths = self.space.keys();
            let unnamed = paths.find(|path| models > 1 && path.starts_with(MODEL_PATH_PREFIX));
            if let Some(path) = unnamed {
                let detail = format!("the pipeline has {models} models: give a `name` to the model, and write `<name of the model>.<parameter>`");
                return Err(refuse("tuning.space", self.written_name(path), detail));
            }
        }
        match unread.first() {
            None => Ok(()),
            Some(path) => {
                let name = self.written_name(path);
                let detail = match path.starts_with(MODEL_PATH_PREFIX) {
                    true if name.starts_with(MODEL_PATH_PREFIX) => {
                        "no model of the recipe has this parameter"
                    }
                    true => "no step of the recipe has this name, and its model has no such parameter; write `<name of the step>.<parameter>`",
                    false => "the step of this name has no such parameter",
                };
                Err(refuse("tuning.space", name, detail))
            }
        }
    }
}

const GRID: &str = "grid";
const AUTO: &str = "auto";

/// The parameter of a step that `path` names: `model.<parameter>` for the model,
/// or `<name>.<parameter>` with the `name` of the step.
pub fn searched_parameter<'a>(
    path: &'a str,
    kind: &NodeKind,
    metadata: Option<&BTreeMap<String, serde_json::Value>>,
) -> Option<&'a str> {
    let model = path.strip_prefix(MODEL_PATH_PREFIX);
    if let Some(name) = model.filter(|_| *kind == NodeKind::Model) {
        return Some(name);
    }
    let name = metadata?.get("dsl_name")?.as_str()?;
    path.strip_prefix(name)?.strip_prefix('.')
}

/// Whether an operator with `params` has the parameter `name`: its own, or
/// `<outer>__<inner>` in the value of its parameter `<outer>`.
pub(crate) fn has_parameter(params: &BTreeMap<String, serde_json::Value>, name: &str) -> bool {
    let outer = name.split_once("__").map(|(outer, _)| outer);
    params.contains_key(name) || outer.is_some_and(|outer| params.contains_key(outer))
}

/// The parameter in `path`, without the step.
pub(crate) fn searched_name(path: &str) -> &str {
    path.split_once('.').map_or(path, |(_, name)| name)
}

fn known(name: &str, key: &str, names: &[&str]) -> Result<()> {
    match names.contains(&name) {
        true => Ok(()),
        false => Err(unknown(DslTuningEngine::Optuna, key, name, names)),
    }
}

fn unknown(engine: DslTuningEngine, key: &str, name: &str, names: &[&str]) -> DagMlError {
    let (engine, names) = (engine.name(), names.join(", "));
    refuse(
        "tuning",
        key,
        format!("`{engine}` has no `{name}`; write one of {names}"),
    )
}

fn read_name<T: DeserializeOwned>(key: &str, name: &str) -> Result<T> {
    serde_json::from_value(name.into()).map_err(|_| {
        let names: &[&str] = match key {
            "pruner" => &N4M_PRUNERS,
            _ => &N4M_SAMPLERS,
        };
        unknown(DslTuningEngine::N4m, key, name, names)
    })
}
