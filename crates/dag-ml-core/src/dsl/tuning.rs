//! The `tuning` of a training recipe: one search over the generated structures
//! and the numeric parameters of their models.

use std::num::NonZeroU32;

use super::training_request::{for_each_operator, refuse};
use super::*;

use crate::estimator_role::ESTIMATOR_METHOD_PARAM;
use crate::hpo::{HpoCategory, HpoParameter, HpoPruner, HpoSampler, HpoSearchSpace};
use crate::selection::MetricObjective;

/// A parameter of the model is written `model.<parameter>`.
pub(crate) const MODEL_PATH_PREFIX: &str = "model.";

/// The names are those of `tuning` in the Python SDK.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslTuningOptions {
    pub engine: String,
    /// Absent or `auto`: `tpe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pruner: Option<String>,
    /// Absent: 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Absent: the metric of `selection`, or the default metric of the task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<MetricObjective>,
    #[serde(default = "default_trials")]
    pub n_trials: NonZeroU32,
    pub space: BTreeMap<String, DslTuningValues>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    untagged,
    expecting = "`tuning.space` takes a list of numbers or a range {type: int or float, low, high, step, log}"
)]
pub enum DslTuningValues {
    Choices(Vec<serde_json::Value>),
    Range(DslTuningRange),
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

fn default_trials() -> NonZeroU32 {
    NonZeroU32::new(50).expect("not zero")
}

impl DslTuningOptions {
    pub fn optimizer(&self) -> Result<(HpoSampler, HpoPruner)> {
        let sampler = match self.sampler.as_deref() {
            None | Some("auto") => "tpe",
            Some(name) => name,
        };
        let pruner = match self.pruner.as_deref() {
            None => "none",
            Some("successive_halving") => "asha",
            Some(name) => name,
        };
        Ok((read_name("sampler", sampler)?, read_name("pruner", pruner)?))
    }

    /// The searched parameters, sorted by name: the order is part of the draw.
    pub fn search_space(&self) -> Result<HpoSearchSpace> {
        let parameters = self.space.iter().map(|(path, values)| {
            let refuse = |detail: &str| refuse("tuning.space", path, detail);
            if path.strip_prefix(MODEL_PATH_PREFIX).is_none_or(str::is_empty) {
                return Err(refuse(
                    "a search changes parameters of the model, written `model.<parameter>`; write the settings of another step as choices of `_or_`",
                ));
            }
            let name = path.clone();
            Ok(match values {
                DslTuningValues::Choices(choices) => {
                    let numbers = choices.iter().map(serde_json::Value::as_f64);
                    let numbers = numbers.collect::<Option<Vec<_>>>().ok_or_else(|| {
                        refuse("a search takes numbers; write each value as a model of `_or_`")
                    })?;
                    let values = numbers.into_iter().map(HpoCategory::Float).collect();
                    HpoParameter::Categorical { name, values }
                }
                DslTuningValues::Range(range) => match range.kind {
                    DslTuningRangeKind::Float => HpoParameter::Float {
                        name,
                        low: range.low,
                        high: range.high,
                        step: range.step.unwrap_or(0.0),
                        log: range.log,
                    },
                    DslTuningRangeKind::Int => {
                        let whole = |value: f64| match value.fract() == 0.0 {
                            true => Ok(value as i64),
                            false => Err(refuse("a range of type `int` takes whole numbers")),
                        };
                        HpoParameter::Int {
                            name,
                            low: whole(range.low)?,
                            high: whole(range.high)?,
                            step: whole(range.step.unwrap_or(1.0))?,
                            log: range.log,
                        }
                    }
                },
            })
        });
        let space = HpoSearchSpace {
            parameters: parameters.collect::<Result<_>>()?,
        };
        space
            .validate()
            .map_err(|error| refuse("tuning", "space", error.to_string()))?;
        Ok(space)
    }

    /// The checks that need no structure.
    pub(super) fn admit(&self) -> Result<()> {
        if self.engine != "n4m" {
            let engine = &self.engine;
            return Err(refuse(
                "tuning",
                "engine",
                format!("`{engine}` is not available here; use `n4m` (`optuna` runs in the Python SDK only)"),
            ));
        }
        self.optimizer()?;
        self.search_space().map(drop)
    }

    /// Check each structure, then that a model has each searched parameter.
    pub(super) fn admit_structures(&self, structures: &mut [PipelineDslSpec]) -> Result<()> {
        let mut unread = self.space.keys().collect::<BTreeSet<_>>();
        for structure in structures {
            let mut models = 0;
            for_each_operator(&mut structure.steps, "dsl", &mut |_, kind, step| {
                if kind == NodeKind::Model {
                    models += 1;
                    unread.retain(|path| {
                        let name = &path[MODEL_PATH_PREFIX.len()..];
                        name == ESTIMATOR_METHOD_PARAM || !step.params.contains_key(name)
                    });
                }
                Ok(())
            })?;
            if models != 1 {
                return Err(refuse(
                    "dsl",
                    "tuning",
                    format!("a search needs one model in each structure; this one has {models}"),
                ));
            }
        }
        match unread.first() {
            None => Ok(()),
            Some(path) => Err(refuse(
                "tuning.space",
                path,
                "no model of the recipe has this parameter",
            )),
        }
    }
}

fn read_name<T: DeserializeOwned>(key: &str, name: &str) -> Result<T> {
    serde_json::from_value(name.into()).map_err(|error| refuse("tuning", key, error.to_string()))
}
