//! The pipelines that a training recipe refits after the cross-validation.
use super::DslMetric;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::cv_refit::{RefitCriterion, RefitRanking};
use crate::selection::{MetricObjective, SelectionMetric};
use crate::Result;

/// `true` refits the best pipeline, `false` none and `{"top_k": 3}` the best three. A list has
/// several criteria: the pipelines of each one are refitted, and the first criterion gives the
/// best one.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum DslRefit {
    Best(bool),
    Ranked(DslRankedRefit),
    Several(Vec<DslRankedRefit>),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DslRankedRefit {
    pub top_k: usize,
    /// `rmsecv`, the default: the score over the validation rows of all the folds together.
    /// `mean_val`: the mean of the scores of the folds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ranking: Option<String>,
    /// Absent: the metric that selects.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric: Option<DslMetric>,
    /// Which values are the best. A metric of the host needs it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<MetricObjective>,
}

impl DslRefit {
    /// Whether a pipeline gets a final model.
    pub fn refits(&self) -> bool {
        *self != Self::Best(false)
    }

    /// What ranks the pipelines to refit. `true` and `false` have no criterion.
    pub fn criteria(&self) -> Result<Vec<RefitCriterion>> {
        let written = match self {
            Self::Best(_) => &[],
            Self::Ranked(one) => std::slice::from_ref(one),
            Self::Several(all) => all.as_slice(),
        };
        let read = |one: &DslRankedRefit| {
            let named = one.metric.as_ref().map(|_| {
                // The name is given, so the default is not read.
                let default = SelectionMetric {
                    name: "rmse".into(),
                    objective: MetricObjective::Minimize,
                };
                let name = one.metric.as_ref();
                let (path, key) = ("refit", "direction");
                super::training_request::read_metric(path, key, name, one.direction, &default)
            });
            Ok(RefitCriterion {
                top_k: one.top_k,
                ranking: match one.ranking.as_deref() {
                    Some("mean_val") => RefitRanking::FoldMean,
                    _ => RefitRanking::Pooled,
                },
                metric: named.transpose()?,
            })
        };
        written.iter().map(read).collect()
    }
}

impl Default for DslRefit {
    fn default() -> Self {
        Self::Best(true)
    }
}

impl<'de> Deserialize<'de> for DslRefit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        read(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

fn read(value: Value) -> std::result::Result<DslRefit, String> {
    match value {
        Value::Bool(refit) => Ok(DslRefit::Best(refit)),
        Value::Object(fields) => Ok(DslRefit::Ranked(read_ranked(fields)?)),
        Value::Array(items) if !items.is_empty() && items.iter().all(Value::is_object) => {
            let items = items.into_iter().filter_map(|item| match item {
                Value::Object(fields) => Some(read_ranked(fields)),
                _ => None,
            });
            Ok(DslRefit::Several(
                items.collect::<std::result::Result<_, _>>()?,
            ))
        }
        other => Err(format!(
            "`refit` accepts true, false, {{\"top_k\": 2}} or a list of such criteria, not {other}"
        )),
    }
}

fn read_ranked(fields: Map<String, Value>) -> std::result::Result<DslRankedRefit, String> {
    let mut refit = DslRankedRefit {
        top_k: 1,
        ranking: None,
        metric: None,
        direction: None,
    };
    for (key, value) in fields {
        match (key.as_str(), value) {
            ("top_k", value) => {
                let top_k = value.as_u64().filter(|top_k| *top_k > 0);
                refit.top_k = top_k.and_then(|k| k.try_into().ok()).ok_or_else(|| {
                    format!("`refit.top_k` is a positive number of pipelines, not {value}")
                })?;
            }
            ("ranking", Value::String(name)) if name == "rmsecv" || name == "mean_val" => {
                refit.ranking = Some(name);
            }
            ("ranking", value) => {
                return Err(format!(
                    "`refit.ranking` is `rmsecv`, the score over the validation rows of all the \
                     folds, or `mean_val`, the mean of the scores of the folds, not {value}"
                ))
            }
            ("metric", value) => {
                refit.metric = Some(serde_json::from_value(value.clone()).map_err(|_| {
                    format!("`refit.metric` is the name of a metric, or one of yours, not {value}")
                })?);
            }
            ("direction", value) => {
                refit.direction = Some(serde_json::from_value(value.clone()).map_err(|_| {
                    format!("`refit.direction` is `minimize` or `maximize`, not {value}")
                })?);
            }
            (key, _) => {
                return Err(format!(
                    "`refit` does not read `{key}`; it accepts `top_k`, `ranking`, `metric` and `direction`"
                ))
            }
        }
    }
    Ok(refit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_refit_is_a_switch_or_a_number_of_pipelines() {
        let refit = |value| serde_json::from_value::<DslRefit>(value).unwrap();
        assert!(refit(json!(true)).refits() && !refit(json!(false)).refits());
        assert!(refit(json!(true)).criteria().unwrap().is_empty());
        let several = json!([{"top_k": 2}, {"top_k": 1, "ranking": "mean_val", "metric": "mae"}]);
        for value in [json!({"top_k": 2}), several.clone()] {
            assert_eq!(serde_json::to_value(refit(value.clone())).unwrap(), value);
        }
        let criteria = refit(several).criteria().unwrap();
        assert_eq!(criteria[0], RefitCriterion::best(2));
        assert_eq!(criteria[1].ranking, RefitRanking::FoldMean);
        let mae = SelectionMetric {
            name: "mae".into(),
            objective: MetricObjective::Minimize,
        };
        assert_eq!(criteria[1].metric, Some(mae));
        let own = json!({"metric": "worst_error", "direction": "minimize"});
        let own = read(own).unwrap().criteria().unwrap();
        assert_eq!(own[0].metric.as_ref().unwrap().name, "worst_error");
        let error = read(json!({"metric": "worst_error"})).unwrap().criteria();
        let error = error.unwrap_err().to_string();
        assert!(error.contains("write `direction` too"), "{error}");
    }

    #[test]
    fn another_refit_is_refused_with_the_accepted_form() {
        for (value, reason) in [
            (json!({"top_k": 0}), "`refit.top_k` is a positive number"),
            (json!({"top_k": 1.5}), "`refit.top_k` is a positive number"),
            (json!({"top_k": true}), "`refit.top_k` is a positive number"),
            (json!({"ranking": "best"}), "`refit.ranking` is `rmsecv`"),
            (json!({"metric": 1}), "the name of a metric"),
            (json!({"top": 1}), "it accepts `top_k`"),
            (json!([]), "a list of such criteria"),
            (json!([true]), "a list of such criteria"),
            (
                json!({"refit_mode": "refit_ensemble"}),
                "does not read `refit_mode`",
            ),
            (json!("best"), "a list of such criteria"),
        ] {
            let error = serde_json::from_value::<DslRefit>(value.clone()).unwrap_err();
            assert!(error.to_string().contains(reason), "{value}: {error}");
        }
    }
}
