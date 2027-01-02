//! The metric that a recipe names: one of this crate, or one of the host with what computes it.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{DslRankedRefit, DslRefit, DslTrainingRecipe};
use crate::error::{DagMlError, Result};
use crate::selection::MetricObjective;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DslMetric {
    Name(String),
    Host(DslHostMetric),
}

/// A metric of the host. The recipe writes its direction beside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslHostMetric {
    /// What computes it, in the words of the host.
    pub class: String,
    /// Its name in the results. Absent: the last word of `class`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub params: Map<String, Value>,
}

impl DslHostMetric {
    pub fn name(&self) -> &str {
        let last = || self.class.rsplit(['.', ':', '#', '/']).next();
        self.name.as_deref().or_else(last).unwrap_or_default()
    }
}

impl DslMetric {
    pub fn name(&self) -> &str {
        match self {
            Self::Name(name) => name,
            Self::Host(metric) => metric.name(),
        }
    }
}

impl From<String> for DslMetric {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

impl DslTrainingRecipe {
    /// The metrics of the host that rank something in this recipe, each one with its direction.
    /// Register them before the run:
    /// [`RuntimeControllerRegistry::register_metric`](crate::RuntimeControllerRegistry::register_metric).
    pub fn host_metrics(&self) -> Result<Vec<(DslHostMetric, MetricObjective)>> {
        let mut found = Vec::new();
        if let Some(selection) = &self.selection {
            keep(&mut found, Some(&selection.metric), selection.objective)?;
        }
        if let Some(tuning) = &self.tuning {
            keep(&mut found, tuning.metric.as_ref(), tuning.direction)?;
        }
        let refits: &[DslRankedRefit] = match &self.refit {
            DslRefit::Best(_) => &[],
            DslRefit::Ranked(one) => std::slice::from_ref(one),
            DslRefit::Several(all) => all,
        };
        for refit in refits {
            keep(&mut found, refit.metric.as_ref(), refit.direction)?;
        }
        of_searches(&serde_json::to_value(&self.dsl)?, &mut found)?;
        Ok(found)
    }
}

/// The metrics of the searches of the steps.
fn of_searches(step: &Value, found: &mut Vec<(DslHostMetric, MetricObjective)>) -> Result<()> {
    if let Some(search) = step
        .get("finetune_params")
        .filter(|one| one["metric"].is_object())
    {
        let metric = DslMetric::deserialize(&search["metric"])?;
        let direction = search.get("direction").map(MetricObjective::deserialize);
        keep(found, Some(&metric), direction.transpose()?)?;
    }
    match step {
        Value::Array(steps) => steps.iter().try_for_each(|step| of_searches(step, found)),
        Value::Object(fields) => fields
            .values()
            .try_for_each(|step| of_searches(step, found)),
        _ => Ok(()),
    }
}

fn keep(
    found: &mut Vec<(DslHostMetric, MetricObjective)>,
    metric: Option<&DslMetric>,
    direction: Option<MetricObjective>,
) -> Result<()> {
    let Some(DslMetric::Host(metric)) = metric else {
        return Ok(());
    };
    let name = metric.name();
    let refused = |detail: &str| {
        Err(DagMlError::RuntimeValidation(format!(
            "the metric `{name}` {detail}"
        )))
    };
    let Some(direction) = direction else {
        return refused("needs `direction`: `minimize` or `maximize`");
    };
    match found.iter().find(|(one, _)| one.name() == name) {
        None => found.push((metric.clone(), direction)),
        Some((one, known)) if (one, *known) == (metric, direction) => {}
        Some(_) => return refused("is written in two ways: give each one its `name`"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn recipe(more: Value) -> Result<DslTrainingRecipe> {
        let mut recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"class": "n4m:models.pls"}}]});
        recipe
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        Ok(DslTrainingRecipe::deserialize(recipe)?)
    }

    #[test]
    fn a_recipe_lists_the_metrics_of_the_host_wherever_one_ranks() {
        let own = json!({"class": "python:lab.metrics.worst_error"});
        let written = recipe(json!({
            "selection": {"metric": own, "direction": "minimize"},
            "refit": [{"top_k": 1}, {"top_k": 2, "metric": {"class": "python:lab.Cost", "name": "cost", "params": {"over": 2}}, "direction": "maximize"}],
            "dsl": [{"branch": [[{"model": {"class": "n4m:models.pls"},
                "finetune_params": {"n_components": [1, 2], "metric": own, "direction": "minimize"}}]]}],
        }));
        let written = written.unwrap();
        let found = written.host_metrics().unwrap();
        let found = found
            .iter()
            .map(|(metric, direction)| (metric.name(), *direction));
        assert_eq!(
            found.collect::<Vec<_>>(),
            [
                ("worst_error", MetricObjective::Minimize),
                ("cost", MetricObjective::Maximize)
            ]
        );
        // The recipe keeps what computes its metric, for another training.
        let kept = serde_json::to_value(&written).unwrap();
        assert_eq!(kept["selection"]["metric"], own);
        assert_eq!(
            written.refit.criteria().unwrap()[1]
                .metric
                .as_ref()
                .unwrap()
                .name,
            "cost"
        );
    }

    #[test]
    fn a_search_of_a_step_compiles_with_a_metric_of_the_host() {
        let own = json!({"class": "python:lab.metrics.worst_error"});
        let recipe = json!({"pipeline": [{"model": {"class": "n4m:models.pls"},
            "finetune_params": {"model_params": {"n_components": [1, 2]}, "metric": own}}]});
        let text = recipe.to_string();
        let spec = crate::dsl::parse_pipeline_dsl_json(text.as_bytes()).unwrap();
        let written = serde_json::to_string(&spec).unwrap();
        assert!(written.contains(&own.to_string()), "{written}");
    }

    #[test]
    fn a_metric_of_the_host_needs_a_direction_and_a_name_of_its_own() {
        let own = json!({"class": "python:lab.worst_error"});
        let refusal = |more: Value| {
            recipe(more)
                .unwrap()
                .host_metrics()
                .unwrap_err()
                .to_string()
        };
        assert!(refusal(json!({"selection": {"metric": own}})).contains("needs `direction`"));
        let two = json!({
            "selection": {"metric": own, "direction": "minimize"},
            "refit": {"metric": {"class": "python:other.worst_error"}, "direction": "minimize"},
        });
        assert!(refusal(two).contains("give each one its `name`"));
        let named = recipe(json!({"selection": {"metric": "rmse"}})).unwrap();
        assert!(named.host_metrics().unwrap().is_empty());
    }
}
