//! The task of a recipe when nobody declared the one of the data: the models decide.
//!
//! Whole numbers with few values can be classes or measurements. A regressor learns the
//! measured values and a classifier learns the classes, so the data alone does not say it.

use super::training_finals::keep_models;
use super::training_request::{for_each_operator, refuse, TrainingTask};
use super::training_stack::StackLowering;
use super::*;
use crate::controller::ControllerManifest;
use crate::metrics::RegressionMetricKind;
use crate::observability::collect_compat_dsl_warnings;

/// What the values of the target look like. Their owner reads them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetReading {
    pub task: TrainingTask,
    /// One target, with two classes.
    pub two_classes: bool,
}

/// The task that the models give to a recipe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecipeTask {
    pub task: TrainingTask,
    /// The recipe compares regressors with classifiers of two classes: a regressor learns
    /// the numbers 0 and 1 of the classes and predicts the class of the nearest number.
    pub nearest_class: bool,
}

impl DslTrainingRecipe {
    /// The task of the models of this recipe. `task_of` gives the one of an operator, and
    /// nothing for an operator that has both or that nobody knows: it follows the others,
    /// then the metric that the recipe names, and `reading` when nothing says it.
    pub fn task(
        &self,
        manifests: &[ControllerManifest],
        task_of: &dyn Fn(&str) -> Option<TrainingTask>,
        reading: TargetReading,
    ) -> Result<RecipeTask> {
        let models = self.model_references(manifests)?;
        let with = |task| {
            let mut models = models.iter();
            models.find(|model| task_of(model) == Some(task))
        };
        let regressor = with(TrainingTask::Regression);
        let classifier = with(TrainingTask::Classification);
        let (task, nearest_class) = match (regressor, classifier) {
            (Some(_), None) => (TrainingTask::Regression, false),
            (None, Some(_)) => (TrainingTask::Classification, false),
            (None, None) => (self.metric_task().unwrap_or(reading.task), false),
            (Some(_), Some(_)) if reading.two_classes => (TrainingTask::Classification, true),
            (Some(regressor), Some(classifier)) => {
                let detail = format!(
                    "one recipe cannot mix classification and regression: `{regressor}` learns \
                     numbers and `{classifier}` learns classes. Write one recipe for each task. \
                     With three classes or more, a regressor would learn the numbers of the \
                     classes as quantities; for PLS-DA use a classifier, as PLSDA of n4m.roles"
                );
                return Err(refuse("dsl", "model", detail));
            }
        };
        Ok(RecipeTask {
            task,
            nearest_class,
        })
    }

    /// This recipe without the steps that change the unit of the target, when it has some:
    /// classes have no unit. A step that makes classes stays, and the compiler says what to write
    /// for it.
    pub fn without_target_units(&self) -> Result<Option<Self>> {
        let mut dsl = serde_json::to_value(&self.dsl)?;
        if !take_units(&mut dsl) {
            return Ok(None);
        }
        let dsl = serde_json::from_value(dsl)?;
        Ok(Some(Self {
            dsl,
            ..self.clone()
        }))
    }

    /// The task of the metric that ranks the models, when the recipe names one.
    fn metric_task(&self) -> Option<TrainingTask> {
        let selection = self.selection.as_ref().map(|selection| &selection.metric);
        let tuning = self
            .tuning
            .as_ref()
            .and_then(|tuning| tuning.metric.as_ref());
        let metric = crate::metrics::describe_score_metric(selection.or(tuning)?.name())?;
        let metric = metric.native_selection?;
        Some(match metric.is_regression() {
            true => TrainingTask::Regression,
            false => TrainingTask::Classification,
        })
    }

    /// The operators of the models that each pipeline of the expansion trains.
    pub fn model_references(&self, manifests: &[ControllerManifest]) -> Result<BTreeSet<String>> {
        let mut registry = ControllerRegistry::new();
        for manifest in manifests {
            registry.register(manifest.clone())?;
        }
        let recipe = &self.clone().with_searched_steps()?;
        // A stack reads some models only, whatever the task is.
        let data = TrainingDataFacts::without_rows(&[], TrainingTask::Classification);
        let mut found = BTreeSet::new();
        for variant in training_request::expand(recipe)?.variants {
            let bytes = serde_json::to_vec(&variant.value)?;
            let (spec, _) =
                collect_compat_dsl_warnings(|| parse_pipeline_dsl_json_in_written_order(&bytes));
            let mut spec = resolve_pipeline_dsl_minimal_aliases(&spec?, &registry)?;
            let mut lowered = spec.steps.clone();
            let mut stack = StackLowering::new(&data, Some(RegressionMetricKind::Rmse), false);
            // What it refuses, the compiler refuses with the facts of the data.
            let read = stack.lower(&mut lowered, "dsl", false);
            let trained = read.ok().and_then(|()| stack.finals());
            if let Some((trained, _)) = trained {
                let trained = trained.into_keys().collect();
                keep_models(&mut spec.steps, &trained, false, "dsl", &mut Vec::new());
            }
            for_each_operator(&mut spec.steps, "dsl", &mut |_, kind, step| {
                let class = step.operator.get("class").unwrap_or(step.operator);
                if let (NodeKind::Model, Some(name)) = (kind, class.as_str()) {
                    found.insert(name.to_string());
                }
                Ok(())
            })?;
        }
        Ok(found)
    }
}

/// What the user reads when [`without_target_units`](DslTrainingRecipe::without_target_units)
/// leaves a step out.
pub const TARGET_UNITS_LEFT_OUT: &str = "`y_processing` changes the unit of a target, and the classes of this target have none: the run leaves the step out";

fn take_units(dsl: &mut serde_json::Value) -> bool {
    match dsl {
        serde_json::Value::Array(steps) => steps
            .iter_mut()
            .fold(false, |any, step| take_units(step) | any),
        serde_json::Value::Object(step) => match step.get("y_processing") {
            Some(operator) if operator.to_string().contains("discretizer") => false,
            Some(_) => {
                *dsl = serde_json::Value::Null;
                true
            }
            None => step
                .values_mut()
                .fold(false, |any, inner| take_units(inner) | any),
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use TrainingTask::{Classification, Regression};

    #[test]
    fn a_recipe_for_classes_keeps_only_the_target_steps_that_make_classes() {
        let recipe = |steps: serde_json::Value| {
            let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": {"pipeline": steps}});
            DslTrainingRecipe::from_json(&recipe.to_string()).unwrap()
        };
        let scaled =
            recipe(json!([{"y_processing": "lib.Scaler"}, {"model": "lib.LogisticRegression"}]));
        let left = scaled.without_target_units().unwrap().unwrap();
        let left = serde_json::to_string(&left.dsl).unwrap();
        assert!(
            left.contains("Logistic") && !left.contains("Scaler"),
            "{left}"
        );
        let cut = json!([{"y_processing": "n4m:preprocessing.resampling.range_discretizer"}, {"model": "lib.LogisticRegression"}]);
        assert_eq!(recipe(cut).without_target_units().unwrap(), None);
    }

    fn task(steps: serde_json::Value, reading: TrainingTask, two: bool) -> Result<RecipeTask> {
        let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": {"pipeline": steps}});
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
        let task_of = |name: &str| match name {
            "lib.Ridge" | "lib.PLSRegression" => Some(Regression),
            "lib.LogisticRegression" => Some(Classification),
            _ => None,
        };
        let reading = TargetReading {
            task: reading,
            two_classes: two,
        };
        recipe.task(&[], &task_of, reading)
    }

    fn gives(task: TrainingTask, nearest_class: bool) -> RecipeTask {
        RecipeTask {
            task,
            nearest_class,
        }
    }

    #[test]
    fn the_models_decide_and_the_values_only_without_them() {
        let ridge = json!([{"preprocessing": "lib.Scaler"}, {"model": {"class": "lib.Ridge"}}]);
        let logistic = json!([{"model": "lib.LogisticRegression"}]);
        let network = json!([{"model": "lib.Network"}]);
        for reading in [Regression, Classification] {
            for (steps, expected) in [
                (&ridge, Regression),
                (&logistic, Classification),
                (&network, reading),
            ] {
                let found = task(steps.clone(), reading, true).unwrap();
                assert_eq!(found, gives(expected, false), "{steps}");
            }
        }
        let stack = json!([
            {"branch": [[{"model": "lib.Ridge"}], [{"model": "lib.PLSRegression"}]]},
            {"merge": "predictions"}, {"model": "lib.Network"}
        ]);
        let found = task(stack, Classification, true).unwrap();
        assert_eq!(found, gives(Regression, false));
    }

    /// A model that no merge reads trains nothing, so it says nothing of the task.
    #[test]
    fn the_task_is_the_one_of_the_models_that_are_trained() {
        let named = |name: &str, model: &str| json!({"name": name, "model": model});
        let steps = |read: serde_json::Value| {
            json!([named("good", "lib.Ridge"), named("junk", "lib.LogisticRegression"),
                {"merge": {"predictions": [{"select": read}]}}, {"model": "lib.Network"}])
        };
        let found = task(steps(json!(["good"])), Classification, false).unwrap();
        assert_eq!(found, gives(Regression, false));
        let found = task(steps(json!(["junk"])), Regression, false).unwrap();
        assert_eq!(found, gives(Classification, false));
        assert!(task(steps(json!("all")), Regression, false).is_err());
    }

    #[test]
    fn a_choice_of_single_steps_in_a_branch_has_the_task_of_its_model() {
        let choices = json!([{"class": "lib.Scaler", "params": {"with_std": false}}, "lib.PCA"]);
        let steps = json!([{"branch": {"_or_": choices}}, {"model": "lib.Ridge"}]);
        let found = task(steps, Classification, false).unwrap();
        assert_eq!(found, gives(Regression, false));
    }

    #[test]
    fn the_metric_decides_when_no_model_does() {
        for (metric, expected) in [("rmse", Regression), ("accuracy", Classification)] {
            for reading in [Regression, Classification] {
                let tuning =
                    json!({"space": {"alpha": [1, 2]}, "sampler": "grid", "metric": metric});
                let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "tuning": tuning,
                    "dsl": {"pipeline": [{"model": "lib.Network"}]}});
                let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
                let reading = TargetReading {
                    task: reading,
                    two_classes: true,
                };
                let found = recipe.task(&[], &|_| None, reading).unwrap();
                assert_eq!(found.task, expected, "{metric}");
            }
        }
    }

    #[test]
    fn a_choice_of_both_tasks_needs_two_classes() {
        let steps = json!([{"model": {"_or_": ["lib.PLSRegression", "lib.LogisticRegression"]}}]);
        let found = task(steps.clone(), Classification, true).unwrap();
        assert_eq!(found, gives(Classification, true));
        let refused = task(steps, Classification, false).unwrap_err().to_string();
        assert!(refused.contains("cannot mix classification and regression"));
        assert!(refused.contains("`lib.PLSRegression` learns numbers"));
    }
}
