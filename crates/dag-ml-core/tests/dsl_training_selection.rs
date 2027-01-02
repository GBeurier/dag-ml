//! The metric that ranks the candidates of a DSL recipe.

use dag_ml_core::*;
use serde_json::{json, Value};

fn fixture(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/fixtures/training/{name}")).unwrap()
}

/// `classes` holds the class labels, separated by spaces.
fn compile(task: TrainingTask, classes: &str, selection: Value) -> Result<TrainingRequest> {
    compile_targets(task, classes, selection, 1)
}

fn compile_targets(
    task: TrainingTask,
    classes: &str,
    selection: Value,
    targets: usize,
) -> Result<TrainingRequest> {
    let manifests: Vec<ControllerManifest> =
        serde_json::from_str(&fixture("dsl_training_controllers.v1.json")).unwrap();
    let mut facts = TrainingDataFacts::from_json(&fixture("dsl_training_data.v1.json")).unwrap();
    facts.task = task;
    facts.targets[0].class_labels = classes.split_whitespace().map(str::to_string).collect();
    for index in 1..targets {
        let mut target = facts.targets[0].clone();
        target.name = format!("{} {index}", target.name);
        facts.targets.push(target);
    }
    let mut recipe = json!({
        "schema": "dag-ml.pipeline-dsl.v1",
        "dsl": [{"model": "toy:ridge"}]
    });
    if !selection.is_null() {
        recipe["selection"] = selection;
    }
    compile_training_request(
        &DslTrainingRecipe::from_json(&recipe.to_string())?,
        &manifests,
        &facts,
    )
}

#[test]
fn each_task_has_its_default_metric() {
    use TrainingTask::{Classification, Regression};
    for (task, classes, metric, objective, kind) in [
        (
            Regression,
            "",
            "rmse",
            MetricObjective::Minimize,
            PredictionKind::RegressionPoint,
        ),
        (
            Classification,
            "a b",
            "balanced_accuracy",
            MetricObjective::Maximize,
            PredictionKind::ClassLabel,
        ),
        (
            Classification,
            "a b c",
            "balanced_accuracy",
            MetricObjective::Maximize,
            PredictionKind::ClassLabel,
        ),
    ] {
        let options = compile(task, classes, Value::Null).unwrap().options;
        assert_eq!(options.selection.metric.name, metric);
        assert_eq!(options.selection.metric.objective, objective);
        assert_eq!(options.outputs[0].prediction_kind, kind);
        assert_eq!(
            options.selection.evaluation_scope,
            Some(EvaluationScope::Oof)
        );
    }
}

#[test]
fn several_targets_are_ranked_by_the_scaled_error_unless_the_recipe_names_a_metric() {
    for (selection, metric) in [
        (Value::Null, "rmse_scaled"),
        (json!({"metric": "rmse"}), "rmse"),
    ] {
        let request = compile_targets(TrainingTask::Regression, "", selection, 2).unwrap();
        let chosen = &request.options.selection.metric;
        assert_eq!(chosen.name, metric);
        assert_eq!(chosen.objective, MetricObjective::Minimize);
    }
}

#[test]
fn a_metric_of_the_host_keeps_its_name_and_its_direction() {
    for objective in [MetricObjective::Maximize, MetricObjective::Minimize] {
        let selection = json!({"metric": "protein yield", "direction": objective});
        let options = compile(TrainingTask::Regression, "", selection).unwrap();
        let chosen = options.options.selection.metric;
        assert_eq!(
            (chosen.name.as_str(), chosen.objective),
            ("protein yield", objective)
        );
    }
}

#[test]
fn a_named_metric_replaces_the_default_with_its_own_direction() {
    use MetricObjective::{Maximize, Minimize};
    for (task, classes, metric, objective) in [
        (TrainingTask::Regression, "", "mse", Minimize),
        (TrainingTask::Regression, "", "mae", Minimize),
        (TrainingTask::Regression, "", "r2", Maximize),
        (TrainingTask::Classification, "a b", "accuracy", Maximize),
        (TrainingTask::Classification, "a b", "f1", Maximize),
    ] {
        for selection in [
            json!({"metric": metric}),
            json!({"metric": metric, "objective": objective}),
        ] {
            let options = compile(task, classes, selection).unwrap().options;
            assert_eq!(options.selection.metric.name, metric);
            assert_eq!(options.selection.metric.objective, objective);
        }
    }
}

#[test]
fn an_opposite_direction_or_an_unknown_metric_is_refused() {
    let regression = |selection| compile(TrainingTask::Regression, "", selection);
    for (selection, key) in [
        (
            json!({"metric": "rmse", "objective": "maximize"}),
            "objective",
        ),
        (
            json!({"metric": "r2", "objective": "minimize"}),
            "objective",
        ),
        (json!({"metric": "unknown_metric"}), "metric"),
        // A mean error has no best direction.
        (json!({"metric": "bias"}), "metric"),
    ] {
        match regression(selection.clone()) {
            Err(DagMlError::TrainingRecipeRefused(refusal)) => assert_eq!(
                (refusal.path.as_str(), refusal.key.as_str()),
                ("selection", key),
                "{selection}"
            ),
            other => panic!(
                "{selection} gave {:?}",
                other.map(|request| request.request_id)
            ),
        }
    }
}

#[test]
fn a_metric_of_the_other_task_is_refused() {
    let label_metric = compile(
        TrainingTask::Regression,
        "",
        json!({"metric": "balanced_accuracy"}),
    );
    let value_metric = compile(
        TrainingTask::Classification,
        "a b",
        json!({"metric": "rmse"}),
    );
    for (metric, refused) in [("balanced_accuracy", label_metric), ("rmse", value_metric)] {
        let error = refused.err().unwrap().to_string();
        assert!(
            error.contains(&format!("selection metric `{metric}`"))
                && error.contains("is not supported"),
            "{error}"
        );
    }
}
