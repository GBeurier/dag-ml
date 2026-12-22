//! Strict nirs4all-compat lowering: every key is either read or refused, and the
//! generator semantics owned by the ordered template never become a grid.

use super::*;
use crate::generation::template::{OrderedTemplate, TemplateSpec, ORDERED_PYTHON_V1};
use serde_json::json;

fn parse(value: serde_json::Value) -> Result<PipelineDslSpec> {
    parse_pipeline_dsl_json(&serde_json::to_vec(&value).unwrap())
}

fn refusal(value: serde_json::Value) -> CompatDslRefusal {
    match parse(value.clone()) {
        Err(DagMlError::CompatDslRefused(refusal)) => *refusal,
        other => panic!("{value}: expected a compat refusal, got {other:?}"),
    }
}

fn assert_refused(value: serde_json::Value, path: &str, key: &str, reason: CompatDslRefusalReason) {
    let refusal = refusal(value.clone());
    assert_eq!(
        (refusal.path.as_str(), refusal.key.as_str(), refusal.reason),
        (path, key, reason),
        "{value}: {}",
        refusal.detail
    );
}

#[test]
fn refuses_sibling_generator_beside_operator_keyword() {
    // Probe p1: this used to compile to one Ridge without the alpha sweep.
    let recipe = json!([
        {"model": "n4m:models.regularized.ridge", "_or_": [0.25, 4.0], "param": "alpha"}
    ]);
    let refusal = refusal(recipe);
    assert_eq!(refusal.path, "pipeline[0]");
    assert_eq!(refusal.key, "_or_");
    assert_eq!(refusal.reason, CompatDslRefusalReason::UnconsumedKey);
    assert!(refusal.detail.contains("ordered-python-v1"));

    assert_refused(
        json!([{"_or_": ["SNV", "MSC"], "param": "kind"}, {"model": "Ridge"}]),
        "pipeline[0]",
        "param",
        CompatDslRefusalReason::UnconsumedKey,
    );
    // Two operator keywords: the second one used to be dropped.
    assert_refused(
        json!([{"preprocessing": "SNV", "model": "Ridge"}]),
        "pipeline[0]",
        "model",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"preprocessing": "SNV", "transform": "MSC"}, {"model": "Ridge"}]),
        "pipeline[0]",
        "transform",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"model": "Ridge", "params": [1, 2]}]),
        "pipeline[0]",
        "params",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn refuses_seeded_and_capped_generators() {
    let model = json!({"model": "Ridge"});
    for (recipe, path, key) in [
        (
            json!([{"_or_": ["SNV", "MSC"], "_weights_": [1, 2]}, model]),
            "pipeline[0]",
            "_weights_",
        ),
        (
            json!([{"_or_": ["SNV", "MSC"], "_seed_": 3}, model]),
            "pipeline[0]",
            "_seed_",
        ),
        (
            json!([{"_or_": ["SNV", "MSC", "Detrend"], "count": 2}, model]),
            "pipeline[0]",
            "count",
        ),
        (
            json!([{"_chain_": ["SNV", "MSC"], "count": 1, "_seed_": 0}, model]),
            "pipeline[0]",
            "_seed_",
        ),
        (
            json!([{"_cartesian_": [{"_or_": ["SNV", "MSC"]}], "count": 1}, model]),
            "pipeline[0]",
            "count",
        ),
        (
            json!([{"_range_": [1, 10, 1], "param": "n_components", "count": 3}, {"model": "PLSRegression"}]),
            "pipeline[0]",
            "count",
        ),
        (
            json!([{"model": "Ridge", "_grid_": {"alpha": [0.1, 1.0, 10.0]}, "count": 2}]),
            "pipeline[0]",
            "count",
        ),
        (
            json!([{"_grid_": {"model": ["Ridge"], "alpha": [0.1, 1.0]}, "count": 1}]),
            "pipeline[0]",
            "count",
        ),
        // `_sample_` in every structural position: step, attachment and cartesian stage.
        (
            json!([{"_sample_": {"model": "SVR", "from": 0.001, "to": 1.0, "num": 2, "param": "C"}}]),
            "pipeline[0]",
            "_sample_",
        ),
        (
            json!([{"_sample_": {"from": 0.0, "to": 1.0, "num": 4}, "param": "alpha"}, model]),
            "pipeline[0]",
            "_sample_",
        ),
        (
            json!([{"_chain_": [{"_sample_": {"model": "SVR", "from": 0.1, "to": 1.0, "num": 2, "param": "C"}}]}]),
            "pipeline[0]._chain_[0]",
            "_sample_",
        ),
        (
            json!([{"_cartesian_": [{"_sample_": {"from": 0.0, "to": 1.0, "num": 2}}]}, model]),
            "pipeline[0]._cartesian_[0]",
            "_sample_",
        ),
    ] {
        assert_refused(
            recipe,
            path,
            key,
            CompatDslRefusalReason::StochasticGenerator,
        );
    }
}

#[test]
fn refuses_generator_modifiers_the_structural_lowering_drops() {
    let model = json!({"model": "Ridge"});
    // A cartesian or stage selector used to be dropped, enumerating every combination.
    assert_refused(
        json!([{"_cartesian_": [{"_or_": ["SNV", "MSC"]}, {"_or_": ["SG", "D1"]}], "pick": 1}, model]),
        "pipeline[0]",
        "pick",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"_cartesian_": [{"_or_": ["SNV", "MSC", "D1"], "pick": 2}]}, model]),
        "pipeline[0]._cartesian_[0]",
        "pick",
        CompatDslRefusalReason::UnconsumedKey,
    );
    // `_chain_` has no selection modifiers in the ordered template.
    assert_refused(
        json!([{"_chain_": ["SNV", "MSC"], "pick": 1}, model]),
        "pipeline[0]",
        "pick",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"_or_": ["SNV", "MSC"], "_tags_": ["x"]}, model]),
        "pipeline[0]",
        "_tags_",
        CompatDslRefusalReason::UnconsumedKey,
    );
    // An attachment declared alone may hold only its generator keys.
    assert_refused(
        json!([{"_range_": [1, 3, 1], "param": "n_components", "kernel": "rbf"}, {"model": "PLSRegression"}]),
        "pipeline[0]",
        "kernel",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn refuses_data_generator_fusion_that_drops_selection() {
    // A data-only generator fuses with the following model into one cartesian generator,
    // which used to drop its constraints, cap and cartesian selector.
    for (generator, key) in [
        (
            json!({"_or_": ["SNV", "MSC", "Detrend"], "_mutex_": [["SNV", "MSC"]]}),
            "_mutex_",
        ),
        (
            json!({"_chain_": ["SNV", "MSC", "Detrend"], "count": 2}),
            "count",
        ),
        (
            json!({"_cartesian_": [{"_or_": ["SNV", "MSC"]}, {"_or_": ["SG", "D1"]}], "_exclude_": [["SNV", "SG"]]}),
            "_exclude_",
        ),
    ] {
        assert_refused(
            json!([generator, {"model": "Ridge"}]),
            "pipeline[0]",
            key,
            CompatDslRefusalReason::UnconsumedKey,
        );
    }
    let canonical = json!([
        {"kind": "generator", "id": "generator:cart", "mode": "cartesian", "pick": 1, "stages": [
            {"id": "s0", "branches": [
                {"id": "a", "steps": [{"kind": "transform", "id": "transform:a", "operator": "SNV"}]},
                {"id": "b", "steps": [{"kind": "transform", "id": "transform:b", "operator": "MSC"}]}
            ]}
        ]},
        {"model": "Ridge"}
    ]);
    assert_refused(
        canonical,
        "pipeline[0]",
        "pick",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn refuses_generators_inside_opaque_values() {
    assert_refused(
        json!([{"model": "Ridge", "params": {"alpha": {"_or_": [1, 2]}}}]),
        "pipeline[0].params.alpha",
        "_or_",
        CompatDslRefusalReason::NestedGenerator,
    );
    assert_refused(
        json!([{"model": "Ridge", "model_params": {"alpha": {"_range_": [1, 4, 1]}}}]),
        "pipeline[0].params.alpha",
        "_range_",
        CompatDslRefusalReason::NestedGenerator,
    );
    assert_refused(
        json!([{"model": {"class": "Ridge", "params": {"alpha": {"_log_range_": [0.1, 10, 3]}}}}]),
        "pipeline[0].params.alpha",
        "_log_range_",
        CompatDslRefusalReason::NestedGenerator,
    );
    assert_refused(
        json!([{"feature_augmentation": {"_or_": ["SNV", "MSC"], "pick": 1}}, {"model": "Ridge"}]),
        "pipeline[0]",
        "_or_",
        CompatDslRefusalReason::NestedGenerator,
    );
    assert_refused(
        json!([{"model": "Ridge", "train_params": {"epochs": {"_or_": [1, 2]}}}]),
        "pipeline[0].train_params.epochs",
        "_or_",
        CompatDslRefusalReason::NestedGenerator,
    );
    assert_refused(
        json!([{"_grid_": {"model": ["Ridge"], "alpha": [{"_or_": [1, 2]}]}}]),
        "pipeline[0].params.alpha",
        "_or_",
        CompatDslRefusalReason::NestedGenerator,
    );
    // A splitter cannot be generated.
    assert_refused(
        json!([{"split": "KFold", "n_splits": {"_or_": [3, 5]}}, {"model": "Ridge"}]),
        "pipeline[0].n_splits",
        "_or_",
        CompatDslRefusalReason::NestedGenerator,
    );
}

#[test]
fn keeps_the_transfer_search_deferred() {
    let config = json!({"preprocessing_spec": {"_or_": ["SNV", "MSC"]}, "top_k": 2});
    let spec = parse(json!([
        {"preprocessing": "AutoTransfer", "params": {"config": config}},
        {"model": "Ridge"}
    ]))
    .unwrap();
    let encoded = serde_json::to_value(&spec).unwrap().to_string();
    assert!(encoded.contains(&config.to_string()), "{encoded}");
}

#[test]
fn refuses_generators_at_any_depth_of_an_operator() {
    let sweep = json!({"_or_": [1, 2]});
    for (steps, path) in [
        (
            json!([{"model": {"class": "Bagging", "params": {"estimator": {"class": "Ridge", "params": {"alpha": sweep}}}}}]),
            "pipeline[0].params.estimator.params.alpha",
        ),
        (
            json!([{"y_processing": {"class": "Scaler", "params": {"q": sweep}}}, {"model": "Ridge"}]),
            "pipeline[0].params.q",
        ),
        (
            json!([{"model": "Ridge", "params": {"config": {"other": sweep}}}]),
            "pipeline[0].params.config.other",
        ),
    ] {
        assert_refused(steps, path, "_or_", CompatDslRefusalReason::NestedGenerator);
    }
}

#[test]
fn refuses_unread_root_and_structure_keys() {
    assert_refused(
        json!({"pipeline": [{"model": "Ridge"}], "seed": 42}),
        "$",
        "seed",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!({"pipeline": [{"model": "Ridge"}], "steps": [{"model": "PLSRegression"}]}),
        "$",
        "steps",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"branch": [["SNV"], ["MSC"]], "count": 1}, {"merge": "features"}, {"model": "Ridge"}]),
        "pipeline[0]",
        "count",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"branch": [["SNV"], ["MSC"]]}, {"merge": "features", "pick": 1}, {"model": "Ridge"}]),
        "pipeline[1]",
        "pick",
        CompatDslRefusalReason::UnconsumedKey,
    );
    // The fused prediction merge reads only its mode.
    assert_refused(
        json!([
            {"branch": [[{"model": "PLSRegression"}], [{"model": "Ridge"}]]},
            {"merge": "predictions", "id": "merge:dropped"},
            {"model": "Ridge"}
        ]),
        "pipeline[1]",
        "id",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn compat_refusal_is_a_typed_validation_error() {
    let error = parse(json!([
        {"model": "Ridge", "_or_": [0.25, 4.0], "param": "alpha"}
    ]))
    .unwrap_err();
    assert_eq!(error.category(), "validation");
    assert_eq!(error.code(), "compat_dsl_refused");
    assert_eq!(error.error_code(), 7);
    let descriptor = error.descriptor();
    assert_eq!(descriptor.context["path"], json!("pipeline[0]"));
    assert_eq!(descriptor.context["key"], json!("_or_"));
    assert_eq!(descriptor.context["reason"], json!("unconsumed_key"));
    assert!(descriptor.remediation_hint.contains("ordered-python-v1"));
}

#[test]
fn keeps_fully_consumed_compat_inputs() {
    // Same-object and following-step attachments, both fully read.
    let spec = parse(json!([
        {"model": "Ridge", "id": "model:ridge", "_range_": [1, 4, 1], "param": "alpha", "_comment": "kept"}
    ]))
    .unwrap();
    let compiled = compile_pipeline_dsl_with_generation(&spec).unwrap();
    assert_eq!(compiled.generation.dimensions.len(), 1);
    assert_eq!(compiled.generation.dimensions[0].choices.len(), 4);

    let spec = parse(json!([
        {"_grid_": {"alpha": [0.1, 1.0]}, "name": "alpha_grid"},
        {"model": "Ridge", "id": "model:ridge"}
    ]))
    .unwrap();
    let compiled = compile_pipeline_dsl_with_generation(&spec).unwrap();
    assert_eq!(compiled.generation.dimensions[0].choices.len(), 2);

    // An unseeded `_chain_` count takes the first choices, as the ordered template does.
    let spec = parse(json!([
        {"_chain_": [{"model": "Ridge"}, {"model": "PLSRegression"}, {"model": "SVR"}], "count": 2}
    ]))
    .unwrap();
    let PipelineDslStep::Generator(generator) = &spec.steps[0] else {
        panic!("expected a generator step");
    };
    assert_eq!(generator.count, Some(2));

    // Deterministic selection with constraints over models, and the SDK's canonical
    // `generators` attachment.
    parse(json!([
        {"_or_": [{"model": "Ridge"}, {"model": "PLSRegression"}, {"model": "SVR"}],
         "pick": 2, "_exclude_": [["Ridge", "SVR"]]}
    ]))
    .unwrap();
    parse(json!([
        "SNV",
        {"model": "Ridge", "params": {"fit_intercept": true},
         "generators": [{"kind": "range", "param": "alpha", "start": 1.0, "stop": 3.0, "step": 1.0}]}
    ]))
    .unwrap();
    parse(json!([
        {"split": "KFold", "n_splits": 3},
        {"branch": [["SNV"], ["MSC"]], "mode": "duplication"},
        {"merge": "features", "id": "merge:features"},
        {"step": {"model": "Ridge"}, "name": "ridge"}
    ]))
    .unwrap();
}

#[test]
fn ordered_template_survivors_lower_strictly() {
    // The same probe expands through the ordered template into concrete pipelines that the
    // strict lowering accepts, with the sweep placed in each model's parameters.
    let template = json!([
        {"_or_": ["n4m:preprocessing.scatter.snv", "n4m:preprocessing.scaling.standard"]},
        {"model": "n4m:models.regularized.ridge", "_or_": [0.25, 4.0], "param": "alpha"}
    ]);
    let spec = TemplateSpec {
        profile: ORDERED_PYTHON_V1.to_string(),
        template: serde_json::from_value(template).unwrap(),
        constraint_key: None,
        seed: Some(42),
        entropy: 0,
    };
    let expanded = OrderedTemplate::compile(spec).unwrap();
    let page = expanded.page(0, None).unwrap();
    assert_eq!(page.total_count, 4);
    let mut alphas = Vec::new();
    for variant in page.variants {
        let pipeline = serde_json::to_value(&variant.value).unwrap();
        let spec = parse(pipeline.clone()).unwrap_or_else(|error| panic!("{pipeline}: {error}"));
        let graph = compile_pipeline_dsl(&spec).unwrap();
        let model = graph
            .nodes
            .iter()
            .find(|node| node.kind == NodeKind::Model)
            .unwrap();
        let operator = model.operator.as_ref().unwrap();
        alphas.push(operator["params"]["alpha"].as_f64().unwrap());
    }
    assert_eq!(alphas, [0.25, 4.0, 0.25, 4.0]);
}

#[test]
fn a_split_step_keeps_its_parameters_object() {
    let split = |value| parse(value).map(|spec| spec.split_invocation.unwrap().params);
    let expected = split(json!([{"split": "KFold", "n_splits": 3}, {"model": "Ridge"}])).unwrap();
    assert_eq!(expected["n_splits"], json!(3));
    let nested = json!([{"split": "KFold", "params": {"n_splits": 3}}, {"model": "Ridge"}]);
    assert_eq!(split(nested).unwrap(), expected);
    for params in [json!({"n_splits": 5}), json!([3])] {
        let conflicting =
            json!([{"split": "KFold", "n_splits": 3, "params": params}, {"model": "Ridge"}]);
        assert_eq!(split(conflicting).unwrap_err().code(), "compat_dsl_refused");
    }
}

#[test]
fn a_fold_set_inside_the_split_is_kept() {
    let folds = |first: &str, second: &str| {
        json!({"id": "folds", "sample_ids": ["a", "b"], "folds": [
            {"fold_id": "f0", "train_sample_ids": [first], "validation_sample_ids": [second]},
            {"fold_id": "f1", "train_sample_ids": [second], "validation_sample_ids": [first]}
        ]})
    };
    let split = |step| {
        parse(json!([step, {"model": "Ridge"}])).map(|spec| spec.split_invocation.unwrap().fold_set)
    };
    let nested = json!({"split": {"kind": "PredefinedSplit", "fold_set": folds("a", "b")}});
    let beside = json!({"split": "PredefinedSplit", "fold_set": folds("a", "b")});
    let kept = split(nested).unwrap();
    assert!(kept.is_some());
    assert_eq!(kept, split(beside).unwrap());
    let conflicting = json!({
        "split": {"kind": "PredefinedSplit", "fold_set": folds("a", "b")},
        "fold_set": folds("b", "a")
    });
    assert_eq!(split(conflicting).unwrap_err().code(), "compat_dsl_refused");
}
