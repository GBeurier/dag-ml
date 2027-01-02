//! nirs4all-compat lowering: a key without effect is accepted, as in published releases, and a
//! search, selection or branch that would be lost is refused.

use super::*;
use crate::generation::template::{OrderedTemplate, TemplateSpec, ORDERED_PYTHON_V1};
use crate::observability::collect_compat_dsl_warnings;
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

fn canonical(value: serde_json::Value) -> serde_json::Value {
    let spec = parse(value.clone()).unwrap_or_else(|error| panic!("{value}: {error}"));
    serde_json::to_value(&spec).unwrap()
}

#[test]
fn a_residual_step_refuses_extra_keys() {
    let extra =
        refusal(json!([{"residual":{"base":"Ridge","learner":"PLSRegression"},"unexpected":1}]));
    assert_eq!(extra.key, "unexpected");
}

#[test]
fn a_key_without_effect_is_accepted() {
    let ridge = json!({"model": "Ridge"});
    let models = json!({"branch": [[{"model": "PLSRegression"}], [{"model": "Ridge"}]]});
    for (recipe, same) in [
        // A name at the root is a label.
        (
            json!({"name": "my pipeline", "pipeline": [ridge]}),
            json!({"pipeline": [ridge]}),
        ),
        (
            json!({"schema_version": "1", "cv": 3, "search": {"seed": 17}, "steps": [ridge]}),
            json!({"steps": [ridge]}),
        ),
        (
            json!({"pipeline": [ridge], "steps": [{"model": "PLSRegression"}]}),
            json!({"pipeline": [ridge]}),
        ),
        // These two options do not change a fit.
        (
            json!([{"model": "Ridge", "refit_params": {"use_all_partitions": true}}]),
            json!([ridge]),
        ),
        // nirs4all 1.10.0 ignores a key beside `class`, unlike a key beside `model`.
        (
            json!([{"class": "sklearn.linear_model.Ridge", "alpha": 7.0}]),
            json!([{"class": "sklearn.linear_model.Ridge"}]),
        ),
        (
            json!([{"model": "Ridge", "params": [1, 2]}]),
            json!([ridge]),
        ),
        (
            json!([{"_or_": ["SNV", "MSC"], "param": "kind", "_seed_": 3, "_weights_": [1, 2], "_tags_": ["x"]}, ridge]),
            json!([{"_or_": ["SNV", "MSC"]}, ridge]),
        ),
        // A following model runs with every option.
        (
            json!([{"_or_": ["SNV", "MSC", "Detrend"], "count": 2}, ridge]),
            json!([{"_or_": ["SNV", "MSC", "Detrend"]}, ridge]),
        ),
        // Each pipeline holds one option, so no pair can meet.
        (
            json!([{"_or_": ["SNV", "MSC", "D1"], "_mutex_": [["SNV", "MSC"]], "_requires_": [["SNV", "D1"]]}, ridge]),
            json!([{"_or_": ["SNV", "MSC", "D1"]}, ridge]),
        ),
        // One combination at a time is the product itself.
        (
            json!([{"_cartesian_": [{"_or_": ["SNV", "MSC"]}, {"_or_": ["SG", "D1"]}], "pick": 1}, ridge]),
            json!([{"_cartesian_": [{"_or_": ["SNV", "MSC"]}, {"_or_": ["SG", "D1"]}]}, ridge]),
        ),
        (
            json!([{"_range_": [1, 3, 1], "param": "n_components", "kernel": "rbf"}, {"model": "PLSRegression"}]),
            json!([{"_range_": [1, 3, 1], "param": "n_components"}, {"model": "PLSRegression"}]),
        ),
        (
            json!([{"branch": [["SNV"], ["MSC"]], "count": 1}, {"merge": "features", "pick": 1}, ridge]),
            json!([{"branch": [["SNV"], ["MSC"]]}, {"merge": "features"}, ridge]),
        ),
        (
            json!([models, {"merge": "predictions", "id": "merge:unused"}, ridge]),
            json!([models, {"merge": "predictions"}, ridge]),
        ),
        (
            json!([{"model": "Ridge", "tuning": {"engine": "optuna"}, "finetune_params": {"engine": "grid"}}]),
            json!([{"model": "Ridge", "tuning": {"engine": "optuna"}}]),
        ),
    ] {
        assert_eq!(canonical(recipe.clone()), canonical(same), "{recipe}");
    }
}

/// The final model learns from every training row, so an option that asks for fewer is not ignored.
#[test]
fn a_final_model_on_some_partitions_is_refused() {
    for all in [json!(false), json!(1), json!(null)] {
        let step = json!({"model": "Ridge", "refit_params": {"use_all_partitions": all}});
        let error = parse(json!([step])).unwrap_err().to_string();
        assert!(
            error.contains("`use_all_partitions` is true or absent"),
            "{error}"
        );
    }
}

/// `nirs4all.run` 1.10.0 fits `PLS(5)` for `{"model": PLS, "n_components": 5}`: test RMSE 1.354 with
/// or without the shorthand, and 2.492 for the default model.
#[test]
fn a_key_beside_a_model_is_a_parameter_of_the_model() {
    for (step, params) in [
        (
            json!({"model": "PLSRegression", "n_components": 5}),
            json!({"n_components": 5}),
        ),
        // The key beside the model wins, and a misspelled one reaches the controller.
        (
            json!({"model": "Ridge", "params": {"alpha": 2.0, "tol": 0.1}, "alpha": 7.0, "parmas": 1}),
            json!({"alpha": 7.0, "tol": 0.1, "parmas": 1}),
        ),
        (
            json!({"model": "PLSRegression", "_range_": [1, 2, 1], "param": "n_components", "scale": false}),
            json!({"scale": false}),
        ),
        (
            json!({"model": "Ridge", "name": "r", "na_policy": null, "_comment": "x"}),
            json!({}),
        ),
        (
            json!({"model": "Ridge", "force_layout": "2d"}),
            json!({"force_layout": "2d"}),
        ),
        // The host of a network reads the layout.
        (
            json!({"model": "Ridge", "force_layout": "3d_transpose"}),
            json!({"force_layout": "3d_transpose"}),
        ),
        // The number that takes the place of a missing value. It is no parameter of the model.
        (
            json!({"model": "Ridge", "na_policy": "replace", "fill_value": 7}),
            json!({"fill_missing_v1": 7.0}),
        ),
        (
            json!({"model": "Ridge", "na_policy": "replace"}),
            json!({"fill_missing_v1": 0.0}),
        ),
        (json!({"model": "Ridge", "na_policy": "ignore"}), json!({})),
        (
            json!({"model": "Ridge", "fit_inputs": {"sample_weight": "weight"}}),
            json!({"fit_inputs": {"sample_weight": "weight"}}),
        ),
    ] {
        let compiled = compile(json!([step]));
        let node = compiled
            .graph
            .nodes
            .iter()
            .find(|node| node.kind == NodeKind::Model)
            .unwrap();
        assert_eq!(
            serde_json::to_value(&node.params).unwrap(),
            params,
            "{step}"
        );
    }
    // `nirs4all.run` 1.10.0 fits alpha 7 here too, so the model must not keep 3.
    let compiled = compile(json!([
        {"model": {"class": "Ridge", "params": {"alpha": 3.0, "tol": 0.1}}, "alpha": 7.0}
    ]));
    let node = &compiled.graph.nodes[0];
    assert_eq!(
        node.operator,
        Some(json!({"class": "Ridge", "params": {"tol": 0.1}}))
    );
    assert_eq!(
        serde_json::to_value(&node.params).unwrap(),
        json!({"alpha": 7.0})
    );
}

#[test]
fn refuses_an_operator_or_a_refit_that_would_be_lost() {
    for (step, key) in [
        (json!({"class": "MinMaxScaler", "model": "Ridge"}), "class"),
        (
            json!({"y_processing": "Standard", "model": "Ridge"}),
            "model",
        ),
        (
            json!({"preprocessing": "SNV", "transform": "MSC"}),
            "transform",
        ),
        (json!({"sources": ["a", "b"], "model": "Ridge"}), "model"),
        (json!({"split": "KFold", "model": "Ridge"}), "model"),
        (
            json!({"model": "PLSRegression", "refit_params": 3}),
            "refit_params",
        ),
        (
            json!({"preprocessing": "PCA", "refit_params": {"n_components": 3}}),
            "refit_params",
        ),
        (
            json!({"preprocessing": "PCA", "force_layout": "3d"}),
            "force_layout",
        ),
        (
            json!({"preprocessing": "SNV", "na_policy": "remove_sample"}),
            "na_policy",
        ),
        (
            json!({"preprocessing": "SNV", "na_policy": "replace", "fill_value": "0"}),
            "fill_value",
        ),
        (
            json!({"tag": "YOutlierFilter", "na_policy": "ignore"}),
            "na_policy",
        ),
    ] {
        assert_refused(
            json!([step, {"model": "Lasso"}]),
            "pipeline[0]",
            key,
            CompatDslRefusalReason::UnconsumedKey,
        );
    }
}

/// `Ridge` at its default alpha is neither of the two requested models.
#[test]
fn refuses_a_search_that_would_not_run() {
    for recipe in [
        json!([{"model": "Ridge", "_or_": [0.25, 4.0], "param": "alpha"}]),
        json!([{"_or_": [{"model": "Ridge", "_or_": [0.25, 4.0], "param": "alpha"}]}]),
    ] {
        let refusal = refusal(recipe);
        assert_eq!(refusal.key, "_or_");
        assert_eq!(refusal.reason, CompatDslRefusalReason::UnconsumedKey);
        assert!(refusal.detail.contains("ordered-python-v1"));
    }
}

#[test]
fn refuses_a_selection_that_would_not_run() {
    let model = json!({"model": "Ridge"});
    for (generator, path, key) in [
        (
            json!({"_cartesian_": [{"_or_": ["SNV", "MSC"]}, {"_or_": ["SG", "D1"]}], "pick": 2}),
            "pipeline[0]",
            "pick",
        ),
        (
            json!({"_cartesian_": [{"_or_": ["SNV", "MSC", "D1"], "pick": 2}]}),
            "pipeline[0]._cartesian_[0]",
            "pick",
        ),
        (
            json!({"_grid_": {"model": ["Ridge", "Lasso"]}, "_exclude_": [["Ridge", "Lasso"]]}),
            "pipeline[0]",
            "_exclude_",
        ),
        // The generator fuses with the following model, which drops its constraints.
        (
            json!({"_cartesian_": [{"_or_": ["SNV", "MSC"]}, {"_or_": ["SG", "D1"]}], "_exclude_": [["SNV", "SG"]]}),
            "pipeline[0]",
            "_exclude_",
        ),
    ] {
        assert_refused(
            json!([generator, model]),
            path,
            key,
            CompatDslRefusalReason::UnconsumedKey,
        );
    }
}

/// Ends included, as in version 0.12.1.
#[test]
fn a_structural_sample_is_an_even_grid() {
    let models = |recipe: serde_json::Value| {
        compile(recipe)
            .graph
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::Model)
            .map(|node| node.params.clone())
            .collect::<Vec<_>>()
    };
    let svr = json!({"_sample_": {
        "model": "SVR", "distribution": "log_uniform", "from": 0.01, "to": 1.0, "num": 3,
        "tune": ["C", "gamma"], "kernel": "rbf"
    }});
    let expected = [0.01, 0.1, 1.0].map(|value| {
        BTreeMap::from([
            ("C".to_string(), json!(value)),
            ("gamma".to_string(), json!(value)),
            ("kernel".to_string(), json!("rbf")),
        ])
    });
    assert_eq!(models(json!([svr])), expected);
    assert_eq!(models(json!([{"_chain_": [svr]}])), expected);
    assert_eq!(models(json!([{"_cartesian_": [svr]}])), expected);
    // The same grid as parameter values of the next model.
    assert_eq!(
        single_sweep(
            json!([{"_sample_": {"param": "alpha", "from": 0.0, "to": 1.0, "num": 5}}, {"model": "Ridge"}]),
            "alpha"
        ),
        [0.0, 0.25, 0.5, 0.75, 1.0].map(|value| json!(value))
    );
}

#[test]
fn a_count_keeps_the_first_values() {
    assert_eq!(
        single_sweep(
            json!([{"_range_": [1, 10, 1], "param": "n_components", "count": 3}, {"model": "PLSRegression"}]),
            "n_components"
        ),
        [1, 2, 3].map(|value| json!(value))
    );
    assert_eq!(
        single_sweep(
            json!([{"model": "Ridge", "_grid_": {"alpha": [0.1, 1.0, 10.0]}, "count": 2}]),
            "alpha"
        ),
        [0.1, 1.0].map(|value| json!(value))
    );
}

/// A step has the same sweep alone as inside a list.
#[test]
fn a_single_step_keeps_its_sweep() {
    let pls = json!({"model": "PLSRegression", "_range_": [1, 3, 1], "param": "n_components"});
    for recipe in [
        json!([{"_or_": [pls, {"model": "Ridge"}]}]),
        json!([{"branch": [pls, {"model": "Ridge"}]}]),
        json!([{"branch": {"a": pls, "b": {"model": "Ridge"}}}]),
        json!([{"step": pls}]),
    ] {
        assert_eq!(
            single_sweep(recipe, "n_components"),
            [1, 2, 3].map(|value| json!(value))
        );
    }
}

/// The host controller expands or refuses such a value itself.
#[test]
fn refuses_a_generator_inside_a_model() {
    let sweep = json!({"_range_": [1, 3]});
    for (step, path, key) in [
        (
            json!({"model": "Ridge", "params": {"alpha": sweep}}),
            "pipeline[0].params.alpha",
            "_range_",
        ),
        (
            json!({"model": {"class": "Ridge", "params": {"alpha": sweep}}}),
            "pipeline[0].params.alpha",
            "_range_",
        ),
        (
            json!({"model": "Bagging", "params": {"estimator": {"class": "Ridge", "alpha": sweep}}}),
            "pipeline[0].params.estimator.alpha",
            "_range_",
        ),
        (
            json!({"model": {"_or_": ["Ridge", "Lasso"]}}),
            "pipeline[0]",
            "_or_",
        ),
    ] {
        assert_refused(
            json!([step]),
            path,
            key,
            CompatDslRefusalReason::UnconsumedKey,
        );
    }
}

#[test]
fn other_operators_receive_a_generator_as_it_is() {
    let sweep = json!({"_range_": [1, 3]});
    let compiled = compile(json!([
        {"augmentation": {"_or_": ["SNV", "MSC"]}, "action": "extend"}, {"model": "Ridge"}
    ]));
    assert!(compiled
        .graph
        .nodes
        .iter()
        .any(|node| node.operator == Some(json!({"_or_": ["SNV", "MSC"]}))));
    let spec = parse(json!([{"split": "KFold", "n_splits": sweep}, {"model": "Ridge"}])).unwrap();
    assert_eq!(spec.split_invocation.unwrap().params["n_splits"], sweep);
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
    // The first value wins, as in version 0.12.1.
    for params in [json!({"n_splits": 5}), json!([3])] {
        let conflicting =
            json!([{"split": "KFold", "n_splits": 3, "params": params}, {"model": "Ridge"}]);
        assert_eq!(split(conflicting).unwrap(), expected);
    }
}

#[test]
fn an_option_beside_split_is_no_parameter_of_the_splitter() {
    let split = |option: serde_json::Value| {
        let mut step = json!({"split": "KFold", "n_splits": 3});
        let option = option.as_object().unwrap().clone();
        step.as_object_mut().unwrap().extend(option);
        parse(json!([step, {"model": "Ridge"}])).map(|spec| spec.split_invocation.unwrap().params)
    };
    let expected = split(json!({})).unwrap();
    assert_eq!(split(json!({"name": "cut"})).unwrap(), expected);
    let shuffled = split(json!({"shuffle": true})).unwrap();
    assert_eq!(
        split(json!({"split_params": {"shuffle": true}})).unwrap(),
        shuffled
    );
    for value in [json!(true), json!(false), json!(null)] {
        assert_eq!(
            split(json!({"ignore_repetition": value})).unwrap(),
            expected
        );
    }
    for (option, detail) in [
        (
            json!({"ignore_repetition": "yes"}),
            "write `true` or `false`",
        ),
        (
            json!({"split_params": {"n_splits": 4}, "params": {"n_splits": 5}}),
            "`n_splits` is also beside it",
        ),
        (json!({"split_params": 4}), "takes an object"),
        (json!({"aggregation": "median"}), "write `group_features`"),
        (json!({"y_aggregation": "first"}), "write `group_target`"),
    ] {
        let error = split(option).unwrap_err().to_string();
        assert!(error.contains(detail), "{error}");
    }
}

/// It stays an option of the step: an augmenter can have no parameter of this name.
#[test]
fn a_step_keeps_its_variation_scope() {
    let node = |options: serde_json::Value| {
        let mut step = json!({"transformers": [
            {"class": "toy:gain", "params": {"variation_scope": "sample"}}, "toy:noise",
        ]});
        let options = options.as_object().unwrap().clone();
        step.as_object_mut().unwrap().extend(options);
        let spec = parse(json!([{"sample_augmentation": step}, {"model": "Ridge"}]))?;
        let PipelineDslStep::SampleAugmentation(step) = &spec.steps[0] else {
            panic!("an augmentation")
        };
        let options = &step.params["sample_augmentation_v1"];
        assert_eq!(options["augmenters"][0]["params"], json!({}));
        Ok::<_, DagMlError>(options.get("variation_scope").cloned())
    };
    let batch = node(json!({"variation_scope": "batch"})).unwrap();
    assert_eq!(batch, Some(json!("batch")));
    assert_eq!(node(json!({})).unwrap(), None);
    let error = node(json!({"variation_scope": "fold"})).unwrap_err();
    assert!(error.to_string().contains("must be `sample` or `batch`"));
}

#[test]
fn an_augmenter_has_the_scope_beside_it() {
    use VariationScope::{Batch, Sample};
    let step = |augmenters: serde_json::Value| {
        let step = json!({"transformers": augmenters, "variation_scope": "sample"});
        let spec = parse(json!([{"sample_augmentation": step}, {"model": "Ridge"}]))?;
        let PipelineDslStep::SampleAugmentation(step) = &spec.steps[0] else {
            panic!("an augmentation")
        };
        assert_eq!(step.operator, json!("toy:gain"));
        Ok::<_, DagMlError>(SampleAugmentation::of(&step.params)?.unwrap())
    };
    let gain = json!({"transformer": "toy:gain", "variation_scope": "batch"});
    let own = step(json!([gain, "toy:noise"])).unwrap();
    assert_eq!([own.scope(0), own.scope(1)], [Some(Batch), Some(Sample)]);
    assert_eq!(own.augmenters[0].operator, json!("toy:noise"));
    // Without a scope, it is the plain form.
    let plain = step(json!(["toy:gain", "toy:noise"])).unwrap();
    assert_eq!(
        step(json!([{"transformer": "toy:gain"}, "toy:noise"])).unwrap(),
        plain
    );
    assert!(!json!(plain).as_object().unwrap().contains_key("own_scopes"));

    let twice = json!({"class": "toy:gain", "params": {"variation_scope": "sample"}});
    for (augmenter, reason) in [
        (
            json!({"transformer": twice, "variation_scope": "batch"}),
            "two values of",
        ),
        (
            json!({"transformer": "toy:gain", "variation_scope": "fold"}),
            "`sample` or `batch`",
        ),
        (
            json!({"transformer": "toy:gain", "scope": "batch"}),
            "scope",
        ),
    ] {
        let error = step(json!([augmenter])).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

/// A choice of a generator can leave a step without an operator.
#[test]
fn a_step_with_null_does_nothing() {
    let steps = |recipe| canonical(recipe)["steps"].clone();
    let model = json!({"model": "Ridge"});
    for key in [
        "preprocessing",
        "y_processing",
        "feature_augmentation",
        "concat_transform",
        "exclude",
        "sample_augmentation",
    ] {
        assert_eq!(steps(json!([{key: null}, model])), steps(json!([model])));
    }
    // The step between a branch and its merge is not there.
    let branch = json!({"branch": [["SNV"], ["MSC"]]});
    let merge = json!({"merge": "features"});
    assert_eq!(
        steps(json!([branch, {"y_processing": null}, merge, model])),
        steps(json!([branch, merge, model]))
    );
    assert_eq!(
        steps(json!([{"y_processing": [null, "Scaler"]}, model])),
        steps(json!([{"y_processing": ["Scaler"]}, model]))
    );
}

#[test]
fn a_target_step_reads_its_params() {
    let node = |step: serde_json::Value| {
        let compiled = compile(json!([step, {"model": "Ridge"}]));
        let mut nodes = compiled.graph.nodes.into_iter();
        nodes
            .find(|node| node.kind == NodeKind::YTransform)
            .unwrap()
    };
    let params = json!({"method": "box-cox"});
    for step in [
        json!({"y_processing": "Power", "y_processing_params": params}),
        json!({"y_processing": "Power", "params": params}),
    ] {
        assert_eq!(json!(node(step).params), params);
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
    let beside = json!({"split": "PredefinedSplit", "fold_set": folds("b", "a")});
    assert_eq!(split(conflicting).unwrap(), split(beside).unwrap());
}

// ----- meaning of accepted recipes -----
// The expected values below are written by hand from the nirs4all 1.10.0 rules, not computed by
// the ordered template that the lowering shares.

fn compile(value: serde_json::Value) -> CompiledPipelineDsl {
    let spec = parse(value.clone()).unwrap_or_else(|error| panic!("{value}: {error}"));
    compile_pipeline_dsl_with_generation(&spec).unwrap_or_else(|error| panic!("{value}: {error}"))
}

fn compile_error(value: serde_json::Value) -> String {
    let spec = parse(value.clone()).unwrap_or_else(|error| panic!("{value}: {error}"));
    compile_pipeline_dsl_with_generation(&spec)
        .expect_err(&value.to_string())
        .to_string()
}

fn operator(node: &NodeSpec) -> String {
    node.operator
        .as_ref()
        .and_then(serde_json::Value::as_str)
        .unwrap_or("structured")
        .to_string()
}

/// The operator of `id`, or `raw` for the pipeline input.
fn operator_of(graph: &GraphSpec, id: &NodeId) -> String {
    operator(graph.nodes.iter().find(|node| &node.id == id).unwrap())
}

/// What reaches the node `target`, as `prediction PLS` or `data SNV`; `data raw` is an input port
/// that no node feeds.
/// The list is sorted: it does not say the order of the columns.
fn inputs(graph: &GraphSpec, target: &NodeId) -> Vec<String> {
    let node = graph.nodes.iter().find(|node| &node.id == target).unwrap();
    let mut inputs =
        node.ports
            .inputs
            .iter()
            .filter(|port| port.kind != PortKind::Target)
            .map(|port| {
                let edge = graph.edges.iter().find(|edge| {
                    &edge.target.node_id == target && edge.target.port_name == port.name
                });
                let kind = if port.kind == PortKind::Prediction {
                    assert!(edge.unwrap().contract.requires_oof, "{}", port.name);
                    "prediction"
                } else {
                    "data"
                };
                let source = edge.map_or("raw".to_string(), |edge| {
                    operator_of(graph, &edge.source.node_id)
                });
                format!("{kind} {source}")
            })
            .collect::<Vec<_>>();
    inputs.sort();
    inputs
}

fn node_named<'a>(graph: &'a GraphSpec, name: &str) -> &'a NodeSpec {
    let mut nodes = graph.nodes.iter().filter(|node| operator(node) == name);
    let node = nodes.next().unwrap_or_else(|| panic!("no {name}"));
    assert!(nodes.next().is_none(), "several {name}");
    node
}

/// Operators of each generated choice, in order.
fn survivors(compiled: &CompiledPipelineDsl) -> Vec<Vec<String>> {
    let mut choices: Vec<(String, Vec<String>)> = Vec::new();
    for node in &compiled.graph.nodes {
        let Some(choice) = node.metadata.get("dsl_generator_choice") else {
            continue;
        };
        let choice = choice.as_str().unwrap();
        match choices.iter_mut().find(|(known, _)| known == choice) {
            Some((_, operators)) => operators.push(operator(node)),
            None => choices.push((choice.to_string(), vec![operator(node)])),
        }
    }
    choices
        .into_iter()
        .map(|(_, operators)| operators)
        .collect()
}

/// Parameter values of a sweep, in order.
fn sweep(value: serde_json::Value) -> Vec<BTreeMap<String, serde_json::Value>> {
    let compiled = compile(value);
    assert_eq!(compiled.generation.dimensions.len(), 1);
    compiled.generation.dimensions[0]
        .choices
        .iter()
        .map(|choice| choice.param_overrides[0].params.clone())
        .collect()
}

fn single_sweep(value: serde_json::Value, param: &str) -> Vec<serde_json::Value> {
    sweep(value)
        .into_iter()
        .map(|mut params| {
            let value = params.remove(param).unwrap();
            assert!(params.is_empty());
            value
        })
        .collect()
}

fn branches() -> serde_json::Value {
    json!({"branch": [["Detrend", {"model": "PLSRegression"}], ["SNV"]]})
}

#[test]
fn merge_all_gives_the_model_branch_features_and_predictions() {
    let compiled = compile(json!([branches(), {"merge": "all"}, {"model": "Lasso"}]));
    let graph = &compiled.graph;
    let join = graph
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::MixedJoin)
        .unwrap();
    // Detrend and SNV are the features of the two branches. The original data is not an input.
    assert_eq!(
        inputs(graph, &join.id),
        ["data Detrend", "data SNV", "prediction PLSRegression"]
    );
    let lasso = node_named(graph, "Lasso");
    let edge = graph
        .edges
        .iter()
        .find(|edge| edge.target.node_id == lasso.id && edge.contract.kind == PortKind::Data)
        .unwrap();
    assert_eq!(edge.source.node_id, join.id);
}

#[test]
fn merge_reads_the_original_data_only_on_request() {
    let compiled = compile(
        json!([branches(), {"merge": "all", "include_original_data": true}, {"model": "Lasso"}]),
    );
    let join = compiled
        .graph
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::MixedJoin)
        .unwrap();
    assert_eq!(
        inputs(&compiled.graph, &join.id),
        [
            "data Detrend",
            "data SNV",
            "data raw",
            "prediction PLSRegression"
        ]
    );
    assert!(parse(
        json!([branches(), {"merge": "all", "include_original_data": "yes"}, {"model": "Lasso"}])
    )
    .is_err());
}

/// nirs4all 1.10.0: two branches with one model each, on 5 columns, give 5 + 5 + 2 columns.
/// Which inputs the join has. `inputs` sorts them; the test of Core
/// `merge_all_keeps_the_written_order_of_the_branches` reads the order in the table itself.
#[test]
fn merge_all_reads_the_columns_of_every_branch_also_unchanged_ones() {
    let joined = |recipe: serde_json::Value| {
        let compiled = compile(recipe);
        let mut nodes = compiled.graph.nodes.iter();
        let join = nodes.find(|node| node.kind == NodeKind::MixedJoin).unwrap();
        inputs(&compiled.graph, &join.id)
    };
    let models = json!([[{"model": "PLSRegression"}], [{"model": "Ridge"}]]);
    let named = json!({"a": [{"model": "PLSRegression"}], "b": [{"model": "Ridge"}]});
    let (pls, ridge) = ("prediction PLSRegression", "prediction Ridge");
    for branches in [models, named] {
        for merge in [
            json!("all"),
            json!({"predictions": "all", "features": "all"}),
        ] {
            let recipe = json!([{"branch": branches}, {"merge": merge}, {"model": "Lasso"}]);
            assert_eq!(joined(recipe), ["data raw", "data raw", pls, ridge]);
        }
    }
    let three =
        json!([[{"model": "PLSRegression"}], ["SNV", {"model": "Ridge"}], [{"model": "SVR"}]]);
    let recipe = json!([{"branch": three}, {"merge": "vote"}, {"model": "Lasso"}]);
    let error = parse(recipe).unwrap_err().to_string();
    assert!(
        error.contains("unsupported nirs4all merge mode `vote`"),
        "{error}"
    );
    let recipe = json!([{"branch": three}, {"merge": "all"}, {"model": "Lasso"}]);
    let svr = "prediction SVR";
    let expected = ["data SNV", "data raw", "data raw", pls, ridge, svr];
    assert_eq!(joined(recipe), expected);
    // The same for a branch that changes the targets, and for one that ends in a stack.
    let scaled = json!([{"y_processing": "MinMaxScaler"}, {"model": "PLSRegression"}]);
    let stack = json!([
        {"branch": [["SNV", {"model": "PLSRegression"}], [{"model": "SVR"}]]},
        {"merge": "predictions"},
        {"model": "ElasticNet"}
    ]);
    for (branch, prediction) in [(scaled, pls), (stack, "prediction ElasticNet")] {
        let branches = json!([branch, [{"model": "Ridge"}]]);
        let recipe = json!([{"branch": branches}, {"merge": "all"}, {"model": "Lasso"}]);
        assert_eq!(joined(recipe), ["data raw", "data raw", prediction, ridge]);
    }
}

#[test]
fn merge_all_without_a_branch_reads_the_original_data_once() {
    // One model before the merge is accepted, and two are refused.
    let compiled =
        compile(json!([{"model": "PLSRegression"}, {"merge": "all"}, {"model": "Lasso"}]));
    assert_eq!(compiled.graph.nodes.len(), 2);
    let lasso = node_named(&compiled.graph, "Lasso");
    assert_eq!(
        inputs(&compiled.graph, &lasso.id),
        ["data raw", "prediction PLSRegression"]
    );
    let error = compile_error(
        json!([{"model": "PLSRegression"}, {"model": "Ridge"}, {"merge": "all"}, {"model": "Lasso"}]),
    );
    assert!(error.contains("duplicate input port `oof`"), "{error}");
}

/// A canonical step ignores a parameter written beside `params`. The training route refuses it with
/// any value, and accepts the empty fields that the canonical types know.
#[test]
fn an_unknown_key_of_a_canonical_step_is_refused_with_an_empty_value() {
    let fixture = |name: &str| {
        std::fs::read_to_string(format!("../../examples/fixtures/training/{name}")).unwrap()
    };
    let manifests: Vec<crate::controller::ControllerManifest> =
        serde_json::from_str(&fixture("dsl_training_controllers.v1.json")).unwrap();
    let facts = TrainingDataFacts::from_json(&fixture("dsl_training_data.v1.json")).unwrap();
    let compile = |dsl: serde_json::Value| {
        let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": dsl});
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
        compile_training_request(&recipe, &manifests, &facts)
    };
    let step = json!({"kind": "model", "id": "model:a", "operator": "toy:ridge", "tuning": null,
        "variants": [], "train_params": {}});
    let canonical = json!({"id": "c", "generation_constraints": null, "data_bindings": [],
        "steps": [step]});
    compile(canonical.clone()).unwrap();
    compile(json!(["toy:scale", step])).unwrap();
    for value in [json!(true), json!(false), json!(null), json!([]), json!({})] {
        let mut step = step.clone();
        step["fit_intercept"] = value.clone();
        let mut root = canonical.clone();
        root["fit_intercept"] = value.clone();
        for (dsl, path) in [
            (json!({"id": "c", "steps": [step]}), "dsl.steps[0]"),
            (json!(["toy:scale", step]), "dsl[1]"),
            (root, "dsl"),
        ] {
            match compile(dsl) {
                Err(DagMlError::TrainingRecipeRefused(refusal)) => assert_eq!(
                    (refusal.path.as_str(), refusal.key.as_str()),
                    (path, "fit_intercept")
                ),
                other => panic!(
                    "{path} {value} gave {:?}",
                    other.map(|request| request.request_id)
                ),
            }
        }
    }
}

#[test]
fn named_branches_join_in_their_written_order() {
    let recipe = serde_json::to_vec(&json!([
        {"branch": {
            "zeta": [{"branch": {"y": ["SNV"], "b": ["MSC"]}}, {"merge": "features"}],
            "alpha": ["Detrend"]
        }},
        {"merge": "features"},
        "SavitzkyGolay",
        {"model": "Ridge"}
    ]))
    .unwrap();
    let joins = |spec: PipelineDslSpec| {
        compile_pipeline_dsl(&spec)
            .unwrap()
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::FeatureJoin)
            .map(|node| {
                let ports = node.ports.inputs.iter();
                ports.map(|port| port.name.clone()).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        joins(parse_pipeline_dsl_json_in_written_order(&recipe).unwrap()),
        [["y_x", "b_x"], ["zeta_x", "alpha_x"]]
    );
    // The direct lowering sorts the names, as in version 0.12.1.
    assert_eq!(
        joins(parse_pipeline_dsl_json(&recipe).unwrap()),
        [["b_x", "y_x"], ["alpha_x", "zeta_x"]]
    );
}

#[test]
fn a_mixed_merge_reads_the_branches_that_it_names() {
    // The first branch is `z`: a position follows the written order, not the names.
    let recipe = |merge: serde_json::Value| {
        json!([
            {"branch": {
                "z": ["Detrend", {"model": "PLSRegression"}],
                "b": ["MSC", {"model": "Ridge"}],
                "c": ["SNV"]
            }},
            {"merge": merge},
            {"model": "Lasso"}
        ])
    };
    for (merge, expected) in [
        (
            json!({"predictions": [0], "features": [2]}),
            vec!["data SNV", "prediction PLSRegression"],
        ),
        (
            json!({"predictions": ["b"], "features": ["z", "c"]}),
            vec!["data Detrend", "data SNV", "prediction Ridge"],
        ),
        (
            json!({"predictions": [1], "features": "all"}),
            vec!["data Detrend", "data MSC", "data SNV", "prediction Ridge"],
        ),
        (json!({"features": [1]}), vec!["data MSC"]),
    ] {
        let compiled = compile(recipe(merge.clone()));
        let join = compiled
            .graph
            .nodes
            .iter()
            .find(|node| matches!(node.kind, NodeKind::MixedJoin | NodeKind::FeatureJoin))
            .unwrap();
        assert_eq!(inputs(&compiled.graph, &join.id), expected, "{merge}");
        // The same steps inside a branch.
        let nested = compile(json!([{"branch": {"outer": recipe(merge.clone())}}]));
        let join = nested
            .graph
            .nodes
            .iter()
            .find(|node| matches!(node.kind, NodeKind::MixedJoin | NodeKind::FeatureJoin))
            .unwrap();
        assert_eq!(inputs(&nested.graph, &join.id), expected, "nested {merge}");
    }
    for merge in [
        json!({"predictions": [0], "features": [3]}),
        json!({"predictions": [0], "features": ["d"]}),
        json!({"predictions": [true]}),
        json!({"mode": "predictions", "features": "all"}),
        json!({"predictions": [0], "aggregate": "mean"}),
        json!({}),
    ] {
        assert!(parse(recipe(merge.clone())).is_err(), "{merge}");
    }
    // One column for each model is what a merge without `aggregate` gives.
    assert_eq!(
        compile(recipe(json!({"predictions": [0], "aggregate": "separate"}))),
        compile(recipe(json!({"predictions": [0]})))
    );
}

#[test]
fn a_prediction_merge_keeps_its_selection() {
    let stack = |merge: serde_json::Value| {
        json!([
            {"branch": [[{"model": "PLSRegression"}], [{"model": "Ridge"}]]},
            merge,
            {"model": "Lasso"}
        ])
    };
    let selectors = |merge: serde_json::Value| {
        node_named(&compile(stack(merge)).graph, "Lasso").metadata["selectors"].clone()
    };
    let best = json!([{"branch": "branch_0", "select": "best", "metric": "rmse"}]);
    assert_eq!(
        selectors(
            json!({"merge": {"predictions": [{"branch": 0, "select": "best", "metric": "rmse"}]}})
        ),
        best
    );
    assert_eq!(
        selectors(
            json!({"merge": {"mode": "predictions", "selectors": best, "on_missing": "error"}})
        ),
        best
    );
    assert_eq!(
        selectors(json!({"merge": {"predictions": [
            {"branch": 1, "select": {"top_k": 1}, "metric": "r2", "aggregate": "weighted_mean"}
        ]}})),
        json!([{"branch": "branch_1", "select": {"top_k": 1}, "metric": "r2", "aggregate": "weighted_mean"}])
    );
    // The best two models of a branch with one model are that model.
    assert_eq!(
        selectors(json!({"merge": {"predictions": [
            {"branch": 0, "select": {"top_k": 2}, "metric": "rmse"}, {"branch": 1}
        ]}})),
        json!([
            {"branch": "branch_0", "select": "all", "metric": "rmse"},
            {"branch": "branch_1", "select": "all"}
        ])
    );
    // A branch may hold a choice of models. The selection counts them all.
    let chosen = |top_k: u64| {
        let compiled = compile(json!([
            {"branch": [
                [{"_or_": [{"model": "PLSRegression"}, {"model": "SVR"}]}],
                [{"model": "Ridge"}]
            ]},
            {"merge": {"predictions": [
                {"branch": 0, "select": {"top_k": top_k}, "metric": "rmse"}
            ]}},
            {"model": "Lasso"}
        ]));
        node_named(&compiled.graph, "Lasso").metadata["selectors"][0]["select"].clone()
    };
    assert_eq!(chosen(1), json!({"top_k": 1}));
    assert_eq!(chosen(3), json!("all"));
    // Models by name, inside one branch or among all the models before the merge.
    let named = compile(stack(json!({"merge": {"predictions": [
        {"branch": 1, "select": ["Ridge"], "proba": true}
    ]}})));
    let ridge = node_named(&named.graph, "Ridge").id.clone();
    let selector = &node_named(&named.graph, "Lasso").metadata["selectors"][0];
    assert_eq!(selector["select"], json!({"models": [ridge]}));
    assert_eq!(selector["metadata"], json!({"prediction_output": "proba"}));
    // One set of options for every branch, or for those of a list.
    let merged = |merge: serde_json::Value| compile(stack(json!({ "merge": merge })));
    for (short, long) in [
        (
            json!({"predictions": "all", "proba": true}),
            json!([{"proba": true}]),
        ),
        (
            json!({"predictions": [1, 0], "proba": true}),
            json!([{"branch": 1, "proba": true}, {"branch": 0, "proba": true}]),
        ),
        (
            json!({"predictions": {"branches": [1], "proba": true}}),
            json!([{"branch": 1, "proba": true}]),
        ),
        (
            json!({"predictions": {"models": ["Ridge"]}, "proba": true}),
            json!([{"select": ["Ridge"], "proba": true}]),
        ),
        (json!({"predictions": {"branches": "all"}}), json!("all")),
    ] {
        assert_eq!(merged(short), merged(json!({ "predictions": long })));
    }
    for (merge, key) in [
        (json!({"features": "all", "proba": true}), "proba"),
        (json!({"mode": "mean", "proba": true}), "proba"),
    ] {
        let path = "pipeline[1].merge";
        let reason = CompatDslRefusalReason::UnconsumedKey;
        assert_refused(stack(json!({ "merge": merge })), path, key, reason);
    }
    for (merge, reason) in [
        (
            json!({"predictions": [{"branch": 0}], "proba": true}),
            "in the entries",
        ),
        (
            json!({"predictions": {"proba": true}, "proba": true}),
            "write it once",
        ),
        (
            json!({"predictions": {"branches": [0], "models": ["Ridge"]}}),
            "for each branch",
        ),
    ] {
        let error = parse(stack(json!({ "merge": merge }))).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
    // A missing prediction is an error for every value of `on_missing`, as in version 0.12.1.
    assert_eq!(
        compile(stack(
            json!({"merge": {"mode": "predictions", "on_missing": "warn"}})
        )),
        compile(stack(json!({"merge": "predictions"})))
    );
    for (entry, key) in [
        (json!({"branch": 0, "aggregate": "median"}), "aggregate"),
        (
            json!({"branch": 0, "select": "best", "metric": "rmse", "weight_metric": "r2"}),
            "weight_metric",
        ),
    ] {
        assert_refused(
            stack(json!({"merge": {"predictions": [entry]}})),
            "pipeline[1].merge.predictions[0]",
            key,
            CompatDslRefusalReason::UnconsumedKey,
        );
    }
}

#[test]
fn a_merge_never_drops_a_branch_or_its_output() {
    // A prediction merge stacks the models that exist, as version 0.12.1.
    let compiled = compile(json!([branches(), {"merge": "predictions"}, {"model": "Lasso"}]));
    let lasso = node_named(&compiled.graph, "Lasso");
    assert_eq!(
        inputs(&compiled.graph, &lasso.id),
        ["prediction PLSRegression"]
    );

    // A plain model name or a transform after the merge still read its output.
    let models = json!({"branch": [[{"model": "PLSRegression"}], [{"model": "Ridge"}]]});
    let stacked = ["prediction PLSRegression", "prediction Ridge"];
    for tail in [vec![json!({"model": "Lasso"})], vec![json!("Lasso")]] {
        let mut recipe = vec![models.clone(), json!({"merge": "predictions"})];
        recipe.extend(tail);
        let compiled = compile(json!(recipe));
        let lasso = node_named(&compiled.graph, "Lasso");
        assert_eq!(inputs(&compiled.graph, &lasso.id), stacked);
    }
    let compiled =
        compile(json!([models, {"merge": "predictions"}, "StandardScaler", {"model": "Lasso"}]));
    let scaler = node_named(&compiled.graph, "StandardScaler");
    let source = compiled
        .graph
        .edges
        .iter()
        .find(|edge| edge.target.node_id == scaler.id)
        .unwrap();
    assert_eq!(inputs(&compiled.graph, &source.source.node_id), stacked);
}

#[test]
fn an_automatic_merge_joins_branch_features() {
    for merge in [
        json!(true),
        json!("auto"),
        json!({"branch": "auto"}),
        json!({"branch": true}),
    ] {
        let compiled = compile(json!([
            {"branch": [["SNV"], ["MSC"]]}, {"merge": merge}, {"model": "Ridge"}
        ]));
        let join = compiled
            .graph
            .nodes
            .iter()
            .find(|node| node.kind == NodeKind::FeatureJoin)
            .unwrap();
        assert_eq!(inputs(&compiled.graph, &join.id), ["data MSC", "data SNV"]);
    }
}

/// The rows of the chains come back in one way, whatever the form of the merge.
#[test]
fn every_merge_of_a_branch_of_rows_is_its_concat() {
    let chains = |a: &str, b: &str| json!({a: ["SNV"], b: ["MSC"]});
    for (before, branch) in [
        (json!([]), json!({"by_metadata": "site", "steps": ["SNV"]})),
        (
            json!([]),
            json!({"by_filter": "lib.F", "steps": chains("passing", "failing")}),
        ),
        (
            json!([{"tag": {"far": "lib.F"}}]),
            json!({"by_tag": "far", "steps": chains("True", "False")}),
        ),
    ] {
        let with = |merge: serde_json::Value| {
            let mut steps = before.as_array().unwrap().clone();
            steps.extend([
                json!({"branch": branch}),
                json!({"merge": merge}),
                json!({"model": "Ridge"}),
            ]);
            parse(json!(steps))
        };
        let concat = with(json!("concat")).unwrap();
        for merge in [json!("auto"), json!(true), json!({"concat": true})] {
            assert_eq!(with(merge).unwrap(), concat);
        }
        assert!(with(json!({"concat": false})).is_err());
    }
    // It also ends a recipe with one model for each group.
    let models = json!({"branch": {"by_metadata": "site", "steps": [{"model": "Ridge"}]}});
    let ends = |merge| parse(json!([models, {"merge": merge}])).unwrap();
    assert_eq!(ends(json!({"concat": true})), ends(json!("concat")));
}

#[test]
fn a_merge_without_a_branch_or_of_an_unknown_mode_is_refused() {
    let refused = |steps| parse(steps).unwrap_err().to_string();
    let alone = refused(json!([{"merge": "auto"}, {"model": "Ridge"}]));
    assert!(
        alone.contains("needs a branch step just before it"),
        "{alone}"
    );
    let typo = refused(json!([{"branch": [["SNV"], ["MSC"]]}, {"merge": "faetures"}, "Ridge"]));
    assert!(typo.contains("merge mode `faetures`"), "{typo}");
}

#[test]
fn a_merge_reads_the_named_branches_and_refuses_a_choice_that_it_cannot_make() {
    let features = |merge: serde_json::Value| {
        let steps = json!([{"branch": [["SNV"], ["MSC"], ["Detrend"]]}, {"merge": merge}, {"model": "Lasso"}]);
        let compiled = compile(steps);
        let joins = |node: &&NodeSpec| node.kind == NodeKind::FeatureJoin;
        let join = compiled.graph.nodes.iter().find(joins).unwrap();
        let ports = join.ports.inputs.iter().map(|port| port.name.clone());
        ports.collect::<Vec<_>>()
    };
    let named = features(json!({"features": {"branches": [2, 1]}}));
    assert_eq!(named, ["branch_2_x", "branch_1_x"]);
    let every = ["branch_0_x", "branch_1_x", "branch_2_x"];
    for all in [json!({"features": true}), json!({"features": "all"})] {
        assert_eq!(features(all), every);
    }

    let models =
        json!({"branch": [[{"model": "PLSRegression"}, {"model": "SVR"}], [{"model": "Ridge"}]]});
    let stack = |merge: serde_json::Value| json!([models, {"merge": merge}, {"model": "Lasso"}]);
    let select = |select: serde_json::Value| json!({"predictions": [{"branch": 0, "select": select, "metric": "rmse"}]});
    assert_eq!(
        compile(stack(json!({"predictions": true}))),
        compile(stack(json!({"predictions": "all"})))
    );
    for (merge, expected) in [
        (json!(123), "must be a mode, true or a mapping"),
        (json!({"predictions": []}), "a non-empty list of branches"),
        (
            json!({"features": "all", "output_as": "table"}),
            "output_as `table`",
        ),
        (
            json!({"features": "all", "on_missing": "invalid"}),
            "write `error`, `warn` or `skip`",
        ),
        (select(json!("worst")), "unsupported select mode `worst`"),
        (select(json!({"top": 1})), "supports only `top_k`"),
        (
            select(json!({"top_k": "1"})),
            "top_k must be a positive integer",
        ),
        (
            select(json!({"top_k": -1})),
            "top_k must be a positive integer",
        ),
        (select(json!({"top_k": 0})), "top_k must be positive"),
        (select(json!([1])), "1 is no model before this merge"),
    ] {
        let compiled =
            parse(stack(merge)).and_then(|spec| compile_pipeline_dsl_with_generation(&spec));
        let error = compiled.unwrap_err().to_string();
        assert!(error.contains(expected), "{expected}: {error}");
    }
    let nothing = compile_error(json!([{"concat_transform": []}, {"model": "Ridge"}]));
    assert!(nothing.contains("has no branches"), "{nothing}");
}

#[test]
fn constraints_follow_the_ordered_template() {
    let models = |modifiers: serde_json::Value| {
        let mut generator = json!({"_or_": [
            {"model": "A", "id": "A"}, {"model": "B", "id": "B"},
            {"model": "C", "id": "C"}, {"model": "D", "id": "D"}
        ]});
        generator
            .as_object_mut()
            .unwrap()
            .extend(modifiers.as_object().unwrap().clone());
        survivors(&compile(json!([generator])))
            .iter()
            .map(|operators| operators.concat())
            .collect::<Vec<_>>()
    };
    // `_exclude_` removes the exact set A,B, so every selection of three stays.
    assert_eq!(
        models(json!({"pick": 3, "_exclude_": [["A", "B"]]})),
        ["ABC", "ABD", "ACD", "BCD"]
    );
    assert_eq!(
        models(json!({"pick": [2, 3], "_exclude_": [["A", "B"]]})),
        ["AC", "AD", "BC", "BD", "CD", "ABC", "ABD", "ACD", "BCD"]
    );
    assert_eq!(
        models(json!({"pick": 3, "_mutex_": [["A", "B"]]})),
        ["ACD", "BCD"]
    );
    // A requires both B and C.
    assert_eq!(
        models(json!({"pick": [2, 3], "_requires_": [["A", "B", "C"]]})),
        ["BC", "BD", "CD", "ABC", "BCD"]
    );
}

#[test]
fn constraints_name_options_by_content() {
    let compiled = compile(json!([
        {"_or_": [{"model": "A"}, {"model": "B"}, {"model": "C"}],
         "pick": 2, "_mutex_": [[{"model": "A"}, {"model": "C"}]]}
    ]));
    assert_eq!(survivors(&compiled), [["A", "B"], ["B", "C"]]);
    let error = compile_error(json!([
        {"_or_": [{"model": "A"}, {"model": "B"}], "pick": 2, "_mutex_": [["A", "Z"]]}
    ]));
    assert!(error.contains("unknown operator"), "{error}");
}

#[test]
fn selections_keep_the_rules_of_version_0_12_1() {
    let models = |modifiers: serde_json::Value| {
        let mut generator = json!({"_or_": [{"model": "A"}, {"model": "B"}, {"model": "C"}]});
        generator
            .as_object_mut()
            .unwrap()
            .extend(modifiers.as_object().unwrap().clone());
        survivors(&compile(json!([generator])))
            .iter()
            .map(|operators| operators.concat())
            .collect::<Vec<_>>()
    };
    let arranged = ["AB", "AC", "BA", "BC", "CA", "CB"];
    assert_eq!(models(json!({"arrange": 2})), arranged);
    // `pick` wins over `arrange`, and a second selection acts on plain options too.
    let picked = ["AB", "AC", "BC"];
    assert_eq!(models(json!({"pick": 2, "arrange": 2})), picked);
    assert_eq!(models(json!({"then_pick": 2})), picked);
    assert_eq!(models(json!({"then_arrange": 2})), arranged);
    assert_eq!(models(json!({"pick": [2, 3]})), ["AB", "AC", "BC", "ABC"]);
    let requires = json!([[{"model": "A"}, {"model": "B"}]]);
    assert_eq!(models(json!({"_requires_": requires})), ["B", "C"]);
}

#[test]
fn ranges_keep_the_numbers_of_the_recipe() {
    let range = |declaration: serde_json::Value| {
        single_sweep(
            json!([declaration, {"model": "PLSRegression"}]),
            "n_components",
        )
    };
    assert_eq!(
        range(json!({"_range_": [1, 3]})),
        [1, 2, 3].map(|v| json!(v))
    );
    assert_eq!(
        range(json!({"_range_": {"from": 2, "to": 6, "step": 2}})),
        [2, 4, 6].map(|v| json!(v))
    );
    // Whole numbers stay integers when a decimal point is written, as in version 0.12.1.
    assert_eq!(
        range(json!({"_range_": [1, 5, 2.0]})),
        [1, 3, 5].map(|v| json!(v))
    );
    let close = |values: Vec<serde_json::Value>, expected: &[f64]| {
        assert_eq!(values.len(), expected.len());
        for (value, expected) in values.iter().zip(expected) {
            assert!((value.as_f64().unwrap() / expected - 1.0).abs() < 1e-14);
        }
        // The ends are the numbers of the recipe.
        assert_eq!(values[0], json!(expected[0]));
        assert_eq!(
            values[values.len() - 1],
            json!(expected[expected.len() - 1])
        );
    };
    // The sums of version 0.12.1, last digits included.
    let sums = [
        0.1,
        0.2,
        0.30000000000000004,
        0.4,
        0.5,
        0.6,
        0.7,
        0.7999999999999999,
        0.8999999999999999,
        0.9999999999999999,
    ];
    assert_eq!(
        range(json!({"_range_": [0.1, 1.0, 0.1]})),
        sums.map(|v| json!(v))
    );
    assert_eq!(
        range(json!({"_range_": [1234567.1234567, 1234568.1234567, 0.5]})),
        [1234567.1234567, 1234567.6234567, 1234568.1234567].map(|v| json!(v))
    );
    // 0.12.1 stopped at 29.9, because its sum for 30 is 30.000000000000156.
    let long = range(json!({"_range_": [0, 30, 0.1]}));
    assert_eq!(long.len(), 301);
    assert_eq!(long[299], json!(29.900000000000155));
    assert_eq!(long[300], json!(30.0));
    let open = json!({"_range_": [0, 30, 0.1], "inclusive": false});
    assert_eq!(range(open), long[..300]);
    assert_eq!(range(json!({"_range_": [0, 1.05, 0.5]})).len(), 3);
    let log = |declaration: serde_json::Value| {
        single_sweep(json!([declaration, {"model": "Ridge"}]), "alpha")
    };
    close(
        log(json!({"_log_range_": [0.001, 100, 6]})),
        &[0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    );
    close(log(json!({"_log_range_": [0.1, 10, 3]})), &[0.1, 1.0, 10.0]);
}

#[test]
fn range_options_without_effect_are_accepted() {
    let values = |declaration: serde_json::Value| {
        single_sweep(json!([declaration, {"model": "PLSRegression"}]), "k")
    };
    let expected = [2, 3, 4].map(|value| json!(value));
    for range in [
        json!({"start": 2, "stop": 4, "step": 1, "count": 2}),
        json!({"from": 2, "to": 4, "log": true}),
        json!({"from": 1, "start": 2, "to": 4}),
    ] {
        assert_eq!(values(json!({"_range_": range, "param": "k"})), expected);
    }
    for declaration in [
        json!({"_range_": [1, 5, 1], "inclusive": "no"}),
        json!({"_range_": [1, 5, 1], "param": 7}),
    ] {
        assert!(parse(json!([declaration, {"model": "Ridge"}])).is_err());
    }
}

#[test]
fn grids_and_zips_expand_their_inner_generators() {
    let row = |alpha: serde_json::Value, tol: serde_json::Value| {
        BTreeMap::from([("alpha".to_string(), alpha), ("tol".to_string(), tol)])
    };
    let rows = sweep(json!([
        {"_grid_": {"alpha": {"_range_": [1, 4, 1]}, "tol": [0.1, 0.2]}}, {"model": "Ridge"}
    ]));
    let expected = [1, 2, 3, 4]
        .into_iter()
        .flat_map(|alpha| [0.1, 0.2].map(|tol| row(json!(alpha), json!(tol))))
        .collect::<Vec<_>>();
    assert_eq!(rows, expected);
    let zip = |alpha: serde_json::Value| json!([{"_zip_": {"alpha": alpha, "tol": [0.1, 0.2]}}, {"model": "Ridge"}]);
    let expected = [row(json!(1), json!(0.1)), row(json!(2), json!(0.2))];
    assert_eq!(sweep(zip(json!([1, 2]))), expected);
    assert_eq!(sweep(zip(json!({"_or_": [1, 2]}))), expected);
    // A shorter list would drop a value.
    let error = parse(zip(json!([1, 2, 3]))).unwrap_err().to_string();
    assert!(error.contains("equal lengths"), "{error}");
    // The model axis of a structural grid may be a generator as well.
    let compiled = compile(json!([
        {"_grid_": {"model": ["Ridge"], "alpha": [{"_or_": [1, 2]}]}}
    ]));
    let alphas = compiled
        .graph
        .nodes
        .iter()
        .map(|node| node.params["alpha"].clone())
        .collect::<Vec<_>>();
    assert_eq!(alphas, [json!(1), json!(2)]);
}

#[test]
fn a_branch_by_metadata_joins_the_values_of_a_column() {
    let lower = |branch: serde_json::Value| {
        parse(
            json!([{"branch": branch, "name": "sites"}, {"merge": "features"}, {"model": "Ridge"}]),
        )
    };
    let values = json!({"north": ["A", 3], "south": "C"});
    let steps =
        lower(json!({"by_metadata": "site", "values": values, "steps": ["SNV"], "min_samples": 4}));
    let PipelineDslStep::Branch(step) = &steps.unwrap().steps[0] else {
        panic!("the first step is the branch");
    };
    assert_eq!(step.metadata["dsl_name"], "sites");
    assert_eq!(step.metadata["min_samples"], 4);
    let selectors = step
        .branches
        .iter()
        .map(|branch| branch.selector.clone().unwrap());
    assert_eq!(
        selectors.collect::<Vec<_>>(),
        [
            json!({"metadata": {"site": ["A", 3]}}),
            json!({"metadata": {"site": ["C"]}})
        ]
    );
    for (branch, reason) in [
        (
            json!({"values": {"a": ["A"], "b": ["A"]}}),
            "the value `A` is in `a` and `b`",
        ),
        (json!({"values": {"a": [null]}}), "the group `a` has null"),
        (
            json!({"values": ["A"]}),
            "`values` gives the values of each group",
        ),
        (
            json!({"values": {"a": "A"}, "steps": {"b": ["SNV"]}}),
            "`a` is in one of `values` and `steps` only",
        ),
        (
            json!({"min_samples": "many"}),
            "`min_samples` is a number of rows",
        ),
    ] {
        let mut whole = json!({"by_metadata": "site", "steps": ["SNV"]});
        for (key, value) in branch.as_object().unwrap() {
            whole[key] = value.clone();
        }
        let refused = lower(whole).unwrap_err().to_string();
        assert!(refused.contains(reason), "{refused}");
    }
}

#[test]
fn refuses_branch_options_as_branch_names() {
    for name in [
        "by_metadata",
        "by_tag",
        "by_source",
        "by_filter",
        "parallel",
        "_grid_",
    ] {
        let mut branch = serde_json::Map::new();
        branch.insert(name.to_string(), json!(["SNV"]));
        assert_refused(
            json!([{"branch": branch}, {"merge": "features"}, {"model": "Ridge"}]),
            "pipeline[0].branch",
            name,
            CompatDslRefusalReason::UnconsumedKey,
        );
    }
}

#[test]
fn unknown_tuning_options_are_dropped() {
    let tuning = json!({"n_trials": 5, "sampler": "random", "seed": 42, "pruner": "median"});
    let compiled = compile(json!([{"model": "Ridge", "finetune_params": tuning}]));
    assert_eq!(
        compiled.graph.nodes[0].metadata["dsl_tuning"],
        json!({"n_trials": 5, "sampler": "random"})
    );
}

#[test]
fn canonical_steps_ignore_unknown_keys_but_not_a_search() {
    let model = json!({"kind": "model", "id": "model:a", "operator": "Ridge"});
    let recipe = |step: &serde_json::Value| json!({"id": "strict", "steps": [step]});
    let plain = parse(recipe(&model)).unwrap();
    let mut step = model.clone();
    step["typo"] = json!([1, 2]);
    assert_eq!(parse(recipe(&step)).unwrap(), plain);
    let mut root = recipe(&model);
    root["typo"] = json!(1);
    assert_eq!(parse(root).unwrap(), plain);
    // Version 0.12.1 dropped the search and fitted one Ridge at its default alpha.
    step["_or_"] = json!([0.25, 4.0]);
    for recipe in [
        recipe(&step),
        json!({"id": "strict", "steps": [
            {"kind": "branch", "id": "branch:a", "branches": [{"id": "a", "steps": [step]}]}
        ]}),
    ] {
        let refusal = refusal(recipe);
        assert_eq!(refusal.key, "_or_");
        assert_eq!(refusal.reason, CompatDslRefusalReason::UnconsumedKey);
    }
}

#[test]
fn a_model_after_transform_branches_runs_in_every_branch() {
    let fits = |recipe: serde_json::Value| {
        let compiled = compile(recipe);
        let mut fits = compiled
            .graph
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::Model)
            .map(|node| {
                format!(
                    "{}: {}",
                    operator(node),
                    inputs(&compiled.graph, &node.id).join(", ")
                )
            })
            .collect::<Vec<_>>();
        fits.sort();
        fits
    };
    let branch = json!({"branch": [["SNV"], ["MSC"]]});
    let ridge = json!({"model": "Ridge"});
    let expected = ["Ridge: data MSC", "Ridge: data SNV"];
    assert_eq!(fits(json!([branch, ridge])), expected);
    assert_eq!(
        fits(json!([branch, {"split": "KFold", "n_splits": 3}, ridge])),
        expected
    );
    assert_eq!(
        fits(json!([branch, ridge, {"chart": "chart_2d"}])),
        expected
    );
    assert_eq!(
        fits(json!([branch, ridge, "Lasso"])),
        [
            "Lasso: data MSC",
            "Lasso: data SNV",
            "Ridge: data MSC",
            "Ridge: data SNV"
        ]
    );
}

#[test]
fn every_step_after_a_data_generator_belongs_to_its_choices() {
    // The following model keeps its own sweep.
    let compiled = compile(json!([
        {"_or_": ["SNV", "MSC"]},
        {"model": "Ridge", "_range_": [1, 3, 1], "param": "alpha"}
    ]));
    assert_eq!(survivors(&compiled), [["SNV", "Ridge"], ["MSC", "Ridge"]]);
    assert_eq!(compiled.generation.dimensions.len(), 2);
    assert!(compiled
        .generation
        .dimensions
        .iter()
        .all(|dimension| dimension.choices.len() == 3));

    // Two choices, each with two branches that hold their own model.
    let compiled = compile(json!([
        {"_or_": ["SNV", "MSC"]},
        {"branch": [["Detrend"], ["Gaussian"]]},
        {"model": "Ridge"}
    ]));
    let choices = survivors(&compiled);
    assert_eq!(choices.len(), 2);
    for (operators, scatter) in choices.iter().zip(["SNV", "MSC"]) {
        assert_eq!(
            operators,
            &[scatter, "Detrend", "Ridge", "Gaussian", "Ridge"]
        );
    }

    // The stack of one choice never reads the predictions of another choice.
    let compiled = compile(json!([
        {"_or_": ["SNV", "MSC"]},
        {"branch": [[{"model": "PLSRegression"}], [{"model": "Ridge"}]]},
        {"merge": "predictions"},
        {"model": "Lasso"}
    ]));
    let stacks = compiled
        .graph
        .nodes
        .iter()
        .filter(|node| operator(node) == "Lasso")
        .collect::<Vec<_>>();
    assert_eq!(stacks.len(), 2);
    for stack in stacks {
        assert_eq!(
            inputs(&compiled.graph, &stack.id),
            ["prediction PLSRegression", "prediction Ridge"]
        );
        for edge in compiled
            .graph
            .edges
            .iter()
            .filter(|edge| edge.target.node_id == stack.id)
        {
            let source = compiled
                .graph
                .nodes
                .iter()
                .find(|node| node.id == edge.source.node_id)
                .unwrap();
            assert_eq!(
                source.metadata["dsl_generator_choice"],
                stack.metadata["dsl_generator_choice"]
            );
        }
    }

    // A second model reads the transformed data too, not the raw input.
    let compiled = compile(json!([
        {"_or_": ["SNV", "MSC"]}, {"model": "Ridge"}, {"model": "Lasso"}
    ]));
    assert_eq!(
        survivors(&compiled),
        [["SNV", "Ridge", "Lasso"], ["MSC", "Ridge", "Lasso"]]
    );
}

/// The transforms before each model, for example `SNV > PCA > Ridge`.
fn model_paths(recipe: serde_json::Value) -> Vec<String> {
    let graph = compile(recipe).graph;
    let mut paths = graph
        .nodes
        .iter()
        .filter(|node| node.kind == NodeKind::Model)
        .map(|model| {
            let mut path = vec![operator(model)];
            let mut id = &model.id;
            while let Some(edge) = graph.edges.iter().find(|edge| &edge.target.node_id == id) {
                id = &edge.source.node_id;
                path.push(operator_of(&graph, id));
            }
            path.reverse();
            path.join(" > ")
        })
        .collect::<Vec<_>>();
    paths.sort();
    paths
}

/// The model is copied into each branch, whatever the steps in it.
#[test]
fn a_shared_model_follows_any_steps() {
    let ridge = json!({"model": "Ridge"});
    let target = json!({"y_processing": "Scale"});
    for steps in [
        json!(["SNV", target]),
        json!([{"exclude": "Outliers"}, "SNV"]),
        json!([{"concat_transform": ["PCA", "SG"]}]),
        json!([{"branch": [["PCA"], ["SG"]]}, {"merge": "features"}]),
        json!(["SNV", {"model": "PLS"}]),
    ] {
        let mut own = steps.clone();
        own.as_array_mut().unwrap().push(ridge.clone());
        let shared = json!([{"branch": {"a": steps, "b": ["MSC"]}}, ridge]);
        let written = json!([{"branch": {"a": own, "b": ["MSC", ridge]}}]);
        let kinds = |recipe| {
            let graph = compile(recipe).graph;
            let nodes = graph.nodes.iter();
            let nodes = nodes.map(|node| (operator(node), graph.edges.len()));
            nodes.collect::<Vec<_>>()
        };
        assert_eq!(kinds(shared), kinds(written));
    }
}

/// Version 0.12.1 ignored the first step: it fitted `Ridge` on the raw input. The expected fits
/// are the nested pipelines, one per pair of branches, as in `tests/integration/pipeline/
/// test_branch_nested.py` of nirs4all 1.10.0: "Multiple sequential branch steps create Cartesian
/// product" and `test_two_sequential_branches_cartesian_product`.
#[test]
fn consecutive_branch_steps_are_nested() {
    let ridge = json!({"model": "Ridge"});
    let nested = [
        "MSC > PCA > Ridge",
        "MSC > SG > Ridge",
        "SNV > PCA > Ridge",
        "SNV > SG > Ridge",
    ];
    for recipe in [
        json!([{"branch": [["SNV"], ["MSC"]]}, {"branch": [["PCA"], ["SG"]]}, ridge]),
        json!([{"branch": ["SNV", "MSC"]}, null, {"branch": [["PCA", ridge], ["SG", ridge]]}]),
        json!([{"branch": {"s": "SNV", "m": "MSC"}}, {"branch": {"p": ["PCA"], "g": ["SG"]}}, ridge]),
    ] {
        assert_eq!(model_paths(recipe), nested);
    }
    assert_eq!(
        model_paths(json!([
            {"branch": [["SNV"]]}, {"branch": [["PCA"], ["SG"]]}, {"branch": [["D1"], ["D2"]]}, ridge
        ])),
        [
            "SNV > PCA > D1 > Ridge",
            "SNV > PCA > D2 > Ridge",
            "SNV > SG > D1 > Ridge",
            "SNV > SG > D2 > Ridge"
        ]
    );
    // The merge joins the four nested branches, named after both steps.
    let compiled = compile(json!([
        {"branch": {"s": ["SNV"], "m": ["MSC"]}}, {"branch": {"p": ["PCA"], "g": ["SG"]}},
        {"merge": {"features": ["s_g"]}}, ridge
    ]));
    let join = compiled
        .graph
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::FeatureJoin)
        .unwrap();
    assert_eq!(inputs(&compiled.graph, &join.id), ["data SG"]);
    // Models end the first branches, so the second step reads the input of both.
    assert_eq!(
        model_paths(json!([{"branch": [["SNV", ridge]]}, {"branch": [["MSC", ridge]]}])),
        ["MSC > Ridge", "SNV > Ridge"]
    );
    // A copied search would choose separately in every copy.
    let error = parse(json!([
        {"branch": [["SNV"], ["MSC"]]}, {"branch": [[{"_or_": ["PCA", "SG"]}]]}, ridge
    ]))
    .unwrap_err()
    .to_string();
    assert!(error.contains("each copy would choose"), "{error}");
}

/// Each branch of a list can have a name, as those of an object.
#[test]
fn the_branches_of_a_list_can_have_names() {
    let stack = |branch: serde_json::Value| {
        let steps = json!([{"branch": branch}, {"merge": "predictions"}, {"model": "Ridge"}]);
        compile(steps).graph
    };
    let named = |key: &str| {
        json!([
            {key: "a", "steps": ["SNV", {"model": "PLS"}]},
            {key: "z", "steps": ["MSC", {"model": "Ridge"}]},
        ])
    };
    let mapping = json!({"a": ["SNV", {"model": "PLS"}], "z": ["MSC", {"model": "Ridge"}]});
    assert_eq!(stack(named("name")), stack(mapping));
    assert_eq!(stack(named("name")), stack(named("id")));
}

/// Version 0.12.1 chained the choices: `SNV > MSC`, and gave the model the raw input. The page
/// `user_guide/pipelines/branching.md` of nirs4all 1.10.0 says of `{"branch": {"_or_": [SNV(), MSC(),
/// FirstDerivative()]}}` before a model: "This expands to 3 branches".
#[test]
fn a_generated_branch_has_one_branch_per_choice() {
    let ridge = json!({"model": "Ridge"});
    assert_eq!(
        model_paths(json!([{"branch": {"_or_": ["SNV", "MSC"]}}, ridge])),
        ["MSC > Ridge", "SNV > Ridge"]
    );
    assert_eq!(
        model_paths(json!([{"branch": {"_or_": [["SNV", {"model": "PLS"}], ["MSC", ridge]]}}])),
        ["MSC > Ridge", "SNV > PLS"]
    );
    assert_eq!(
        model_paths(json!([{"branch": {"_or_": ["SNV", "MSC", "D1"], "pick": 2}}, ridge])),
        ["MSC > D1 > Ridge", "SNV > D1 > Ridge", "SNV > MSC > Ridge"]
    );
    assert_refused(
        json!([{"branch": {"_or_": ["SNV", "MSC"], "count": 1}}, ridge]),
        "pipeline[0].branch",
        "_or_",
        CompatDslRefusalReason::UnconsumedKey,
    );
    // Models that read the same data keep the graph of version 0.12.1.
    let compiled = compile(json!([{"branch": {"_or_": [ridge, {"model": "PLS"}]}}]));
    assert_eq!(
        compiled
            .graph
            .nodes
            .iter()
            .map(|node| node.id.as_str())
            .collect::<Vec<_>>(),
        ["model:compat.0", "model:compat.1"]
    );
    assert!(compiled.graph.edges.is_empty());
}

#[test]
fn feature_augmentation_gives_the_entering_columns_and_each_view() {
    let snv = json!({"class": "n4m:snv"});
    let views = json!([snv, null, [{"class": "n4m:sg"}, {"class": "n4m:msc"}]]);
    for action in [json!("extend"), json!("add"), json!("replace"), json!(null)] {
        let graph = compile(json!([
            {"class": "n4m:detrend"},
            {"feature_augmentation": views, "action": action},
            {"model": "Ridge"}
        ]))
        .graph;
        let join = graph
            .nodes
            .iter()
            .find(|node| node.kind == NodeKind::FeatureJoin)
            .unwrap();
        let sources = join
            .ports
            .inputs
            .iter()
            .map(|port| {
                let edge = graph.edges.iter().find(|edge| {
                    edge.target.node_id == join.id && edge.target.port_name == port.name
                });
                let source = &edge.unwrap().source.node_id;
                let node = graph.nodes.iter().find(|node| node.id == *source).unwrap();
                node.operator.clone().unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            sources,
            [
                json!({"class": "n4m:detrend"}),
                snv.clone(),
                json!({"class": "n4m:msc"})
            ]
        );
    }
    let one = parse(json!([{"feature_augmentation": snv}, {"model": "Ridge"}])).unwrap();
    let PipelineDslStep::ConcatTransform(one) = &one.steps[0] else {
        panic!("{:?}", one.steps[0]);
    };
    assert_eq!(one.branches.len(), 2);
    for step in [
        json!({"feature_augmentation": [null]}),
        json!({"feature_augmentation": [snv], "action": "extnd"}),
        json!({"feature_augmentation": {"_or_": [snv, {"class": "n4m:msc"}]}}),
    ] {
        assert!(parse(json!([step, {"model": "Ridge"}])).is_err(), "{step}");
    }
}

#[test]
fn concat_transform_reads_its_long_form_and_a_single_operator() {
    let (snv, msc) = (json!({"class": "n4m:snv"}), json!({"class": "n4m:msc"}));
    for (value, views) in [
        (json!([snv, msc]), 2),
        (json!({"operations": [snv, msc]}), 2),
        (json!({"left": snv, "right": msc}), 2),
        (snv.clone(), 1),
        (json!({"operations": [snv, msc], "name": "block"}), 2),
        // One that stands in another gives its columns there.
        (json!([snv, {"concat_transform": [msc, snv]}]), 3),
        (
            json!([{"concat_transform": {"operations": [msc, {"concat_transform": [snv, snv]}]}}]),
            3,
        ),
    ] {
        let spec = parse(json!([{"concat_transform": value}, {"model": "Ridge"}])).unwrap();
        let PipelineDslStep::ConcatTransform(step) = &spec.steps[0] else {
            panic!("{:?}", spec.steps[0]);
        };
        assert_eq!(step.branches.len(), views, "{value}");
        assert!(step.branches.iter().all(|branch| branch.steps.len() == 1));
    }
    let named = |step| {
        let spec = parse(json!([step, {"model": "Ridge"}])).unwrap();
        let PipelineDslStep::ConcatTransform(step) = &spec.steps[0] else {
            panic!("{:?}", spec.steps[0]);
        };
        step.metadata["dsl_name"].clone()
    };
    let long = json!({"concat_transform": {"operations": [snv, msc], "name": "block"}});
    assert_eq!(named(long), json!("block"));
    let beside = json!({"concat_transform": [snv, msc], "name": "block"});
    assert_eq!(named(beside), json!("block"));
    for (value, reason) in [
        (
            json!({"operations": [snv], "source_processing": "raw"}),
            "feature_augmentation",
        ),
        (
            json!([[snv, {"concat_transform": [msc]}]]),
            "or is one `concat_transform`",
        ),
    ] {
        let recipe = json!([{"concat_transform": value}, {"model": "Ridge"}]);
        let error = parse(recipe).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
    let unread = json!({"operations": [snv, msc], "operation": 1});
    let recipe = json!([{"concat_transform": unread}, {"model": "Ridge"}]);
    let (spec, warnings) = collect_compat_dsl_warnings(|| parse(recipe));
    assert!(spec.is_ok());
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(warnings[0][1], "operation");
}

#[test]
fn a_split_can_stand_between_a_tag_and_its_branch() {
    let recipe = |filter: serde_json::Value| {
        let steps = serde_json::json!([
            {"tag": filter},
            {"split": "sklearn.model_selection.KFold"},
            {"branch": {"by_tag": "flag", "steps": {"false": ["lib.A"], "true": ["lib.B"]}}},
            {"merge": "concat"},
            {"model": "lib.M"}
        ]);
        parse_pipeline_dsl_json(steps.to_string().as_bytes())
    };
    let filter = |name: &str| serde_json::json!({"class": "lib.F", "params": {"tag_name": name}});
    let spec = recipe(filter("flag")).unwrap();
    assert!(spec.split_invocation.is_some());
    assert!(matches!(spec.steps[0], PipelineDslStep::Tag(_)));
    assert!(matches!(spec.steps[1], PipelineDslStep::Branch(_)));
    // The other names of the step annotate the rows. The branch reads the one that it names.
    let named = recipe(json!({"flag": "lib.F", "far": "lib.G"})).unwrap();
    let operators = named.steps[..2].iter().map(|step| match step {
        PipelineDslStep::Tag(step) => step.operator.clone(),
        other => panic!("{other:?}"),
    });
    let operators = operators.collect::<Vec<_>>();
    assert_eq!(json!(operators), json!(["lib.G", "lib.F"]));
    let refused = recipe(filter("other")).unwrap_err().to_string();
    assert!(
        refused.contains("by_tag needs the step of its tag"),
        "{refused}"
    );
}

/// As `SpectralQualityFilter`, which is the name of the flag in 1.10 too.
#[test]
fn a_tag_without_a_name_has_the_one_of_its_class() {
    let recipe = |tag: serde_json::Value, name: &str| {
        let branch = json!({"by_tag": name, "steps": {"False": ["lib.A"], "True": ["lib.B"]}});
        let model = json!({"model": "lib.M"});
        parse(json!([{"tag": tag}, {"branch": branch}, {"merge": "concat"}, model]))
    };
    let quality = "n4m:filters.spectral_quality";
    let named = |filter: &serde_json::Value| recipe(json!({"flag": filter}), "flag").unwrap();
    for (filter, name) in [
        (json!(quality), "SpectralQualityFilter"),
        (json!(quality), "spectral_quality"),
        (
            json!({"class": "n4m:filters.y_outlier", "params": {"threshold": 2}}),
            "YOutlierFilter",
        ),
        (json!("python:lab.rules.Moist"), "Moist"),
    ] {
        assert_eq!(recipe(filter.clone(), name).unwrap(), named(&filter));
        // Beside another filter, which only annotates the rows.
        let several = recipe(json!(["lib.Other", filter]), name).unwrap();
        let named = recipe(json!({"other": "lib.Other", "flag": filter}), "flag").unwrap();
        assert_eq!(several.steps[1..], named.steps[1..]);
    }
    for (tag, name) in [
        (json!(quality), "YOutlierFilter"),
        // Nothing says which one the branch reads.
        (json!([quality, quality]), "SpectralQualityFilter"),
    ] {
        assert!(recipe(tag, name).is_err());
    }
}

#[test]
fn a_step_without_a_keyword_names_its_keys_and_the_keywords() {
    for (step, named) in [
        (
            serde_json::json!({"preprocesing": "lib.A"}),
            "`preprocesing`",
        ),
        (serde_json::json!({"name": "scaling"}), "`name`"),
        (serde_json::json!({"_comment": "text"}), "`_comment`"),
    ] {
        let steps = serde_json::json!([step, {"model": "lib.M"}]);
        let refused = parse_pipeline_dsl_json(steps.to_string().as_bytes());
        let refused = refused.unwrap_err().to_string();
        let start = format!("unknown step keyword {named} at pipeline[0]");
        assert!(refused.contains(&start), "{refused}");
        assert!(refused.contains("`y_processing`"), "{refused}");
        assert!(!refused.contains("missing field"), "{refused}");
    }
}

#[test]
fn a_list_under_preprocessing_is_a_chain_of_steps() {
    let ridge = json!({"model": "Ridge"});
    let named = parse(json!([{"preprocessing": ["SNV", "MSC"]}, ridge])).unwrap();
    assert_eq!(named, parse(json!([["SNV", "MSC"], ridge])).unwrap());
}

#[test]
fn each_filter_of_a_tag_is_a_step() {
    let filter = |name: &str| json!({"class": "lib.F", "params": {"level": name}});
    let tags = |tag: serde_json::Value| {
        let spec = parse(json!([{"tag": tag}, {"model": "Ridge"}])).unwrap();
        let tags = spec.steps.iter().filter_map(|step| match step {
            PipelineDslStep::Tag(step) => {
                let level = step.operator["params"]["level"].clone();
                Some((level, step.metadata.get("dsl_name").cloned()))
            }
            _ => None,
        });
        tags.collect::<Vec<_>>()
    };
    let (low, high) = (filter("low"), filter("high"));
    assert_eq!(tags(low.clone()), [(json!("low"), None)]);
    let listed = [(json!("low"), None), (json!("high"), None)];
    assert_eq!(tags(json!([low, high])), listed);
    let named = [
        (json!("low"), Some(json!("a"))),
        (json!("high"), Some(json!("b"))),
    ];
    assert_eq!(tags(json!({"a": low, "b": high})), named);
    assert_eq!(tags(json!({"a": low})), named[..1]);

    for (step, detail) in [
        (json!({"tag": []}), "`tag` needs at least one filter"),
        (
            json!({"tag": [low, high], "params": {"level": "x"}}),
            "`params` is for one filter, and `tag` has 2: write one step for each filter",
        ),
    ] {
        let refused = parse(json!([step, {"model": "Ridge"}])).unwrap_err();
        assert!(refused.to_string().contains(detail), "{refused}");
    }
}

#[test]
fn a_branch_position_after_groups_or_sources_reads_the_names_of_their_steps() {
    let branch_of = |branch: serde_json::Value| {
        let merge = json!({"merge": {"predictions": [{"branch": 1}]}});
        let mut steps = [json!({ "branch": branch }), merge];
        super::compat_helpers::name_merged_branch_positions(&mut steps);
        steps[1]["merge"]["predictions"][0]["branch"].clone()
    };
    let chains = json!({"nir": ["a"], "mir": ["b"]});
    assert_eq!(branch_of(chains.clone()), "mir");
    for groups in [json!({"by_source": true}), json!({"by_metadata": "site"})] {
        let mut groups = groups;
        groups["steps"] = chains.clone();
        assert_eq!(branch_of(groups.clone()), "mir");
        // One chain for all of them: the names come with the data.
        groups["steps"] = json!(["a"]);
        assert_eq!(branch_of(groups), 1);
    }
}
