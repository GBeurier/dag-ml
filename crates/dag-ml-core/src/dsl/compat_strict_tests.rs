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
        json!({"predictions": [0], "aggregate": "mean"}),
        json!({"mode": "predictions", "features": "all"}),
        json!({}),
    ] {
        assert!(parse(recipe(merge.clone())).is_err(), "{merge}");
    }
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
    let best = json!([{"branch": "choice0", "select": "best", "metric": "rmse"}]);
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
        json!([{"branch": "choice1", "select": {"top_k": 1}, "metric": "r2", "aggregate": "weighted_mean"}])
    );
    assert_refused(
        stack(json!({"merge": {"mode": "predictions", "on_missing": "warn"}})),
        "pipeline[1]",
        "on_missing",
        CompatDslRefusalReason::UnconsumedKey,
    );
    for (entry, key) in [
        (json!({"branch": 0, "proba": true}), "proba"),
        (json!({"branch": 0, "select": ["PLSRegression"]}), "select"),
        (json!({"branch": 0, "aggregate": "proba_mean"}), "aggregate"),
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
    // A branch without a model has no prediction to give.
    let error = compile_error(json!([branches(), {"merge": "predictions"}, {"model": "Lasso"}]));
    assert!(
        error.contains("`choice1` has features and no model"),
        "{error}"
    );
    // `all` needs branch features to read.
    let error = compile_error(json!([{"model": "Ridge"}, {"merge": "all"}, {"model": "Lasso"}]));
    assert!(error.contains("no branch features precede it"), "{error}");

    // A comment, a plain model name or a transform after the merge still read its output.
    let models = json!({"branch": [[{"model": "PLSRegression"}], [{"model": "Ridge"}]]});
    let stacked = ["prediction PLSRegression", "prediction Ridge"];
    for tail in [
        vec![json!({"model": "Lasso"})],
        vec![json!({"_comment": "stack"}), json!({"model": "Lasso"})],
        vec![json!("Lasso")],
    ] {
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
    for merge in [json!(true), json!("auto")] {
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
fn selections_follow_the_ordered_template() {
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
    // `arrange` wins over `pick`, and `then_pick` alone selects nothing.
    assert_eq!(models(json!({"pick": 2, "arrange": 2})), arranged);
    assert_eq!(models(json!({"then_pick": 2})), ["A", "B", "C"]);
    // The upper size stops at the number of options.
    assert_eq!(models(json!({"pick": [2, 5]})), ["AB", "AC", "BC", "ABC"]);
}

#[test]
fn ranges_give_the_values_of_the_ordered_template() {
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
    // No binary noise: 0.3 and not 0.30000000000000004.
    assert_eq!(
        range(json!({"_range_": [0.1, 1.0, 0.1]})),
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map(|v| json!(v))
    );
    let long = range(json!({"_range_": [0, 30, 0.1]}));
    assert_eq!(long.len(), 301);
    assert_eq!(long[300], json!(30.0));
    let log = |declaration: serde_json::Value| {
        single_sweep(json!([declaration, {"model": "Ridge"}]), "alpha")
    };
    assert_eq!(
        log(json!({"_log_range_": [0.001, 100, 6]})),
        [0.001, 0.01, 0.1, 1.0, 10.0, 100.0].map(|v| json!(v))
    );
    assert_eq!(
        log(json!({"_log_range_": [0.1, 10, 3]})),
        [0.1, 1.0, 10.0].map(|v| json!(v))
    );
}

#[test]
fn refuses_range_options_that_have_no_effect() {
    for (declaration, path, key) in [
        (
            json!({"_range_": {"from": 1, "to": 5, "count": 2}}),
            "pipeline[0]._range_",
            "count",
        ),
        (
            json!({"_range_": {"from": 1, "to": 5, "log": true}}),
            "pipeline[0]._range_",
            "log",
        ),
        (
            json!({"_range_": {"from": 1, "start": 2, "to": 5}}),
            "pipeline[0]._range_",
            "start",
        ),
        (
            json!({"_log_range_": {"from": 1, "to": 5, "step": 2}}),
            "pipeline[0]._log_range_",
            "step",
        ),
    ] {
        let refusal = refusal(json!([declaration, {"model": "Ridge"}]));
        assert_eq!((refusal.path.as_str(), refusal.key.as_str()), (path, key));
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
    // A zip stops at its shortest list.
    let rows = sweep(json!([
        {"_zip_": {"alpha": {"_or_": [1, 2, 3]}, "tol": [0.1, 0.2]}}, {"model": "Ridge"}
    ]));
    assert_eq!(rows, [row(json!(1), json!(0.1)), row(json!(2), json!(0.2))]);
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
fn refuses_a_step_keyword_beside_a_side_effect() {
    assert_refused(
        json!([{"sources": ["a", "b"], "model": "Ridge"}, {"model": "Lasso"}]),
        "pipeline[0]",
        "model",
        CompatDslRefusalReason::UnconsumedKey,
    );
    assert_refused(
        json!([{"split": "KFold", "n_splits": 3, "model": "Ridge"}, {"model": "Lasso"}]),
        "pipeline[0]",
        "model",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn refuses_branch_options_as_branch_names() {
    for name in [
        "by_metadata",
        "by_tag",
        "by_source",
        "by_filter",
        "parallel",
        "_or_",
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
fn refuses_two_tuning_declarations() {
    assert_refused(
        json!([{"model": "Ridge", "tuning": {"engine": "optuna"}, "finetune_params": {"engine": "optuna"}}]),
        "pipeline[0]",
        "finetune_params",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn tuning_options_reach_the_controller_or_are_refused() {
    let tuning = json!({"n_trials": 5, "sampler": "random", "seed": 42, "verbose": 0});
    let compiled = compile(json!([{"model": "Ridge", "finetune_params": tuning}]));
    let node = &compiled.graph.nodes[0];
    assert!(
        node.metadata.values().any(|value| value == &tuning),
        "{:?}",
        node.metadata
    );
    assert_refused(
        json!([{"model": "Ridge", "finetune_params": {"n_trials": 5, "pruner": "median"}}]),
        "pipeline[0].finetune_params",
        "pruner",
        CompatDslRefusalReason::UnconsumedKey,
    );
}

#[test]
fn concat_branches_contain_transforms_only() {
    let recipe = |kind: &str| {
        json!({"id": "concat", "steps": [
            {"kind": "concat_transform", "id": "concat:x", "branches": [
                {"id": "a", "steps": [{"kind": kind, "id": "transform:a", "operator": "SNV"}]},
                {"id": "b", "steps": [{"id": "transform:b", "operator": "MSC"}]}
            ]},
            {"kind": "model", "id": "model:a", "operator": "Ridge"}
        ]})
    };
    parse(recipe("transform")).unwrap();
    assert!(parse(recipe("model")).is_err());
}

#[test]
fn canonical_steps_refuse_unknown_keys() {
    let model = json!({"kind": "model", "id": "model:a", "operator": "Ridge"});
    parse(json!({"id": "strict", "steps": [model]})).unwrap();
    for key in ["typo", "seed"] {
        let mut step = model.clone();
        step[key] = json!([1, 2]);
        let unconsumed = CompatDslRefusalReason::UnconsumedKey;
        assert_refused(
            json!({"id": "strict", "steps": [step]}),
            "pipeline[0]",
            key,
            unconsumed,
        );
        let mut root = json!({"id": "strict", "steps": [model]});
        root[key] = json!(1);
        assert_refused(root, "$", key, unconsumed);
    }
    let mut sweep = model.clone();
    sweep["_range_"] = json!([1, 2]);
    assert!(parse(json!({"id": "strict", "steps": [sweep, model]})).is_err());
    let mut step = model;
    step["param_generators"] = json!([
        {"kind": "range", "param": "alpha", "start": 1, "stop": 3, "step": 1, "typo": 1}
    ]);
    assert!(parse(json!({"id": "strict", "steps": [step]})).is_err());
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
        fits(json!([branch, {"_comment": "per branch"}, ridge])),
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
