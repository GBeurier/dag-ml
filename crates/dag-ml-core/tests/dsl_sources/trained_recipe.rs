//! The recipe of a trained model, for what the toy operators do not run: the steps on each source
//! and on the target.

use super::*;

/// The steps of the recipe of variant `place`, whose search chose `values` for the steps of these
/// names, and the graph of this variant and of its recipe.
fn trained(
    recipe: Value,
    sources: &[&str],
    (place, values): (usize, &[(&str, &str, Value)]),
) -> (Value, [Vec<String>; 2]) {
    let mut manifests = manifests();
    let mut target = HostControllerSpec::new("controller:toy.target", "1", NodeKind::YTransform);
    target.operator_selectors = vec![OperatorSelector {
        refs: BTreeSet::from(["toy:root".to_string()]),
        ..OperatorSelector::default()
    }];
    let target = target.derive().unwrap();
    for model in &mut manifests {
        if model.operator_kind == NodeKind::Model {
            model.input_ports.extend(target.input_ports.clone());
        }
    }
    manifests.push(target);
    let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests.clone() {
        registry.register(manifest).unwrap();
    }
    let facts = facts(sources);
    let plan = |recipe: &DslTrainingRecipe| {
        let request = compile_training_request_with(recipe, &manifests, &facts, &mut |_| Ok(()))
            .unwrap_or_else(|error| panic!("{error} {}", json!(recipe)));
        let (graph, campaign) = (request.graph, request.campaign);
        build_execution_plan("plan:test", graph, campaign, &registry).unwrap()
    };
    let text = |plan: &ExecutionPlan| {
        let nodes = plan.graph_plan.graph.nodes.iter();
        let line = |node: &NodeSpec| {
            let read = node.metadata.get(DSL_SOURCES_METADATA_KEY);
            let params = &plan.node_plans[&node.id].params;
            format!("{:?} {} {}", node.kind, json!(read), json!(params))
        };
        nodes.map(line).collect::<Vec<_>>()
    };
    let mut whole = plan(&recipe);
    let head = format!("gen:sweep:c{place}:");
    let others = |node: &NodeSpec| {
        node.id.as_str().starts_with("gen:") && !node.id.as_str().starts_with(&head)
    };
    whole.graph_plan.graph.nodes.retain(|node| !others(node));
    for node in &whole.graph_plan.graph.nodes {
        for (name, param, value) in values {
            if node.metadata.get("dsl_name") == Some(&json!(name)) {
                let params = &mut whole.node_plans.get_mut(&node.id).unwrap().params;
                params.insert(param.to_string(), value.clone());
            }
        }
    }
    let own = recipe.of_trained_model(&whole, None).unwrap();
    let alone = plan(&own);
    assert_eq!(own.of_trained_model(&alone, None).unwrap(), own);
    let steps = own.signed_value().unwrap()["dsl"].clone();
    (steps, [text(&whole), text(&alone)])
}

fn recipe(steps: Value) -> Value {
    json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps})
}

/// Without a join, each source gives a model. The recipe of one of them reads its source alone.
#[test]
fn the_model_of_one_source_reads_this_source() {
    let chosen = json!({"merge": {"sources": ["mir"]}});
    for (steps, expected) in [
        (
            json!([{"branch": {"by_source": true, "steps": [SCALE, ridge()]}}]),
            json!([chosen, SCALE, ridge()]),
        ),
        (
            json!([SCALE, {"branch": {"by_source": true, "steps": {"nir": [ridge()], "mir": [SCALE, ridge()]}}}, {"merge": "auto"}]),
            json!([SCALE, chosen, SCALE, ridge()]),
        ),
        (
            json!([{"branch": {"by_source": true, "steps": [SCALE]}}, ridge()]),
            json!([chosen, SCALE, ridge()]),
        ),
    ] {
        let (own, _) = trained(recipe(steps), &["nir", "mir"], (1, &[]));
        assert_eq!(own, expected);
    }
    // Joined sources stay, and each one keeps its choice.
    let scales = json!({"_or_": [SCALE, null]});
    let joined =
        json!([{"branch": {"by_source": true, "steps": [scales]}}, {"merge": "concat"}, ridge()]);
    let steps = |place: usize| {
        let (own, [whole, alone]) = trained(recipe(joined.clone()), &["nir", "mir"], (place, &[]));
        assert_eq!(whole.len(), alone.len());
        own[0]["branch"]["steps"].clone()
    };
    assert_eq!(steps(0), json!([SCALE]));
    assert_eq!(steps(1), json!({"nir": [SCALE], "mir": [null]}));
    assert_eq!(steps(2), json!({"nir": [null], "mir": [SCALE]}));
    assert_eq!(steps(3), json!([null]));
}

/// A search also changes the steps before the model.
#[test]
fn a_chosen_value_reaches_the_steps_before_the_model() {
    let scale = |power: i64| json!({"name": "s", "transform": {"class": SCALE, "params": {"power": power}}});
    let root = |power: i64| json!({"name": "y", "y_processing": {"class": "toy:root"}, "params": {"power": power}});
    let bare = |power: i64| json!({"name": "b", "class": SCALE, "params": {"power": power}});
    let mut tuned = recipe(json!([scale(1), root(1), bare(1), ridge()]));
    tuned["tuning"] = json!({"sampler": "grid", "metric": "mae", "space": {
        "s.power": [1, 2], "y.power": [1, 3], "b.power": [1, 4]}});
    let chosen = [
        ("s", "power", json!(2)),
        ("y", "power", json!(3)),
        ("b", "power", json!(4)),
    ];
    let (own, [whole, alone]) = trained(tuned, &[], (0, &chosen));
    assert_eq!(own, json!([scale(2), root(3), bare(4), ridge()]));
    assert_eq!(whole, alone);
}
