//! Several sources in one feature set: the graph that a training recipe gives.

use dag_ml_core::*;
use serde_json::{json, Value};
use std::collections::BTreeSet;

fn fixture(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/fixtures/training/{name}")).unwrap()
}

/// The toy transform, model and splitter, with a tag, a join of features and one of predictions.
fn manifests() -> Vec<ControllerManifest> {
    let mut tag = HostControllerSpec::new("controller:toy.tag", "1", NodeKind::Tag);
    tag.operator_selectors = vec![OperatorSelector {
        refs: BTreeSet::from(["toy:tall".to_string()]),
        ..OperatorSelector::default()
    }];
    tag.added_capabilities.extend([
        ControllerCapability::Stateful,
        ControllerCapability::EmitsArtifacts,
    ]);
    let join = HostControllerSpec::new("controller:toy.join", "1", NodeKind::FeatureJoin);
    let fusion = HostControllerSpec::new("controller:toy.fusion", "1", NodeKind::PredictionJoin);
    let mut fusion = fusion.derive().unwrap();
    fusion.fit_scope = ControllerFitScope::Stateless;
    let mut all: Vec<ControllerManifest> =
        serde_json::from_str(&fixture("dsl_training_controllers.v1.json")).unwrap();
    all.extend([tag.derive().unwrap(), join.derive().unwrap(), fusion]);
    all
}

fn facts(sources: &[&str]) -> TrainingDataFacts {
    let mut facts = TrainingDataFacts::from_json(&fixture("dsl_training_data.v1.json")).unwrap();
    facts.joined_sources = sources.iter().map(|name| name.to_string()).collect();
    for (index, record) in facts.relations.records.iter_mut().enumerate() {
        let site = ["A", "B"][index % 2];
        record.metadata.insert("site".into(), json!(site));
    }
    facts.envelope.relation_fingerprint = Some(facts.relations.fingerprint().unwrap());
    facts.envelope.coordinator_relations = Some(facts.relations.clone());
    facts
}

fn compile_for(steps: Value, sources: &[&str]) -> Result<TrainingRequest> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let recipe = DslTrainingRecipe::from_json(&recipe.to_string())?;
    compile_training_request(&recipe, &manifests(), &facts(sources))
}

/// The nodes that read or join sources: their inputs and the source of each.
fn graph(steps: Value) -> Vec<String> {
    let request = compile_for(steps, &["nir", "mir"]).unwrap();
    let graph = &request.graph;
    let short = |id: &NodeId| {
        let id = id
            .as_str()
            .replace("compat.", "")
            .replace("transform:", "t");
        id.replace("__sources", "*")
    };
    let nodes = graph.nodes.iter().map(|node| {
        let inputs = node.ports.inputs.iter().map(|port| {
            let mut edges = graph.edges.iter();
            let edge = edges
                .find(|edge| edge.target.node_id == node.id && edge.target.port_name == port.name);
            edge.map_or("data".into(), |edge| short(&edge.source.node_id))
        });
        let inputs = inputs.collect::<Vec<_>>().join(" ");
        let sources = node.metadata.get(DSL_SOURCES_METADATA_KEY);
        let sources = sources.map(|names| {
            let names = names.as_array().unwrap().iter();
            names.map(|name| name.as_str().unwrap()).collect::<Vec<_>>()
        });
        let sources = sources.unwrap_or_default().join(" ");
        format!("{}({inputs})[{sources}]", short(&node.id))
    });
    nodes.collect()
}

fn refusal(steps: Value, sources: &[&str]) -> String {
    compile_for(steps, sources).unwrap_err().to_string()
}

fn ridge() -> Value {
    json!({"model": {"class": "toy:ridge", "params": {"alpha": 0.5}}})
}

const SCALE: &str = "toy:scale";

#[test]
fn a_step_reads_each_source_alone_until_the_model() {
    let nodes = graph(json!([SCALE, SCALE, ridge()]));
    assert_eq!(
        nodes,
        [
            "t0__nir(data)[nir]",
            "t1__nir(t0__nir)[nir]",
            "t0__mir(data)[mir]",
            "t1__mir(t0__mir)[mir]",
            "t0*(t1__nir t1__mir)[nir mir]",
            "model:2(t0*)[]",
        ]
    );
    // Every spelling of a branch by source with one list gives the same steps.
    let step = json!({"branch": {"by_source": true, "steps": [SCALE, SCALE]}});
    for merge in [
        json!({"merge": "features"}),
        json!({"merge": "concat"}),
        json!({"merge": "sources"}),
        json!({"merge": "auto"}),
        json!({"merge": true}),
        json!({"merge": {"sources": "concat"}}),
        json!({"merge": {"sources": {"strategy": "concat", "sources": ["nir", "mir"]}}}),
        json!({"merge_sources": "concat"}),
    ] {
        let written = graph(json!([step, merge, ridge()]));
        assert_eq!(written[..5], nodes[..5], "{merge}");
    }
}

#[test]
fn a_merge_joins_the_sources_before_the_next_step() {
    let joined = ["t1(data)[]", "model:1(t1)[]"];
    let merge = json!({"merge": {"sources": "concat"}});
    let nodes = graph(json!([merge, SCALE, {"id": "model:1", "model": "toy:ridge"}]));
    assert_eq!(nodes, joined);
    let nodes = graph(json!([SCALE, {"merge_sources": "concat"}, SCALE, ridge()]));
    assert_eq!(nodes[2], "t0*(t0__nir t0__mir)[nir mir]");
    assert_eq!(nodes[3], "t2(t0*)[]");
}

#[test]
fn a_named_branch_by_source_follows_the_order_of_the_dataset() {
    let steps = |lists: Value| json!([SCALE, {"branch": {"by_source": true, "steps": lists}}, {"merge": "concat"}, ridge()]);
    let nodes = graph(steps(json!({"mir": [SCALE], "nir": []})));
    assert_eq!(
        nodes[..5],
        [
            "t0__nir(data)[nir]",
            "t0__mir(data)[mir]",
            "t0*(t0__nir t0__mir)[nir mir]",
            "t1__mir(t0*)[mir]",
            "t1*(t0* t1__mir)[nir mir]",
        ]
    );
    let detail = refusal(steps(json!({"mir": [], "nri": []})), &["nir", "mir"]);
    assert!(
        detail.contains(r#"without steps: ["nir"]; without source: ["nri"]"#),
        "{detail}"
    );
    // Lists without a step leave the sources as they are.
    let nodes = graph(json!([
        {"branch": {"by_source": true, "steps": {"mir": [], "nir": []}}}, {"merge": "concat"},
        {"id": "model:1", "model": "toy:ridge"}
    ]));
    assert_eq!(nodes, ["model:1(data)[]"]);
}

#[test]
fn views_stay_inside_their_source() {
    let nodes = graph(json!([{"feature_augmentation": [SCALE]}, ridge()]));
    let join = &nodes[2];
    assert!(
        join.ends_with("*(data t0__nir data t0__mir)[nir nir mir mir]"),
        "{join}"
    );
}

#[test]
fn a_plain_branch_applies_its_steps_to_each_source() {
    let nodes = graph(json!([
        {"branch": [[SCALE], [SCALE, SCALE]]}, {"merge": "features"}, SCALE, ridge()
    ]));
    assert_eq!(nodes[2], "t0*(t0__nir t0__mir)[nir mir]");
    assert_eq!(nodes[7], "t1*(t2__nir t2__mir)[nir mir]");
    assert_eq!(nodes[8], "merge:3(t0* t1*)[]");
    assert_eq!(nodes[9], "t4(merge:3)[]");
}

/// The rows of a group go through the steps of each source, with their view.
#[test]
fn a_branch_of_rows_applies_its_steps_to_each_source() {
    let branches = [
        json!({"by_metadata": "site", "steps": [SCALE]}),
        json!({"by_filter": "toy:tall", "steps": {"passing": [SCALE], "failing": [SCALE]}}),
    ];
    for branch in branches {
        let steps = json!([{"branch": branch}, {"merge": "concat"}, ridge()]);
        let request = compile_for(steps, &["nir", "mir"]).unwrap();
        let viewed = request.graph.nodes.iter();
        let viewed = viewed.filter(|node| node.metadata.contains_key("dsl_branch_view_plan"));
        let viewed = viewed.map(|node| node.metadata[DSL_SOURCES_METADATA_KEY].clone());
        let group = [json!(["nir"]), json!(["mir"]), json!(["nir", "mir"])];
        assert_eq!(viewed.collect::<Vec<_>>(), [group.clone(), group].concat());
    }
}

#[test]
fn a_model_on_each_source_ends_in_a_mean_or_a_stack() {
    let branch = json!({"branch": {"by_source": true, "steps": [SCALE, ridge()]}});
    let nodes = graph(json!([branch, {"merge": "mean"}]));
    assert_eq!(
        nodes,
        [
            "t0__nir(data)[nir]",
            "model:1__nir(t0__nir)[nir]",
            "t0__mir(data)[mir]",
            "model:1__mir(t0__mir)[mir]",
            "merge:2(model:1__nir model:1__mir)[]",
        ]
    );
    let stack = json!([branch, {"merge": "predictions"}, {"model": "toy:stack_mean"}]);
    let nodes = graph(stack);
    assert!(
        nodes[4].contains("(model:1__nir model:1__mir data)"),
        "{nodes:?}"
    );
    // A model that reads its source without a step.
    let bare = json!({"branch": {"by_source": true, "steps": [ridge()]}});
    assert_eq!(
        graph(json!([bare, {"merge": "mean"}]))[0],
        "model:0__nir(data)[nir]"
    );
    for merge in [json!({"merge": "concat"}), json!(SCALE)] {
        let detail = refusal(json!([branch, merge]), &["nir", "mir"]);
        assert!(detail.contains("For one model on each source"), "{detail}");
    }
}

/// With one source there is nothing to join, and the request is the one of the plain steps.
#[test]
fn one_source_runs_the_plain_steps() {
    let compile = |steps| compile_for(steps, &[]).unwrap().graph;
    let model = json!({"id": "model:m", "model": "toy:ridge"});
    let plain = compile(json!([SCALE, model]));
    assert!(plain
        .nodes
        .iter()
        .all(|node| !node.metadata.contains_key(DSL_SOURCES_METADATA_KEY)));
    let branch = json!({"branch": {"by_source": true, "steps": [SCALE]}});
    assert_eq!(compile(json!([branch, {"merge": "concat"}, model])), plain);
    assert_eq!(
        compile(json!([SCALE, {"merge_sources": "concat"}, model])),
        plain
    );
    let mean = json!({"branch": {"by_source": true, "steps": [SCALE, model]}});
    assert_eq!(compile(json!([mean, {"merge": "mean"}])), plain);
}

#[test]
fn a_branch_by_source_refuses_what_it_cannot_join() {
    let branch = json!({"branch": {"by_source": true, "steps": [SCALE]}});
    let sources = &["nir", "mir"];
    let after = refusal(
        json!([{"merge_sources": "concat"}, branch, {"merge": "concat"}, ridge()]),
        sources,
    );
    assert!(after.contains("put the branch before the merge"), "{after}");
    let part = json!({"merge": {"sources": {"sources": ["nir"]}}});
    let part = refusal(json!([SCALE, part, ridge()]), sources);
    assert!(
        part.contains("a merge of sources joins every source"),
        "{part}"
    );
    let stack = refusal(
        json!([SCALE, {"merge": {"sources": "stack"}}, ridge()]),
        sources,
    );
    assert!(
        stack.contains("a merge of sources joins every source"),
        "{stack}"
    );
    let tag = json!({"branch": {"by_source": true, "steps": [{"tag": "toy:tall"}, SCALE]}});
    let tag = refusal(json!([tag, {"merge": "concat"}, ridge()]), sources);
    assert!(tag.contains("put this step before the branch"), "{tag}");
    let mut one = facts(&[]);
    one.joined_sources = vec!["nir".into()];
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [ridge()]});
    let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
    let detail = compile_training_request(&recipe, &manifests(), &one).unwrap_err();
    assert!(detail.to_string().contains("two or more different names"));
}

#[test]
fn the_host_applies_the_repetition_step() {
    let step = json!({"rep_to_sources": {"column": "leaf", "on_unequal": "drop"}});
    let split = json!({"split": "toy:kfold", "params": {"n_splits": 3}});
    let compile = |steps: Value, applied: Option<&Value>| {
        let mut facts = facts(&["rep_0", "rep_1"]);
        facts.repetition_step = applied.cloned();
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": steps}});
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string())?;
        compile_training_request(&recipe, &manifests(), &facts)
    };
    let refused = |steps: Value, applied: Option<&Value>, text: &str| {
        let error = compile(steps, applied).unwrap_err().to_string();
        assert!(error.contains(text), "{error}");
    };
    // The step is not a node. The next ones read each repetition alone.
    let with = compile(json!([step, SCALE, ridge()]), Some(&step)).unwrap();
    let without = compile(json!([SCALE, ridge()]), None).unwrap();
    let nodes = |request: &TrainingRequest| {
        let nodes = request.graph.nodes.iter();
        nodes.map(|node| node.ports.clone()).collect::<Vec<_>>()
    };
    assert_eq!(nodes(&with), nodes(&without));
    if let Err(error) = compile(json!([split, step, ridge()]), Some(&step)) {
        assert!(!error.to_string().contains("rep_to_sources"), "{error}");
    }

    let applied = "the data facts must name it, and a generator cannot hold it";
    refused(json!([step, ridge()]), None, applied);
    refused(json!([ridge()]), Some(&step), applied);
    let first = "must be the first step, or stand just after the split";
    refused(json!([SCALE, step, ridge()]), Some(&step), first);
    refused(json!([{"_or_": [step, SCALE]}, ridge()]), None, applied);
    let twice = json!([step, {"rep_to_pp": "leaf"}, ridge()]);
    refused(
        twice,
        Some(&step),
        "a recipe puts the repetitions side by side once",
    );

    let found =
        |recipe: Value| repetition_step(&recipe).map(|(key, options)| (key, options.clone()));
    let pp = Some(("rep_to_pp", json!(true)));
    assert_eq!(found(json!({"steps": [split, {"rep_to_pp": true}]})), pp);
    assert_eq!(found(json!([ridge()])), None);
}

#[test]
fn a_recipe_says_what_a_missing_source_gives() {
    let merge = |policy: &str| json!({"merge": {"sources": {"strategy": "concat", "missing_source_policy": policy}}});
    let branch = json!({"branch": {"by_source": true, "steps": [SCALE], "missing_source_policy": "zero_with_indicator"}});
    let join = json!({"merge": "concat"});
    let compile = |steps: &Value, presence: bool| {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
        let mut facts = facts(&["nir", "mir"]);
        facts.presence_columns = presence;
        let needs = recipe.host_needs().unwrap().fills_missing_sources;
        (
            needs,
            compile_training_request(&recipe, &manifests(), &facts),
        )
    };
    let plain = compile_for(json!([SCALE, ridge()]), &["nir", "mir"]).unwrap();
    for steps in [
        json!([SCALE, merge("zero_with_indicator"), ridge()]),
        json!([branch, join, ridge()]),
    ] {
        let (needs, request) = compile(&steps, true);
        assert!(needs);
        assert_eq!(request.unwrap().graph.nodes.len(), plain.graph.nodes.len());
        let error = compile(&steps, false).1.unwrap_err().to_string();
        assert!(error.contains("presence_columns"), "{error}");
    }
    let (needs, request) = compile(&json!([SCALE, merge("error"), ridge()]), false);
    assert!(!needs && request.is_ok());
    let error = refusal(json!([merge("mean"), ridge()]), &["nir", "mir"]);
    assert!(error.contains(r#""mean" is not `error`"#), "{error}");
    let both = json!([branch, merge("error"), ridge()]);
    let error = refusal(both, &["nir", "mir"]);
    assert!(error.contains("keep one of them"), "{error}");
}
