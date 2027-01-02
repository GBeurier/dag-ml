//! Several sources in one feature set: the graph that a training recipe gives.

use dag_ml_core::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[path = "dsl_sources/columns.rs"]
mod columns;
#[path = "dsl_sources/trained_recipe.rs"]
mod trained_recipe;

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
    graph_for(steps, &["nir", "mir"])
}

fn graph_for(steps: Value, sources: &[&str]) -> Vec<String> {
    let request = compile_for(steps, sources).unwrap();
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

/// The steps before and after the merge read the chosen sources alone, in the written order.
#[test]
fn a_merge_chooses_and_stacks_the_sources() {
    let merge = |sources: Value| json!({"merge": {"sources": sources}});
    let nodes = graph(json!([SCALE, merge(json!(["mir"])), SCALE, ridge()]));
    assert!(nodes[0].ends_with("(data)[mir]"), "{nodes:?}");
    assert!(!nodes.concat().contains("nir"), "{nodes:?}");
    let steps = json!({"nir": [SCALE], "mir": [SCALE]});
    let branch = json!({"branch": {"by_source": true, "steps": steps}});
    let turned = merge(json!({"strategy": "stack", "sources": ["mir", 0], "output_name": "pair"}));
    let request = compile_for(json!([branch, turned, ridge()]), &["nir", "mir"]).unwrap();
    let mut nodes = request.graph.nodes.iter();
    let join = nodes.find(|node| node.metadata.contains_key(DSL_STACK_METADATA_KEY));
    let join = &join.unwrap().metadata;
    assert_eq!(join[DSL_STACK_METADATA_KEY], json!(["pair"]));
    assert_eq!(join[DSL_SOURCES_METADATA_KEY], json!(["mir", "nir"]));
}

/// A source counts as read unless every way from it to a result ends before.
#[test]
fn a_result_reads_the_sources_that_reach_it() {
    let read = |steps: Value, own: Option<Value>| {
        let mut graph = compile_for(steps, &["nir", "mir"]).unwrap().graph;
        // The owner of an operator can name its sources.
        let model = graph.nodes.iter_mut().rfind(|n| n.kind == NodeKind::Model);
        let params = &mut model.unwrap().params;
        params.extend(own.map(|own| (OPERATOR_SOURCES_PARAM.to_string(), own)));
        let sources = ["nir", "mir"].map(String::from);
        let read = sources_read(&graph, &sources).into_iter();
        read.map(str::to_owned).collect::<Vec<_>>()
    };
    let views = json!({"feature_augmentation": [SCALE]});
    let replaced = json!({"feature_augmentation": [SCALE, SCALE], "action": "replace"});
    let beside = json!({"concat_transform": [SCALE, SCALE]});
    let merge = |sources: Value| json!({"merge": {"sources": sources}});
    let (one, all) = (merge(json!(["nir"])), merge(json!("concat")));
    let apart =
        json!({"branch": {"by_source": true, "steps": {"nir": [ridge()], "mir": [ridge()]}}});
    let of_nir = json!({"merge": {"predictions": [{"branch": "nir"}]}});
    let tag = json!({"tag": {"tall": "toy:tall"}});
    let own = || Some(json!(["nir"]));
    for (steps, named) in [
        (json!([one, ridge()]), None),
        (json!([views, SCALE, one, ridge()]), None),
        (json!([views, apart, of_nir, ridge()]), None),
        (json!([ridge()]), own()),
        (json!([views, SCALE, ridge()]), own()),
    ] {
        assert_eq!(read(steps.clone(), named), ["nir"], "{steps}");
    }
    for (steps, named) in [
        (json!([ridge()]), None),
        (json!([views, ridge()]), None),
        (json!([views, apart, {"merge": "mean"}]), None),
        (
            json!([views, apart, {"merge": "predictions"}, ridge()]),
            None,
        ),
        // The views of the joined columns are of both, whatever their names are.
        (json!([all, replaced, beside, SCALE, ridge()]), None),
        (json!([all, replaced, beside, SCALE, ridge()]), own()),
        // The scaler reads the joined columns, and the tag those of every source.
        (json!([all, SCALE, ridge()]), own()),
        (json!([tag, one, ridge()]), None),
        (json!([tag, ridge()]), own()),
    ] {
        assert_eq!(read(steps.clone(), named), ["mir", "nir"], "{steps}");
    }
}

/// The name of a source can begin with another one and a slash, as the name of a view does.
#[test]
fn a_source_with_a_slash_in_its_name_is_no_other_one() {
    let names = ["a/z", "a"];
    let views = json!({"feature_augmentation": [SCALE]});
    for name in names {
        let one = json!({"merge": {"sources": [name]}});
        let graph = compile_for(json!([views, one, ridge()]), &names);
        let read = sources_read(&graph.unwrap().graph, &names.map(String::from)).len();
        assert_eq!(read, 1, "{name}");
        let mut graph = compile_for(json!([ridge()]), &names).unwrap().graph;
        let model = graph.nodes.iter_mut().rfind(|n| n.kind == NodeKind::Model);
        let own = (OPERATOR_SOURCES_PARAM.to_string(), json!([name]));
        model.unwrap().params.extend([own]);
        let sources = names.map(String::from);
        assert_eq!(sources_read(&graph, &sources), BTreeSet::from([name]));
    }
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
        join.ends_with("*(data t0__nir.view0 data t0__mir.view0)[nir nir mir mir]"),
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
/// Each branch transforms the two sources and joins them for its own copy of the model.
#[test]
fn a_model_after_a_plain_branch_reads_every_source() {
    let branch = json!({"branch": {"a": [SCALE], "b": [SCALE, SCALE]}});
    let written = json!([{"branch": {"a": [SCALE, ridge()], "b": [SCALE, SCALE, ridge()]}}]);
    let nodes = |steps| {
        let nodes = graph(steps).into_iter();
        let nodes = nodes.map(|node| node.split_once('(').unwrap().1.to_string());
        nodes.collect::<Vec<_>>()
    };
    let shared = nodes(json!([branch, ridge()]));
    assert_eq!(shared.len(), nodes(written).len());
    let joins = shared.iter().filter(|node| node.ends_with("[nir mir]"));
    assert_eq!(joins.count(), 2, "{shared:?}");
}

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
}

/// The joined views: one entry for each chain of steps, in the order of the columns.
fn views(steps: Value, sources: &[&str]) -> Vec<String> {
    let request = compile_for(steps, sources).unwrap();
    let nodes = &request.graph.nodes;
    let model = nodes
        .iter()
        .find(|node| node.kind == NodeKind::Model)
        .unwrap();
    chains(&request.graph, &model.id)
}

/// The steps behind an input, with the place of each view inside the joins.
fn chains(graph: &GraphSpec, target: &NodeId) -> Vec<String> {
    let node = graph.nodes.iter().find(|node| node.id == *target).unwrap();
    let names = |key: &str| -> Vec<String> {
        let names = node.metadata.get(key).cloned().unwrap_or(json!([]));
        serde_json::from_value(names).unwrap()
    };
    let read = names(DSL_SOURCES_METADATA_KEY);
    let mut found = Vec::new();
    let data = node.ports.inputs.iter();
    let data = data.filter(|port| port.kind == PortKind::Data);
    for (at, port) in data.enumerate() {
        let edge = graph
            .edges
            .iter()
            .find(|edge| edge.target.node_id == node.id && edge.target.port_name == port.name);
        let Some(edge) = edge else {
            found.push(String::new());
            continue;
        };
        let source = &edge.source.node_id;
        let from = graph.nodes.iter().find(|node| node.id == *source).unwrap();
        let all = chains(graph, source);
        // A tag passes the columns on.
        let from = match from.kind {
            NodeKind::Tag => {
                let edge = graph
                    .edges
                    .iter()
                    .find(|edge| edge.target.node_id == from.id);
                let before = &edge.unwrap().source.node_id;
                graph.nodes.iter().find(|node| node.id == *before).unwrap()
            }
            _ => from,
        };
        let blocks = from.metadata.get(DSL_VIEWS_METADATA_KEY);
        let blocks = blocks.or(from.metadata.get(DSL_SOURCES_METADATA_KEY));
        let all = match (blocks, read.get(at)) {
            (Some(blocks), Some(name)) if from.kind == NodeKind::FeatureJoin => {
                let blocks: Vec<String> = serde_json::from_value(blocks.clone()).unwrap();
                let kept = blocks.iter().zip(all).filter(|(block, _)| *block == name);
                kept.map(|(_, columns)| columns).collect()
            }
            _ => all,
        };
        found.extend(all);
    }
    if node.kind == NodeKind::Transform {
        let step = node.params["k"].to_string();
        let joined = found.join("|");
        return vec![format!("{joined}>{step}")];
    }
    found
}

/// The next steps change each view alone, with a state for each. `add` applies each operator
/// to every view, `extend` to the first one, and `replace` drops the earlier views.
#[test]
fn the_steps_after_new_views_read_each_view_alone() {
    let step = |k: u64| json!({"class": SCALE, "params": {"k": k}});
    let of = |action: Value| {
        let views_of =
            |ks: [u64; 2]| json!({"feature_augmentation": ks.map(step), "action": action});
        let once = json!([step(0), views_of([1, 2]), step(3), ridge()]);
        let twice = json!([
            views_of([1, 2]),
            step(3),
            views_of([4, 1]),
            step(5),
            ridge()
        ]);
        [views(once, &[]), views(twice, &[])]
    };
    let once = [">0>3", ">0>1>3", ">0>2>3"];
    for action in [json!("add"), json!(null)] {
        let [first, second] = of(action);
        assert_eq!(first, once);
        assert_eq!(
            second,
            [
                ">3>5", ">1>3>5", ">2>3>5", ">3>4>5", ">1>3>4>5", ">2>3>4>5", ">3>1>5", ">1>3>1>5",
                ">2>3>1>5"
            ]
        );
    }
    let [first, second] = of(json!("extend"));
    assert_eq!(first, once);
    assert_eq!(second, [">3>5", ">1>3>5", ">2>3>5", ">3>4>5", ">3>1>5"]);
    let [first, second] = of(json!("replace"));
    assert_eq!(first, [">0>1>3", ">0>2>3"]);
    assert_eq!(second, [">1>3>4>5", ">2>3>4>5", ">1>3>1>5", ">2>3>1>5"]);
    // A view without an operator keeps them.
    let kept = json!([{"feature_augmentation": [null, step(1)], "action": "replace"}, ridge()]);
    assert_eq!(views(kept, &[]), ["", ">1"]);
    // One view is the input of the next steps, of another list of views, and of a source list.
    let only = json!({"feature_augmentation": [step(1)], "action": "replace"});
    let twice = json!([only, step(2), {"feature_augmentation": [step(3)]}, step(4), ridge()]);
    assert_eq!(views(twice, &[]), [">1>2>4", ">1>2>3>4"]);
    let list =
        json!({"branch": {"by_source": true, "steps": {"nir": [only, step(2)], "mir": [step(3)]}}});
    assert_eq!(
        views(json!([list, {"merge": "concat"}, ridge()]), &["nir", "mir"]),
        [">1>2", ">3"]
    );
    // `extend` adds no view twice.
    let again = json!([{"feature_augmentation": [step(1)], "action": "extend"},
        {"feature_augmentation": [step(1), step(2), step(2)], "action": "extend"}, ridge()]);
    assert_eq!(views(again, &[]), ["", ">1", ">2"]);
}

#[test]
fn views_stay_apart_through_the_other_steps() {
    let step = |k: u64| json!({"class": SCALE, "params": {"k": k}});
    let new = json!({"feature_augmentation": [step(1)]});
    // A `concat_transform` works on each view, and the next step reads its columns as one.
    let steps = json!([new, {"concat_transform": [step(2), step(3)]}, step(4), ridge()]);
    assert_eq!(views(steps, &[]), [">2|>3>4", ">1>2|>1>3>4"]);
    let tagged = json!([new, {"tag": "toy:tall"}, step(2), ridge()]);
    assert_eq!(views(tagged, &[]), [">2", ">1>2"]);
    let branch =
        json!([new, {"branch": [[step(2)], [step(3)]]}, {"merge": "features"}, step(4), ridge()]);
    assert_eq!(views(branch, &[]), [">2|>1>2|>3|>1>3>4"]);
    // The views of each source stay beside it.
    let sources = json!([new, step(2), ridge()]);
    assert_eq!(
        views(sources, &["nir", "mir"]),
        [">2", ">1>2", ">2", ">1>2"]
    );
    let nodes = graph(json!([new, step(2), ridge()]));
    let join = nodes.iter().find(|node| node.contains('*')).unwrap();
    assert!(join.ends_with("[nir nir mir mir]"), "{nodes:?}");
    // A list of a branch by source can make views too.
    let list =
        json!({"branch": {"by_source": true, "steps": {"nir": [new, step(2)], "mir": [step(3)]}}});
    let joined = json!([list, {"merge": "concat"}, ridge()]);
    assert_eq!(views(joined, &["nir", "mir"]), [">2", ">1>2", ">3"]);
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

/// Each source with its model is one candidate, which reads this source alone. The choices of one
/// source do not repeat the models of the other.
#[test]
fn a_model_on_each_source_is_a_candidate() {
    let sources = &["nir", "mir"];
    let same = json!({"branch": {"by_source": true, "steps": [SCALE, ridge()]}});
    let candidates = |steps: Value| {
        let request = compile_for(steps, sources).unwrap();
        let count = &request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY]["total_count"];
        assert_eq!(count.as_u64().unwrap() as usize, {
            let nodes = request.graph.nodes.iter();
            nodes.filter(|node| node.kind == NodeKind::Model).count()
        });
        let nodes = request.graph.nodes.iter();
        let read = nodes.map(|node| {
            let read = node.metadata[DSL_SOURCES_METADATA_KEY][0].as_str().unwrap();
            assert_eq!(node.metadata["dsl_branch"], json!(read));
            (node.kind.clone(), read.to_owned())
        });
        read.collect::<Vec<_>>()
    };
    let (transform, model) = (NodeKind::Transform, NodeKind::Model);
    let one = |name: &str| {
        [
            (transform.clone(), name.into()),
            (model.clone(), name.into()),
        ]
    };
    let both = [one("nir"), one("mir")].concat();
    assert_eq!(candidates(json!([same])), both);
    for merge in [json!("auto"), json!(true), json!({"sources": "concat"})] {
        assert_eq!(candidates(json!([same, {"merge": merge}])), both);
    }
    // One model after the branch is the model of each source.
    let steps = json!({"branch": {"by_source": true, "steps": [SCALE]}});
    assert_eq!(candidates(json!([steps, ridge()])), both);
    let steps = json!({"branch": {"by_source": true, "steps": {"mir": [SCALE], "nir": [SCALE]}}});
    assert_eq!(candidates(json!([steps, ridge()])), both);

    let model = |alpha: f64| json!({"model": {"class": "toy:ridge", "params": {"alpha": alpha}}});
    let choice = json!({"_or_": [model(0.1), model(0.2), model(0.3)]});
    let bare = json!({"_or_": [[SCALE, SCALE], SCALE]});
    let steps = json!({"nir": [choice], "mir": [bare, choice]});
    let found = candidates(json!([{"branch": {"by_source": true, "steps": steps}}]));
    let count = |name: &str| {
        let models = found.iter();
        models
            .filter(|(kind, read)| *kind == NodeKind::Model && read == name)
            .count()
    };
    assert_eq!((count("nir"), count("mir")), (3, 6));

    let first = json!({"branch": {"by_source": true, "steps": {"nir": [ridge()], "mir": [SCALE]}}});
    let error = refusal(json!([first]), sources);
    assert!(error.contains("a model in some of its lists"), "{error}");
    let error = refusal(json!([same, {"merge": "concat"}, ridge()]), sources);
    assert!(error.contains("each source has its model"), "{error}");
    // With one source, its steps are those of the recipe.
    let one = |steps: Value| compile_for(steps, &[]).unwrap().graph;
    let plain = one(json!([SCALE, ridge()]));
    assert_eq!(one(json!([same])), plain);
    assert_eq!(one(json!([same, {"merge": "auto"}])), plain);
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
    for (merge, reason) in [
        (json!(["nir", "raman"]), "`nir`, `mir`"),
        (json!([]), "the list of sources is empty"),
        (
            json!([0, "nir"]),
            "\"nir\" is no source of the dataset, or is there twice",
        ),
        (json!("average"), "write \"concat\""),
        (json!({"weights": {"nir": 2}}), "has no weights"),
        (
            json!({"strategy": "stack", "on_incompatible": "pad"}),
            "have no stack",
        ),
        (
            json!({"strategy": "stack", "sources": ["nir"]}),
            "needs two sources",
        ),
    ] {
        let refused = refusal(
            json!([SCALE, {"merge": {"sources": merge}}, ridge()]),
            sources,
        );
        assert!(refused.contains(reason), "{refused}");
    }
    let tag = json!({"branch": {"by_source": true, "steps": [{"tag": "toy:tall"}, SCALE]}});
    let tag = refusal(json!([tag, {"merge": "concat"}, ridge()]), sources);
    assert!(tag.contains("Put this step before the branch"), "{tag}");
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

/// Each first model of a stack is marked with its source, and the graph signs the samples of each
/// source. The mean of the models has no place for a missing prediction.
#[test]
fn a_stack_signs_the_samples_that_each_source_lacks() {
    let compile = |after: Value, steps: Value| {
        let branch = json!({"branch": {"by_source": true, "steps": steps, "missing_source_policy": "zero_with_indicator"}});
        let mut all = vec![branch];
        all.extend(after.as_array().unwrap().iter().cloned());
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": all});
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
        let mut facts = facts(&["nir", "mir"]);
        facts.presence_columns = true;
        let lacking = facts.relations.records[1].sample_id.clone();
        facts.absent_samples = [("mir".to_string(), [lacking].into())].into();
        compile_training_request(&recipe, &manifests(), &facts)
    };
    let each = json!({"nir": [SCALE, ridge()], "mir": [ridge()]});
    let stack = json!([{"merge": "predictions"}, ridge()]);
    let graph = compile(stack.clone(), each.clone()).unwrap().graph;
    let presence = &graph.metadata["prediction_availability"]["source_presence"];
    assert_eq!(presence["mir"][0], json!(true));
    assert_eq!(presence["mir"][1], json!(false));
    assert!(presence["nir"]
        .as_array()
        .unwrap()
        .iter()
        .all(|has| has == true));
    let marks = |key: &str| {
        let marks = graph.nodes.iter().filter_map(|node| node.metadata.get(key));
        marks.cloned().collect::<Vec<_>>()
    };
    let mut sources = marks("prediction_availability_source");
    sources.sort_by_key(|name| name.to_string());
    assert_eq!(sources, [json!("mir"), json!("nir")]);
    assert_eq!(marks("prediction_availability_meta"), [json!(true)]);

    let mean = compile(json!([{"merge": "mean"}]), each).unwrap().graph;
    assert!(!mean.metadata.contains_key("prediction_availability"));
}

/// The steps before a model on one line. The sides of a pair of brackets read the same columns.
#[test]
fn the_steps_before_a_model_are_one_line() {
    let ridge = json!({"model": {"class": "toy:ridge", "params": {"alpha": 0.5}}});
    let scale = json!({"name": "scale", "class": "toy:scale"});
    let center = json!({"name": "center", "class": "toy:scale"});
    let sides = |one: Value, other: Value| json!({"branch": {"a": one, "b": other}});
    let joined = json!({"merge": "features"});
    let views = json!({"feature_augmentation": [center], "action": "add"});
    for (dsl, expected) in [
        (json!([ridge]), ""),
        (json!([center, scale, ridge]), "center>scale"),
        (
            json!([scale, views, scale, ridge]),
            "scale>[passthrough | center]>scale",
        ),
        (
            json!([sides(json!([center]), json!([scale])), joined, scale, ridge]),
            "[center | scale]>scale",
        ),
        // Two steps that the recipe writes stay two.
        (
            json!([sides(json!([scale, center]), json!([scale])), joined, ridge]),
            "[scale>center | scale]",
        ),
    ] {
        let graph = compile_for(dsl.clone(), &[]).unwrap().graph;
        let last = graph.nodes.iter().find(|node| node.kind == NodeKind::Model);
        let last = last.unwrap();
        let before = graph.nodes.iter().map(|node| &node.id);
        let before = before.filter(|id| **id != last.id).collect();
        let name = |node: &NodeSpec| Some(node.metadata.get("dsl_name")?.as_str()?.to_owned());
        assert_eq!(step_text(&graph, last, &before, &name), expected, "{dsl}");
    }
}
