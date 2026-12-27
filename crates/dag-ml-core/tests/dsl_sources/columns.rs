//! The number of columns after each step of a recipe, with operators that declare it in their
//! parameters: `exact` or `at_most` columns, `needs` for the fewest that they can read.

use super::*;
use ColumnCount::{AtMost, Exact, Unknown};

fn step(params: Value) -> Value {
    json!({"class": SCALE, "params": params})
}

fn declared(node: &NodeSpec, reads: usize) -> ColumnAnswer {
    let number = |name: &str| Some(node.params.get(name)?.as_u64()? as usize);
    if let Some(needs) = number("needs").filter(|needs| *needs > reads) {
        return Err(format!("needs {needs} columns"));
    }
    let exact = number("exact").map(Exact);
    let written = exact.or_else(|| number("at_most").map(AtMost));
    let same = node.params.contains_key("same");
    Ok(written.unwrap_or(if same { Exact(reads) } else { Unknown }))
}

struct Counted {
    request: TrainingRequest,
    nodes: BTreeMap<NodeId, NodeColumns>,
    rows: Vec<StepColumns>,
}

/// 10 columns in `nir` and 4 in `mir`, or `mir` alone.
fn counted(steps: Value, sources: &[&str]) -> Counted {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let mut recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
    let places = recipe.step_places().unwrap();
    recipe = recipe.without_charts();
    let (request, written) = compile_training_request_with_places(
        &recipe,
        &manifests(),
        &facts(if sources.len() > 1 { sources } else { &[] }),
        &mut |_: DslOperatorBinding<'_>| Ok(()),
    )
    .unwrap();
    let widths = [("nir", Exact(10)), ("mir", Exact(4))].into_iter();
    let widths = widths.filter(|(name, _)| sources.contains(name));
    let facts = ColumnFacts {
        sources: widths.map(|(name, n)| (name.into(), n)).collect(),
        predictions: Exact(1),
    };
    let nodes = node_columns(&request.graph, &facts, &mut declared).unwrap();
    let rows = step_columns(&request.graph, &nodes, &places, &written.steps);
    Counted {
        request,
        nodes,
        rows,
    }
}

/// The step, the columns before and after it, and the pipelines of each row.
fn numbers(counted: &Counted) -> Vec<(usize, ColumnCount, ColumnCount, Vec<usize>)> {
    let rows = counted.rows.iter();
    let rows = rows.map(|row| {
        let variants = row.variants.clone().unwrap_or_default();
        (row.step, row.reads, row.gives, variants)
    });
    rows.collect()
}

const ALL: Vec<usize> = Vec::new();

#[test]
fn a_chain_gives_what_its_operators_declare() {
    let steps = json!([
        "chart_2d",
        step(json!({"same": true})),
        step(json!({"exact": 7})),
        {"split": "toy:blocks", "params": {"block": 2}},
        step(json!({"at_most": 5})),
        step(json!({"same": true})),
        step(json!({})),
        step(json!({"exact": 3})),
        ridge(),
    ]);
    let counted = counted(steps, &["nir"]);
    assert_eq!(
        numbers(&counted),
        [
            (2, Exact(10), Exact(10), ALL),
            (3, Exact(10), Exact(7), ALL),
            (5, Exact(7), AtMost(5), ALL),
            // What is true of 5 columns gives the largest number.
            (6, AtMost(5), AtMost(5), ALL),
            // Nothing is declared, and what follows depends on it.
            (7, AtMost(5), Unknown, ALL),
            (8, Unknown, Unknown, ALL),
            (9, Unknown, Exact(1), ALL),
        ]
    );
    assert_eq!(counted.rows[0].operators, [SCALE]);
    let json = serde_json::to_value(&counted.rows[2]).unwrap();
    assert_eq!(json["reads"], json!({"form": "exact", "columns": 7}));
    assert_eq!(json["gives"], json!({"form": "at_most", "columns": 5}));
    let unknown = serde_json::to_value(Unknown).unwrap();
    assert_eq!(unknown, json!({"form": "unknown"}));
    assert_eq!(
        serde_json::from_value::<ColumnCount>(unknown).unwrap(),
        Unknown
    );
}

#[test]
fn a_concatenation_adds_the_columns_of_its_branches() {
    let joined = |second: Value| {
        let branch = json!({"branch": [[step(json!({"exact": 3}))], [step(second)]]});
        let steps = json!([branch, {"merge": "features"}, ridge()]);
        let counted = counted(steps, &["nir"]);
        let branches = counted.rows[..2].iter().map(|row| row.branch.clone());
        assert_eq!(
            branches.flatten().collect::<BTreeSet<_>>().len(),
            2,
            "{:?}",
            counted.rows
        );
        let model = counted.rows.last().unwrap();
        (model.step, model.reads)
    };
    assert_eq!(joined(json!({"exact": 2})), (3, Exact(5)));
    assert_eq!(joined(json!({"at_most": 2})), (3, AtMost(5)));
    assert_eq!(joined(json!({})), (3, Unknown));
}

#[test]
fn a_branch_of_rows_keeps_the_columns_of_its_parts() {
    let read = |passing: Value, failing: Value| {
        let steps = json!({"passing": [step(passing)], "failing": [step(failing)]});
        let branch = json!({"branch": {"by_filter": "toy:tall", "steps": steps}});
        let steps = json!([branch, {"merge": "concat"}, ridge()]);
        counted(steps, &["nir"]).rows.last().unwrap().reads
    };
    assert_eq!(read(json!({"exact": 3}), json!({"exact": 3})), Exact(3));
    assert_eq!(read(json!({"exact": 3}), json!({"exact": 2})), Unknown);
    assert_eq!(
        read(json!({"at_most": 3}), json!({"at_most": 3})),
        AtMost(3)
    );
}

#[test]
fn each_source_has_its_own_columns_until_a_merge() {
    let same = || step(json!({"same": true}));
    let steps = json!([
        same(),
        {"branch": {"by_source": true, "steps": {"nir": [step(json!({"exact": 2}))], "mir": []}}},
        {"merge": "concat"},
        same(),
        ridge(),
    ]);
    let counted = counted(steps, &["nir", "mir"]);
    let of = |step: usize| {
        let rows = counted.rows.iter().filter(move |row| row.step == step);
        rows.map(|row| (row.sources.concat(), row.reads, row.gives))
            .collect::<Vec<_>>()
    };
    assert_eq!(of(1)[0], ("nir".into(), Exact(10), Exact(10)));
    assert!(of(1).contains(&("mir".into(), Exact(4), Exact(4))));
    assert_eq!(of(2)[0], ("nir".into(), Exact(10), Exact(2)));
    assert_eq!(of(4), [(String::new(), Exact(6), Exact(6))]);
    assert_eq!(of(5)[0].1, Exact(6));
    // New views: the columns before them, then those of the operator.
    let views = json!([{"feature_augmentation": [step(json!({"exact": 3}))]}, same(), ridge()]);
    let counted = self::counted(views, &["nir", "mir"]);
    assert_eq!(counted.rows.last().unwrap().reads, Exact(10 + 3 + 4 + 3));
}

#[test]
fn a_stack_counts_the_predictions() {
    let models = json!({"branch": [[step(json!({"exact": 3})), ridge()], [ridge()], [ridge()]]});
    let last = |merge: Value| {
        let steps = json!([models, merge, {"model": "toy:stack_mean"}]);
        counted(steps, &["nir"]).rows.last().unwrap().reads
    };
    assert_eq!(last(json!({"merge": "predictions"})), Exact(3));
    let one_mean = json!({"merge": {"predictions": [
        {"branch": 0}, {"branch": 1, "select": "best", "metric": "rmse"}
    ]}});
    assert_eq!(last(one_mean), Unknown);
}

#[test]
fn a_choice_has_one_row_when_its_variants_agree() {
    let same = |k: u64| step(json!({"same": true, "k": k}));
    let steps = json!([
        {"_or_": [same(1), same(2)]},
        {"_or_": [null, step(json!({"exact": 3})), step(json!({"exact": 5}))]},
        ridge(),
    ]);
    let counted = counted(steps, &["nir"]);
    assert_eq!(
        numbers(&counted),
        [
            (1, Exact(10), Exact(10), ALL),
            (2, Exact(10), Exact(3), vec![1, 4]),
            (2, Exact(10), Exact(5), vec![2, 5]),
            (3, Exact(10), Exact(1), vec![0, 3]),
            (3, Exact(3), Exact(1), vec![1, 4]),
            (3, Exact(5), Exact(1), vec![2, 5]),
        ]
    );
}

#[test]
fn only_an_exact_number_refuses_and_only_when_no_pipeline_can_work() {
    let stopped = |first: Value, needs: Value| {
        let model = json!({"class": "toy:ridge", "params": {"alpha": 0.5, "needs": needs}});
        let counted = counted(json!([step(first), {"model": model}]), &["nir"]);
        let found = refused_everywhere(&counted.request.graph, &counted.nodes).unwrap();
        found.map(|(_, node)| (node.reads, node.refusal.clone().unwrap()))
    };
    let refusal = |reads| Some((reads, "needs 8 columns".to_string()));
    assert_eq!(stopped(json!({"exact": 5}), json!(8)), refusal(Exact(5)));
    assert_eq!(stopped(json!({"exact": 8}), json!(8)), None);
    assert_eq!(stopped(json!({"at_most": 5}), json!(8)), None);
    assert_eq!(stopped(json!({}), json!(8)), None);
    // A comparison goes on with the variants that can work.
    let some = json!({"_or_": [2, 8]});
    assert_eq!(stopped(json!({"exact": 5}), some), None);
    let none = json!({"_or_": [8, 9]});
    assert_eq!(stopped(json!({"exact": 5}), none), refusal(Exact(5)));
    // A step that cannot work stops the model after it.
    let before = stopped(json!({"needs": 11}), json!(1));
    assert_eq!(before, Some((Exact(10), "needs 11 columns".into())));
}

/// The columns after each operator, and the joins after them, with their own step.
#[test]
fn a_step_after_new_views_or_branches_keeps_its_place() {
    let read = |steps: Value| {
        let counted = counted(steps, &["nir"]);
        let rows = counted
            .rows
            .iter()
            .map(|row| (row.step, row.reads, row.gives));
        rows.collect::<Vec<_>>()
    };
    let same = || step(json!({"same": true}));
    // Each view goes through the second step, and the model joins them.
    let views = json!([{"feature_augmentation": [same()]}, step(json!({"exact": 7})), ridge()]);
    let expected = [
        (1, Exact(10), Exact(10)),
        (2, Exact(10), Exact(7)),
        (2, Exact(10), Exact(7)),
        (2, Exact(14), Exact(14)),
        (3, Exact(14), Exact(1)),
    ];
    let mut found = read(views);
    found.sort();
    assert_eq!(found, expected);
    // The join of the rows is the merge, after its branch.
    let lists = json!({"passing": [same()], "failing": [same()]});
    let branch = json!({"branch": {"by_filter": "toy:tall", "steps": lists}});
    let found = read(json!([branch, "chart_2d", {"merge": "concat"}, ridge()]));
    let steps = found.iter().map(|row| row.0).collect::<Vec<_>>();
    assert_eq!(steps, [1, 1, 1, 3, 4]);
    // Two branches in a row multiply their lists: the steps of the first one stay its own.
    let first = json!({"branch": [[same()], [step(json!({"exact": 5})), same()]]});
    let second = json!({"branch": [[step(json!({"exact": 3}))]]});
    let found = read(json!([first, null, second, {"merge": "features"}, ridge()]));
    let steps = found.iter().map(|row| row.0).collect::<Vec<_>>();
    assert_eq!(steps, [1, 1, 1, 3, 3, 4, 5]);
}

/// The columns that each step reads and gives, without a dataset.
fn of_widths(
    steps: Value,
    widths: &[(&str, usize)],
) -> Result<Vec<(usize, ColumnCount, ColumnCount)>> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
    let places = recipe.step_places()?;
    let names = widths.iter().map(|(name, _)| name.to_string());
    let read = compile_recipe_graph(
        &recipe.without_charts(),
        &manifests(),
        &names.collect::<Vec<_>>(),
        TrainingTask::Regression,
        &mut |_: DslOperatorBinding<'_>| Ok(()),
    )?;
    let widths = widths.iter().map(|(name, n)| (name.to_string(), Exact(*n)));
    let facts = ColumnFacts {
        sources: widths.collect(),
        predictions: Unknown,
    };
    let nodes = node_columns(&read.graph, &facts, &mut declared)?;
    let rows = step_columns(&read.graph, &nodes, &places, &read.steps);
    Ok(rows
        .iter()
        .map(|row| (row.step, row.reads, row.gives))
        .collect())
}

#[test]
fn a_merge_of_sources_is_the_step_that_joins_them() {
    let scaled = step(json!({"same": true}));
    let steps = json!([scaled, {"merge": {"sources": "concat"}}, ridge()]);
    let found = of_widths(steps, &[("nir", 3), ("mir", 5)]).unwrap();
    let steps = found.iter().map(|row| row.0).collect::<Vec<_>>();
    assert_eq!(steps, [1, 1, 2, 3]);
    assert_eq!(found[2].2, Exact(8));
}

#[test]
fn widths_alone_say_nothing_of_the_rows() {
    let models = json!({"branch": [[ridge()], [ridge()]]});
    let stack = json!([models, {"merge": "predictions"}, ridge()]);
    let last = of_widths(stack, &[("nir", 8)]).unwrap().pop();
    // Nobody gave the number of targets.
    assert_eq!(last, Some((3, Unknown, Unknown)));
    let listed = json!({"split": {"folds": [{"train": [0, 1, 40], "val": [39]}]}});
    let grouped = json!({"split": "toy:blocks", "params": {"block": 2}, "group_by": "site"});
    for split in [listed, grouped, json!({"split": "folds.csv"})] {
        let steps = json!([split, "chart_2d", step(json!({"exact": 3})), {"y_processing": "toy:cut"}, ridge()]);
        let found = of_widths(steps, &[("nir", 8)]).unwrap();
        assert_eq!(found, [(3, Exact(8), Exact(3)), (5, Exact(3), Unknown)]);
    }
    // The groups that the recipe names are known, and the values of a column are not.
    let same = || json!([step(json!({"same": true}))]);
    let by_site = |steps: Value| {
        let branch = json!({"branch": {"by_metadata": "site", "steps": steps, "min_samples": 3}});
        of_widths(json!([branch, {"merge": "concat"}, ridge()]), &[("nir", 8)])
    };
    let found = by_site(json!({"A": same(), "B": same()})).unwrap();
    assert_eq!(found.last(), Some(&(3, Exact(8), Unknown)));
    for (error, word) in [
        (by_site(same()).unwrap_err(), "by_metadata"),
        (
            of_widths(json!([{"rep_to_sources": "id"}, ridge()]), &[("nir", 8)]).unwrap_err(),
            "rep_to_sources",
        ),
        (
            of_widths(
                json!([{"auto_transfer_preproc": {}}, ridge()]),
                &[("nir", 8)],
            )
            .unwrap_err(),
            "auto_transfer_preproc",
        ),
    ] {
        let error = error.to_string();
        assert!(
            error.contains(word) && error.contains("give the dataset"),
            "{error}"
        );
    }
    // Two sources stay apart until the merge, which is a step of its own.
    let nir = json!({"nir": [step(json!({"exact": 2}))], "mir": []});
    let steps =
        json!([{"branch": {"by_source": true, "steps": nir}}, {"merge": "concat"}, ridge()]);
    let found = of_widths(steps, &[("nir", 10), ("mir", 4)]).unwrap();
    assert_eq!(
        found,
        [
            (1, Exact(10), Exact(2)),
            (2, Exact(6), Exact(6)),
            (3, Exact(6), Unknown)
        ]
    );
}

#[test]
fn each_pipeline_has_the_steps_of_its_sources() {
    let nir = json!({"nir": [step(json!({"exact": 2}))], "mir": [step(json!({"same": true}))]});
    let steps = json!([
        {"branch": {"by_source": true, "steps": nir}},
        {"merge": "concat"},
        {"_or_": [step(json!({"same": true})), step(json!({"exact": 3}))]},
        ridge(),
    ]);
    let found = of_widths(steps, &[("nir", 10), ("mir", 4)]).unwrap();
    // The two pipelines share the rows of the steps that they do not change.
    let shared = [
        (1, Exact(10), Exact(2)),
        (1, Exact(4), Exact(4)),
        (2, Exact(6), Exact(6)),
    ];
    let own = [
        (3, Exact(6), Exact(6)),
        (3, Exact(6), Exact(3)),
        (4, Exact(6), Unknown),
        (4, Exact(3), Unknown),
    ];
    assert_eq!(found, [&shared[..], &own[..]].concat());
}
