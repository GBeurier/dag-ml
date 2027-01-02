//! The recipe of one trained model: it trains this model again, alone.

use super::*;

/// The parameters of each step that the final model has, without its name.
fn trained_params(run: &Run) -> Vec<Value> {
    let plan = &run.outcome.effective_plan;
    let nodes = plan.graph_plan.graph.nodes.iter();
    let nodes = nodes.map(|node| json!([node.kind, plan.node_plans[&node.id].params]));
    nodes.collect()
}

/// The steps of the recipe of a trained model. The recipe trains one pipeline, with the same
/// parameters, and its model has the same recipe.
fn steps_of(
    run: &Run,
    recipe: &DslTrainingRecipe,
    facts: &TrainingDataFacts,
    folds_search: bool,
) -> Value {
    let own = recipe
        .of_trained_model(&run.outcome.effective_plan, None)
        .unwrap();
    // The plan of a file has no samples and gives the same recipe.
    let file = fold_models::package(&run.outcome).without_samples(HostRecord::default());
    let of_file = recipe.of_trained_model(&file.unwrap().effective_plan, None);
    assert_eq!(of_file.unwrap(), own);
    let text = serde_json::to_string(&own).unwrap();
    assert!(own.tuning.is_none(), "{text}");
    for word in ["_or_", "finetune_params", "dsl_trained_step", "branch_mark"] {
        assert!(!text.contains(word), "{text}");
    }
    let request = compile_training_request(&own, &residual_manifests(), facts);
    let request = request.unwrap_or_else(|error| panic!("{error}\n{text}"));
    let survivors = &request.campaign.metadata["dsl_survivors"];
    assert_eq!(survivors["total_count"], 1, "{text}");
    let again = train(request, facts);
    assert_eq!(trained_params(&again), trained_params(run), "{text}");
    if !folds_search {
        assert_same_oof(&again.oof(0), &run.oof(run.selected_ordinal()));
    }
    let twice = own.of_trained_model(&again.outcome.effective_plan, None);
    assert_eq!(twice.unwrap(), own);
    own.signed_value().unwrap()["dsl"].clone()
}

fn steps_of_sweep(dsl: &Value, facts: &TrainingDataFacts) -> Value {
    let run = train(compile_sites(&dsl.to_string(), facts).unwrap(), facts);
    steps_of(
        &run,
        &recipe(&dsl.to_string(), r#""seed":null"#),
        facts,
        false,
    )
}

fn steps_of_search(dsl: &Value, tuning: Value, facts: &TrainingDataFacts) -> Value {
    let tuning = tuning.to_string();
    let (dsl, tuning) = (dsl.to_string(), &tuning[1..tuning.len() - 1]);
    let run = search_grid(&dsl, tuning, facts);
    steps_of(&run, &searching(&dsl, tuning), facts, false)
}

fn ridge(feature: usize, alpha: impl Into<Value>) -> Value {
    json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": alpha.into()}}})
}

fn named(name: &str, mut step: Value) -> Value {
    step["name"] = name.into();
    step
}

#[test]
fn a_recipe_with_one_model_comes_out_as_it_is() {
    for dsl in [
        json!(["toy:scale", {"split": {"class": "kfold", "params": {"n_splits": 2}}}, ridge(1, 0.5)]),
        json!({"pipeline": ["toy:scale", "toy:ridge"], "root_seed": 7}),
        serde_json::from_str::<Value>(STACK).unwrap(),
        json!([{"branch": {"a": ["toy:scale"], "b": []}}, {"merge": "features"}, ridge(1, 2)]),
        json!([{"branch": [[ridge(0, 1)], ridge(1, 1)]}, {"merge": "mean"}]),
    ] {
        let run = train(compile_sites(&dsl.to_string(), &facts()).unwrap(), &facts());
        let recipe = recipe(&dsl.to_string(), r#""seed":null"#);
        let own = recipe.of_trained_model(&run.outcome.effective_plan, None);
        assert_eq!(own.unwrap(), recipe, "{dsl}");
    }
}

#[test]
fn a_variant_loses_the_choices_of_the_others() {
    let split = json!({"split": {"class": "kfold", "params": {"n_splits": 2}}});
    let mut model = ridge(1, json!({"_or_": [2.0, 0.1]}));
    model["refit_params"] = json!({"alpha": 0.3});
    let dsl = json!([{"_or_": [null, "toy:scale"]}, split, model]);
    let mut expected = ridge(1, 0.1);
    expected["refit_params"] = json!({"alpha": 0.3});
    assert_eq!(
        steps_of_sweep(&dsl, &facts()),
        json!([null, split, expected])
    );
    // A choice after the one of the winner, and the branches that a generator gives.
    let dsl = json!([{"branch": {"_or_": ["toy:scale", null]}}, {"merge": "features"},
        {"_or_": [ridge(0, 1), ridge(1, 0.5)]}]);
    let steps = steps_of_sweep(&dsl, &facts());
    assert_eq!(steps[2], ridge(1, 0.5));
}

#[test]
fn each_final_model_has_its_own_steps() {
    let scale = json!({"class": "toy:scale"});
    for (dsl, expected) in [
        (
            json!([ridge(0, 1), scale, ridge(1, 0.1)]),
            json!([scale, ridge(1, 0.1)]),
        ),
        (
            json!([{"branch": {"a": ["toy:scale", ridge(0, 3)], "b": ["toy:scale", ridge(0, 3), ridge(1, 0.1)]}}]),
            json!([{"branch": {"b": ["toy:scale", ridge(1, 0.1)]}}]),
        ),
        (
            json!([{"branch": [["toy:scale", ridge(0, 3)], ridge(1, 0.1)]}]),
            json!([{"branch": [{"id": "branch_1", "steps": ridge(1, 0.1)}]}]),
        ),
        // One model after the branches is the model of each.
        (
            json!([{"branch": {"a": [], "b": ["toy:scale"]}}, ridge(1, 0.1)]),
            json!([{"branch": {"a": []}}, ridge(1, 0.1)]),
        ),
    ] {
        assert_eq!(steps_of_sweep(&dsl, &facts()), expected, "{dsl}");
    }
}

#[test]
fn a_chosen_value_is_written_on_its_step() {
    let grid = |space: Value| json!({"sampler": "grid", "space": space});
    let stack = |feature: usize, alpha: f64, column: i64| {
        json!([
            {"branch": {"a": ["toy:scale", named("inner", ridge(feature, alpha))], "b": [named("other", ridge(0, 1))]}},
            {"merge": "predictions"},
            named("last", json!({"model": {"class": "toy:stack_mean", "params": {"column": column}}}))
        ])
    };
    // In a branch, with the same name on two steps.
    let tuned = steps_of_search(
        &stack(0, 5.0, 0),
        grid(
            json!({"inner.alpha": [3.0, 0.1], "inner.feature": [0, 1], "other.alpha": [1.0, 4.0]}),
        ),
        &facts(),
    );
    let (inner, other) = (
        &tuned[0]["branch"]["a"][1]["model"]["params"],
        &tuned[0]["branch"]["b"][0]["model"]["params"],
    );
    assert_eq!(inner["feature"], 1, "{tuned}");
    assert!([json!(3), json!(0.1)].contains(&inner["alpha"]), "{tuned}");
    assert!([json!(1), json!(4)].contains(&other["alpha"]), "{tuned}");
    // The model of a variant, and the structures of a step.
    let dsl = serde_json::from_str::<Value>(MODELS).unwrap();
    let tuned = steps_of_search(&dsl, grid(json!({"model.alpha": [2.0, 0.1]})), &facts());
    assert_eq!(tuned, json!([null, ridge(1, 0.1)]));
    let dsl = json!([{"name": "first", "class": "toy:scale"}, ridge(1, 1)]);
    let space = json!({"first": [{"class": "toy:scale"}, null], "alpha": [2.0, 0.1]});
    let tuned = steps_of_search(&dsl, grid(space), &facts());
    assert_eq!(tuned, json!([null, ridge(1, 0.1)]));
    // The training parameters of a step win over its parameters.
    let mut model = ridge(1, 1);
    model["train_params"] = json!({"alpha": 9.0});
    let tuned = steps_of_search(
        &json!([model]),
        grid(json!({"alpha": [2.0, 0.1]})),
        &facts(),
    );
    assert_eq!(tuned[0]["train_params"], json!({"alpha": 0.1}));
    // The parameters beside the name of the operator.
    let tuned = steps_of_search(
        &json!([
            "toy:scale",
            named("m", json!({"model": "toy:ridge", "params": {"alpha": 1.0}}))
        ]),
        grid(json!({"m.alpha": [2.0, 0.1]})),
        &facts(),
    );
    assert_eq!(tuned[1]["model"], "toy:ridge");
    assert_ne!(tuned[1]["params"]["alpha"], 1, "{tuned}");
}

#[test]
fn a_model_with_its_own_search_keeps_the_values_of_the_final_model() {
    let alphas = [3.0, 0.1];
    let dsl = scaled_ridge(&finetune(&alphas, ""));
    let run = try_finetune(&dsl, &facts(), &alphas, f64::INFINITY, &[], |_| ()).unwrap();
    let steps = steps_of(&run, &recipe(&dsl, r#""seed":null"#), &facts(), true);
    let chosen = &run.outcome.fold_searches.last().unwrap();
    assert!(chosen.fold_id.is_none());
    let chosen = chosen.params["alpha"].as_f64().unwrap();
    assert_eq!(steps, json!(["toy:scale", ridge(1, chosen)]));
}

#[test]
fn the_groups_keep_what_each_one_chose() {
    let facts = site_folds(&KEPT, SITES);
    let choice = ridge(1, json!({"_or_": [0.5, 50.0]}));
    let branch = |steps: Value| json!({"branch": {"by_metadata": "site", "steps": steps}});
    let steps = steps_of_sweep(&json!([branch(json!(["toy:scale", choice]))]), &facts);
    let lists = &steps[0]["branch"]["steps"];
    match lists {
        Value::Object(lists) => assert!(lists.keys().eq(["A 1", "B", "Lot é"]), "{steps}"),
        shared => assert_eq!(shared.as_array().unwrap().len(), 2),
    }
    // The choice before the one of the groups is the one of the winner.
    let choice = json!({"_or_": ["toy:scale", {"class": "toy:scale"}]});
    let dsl = json!([branch(json!([choice])), {"merge": "features"}, ridge(1, json!({"_or_": [0.1, 7.0]}))]);
    steps_of_sweep(&dsl, &facts);
    // One of two models in every group.
    let dsl = json!([branch(json!([ridge(0, 9), ridge(1, 0.1)]))]);
    let expected = json!([branch(json!([ridge(1, 0.1)]))]);
    assert_eq!(steps_of_sweep(&dsl, &facts), expected);
}

/// The recipe of `run` when its steps had this search, which chose `alphas` for its models.
fn searched(dsl: &Value, run: &mut Run, alphas: &[f64], refit: bool) -> Result<DslTrainingRecipe> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl, "refit": refit});
    let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
    let plan = &mut run.outcome.effective_plan;
    let nodes = plan.graph_plan.graph.nodes.iter();
    let models = nodes.filter(|node| node.kind == NodeKind::Model);
    for (model, alpha) in models.zip(alphas) {
        let params = &mut plan.node_plans.get_mut(&model.id).unwrap().params;
        params.insert("alpha".into(), json!(alpha));
    }
    recipe.of_trained_model(&run.outcome.effective_plan, None)
}

/// The final models of the groups have their own values, and so have the copies of a model after
/// some branches: one step cannot say them.
#[test]
fn the_copies_of_a_searched_model_keep_their_values() {
    let facts = site_folds(&KEPT, SITES);
    let model = |search: bool| {
        let mut model = json!({"model": {"class": "toy:ridge"}, "params": {"alpha": 1.0}});
        if search {
            model["finetune_params"] = json!({"model_params": {"alpha": [0.1, 0.2, 0.3]}});
        }
        model
    };
    let of = |alpha: f64| json!([{"model": {"class": "toy:ridge"}, "params": {"alpha": alpha}}]);
    let groups = |search: bool| json!([{"branch": {"by_metadata": "site", "steps": [model(search)]}}, {"merge": "concat"}]);
    let mut run = train(
        compile_sites(&groups(false).to_string(), &facts).unwrap(),
        &facts,
    );
    let apart = searched(&groups(true), &mut run, &[0.1, 0.2, 0.3], true).unwrap();
    assert_eq!(
        json!(apart.dsl)[0]["branch"]["steps"],
        json!({"A 1": of(0.1), "B": of(0.2), "Lot é": of(0.3)})
    );
    let same = searched(&groups(true), &mut run, &[0.2; 3], true).unwrap();
    assert_eq!(json!(same.dsl)[0]["branch"]["steps"], of(0.2));
    let none = searched(&groups(true), &mut run, &[0.2; 3], false).unwrap_err();
    assert!(none.to_string().contains("without a final model"), "{none}");

    let mean = |search: bool| json!([{"branch": {"a": ["toy:scale"], "b": []}}, model(search), {"merge": "mean"}]);
    let mut run = train(
        compile_sites(&mean(false).to_string(), &facts).unwrap(),
        &facts,
    );
    let same = searched(&mean(true), &mut run, &[0.2; 2], true).unwrap();
    assert_eq!(json!(same.dsl)[1], of(0.2)[0]);
    let apart = searched(&mean(true), &mut run, &[0.1, 0.2], true).unwrap();
    let dsl =
        json!([{"branch": {"a": ["toy:scale", of(0.1)[0]], "b": of(0.2)}}, {"merge": "mean"}]);
    assert_eq!(json!(apart.dsl), dsl);
}

/// A merge that reads some branches leaves the models of the others apart. It can name the
/// branches by their places.
#[test]
fn the_places_of_the_branches_follow_the_recipe() {
    for dsl in [
        json!([{"branch": [[ridge(0, 9)], [ridge(1, 0.1)]]},
            {"merge": {"predictions": [{"branch": 1}]}}, {"model": "toy:stack_mean"}]),
        json!([{"branch": [[ridge(1, 0.1)], [ridge(0, 9)]]}, {"merge": "predictions"},
            ridge(0, 1), ridge(1, 1)]),
    ] {
        println!("{dsl} -> {}", steps_of_sweep(&dsl, &facts()));
    }
}

/// The steps of the host have no node. They stay in the recipe, and a choice of steps by the host
/// is made again on the new data.
#[test]
fn the_steps_of_the_host_stay() {
    let mut facts = declaring(&[
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
    ]);
    let exclude = json!({"exclude": {"class": "toy:tall"}});
    let cut = json!({"y_processing": ["toy:cut"]});
    let transfer = json!({"auto_transfer_preproc": true});
    facts.applied_steps = vec![exclude.clone(), cut.clone()];
    let dsl =
        json!([transfer, exclude, cut, {"_or_": ["toy:scale", null]}, ridge(0, 1), ridge(1, 0.1)]);
    let user = recipe(&dsl.to_string(), r#""seed":null"#);
    let scale = json!({"class": "toy:scale"});
    let chosen = user
        .clone()
        .with_transfer_steps(&[scale.clone(), scale.clone()]);
    let chosen = chosen.unwrap();
    let run = train(
        compile_training_request(&chosen, &residual_manifests(), &facts).unwrap(),
        &facts,
    );
    let plan = &run.outcome.effective_plan;
    let first = user.of_trained_model(plan, None).unwrap();
    let steps = json!(first.dsl);
    assert_eq!(steps.as_array().unwrap()[..3], dsl.as_array().unwrap()[..3]);
    assert_eq!(steps[4], ridge(1, 0.1), "{steps}");
    // The recipe of the plan has the chosen steps.
    let second = chosen.of_trained_model(plan, None).unwrap();
    let steps = json!(second.dsl);
    assert_eq!(
        json!([steps[0], steps[1], steps[3]]),
        json!([scale, scale, cut])
    );
    assert_eq!(steps[5], ridge(1, 0.1), "{steps}");
}

/// The host takes out the step that summarizes a series, and the unit of a target for classes. The
/// run has an empty step there, and the recipe of its model has the step of the user.
#[test]
fn a_step_that_left_before_the_run_stays() {
    let model = json!({"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": {"_or_": [1.0, 0.1]}}}});
    let summary = json!({"class": "toy:summary"});
    let unit = json!({"y_processing": "toy:unit"});
    let written = json!([summary, unit, {"branch": {"a": [summary, "toy:scale"], "b": ["toy:scale"]}}, {"merge": "features"}, model]);
    let mut left = written.clone();
    (left[0], left[1], left[2]["branch"]["a"][0]) = (json!(null), json!(null), json!(null));
    let facts = declaring(&[
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
    ]);
    let user = recipe(&written.to_string(), r#""seed":null"#);
    let mut request = compile_sites(&left.to_string(), &facts).unwrap();
    let run = train(request.clone(), &facts);
    let of_user = user
        .of_trained_model(&run.outcome.effective_plan, None)
        .unwrap();
    // A host can sign the recipe of the user before the run.
    user.sign_as_written(&mut request.campaign.metadata)
        .unwrap();
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let signed = train(request, &facts);
    let signed = user.of_trained_model(&signed.outcome.effective_plan, None);
    assert_eq!(signed.unwrap(), of_user);
    let plan = &run.outcome.effective_plan;
    // The file has the recipe of the user.
    let host = HostRecord {
        recipe: Some((&user, &[])),
        ..HostRecord::default()
    };
    let file = fold_models::package(&run.outcome).without_samples(host);
    let of_file = user.of_trained_model(&file.unwrap().effective_plan, None);
    assert_eq!(of_file.unwrap(), of_user);
    let steps = json!(of_user.dsl);
    let mut params = plan.node_plans.values().map(|node| &node.params);
    let chosen = params.find_map(|params| params.get("alpha"));
    let mut expected = written;
    expected[4]["model"]["params"]["alpha"] = chosen.unwrap().clone();
    assert_eq!(steps, expected);
}

/// A base model of a stack trains alone, with its steps and its values.
#[test]
fn a_base_model_of_a_stack_has_its_own_recipe() {
    let base = ["toy:scale".into(), ridge(1, 0.1)];
    let dsl = json!([{"branch": [[ridge(0, 1)], base]}, {"merge": "predictions"}, {"model": "toy:stack_mean"}]);
    let run = train(compile_sites(&dsl.to_string(), &facts()).unwrap(), &facts());
    let plan = &run.outcome.effective_plan;
    let node = NodeId::new("model:compat.2").unwrap();
    let recipe = recipe(&dsl.to_string(), r#""seed":null"#);
    let own = recipe.of_trained_model(plan, Some(&node)).unwrap();
    let branch = json!({"id": "branch_1", "steps": base});
    assert_eq!(json!(own.dsl), json!([{"branch": [branch]}]));
    let request = compile_training_request(&own, &residual_manifests(), &facts()).unwrap();
    let alone = train(request, &facts());
    let folds = materialized_folds(&run.request);
    assert_same_oof(&alone.oof(0), &expected_oof(&config(true, 1, 0.1), &folds));
    let last = NodeId::new("model:compat.3").unwrap();
    let last = recipe.of_trained_model(plan, Some(&last)).unwrap();
    assert_eq!(last, recipe);
    let none = NodeId::new("model:none").unwrap();
    assert!(recipe.of_trained_model(plan, Some(&none)).is_err());
}

#[test]
fn a_refit_of_several_models_gives_the_recipe_of_each() {
    let text = format!(
        r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{SWEEP},"refit":[{{"top_k":2}},{{"top_k":1,"ranking":"mean_val"}}]}}"#
    );
    let recipe = DslTrainingRecipe::from_json(&text).unwrap();
    let request = compile_training_request(&recipe, &manifests(), &facts()).unwrap();
    let criteria = recipe.refit.criteria().unwrap();
    let (run, others) = try_train_ranks(request, &facts(), &[], None, &criteria).unwrap();
    let best = recipe
        .of_trained_model(&run.outcome.effective_plan, None)
        .unwrap();
    assert_eq!(best.refit, DslRefit::Best(true));
    assert_eq!(json!(best.dsl), json!([null, ridge(1, 0.1)]));
    let second = &others[0].outcome;
    let second = recipe
        .of_trained_model(&second.effective_plan, None)
        .unwrap();
    assert_eq!(json!(second.dsl), json!(["toy:scale", ridge(1, 0.1)]));
}
