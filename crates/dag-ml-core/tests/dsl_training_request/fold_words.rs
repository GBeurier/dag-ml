//! Splits that a recipe names by a word, without a splitter of a host.
use super::*;

fn split_and_ridge(split: &str) -> String {
    format!(r#"[{split}, {{"model": "toy:ridge"}}]"#)
}

fn with_facts(dsl: &str, facts: &TrainingDataFacts) -> Result<TrainingRequest> {
    compile_training_request(&recipe(dsl, r#""seed":null"#), &manifests(), facts)
}

fn held_out(run: &Run) -> Vec<Vec<SampleId>> {
    let folds = materialized_folds(&run.request).into_iter();
    folds.map(|(_, held)| held).collect()
}

fn samples(rows: &[usize]) -> Vec<SampleId> {
    rows.iter().copied().map(sample).collect()
}

#[test]
fn a_word_makes_the_folds_without_any_splitter() {
    // Each spelling of a split gives the same request.
    let spellings = [
        r#"{"split": "kfold", "n_splits": 3}"#,
        r#"{"split": "kfold", "params": {"n_splits": 3}}"#,
        r#"{"split": {"class": "kfold", "params": {"n_splits": 3}}}"#,
    ];
    let requests = spellings.map(|split| compile(&split_and_ridge(split)).unwrap());
    let split = |request: &TrainingRequest| {
        let split = request.campaign.split_invocation.clone().unwrap();
        (split.id, split.controller_id, split.params)
    };
    let (id, controller, params) = split(&requests[0]);
    assert_eq!(id, "split:campaign");
    assert_eq!(controller.unwrap().as_str(), FOLD_RULES_CONTROLLER);
    // Folds without a draw have no seed.
    assert_eq!(json!(params), json!({"kind": "kfold", "n_splits": 3}));
    assert_eq!(split(&requests[1]), split(&requests[0]));
    assert_eq!(split(&requests[2]), split(&requests[0]));

    let mut requests = requests.into_iter();
    let run = train(requests.next().unwrap(), &facts());
    let folds = [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7]].map(|held| {
        let train = (0..8).filter(|row| !held.contains(row)).map(sample);
        (train.collect(), samples(&held))
    });
    assert_eq!(materialized_folds(&run.request), folds);
    assert_run_is_sound(&run, &[config(false, 1, 0.0)], &folds.to_vec());
    let split = run.request.campaign.split_invocation.as_ref().unwrap();
    assert!(split.split_record.is_some());
}

#[test]
fn the_seed_of_the_run_draws_the_folds_and_is_recorded() {
    let dsl = |split: &str, seed: u64| {
        let steps = split_and_ridge(split);
        format!(r#"{{"root_seed": {seed}, "pipeline": {steps}}}"#)
    };
    let drawn = r#"{"split": "kfold", "n_splits": 2, "shuffle": true}"#;
    let seeded = r#"{"split": "kfold", "n_splits": 2, "shuffle": true, "random_state": 42}"#;
    let folds = |split: &str, seed: u64| {
        let run = train(compile(&dsl(split, seed)).unwrap(), &facts());
        let params = run.request.campaign.split_invocation.as_ref().unwrap();
        (held_out(&run), params.params["random_state"].clone())
    };
    // `KFold(2, shuffle=True, random_state=42)` of scikit-learn.
    let expected = [samples(&[0, 1, 5, 7]), samples(&[2, 3, 4, 6])];
    assert_eq!(folds(drawn, 42), (expected.to_vec(), json!(42)));
    // The seed of the step comes before that of the run.
    assert_eq!(folds(seeded, 1), folds(drawn, 42));
    assert_ne!(folds(drawn, 3).0, folds(drawn, 42).0);
}

#[test]
fn a_word_keeps_the_groups_and_makes_the_inner_folds() {
    let mut facts = facts();
    let groups = ["b", "a", "c", "a", "b", "c", "d", "d"];
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(groups[index]).unwrap());
    });
    let run = |split: &str| train(with_facts(&split_and_ridge(split), &facts).unwrap(), &facts);
    // The groups are dealt in the order of their first rows: b, a, c, d.
    let kfold = run(r#"{"split": "kfold", "n_splits": 2}"#);
    let halves = [samples(&[0, 1, 3, 4]), samples(&[2, 5, 6, 7])];
    assert_eq!(held_out(&kfold), halves);
    let each = run(r#"{"split": "leave_one_group_out"}"#);
    let by_name = [[1, 3], [0, 4], [2, 5], [6, 7]].map(|rows| samples(&rows));
    assert_eq!(held_out(&each), by_name);

    // The search of a fold shares out its training groups again.
    let dsl = scaled_ridge(&finetune(&ALPHAS, ""));
    let split = r#"[{"split": "leave_one_group_out"}, "#;
    let dsl = dsl.replacen('[', split, 1);
    let run = try_finetune(&dsl, &facts, &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
    let without = |rows: &[usize], left_out: &str| {
        let kept = rows.iter().copied().filter(|row| groups[*row] != left_out);
        kept.collect::<Vec<_>>()
    };
    let leave_out = |rows: &[usize]| {
        let names = rows.iter().map(|row| groups[*row]).collect::<BTreeSet<_>>();
        let folds = names.into_iter().map(|name| {
            let held = rows.iter().copied().filter(|row| groups[*row] == name);
            let held = held.collect::<Vec<_>>();
            (samples(&without(rows, name)), samples(&held))
        });
        folds.collect::<Folds>()
    };
    let everyone = (0..8).collect::<Vec<_>>();
    let outer = leave_out(&everyone);
    let inner = ["a", "b", "c", "d"].map(|name| leave_out(&without(&everyone, name)));
    let mut inner = inner.to_vec();
    inner.push(outer.clone());
    assert_searches(&run, true, &ALPHAS, &outer, &inner);
}

#[test]
fn stratified_folds_need_the_classes_of_the_host() {
    let split = r#"{"split": "stratified_kfold", "n_splits": 2}"#;
    let mut request = compile(&split_and_ridge(split)).unwrap();
    assert!(split_reads_classes(&request));
    let known = facts();
    let (_, controllers, provider) = bench(&request, &known);
    let folds = materialize_training_split(&request, &known.relations, &provider, &controllers);
    let error = folds.unwrap_err();
    assert!(error.to_string().contains("write `kfold`"), "{error}");
    let classes = (0..8).map(|row| (sample(row), ["x", "y"][row / 4].to_string()));
    set_sample_classes(&mut request, &classes.collect()).unwrap();
    let run = train(request, &facts());
    let halves = [samples(&[0, 1, 4, 5]), samples(&[2, 3, 6, 7])];
    assert_eq!(held_out(&run), halves);
    let kfold = compile(&split_and_ridge(r#"{"split": "kfold"}"#)).unwrap();
    assert!(!split_reads_classes(&kfold));
}

#[test]
fn a_wrong_word_or_option_is_refused_before_any_fit() {
    for (split, expected) in [
        (r#"{"split": "toy:folds"}"#, "`kfold`, `stratified_kfold`"),
        (r#"{"split": "kfold", "folds": 3}"#, "unknown field `folds`"),
        (r#"{"split": "kfold", "n_splits": 1}"#, "shuffle_split"),
        (
            r#"{"split": "kfold", "group_by": "batch"}"#,
            "has no groups from this column",
        ),
    ] {
        let error = compile(&split_and_ridge(split)).err().unwrap().to_string();
        assert!(error.contains(expected), "{error}");
    }
    let mut facts = facts();
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
    });
    let split = r#"{"split": "kfold", "group_by": "batch", "group_features": "mean"}"#;
    let error = with_facts(&split_and_ridge(split), &facts).err().unwrap();
    assert!(error.to_string().contains("read no features"), "{error}");
}
