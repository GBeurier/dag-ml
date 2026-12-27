use super::*;
use crate::{GroupId, ObservationId, SampleRelation};
use serde_json::{json, Value};

type Params = BTreeMap<String, Value>;

/// The rows `s0`, `s1` and so on, in a group each when there are groups.
fn rows(count: usize, groups: &Value) -> (Vec<SampleId>, SampleRelationSet) {
    let samples = (0..count).map(|row| SampleId::new(format!("s{row}")).unwrap());
    let samples = samples.collect::<Vec<_>>();
    let records = samples.iter().enumerate().map(|(row, sample)| {
        let observation = ObservationId::new(format!("o{row}")).unwrap();
        let mut record = SampleRelation::new(observation, sample.clone());
        let group = groups.get(row).map(|group| GroupId::new(group.to_string()));
        record.group_id = group.transpose().unwrap();
        record
    });
    let records = records.collect();
    (samples, SampleRelationSet { records })
}

fn params(value: Value) -> Params {
    serde_json::from_value(value).unwrap()
}

fn refusal(value: Value, count: usize, groups: &Value) -> String {
    let (samples, relations) = rows(count, groups);
    let folds = folds_of(&params(value), &samples, &relations, None);
    folds.unwrap_err().to_string()
}

/// `scripts/generate_fold_rules_fixture.py` writes the folds of scikit-learn.
#[test]
fn the_folds_are_those_of_scikit_learn() {
    let fixture = "../../examples/fixtures/split/fold_rules_sklearn.v1.json";
    let fixture = std::fs::read_to_string(fixture).unwrap();
    let fixture: Value = serde_json::from_str(&fixture).unwrap();
    let mut seen = BTreeSet::new();
    for case in fixture["cases"].as_array().unwrap() {
        let count = case["rows"].as_u64().unwrap() as usize;
        let (samples, relations) = rows(count, &case["groups"]);
        let classes = case["classes"].as_array().map(|classes| {
            let ids = samples.iter().map(ToString::to_string);
            json!(ids.zip(classes).collect::<BTreeMap<_, _>>())
        });
        let rule = params(case["params"].clone());
        seen.insert(rule[KIND].as_str().unwrap().to_string());
        let folds = folds_of(&rule, &samples, &relations, classes.as_ref()).unwrap();
        let held = folds.iter().map(|fold| &fold.validation);
        assert_eq!(
            json!(held.collect::<Vec<_>>()),
            case["validation"],
            "{rule:?}"
        );
        for fold in &folds {
            let all = fold.train.iter().chain(&fold.validation).copied();
            assert_eq!(all.collect::<BTreeSet<_>>(), (0..count).collect());
            assert_eq!(fold.train.len() + fold.validation.len(), count);
        }
    }
    assert_eq!(seen, FOLD_RULES.map(str::to_string).into());
}

#[test]
fn a_refusal_names_what_to_change() {
    let none = Value::Null;
    for (rule, count, groups, expected) in [
        (
            json!({"kind": "kfold", "n_split": 3}),
            9,
            &none,
            "unknown field `n_split`",
        ),
        (
            json!({"kind": "kfold", "n_splits": 1}),
            9,
            &none,
            "write `shuffle_split`",
        ),
        (
            json!({"kind": "kfold", "random_state": 1}),
            9,
            &none,
            "`shuffle: true`",
        ),
        (
            json!({"kind": "kfold", "n_repeats": 2, "shuffle": false}),
            9,
            &none,
            "remove one",
        ),
        (
            json!({"kind": "kfold"}),
            4,
            &none,
            "5 folds, and the training data has 4 samples",
        ),
        (
            json!({"kind": "kfold"}),
            6,
            &json!([1, 1, 2, 2, 3, 3]),
            "has 3 groups",
        ),
        (json!({"kind": "group_kfold"}), 9, &none, "write `group_by`"),
        (
            json!({"kind": "leave_one_group_out"}),
            9,
            &none,
            "write `group_by`",
        ),
        (
            json!({"kind": "stratified_kfold"}),
            9,
            &none,
            "write `kfold`",
        ),
        (
            json!({"kind": "shuffle_split", "test_size": 1.0}),
            9,
            &none,
            "between 0 and 1",
        ),
        (
            json!({"kind": "shuffle_split", "test_size": 0.9}),
            5,
            &none,
            "all the 5 samples",
        ),
    ] {
        let found = refusal(rule, count, groups);
        assert!(found.contains(expected), "{found}");
    }
    let (samples, relations) = rows(6, &none);
    let classes = json!({"s0": "a", "s1": "b", "s2": "a", "s3": "b", "s4": "a", "s5": "c"});
    let rule = params(json!({"kind": "stratified_kfold", "n_splits": 4}));
    let error = folds_of(&rule, &samples, &relations, Some(&classes)).unwrap_err();
    assert!(error
        .to_string()
        .contains("the largest class has 3 members"));
}
